"""LIBERO-PRO (Zhou et al. 2025, github.com/RLinf/LIBERO-PRO) perturbed suites as a LiberoVecEnv drop-in (exp17).

LIBERO-PRO ships perturbed copies of the LIBERO suites as BDDL + init-state files, e.g. `libero_10_swap` (objects
swapped between their initial regions), `_lan` (paraphrased instructions), `_object`, `_task`. Task names and order
match the base suite (`libero_10`), so task i of `libero_10_swap` is task i of `libero_10` with the perturbation.
Each worker imports LIBERO-PRO's own `liberopro` package (its simulator classes and assets) from the clone at
PRO_ROOT, with its own config dir, and never imports the `libero` package the other runs use. The prompt is read from
the BDDL file's (:language ...) line, so instruction perturbations reach pi0.5.
"""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

from adsrl_pi0.env import LIBERO_DUMMY_ACTION, MAX_STEPS, process_obs

PI05_ROOT = os.environ.get("EXP15_PI05_ROOT", "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05")
PRO_ROOT = os.environ.get("LIBERO_PRO_ROOT", os.path.join(PI05_ROOT, "LIBERO-PRO"))
PRO_CONFIG = os.environ.get("LIBERO_PRO_CONFIG", os.path.join(PI05_ROOT, ".liberopro"))
PERTURBATIONS = ("_swap", "_lan", "_object", "_task", "_env")


def base_suite(suite: str) -> str:
    """'libero_10_swap' -> 'libero_10'. A suffix is stripped only when the rest is a base suite, so
    'libero_object' stays itself and 'libero_object_object' becomes 'libero_object'."""
    m = re.match(r"^(.*)_temp_[xy]\d+\.\d+$", suite)  # graded position shifts, e.g. libero_object_temp_x0.3
    if m and m.group(1) in MAX_STEPS:
        return m.group(1)
    for p in PERTURBATIONS:
        if suite.endswith(p) and suite[: -len(p)] in MAX_STEPS:
            return suite[: -len(p)]
    return suite


def _language(bddl_path: str) -> str:
    text = open(bddl_path).read()
    m = re.search(r"\(:language\s+(.*?)\)", text, re.S)
    return " ".join(m.group(1).split()) if m else os.path.basename(bddl_path)


def is_pro_suite(suite: str) -> bool:
    """True for a LIBERO-PRO perturbed suite (e.g. libero_10_swap, libero_object_temp_x0.3)."""
    return base_suite(suite) != suite


def load_pro_task(suite: str, task_id: int):
    """(OffScreenRenderEnv class, BDDL path, init states, prompt) of task `task_id` of a LIBERO-PRO suite, from
    LIBERO-PRO's own `liberopro` package (never the `libero` package)."""
    os.environ["LIBERO_CONFIG_PATH"] = PRO_CONFIG  # liberopro writes its default config there on first import
    if PRO_ROOT not in sys.path:
        sys.path.insert(0, PRO_ROOT)
    import torch
    from liberopro.liberopro import get_libero_path
    from liberopro.liberopro.benchmark.libero_suite_task_map import libero_task_map
    from liberopro.liberopro.envs import OffScreenRenderEnv

    name = libero_task_map[base_suite(suite)][task_id]
    bddl = os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl")
    init_states = torch.load(os.path.join(get_libero_path("init_states"), suite, name + ".pruned_init"),
                             weights_only=False)
    return OffScreenRenderEnv, bddl, init_states, _language(bddl)


def make_vec_env(n_envs: int, task_id: int, suite: str, **kw):
    """LiberoVecEnv for a LIBERO suite, ProLiberoVecEnv for a LIBERO-PRO suite, PlusLiberoVecEnv for one LIBERO-Plus
    task given as suite 'plus:<name>' (env_plus.TASKS) or 'plus:<base suite>:<task name>' (exp36; the base task's 50
    init states; task_id unused)."""
    if suite.startswith("plus:"):
        from adsrl_pi0.env_plus import N_INIT_STATES, TASKS, PlusLiberoVecEnv

        parts = suite.split(":", 2)
        base, variant = TASKS[parts[1]] if len(parts) == 2 else parts[1:]
        return PlusLiberoVecEnv(n_envs, base, [(variant, i) for i in range(N_INIT_STATES)], **kw)
    if is_pro_suite(suite):
        return ProLiberoVecEnv(n_envs, task_id, suite=suite, **kw)
    from adsrl_pi0.env import LiberoVecEnv

    return LiberoVecEnv(n_envs, task_id, suite=suite, **kw)


def _pro_worker(remote, suite: str, task_id: int, resolution: int, resize_image: int, seed: int, num_steps_wait: int):
    faulthandler.enable()
    env_cls, bddl, init_states, prompt = load_pro_task(suite, task_id)
    env = env_cls(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    t_sim, n_sim = 0.0, 0
    while True:
        cmd, arg = remote.recv()
        if cmd == "info":
            remote.send({"prompt": prompt, "n_init_states": len(init_states)})
        elif cmd == "reset":
            env.reset()
            obs = env.set_init_state(init_states[int(arg)])
            for _ in range(num_steps_wait):
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            remote.send(process_obs(obs, prompt, resize_image))
        elif cmd == "chunk":
            success, n = False, 0
            t0 = time.perf_counter()
            for a in arg:
                obs, _, done, _ = env.step(np.asarray(a, np.float64).tolist())
                n += 1
                if done:
                    success = True
                    break
            t_sim += time.perf_counter() - t0
            n_sim += n
            remote.send((process_obs(obs, prompt, resize_image), n, success))
        elif cmd == "timing":
            remote.send((t_sim, n_sim))
        elif cmd == "close":
            env.close()
            remote.close()
            return
        else:
            raise ValueError(cmd)


class ProLiberoVecEnv:
    """Same interface as adsrl_pi0.env.LiberoVecEnv, for a LIBERO-PRO suite (or a base suite from the same clone)."""

    def __init__(self, n_envs: int, task_id: int, suite: str = "libero_10_swap", seed: int = 0, resolution: int = 256,
                 resize_image: int = 64, num_steps_wait: int = 10):
        ctx = mp.get_context("spawn")
        self.n = n_envs
        self.max_steps = MAX_STEPS[base_suite(suite)]
        self.remotes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_pro_worker, args=(child, suite, task_id, resolution, resize_image, seed + 1000 * i,
                                                      num_steps_wait), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        self.remotes[0].send(("info", None))
        info = self.remotes[0].recv()
        self.prompt, self.n_init_states = info["prompt"], info["n_init_states"]

    def reset(self, ids, init_idx):
        for i, s in zip(ids, init_idx, strict=True):
            self.remotes[i].send(("reset", int(s)))
        return [self._recv(i) for i in ids]

    def _recv(self, i):
        try:
            return self.remotes[i].recv()
        except EOFError:
            p = self.procs[i]
            p.join(timeout=5)
            print(f"[ProLiberoVecEnv] EOFError from worker {i} (pid {p.pid}): alive={p.is_alive()} exitcode={p.exitcode}",
                  flush=True)
            raise

    def step_chunk(self, ids, actions):
        for i, a in zip(ids, actions, strict=True):
            self.remotes[i].send(("chunk", np.asarray(a)))
        return [self._recv(i) for i in ids]

    def sim_timing(self):
        for r in self.remotes:
            r.send(("timing", None))
        t = [r.recv() for r in self.remotes]
        return sum(x[0] for x in t), sum(x[1] for x in t)

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
