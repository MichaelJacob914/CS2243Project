"""Multi-task LIBERO vec env for steering one agent on several tasks of a suite (train_adsrl_pi0.py --task_ids).

Same interface as adsrl_pi0.env.LiberoVecEnv (n, max_steps, n_init_states, reset, step_chunk, sim_timing, close).
Episodes are addressed by a global init index g over the concatenated init states of the tasks:
g in [offset[t], offset[t] + n_init[t]) is init state g - offset[t] of task_ids[t]. Every worker can run every task;
it keeps one OffScreenRenderEnv per task it has seen (created on first use), so any free slot can take any episode and
the trainer's queue logic is unchanged. Each obs carries its own task's prompt (process_obs), so pi0.5 is prompted
per task. By default the steering agent gets no task id (same obs as single-task: image, state, a_base); with
task_onehot=True the agent's "state" gets a one-hot task id appended (pi0.5's own input state is unchanged).
A LIBERO-PRO suite (adsrl_pi0/env_pro.py, e.g. libero_object_temp_x0.3) loads its tasks from LIBERO-PRO's package.
"""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import pathlib
import time

import numpy as np

from adsrl_pi0.env import LIBERO_DUMMY_ACTION, MAX_STEPS, process_obs


def load_libero_task(suite, task_id):
    """(OffScreenRenderEnv class, BDDL path, init states, prompt) of task `task_id` of a LIBERO suite."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    ts = benchmark.get_benchmark_dict()[suite]()
    task = ts.get_task(task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    return OffScreenRenderEnv, str(bddl), ts.get_task_init_states(task_id), str(task.language)


def _loader(suite):
    from adsrl_pi0.env_pro import is_pro_suite, load_pro_task

    return load_pro_task if is_pro_suite(suite) else load_libero_task


def _task_meta(suite, task_ids):
    tasks = [_loader(suite)(suite, t) for t in task_ids]
    return [t[3] for t in tasks], [len(t[2]) for t in tasks]


def _mt_worker(remote, suite, task_ids, offsets, resolution, resize_image, seed, num_steps_wait, task_onehot=False,
               with_objects=False, cache_one=False):
    faulthandler.enable()
    load = _loader(suite)
    envs, inits, prompts = {}, {}, {}

    def get(j):
        if j not in envs:
            if cache_one:  # keep one simulator per worker (memory); a task switch recreates it, seeded as before
                for k in list(envs):
                    envs.pop(k).close()
            env_cls, bddl, inits[j], prompts[j] = load(suite, task_ids[j])
            envs[j] = env_cls(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
            envs[j].seed(seed + j)
        return envs[j]

    cur = None
    t_sim, n_sim = 0.0, 0

    def obs_of(raw):
        o = process_obs(raw, prompts[cur], resize_image)
        if task_onehot:  # agent-only copy; o["pi0"]["observation/state"] keeps the 8-d robot state
            o["state"] = np.concatenate([o["state"], np.eye(len(task_ids), dtype=np.float32)[cur]])
        if with_objects:  # simulator ground truth for test-time guidance (exp19): object positions, task's objects
            o["objects"] = {key[:-4]: np.asarray(v, np.float32) for key, v in raw.items()
                            if key.endswith("_pos") and not key.startswith("robot")}
            o["interest"] = list(envs[cur].env.obj_of_interest)
        return o
    while True:
        cmd, arg = remote.recv()
        if cmd == "reset":
            g = int(arg)
            cur = int(np.searchsorted(offsets, g, side="right") - 1)
            env = get(cur)
            env.reset()
            obs = env.set_init_state(inits[cur][g - offsets[cur]])
            for _ in range(num_steps_wait):
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            remote.send(obs_of(obs))
        elif cmd == "chunk":
            env, success, n = envs[cur], False, 0
            t0 = time.perf_counter()
            for a in arg:
                obs, _, done, _ = env.step(np.asarray(a, np.float64).tolist())
                n += 1
                if done:
                    success = True
                    break
            t_sim += time.perf_counter() - t0
            n_sim += n
            remote.send((obs_of(obs), n, success))
        elif cmd == "timing":
            remote.send((t_sim, n_sim))
        elif cmd == "close":
            for e in envs.values():
                e.close()
            remote.close()
            return
        else:
            raise ValueError(cmd)


class MultiTaskLiberoVecEnv:
    def __init__(self, n_envs, task_ids, suite="libero_90", seed=0, resolution=256, resize_image=64,
                 num_steps_wait=10, task_onehot=False, with_objects=False, cache_one=False):
        from adsrl_pi0.env_pro import base_suite

        self.n, self.task_ids, self.max_steps = n_envs, list(task_ids), MAX_STEPS[base_suite(suite)]
        self.prompts, self.n_inits = _task_meta(suite, self.task_ids)
        self.offsets = np.concatenate([[0], np.cumsum(self.n_inits)[:-1]]).astype(np.int64)
        self.n_init_states = int(sum(self.n_inits))
        self.prompt = " | ".join(self.prompts)
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_mt_worker, args=(child, suite, self.task_ids, self.offsets, resolution,
                                                     resize_image, seed + 1000 * i, num_steps_wait, task_onehot,
                                                     with_objects, cache_one),
                            daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def task_index(self, g):
        """Position in task_ids of global init index g."""
        return int(np.searchsorted(self.offsets, int(g), side="right") - 1)

    def eval_indices(self, eval_episodes, deterministic):
        """det: every init state of every task once; stoch: eval_episodes per task, cycling its init states."""
        if deterministic:
            return list(range(self.n_init_states))
        return [int(self.offsets[t] + i % self.n_inits[t]) for i in range(eval_episodes) for t in range(len(self.task_ids))]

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
            print(f"[MultiTaskLiberoVecEnv] EOFError from worker {i} (pid {p.pid}): alive={p.is_alive()} "
                  f"exitcode={p.exitcode}", flush=True)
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
