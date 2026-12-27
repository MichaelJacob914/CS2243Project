"""LIBERO-Plus (github.com/sylvestf/LIBERO-plus) perturbed tasks as a LiberoVecEnv drop-in (exp36).

LIBERO-Plus encodes each perturbed task in its BDDL name, e.g.
  <task>_view_<horizon>_<vertical>_<scale%>_<end_rot>_<end_vertical>_initstate_<robot variant>
(camera viewpoint and robot initial state; benchmark/task_classification.json gives each task's category and level).
Its own env wrapper parses the name: the camera pose and the robot class (Panda<N>, a Panda with another init_qpos).
The task's init states are the BASE task's (benchmark.get_task_init_states strips the suffix).

Like LIBERO-PRO (env_pro.py), each worker imports the clone's own `libero` package from PLUS_ROOT with its own config
dir; the package is never installed into a venv. A clone of the base `libero` package must not be imported in the
same process: workers are spawned, and this module imports neither.

An episode is a (variant, init-state index) pair: `PlusLiberoVecEnv(n, episodes=[(variant, idx), ...])`, and reset
takes indices into that list, so one vector env can run many variants (one trial each, the LIBERO-Plus protocol) or
one variant over its 50 init states (a steering task). A worker rebuilds its env only when the variant changes.
"""

from __future__ import annotations

import faulthandler
import json
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

from adsrl_pi0.env import LIBERO_DUMMY_ACTION, MAX_STEPS, _quat2axisangle, process_obs

PI05_ROOT = os.environ.get("EXP15_PI05_ROOT", "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05")
PLUS_ROOT = os.environ.get("LIBERO_PLUS_ROOT", os.path.join(PI05_ROOT, "LIBERO-plus"))
PLUS_CONFIG = os.environ.get("LIBERO_PLUS_CONFIG", os.path.join(PI05_ROOT, ".liberoplus"))
PKG = os.path.join(PLUS_ROOT, "libero", "libero")
# LIBERO-Plus's env_wrapper imports wand (ImageMagick) and scikit-image at module level (for its sensor-noise tasks).
# The pi0.5 venv has neither; scripts/exp36/plus_screen.sbatch installs exactly these (--no-deps) into DEPS, which is
# appended to sys.path so it can never shadow a venv package.
# exp36 steering tasks (stage-2 base success over 50 init states; pi0.5, then SmolVLA): short names for run names / --suite plus:<name>
TASKS = {
    "obj_r324": ("libero_object", "pick_up_the_bbq_sauce_and_place_it_in_the_basket_view_0_0_100_0_0_initstate_324"),
    "goal_c296": ("libero_goal", "push_the_plate_to_the_front_of_the_stove_view_296_15_100_0_0_initstate_0"),
    # SmolVLA steering tasks (exp36 SmolVLA screen, qf 10): camera .32, robot init .20
    "goal_c59": ("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside_view_59_0_100_0_0_initstate_0"),
    "obj_r412": ("libero_object", "pick_up_the_cream_cheese_and_place_it_in_the_basket_view_0_0_100_0_0_initstate_412"),
}
N_INIT_STATES = 50  # every LIBERO base task ships 50 init states (.pruned_init)
DEPS = os.environ.get("LIBERO_PLUS_DEPS", os.path.join(PI05_ROOT, "liberoplus_pydeps"))


def classification(suite: str):
    """task_classification.json entries of a base suite: dicts with id, name, category, difficulty_level."""
    return json.load(open(os.path.join(PKG, "benchmark", "task_classification.json")))[suite]


def _write_config():
    os.makedirs(PLUS_CONFIG, exist_ok=True)
    cfg = os.path.join(PLUS_CONFIG, "config.yaml")
    if not os.path.exists(cfg):  # the package prompts on stdin when its config is missing
        with open(cfg, "w") as f:
            for key, sub in (("benchmark_root", "."), ("bddl_files", "bddl_files"), ("init_states", "init_files"),
                             ("datasets", "../datasets"), ("assets", "assets")):
                f.write(f"{key}: {os.path.normpath(os.path.join(PKG, sub))}\n")


def import_plus():
    """The clone's (get_libero_path, OffScreenRenderEnv)."""
    os.environ["LIBERO_CONFIG_PATH"] = PLUS_CONFIG
    _write_config()
    if PLUS_ROOT not in sys.path:
        sys.path.insert(0, PLUS_ROOT)
    if DEPS not in sys.path:
        sys.path.append(DEPS)
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    pkg_file = sys.modules["libero.libero"].__file__  # the clone's top `libero` is a namespace package (no __file__)
    assert os.path.realpath(pkg_file).startswith(os.path.realpath(PLUS_ROOT)), pkg_file
    return get_libero_path, OffScreenRenderEnv


def base_name(variant: str) -> str:
    """Base LIBERO task of a perturbed task name (the BDDL / init file the variant starts from)."""
    for sep in ("_view_", "_language_", "_light_"):
        if sep in variant:
            return variant.split(sep)[0]
    return re.sub(r"_(table|tb)_\d+$", "", variant)


def task_language(base: str) -> str:
    """The base task's instruction as base LIBERO / openpi use it (benchmark Task.language, derived from the file name;
    LIBERO-Plus's grab_language_from_filename, non-language branch). Not the BDDL's (:language ...) line, which differs
    for some tasks (e.g. 'Pick the akita black bowl ...' vs 'pick up the black bowl ...')."""
    if base[0].isupper():  # LIBERO-10 / 90: drop the scene prefix
        return " ".join(base[base.find("SCENE") + (8 if "SCENE10" in base else 7):].split("_"))
    return " ".join(base.split("_"))


def robot_variant(variant: str) -> int:
    """N of a robot-initial-state task (`..._initstate_<N>`); 0 = the default Panda."""
    return int(variant.split("_initstate_")[1].split("_")[0])


def apply_robot_init(env):
    """Put the robot back at its own init_qpos after set_init_state (which restores the base task's full MuJoCo state,
    robot joints included, and so erases a Panda<N> variant's start pose). Objects keep the init state's layout."""
    inner = env.env
    robot = inner.robots[0]
    inner.sim.data.qpos[robot._ref_joint_pos_indexes] = robot.init_qpos
    inner.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
    inner.sim.forward()
    inner._update_observables(force=True)
    return inner._get_observations()


def load_variant(suite: str, variant: str):
    """(env kwargs, init states, prompt) of one LIBERO-Plus task. The env wrapper takes the full variant name as its
    BDDL path and strips the view / initstate suffix itself; the prompt and init states are the base task's."""
    import torch

    if "_view_" not in variant or "_initstate_" not in variant:  # layout / language / light / texture / noise variants
        raise NotImplementedError(f"only camera / robot-init variants are supported: {variant}")
    get_libero_path, _ = import_plus()
    base = base_name(variant)
    bddl_dir = os.path.join(get_libero_path("bddl_files"), suite)
    variant_bddl = os.path.join(bddl_dir, variant + ".bddl")
    if not os.path.exists(variant_bddl):  # view / initstate variants have no BDDL file of their own
        variant_bddl = os.path.join(bddl_dir, variant)
    init_states = torch.load(os.path.join(get_libero_path("init_states"), suite, base + ".pruned_init"),
                             weights_only=False)
    prompt = task_language(base)
    return variant_bddl, init_states, prompt


def process_obs_smolvla(obs, prompt: str, resize_image: int) -> dict:
    """Raw LIBERO obs -> process_obs's layout with SmolVLA's inputs under "pi0" (adsrl_smolvla.policy): both cameras
    at render resolution, rotated 180 degrees (lerobot LiberoProcessorStep), state = eef pos, axis-angle, gripper
    qpos (the same 8-d state as openpi's). No openpi_client: the SmolVLA venv has no openpi."""
    import PIL.Image

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate(
        (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)
    pixels = np.array(PIL.Image.fromarray(img).resize((resize_image, resize_image)))
    return {"pi0": {"image": img, "image2": wrist, "state": state, "prompt": prompt}, "pixels": pixels, "state": state}


OBS_FN = {"pi0": process_obs, "smolvla": process_obs_smolvla}


def _plus_worker(remote, suite: str, episodes, resolution: int, resize_image: int, seed: int, num_steps_wait: int,
                 obs_format: str = "pi0", with_objects: bool = False):
    faulthandler.enable()
    _, env_cls = import_plus()
    env, cur, init_states, prompt = None, None, None, None
    t_sim, n_sim = 0.0, 0

    def process(raw, prompt, resize_image):
        o = OBS_FN[obs_format](raw, prompt, resize_image)
        if with_objects:  # simulator ground truth, as env_multitask's (exp34): object positions, task's objects
            o["objects"] = {key[:-4]: np.asarray(v, np.float32) for key, v in raw.items()
                            if key.endswith("_pos") and not key.startswith("robot")}
            o["interest"] = list(env.env.obj_of_interest)
        return o

    while True:
        cmd, arg = remote.recv()
        if cmd == "reset":
            variant, idx = episodes[int(arg)]
            if variant != cur:
                if env is not None:
                    env.close()
                bddl, init_states, prompt = load_variant(suite, variant)
                env = env_cls(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
                env.seed(seed)
                cur = variant
            env.reset()
            obs = env.set_init_state(init_states[int(idx) % len(init_states)])
            if robot_variant(variant):
                obs = apply_robot_init(env)
            for _ in range(num_steps_wait):
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            remote.send(process(obs, prompt, resize_image))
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
            remote.send((process(obs, prompt, resize_image), n, success))
        elif cmd == "timing":
            remote.send((t_sim, n_sim))
        elif cmd == "close":
            if env is not None:
                env.close()
            remote.close()
            return
        else:
            raise ValueError(cmd)


class PlusLiberoVecEnv:
    """Same interface as adsrl_pi0.env.LiberoVecEnv; reset(ids, idx) starts episode idx of `episodes`."""

    def __init__(self, n_envs: int, suite: str, episodes, seed: int = 0, resolution: int = 256,
                 resize_image: int = 64, num_steps_wait: int = 10, obs_format: str = "pi0", with_objects: bool = False):
        """obs_format: "pi0" (openpi inputs, adsrl_pi0.env.process_obs) or "smolvla" (process_obs_smolvla).
        with_objects: obs also carry "objects" (simulator positions) and "interest" (the task's objects)."""
        ctx = mp.get_context("spawn")
        self.n = n_envs
        self.max_steps = MAX_STEPS[suite]
        self.episodes = [(str(v), int(i)) for v, i in episodes]
        self.n_init_states = len(self.episodes)
        variants = {v for v, _ in self.episodes}  # one task: its prompt is known before the first reset
        self.prompt = task_language(base_name(variants.pop())) if len(variants) == 1 else None
        self.remotes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_plus_worker, args=(child, suite, self.episodes, resolution, resize_image,
                                                       seed + 1000 * i, num_steps_wait, obs_format, with_objects),
                            daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def reset(self, ids, init_idx):
        for i, s in zip(ids, init_idx, strict=True):
            self.remotes[i].send(("reset", int(s)))
        obs = [self._recv(i) for i in ids]
        self.prompt = obs[0]["pi0"]["prompt"]
        return obs

    def _recv(self, i):
        try:
            return self.remotes[i].recv()
        except EOFError:
            p = self.procs[i]
            p.join(timeout=5)
            print(f"[PlusLiberoVecEnv] EOFError from worker {i} (pid {p.pid}): alive={p.is_alive()} "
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
