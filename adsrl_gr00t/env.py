"""RoboCasa365 environments for GR00T steering, one per worker process, executing whole action chunks.

Episode protocol (as the exp33 screen, gr00t.eval.simulation.run_simulation): RoboCasa's gym env
(`robocasa/<task>`, enable_render=True), at most get_task_horizon(task) env steps, success = the env's success flag at
any step. Differences: the episode ends at the first successful step (DSRL's terminal transition), the reset is seeded
(RoboCasaGymEnv.reset(seed) seeds the scene sampler, env.rng), and the chunk runs step by step here instead of through
GR00T's MultiStepWrapper. With observation_indices [0] the policy input is the latest frame and state with a leading
time axis of 1, which is what MultiStepWrapper._get_obs returns for delta index 0.
"""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import time

import numpy as np

LANG_KEY = "annotation.human.task_description"


def policy_obs(obs):
    """RoboCasaGymEnv obs -> one GR00T policy input (video (1, H, W, 3), state (1, d), instruction string)."""
    out = {}
    for k, v in obs.items():
        if k.startswith("video.") or k.startswith("state."):
            out[k] = np.asarray(v)[None]
    out[LANG_KEY] = str(obs[LANG_KEY])
    return out


def object_in_base_frame(kitchen, name: str):
    """Position of object `name` in the mobile base's frame (the frame of state.end_effector_position_relative and of
    the arm's delta end-effector actions, OSC input_ref_frame "base"), and its world height. Same transform as
    robosuite's base_to_eef_pos sensor (mobile_robot.py): the base "center" site's pose."""
    sim, robot = kitchen.sim, kitchen.robots[0]
    site = sim.model.site_name2id(robot.robot_model.base.correct_naming("center"))
    obj = np.array(sim.data.body_xpos[kitchen.obj_body_id[name]])
    base_pos, base_mat = np.array(sim.data.site_xpos[site]), np.array(sim.data.site_xmat[site]).reshape(3, 3)
    return base_mat.T @ (obj - base_pos), float(obj[2])


def _worker(remote, task: str, split: str):
    faulthandler.enable()
    import gymnasium as gym
    import robocasa  # noqa: F401  (registers robocasa/<task>)
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    env = gym.make(f"robocasa/{task}", split=split, enable_render=True)
    remote.send(get_task_horizon(task))
    t_sim, n_sim = 0.0, 0
    while True:
        cmd, arg = remote.recv()
        if cmd == "reset":
            obs, _ = env.reset(seed=int(arg))
            remote.send(policy_obs(obs))
        elif cmd == "chunk":  # arg: dict key -> (L, d); runs until success or L steps
            actions = arg
            length = len(next(iter(actions.values())))
            success, n = False, 0
            t0 = time.perf_counter()
            for i in range(length):
                obs, _, _, _, info = env.step({k: np.asarray(v[i]) for k, v in actions.items()})
                n += 1
                if info["success"]:
                    success = True
                    break
            t_sim += time.perf_counter() - t0
            n_sim += n
            remote.send((policy_obs(obs), n, success))
        elif cmd == "where":  # arg: object name -> (its position in the robot base frame (3,), its world z)
            remote.send(object_in_base_frame(env.unwrapped.env, arg))
        elif cmd == "timing":
            remote.send((t_sim, n_sim))
        elif cmd == "close":
            env.close()
            remote.close()
            return
        else:
            raise ValueError(cmd)


class RoboCasaVecEnv:
    """n RoboCasa envs of one task, each in its own process. The caller does the episode bookkeeping."""

    def __init__(self, n_envs: int, task: str, split: str = "target"):
        ctx = mp.get_context("spawn")
        self.n = n_envs
        self.remotes, self.procs = [], []
        for _ in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, task, split), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        horizons = [self._recv(i) for i in range(n_envs)]
        self.max_steps = horizons[0]

    def _recv(self, i):
        try:
            return self.remotes[i].recv()
        except EOFError:
            p = self.procs[i]
            p.join(timeout=5)
            print(f"[RoboCasaVecEnv] worker {i} died (pid {p.pid}, exitcode {p.exitcode})", flush=True)
            raise

    def reset(self, ids, seeds):
        for i, s in zip(ids, seeds, strict=True):
            self.remotes[i].send(("reset", int(s)))
        return [self._recv(i) for i in ids]

    def step_chunk(self, ids, actions):
        """actions: list of dicts key -> (L_i, d). Returns list of (obs, n_steps, success)."""
        for i, a in zip(ids, actions, strict=True):
            self.remotes[i].send(("chunk", a))
        return [self._recv(i) for i in ids]

    def where(self, ids, name: str):
        """[(object position in the robot base frame (3,), world z)] of object `name` in envs `ids`."""
        for i in ids:
            self.remotes[i].send(("where", name))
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
