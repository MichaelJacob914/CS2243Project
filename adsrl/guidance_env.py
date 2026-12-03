"""Robomimic env workers for test-time guidance (exp20): seeded resets (the same init state for every condition), one
action chunk per call with early stop on success, and simulator ground truth (end-effector and object positions).

Policies (GUIDE_TASKS): DPPO diffusion MLPs loaded with scripts/exp15/tasks.load_policy; observation keys and
normalization as in their DSRL configs (cfg/adsrl/<env>.yaml). Each task lists its arms as (end-effector key, target
key, action position dims); the target is the object the arm must grasp first, and the arm's attractor turns off once
that object is lifted LIFT m above its initial height.
"""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

LIFT = 0.03
DPPO_LOG = os.environ.get("EXP15_DPPO_LOG", "/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/log")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS1 = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
KEYS2 = KEYS1[:3] + ["robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "object"]
GUIDE_TASKS = {
    # name: policy (exp15 tasks.py), DDIM steps K (as in DSRL), env, obs keys, chunk H, max steps, arms
    "can": dict(policy="can", K=8, env="can", keys=KEYS1, H=4, max_steps=300,
                arms=[("robot0_eef_pos", "Can_pos", [0, 1, 2])]),
    "square": dict(policy="square", K=8, env="square", keys=KEYS1, H=4, max_steps=400,
                   arms=[("robot0_eef_pos", "SquareNut_pos", [0, 1, 2])]),
    "transport": dict(policy="transport", K=20, env="transport", keys=KEYS2, H=8, max_steps=800,
                      arms=[("robot0_eef_pos", "lid_handle_pos", [0, 1, 2]), ("robot1_eef_pos", "trash_pos", [7, 8, 9])]),
    "td20": dict(policy="transport_pre_diffusion_mlp_ta8_td20@8000", K=20, env="transport", keys=KEYS2, H=8,
                 max_steps=800,
                 arms=[("robot0_eef_pos", "lid_handle_pos", [0, 1, 2]), ("robot1_eef_pos", "trash_pos", [7, 8, 9])]),
}


def normalization(env_name):
    return np.load(f"{DPPO_LOG}/robomimic/{env_name}/normalization.npz")


def _worker(remote, task):
    import sys

    sys.path[:0] = [os.path.join(REPO, "dsrl"), os.path.join(REPO, "dsrl", "dppo")]
    from env_utils import make_robomimic_env

    spec = GUIDE_TASKS[task]
    env = make_robomimic_env(env=spec["env"], normalization_path=f"{DPPO_LOG}/robomimic/{spec['env']}/normalization.npz",
                             low_dim_keys=spec["keys"], dppo_path=os.path.join(REPO, "dsrl", "dppo"))
    rs = env.env.env  # RobomimicLowdimWrapper -> robomimic EnvRobosuite -> robosuite env
    needed = sorted({k for arm in spec["arms"] for k in arm[:2]})

    def positions():
        od = rs._get_observations(force_update=True)
        return {k: np.asarray(od[k], np.float32).copy() for k in needed}

    while True:
        cmd, arg = remote.recv()
        if cmd == "reset":
            obs = env.reset(options={"seed": int(arg)})
            remote.send((obs["state"].astype(np.float32), positions()))
        elif cmd == "chunk":
            success, n = False, 0
            for a in arg:
                obs, r, _, _ = env.step(np.asarray(a, np.float64))
                n += 1
                if r > 0:
                    success = True
                    break
            remote.send((obs["state"].astype(np.float32), positions(), n, success))
        elif cmd == "keys":
            remote.send(sorted(rs._get_observations(force_update=True).keys()))
        elif cmd == "close":
            remote.close()
            return
        else:
            raise ValueError(cmd)


class GuideVecEnv:
    """n robomimic env workers; reset(ids, seeds) -> [(obs, pos)], step_chunk(ids, chunks) -> [(obs, pos, n, success)]."""

    def __init__(self, task, n):
        self.task, self.n, self.spec = task, n, GUIDE_TASKS[task]
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, task), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def _call(self, ids, cmd, args):
        for i, a in zip(ids, args):
            self.remotes[i].send((cmd, a))
        return [self.remotes[i].recv() for i in ids]

    def reset(self, ids, seeds):
        return self._call(ids, "reset", seeds)

    def step_chunk(self, ids, chunks):
        return self._call(ids, "chunk", chunks)

    def keys(self):
        return self._call([0], "keys", [None])[0]

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=10)
