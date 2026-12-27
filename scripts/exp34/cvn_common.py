"""exp34 robotics helpers shared by the pi0.5 and SmolVLA prompt-vs-noise measurements (numpy only): scene prompts on
LIBERO-Object, the intended-object read-out of a chunk, and the resumable CSV writer."""
import csv
import os
import re

import numpy as np

VAGUE = "pick up the object and place it in the basket"
QUERY_FREQ, N_REAL, LIFT = 10, 7, 0.03


def name_of(key):
    return re.sub(r"_\d+$", "", key).replace("_", " ")


def scene_prompts(obs):
    """{object key: prompt} for every graspable object in the scene, built from the real prompt by replacing the
    instructed object's name; objects whose name is not in the real prompt's form are skipped (logged)."""
    real, instr = obs["pi0"]["prompt"], obs["interest"][0]
    objs = sorted(o for o in obs["objects"] if "basket" not in o and not o.endswith("_to_robot0_eef"))
    if name_of(instr) not in real:
        raise ValueError(f"instructed name {name_of(instr)!r} not in prompt {real!r}")
    return {o: real.replace(name_of(instr), name_of(o)) for o in objs}, instr


def intended(env_actions, obs, objs):
    """Index into objs of the object whose direction from the end effector best matches the executed chunk's
    cumulative xyz displacement (LIBERO actions are end-effector deltas)."""
    d = env_actions[:, :QUERY_FREQ, :3].sum(1)
    eef = np.asarray(obs["state"][:3])
    dirs = np.stack([np.asarray(obs["objects"][o][:3]) - eef for o in objs])
    cos = (d @ dirs.T) / (np.linalg.norm(d, axis=1, keepdims=True) * np.linalg.norm(dirs, axis=1)[None] + 1e-9)
    return cos.argmax(1)


def entropy(idx):
    _, c = np.unique(idx, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def flat(a):
    return a[:, :QUERY_FREQ, :N_REAL].reshape(len(a), -1)


class Writer:
    FIELDS = ["measure", "condition", "task", "init", "rep", "instr", "n_objects", "prompt", "k", "value", "value2",
              "value3", "first_lifted"]

    def __init__(self, path, done_key):
        new = not os.path.exists(path)
        self.done = set()
        if not new:
            with open(path) as f:
                self.done = {done_key(r) for r in csv.DictReader(f)}
        self.fh = open(path, "a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()

    def writerow(self, r):
        self.w.writerow(r)
