"""exp36: base pi0.5 success on LIBERO-Plus camera-viewpoint and robot-initial-state tasks (no steering).

Mode `variants` (the LIBERO-Plus protocol, num_trials_per_task = 1): every chosen perturbed task once, from its base
task's init state 0. Mode `tasks`: chosen variants, each over init states 0..episodes-1 (a candidate steering task).
Base sampling as in exp17's screens: k = 0, x ~ N(0, I) of shape (H, 32), query_freq 10, openpi's 10-step settle.
Writes one row per episode (variant, category, level, init state, success, steps).

  python scripts/exp36/plus_screen.py --suite libero_spatial --per_level 20 --out <csv>
  python scripts/exp36/plus_screen.py --check --suite libero_spatial     (robot-init / camera sanity check, no policy)
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import adsrl_pi0  # noqa: E402

adsrl_pi0.setup_env()

import numpy as np  # noqa: E402

CATEGORIES = ("Camera Viewpoints", "Robot Initial States")


def choose(suite, per_level, seed):
    """Up to per_level tasks per (category, difficulty level), seeded; all of them when per_level <= 0."""
    from adsrl_pi0.env_plus import classification

    rng = np.random.default_rng(seed)
    out = []
    for cat in CATEGORIES:
        for lvl in range(1, 6):
            group = [t for t in classification(suite) if t["category"] == cat and t["difficulty_level"] == lvl]
            if per_level > 0 and len(group) > per_level:
                group = [group[i] for i in sorted(rng.choice(len(group), per_level, replace=False))]
            out += group
    return out


def check(suite):
    """Do the perturbations reach the episode start? For one base task: the plain task, a robot-init variant and a
    camera variant, after set_init_state (and, for the robot variant, after env_plus.apply_robot_init)."""
    from adsrl_pi0.env_plus import (apply_robot_init, base_name, classification, import_plus, load_variant,
                                    robot_variant)

    _, env_cls = import_plus()
    tasks = classification(suite)
    robot = next(t["name"] for t in tasks if t["category"] == "Robot Initial States" and t["difficulty_level"] == 5)
    base = base_name(robot)
    cams = [t["name"] for t in tasks if t["category"] == "Camera Viewpoints" and base_name(t["name"]) == base]
    plain = base + "_view_0_0_100_0_0_initstate_0"
    res = {}
    for tag, name in (("plain", plain), ("robot", robot), ("camera", cams[-1])):
        bddl, init_states, prompt = load_variant(suite, name)
        env = env_cls(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        env.seed(0)
        env.reset()
        jidx = env.env.robots[0]._ref_joint_pos_indexes
        obs = env.set_init_state(init_states[0])
        q_init = np.array(env.env.sim.data.qpos[jidx])
        if robot_variant(name):
            obs = apply_robot_init(env)
        q = np.array(env.env.sim.data.qpos[jidx])
        res[tag] = (q, obs["agentview_image"].astype(np.float32))
        print(f"{tag}: {name}\n  prompt {prompt!r}\n  qpos after set_init_state {np.round(q_init, 3)}\n"
              f"  qpos at episode start {np.round(q, 3)}", flush=True)
        env.close()
    for tag in ("robot", "camera"):
        print(f"{tag} vs plain (same base task, init state 0): max |dq| {np.abs(res[tag][0] - res['plain'][0]).max():.3f}, "
              f"mean |d image| {np.abs(res[tag][1] - res['plain'][1]).mean():.1f}", flush=True)


OBS_FORMAT = {"pi05": "pi0", "smolvla": "smolvla"}


def load_policy(model):
    if model == "smolvla":
        from adsrl_smolvla.policy import SteeredSmolVLA

        return SteeredSmolVLA.load_model()
    from adsrl_pi0.sampler import SteeredPi0

    return SteeredPi0.load_model("pi05")


def parity(pol, venv, rng):
    """SmolVLA: steered sampler at k = 0 with w = x_T vs lerobot's sample_actions(noise=x_T), on the first n_envs
    episode starts; also that steering at k = 5 with a fresh w changes the chunk (the steering reaches the output)."""
    import torch

    obs = [o["pi0"] for o in venv.reset(list(range(venv.n)), list(range(venv.n)))]
    b = len(obs)
    x_T = rng.standard_normal((b, pol.horizon, pol.action_dim)).astype(np.float32)
    ours, _ = pol.sample_normalized(obs, x_T, np.zeros(b), x_T)
    with torch.no_grad():
        ref = pol.policy.model.sample_actions(*pol.prepare(obs), noise=torch.from_numpy(x_T).to(pol.device))
    ref = ref.float().cpu().numpy()
    w = rng.standard_normal(x_T.shape).astype(np.float32)
    k5, _ = pol.sample_normalized(obs, x_T, np.full(b, 5), w)
    k0w, _ = pol.sample_normalized(obs, x_T, np.zeros(b), w)
    print(f"parity k0 (w = x_T) vs lerobot sample_actions: max |diff| {np.abs(ours - ref).max():.2e} "
          f"(scale {np.abs(ref).max():.2f}); k5 fresh w vs plain: mean |diff| {np.abs(k5 - ours)[..., :7].mean():.3f}; "
          f"k0 fresh w vs plain: {np.abs(k0w - ours)[..., :7].mean():.3f}", flush=True)
    assert np.abs(ours - ref).max() < 1e-3 * max(1.0, np.abs(ref).max()), "steered k0 != lerobot sample_actions"
    acts = pol.infer(obs[:2], x_T[:2], np.zeros(2), x_T[:2])
    print("env actions (B, H, 7):", acts.shape, "first step", np.round(acts[0, 0], 3), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--per_level", type=int, default=20, help="tasks per (category, level); <= 0: all")
    p.add_argument("--variants", nargs="*", default=None, help="mode tasks: these variants over --episodes states")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--n_envs", type=int, default=12)
    p.add_argument("--query_freq", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true")
    p.add_argument("--model", choices=["pi05", "smolvla"], default="pi05")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.check:
        check(a.suite)
        return

    from adsrl_pi0.env_plus import PlusLiberoVecEnv, classification
    from adsrl_pi0.rollout import run_episodes

    meta = {t["name"]: t for t in classification(a.suite)}
    if a.variants:
        episodes = [(v, i) for v in a.variants for i in range(a.episodes)]
    else:
        episodes = [(t["name"], 0) for t in choose(a.suite, a.per_level, a.seed)]
    done = set()
    if os.path.exists(a.out):
        done = {(r["variant"], int(r["init_idx"])) for r in csv.DictReader(open(a.out))}
    todo = [i for i, e in enumerate(episodes) if e not in done]
    print(f"{len(episodes)} episodes, {len(todo)} to run", flush=True)
    if not todo:
        return

    t0 = time.time()
    pi0 = load_policy(a.model)
    print(f"loaded {a.model} in {time.time() - t0:.0f}s", flush=True)
    venv = PlusLiberoVecEnv(a.n_envs, a.suite, episodes, seed=a.seed, obs_format=OBS_FORMAT[a.model])
    rng = np.random.default_rng(a.seed)
    if a.parity:
        parity(pi0, venv, rng)
        venv.close()
        return

    def act_fn(batch):
        B = batch["state"].shape[0]
        return np.zeros(B, np.int32), rng.standard_normal((B, pi0.horizon, 32)).astype(np.float32), None

    fields = ["suite", "variant", "category", "level", "init_idx", "success", "steps", "seconds"]
    new = not os.path.exists(a.out)
    for s in range(0, len(todo), 4 * a.n_envs):  # flush rows every few batches (requeue-safe)
        part = todo[s:s + 4 * a.n_envs]
        t1 = time.time()
        eps, _ = run_episodes(venv, pi0, part, act_fn, a.query_freq, rng)  # as base_eval noise=full
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
                new = False
            for e in eps:
                v, i = episodes[e.init_idx]
                m = meta.get(v, {"category": "Unperturbed", "difficulty_level": 0})  # plain twins: not in the classification
                w.writerow(dict(suite=a.suite, variant=v, category=m["category"], level=m["difficulty_level"],
                                init_idx=i, success=int(e.success), steps=e.steps,
                                seconds=round((time.time() - t1) / len(eps), 1)))
        print(f"{s + len(part)}/{len(todo)} done, batch success {np.mean([e.success for e in eps]):.2f} "
              f"({time.time() - t1:.0f}s)", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
