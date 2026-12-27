"""Evaluate GR00T N1.5 on RoboCasa365 tasks (exp33 base screen).

Thin wrapper around the robocasa-benchmark fork's scripts/run_eval.py: same policy
(Gr00tPolicy, denoising_steps=4, data_config panda_omron, embodiment new_embodiment),
same SimulationInferenceClient, horizon and n_action_steps, run in one process
(server thread + client). Differences from run_eval.py:
  * --tasks selects individual env names (or --task_set + --max_tasks);
  * results go to --out_dir (run_eval.py defaults to writing inside the checkpoint);
  * per-episode successes are stored next to the success rate;
  * an exception in a task is re-raised instead of being printed and skipped.
"""
import argparse
import json
import os
import socket
import threading
import time

import numpy as np
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon

from gr00t.eval.robot import RobotInferenceServer
from gr00t.eval.simulation import (
    MultiStepConfig,
    SimulationConfig,
    SimulationInferenceClient,
    VideoConfig,
)
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy


def serve(model_path, data_config, embodiment_tag, port, denoising_steps):
    cfg = DATA_CONFIG_MAP[data_config]
    policy = Gr00tPolicy(
        model_path=model_path,
        modality_config=cfg.modality_config(),
        modality_transform=cfg.transform(),
        embodiment_tag=embodiment_tag,
        denoising_steps=denoising_steps,
    )
    # time the policy calls, to size GPU vs CPU (simulation) share of an episode
    get_action = policy.get_action

    def timed(obs):
        t0 = time.time()
        out = get_action(obs)
        TIMING["policy_s"] += time.time() - t0
        TIMING["calls"] += 1
        return out

    policy.get_action = timed
    RobotInferenceServer(policy, port=port).run()


TIMING = {"policy_s": 0.0, "calls": 0}


def evaluate(args, env_names):
    client = SimulationInferenceClient(host="localhost", port=args.port)
    client.get_modality_config()  # blocks until the server answers
    for env_name in env_names:
        out = os.path.join(args.out_dir, args.split, env_name)
        stats_path = os.path.join(out, "stats.json")
        if os.path.exists(stats_path):
            print(f"{env_name}: done already, skipping")
            continue
        config = SimulationConfig(
            env_name=f"robocasa/{env_name}",
            split=args.split,
            n_episodes=args.n_episodes,
            n_envs=args.n_envs,
            video=VideoConfig(video_dir=os.path.join(out, "videos") if args.video else None),
            multistep=MultiStepConfig(
                n_action_steps=args.n_action_steps, max_episode_steps=get_task_horizon(env_name)
            ),
        )
        t0 = time.time()
        _, successes = client.run_simulation(config)
        successes = [bool(s) for s in successes]
        stats = dict(
            env_name=env_name,
            split=args.split,
            model_path=args.model_path,
            num_episodes=len(successes),
            success_rate=float(np.mean(successes)),
            successes=successes,
            seconds=time.time() - t0,
        )
        os.makedirs(out, exist_ok=True)
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        stats["policy_s"], stats["policy_calls"] = TIMING["policy_s"], TIMING["calls"]
        TIMING.update(policy_s=0.0, calls=0)
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"[timing] {env_name}: {stats['policy_calls']} policy calls, {stats['policy_s']:.0f} s in the policy of "
              f"{stats['seconds']:.0f} s wall", flush=True)
        print(f"[result] {env_name} split={args.split} sr={stats['success_rate']:.3f} "
              f"n={len(successes)} {stats['seconds']/60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", choices=["pretrain", "target"], required=True)
    p.add_argument("--tasks", nargs="*", default=None, help="env names; overrides --task_set")
    p.add_argument("--task_set", nargs="*", default=None)
    p.add_argument("--max_tasks", type=int, default=None)
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--n_envs", type=int, default=5)
    p.add_argument("--n_action_steps", type=int, default=16)
    p.add_argument("--denoising_steps", type=int, default=4)
    p.add_argument("--data_config", default="panda_omron")
    p.add_argument("--embodiment_tag", default="new_embodiment")
    p.add_argument("--port", type=int, default=0, help="0: a free port (shared nodes may hold 5555)")
    p.add_argument("--video", action="store_true")
    args = p.parse_args()

    if args.tasks:
        env_names = list(args.tasks)
    else:
        env_names = [t for s in args.task_set for t in TASK_SET_REGISTRY[s]]
        env_names = list(dict.fromkeys(env_names))[: args.max_tasks]
    print("tasks:", env_names, flush=True)
    if args.port == 0:
        with socket.socket() as sock:
            sock.bind(("", 0))
            args.port = sock.getsockname()[1]

    threading.Thread(
        target=serve,
        args=(args.model_path, args.data_config, args.embodiment_tag, args.port,
              args.denoising_steps),
        daemon=True,
    ).start()
    evaluate(args, env_names)


if __name__ == "__main__":
    main()
