"""exp33 / exp34 robotics, second VLA: when does GR00T N1.5's flow action head commit to the prompt? (RoboCasa365)

Every policy call samples the action chunk with GR00T's own 4-step Euler flow sampler
(flow_matching_action_head.get_action; t = 0 is noise, x_{j+1} = x_j + v_j / 4), but the vision-language features
come from prompt A for flow steps j < k and from the real instruction for j >= k (the image and state are the real
ones throughout). k = 0 is the unmodified policy; k = 4 runs on prompt A alone. Prompts A:
  vague     "Do the task." (no object, no verb: the noise and the scene must pick the behaviour)
  opposite  the instruction with its verb inverted (Open <-> Close, Turn on <-> Turn off, start <-> stop button):
            same object, opposite intention.
Outcome: task success per episode (the env's success flag, as in the base screen), by (condition, k, task).
This is the outcome-level swap curve of exp34's pi0.5 rollouts (prompt A before flow step k, real prompt after it),
for a flow head with 4 steps instead of 10.

Differences from the base screen (gr00t_robocasa_eval.py): the policy runs in-process (no zmq server: the server only
forwards the same obs dict), the episode loop is run_simulation's with env.reset(seed=...) so conditions see the same
first scenes, and the per-call noise comes from a torch generator seeded per (task, condition seed) instead of the
global RNG. A finished (condition, task) has stats.json and is skipped on rerun (requeue-safe).
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from robocasa.utils.dataset_registry_utils import get_task_horizon
from transformers.feature_extraction_utils import BatchFeature

from gr00t.eval.simulation import MultiStepConfig, SimulationConfig, SimulationInferenceClient, VideoConfig
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import COMPUTE_DTYPE, Gr00tPolicy, squeeze_dict_values, unsqueeze_dict_values

LANG_KEY = "annotation.human.task_description"
VAGUE = "Do the task."
OPPOSITE = [("Open ", "Close "), ("Close ", "Open "), ("Turn on ", "Turn off "), ("Turn off ", "Turn on "),
            ("start button", "stop button"), ("stop button", "start button")]


def opposite(instr):
    for a, b in OPPOSITE:
        if a in instr:
            return instr.replace(a, b, 1)
    raise ValueError(f"no opposite verb in instruction {instr!r}")


@torch.no_grad()
def swap_action(head, bb_a, bb_b, action_input, k, generator):
    """GR00T FlowMatchingActionHead.get_action with prompt A's backbone output for steps t < k and B's from k on.
    Line-for-line the upstream loop otherwise (k = 0 with the same noise reproduces it)."""
    # process_backbone_output overwrites backbone_features in place: process each distinct output once (k = 0 passes
    # the same object twice; processing it twice applied vlln + self-attention twice: OpenDrawer base 0/50, 2026-12-17)
    vl_b = head.process_backbone_output(bb_b).backbone_features
    vl = [vl_b if bb_a is bb_b else head.process_backbone_output(bb_a).backbone_features, vl_b]
    embodiment_id = action_input.embodiment_id
    state_features = head.state_encoder(action_input.state, embodiment_id)
    batch_size, device = vl[1].shape[0], vl[1].device
    actions = torch.randn(size=(batch_size, head.config.action_horizon, head.config.action_dim), generator=generator,
                          device=device).to(vl[1].dtype)
    num_steps = head.num_inference_timesteps
    dt = 1.0 / num_steps
    for t in range(num_steps):
        vl_embs = vl[0] if t < k else vl[1]
        t_discretized = int(t / float(num_steps) * head.num_timestep_buckets)
        timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
        action_features = head.action_encoder(actions, timesteps_tensor, embodiment_id)
        if head.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            action_features = action_features + head.position_embedding(pos_ids).unsqueeze(0)
        future_tokens = head.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        model_output = head.model(hidden_states=sa_embs, encoder_hidden_states=vl_embs, timestep=timesteps_tensor)
        pred = head.action_decoder(model_output, embodiment_id)
        actions = actions + dt * pred[:, -head.action_horizon:]
    return BatchFeature(data={"action_pred": actions})


class SwapPolicy(Gr00tPolicy):
    """Gr00tPolicy whose get_action uses prompt A (self.prompt_a(instr)) before flow step self.k."""

    k, prompt_a, generator = 0, None, None

    def get_action(self, observations):
        obs = observations.copy()
        is_batch = self._check_state_is_batched(obs)
        if not is_batch:
            obs = unsqueeze_dict_values(obs)
        obs = {key: v if isinstance(v, np.ndarray) else np.array(v) for key, v in obs.items()}
        obs_a = dict(obs)
        obs_a[LANG_KEY] = np.array([self.prompt_a(str(s)) for s in obs[LANG_KEY].reshape(-1)]).reshape(
            obs[LANG_KEY].shape)
        model = self.model
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
            bb_in_b, action_in = model.prepare_input(self.apply_transforms(obs))
            bb_in_a, _ = model.prepare_input(self.apply_transforms(obs_a))
            bb_b = model.backbone(bb_in_b)
            bb_a = model.backbone(bb_in_a) if self.k > 0 else bb_b
            out = swap_action(model.action_head, bb_a, bb_b, action_in, self.k, self.generator)
        action = self._get_unnormalized_action(out["action_pred"].float())
        return action if is_batch else squeeze_dict_values(action)


def run_episodes(policy, config, seed):
    """GR00T's SimulationInferenceClient.run_simulation, with a seeded reset, in-process policy calls and per-episode
    instructions recorded."""
    env = SimulationInferenceClient.setup_environment(None, config)
    successes, langs = [], []
    current = [False] * config.n_envs
    obs, _ = env.reset(seed=seed)
    lang_now = [str(s) for s in np.array(obs[LANG_KEY]).reshape(-1)]
    while len(successes) < config.n_episodes:
        actions = policy.get_action(obs)
        obs, _, terminations, truncations, infos = env.step(actions)
        for i in range(config.n_envs):
            current[i] |= bool(infos["success"][i][0])
            if terminations[i] or truncations[i]:
                successes.append(current[i])
                langs.append(lang_now[i])
                current[i] = False
        lang_now = [str(s) for s in np.array(obs[LANG_KEY]).reshape(-1)]
    env.close()
    return successes[: config.n_episodes], langs[: config.n_episodes]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", required=True,
                   help="base, or vague<k> / opposite<k> with k in 1..4 (prompt A for flow steps j < k)")
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--n_action_steps", type=int, default=16)
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--split", default="target")
    args = p.parse_args()

    cfg = DATA_CONFIG_MAP["panda_omron"]
    policy = SwapPolicy(model_path=args.model_path, modality_config=cfg.modality_config(),
                        modality_transform=cfg.transform(), embodiment_tag="new_embodiment", denoising_steps=4)
    for task in args.tasks:
        for cond in args.conditions:
            out = os.path.join(args.out_dir, task, cond)
            if os.path.exists(os.path.join(out, "stats.json")):
                print(f"{task} {cond}: done already, skipping", flush=True)
                continue
            m = re.fullmatch(r"(base)|(vague|opposite)(\d)", cond)
            kind, k = ("base", 0) if m.group(1) else (m.group(2), int(m.group(3)))
            policy.k = k
            policy.prompt_a = {"base": lambda s: s, "vague": lambda s: VAGUE, "opposite": opposite}[kind]
            ti = args.tasks.index(task)
            policy.generator = torch.Generator(device="cuda").manual_seed(args.seed * 1000 + ti)
            config = SimulationConfig(env_name=f"robocasa/{task}", split=args.split, n_episodes=args.n_episodes,
                                      n_envs=args.n_envs, video=VideoConfig(video_dir=None),
                                      multistep=MultiStepConfig(n_action_steps=args.n_action_steps,
                                                                max_episode_steps=get_task_horizon(task)))
            t0 = time.time()
            succ, langs = run_episodes(policy, config, seed=args.seed * 1000 + ti)
            stats = dict(task=task, condition=cond, kind=kind, k=k, split=args.split, model_path=args.model_path,
                         num_episodes=len(succ), success_rate=float(np.mean(succ)), successes=[bool(s) for s in succ],
                         instructions=langs, prompts_a=[policy.prompt_a(s) for s in langs],
                         seconds=time.time() - t0)
            os.makedirs(out, exist_ok=True)
            tmp = os.path.join(out, "stats.json.tmp")
            with open(tmp, "w") as f:
                json.dump(stats, f, indent=2)
            os.replace(tmp, os.path.join(out, "stats.json"))
            print(f"[result] {task} {cond} sr={stats['success_rate']:.3f} n={len(succ)} "
                  f"{stats['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
