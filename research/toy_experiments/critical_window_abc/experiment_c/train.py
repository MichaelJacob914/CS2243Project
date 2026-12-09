"""Run a single reproducible job. See README; smoke and full jobs have separate seeds."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from environment import Decoder, SEEDS, make_contexts, success
from learner import Learner, BATCH

ROOT = Path(__file__).resolve().parent
WARM = 1024
MAX_N = 65536


def configure(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


class FeatureMap:
    """Crossed arms append equally sized, warm-context-standardized features.

    Both crossed arms charge the same fixed k=2 prefix computation at either
    actuation time. Raw/omission do not compute that extra prefix.
    """
    def __init__(self, mode, warm_obs, device):
        self.mode = mode
        self.crossed = mode in ("duplicate","prefix")
        if self.crossed:
            self.fixed = Decoder(2,device)
            warm_extra = self.extra(warm_obs)
            self.mean = warm_extra.mean(0)
            self.scale = warm_extra.std(0,unbiased=False).clamp_min(1e-8)

    def extra(self, obs):
        prefix = self.fixed.prepare(obs)[:,:2]
        return prefix if self.mode=="prefix" else obs[:,-2:]

    def __call__(self, obs):
        if self.crossed:
            return torch.cat((obs,(self.extra(obs)-self.mean)/self.scale),dim=-1)
        return obs[:,:5] if self.mode=="omit" else obs


def displacements(coeff, base):
    dif = coeff - base
    s = torch.arange(9, device=coeff.device) / 8
    path = .8 * dif[:, :1] * (1 - (2*s-1).abs()) + .25 * dif[:, 1:] * (4*s-3).clamp_min(0)
    return path.square().mean().sqrt().item()


@torch.no_grad()
def evaluate(learner, decoder, obs, prepared, actor_features):
    w = learner.actor(actor_features, deterministic=True)
    action = decoder.decode(prepared, w)
    base = decoder.base(prepared)
    labels = success(obs, action)
    return {
        "J": labels.mean().item(), "base": success(obs, base).mean().item(),
        "saturation": (w.abs() > .99).float().mean().item(),
        "rms_vertex": displacements(action, base),
        "rms_route": (action[:, 0]-base[:, 0]).square().mean().sqrt().item(),
        "rms_endpoint": (.25 * (action[:, 1]-base[:, 1])).square().mean().sqrt().item(),
        "by_task": labels.reshape(8, -1).mean(-1).tolist(),
    }


def write_log(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run(k, seed, arm, bound, mode, horizon, ratio, device, smoke=False):
    configure(seed)
    out = ROOT / ("benchmarks" if smoke else "runs") / (
        f"{device}_k{k}_s{seed}_{arm}{bound:g}_{mode}_n{horizon}_u{ratio}")
    out.mkdir(parents=True, exist_ok=True)
    if not smoke and (out / "final.json").exists():
        return json.loads((out / "final.json").read_text())
    started = clock(device)
    dec = Decoder(k, device, arm, bound)
    dims={"omit":5,"raw":7,"prefix":9,"duplicate":9}
    learner = Learner(device, dim=dims[mode])
    # Prefix-stable design: paired shorter runs use the identical first 32768
    # contexts of the 65536 stream; future *labels* are never computed for replay.
    obs = make_contexts(seed, MAX_N, device)[:horizon]
    prepared = dec.prepare(obs)
    transform = FeatureMap(mode, obs[:WARM], device)
    actor_features = transform(obs)
    eval_obs = make_contexts(SEEDS["curves"], 4096, device, balanced=True)
    eval_prepared = dec.prepare(eval_obs)
    eval_features = transform(eval_obs)
    actions = torch.zeros(horizon, 2, device=device)
    rewards = torch.zeros(horizon, device=device)
    # Common warm actions even across timesteps/actuator definitions; the base
    # trajectory is run from z, never projected into an actor command box.
    warm_z = obs[:WARM, -2:].cpu().double().numpy()
    warm_a = np.column_stack((dec.grid.route(warm_z[:, 0], 0, 20),
                              dec.grid.suffix_e[0] * warm_z[:, 1]))
    actions[:WARM] = torch.as_tensor(warm_a, dtype=torch.float32, device=device)
    setup_seconds = clock(device) - started
    train_time = 0.
    eval_time = 0.
    start_n = 0
    rows = []
    preceding_wall = 0.
    resume_count = 0
    latest = out / "latest.pt"
    if latest.exists() and not smoke:
        state = torch.load(latest, map_location=device, weights_only=True)
        start_n = state["n"]
        learner.restore(state["learner"])
        actions[:start_n] = state["actions"]
        rewards[:start_n] = state["rewards"]
        torch.set_rng_state(state["rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        rows = state["rows"]
        train_time, eval_time = rows[-1]["training_sec"], rows[-1]["evaluation_sec"]
        preceding_wall = state.get("elapsed_sec",train_time+eval_time+rows[-1]["setup_sec"])
        setup_seconds += rows[-1]["setup_sec"]
        resume_count = state.get("resume_count",0)+1
    for n in range(start_n if not rows else start_n + WARM, horizon + 1, WARM):
        tick = clock(device)
        losses = torch.zeros(5, device=device)
        if n == WARM:
            rewards[:WARM] = success(obs[:WARM], actions[:WARM])
        elif n > WARM:
            for i in range(n - WARM, n):
                with torch.no_grad():
                    w = learner.actor(actor_features[i:i+1])[0]
                    actions[i:i+1] = dec.decode(prepared[i:i+1], w)
                    rewards[i:i+1] = success(obs[i:i+1], actions[i:i+1])
                for _ in range(ratio):
                    ix = torch.randint(i + 1, (BATCH,), device=device)
                    iy = torch.randint(i + 1, (BATCH,), device=device)
                    losses += learner.update(obs[ix, :5], actor_features[ix], actions[ix], rewards[ix],
                                             actor_features[iy], obs[iy, :5], prepared[iy], dec)
            losses /= WARM * ratio
        train_time += clock(device) - tick
        tick = clock(device)
        metrics = evaluate(learner, dec, eval_obs, eval_prepared, eval_features)
        eval_time += clock(device) - tick
        qloss, aloss, dloss, alpha, outside = losses.tolist()
        row = dict(k=k, seed=seed, n=n, reward_queries=n, updates=learner.updates,
                   **metrics, positive_replay=rewards[:n].mean().item() if n else None,
                   qa_loss=qloss, actor_loss=aloss, distill_loss=dloss,
                   alpha=alpha if n > WARM else 1., distill_outside=outside if n > WARM else None,
                   training_sec=train_time, evaluation_sec=eval_time, setup_sec=setup_seconds,
                   evaluation_reward_queries=2 * len(eval_obs) * (n // WARM + 1),
                   distill_suffixes=BATCH * learner.updates, collection_suffixes=n,
                   actor_backwards=learner.updates, qa_backwards=learner.updates,
                   qw_backwards=learner.updates, alpha_backwards=learner.updates)
        rows.append(row)
        write_log(out / "curve.csv", rows)
        if not smoke and n and (n % 4096 == 0 or n == horizon):
            checkpoint(latest, dict(n=n, learner=learner.checkpoint(), actions=actions[:n].clone(),
                                    rewards=rewards[:n].clone(), rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                                    elapsed_sec=preceding_wall+clock(device)-started,
                                    resume_count=resume_count,rows=rows))
            if n in (8192, 16384, 32768, 65536):
                checkpoint(out / f"models_{n}.pt", {key: getattr(learner,key).state_dict()
                                                   for key in ("actor", "qa", "qw")})
    result = dict(k=k, seed=seed, device=device, arm=arm, bound=bound, mode=mode,
                  horizon=horizon, ratio=ratio, warm=WARM, dtype="float32", threads=1,
                  setup_sec=setup_seconds, training_sec=train_time, evaluation_sec=eval_time,
                  wall_sec=preceding_wall+clock(device)-started,resume_count=resume_count,torch=str(torch.__version__),
                  cuda=torch.version.cuda, rows=len(rows),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    if not smoke:
        final_obs = make_contexts(SEEDS["final"],4096,device,balanced=True)
        result["untouched"] = evaluate(learner, dec, final_obs, dec.prepare(final_obs), transform(final_obs))
        result["held_out"] = {}
        for tol in (.035,.075):
            geom_obs = make_contexts(SEEDS["geometry"],4096,device,balanced=True,
                                     geometry=(.375,.40,tol),magnitudes=(.20,.35))
            result["held_out"][str(tol)] = evaluate(learner, dec, geom_obs, dec.prepare(geom_obs), transform(geom_obs))
        result["final_reward_queries"] = 3*2*8*4096
    (out / "final.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, choices=[0,2,6,11], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=["native","physical"], default="native")
    p.add_argument("--bound", type=float, default=1.)
    p.add_argument("--mode", choices=["raw","omit","duplicate","prefix"], default="raw")
    p.add_argument("--horizon", type=int, choices=[2048,32768,65536], default=32768)
    p.add_argument("--ratio", type=int, choices=[1,2], default=1)
    p.add_argument("--device", choices=["cpu","cuda"], required=True)
    p.add_argument("--smoke", action="store_true")
    args=p.parse_args()
    print(json.dumps(run(**vars(args)),indent=2),flush=True)
