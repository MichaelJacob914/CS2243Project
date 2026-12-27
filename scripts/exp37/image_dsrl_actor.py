"""exp37 (agenda item 5): a learned noise actor at flow step k for DiT-XL/2 (design: exp_37_image_dsrl_actor_2026-12-21.md).

One exp30 NoiseActor per k maps (z_k, class) to a bounded delta; the injected noise is the variance-preserving residual
w = normalize(w_base + delta), so delta = 0 is the unsteered re-noised sample (exp32 `renoise`). Trained by black-box
group-normalized REINFORCE on PickScore("a photo of a <class>") over ImageNet classes outside exp32's 100 evaluation
classes (no gradient through DiT, VAE or the reward), then evaluated deterministically (delta = mu) on exp32's 100
classes with exp32's own noises (z0 seed 1000 + class; w_base = the first step-k candidate, seed 20000 + class*100 + k),
so each row pairs with exp32's base / renoise / bon / nopt rows of the same item. --trainer grad instead trains the same
actor by reward gradients through the chain (train_k_grad: amortized noise optimization, deterministic policy).

Outputs in --out: actor_k<k>.pt (final weights), train_k<k>.csv (per update: mean / std reward, |mu|), eval.csv
(per k, item and arm: PickScore and the held-out monitors). Arms: renoise (delta = 0), actor (mu), explore
(sigma * eps) and actor_stoch (mu + sigma * eps). Requeue-safe: a k with all arms evaluated is skipped, a saved actor is
loaded instead of retrained, and training restarts from scratch for a k without a saved actor.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp32"))
sys.path.insert(0, os.path.join(HERE, "..", "exp30"))
from models import load_model  # noqa: E402
from rewards import load_rewards  # noqa: E402
from run_bench import DATA, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from run_image_dsrl import NoiseActor  # noqa: E402

EVAL_SEED = 32  # exp32 load_items: sorted(random.Random(32).sample(range(1000), 100))


def on_manifold(w_base, delta):
    """exp30b's variance-preserving residual: delta = 0 gives w_base exactly."""
    w = w_base + delta
    return w / w.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def finish(m, z_k, k, w, ids):
    """Inject w at step k (k = 0: w replaces z0) and denoise to the final latent."""
    return m.s.denoise_range(m.s.renoise_at_k(z_k, k, w, ids), k, m.K, ids)


@torch.no_grad()
def decode(m, z, chunk=32):
    return torch.cat([m.decode(z[i:i + chunk]) for i in range(0, len(z), chunk)])


@torch.no_grad()
def score(reward, imgs, prompts):
    """Per-image reward; rewards take one prompt per call, so score runs of equal prompts together."""
    out, i = [], 0
    while i < len(imgs):
        j = i
        while j < len(imgs) and prompts[j] == prompts[i]:
            j += 1
        out.append(reward.score(imgs[i:j], prompts[i]))
        i = j
    return torch.cat(out).float()


def train_k(m, reward, names, train_cls, k, a, log_path):
    dev = m.device
    actor = NoiseActor(bound_c=a.bound_c).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    rng = random.Random(a.seed * 1000 + k)
    gen = torch.Generator(device=dev).manual_seed(a.seed * 1000 + k)
    shape = m.shape
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["update", "reward_mean", "reward_std", "mu_abs", "elapsed_s"])
    t0 = time.time()
    for u in range(a.updates):
        cls = rng.sample(train_cls, a.classes_per_update)
        ids = torch.tensor(cls, device=dev).repeat_interleave(a.group)  # (B*G,), groups contiguous
        with torch.no_grad():
            z0 = torch.randn((len(cls), *shape), generator=gen, device=dev)
            w_base = torch.randn((len(cls), *shape), generator=gen, device=dev)
            cid = torch.tensor(cls, device=dev)
            z_k = m.s.denoise_range(z0, 0, k, cid) if k > 0 else z0
        mu = actor(z_k, cid)  # (B, C, H, W)
        with torch.no_grad():
            eps = torch.randn((len(cls), a.group, *shape), generator=gen, device=dev)
            delta = (mu.detach()[:, None] + a.sigma * eps).clamp(-a.bound_c, a.bound_c)  # (B, G, ...)
            w = on_manifold(w_base[:, None].expand_as(delta).flatten(0, 1), delta.flatten(0, 1))
            z_end = finish(m, z_k.repeat_interleave(a.group, 0), k, w, ids)
            r = score(reward, decode(m, z_end), [f"a photo of a {names[c]}" for c in ids.tolist()])
            r = r.view(len(cls), a.group)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        logp = -0.5 * (((delta - mu[:, None]) / a.sigma) ** 2).mean(dim=(2, 3, 4))  # (B, G)
        loss = -(adv * logp).mean() + a.anchor * (mu ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([u, round(float(r.mean()), 5), round(float(r.std(1).mean()), 5),
                                    round(float(mu.detach().abs().mean()), 5), round(time.time() - t0, 1)])
        if u % 25 == 0 or u == a.updates - 1:
            print(f"[k{k}] update {u}: reward {float(r.mean()):.3f} |mu| {float(mu.abs().mean()):.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    return actor


ARMS = ("renoise", "actor", "explore", "actor_stoch")


def eval_deltas(actor, z_k, cid, cls, k, a, arms):
    """Step-k deltas per evaluation arm: renoise (0, the unsteered control), actor (the deterministic mean mu),
    explore (sigma * eps: the training policy at mu = 0) and actor_stoch (mu + sigma * eps: the trained stochastic
    policy, as sampled in training). eps is seeded per class and k, shared by explore and actor_stoch."""
    eps = torch.cat([torch.randn((1, *z_k.shape[1:]), generator=torch.Generator(device=z_k.device).manual_seed(
        40000 + c * 100 + k), device=z_k.device) for c in cls])
    mu = actor(z_k, cid)
    table = {"renoise": torch.zeros_like(mu), "actor": mu,
             "explore": (a.sigma * eps).clamp(-a.bound_c, a.bound_c),
             "actor_stoch": (mu + a.sigma * eps).clamp(-a.bound_c, a.bound_c)}
    return [(arm, table[arm]) for arm in ARMS if arm in arms]


def train_k_grad(m, reward, names, train_cls, k, a, log_path):
    """Reward-gradient training (amortized noise optimization, "learned guidance"): maximize the reward of the sample
    from w = normalize(w_base + mu(z_k, c)) by backpropagating through the remaining K - k DiT steps (checkpointed per
    step, as exp32 noise_opt), the VAE decoder and the reward; gradients reach only the actor. Deterministic policy, one
    (z0, w_base) per class, classes_per_update classes per update."""
    from torch.utils.checkpoint import checkpoint

    dev = m.device
    actor = NoiseActor(bound_c=a.bound_c).to(dev)
    params = list(actor.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    rng = random.Random(a.seed * 1000 + k)
    gen = torch.Generator(device=dev).manual_seed(a.seed * 1000 + k)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["update", "reward_mean", "reward_std", "mu_abs", "elapsed_s"])
    t0 = time.time()
    for u in range(a.updates):
        cls = rng.sample(train_cls, a.classes_per_update)
        cid = torch.tensor(cls, device=dev)
        with torch.no_grad():
            z0 = torch.randn((len(cls), *m.shape), generator=gen, device=dev)
            w_base = torch.randn((len(cls), *m.shape), generator=gen, device=dev)
            z_k = m.s.denoise_range(z0, 0, k, cid) if k > 0 else z0
            if k > 0:  # the clean estimate at step k does not depend on the injected noise
                _, a_t, _ = m.s._alpha_pair(k)
                x0_k = m.s.ddim_step_from_z(z_k, k, cid)[1]
        mu = actor(z_k, cid)
        w = on_manifold(w_base, mu)
        z = w if k == 0 else torch.sqrt(a_t) * x0_k + torch.sqrt(1.0 - a_t) * w
        for j in range(k, m.K):
            z = checkpoint(lambda x, j=j: m.s.ddim_step_from_z(x, j, cid)[0], z, use_reentrant=False)
        img = checkpoint(m.decode, z, use_reentrant=False)
        prompts = [f"a photo of a {names[c]}" for c in cls]
        r = torch.cat([reward.score(img[i:i + 1], prompts[i]) for i in range(len(cls))]).float()
        loss = -r.mean() + a.anchor * (mu ** 2).mean()
        grads = torch.autograd.grad(loss, params)  # actor only; DiT / VAE / reward weights get no .grad
        for prm, g in zip(params, grads):
            prm.grad = g
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([u, round(float(r.mean()), 5), round(float(r.std()), 5),
                                    round(float(mu.detach().abs().mean()), 5), round(time.time() - t0, 1)])
        if u % 25 == 0 or u == a.updates - 1:
            print(f"[k{k} grad] update {u}: reward {float(r.mean()):.3f} |mu| {float(mu.abs().mean()):.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    return actor


@torch.no_grad()
def evaluate_k(m, actor, rewards, names, eval_cls, k, a, writer, arms):
    dev = m.device
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    sd = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    for i in range(0, len(eval_cls), a.eval_batch):
        cls = eval_cls[i:i + a.eval_batch]
        cid = torch.tensor(cls, device=dev)
        z0 = torch.cat([torch.randn((1, *m.shape), generator=torch.Generator(device=dev).manual_seed(1000 + c),
                                    device=dev) for c in cls])
        w_base = torch.cat([torch.randn((8, *m.shape), generator=torch.Generator(device=dev).manual_seed(
            20000 + c * 100 + k), device=dev)[0:1] for c in cls])  # exp32's ws[0] (its renoise / bon draw 0)
        z_k = m.s.denoise_range(z0, 0, k, cid) if k > 0 else z0
        rows = {}
        for arm, delta in eval_deltas(actor, z_k, cid, cls, k, a, arms):
            imgs = decode(m, finish(m, z_k, k, on_manifold(w_base, delta), cid))
            prompts = [f"a photo of a {names[c]}" for c in cls]
            x = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
            cn = F.softmax(m.convnext((x - mean) / sd).float(), -1)[torch.arange(len(cls)), cid]
            sc = {n: score(rw, imgs, prompts) for n, rw in rewards.items()}
            for j, c in enumerate(cls):
                row = dict(k=k, item=c, arm=arm, delta_abs=round(float(delta[j].abs().mean()), 5),
                           cn_cls=round(float(cn[j]), 5))
                row.update({f"r_{n}": round(float(v[j]), 5) for n, v in sc.items()})
                rows[(arm, c)] = row
        for key in sorted(rows):
            writer.writerow(rows[key])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ks", default="0,4,8,12,16,19")
    p.add_argument("--reward", default="pickscore")
    p.add_argument("--eval_rewards", default="pickscore,aesthetic,hps,imagereward,clip")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--classes_per_update", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--sigma", type=float, default=0.6)
    p.add_argument("--bound_c", type=float, default=1.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anchor", type=float, default=0.02)
    p.add_argument("--n_eval", type=int, default=100)
    p.add_argument("--eval_batch", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trainer", choices=["reinforce", "grad"], default="reinforce",
                   help="reinforce: black-box group-normalized REINFORCE (DSRL); grad: reward gradients through the chain")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    names = json.load(open(os.path.join(DATA, "imagenet_classnames.json")))
    eval_cls = sorted(random.Random(EVAL_SEED).sample(range(1000), 100))[:a.n_eval]
    train_cls = sorted(set(range(1000)) - set(eval_cls))
    json.dump({**vars(a), "n_train_classes": len(train_cls), "eval_classes": eval_cls},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    m = load_model("dit", "cuda")
    rewards = load_rewards(sorted(set(a.eval_rewards.split(",")) | {a.reward}), "cuda",
                           os.path.join(DATA, "sac+logos+ava1-l14-linearMSE.pth"))
    fields = ["k", "item", "arm", "delta_abs", "cn_cls"] + [f"r_{n}" for n in sorted(rewards)]
    eval_path = os.path.join(a.out, "eval.csv")
    done = set()  # (k, arm) pairs with eval rows
    if os.path.exists(eval_path):
        done = {(int(r["k"]), r["arm"]) for r in csv.DictReader(open(eval_path))}
    else:
        with open(eval_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    for k in [int(x) for x in a.ks.split(",")]:
        wanted = ARMS if a.trainer == "reinforce" else ("renoise", "actor")  # the grad actor is deterministic
        arms = [arm for arm in wanted if (k, arm) not in done]
        if not arms:
            print(f"[k{k}] done, skipped", flush=True)
            continue
        path = os.path.join(a.out, f"actor_k{k}.pt")
        if os.path.exists(path):  # trained earlier: evaluate the missing arms only
            actor = NoiseActor(bound_c=a.bound_c).to("cuda")
            actor.load_state_dict(torch.load(path, map_location="cuda"))
        else:
            train = train_k_grad if a.trainer == "grad" else train_k
            actor = train(m, rewards[a.reward], names, train_cls, k, a, os.path.join(a.out, f"train_k{k}.csv"))
            torch.save(actor.state_dict(), path)
        actor.eval()
        with open(eval_path, "a", newline="") as f:
            evaluate_k(m, actor, rewards, names, eval_cls, k, a, csv.DictWriter(f, fieldnames=fields), arms)
        print(f"[k{k}] evaluated {arms}", flush=True)


if __name__ == "__main__":
    main()
