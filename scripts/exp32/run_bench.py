"""exp32: when to steer, on standard image-guidance benchmarks (exp_32_image_benchmarks_2026-12-16.md).

Suites
  t2i      reward alignment. SD3.5-Medium on DrawBench (200 prompts); DiT-XL/2 on 100 seeded ImageNet classes
           ("a photo of a <class>"). Steer with one reward (--steer_rewards), score with every reward in
           --eval_rewards (held-out rewards measure hacking; CLIPScore measures prompt fidelity, ConvNeXt the class).
  Pixel-space ADM ImageNet-256 (adm = class-conditional, admu = unconditional) run both suites like DiT.
  inverse  DPS benchmark tasks on 256 px ImageNet val images (DiT / adm: true class): sr4 (4x avg-pool), box (center
           128x128 inpainting), deblur (Gaussian 61 px, sigma 3); measurement noise sigma_y = 0.05; PSNR / LPIPS
           against the real image.
Methods, all from the same base noise per item and the same step grid k (generation order, 0 = pure noise):
  base       unsteered sample
  guide1     one gradient step on E(decode(x0_hat)) at step k (unit-normalized, size lam = lam_rel * sqrt(D))
  guidewin   the same total size spread over 4 steps k..k+3, or over all 20 steps (cond all, = DPS-style)
  renoise    step-k input re-noised with one fresh draw, no selection (exp29 control)
  bon        best of N re-noised step-k candidates by E
  nopt       bounded, variance-preserving noise optimization of the step-k noise (DNO / ReNO; inference-time DSRL)
  mix        (--mix) best-of-8 at k1, then one guide1 step (middle strength) at k2 > k1 on the selected trajectory;
             matched-compute baseline bon n = 9 at k1 (the 8 candidates plus one more draw)
Requeue-safe: rows already in OUT/results_shard<i>.csv are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models import load_model
from rewards import load_rewards, clip_preprocess  # noqa: F401

E32 = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp32_image_bench"
DATA = os.path.join(E32, "data")
KS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19]
NOPT_KS = [0, 4, 8, 12, 16, 19]
MIX_K1S, MIX_K2S = [0, 4, 8], [8, 12, 16]
WINDOWS = {"w0": [0, 1, 2, 3], "w4": [4, 5, 6, 7], "w8": [8, 9, 10, 11], "w12": [12, 13, 14, 15],
           "w16": [16, 17, 18, 19], "all": list(range(20))}


def grids_for_K(K: int):
    """The k grid, nopt grid and windows at chain length K, placed at the same chain FRACTIONS as the K=20 grids
    above (exp32's step-count invariance test, A10). K=20 reproduces those constants exactly."""
    def at(fracs):
        return sorted({min(K - 1, round(f * K)) for f in fracs} | {K - 1})
    ks = at([i / 10 for i in range(10)])
    nopt_ks = at([0.0, 0.2, 0.4, 0.6, 0.8])
    L = max(1, round(K / 5))
    windows = {f"w{s}": list(range(s, min(s + L, K))) for s in range(0, K, L) if s < K}
    windows["all"] = list(range(K))
    return ks, nopt_ks, windows
SIGMA_Y = 0.05
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- inverse problems
def gaussian_kernel(size=61, sigma=3.0, device="cuda"):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.sum()).view(1, 1, size, size).repeat(3, 1, 1, 1)


def make_operator(task, device="cuda"):
    if task.startswith("sr"):  # sr<f>: f x average pooling (sr4 = the DPS benchmark task; sr2 / sr8 / sr16 for exp38 G10)
        f = int(task[2:])
        return lambda x: F.avg_pool2d(x, f)
    if task == "box":
        mask = torch.ones(1, 1, 256, 256, device=device)
        mask[..., 64:192, 64:192] = 0
        return lambda x: x * mask
    if task == "deblur":
        k = gaussian_kernel(device=device)
        return lambda x: F.conv2d(F.pad(x, (30, 30, 30, 30), mode="reflect"), k, groups=3)
    raise ValueError(task)


# ------------------------------------------------------------------------------------------------------ samplers
@torch.no_grad()
def rollout(m, z, c, j0=0):
    for j in range(j0, m.K):
        z, _ = m.step(z, j, c)
    return z


@torch.no_grad()
def prefixes(m, z0, c):
    zs = [z0]
    for j in range(m.K):
        zs.append(m.step(zs[-1], j, c)[0])
    return zs  # zs[j] = input of step j; zs[K] = final latent


def guide(m, z0, c, energy, steps, lam_total, j0=0):
    """Gradient steps of total L2 size lam_total, split evenly over `steps`, each applied to the step-j input; the
    chain starts from z0 as the input of step j0."""
    lam = lam_total / len(steps)
    z = z0
    for j in range(j0, m.K):
        if j in steps:
            zr = z.detach().requires_grad_(True)

            def f(x, j=j):
                return energy(m.decode(m.step(x, j, c)[1])).sum()

            g = torch.autograd.grad(checkpoint(f, zr, use_reentrant=False), zr)[0]
            z = zr.detach() - lam * g / g.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
        with torch.no_grad():
            z, _ = m.step(z, j, c)
    return z


def noise_opt(m, z_k, k, c, energy, w0, bound=0.8, steps=8, lr=0.08):
    """w = rms-normalized (w0 + bound * tanh(u)) at step k; Adam on u through the rest of the chain; returns the final
    latent of the best iterate (the energy is evaluated on every iterate's output)."""
    def chain(w):
        w = w / w.flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-6).view(-1, 1, 1, 1)
        z = m.renoise(z_k, k, w, c) if k > 0 else w
        for j in range(k, m.K):
            z = checkpoint(lambda x, j=j: m.step(x, j, c)[0], z, use_reentrant=False)
        return z

    u = torch.zeros_like(w0, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    best, best_z = float("inf"), None
    for it in range(steps + 1):
        z = chain(w0 + bound * torch.tanh(u))
        loss = energy(checkpoint(m.decode, z, use_reentrant=False)).sum()
        if loss.item() < best:
            best, best_z = loss.item(), z.detach()
        if it == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return best_z


# -------------------------------------------------------------------------------------------------------- items
def load_items(args):
    if args.suite == "t2i" and args.model == "sd35":
        rows = json.load(open(os.path.join(DATA, f"{args.prompts}.json")))
        return [{"item": i, "prompt": r["prompt"], "cond": r["prompt"], "category": r.get("category", "")}
                for i, r in enumerate(rows)][:args.n_items]
    names = json.load(open(os.path.join(DATA, "imagenet_classnames.json")))
    if args.suite == "t2i":  # DiT: seeded classes, prompt = "a photo of a <first class name>"
        cls = sorted(random.Random(32).sample(range(1000), args.n_items))
        return [{"item": c, "prompt": f"a photo of a {names[c]}", "cond": c, "cls": c} for c in cls]
    meta = json.load(open(os.path.join(DATA, "imagenet_val256.json")))[:args.n_items]
    return [{"item": r["val_index"], "prompt": f"a photo of a {names[r['class']]}", "cond": r["class"],
             "cls": r["class"], "file": r["file"]} for r in meta]


def load_image(path, device):
    from PIL import Image
    import numpy as np
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(device)


# ------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["sd35", "dit", "adm", "admu"], required=True)
    ap.add_argument("--suite", choices=["t2i", "inverse"], required=True)
    ap.add_argument("--tasks", default="aesthetic,pickscore,hps",
                    help="t2i: steering rewards; inverse: any of sr<f> (sr4 standard),box,deblur")
    ap.add_argument("--eval_rewards", default="aesthetic,clip,pickscore,hps,imagereward")
    ap.add_argument("--prompts", default="drawbench")
    ap.add_argument("--n_items", type=int, default=200)
    ap.add_argument("--lam_rels", default="0.05,0.15,0.45")
    ap.add_argument("--n_bon", type=int, default=8)
    ap.add_argument("--nopt_steps", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--save_images", type=int, default=3, help="save JPEGs for the first n items of each shard")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix", action="store_true", help="also run mixed steering (bon at k1 + guide1 at k2) and bon-9")
    ap.add_argument("--windows", default="",
                    help="replace the window set: 'name:a-b,name:a-b' (steps a..b inclusive), e.g. 'v2:18-19,v8:12-19'")
    ap.add_argument("--windows_all_lams", action="store_true", help="run the windows at every strength, not only the middle")
    ap.add_argument("--windows_only", action="store_true",
                    help="only base and the window guidance (skip guide1, renoise, bon, nopt, mix)")
    ap.add_argument("--K", type=int, default=20,
                    help="sampling steps (A10 step-count invariance). The k grid and windows move to the same chain "
                         "fractions; K=20 is the default grid of every earlier exp32 run.")
    ap.add_argument("--res", type=int, default=None,
                    help="generation resolution in px, SD3.5 only (A11 dimensionality test; default 512). "
                         "The noise schedule is held fixed, so only the state dimension changes.")
    ap.add_argument("--cfg", type=float, default=None,
                    help="classifier-free guidance scale, SD3.5 (A13 conditioning-strength test; default 4.5, the "
                         "released value) or DiT (A19, default 2.0). Everything else about the chain is unchanged.")
    ap.add_argument("--shift", type=float, default=None,
                    help="flow-matching timestep shift, SD3.5 only (A16 noise-schedule test; default 3.0, the "
                         "released value). A larger shift spends more of the chain at high noise, so the same "
                         "chain fraction maps to a different noise level.")
    ap.add_argument("--spacing", choices=["leading", "karras"], default=None,
                    help="DDIM step spacing, ADM only (A18 noise-schedule test on a DDPM model; default 'leading', "
                         "the spacing of every earlier ADM run). 'karras' = EDM's rho = 7 spacing.")
    ap.add_argument("--no_windows", action="store_true", help="skip window guidance (guidewin)")
    ap.add_argument("--no_nopt", action="store_true", help="skip per-sample noise optimization (nopt)")
    ap.add_argument("--smoke", action="store_true", help="2 items, k in {0, 10, 19}, 1 strength, 2 nopt steps")
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    m = load_model(args.model, dev, K=args.K, res=args.res, cfg=args.cfg, shift=args.shift, spacing=args.spacing)
    eval_names = args.eval_rewards.split(",")
    tasks = args.tasks.split(",")
    rewards = load_rewards(sorted(set(eval_names) | (set(tasks) if args.suite == "t2i" else set())), dev,
                           os.path.join(DATA, "sac+logos+ava1-l14-linearMSE.pth"))
    lpips_fn = None
    if args.suite == "inverse":
        import lpips
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval().requires_grad_(False)

    ks, nopt_ks, windows = grids_for_K(args.K)
    lam_rels = [float(x) for x in args.lam_rels.split(",")]
    if args.no_nopt:
        nopt_ks = []
    if args.no_windows:
        windows = {}
    if args.windows:
        windows = {}
        for spec in args.windows.split(","):
            name, rng = spec.split(":")
            a, b = map(int, rng.split("-"))
            windows[name] = list(range(a, b + 1))
    if args.windows_only:
        ks, nopt_ks = [], []
    items = load_items(args)
    if args.smoke:
        items, ks, nopt_ks, lam_rels, args.nopt_steps = items[:2], [0, 10, 19], [0, 19], lam_rels[1:2], 2
    items = items[args.shard::args.n_shards]
    D = math.prod(m.shape)
    mid_lam = lam_rels[len(lam_rels) // 2]

    fields = ["model", "suite", "task", "sample_id", "item", "category", "method", "cond", "k", "lam_rel", "n",
              "energy", "delta_lat", "elapsed_s"] + [f"r_{n}" for n in eval_names] + ["cn_cls", "psnr", "lpips",
                                                                                    "obs_mse", "cand_energies"]
    csv_path = os.path.join(args.out, f"results_shard{args.shard}.csv")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            fields = next(csv.reader(f))  # keep the header of an existing CSV (older runs lack newer columns)
        for r in csv.DictReader(open(csv_path)):
            done.add((r["task"], int(r["item"]), r["method"], r["cond"]))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    t_start = time.time()
    for si, it in enumerate(items):
        c = m.cond(it["cond"])
        g0 = torch.Generator(device=dev).manual_seed(1000 + it["item"])
        z0 = torch.randn((1, *m.shape), generator=g0, device=dev)
        for task in tasks:
            x_true = y = op = None
            if args.suite == "t2i":
                rw = rewards[task]
                energy = lambda img, rw=rw, p=it["prompt"]: -rw.score(img, p)  # noqa: E731
            else:
                x_true = load_image(os.path.join(DATA, "imagenet_val256", it["file"]), dev)
                op = make_operator(task, dev)
                gy = torch.Generator(device=dev).manual_seed(5000 + it["item"])
                y0 = op(x_true)
                y = y0 + SIGMA_Y * torch.randn(y0.shape, generator=gy, device=dev)
                energy = lambda img, op=op, y=y: ((op(img) - y) ** 2).flatten(1).mean(1)  # noqa: E731
            zs = prefixes(m, z0, c)

            def record(method, cond, k, z_end, dt, lam_rel="", n="", cand=None):
                key = (task, it["item"], method, cond)
                if key in done:
                    return
                with torch.no_grad():
                    img = m.decode(z_end)
                    row = dict(model=args.model, suite=args.suite, task=task, sample_id=si * args.n_shards + args.shard,
                               item=it["item"], category=it.get("category", ""), method=method, cond=cond, k=k,
                               lam_rel=lam_rel, n=n, energy=round(float(energy(img).item()), 6),
                               delta_lat=round(float((z_end - zs[-1]).norm().item() / math.sqrt(D)), 5),
                               elapsed_s=round(dt, 2))
                    if cand is not None:  # energies of all candidates: Var(E | x_k) for the resolved-variance profile
                        row["cand_energies"] = ";".join(f"{float(e):.6g}" for e in cand)
                    for name in eval_names:
                        row[f"r_{name}"] = round(float(rewards[name].score(img, it["prompt"]).item()), 5)
                    if "cls" in it:
                        x = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
                        mu = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
                        sd = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
                        row["cn_cls"] = round(float(F.softmax(m.convnext((x - mu) / sd).float(), -1)[0, it["cls"]]), 5)
                    if x_true is not None:
                        row["psnr"] = round(-10 * math.log10(max(F.mse_loss(img, x_true).item(), 1e-10)), 4)
                        row["lpips"] = round(float(lpips_fn(img * 2 - 1, x_true * 2 - 1).item()), 5)
                        row["obs_mse"] = round(float(((op(img) - y) ** 2).mean().item()), 6)
                if si < args.save_images:
                    from PIL import Image
                    d = os.path.join(args.out, "images", task)
                    os.makedirs(d, exist_ok=True)
                    a = (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).astype("uint8")
                    Image.fromarray(a).resize((256, 256)).save(os.path.join(d, f"{it['item']}_{method}_{cond}.jpg"), quality=88)
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)
                done.add(key)

            def todo(method, cond):
                return (task, it["item"], method, cond) not in done

            record("base", "base", -1, zs[-1], 0.0)
            # single-step and window guidance
            for lr_ in lam_rels:
                for k in ks:
                    cond = f"k{k}_l{lr_}"
                    if todo("guide1", cond):
                        t0 = time.time()
                        record("guide1", cond, k, guide(m, z0, c, energy, [k], lr_ * math.sqrt(D)), time.time() - t0, lr_)
                for wn, steps in windows.items():
                    if wn != "all" and lr_ != mid_lam and not args.windows_all_lams:
                        continue  # 4-step windows at the middle strength only; all-steps at every strength
                    cond = f"{wn}_l{lr_}"
                    if todo("guidewin", cond):
                        t0 = time.time()
                        record("guidewin", cond, steps[0], guide(m, z0, c, energy, steps, lr_ * math.sqrt(D)),
                               time.time() - t0, lr_)
            # re-noise control, best-of-N and noise optimization share the step-k candidate noises
            for k in ks:
                gw = torch.Generator(device=dev).manual_seed(20000 + it["item"] * 100 + k)
                ws = torch.randn((args.n_bon, *m.shape), generator=gw, device=dev)
                if todo("bon", f"k{k}_n{args.n_bon}") or todo("renoise", f"k{k}"):
                    t0 = time.time()
                    with torch.no_grad():
                        zk = zs[k].expand(args.n_bon, -1, -1, -1)
                        z_end = rollout(m, m.renoise(zk, k, ws, c) if k > 0 else ws, c, k)
                        es = torch.cat([energy(m.decode(z_end[i:i + 1])) for i in range(args.n_bon)])
                    dt = time.time() - t0
                    record("renoise", f"k{k}", k, z_end[0:1], dt / args.n_bon, n=1)
                    b = int(es.argmin())
                    record("bon", f"k{k}_n{args.n_bon}", k, z_end[b:b + 1], dt, n=args.n_bon, cand=es.tolist())
                if k in nopt_ks and todo("nopt", f"k{k}_s{args.nopt_steps}"):
                    t0 = time.time()
                    z_end = noise_opt(m, zs[k], k, c, energy, ws[0:1], steps=args.nopt_steps)
                    record("nopt", f"k{k}_s{args.nopt_steps}", k, z_end, time.time() - t0)
            # mixed steering: the k1 candidates of bon (plus a 9th draw), selection, then a guidance step at k2
            for k1 in (MIX_K1S if args.mix and not args.windows_only else []):
                k2s = [k2 for k2 in MIX_K2S if k2 > k1]
                if not (todo("bon", f"k{k1}_n9") or any(todo("mix", f"k{k1}_k{k2}_l{mid_lam}") for k2 in k2s)):
                    continue
                gw = torch.Generator(device=dev).manual_seed(20000 + it["item"] * 100 + k1)
                ws = torch.randn((args.n_bon, *m.shape), generator=gw, device=dev)
                g9 = torch.Generator(device=dev).manual_seed(90000 + it["item"] * 100 + k1)
                ws = torch.cat([ws, torch.randn((1, *m.shape), generator=g9, device=dev)])
                t0 = time.time()
                with torch.no_grad():
                    z_k1 = m.renoise(zs[k1].expand(len(ws), -1, -1, -1), k1, ws, c) if k1 > 0 else ws
                    z_end = rollout(m, z_k1, c, k1)
                    es = torch.cat([energy(m.decode(z_end[i:i + 1])) for i in range(len(ws))])
                dt9 = time.time() - t0
                b9, b8 = int(es.argmin()), int(es[:args.n_bon].argmin())
                record("bon", f"k{k1}_n9", k1, z_end[b9:b9 + 1], dt9, n=9, cand=es.tolist())
                for k2 in k2s:
                    if todo("mix", f"k{k1}_k{k2}_l{mid_lam}"):
                        t0 = time.time()
                        z_mix = guide(m, z_k1[b8:b8 + 1], c, energy, [k2], mid_lam * math.sqrt(D), j0=k1)
                        record("mix", f"k{k1}_k{k2}_l{mid_lam}", k1, z_mix, dt9 * args.n_bon / 9 + time.time() - t0,
                               mid_lam, n=args.n_bon)
        print(f"[{args.model}/{args.suite} shard {args.shard}] item {si + 1}/{len(items)} ({it['item']}) "
              f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
    print(f"DONE {csv_path}", flush=True)


if __name__ == "__main__":
    main()
