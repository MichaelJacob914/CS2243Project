"""exp34: condition-induced vs noise-induced variance, and when each is decided, in class-conditional image diffusion.

For a group of G classes (an "ambiguous" group: an anchor class and its G-1 nearest neighbours in the model's own
class-embedding table; or a random group) and M shared noises:

  decomp   final images x(c, n) for every class c and noise n (same n across classes). ConvNeXt-Base penultimate
           features f. total = mean |f - f..|^2, between (condition) = mean_c |f_c. - f..|^2,
           within (noise) = mean_c mean_n |f - f_c.|^2. Also top-1 class entropy per class. DiT: CFG 1, 2, 4.
  swap     class a for steps j < k, class b for j >= k (k = 0: all b; k = K: all a), for every ordered pair
           (anchor, other) and (other, anchor). Records p_a, p_b (ConvNeXt softmax) and the feature position
           s = <f - f_b., f_a. - f_b.> / |f_a. - f_b.|^2 (0 = like b, 1 = like a). The k at which the outcome follows
           the first class = the condition's critical window.
  branch   noise resolution: at step k, R re-noised branches (exp29/30 re-noising: x0_hat(z_k) mixed with fresh noise
           at step k's level, then the deterministic sampler) per (c, n). rho_noise(k) = 1 - E[Var_branch f] /
           E_c[Var_n f]; top-1 agreement of branches with the unbranched sample.

Everything is written per row to a CSV (requeue-safe: finished groups are skipped).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp32"))
from models import load_model  # noqa: E402

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SWAP_KS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
BRANCH_KS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def class_table(m):
    """The model's own class-embedding table (1000 x d), used to define nearest-neighbour (ambiguous) groups."""
    net = m.s.transformer if m.name == "dit" else m.net
    for name, mod in net.named_modules():
        if name.endswith("class_embedder"):
            return mod.embedding_table.weight[:1000].float()
        if name == "label_emb":
            return mod.weight[:1000].float()
    raise RuntimeError("no class embedding found")


def make_groups(m, n_groups, size, seed):
    rng = random.Random(seed)
    emb = F.normalize(class_table(m), dim=1)
    sim = emb @ emb.T
    sim.fill_diagonal_(-2)
    anchors = rng.sample(range(1000), n_groups)
    groups = []
    for a in anchors:
        nn_ = sim[a].topk(size - 1).indices.tolist()
        groups.append(("near", [a] + nn_))
    for a in anchors:
        groups.append(("random", [a] + rng.sample([c for c in range(1000) if c != a], size - 1)))
    return groups


class Sampler:
    """Batched DDIM over a model, with a per-sample, per-step class id tensor."""

    def __init__(self, m, batch):
        self.m, self.batch = m, batch

    def step(self, z, j, ids):
        if self.m.name == "dit":
            z_next, x0, _ = self.m.s.ddim_step_from_z(z, j, ids)
            return z_next, x0
        a_t, a_prev = self.m._alphas(j)
        t = torch.full((z.shape[0],), self.m.timesteps[j], device=z.device, dtype=torch.long)
        eps = self.m.net(z, t, y=ids)[:, :3].float()
        x0 = (z - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
        return torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev) * eps, x0

    @torch.no_grad()
    def run(self, z, ids_fn, j0=0, j1=None):
        """ids_fn(j) -> (B,) class ids used at step j. Runs in chunks of self.batch."""
        j1 = self.m.K if j1 is None else j1
        out = []
        for s in range(0, z.shape[0], self.batch):
            zc = z[s:s + self.batch]
            for j in range(j0, j1):
                zc, _ = self.step(zc, j, ids_fn(j)[s:s + self.batch])
            out.append(zc)
        return torch.cat(out)

    @torch.no_grad()
    def renoise(self, z_k, k, w, ids):
        if k == 0:
            return w
        a_t, _ = self.alpha(k)
        out = []
        for s in range(0, z_k.shape[0], self.batch):
            _, x0 = self.step(z_k[s:s + self.batch], k, ids[s:s + self.batch])
            out.append(torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * w[s:s + self.batch])
        return torch.cat(out)

    def alpha(self, k):
        if self.m.name == "dit":
            _, a_t, a_prev = self.m.s._alpha_pair(k)
            return a_t, a_prev
        return self.m._alphas(k)


@torch.no_grad()
def features(m, z, batch):
    """ConvNeXt-Base penultimate features (1024) and softmax over the 1000 classes."""
    mu = torch.tensor(IMAGENET_MEAN, device=z.device).view(1, 3, 1, 1)
    sd = torch.tensor(IMAGENET_STD, device=z.device).view(1, 3, 1, 1)
    fs, ps = [], []
    for s in range(0, z.shape[0], batch):
        x = (m.decode(z[s:s + batch]) - mu) / sd
        cn = m.convnext
        h = cn.classifier[1](cn.classifier[0](cn.avgpool(cn.features(x))))
        fs.append(h.float())
        ps.append(F.softmax(cn.classifier[2](h).float(), -1))
    return torch.cat(fs), torch.cat(ps)


def entropy(top1, n_classes=1000):
    p = torch.bincount(top1, minlength=n_classes).float()
    p = p[p > 0] / p.sum()
    return float(-(p * p.log()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dit", "adm"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_groups", type=int, default=24, help="anchors; each gives one near and one random group")
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--n_noise", type=int, default=8)
    ap.add_argument("--n_branch", type=int, default=4)
    ap.add_argument("--cfgs", default="1,2,4", help="DiT only; swap / branch use the first > 1 (2)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--max_groups", type=int, default=None, help="smoke: stop after this many groups")
    args = ap.parse_args()

    dev = "cuda"
    m = load_model(args.model, dev)
    S = Sampler(m, args.batch)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "rows.csv")
    fields = ["model", "group", "kind", "classes", "cfg", "measure", "k", "c_a", "c_b", "noise", "value", "value2",
              "value3"]
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["group"], r["kind"]) for r in csv.DictReader(f) if r["measure"] == "group_done"}
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if not done and os.path.getsize(path) == 0:
        w.writeheader()

    groups = make_groups(m, args.n_groups, args.group_size, args.seed)
    order = [g for pair in zip(groups[:args.n_groups], groups[args.n_groups:]) for g in pair]  # near, random, ...
    cfgs = [float(c) for c in args.cfgs.split(",")] if args.model == "dit" else [0.0]
    main_cfg = 2.0 if args.model == "dit" else 0.0
    t0 = time.time()
    for gi, (kind, classes) in enumerate(order):
        if args.max_groups is not None and gi >= args.max_groups:
            break
        gid = f"g{gi // 2:03d}"
        if (gid, kind) in done:
            continue
        G, M = len(classes), args.n_noise
        cls = torch.tensor(classes, device=dev)
        gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + gi // 2)  # same noises for near and random
        noise = torch.randn((M, *m.shape), generator=gen, device=dev)
        z0 = noise.repeat(G, 1, 1, 1)                               # (G*M): class-major
        ids = cls.repeat_interleave(M)
        base = dict(model=args.model, group=gid, kind=kind, classes=" ".join(map(str, classes)))

        def row(**kw):
            w.writerow({**base, **kw})

        # --- decomposition (per CFG)
        feats = {}
        for cfg in cfgs:
            if args.model == "dit":
                m.s.cfg_scale = cfg
            zT = S.run(z0, lambda j: ids)
            f, p = features(m, zT, args.batch)
            feats[cfg] = (zT, f, p)
            fg = f.view(G, M, -1)
            mean_c = fg.mean(1)
            total = float(((f - f.mean(0)) ** 2).sum(1).mean())
            between = float(((mean_c - f.mean(0)) ** 2).sum(1).mean())
            within = float(((fg - mean_c[:, None]) ** 2).sum(2).mean())
            row(cfg=cfg, measure="decomp", value=total, value2=between, value3=within)
            top1 = p.argmax(1)
            for ci, c in enumerate(classes):
                pc = p.view(G, M, -1)[ci]
                row(cfg=cfg, measure="class_stats", c_a=c, value=float(pc[:, c].mean()),
                    value2=float((top1.view(G, M)[ci] == c).float().mean()), value3=entropy(top1.view(G, M)[ci]))
        if args.model == "dit":
            m.s.cfg_scale = main_cfg
        zT, f, p = feats[main_cfg]
        fg = f.view(G, M, -1)
        mean_c = fg.mean(1)

        # --- class swap at k: a before k, b from k on
        pairs = [(0, i) for i in range(1, G)] + [(i, 0) for i in range(1, G)]
        meta = [(ia, ib, k) for (ia, ib) in pairs for k in SWAP_KS]           # one block of M samples each
        ca = torch.tensor([classes[ia] for ia, _, _ in meta], device=dev).repeat_interleave(M)
        cb = torch.tensor([classes[ib] for _, ib, _ in meta], device=dev).repeat_interleave(M)
        kk = torch.tensor([k for _, _, k in meta], device=dev).repeat_interleave(M)
        zs = S.run(noise.repeat(len(meta), 1, 1, 1), lambda j: torch.where(j < kk, ca, cb))
        fs, ps = features(m, zs, args.batch)
        for bi, (ia, ib, k) in enumerate(meta):
            a, b = classes[ia], classes[ib]
            sl = slice(bi * M, (bi + 1) * M)
            d = mean_c[ia] - mean_c[ib]
            pos = ((fs[sl] - mean_c[ib]) @ d) / (d @ d)
            for n in range(M):
                row(cfg=main_cfg, measure="swap", k=k, c_a=a, c_b=b, noise=n, value=float(ps[sl][n, a]),
                    value2=float(ps[sl][n, b]), value3=float(pos[n]))

        # --- noise resolution by branching at k (same class throughout)
        var_within = float(((fg - mean_c[:, None]) ** 2).sum(2).mean()) * M / (M - 1)  # E_c Var_n f (unbiased)
        R = args.n_branch
        traj = [z0]
        zc = z0
        for j in range(m.K):
            zc = S.run(zc, lambda jj: ids, j0=j, j1=j + 1)
            traj.append(zc)
        for k in BRANCH_KS:
            zk = traj[k].repeat_interleave(R, 0)
            idsR = ids.repeat_interleave(R)
            gb = torch.Generator(device=dev).manual_seed(args.seed * 1000 + 500 + gi // 2 * 50 + k)
            wR = torch.randn(zk.shape, generator=gb, device=dev)
            zb = S.renoise(zk, k, wR, idsR)
            zb = S.run(zb, lambda j: idsR, j0=k)
            fb, pb = features(m, zb, args.batch)
            fb = fb.view(G * M, R, -1)
            vb = float(((fb - fb.mean(1, keepdim=True)) ** 2).sum(2).mean() * R / max(R - 1, 1))
            agree = float((pb.argmax(1).view(G * M, R) == p.argmax(1)[:, None]).float().mean())
            row(cfg=main_cfg, measure="branch", k=k, value=1.0 - vb / var_within, value2=vb, value3=agree)
        row(measure="group_done", value=time.time() - t0)
        fh.flush()
        print(f"[{args.model}] group {gi + 1}/{len(order)} {kind} {classes} elapsed {(time.time() - t0) / 60:.1f} "
              f"min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
