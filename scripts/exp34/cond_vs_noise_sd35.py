"""exp34 (text-to-image): prompt-induced vs noise-induced variance in SD3.5-Medium, on intentionally ambiguous
(homonym) prompts, and when each is decided.

Each word has an ambiguous prompt ("a photo of a bat") and two disambiguated prompts (sense A "a photo of a bat, the
flying animal", sense B "a photo of a baseball bat"). The sense of an image is read with CLIP ViT-L/14 zero-shot
between the two sense prompts: s = P(A) over {A, B} at CLIP's logit scale. M noises are shared across prompts.

  decomp  final CLIP image embeddings for {A, B, ambiguous} x M: total / between-prompt / within-prompt variance
          over A and B; the noise variance and the sense distribution (mean s, fraction s > .5, entropy of the
          binary choice) under the ambiguous prompt: how much the noise picks the meaning.
  swap    prompt P for steps j < k, Q from k on, (P, Q) in (A, B), (B, A), (amb, A), (amb, B); k = 0..20 by 2.
          Records s and the embedding position between the P and Q means.
  branch  under the ambiguous prompt: R re-noised branches at step k (exp31 renoise_at_k): sense agreement with the
          unbranched sample (when the noise commits the meaning), and rho_noise(k) = 1 - vb(k) / vb(0).
"""
import argparse
import csv
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp32"))
from models import load_model  # noqa: E402
from rewards import ClipL14  # noqa: E402

# word: (ambiguous, sense A, sense B). Senses chosen to be visually distinct and both common in web images.
WORDS = {
    "bat": ("a photo of a bat", "a photo of a bat, the flying animal", "a photo of a baseball bat"),
    "crane": ("a photo of a crane", "a photo of a crane, the bird", "a photo of a construction crane"),
    "mouse": ("a photo of a mouse", "a photo of a mouse, the small rodent", "a photo of a computer mouse"),
    "jaguar": ("a photo of a jaguar", "a photo of a jaguar, the big cat", "a photo of a Jaguar car"),
    "seal": ("a photo of a seal", "a photo of a seal, the marine animal", "a photo of a wax seal stamp"),
    "bass": ("a photo of a bass", "a photo of a bass, the fish", "a photo of a bass guitar"),
    "bow": ("a photo of a bow", "a photo of a bow for archery", "a photo of a ribbon bow"),
    "palm": ("a photo of a palm", "a photo of a palm tree", "a photo of the palm of a hand"),
    "pitcher": ("a photo of a pitcher", "a photo of a baseball pitcher", "a photo of a water pitcher"),
    "mustang": ("a photo of a mustang", "a photo of a mustang, the wild horse", "a photo of a Ford Mustang car"),
    "boxer": ("a photo of a boxer", "a photo of a boxer dog", "a photo of a boxer, the athlete"),
    "cardinal": ("a photo of a cardinal", "a photo of a cardinal, the red bird", "a photo of a Catholic cardinal"),
    "kite": ("a photo of a kite", "a photo of a kite, the bird of prey", "a photo of a flying toy kite"),
    "keyboard": ("a photo of a keyboard", "a photo of a piano keyboard", "a photo of a computer keyboard"),
    "tank": ("a photo of a tank", "a photo of a military tank", "a photo of a fish tank"),
    "spring": ("a photo of a spring", "a photo of a metal coil spring", "a photo of springtime flowers"),
}
SWAP_KS = list(range(0, 21, 2))
BRANCH_KS = list(range(0, 20, 2))


def stack_packs(packs):
    return tuple(torch.cat([p[i] for p in packs], 0) for i in range(4))


class Runner:
    def __init__(self, m, batch):
        self.m, self.batch = m, batch

    @torch.no_grad()
    def run(self, z, packs_fn, j0=0):
        """packs_fn(j) -> list of B prompt packs used at step j."""
        out = []
        for s in range(0, z.shape[0], self.batch):
            zc = z[s:s + self.batch]
            for j in range(j0, self.m.K):
                zc, _ = self.m.step(zc, j, stack_packs(packs_fn(j)[s:s + self.batch]))
            out.append(zc)
        return torch.cat(out)

    @torch.no_grad()
    def renoise(self, zk, k, w, packs):
        out = []
        for s in range(0, zk.shape[0], self.batch):
            out.append(self.m.renoise(zk[s:s + self.batch], k, w[s:s + self.batch], stack_packs(packs[s:s + self.batch])))
        return torch.cat(out)


@torch.no_grad()
def read(m, clip, z, ta, tb, batch):
    """CLIP image embeddings and sense score s = P(A) between the two sense prompts."""
    es = []
    for s in range(0, z.shape[0], batch):
        es.append(clip.image_emb(m.decode(z[s:s + batch])))
    e = torch.cat(es)
    scale = clip.model.logit_scale.exp().float()
    logits = scale * torch.stack([e @ ta[0], e @ tb[0]], 1)
    return e, F.softmax(logits, 1)[:, 0]


def bin_entropy(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(-(p * torch.log(torch.tensor(p)) + (1 - p) * torch.log(torch.tensor(1 - p))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", nargs="*", default=list(WORDS))
    ap.add_argument("--n_noise", type=int, default=16)
    ap.add_argument("--n_branch", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=34)
    args = ap.parse_args()

    dev = "cuda"
    m = load_model("sd35", dev)
    clip = ClipL14(dev)
    R = Runner(m, args.batch)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "rows.csv")
    fields = ["word", "measure", "prompt", "k", "noise", "value", "value2", "value3"]
    new = not os.path.exists(path)
    done = set() if new else {r["word"] for r in csv.DictReader(open(path)) if r["measure"] == "word_done"}
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    t0 = time.time()
    for wi, word in enumerate(args.words):
        if word in done:
            continue
        amb, pa, pb = WORDS[word]
        packs = {"amb": m.cond(amb), "A": m.cond(pa), "B": m.cond(pb)}
        ta, tb = clip.text_emb(pa), clip.text_emb(pb)
        M = args.n_noise
        gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + wi)
        noise = torch.randn((M, *m.shape), generator=gen, device=dev)

        def row(**kw):
            w.writerow({"word": word, **kw})

        # decomposition
        names = ["A", "B", "amb"]
        zT = R.run(noise.repeat(3, 1, 1, 1), lambda j: [packs[n] for n in names for _ in range(M)])
        e, s = read(m, clip, zT, ta, tb, args.batch)
        eg, sg = e.view(3, M, -1), s.view(3, M)
        mean_p = eg.mean(1)
        ab = eg[:2].reshape(2 * M, -1)
        total = float(((ab - ab.mean(0)) ** 2).sum(1).mean())
        between = float(((mean_p[:2] - mean_p[:2].mean(0)) ** 2).sum(1).mean())
        within = float(((eg[:2] - mean_p[:2, None]) ** 2).sum(2).mean())
        row(measure="decomp", value=total, value2=between, value3=within)
        for i, n in enumerate(names):
            vn = float(((eg[i] - mean_p[i]) ** 2).sum(1).mean() * M / (M - 1))
            frac = float((sg[i] > 0.5).float().mean())
            row(measure="prompt_stats", prompt=n, value=vn, value2=float(sg[i].mean()), value3=bin_entropy(frac))
            for nn_ in range(M):
                row(measure="sense", prompt=n, noise=nn_, value=float(sg[i, nn_]))
        means = {n: mean_p[i] for i, n in enumerate(names)}

        # swap: P before k, Q from k on
        pairs = [("A", "B"), ("B", "A"), ("amb", "A"), ("amb", "B")]
        meta = [(p, q, k) for (p, q) in pairs for k in SWAP_KS]
        zs = R.run(noise.repeat(len(meta), 1, 1, 1),
                   lambda j: [packs[p] if j < k else packs[q] for (p, q, k) in meta for _ in range(M)])
        es, ss = read(m, clip, zs, ta, tb, args.batch)
        for bi, (p, q, k) in enumerate(meta):
            sl = slice(bi * M, (bi + 1) * M)
            d = means[p] - means[q]
            pos = ((es[sl] - means[q]) @ d) / (d @ d)
            row(measure="swap", prompt=f"{p}->{q}", k=k, value=float(ss[sl].mean()), value2=float(pos.mean()),
                value3=float((ss[sl] > 0.5).float().mean()))

        # branch under the ambiguous prompt
        Rn = args.n_branch
        traj, zc = [noise], noise  # trajectory of the ambiguous prompt, step by step
        for j in range(m.K):
            zc = torch.cat([m.step(zc[s:s + args.batch], j, stack_packs([packs["amb"]] * len(zc[s:s + args.batch])))[0]
                            for s in range(0, M, args.batch)])
            traj.append(zc)
        sense0 = sg[2] > 0.5
        vb0 = None
        for k in BRANCH_KS:
            zk = traj[k].repeat_interleave(Rn, 0)
            gb = torch.Generator(device=dev).manual_seed(args.seed * 1000 + 500 + wi * 50 + k)
            wR = torch.randn(zk.shape, generator=gb, device=dev)
            pk = [packs["amb"]] * (M * Rn)
            zb = R.renoise(zk, k, wR, pk)
            zb = R.run(zb, lambda j: pk, j0=k)
            eb, sb = read(m, clip, zb, ta, tb, args.batch)
            eb = eb.view(M, Rn, -1)
            vb = float(((eb - eb.mean(1, keepdim=True)) ** 2).sum(2).mean() * Rn / (Rn - 1))
            vb0 = vb if k == 0 else vb0
            agree = float(((sb.view(M, Rn) > 0.5) == sense0[:, None]).float().mean())
            row(measure="branch", prompt="amb", k=k, value=1 - vb / vb0, value2=vb, value3=agree)
        row(measure="word_done", value=time.time() - t0)
        fh.flush()
        print(f"[sd35] {word} ({wi + 1}/{len(args.words)}): amb sense A frac {float((sg[2] > .5).float().mean()):.2f}, "
              f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
