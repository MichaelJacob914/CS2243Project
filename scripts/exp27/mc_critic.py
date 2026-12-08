"""exp27: a critic of the frozen policy fitted from its own rollouts, no RL: Q^pi(s, a) = P(target gap reached | execute
chunk a in state s, then follow the base policy). Selecting argmax Q^pi among the policy's own candidates is one step of
policy improvement; the energy is E = -(mean logit - beta * std logit) over a bootstrap ensemble.

collect  base-policy rollouts of D3IL Avoid (avoid_guidance's env, sampler and chunking; x_T seeded by (seed, episode,
         chunk) with --seed 1000, disjoint from the evaluation streams seed 0 / 1). Per chunk: the policy's normalized
         state obs (4), the executed chunk in model space (H x 2); per episode: level-3 mode, collision, success.
fit      per target gap g: an ensemble of M MLPs on [obs, chunk] -> logit, BCE against the Monte-Carlo label
         1[level-3 mode == g] of the chunk's episode (on-policy, so the label is an unbiased sample of Q^pi); member m
         trains on a bootstrap resample of the training episodes; 10 % of episodes are held out (val BCE / AUC).

    python scripts/exp27/mc_critic.py collect --policy avoid_m2 --episodes 4000 --out DIR
    python scripts/exp27/mc_critic.py fit --data DIR/avoid_m2.npz --gap 5 --out DIR/avoid_m2_g5.pt"""

import argparse
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "exp21"))

HIDDEN, LAYERS = 256, 3


def mlp(in_dim):
    layers, d = [], in_dim
    for _ in range(LAYERS):
        layers += [nn.Linear(d, HIDDEN), nn.ReLU()]
        d = HIDDEN
    return nn.Sequential(*layers, nn.Linear(d, 1))


class Ensemble(nn.Module):
    def __init__(self, in_dim, m):
        super().__init__()
        self.members = nn.ModuleList(mlp(in_dim) for _ in range(m))

    def forward(self, x):  # (B, in) -> (M, B) logits
        return torch.stack([f(x).squeeze(-1) for f in self.members])


def features(obs, a_model):
    return torch.cat([obs.reshape(len(obs), -1), a_model.reshape(len(a_model), -1)], dim=1)


def collect(a):
    import avoid_guidance as ag
    torch.set_num_threads(a.threads)
    st = ag.Steer(types.SimpleNamespace(policy=a.policy, mode=5, alpha=1.0, seed=a.seed, obstacle_weight=0.0,
                                        obstacle_margin=0.04, value_ckpt=None))
    venv = ag.AvoidVecEnv(a.n_envs, ag.norm_path(a.policy))
    queue, live = list(range(a.episodes)), {}
    O, A, E, ep_rows = [], [], [], []

    def start(i):
        e = queue.pop(0)
        obs, s = venv.reset([i], [e])[0]
        live[i] = dict(e=e, obs=obs, steps=0, chunk=0)

    for i in range(min(venv.n, len(queue))):
        start(i)
    t0, next_report = time.time(), 500
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        x_T = st.x_T([ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        with torch.no_grad():
            acts, _, _, _ = st.candidates([ep["obs"] for ep in eps], [np.zeros(2, np.float32)] * len(eps),
                                          np.zeros(len(eps)), x_T, 0, 1, [ep["e"] for ep in eps],
                                          [ep["chunk"] for ep in eps])
        chunk = acts[:, 0]
        res = venv.step_chunk(ids, list(chunk.numpy()))
        for j, (i, ep) in enumerate(zip(ids, eps)):
            O.append(ep["obs"])
            A.append(chunk[j].numpy())
            E.append(ep["e"])
            obs, s, n, success, collided, modes = res[j]
            ep["obs"], ep["steps"], ep["chunk"] = obs, ep["steps"] + n, ep["chunk"] + 1
            if success or collided or ep["steps"] >= ag.MAX_STEPS:
                l3 = int(np.argmax(modes[5:9])) + 5 if modes[5:9].any() else -1
                ep_rows.append((ep["e"], l3, int(collided), int(success)))
                del live[i]
                if queue:
                    start(i)
        if len(ep_rows) >= next_report:
            print(f"[collect] {len(ep_rows)} episodes, {time.time() - t0:.0f}s", flush=True)
            next_report += 500
    venv.close()
    ep_rows = np.array(sorted(ep_rows), np.int64)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"{a.policy}.npz"), obs=np.stack(O).astype(np.float32),
                        act=np.stack(A).astype(np.float32), episode=np.array(E, np.int64), ep_rows=ep_rows,
                        seed=a.seed)
    l3 = ep_rows[:, 1]
    print(f"[collect] {a.policy}: {len(ep_rows)} episodes, {len(O)} chunks, level-3 modes 5-8 "
          f"{[float(np.mean(l3 == g)) for g in (5, 6, 7, 8)]}, collisions {ep_rows[:, 2].mean():.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)


def collect_robo(a):
    """exp28: base-policy rollouts of a robomimic DPPO policy (robomimic_guidance's env, sampler and seeds scheme; reset
    seed --seed0 + e, x_T seed (--seed, e, c)). Per episode the label is task success."""
    sys.path.insert(0, os.path.join(REPO, "scripts", "exp19"))
    import robomimic_guidance as rg
    torch.set_num_threads(a.threads)
    g = rg.Guide(types.SimpleNamespace(task=a.policy, gate=a.gate, alpha=1.0, seed=a.seed))
    venv = rg.GuideVecEnv(a.policy, a.n_envs)
    queue, live = list(range(a.episodes)), {}
    O, A, E, ep_rows = [], [], [], []
    max_steps = g.spec["max_steps"]

    def start(i):
        e = queue.pop(0)
        obs, pos = venv.reset([i], [a.seed0 + e])[0]
        live[i] = dict(e=e, obs=obs, pos=pos, steps=0, chunk=0)

    for i in range(min(venv.n, len(queue))):
        start(i)
    t0, next_report = time.time(), 250
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        x_T = g.x_T(a.seed, [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        sel, *_ = g.select([ep["obs"] for ep in eps], [ep["pos"] for ep in eps],
                           np.zeros((len(eps), len(g.spec["arms"])), np.float32), x_T, 0, 1,
                           [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        res = venv.step_chunk(ids, list(sel))
        for j, (i, ep) in enumerate(zip(ids, eps)):
            O.append(np.asarray(ep["obs"], np.float32).ravel())
            A.append(sel[j])
            E.append(ep["e"])
            obs, pos, n, success = res[j]
            ep["obs"], ep["pos"], ep["steps"], ep["chunk"] = obs, pos, ep["steps"] + n, ep["chunk"] + 1
            if success or ep["steps"] >= max_steps:
                ep_rows.append((ep["e"], -1, 0, int(success)))
                del live[i]
                if queue:
                    start(i)
        if len(ep_rows) >= next_report:
            print(f"[collect] {len(ep_rows)} episodes, {time.time() - t0:.0f}s", flush=True)
            next_report += 250
    venv.close()
    ep_rows = np.array(sorted(ep_rows), np.int64)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"{a.policy}.npz"), obs=np.stack(O).astype(np.float32),
                        act=np.stack(A).astype(np.float32), episode=np.array(E, np.int64), ep_rows=ep_rows,
                        seed=a.seed)
    print(f"[collect] {a.policy}: {len(ep_rows)} episodes, {len(O)} chunks, success {ep_rows[:, 3].mean():.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def fit(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    d = np.load(a.data)
    if a.label == "success":  # exp28 robomimic: task success of the chunk's episode
        lab = dict(zip(d["ep_rows"][:, 0].tolist(), (d["ep_rows"][:, 3] == 1).tolist()))
    else:  # Avoid: level-3 mode == gap
        lab = dict(zip(d["ep_rows"][:, 0].tolist(), (d["ep_rows"][:, 1] == a.gap).tolist()))
    y = np.array([float(lab[e]) for e in d["episode"]], np.float32)
    x = torch.as_tensor(np.concatenate([d["obs"].reshape(len(d["obs"]), -1), d["act"].reshape(len(d["act"]), -1)], axis=1))
    episode = d["episode"]
    if a.max_episodes:  # data-scaling ablation: keep the first M collected episodes (ids 0..M-1)
        keep = episode < a.max_episodes
        x, y, episode = x[torch.as_tensor(keep)], y[keep], episode[keep]
    eps = np.unique(episode)
    rng = np.random.default_rng(a.seed)
    val_eps = set(rng.choice(eps, size=len(eps) // 10, replace=False).tolist())
    is_val = np.array([e in val_eps for e in episode])
    tr_eps = np.array(sorted(set(eps.tolist()) - val_eps))
    order = np.argsort(episode, kind="stable")
    starts = np.searchsorted(episode[order], eps)
    groups = dict(zip(eps.tolist(), np.split(order, starts[1:])))
    idx_of = {e: groups[e] for e in tr_eps.tolist()}
    net = Ensemble(x.shape[1], a.members)
    yt = torch.as_tensor(y)
    for m, f in enumerate(net.members):
        boot = np.concatenate([idx_of[e] for e in rng.choice(tr_eps, size=len(tr_eps), replace=True)])
        opt = torch.optim.AdamW(f.parameters(), lr=1e-3, weight_decay=1e-4)
        for epoch in range(a.epochs):
            perm = torch.as_tensor(rng.permutation(boot))
            for b in perm.split(1024):
                loss = nn.functional.binary_cross_entropy_with_logits(f(x[b]).squeeze(-1), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            lv = f(x[torch.as_tensor(is_val)]).squeeze(-1)
            bce = nn.functional.binary_cross_entropy_with_logits(lv, yt[torch.as_tensor(is_val)]).item()
        print(f"[fit] member {m}: val BCE {bce:.4f}", flush=True)
    with torch.no_grad():
        lv = net(x[torch.as_tensor(is_val)])
        mean = lv.mean(0)
        bce = nn.functional.binary_cross_entropy_with_logits(mean, yt[torch.as_tensor(is_val)]).item()
    yv = y[is_val]
    p = yv.mean()
    base_bce = float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))
    out = dict(state=net.state_dict(), in_dim=int(x.shape[1]), members=a.members, hidden=HIDDEN, layers=LAYERS,
               policy=os.path.basename(a.data)[:-4], gap=a.gap, label=a.label, val_bce=bce, val_bce_const=base_bce,
               val_auc=auc(mean.numpy(), yv), n_train_chunks=int((~is_val).sum()), positive_rate=float(y.mean()))
    torch.save(out, a.out)
    print(f"[fit] {a.out}: val BCE {bce:.4f} (constant predictor {base_bce:.4f}), val AUC {out['val_auc']:.3f}, "
          f"positive rate {y.mean():.3f}, {out['n_train_chunks']} train chunks", flush=True)


def load(path, beta):
    """q(obs (B, 4), chunk (B, H, 2) model space) -> (B,) mean logit - beta * std over members (no gradients needed
    for select, but differentiable)."""
    ck = torch.load(path, map_location="cpu")
    net = Ensemble(ck["in_dim"], ck["members"])
    net.load_state_dict(ck["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    def q(obs, a_model):
        lg = net(features(obs, a_model))
        return lg.mean(0) - beta * lg.std(0)

    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["collect", "collect_robo", "fit"])
    p.add_argument("--policy", default="avoid_m2")
    p.add_argument("--episodes", type=int, default=4000)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--data")
    p.add_argument("--gap", type=int, default=5)
    p.add_argument("--label", default="gap", choices=["gap", "success"])
    p.add_argument("--gate", default="/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/gate")
    p.add_argument("--seed0", type=int, default=100000, help="robomimic reset seeds (evaluation uses 1000 + e)")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--max_episodes", type=int, default=0, help="fit on episodes 0..M-1 only (0 = all)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"collect": collect, "collect_robo": collect_robo, "fit": fit}[a.what](a)


if __name__ == "__main__":
    main()
