"""Meeting demo: replay D3IL Avoid episodes exactly as exp21 / exp24 / exp26 ran them, recording what select sees.

record  For one (policy, energy, condition, episode): the robot's xy at every env step and, at every chunk, the N
        candidate chunks' desired paths (des + cumsum(action)), their energies and the executed index. Uses
        avoid_guidance.Steer.candidates with the same seeds as run_condition (x_T per (seed, episode, chunk), re-noise
        per (seed, episode, chunk, 99)), so outcomes equal the logged episodes.csv rows (printed for a check).
fan     At the reset state: N candidates of the first chunk re-noised at each step k (one figure).
render  Animated MP4: one panel per recorded run, candidate fan at each chunk start, executed path, outcome.

    python scripts/demo/avoid_demo.py record --policy avoid_m2 --mode 5 --cond b0:64 --episode 3 --out DIR
    python scripts/demo/avoid_demo.py fan --policy avoid_m2 --mode 5 --n 64 --out DIR
    python scripts/demo/avoid_demo.py render --runs DIR/a.json DIR/b.json --titles "..." "..." --video OUT.mp4"""

import argparse
import json
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "exp21"))

FINISH_Y = 0.4
GAP_LABEL_Y = 0.30


def steer(a):
    import torch
    import avoid_guidance as ag
    torch.set_num_threads(1)
    ns = types.SimpleNamespace(policy=a.policy, mode=a.mode, alpha=1.0, seed=a.seed, obstacle_weight=a.obstacle_weight,
                               obstacle_margin=0.04, value_ckpt=a.value_ckpt)
    return ag, ag.Steer(ns)


def make_env(ag, policy):
    import gym
    import gym_avoiding  # noqa: F401
    from env.gym_utils.wrapper.d3il_lowdim import D3ilLowdimWrapper
    env = D3ilLowdimWrapper(gym.make("avoiding-m5", render=False).unwrapped, normalization_path=ag.norm_path(policy))
    return env, env.env


def record(a):
    import torch
    ag, st = steer(a)
    env, raw = make_env(ag, a.policy)
    obs = env.reset(options={"seed": a.episode})["state"].astype(np.float32)
    k, n = (0, 1) if a.cond == "base" else (int(a.cond[1:].split(":")[0]), int(a.cond.split(":")[1]))
    pos = [raw.robot.current_c_pos[:2].tolist()]
    chunks, steps, success, collided, c = [], 0, False, False, 0
    while not (success or collided or steps >= ag.MAX_STEPS):
        des = np.asarray(raw.prev_action[:2], np.float32).copy()
        active = float(st.q is not None or pos[-1][1] < ag.L3_Y)
        x_T = st.x_T([a.episode], [c])
        acts, e, _, idx = st.candidates([obs], [des], [active], x_T, k, n, [a.episode], [c])
        P = (torch.as_tensor(des)[None, None] + torch.cumsum(st.unnorm(acts[0]), dim=1)).numpy()  # (n, H, 2)
        chunks.append(dict(t=steps, paths=P.round(5).tolist(), energy=e[0].round(5).tolist(), idx=int(idx[0]),
                           active=active))
        for act in acts[0, int(idx[0])].numpy():
            o, r, _, _ = env.step(np.asarray(act, np.float64))
            steps += 1
            pos.append(raw.robot.current_c_pos[:2].tolist())
            success |= float(r) >= 2
            collided = bool(raw.collision)
            if success or collided:
                break
        obs, c = o["state"].astype(np.float32), c + 1
    modes = raw.mode_encoding
    l3 = int(np.argmax(modes[5:9])) + 5 if modes[5:9].any() else -1
    out = dict(policy=a.policy, mode=a.mode, cond=a.cond, episode=a.episode, energy=a.energy_name, pos=pos,
               chunks=chunks, success=int(success), collided=int(collided), mode_l3=l3,
               target=int(l3 == a.mode), steps=steps)
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.policy}_g{a.mode}_{a.energy_name}_{a.cond.replace(':', 'x')}_e{a.episode}.json"
    json.dump(out, open(os.path.join(a.out, name), "w"))
    print(f"[record] {name}: success {success} collided {collided} l3 mode {l3} steps {steps}", flush=True)


def fan(a):
    import torch
    ag, st = steer(a)
    env, raw = make_env(ag, a.policy)
    obs = env.reset(options={"seed": 0})["state"].astype(np.float32)
    des = np.asarray(raw.prev_action[:2], np.float32).copy()
    out = dict(start=raw.robot.current_c_pos[:2].tolist(), des=des.tolist(), ks={})
    for k in range(st.K):
        acts, e, _, _ = st.candidates([obs], [des], [1.0], st.x_T([0], [0]), k, a.n, [0], [0])
        out["ks"][k] = (torch.as_tensor(des)[None, None] + torch.cumsum(st.unnorm(acts[0]), dim=1)).numpy().tolist()
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"fan_{a.policy}.json"), "w"))
    print("[fan] done", flush=True)


# ---------------------------------------------------------------- drawing
def draw_scene(ax, mode):
    import matplotlib.patches as mp
    import avoid_guidance as ag
    ax.add_patch(mp.Rectangle((0.2, -0.35), 0.6, 0.8, fill=False, ec="#c8c8c8", lw=1))
    for (x, y), r in zip(ag.OBST_XY.tolist(), ag.OBST_R.tolist()):
        ax.add_patch(mp.Circle((x, y), r, color="#4a4a4a", zorder=3))
    ax.axhline(FINISH_Y, color="#9c9c9c", lw=0.8, ls="--")
    ax.text(0.79, FINISH_Y + 0.008, "finish", ha="right", va="bottom", fontsize=7, color="#6b6b6b")
    for g, x in ag.GAP_X.items():
        tgt = g == mode
        ax.text(x, GAP_LABEL_Y, f"gap {g}" + (" (target)" if tgt else ""), ha="center", va="bottom", fontsize=7,
                color="#1b64be" if tgt else "#8a8a8a", fontweight="bold" if tgt else "normal")
    ax.set_xlim(0.18, 0.82)
    ax.set_ylim(-0.36, 0.46)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def outcome(run):
    if run["collided"]:
        return "collision", "#d03b3b"
    if run["target"]:
        return f"reached gap {run['mode']}", "#0a8a2a"
    return (f"went through gap {run['mode_l3']}" if run["mode_l3"] > 0 else "did not pass level 3"), "#b06d00"


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import imageio_ffmpeg
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    runs = [json.load(open(p)) for p in a.runs]
    T = max(len(r["pos"]) for r in runs)
    hold = 3  # frames showing each new candidate fan before the robot moves
    sched = []  # (step index per run) per frame
    for t in range(T):
        new_chunk = any(any(ch["t"] == t for ch in r["chunks"]) and t < len(r["pos"]) - 1 for r in runs)
        sched += [t] * (hold if new_chunk else 1)
    sched += [T - 1] * 15
    zoom = {}
    for r in runs:
        ext = [np.abs(np.asarray(ch["paths"]).reshape(-1, 2) - np.asarray(r["pos"][ch["t"]])).max() for ch in r["chunks"]]
        zoom[id(r)] = max(0.02, 1.1 * float(np.percentile(ext, 90)))
    ncol = len(runs)
    fig, axes = plt.subplots(1, ncol, figsize=(3.2 * ncol, 4.8), dpi=100)
    axes = np.atleast_1d(axes)
    fig.suptitle(a.suptitle, fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.01, "light blue: candidate chunks (planned paths)   orange: the one executed   black: robot path",
             fontsize=7.5, color="#4a4a4a")
    writer = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, a.video, dpi=100):
        for t in sched:
            for ax, r, title in zip(axes, runs, a.titles):
                ax.clear()
                draw_scene(ax, r["mode"])
                tt = min(t, len(r["pos"]) - 1)
                cur = [ch for ch in r["chunks"] if ch["t"] <= tt][-1]
                P = np.asarray(cur["paths"])
                for i, p in enumerate(P):
                    if i != cur["idx"]:
                        ax.plot(p[:, 0], p[:, 1], color="#9dc8f7", lw=0.7, alpha=0.7, zorder=2)
                p = P[cur["idx"]]
                ax.plot(p[:, 0], p[:, 1], color="#f47230", lw=2.2, zorder=4)
                xy = np.asarray(r["pos"][: tt + 1])
                ax.plot(xy[:, 0], xy[:, 1], color="#1a1a1a", lw=1.6, zorder=5)
                ax.plot(*xy[-1], "o", color="#1a1a1a", ms=6, zorder=6)
                # zoomed inset: the candidate fan of the current chunk around the robot (chunks span ~1-5 cm)
                c0 = np.asarray(r["pos"][cur["t"]])
                half = zoom[id(r)]
                ins = ax.inset_axes([0.60, 0.02, 0.38, 0.30])
                for i, q in enumerate(P):
                    if i != cur["idx"]:
                        ins.plot(q[:, 0], q[:, 1], color="#84b9f3", lw=0.8, alpha=0.8)
                ins.plot(p[:, 0], p[:, 1], color="#f47230", lw=2)
                ins.plot(xy[-12:, 0], xy[-12:, 1], color="#1a1a1a", lw=1.2)
                ins.plot(*xy[-1], "o", color="#1a1a1a", ms=4)
                ins.set_xlim(c0[0] - half, c0[0] + half)
                ins.set_ylim(c0[1] - half, c0[1] + half)
                ins.set_aspect("equal")
                ins.set_xticks([])
                ins.set_yticks([])
                ins.set_facecolor("white")
                for sp in ins.spines.values():
                    sp.set_color("#9c9c9c")
                ins.set_title("zoom: this chunk's candidates", fontsize=6.5, color="#5c5c58", pad=2)
                ax.set_title(title, fontsize=8.5, loc="left")
                n = len(P)
                ax.text(0.2, -0.355, f"{n} candidate{'s' if n > 1 else ''} per chunk", fontsize=7, color="#6b6b6b",
                        va="bottom")
                if tt == len(r["pos"]) - 1:
                    label, color = outcome(r)
                    ax.text(0.5, 0.0, label, ha="center", va="center", fontsize=11, color="white", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.4", fc=color, ec="none"), zorder=10)
            fig.tight_layout(rect=(0, 0.04, 1, 0.94))
            writer.grab_frame()
    print(f"[render] {a.video} ({len(sched)} frames)", flush=True)


def fanfig(a):
    """Figure from fan(): the first chunk's N candidate paths when branching at k = 0, 3, 5, 7."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.load(open(a.runs[0]))
    ks = [0, 3, 5, 7]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), sharex=True, sharey=True)
    allp = np.concatenate([np.asarray(d["ks"][str(k)]).reshape(-1, 2) for k in ks])
    lo, hi = allp.min(0) - 0.004, allp.max(0) + 0.004
    for ax, k in zip(axes, ks):
        P = np.asarray(d["ks"][str(k)])
        for i, p in enumerate(P):
            ax.plot(*np.vstack([d["des"], p]).T, color="#f47230" if i == 0 else "#257de0", lw=1.6 if i == 0 else 0.7,
                    alpha=1 if i == 0 else 0.45, zorder=3 if i == 0 else 2)
        ax.plot(*d["des"], "o", color="#1a1a1a", ms=4)
        ax.set_title(f"branch at step {k}" + (" (= fresh sample)" if k == 0 else ""), fontsize=9, loc="left")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#dddddd")
    fig.suptitle(f"From one state: the first chunk's {len(P)} candidates (blue) around the unsteered chunk (orange). "
                 "Later branching keeps the candidates close to what the policy would do anyway",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.video, dpi=170, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["record", "fan", "render", "fanfig"])
    p.add_argument("--policy", default="avoid_m2")
    p.add_argument("--mode", type=int, default=5)
    p.add_argument("--cond", default="base")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--obstacle_weight", type=float, default=0.0)
    p.add_argument("--value_ckpt", default=None)
    p.add_argument("--energy_name", default="attractor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--out", default=".")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--titles", nargs="*", default=[])
    p.add_argument("--suptitle", default="")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--video", default="demo.mp4")
    a = p.parse_args()
    {"record": record, "fan": fan, "render": render, "fanfig": fanfig}[a.what](a)


if __name__ == "__main__":
    main()
