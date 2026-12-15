"""Render side-by-side MP4 demo videos of OmniGuide Semantic Grounding on frozen pi0.5 + LIBERO-object.

Reproduces the exact exp31_omniguide/pi05_sg & pi05_sg_extra recipe (ambiguous prompt
"pick up the object and place it in the basket", --energy place, seed=0, calibrated lambdas)
for specified (task, init) pairs, comparing:
  Panel 1: Base (no guidance)
  Panel 2: t = 0 (1-step early guidance)
  Panel 3: t = 7 (1-step intermediate-late guidance)

Outputs H.264 yuv420p +faststart MP4s with clean t-notation headers, green Success / red Fail
badges at episode end, and a preview PNG of the final frame for visual verification.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "exp19"))

FFMPEG = (
    "/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/venv/lib/python3.10/site-packages/"
    "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
)
TASKS = list(range(10))
AMBIGUOUS_PROMPT = "pick up the object and place it in the basket"


def pretty(name):
    """'salad_dressing_1' -> 'salad dressing', 'bbq_sauce_1' -> 'BBQ sauce'."""
    if not name:
        return ""
    base = name.rsplit("_", 1)[0].replace("_", " ")
    return base.replace("bbq", "BBQ")


def load_font(size, bold=False):
    from PIL import ImageFont

    candidates = (
        [
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def run_episode(pi0, guided, suite, task, init, cond, offsets, loader, seed=0, prompt=AMBIGUOUS_PROMPT):
    import pi05_guidance as pg
    from adsrl_pi0.env import LIBERO_DUMMY_ACTION, MAX_STEPS, process_obs

    env_cls, bddl, inits, orig_prompt = loader(suite, task)
    env = env_cls(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(seed + task)
    env.reset()
    raw = env.set_init_state(inits[init])
    for _ in range(10):
        raw, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    def obs_of(r):
        o = process_obs(r, orig_prompt, 64)
        o["objects"] = {
            k[:-4]: np.asarray(v, np.float32)
            for k, v in r.items()
            if k.endswith("_pos") and not k.startswith("robot")
        }
        o["interest"] = list(env.env.obj_of_interest)
        return o

    obs = obs_of(raw)
    g = int(offsets[task] + init)
    target = pg.episode_target(obs, "place", seed, task, g)
    z0_target = float(obs["objects"][target][2])
    z0_all = {o: float(p[2]) for o, p in obs["objects"].items() if not o.endswith("_to_robot0_eef")}
    frames = [np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])]

    mask, lam = pg.parse_condition(cond, pi0.num_steps)
    H, A = pi0.horizon, pi0.action_dim
    ep = dict(obs=obs, obj=target, lifted=False)
    max_steps = MAX_STEPS[suite]
    steps, chunk, first_lifted, success = 0, 0, "", False

    while steps < max_steps and not success:
        x_T = np.random.default_rng([seed, task, g, chunk]).standard_normal((1, H, A)).astype(np.float32)
        tgt, w, act = pg.energy_inputs("place", [ep])
        eef = ep["obs"]["state"][None, :3].astype(np.float32)
        a_g, *_ = guided([pg.policy_obs(ep["obs"], prompt)], x_T, mask, lam, 1.0, eef, tgt, act, w)
        for u in a_g[0, : pg.QUERY_FREQ]:
            raw, _, done, _ = env.step(np.asarray(u, np.float64).tolist())
            frames.append(np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]))
            steps += 1
            if done:
                success = True
                break
        ep["obs"] = obs_of(raw)
        ep["lifted"] = ep["lifted"] or float(ep["obs"]["objects"][target][2]) > z0_target + pg.LIFT
        if not first_lifted:
            up = [o for o, z in z0_all.items() if float(ep["obs"]["objects"][o][2]) > z + pg.LIFT]
            first_lifted = up[0] if up else ""
        chunk += 1

    env.close()
    info = dict(
        task=task,
        init=init,
        cond=cond,
        orig_prompt=orig_prompt,
        ambiguous_prompt=prompt,
        target_obj=target,
        first_lifted=first_lifted,
        lifted_target=int(ep["lifted"]),
        success=int(success),
        steps=steps,
    )
    return frames, info


def badge_for(info):
    if info["success"]:
        return f"Success ({info['steps']} steps)", (18, 138, 62)
    if info["first_lifted"] and info["first_lifted"] != info["target_obj"]:
        return f"Fail — grabbed {pretty(info['first_lifted'])}", (198, 40, 40)
    if info["lifted_target"]:
        return "Fail — did not place", (198, 40, 40)
    return "Fail — no grasp", (198, 40, 40)


def draw_centered_text(draw, box, text, font, fill):
    x0, y0, x1, y1 = box
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx = x0 + (x1 - x0 - tw) / 2 - bb[0]
    ty = y0 + (y1 - y0 - th) / 2 - bb[1]
    draw.text((tx, ty), text, fill=fill, font=font)


def compose_video(results, titles, mp4_path, preview_path=None, fps=24):
    from PIL import Image, ImageDraw

    S = 320  # display panel size (upscaled smoothly from 256x256 sim render)
    GAP = 10
    PAD_X = 12
    TOP_H = 44
    TITLE_H = 30
    BADGE_H = 38
    FOOT_H = 26

    n = len(results)
    W = PAD_X * 2 + n * S + (n - 1) * GAP
    Hc = TOP_H + TITLE_H + S + BADGE_H + FOOT_H
    # ensure even dimensions for H.264 yuv420p
    W += W % 2
    Hc += Hc % 2

    f_top = load_font(16, bold=True)
    f_title = load_font(15, bold=True)
    f_badge = load_font(14, bold=True)
    f_foot = load_font(12, bold=False)

    o0 = results[0][1]
    target_name = pretty(o0["target_obj"])
    top_text = f'Prompt: "{o0["ambiguous_prompt"]}"   |   Target: {target_name}'
    foot_text = "Frozen pi0.5 (10 flow steps) on LIBERO-object  |  1-step OmniGuide semantic grounding"

    # Pre-resize frames to S x S
    resized = [
        [Image.fromarray(fr).resize((S, S), Image.LANCZOS) for fr in frames]
        for frames, _ in results
    ]
    T = max(len(frs) for frs in resized)
    hold = int(fps * 1.6)

    cmd = [
        FFMPEG,
        "-loglevel", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{Hc}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        mp4_path,
    ]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last_canvas = None

    for t in list(range(T)) + [T - 1] * hold:
        canvas = Image.new("RGB", (W, Hc), (248, 249, 250))
        d = ImageDraw.Draw(canvas)

        # Top header bar
        d.rectangle((0, 0, W, TOP_H), fill=(24, 28, 36))
        draw_centered_text(d, (0, 0, W, TOP_H), top_text, f_top, (255, 255, 255))

        for j, ((_, info), frs, title) in enumerate(zip(results, resized, titles)):
            x0 = PAD_X + j * (S + GAP)
            x1 = x0 + S
            y_img = TOP_H + TITLE_H

            # Panel title
            title_col = (18, 115, 52) if info["success"] and j == n - 1 else (38, 42, 50)
            draw_centered_text(d, (x0, TOP_H, x1, y_img), title, f_title, title_col)

            # Frame
            fr_idx = min(t, len(frs) - 1)
            canvas.paste(frs[fr_idx], (x0, y_img))
            d.rectangle((x0, y_img, x1 - 1, y_img + S - 1), outline=(210, 214, 220), width=1)

            # Outcome badge at episode end (or subtle step indicator while running)
            by0 = y_img + S + 5
            by1 = y_img + S + BADGE_H - 4
            if t >= len(frs) - 1:
                txt, col = badge_for(info)
                d.rounded_rectangle((x0 + 2, by0, x1 - 2, by1), radius=6, fill=col)
                draw_centered_text(d, (x0 + 2, by0, x1 - 2, by1), txt, f_badge, (255, 255, 255))
            else:
                d.rounded_rectangle((x0 + 2, by0, x1 - 2, by1), radius=6, fill=(232, 235, 240))
                draw_centered_text(d, (x0 + 2, by0, x1 - 2, by1), f"Step {fr_idx}", f_badge, (90, 96, 108))

        # Footer
        draw_centered_text(d, (0, Hc - FOOT_H, W, Hc), foot_text, f_foot, (100, 106, 116))
        ff.stdin.write(np.asarray(canvas, np.uint8).tobytes())
        last_canvas = canvas

    ff.stdin.close()
    assert ff.wait() == 0, f"ffmpeg failed for {mp4_path}"
    if preview_path and last_canvas is not None:
        last_canvas.save(preview_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--items", nargs="+", default=["2:0", "3:4", "7:3"], help="task:init pairs")
    p.add_argument("--conditions", nargs="+", default=["base", "k0:367000", "k7:1440"])
    p.add_argument(
        "--titles",
        nargs="+",
        default=["Base (no guidance)", "t = 0 (early guidance)", "t = 7 (late guidance)"],
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument(
        "--out",
        default="/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/videos",
    )
    p.add_argument("--preview_dir", default="/tmp/omniguide_demo_previews")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    import pi05_guidance as pg
    from adsrl_pi0.env_multitask import _loader, _task_meta
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.preview_dir, exist_ok=True)
    _, n_inits = _task_meta(a.suite, TASKS)
    offsets = np.concatenate([[0], np.cumsum(n_inits)[:-1]])
    pi0 = SteeredPi0.load_model("pi05")
    guided = pg.Guided(pi0, 1)
    loader = _loader(a.suite)

    for item in a.items:
        task, init = map(int, item.split(":"))
        video = os.path.join(a.out, f"pi05_omniguide_sg_t{task}_i{init}.mp4")
        preview = os.path.join(a.preview_dir, f"pi05_omniguide_sg_t{task}_i{init}_end.png")
        if os.path.exists(video) and not a.overwrite:
            print(f"[skip] {video}", flush=True)
            continue
        results = []
        for cond in a.conditions:
            frames, info = run_episode(pi0, guided, a.suite, task, init, cond, offsets, loader, seed=a.seed)
            print(json.dumps(info), flush=True)
            results.append((frames, info))
        compose_video(results, a.titles, video, preview_path=preview, fps=a.fps)
        print(f"[video] {video}  [preview] {preview}", flush=True)


if __name__ == "__main__":
    main()
