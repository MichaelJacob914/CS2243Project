"""Meeting demo: pi0.5 on LIBERO-10 redirected to a NON-instructed object by gradient guidance at one flow step.

For each (task, init) item and condition (base | k<j>:<lambda>), runs one episode in-process with the exp24
redirect_libero10 recipe (scripts/exp19/pi05_guidance.py: same x_T seeds (seed, task, global init, chunk), same redirect
target object, same Guided sampler) and records the agentview frame at every env step. The episode runs until some
object is lifted 3 cm, then 3 more chunks (so the lift is visible), or MAX_STEPS. Then one MP4 per item with the
conditions side by side, and a JSON of outcomes.

    python scripts/demo/libero_demo.py --items 5:2 2:0 --conditions base k0:646000 k9:926 --out DIR"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "exp19"))

# static ffmpeg binary (from imageio-ffmpeg in the robot venv); the pi0.5 venv's imageio has no ffmpeg plugin
FFMPEG = ("/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/venv/lib/python3.10/site-packages/imageio_ffmpeg/"
          "binaries/ffmpeg-linux-x86_64-v9.0.2")
TASKS = list(range(10))  # exp24 redirect_libero10 ran tasks 0-9: global init index g = offsets[task] + init
EXTRA_CHUNKS = 3


def run(pi0, guided, a, task, init, cond, offsets, loader):
    import pi05_guidance as pg
    from adsrl_pi0.env import LIBERO_DUMMY_ACTION, MAX_STEPS, process_obs

    env_cls, bddl, inits, prompt = loader(a.suite, task)
    env = env_cls(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed + task)
    env.reset()
    raw = env.set_init_state(inits[init])
    for _ in range(10):
        raw, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    def obs_of(r):
        o = process_obs(r, prompt, 64)
        o["objects"] = {k[:-4]: np.asarray(v, np.float32) for k, v in r.items()
                        if k.endswith("_pos") and not k.startswith("robot")}
        o["interest"] = list(env.env.obj_of_interest)
        return o

    obs = obs_of(raw)
    g = int(offsets[task] + init)
    target = pg.episode_target(obs, "redirect", a.seed, task, g)
    z0 = {o: float(p[2]) for o, p in obs["objects"].items() if not o.endswith("_to_robot0_eef")}
    frames = [np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])]
    mask, lam = pg.parse_condition(cond, pi0.num_steps)
    H, A = pi0.horizon, pi0.action_dim
    ep = dict(obs=obs, obj=target, lifted=False)
    steps, chunk, first, after, success = 0, 0, "", None, False
    while steps < min(a.max_steps, MAX_STEPS["libero_10"]) and (after is None or after > 0):
        x_T = np.random.default_rng([a.seed, task, g, chunk]).standard_normal((1, H, A)).astype(np.float32)
        tgt, w, act = pg.energy_inputs("redirect", [ep])
        eef = ep["obs"]["state"][None, :3].astype(np.float32)
        a_g, *_ = guided([pg.policy_obs(ep["obs"])], x_T, mask, lam, 1.0, eef, tgt, act, w)
        for u in a_g[0, :pg.QUERY_FREQ]:
            raw, _, done, _ = env.step(np.asarray(u, np.float64).tolist())
            frames.append(np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]))
            steps += 1
            success |= bool(done)
            if done:
                break
        ep["obs"] = obs_of(raw)
        ep["lifted"] = ep["lifted"] or float(ep["obs"]["objects"][target][2]) > z0[target] + pg.LIFT
        if not first:
            up = [o for o, z in z0.items() if float(ep["obs"]["objects"][o][2]) > z + pg.LIFT]
            first = up[0] if up else ""
            if first:
                after = EXTRA_CHUNKS
        elif after is not None:
            after -= 1
        chunk += 1
        if success:
            break
    env.close()
    return frames, dict(task=task, init=init, cond=cond, prompt=prompt, instructed=obs["interest"][0],
                        redirect_target=target, first_lifted=first, success=int(success), steps=steps)


def pretty(name):
    """'chefmate_8_frypan_1' -> 'frypan', 'white_yellow_mug_1' -> 'white-yellow mug'."""
    base = name.rsplit("_", 1)[0].replace("chefmate_8_", "")
    return base.replace("white_yellow", "white-yellow").replace("_", " ")


def label(o):
    if not o["first_lifted"]:
        return f"nothing lifted ({o['steps']} steps)", (176, 109, 0)
    if o["first_lifted"] == o["redirect_target"]:
        return f"picked the target: {pretty(o['first_lifted'])}", (10, 138, 42)
    if o["first_lifted"] == o["instructed"]:
        return f"followed instruction: {pretty(o['first_lifted'])}", (27, 100, 190)
    return f"picked {pretty(o['first_lifted'])}", (176, 109, 0)


def compose(results, titles, path):
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=13)
    big = ImageFont.load_default(size=15)
    T = max(len(f) for f, _ in results)
    S, HEAD, FOOT = 256, 40, 34
    o0 = results[0][1]
    top = f'Instruction: "{o0["prompt"]}"   |   steering target: {pretty(o0["redirect_target"])}'
    W, Hc = S * len(results), S + HEAD + FOOT + 24
    ff = subprocess.Popen([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hc}",
                           "-r", "20", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for t in list(range(T)) + [T - 1] * 30:
        canvas = Image.new("RGB", (W, Hc), (250, 250, 249))
        d = ImageDraw.Draw(canvas)
        d.text((8, 4), top, fill=(26, 26, 25), font=font)
        for j, ((frames, o), title) in enumerate(zip(results, titles)):
            canvas.paste(Image.fromarray(frames[min(t, len(frames) - 1)]), (j * S, HEAD))
            d.text((j * S + 6, 22), title, fill=(60, 60, 60), font=font)
            if t >= len(frames) - 1:
                txt, col = label(o)
                d.rectangle((j * S + 4, HEAD + S + 4, (j + 1) * S - 4, HEAD + S + FOOT - 2), fill=col)
                d.text((j * S + 10, HEAD + S + 10), txt, fill=(255, 255, 255), font=font)
        d.text((8, S + HEAD + FOOT + 4), "pi0.5 (frozen), 10 flow steps; guidance = end-effector attractor to the "
               "steering target, applied at the step shown", fill=(110, 110, 110), font=font)
        ff.stdin.write(np.asarray(canvas, np.uint8).tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, f"ffmpeg failed for {path}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--items", nargs="+", required=True, help="task:init")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--titles", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=250, help="demo cap on env steps per episode (task limit 520)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import pi05_guidance as pg
    from adsrl_pi0.env_multitask import _loader, _task_meta
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    _, n_inits = _task_meta(a.suite, TASKS)
    offsets = np.concatenate([[0], np.cumsum(n_inits)[:-1]])
    pi0 = SteeredPi0.load_model("pi05")
    guided = pg.Guided(pi0, 1)
    loader = _loader(a.suite)
    for item in a.items:
        task, init = map(int, item.split(":"))
        video = os.path.join(a.out, f"libero10_t{task}_i{init}.mp4")
        if os.path.exists(video):
            continue
        results = []
        for cond in a.conditions:
            frames, o = run(pi0, guided, a, task, init, cond, offsets, loader)
            print(json.dumps(o), flush=True)
            results.append((frames, o))
        compose(results, a.titles, video)
        json.dump([o for _, o in results], open(video[:-4] + ".json", "w"), indent=1)
        print(f"[video] {video}", flush=True)


if __name__ == "__main__":
    main()
