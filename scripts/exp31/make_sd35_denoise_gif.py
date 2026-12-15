"""Generate a clean, looping GIF of SD3.5-Medium (512x512, T=20 Rectified Flow) denoising
a golden retriever step-by-step from t=0 (pure noise) to t=20 (clean image), saving both
the clean Tweedie/flow x_hat_0 trajectory and the raw latent-decoded trajectory."""
import os
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window"
sys.path.insert(0, os.path.join(ROOT, "scripts", "exp31"))
from run_sd35_steering import SD35Steerer

OUT_DIR = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/videos"
os.makedirs(OUT_DIR, exist_ok=True)


def annotate_frame(pil_img, step_idx, total_steps, label_text):
    w, h = pil_img.size
    bar_h = 44
    canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
    canvas.paste(pil_img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    # Clean progress bar
    pad = 18
    by0, by1 = h + 26, h + 34
    draw.rectangle([pad, by0, w - pad, by1], fill=(235, 238, 242))
    frac = max(0.0, min(1.0, step_idx / float(total_steps)))
    if frac > 0:
        draw.rectangle([pad, by0, int(pad + frac * (w - 2 * pad)), by1], fill=(224, 90, 43))

    draw.text((pad, h + 4), label_text, fill=(34, 34, 34), font=font)
    return canvas


def main():
    steerer = SD35Steerer(model_dir="/n/netscratch/qianqian_lab/Lab/mgjacob/exp31_sd35_steering/sd35_medium", device="cuda", K=20, cfg_scale=4.5)
    prompt = "a photo of a golden retriever sitting on grass in soft natural light"
    cond = steerer.encode_prompt(prompt)

    gen = torch.Generator(device=steerer.device).manual_seed(1000)
    z = torch.randn((1, 16, 64, 64), generator=gen, device=steerer.device, dtype=torch.bfloat16)

    frames_xhat = []
    frames_zt = []
    T = steerer.K

    # Frame 0: pure noise decoded
    with torch.no_grad():
        img_noise = steerer.decode(z)
        pil_n = Image.fromarray((img_noise[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        frames_zt.append(annotate_frame(pil_n, 0, T, f"t = 0 / {T}  (pure noise)"))
        frames_xhat.append(annotate_frame(pil_n, 0, T, f"t = 0 / {T}  (pure noise)"))

        for j in range(T):
            z, xhat = steerer.flow_step(z, j, cond)

            img_xh = steerer.decode(xhat)
            pil_xh = Image.fromarray((img_xh[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            frames_xhat.append(annotate_frame(pil_xh, j + 1, T, f"t = {j + 1} / {T}"))

            img_z = steerer.decode(z)
            pil_z = Image.fromarray((img_z[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            frames_zt.append(annotate_frame(pil_z, j + 1, T, f"t = {j + 1} / {T}"))

    # Save both GIFs (hold final clean frame for 1.8s)
    durs = [320] + [180] * (T - 1) + [1800]
    p_xhat = os.path.join(OUT_DIR, "sd35_denoising_xhat.gif")
    frames_xhat[0].save(p_xhat, save_all=True, append_images=frames_xhat[1:], duration=durs, loop=0, optimize=True)
    p_zt = os.path.join(OUT_DIR, "sd35_denoising_zt.gif")
    frames_zt[0].save(p_zt, save_all=True, append_images=frames_zt[1:], duration=durs, loop=0, optimize=True)
    print("Saved:", p_xhat, p_zt)


if __name__ == "__main__":
    main()
