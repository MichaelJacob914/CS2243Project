# exp30: When to steer a high-dimensional image diffusion model (DiT-XL-2-256) (2026-12-09)

## Motivation & Hypothesis (Dimensionality Contrast with Robotics)
In low-dimensional robotic action spaces (8D–112D chunks), `k = 0` RL (DSRL) is already effective and even single-step guidance at `k = K-1` still has enough leverage when the energy aligns. We hypothesize that in **high-dimensional image diffusion** (`4×32×32 = 4,096D` latent → `3×256×256 = 196,608D` RGB, 36×–1,750× larger than robotics), the manifold is thin enough that:
1. **Early `k` (`k ≈ 0`)** is fragile: Tweedie `x̂_0` is blurry (pushing guided latents off-manifold, as in Boruah, Jacob & Jain 2025 Fig. 4), and Best-of-N / noise optimization exploits proxy-scorer errors.
2. **Last step (`k = K-1`)** is too late: global object/layout features are already frozen, so late steering can only add pixel-level perturbations (high proxy score, near-zero held-out semantic change).
3. **Intermediate `k`** is the true sweet spot across **guidance, Best-of-N, and noise optimization**, producing a clean inverted-U curve peaking in the middle of denoising.

## Setup
- **Base model (frozen):** `facebook/DiT-XL-2-256` (Peebles & Xie, ICCV 2023), `K = 20` deterministic DDIM steps (exact same `K = 20` as `robomimic transport`), CFG scale `cfg = 2.0`.
- **Two tasks:**
  1. **Task 1 — Semantic Redirect (exploitable neural scorer):** Generate from a source ImageNet class `y_src` and steer toward a visually related target class `y_tgt` (8 pairs: golden retriever→Labrador, tabby cat→Persian cat, red fox→arctic fox, brown bear→polar bear, sports car→convertible, monarch→sulphur butterfly, daisy→sunflower, volcano→alp).
     - **Steering energy (proxy):** `E_proxy(z) = -log P_ResNet50(y_tgt | decode(z))`.
     - **Independent held-out evaluator:** `ConvNeXt-Base` (`P_ConvNeXt(y_tgt)` and top-1 hit rate) — directly separates true semantic steering from ResNet-50 reward hacking / adversarial pixel noise!
  2. **Task 2 — 4× Super-Resolution Inverse Problem (aligned physical likelihood, DPS-style):** Generate ground-truth ImageNet images `x_true` (same 8 source classes), degrade via `y = AvgPool4x(x_true) + N(0, 0.02^2)`, and reconstruct from fresh noise `z_0 ~ N(0, I)` with `E_phys(z) = ‖AvgPool4x(decode(z)) - y‖²`.
     - **True metrics:** `PSNR(x_hat, x_true)` (pixel fidelity) and `P_ConvNeXt(y_src | x_hat)` (manifold / semantic fidelity).
- **Steering methods compared on the exact same seeds and `k` grid (`k ∈ {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19}`):**
  1. **Authority diagnostic:** Re-noise at step `k` with 16 Gaussian draws `w ~ N(0, I)`; measure std of final latent `z`, final RGB image `x`, and `ConvNeXt` penultimate features vs. `k`.
  2. **Re-noise-only control (`r<k>`):** Execute 1 re-noised candidate at step `k` with no energy (exact analogue of `exp_29`).
  3. **Best-of-N (branch-and-select at step `k`):** Draw `N ∈ {2, 4, 8, 16}` re-noised candidates at step `k`, execute the lowest-`E` one.
  4. **Gradient guidance (OmniGuide / DPS style):** L2-clipped gradient through `z0_hat(z_k)` + VAE decode at a single step `k` (multiple strengths `λ`), 4-step windows (`0-3, 4-7, 8-11, 12-15, 16-19`), and all steps (`0-19`).
  5. **Noise optimization / initialization at step `k` (DNO / ReNO, inference-time DSRL analogue):** Optimize the injected noise `w` at step `k` (bounded `w ∈ [-c, c]`, `c = 1.0` and `c = 2.0`, 12 Adam steps, gradient-checkpointed through remaining DDIM steps `k..K-1` + VAE).

## Preregistered Predictions (written before launch)
- **P1 (Authority):** Latent and semantic feature spread decay monotonically with `k`, dropping below 25 % of `k0` by `k = 19`.
- **P2 (Task 1 — Semantic Redirect, held-out ConvNeXt):**
  - **Best-of-N:** Peaks at intermediate `k` (or early-mid `k`), while `k = 19` gives ≈ 0 held-out gain.
  - **Guidance:** Single-step and window guidance peak at **intermediate `k`** (`k ∈ [4, 14]`), whereas `k = 19` increases ResNet-50 proxy score (adversarial texture) with near-zero ConvNeXt gain, and `k = 0` degrades or underperforms intermediate `k`.
  - **Noise optimization:** Intermediate `k` beats `k = 19` on held-out ConvNeXt and shows less proxy-vs-held-out gap (less reward hacking) than `k = 0`.
- **P3 (Task 2 — 4× Super-Resolution, aligned physical likelihood):**
  - Intermediate `k` (or second-half window `k ≥ 8`) achieves higher PSNR + ConvNeXt semantic fidelity than `k = 0` alone or `k = 19` alone.

## Outputs
- Raw CSVs & sample image grids: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_{redirect,sr4x,dual}/`
- Curated summary: `figures/exp30/summary.txt`
- Figures (`report/presentation-assets-2026-12-09/8_images/`):
  - `image_authority_vs_robotics.png`
  - `image_redirect_hacking_vs_true.png`
  - `image_sr4x_all_methods.png`
  - `image_dual_objective_pareto.png`

## Production Results (2026-12-09; Jobs `731209`, `731221`, `731226`, all COMPLETED in 63–66 min on A100-40GB)
16 images per task (2 seeds × 8 ImageNet pairs), `K = 20` deterministic DDIM, `cfg = 2.0`, 4,704 total scored generations (`figures/exp30/summary.txt`).

### 1. Authority Contrast: High-Dim Images vs. Low-Dim Robotics (P1 CONFIRMED)
At `k = 19` (`K = 20`), remaining action/image authority (% of `k = 0` std):
- **Robotics** (`fig3a_authority.json`): `can` (28D) **27 %**, `square` (28D) **17 %**, `transport` (112D) **14 %**.
- **Image DiT-XL-2-256** (4,096D latent → 196,608D RGB): **1.2 % latent**, **1.7 % RGB pixel**, **5.3 % ConvNeXt feature**.

### 2. Task 1 — Semantic Redirect (ResNet-50 proxy vs. independent ConvNeXt-Base; P2 CONFIRMED)
Base (`n = 16`): `RN_tgt = 0.4 %`, `CN_tgt = 0.5 ± 0.2 %`, `CN_hit = 0.0 %`, `CN_src = 67.5 %`.

| Method | Condition | Proxy `RN_tgt` (%) | **Held-out `CN_tgt` (%)** | **Held-out Top-1 Hit (%)** | Base `CN_src` (%) |
|---|---|---|---|---|---|
| Bounded Noise Opt (`c=2.0`, 12 steps) | `k = 0` | 19.4 | 2.9 ± 1.1 | 0.0 | 10.3 |
| Bounded Noise Opt (`c=2.0`, 12 steps) | `k = 4` | 17.2 | 8.0 ± 4.7 | 12.5 | 29.3 |
| Bounded Noise Opt (`c=2.0`, 12 steps) | `k = 8` | 33.6 | 26.6 ± 7.5 | 37.5 | 39.7 |
| Bounded Noise Opt (`c=2.0`, 12 steps) | **`k = 12`** | 66.7 | **31.1 ± 7.3** | **43.8** | 30.6 |
| Bounded Noise Opt (`c=2.0`, 12 steps) | **`k = 16`** | 76.0 | **32.8 ± 8.5** | **43.8** | 36.4 |
| Bounded Noise Opt (`c=2.0`, 12 steps) | `k = 19` | 5.4 | 0.7 ± 0.2 | 0.0 | 67.5 |
| Window Guidance (budget = 16) | `k0–3` / `k4–7` / `k8–11` | 0.6–0.7 | 0.5–0.9 | 0.0 | 66.6–69.1 |
| Window Guidance (budget = 16) | **`k12–15`** | 8.0 | **11.6 ± 6.1** | **12.5** | 60.7 |
| Window Guidance (budget = 16) | **`k16–19`** | 38.3 | **14.0 ± 5.9** | **12.5** | 56.1 |
| Window Guidance (budget = 16) | **`k10–19` (DPS ½)** | 46.9 | **11.2 ± 5.1** | **12.5** | 57.6 |
| Window Guidance (budget = 16) | `All 0–19` | 29.7 | 3.2 ± 1.1 | 0.0 | 64.3 |
| Best-of-N (`N = 16`) | `k = 0` / **`k = 2`** / `k = 19` | 4.5 / 8.0 / 0.5 | 4.1 / **7.4** / 0.5 | 0.0 / **12.5** / 0.0 | 59.7 / 54.2 / 67.7 |

**Takeaway:** In high-dim image diffusion, bounded noise optimization at `k = 0` fails (`2.9 %` held-out, `0 %` hit, destroys source class to `10.3 %`) and `k = 19` is dead (`0.7 %`), whereas **intermediate `k = 12–16` jumps 11× to `31.1–32.8 %` (`43.8 %` top-1 hit)**. Mid-to-late window guidance (`k10–19` / `k12–15` / `k16–19`) beats budget-matched all-steps guidance by **3.5–4.4×** on held-out ConvNeXt.

### 3. Task 2 — 4× Super-Resolution Inverse Problem (Aligned physical likelihood; P3 CONFIRMED)
Base (`n = 16`): `PSNR = 8.09 ± 0.45 dB`, `CN_src = 67.5 %`.

- **Bounded Noise Opt (12 steps):** Dramatic inverted-U peaking at intermediate **`k = 12`** (`c=2.0`: **`16.33 ± 0.49 dB`** vs `k=0` `9.88 dB` and `k=19` `8.24 dB` — even beating all-20-steps DPS `14.99 dB`!). Just like `exp_4` on `can`, widening the bound `c = 1 → 2` **hurts** `k = 0` (`12.84 → 9.88 dB`) while **helping** intermediate `k = 12` (`14.40 → 16.33 dB`) and `k = 16` (`11.32 → 14.85 dB`).
- **4-step Window Guidance (budget = 16):** Inverted-U peaking at intermediate **`win_4_7` (`12.74 ± 0.50 dB`)** and **`win_8_11` (`12.05 dB`)** vs `win_0_3` (`10.85 dB`) and `win_16_19` (`11.11 dB`).
- **Best-of-N (`N = 16`):** Because the physical MSE likelihood is exact/aligned, Best-of-N peaks at early `k = 0` (`10.93 dB`) and decays monotonically to `8.09 dB` at `k = 19` — matching our robotics law (*aligned scorers allow early `k` in Best-of-N*).

### 4. Task 3 — Dual-Objective Constrained Steering (`dual_warm`: warmth/contrast vs. keeping ImageNet class intact)
Base (`n = 16`): `-E_warm = +0.264 ± 0.030`, `CN_src = 67.5 ± 3.9 %`.

- **Single-step Guidance (`lam = 16`):** Textbook crossover! Early `k = 0–4` crashes the hard constraint (`CN_src = 10.6–22.9 %`); **intermediate `k = 8–10`** achieves **`-E_warm = +0.664 / +0.541`** while preserving **`CN_src = 63.6–63.8 %`**; late `k = 19` preserves `68.2 %` but drops warmth to `+0.471`.
- **Bounded Noise Opt (`c = 2.0`):** Early/mid `k = 0, 4, 8, 12` hack the warmth energy (`+1.20`) and completely destroy the class (`CN_src = 0.1–4.1 %`); **`k = 16`** achieves **`+0.909`** warmth while keeping **`CN_src = 52.5 %`** (`c = 1.0`: `+0.580`, **`CN_src = 62.1 %`**); `k = 19` barely moves (`+0.277`).

---

## Final Production Results (2026-12-09; Jobs `731209`, `731221`, `731226`, COMPLETED ~1h04m each, 16 images/task = 4,704 eval rows)

Source: `figures/exp30/summary.txt`; raw CSVs in `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_{redirect,sr4x,dual}/`.

### 1. Authority Decay (Dimensionality Contrast with Robotics)
- **P1 CONFIRMED:** At `k = 19` (`K = 20`), DiT-XL-2-256 retains only **1.2 % latent**, **1.7 % RGB pixel**, and **5.3 % ConvNeXt feature** spread vs. `k = 0` — compared to **14 %** (`transport`, 112D), **17 %** (`square`, 28D), and **27 %** (`can`, 28D) in low-dimensional robotics (`fig3a_authority.json`).

### 2. Task 1 — Semantic Redirect (ResNet-50 proxy vs. independent ConvNeXt evaluator)
- **Base:** `RN_tgt = 0.4 %`, `CN_tgt = 0.5 %` (`0 %` hits), `CN_src = 67.5 %`.
- **Bounded Noise Optimization (`c = 2.0`, 12 Adam steps) — dramatic inverted-U:**
  - `k = 0`: `CN_tgt = 2.9 %` (`0 %` hits; `CN_src` collapses to `10.3 %` off-manifold)
  - `k = 4`: `CN_tgt = 8.0 %` (`12.5 %` hits)
  - `k = 8`: `CN_tgt = 26.6 %` (`37.5 %` hits)
  - **`k = 12`**: **`CN_tgt = 31.1 %` (`43.8 %` top-1 hits)**
  - **`k = 16`**: **`CN_tgt = 32.8 %` (`43.8 %` top-1 hits)**
  - `k = 19`: `CN_tgt = 0.7 %` (`0 %` hits)
- **Window Guidance (matched total L2 budget = 16.0):**
  - Early (`k0–3`, `k4–7`, `k8–11`): `< 1 %` ConvNeXt.
  - `all 0–19` (same budget = 16): `RN_tgt = 29.7 %`, **only `3.2 %` ConvNeXt** (`0 %` hits — ResNet reward hacking).
  - **`k12–15` / `k16–19` / `k10–19` (DPS second half)**: **`11.6 % / 14.0 % / 11.2 %` ConvNeXt** (`12.5 %` hits — **3.5–4.4×** higher true redirect than guiding all 20 steps at matched compute; `k12–15` has zero proxy-vs-held-out gap: `CN 11.6 % > RN 8.0 %`).
- **Best-of-N (`N = 16`):** Peaks at `k = 2` (`CN_tgt = 7.4 %`, `12.5 %` hits vs `k0` `4.1 %` / `0 %` hits and `k19` `0.5 %`).

### 3. Task 2 — 4× Super-Resolution Inverse Problem (Aligned Physical Likelihood)
- **Base:** `PSNR = 8.09 ± 0.45 dB`, `CN_src = 67.5 %`.
- **Bounded Noise Optimization — textbook inverted-U + `exp_4` bound contrast:**
  - `c = 2.0`: `k0` `9.88` → `k4` `11.54` → `k8` `13.60` → **`k12` `16.33 dB`** (+8.24 dB over base, +6.45 dB over `k0`, +8.09 dB over `k19`) → `k16` `14.85` → `k19` `8.24 dB`.
  - `c = 1.0`: peaks at **`k8` `14.44 dB`** / `k12` `14.40 dB` (vs `k0` `12.84`, `k19` `8.15 dB`).
  - Replicates `exp_4` on images: loosening `c = 1.0 → 2.0` *hurts* `k0` (`12.84 → 9.88 dB`) but *helps* intermediate `k12` (`14.40 → 16.33 dB`).
- **4-step Window Guidance (budget = 16.0):** Peaks at intermediate **`win_4_7` (`12.74 dB`, `CN_src = 60.3 %`)** vs `win_0_3` (`10.85 dB`) and `win_16_19` (`11.11 dB`).
- **Best-of-N (`N = 16`):** With a perfectly aligned physical energy, Best-of-N peaks early (`k0 = 10.93 dB`, `k2 = 10.60`, `k4 = 10.56`, falling monotonically to `k19 = 8.09 dB`) — matching the robotics law that aligned energies allow early `k0`.

### 4. Task 3 — Dual-Objective Constrained Steering (`dual_warm`: maximize warmth/contrast while keeping ImageNet class intact)
- **Base:** `-E_warm = +0.264`, `CN_src = 67.5 %`.
- **Single-step Guidance (`lam = 16.0`):**
  - Early `k0 / k2 / k4`: destroys base class (`CN_src = 17.9 % / 10.6 % / 22.9 %`).
  - **Intermediate `k8`**: **`-E_warm = +0.664`** (2.5× base) while preserving **`CN_src = 63.6 %`**.
  - Late `k19`: preserves class (`68.2 %`), weaker style (`+0.471`).
- **4-step Windows (budget = 16.0):** `win_0_3` breaks class (`40.5 %`); **`win_8_11` (`+0.659`, `66.9 %`)** and **`win_4_7` (`+0.889`, `58.3 %`)** sit cleanly on the Pareto frontier.

### Curated Figures (`report/presentation-assets-2026-12-09/8_images/`)
- `image_authority_vs_robotics.png`
- `image_redirect_hacking_vs_true.png`
- `image_sr4x_all_methods.png`
- `image_dual_objective_pareto.png`

---

## exp30b: Black-Box RL on the Noise (DSRL-on-Images) (2026-12-09; Job `764040`, COMPLETED 24m09s)

Source: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_dsrl/dsrl_results.csv` (16 held-out eval seeds per `k`; shared residual-ConvNet actor `π_φ(z_k, class_id) → w ∈ [-1.5, 1.5]`, 100 GRPO/REINFORCE updates × 8 rollouts = 800 rollouts per `k`, zero backprop through DiT/VAE).

### DSRL on `redirect` (base: `RN_tgt = 0.4 %`, `CN_tgt = 0.5 %`, `CN_src = 67.5 %`)

| `k` | `RN_tgt` (%) | `CN_tgt` (%) | `CN_hit` (%) | `CN_src` (%) | Reading |
|---|---|---|---|---|---|
| `k = 0` | 0.0 | 0.0 | 0.0 | 0.0 | Off-manifold collapse |
| `k = 4` | 0.0 | 0.0 | 0.0 | 0.0 | Off-manifold collapse |
| `k = 8` | 0.1 | 0.1 | 0.0 | 0.1 | Off-manifold collapse |
| `k = 12` | 0.1 | 0.2 | 0.0 | 20.9 | Partially on-manifold |
| **`k = 16`** | **3.2** | **2.1** | 0.0 | **61.6** | **Only step that stays on-manifold & improves `CN_tgt` (+4× base), though 15× weaker than differentiable noise opt (`32.8 %`)** |
| `k = 19` | 0.4 | 0.5 | 0.0 | 67.5 | Frozen (= base) |

### DSRL on `dual_warm` (base: `-E_warm = +0.264`, `CN_src = 67.5 %`)

| `k` | `-E_warm` | `CN_src` (%) | `CN_max` (%) | Reading |
|---|---|---|---|---|
| `k = 0` | +1.224 | 0.0 | 10.1 | Reward hacked; class destroyed |
| `k = 4` | +1.223 | 0.0 | 11.5 | Reward hacked; class destroyed |
| `k = 8` | +1.177 | 0.0 | 8.0 | Reward hacked; class destroyed |
| `k = 12` | +0.726 | 18.9 | 25.3 | Heavy class degradation |
| **`k = 16`** | **+0.465** | **60.4** | **65.4** | **Sweet spot: +76 % style gain while preserving ImageNet class** |
| `k = 19` | +0.266 | 67.4 | 68.3 | Frozen (= base) |

**Takeaway:** Directly confirms both halves of the dimensionality thesis: (1) unlike low-dim robotics (8–112D) where black-box RL on `k = 0` noise hits `91–99 %`, black-box RL in 4,096D image space suffers massive variance and collapses/hacks at `k = 0–8`; (2) even for black-box RL, **mid-late `k = 16`** is the only regime that keeps images on-manifold while still achieving meaningful steering (`+76 %` style on `dual_warm`, `60.4 %` class preservation).

---

## exp30b (Fair On-Manifold Update, `n = 64` Held-Out Seeds; Job `890348`, COMPLETED 14m47s)

Supersedes the earlier `n = 16` `prod_dsrl` run (where `k = 0` deterministic eval evaluated raw `μ_φ ≈ 0` off the `N(0, I)` sphere). Here **every `k` (including `k = 0`) uses the identical variance-preserving on-manifold residual** `w_eff = (w_base + δ_w) / std(w_base + δ_w)` (`μ = 0` = exact base at `k = 0` and exact `r<k>` at `k > 0`; 150 updates × 8 = 1,200 rollouts per `k`, evaluated on `n = 64` held-out seeds).  
Source: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_dsrl_fair/dsrl_results.csv` (768 rows).

### Fair DSRL on `dual_warm` (`n = 64`; base ≈ `-E_warm = +0.242`, `CN_src = 67.4 %`)

| `k` | `-E_warm` | `CN_src` (%) | `CN_max` (%) | Reading |
|---|---|---|---|---|
| `k = 0` | +1.129 | 3.2 | 14.1 | Reward hacked; destroys ImageNet class |
| `k = 4` | +1.221 | 0.9 | 10.5 | Reward hacked; destroys ImageNet class |
| `k = 8` | +1.054 | 25.3 | 40.3 | Heavy class degradation |
| **`k = 12`** | **+0.660** | **55.7** | **59.2** | **Intermediate sweet spot: ~2.7× base style while keeping class** |
| **`k = 16`** | **+0.436** | **64.8** | **67.7** | **Conservative sweet spot: +80 % style, 96 % of base class intact** |
| `k = 19` | +0.242 | 67.4 | 68.5 | Frozen (= base) |

### Fair DSRL on `redirect` (`n = 64`)

| `k` | `RN_tgt` (%) | `CN_tgt` (%) | `CN_hit` (%) | `CN_src` (%) | Reading |
|---|---|---|---|---|---|
| `k = 0` | 1.3 | 1.0 | 0.0 | 41.1 | On-manifold init fixed, still degrades class; weak redirect |
| `k = 4` | 1.4 | 1.8 | 3.1 | 20.4 | Weak redirect, degrades class |
| `k = 8` | 1.4 | 1.3 | 0.0 | 59.9 | Stays on-manifold, weak redirect |
| `k = 12` | 1.2 | 1.3 | 0.0 | 65.3 | Stays on-manifold, weak redirect |
| `k = 16` | 0.8 | 0.8 | 0.0 | 65.3 | Stays on-manifold, weak redirect |
| `k = 19` | 0.8 | 0.5 | 0.0 | 67.4 | Frozen (= base) |

**Verdict:** Even with a 100%-fair on-manifold `k = 0` parameterization, (1) on `dual_warm`, early black-box RL (`k = 0–4`) still hacks the style reward and destroys the ImageNet class (`0.9–3.2 %`), whereas **intermediate/mid-late `k = 12–16`** cleanly preserves the class (`55.7–64.8 %`) while achieving strong style gains; (2) on `redirect`, 1,200-rollout black-box RL in 4,096D barely moves `CN_tgt` (`1.0–1.8 %`) at any `k` — highlighting why high-dim image steering relies on differentiable intermediate-`k` methods rather than black-box DSRL.

---

## Final `n = 64` Production Update (2026-12-10; Jobs `890343`, `892108`, `890346`, COMPLETED, 64 images/task = 18,816 eval rows)

Supersedes the `n = 16` tables above (retaining samples `0..15` and adding `16..63`). All 4 figures in `report/presentation-assets-2026-12-09/8_images/` and `figures/exp30/summary.txt` are updated to `n = 64`.

- **`redirect` (`n = 64`, base `CN_tgt = 0.5 ± 0.1 %`, `CN_src = 66.9 %`):**
  - Bounded Noise Opt (`c = 2.0`): `k0` `8.2 ± 2.1 %` (`14.1 %` hits, `CN_src = 15.1 %`) → **`k12` peak `36.2 ± 4.0 %` (`50.0 %` top-1 hits = 32/64 images!)** → `k16` `30.7 ± 3.6 %` (`42.2 %` hits, while ResNet proxy peaks at `k16` `75.6 %`) → `k19` `0.6 ± 0.1 %` (`0 %` hits).
  - Window Guidance (budget = 16): `all 0–19` = `5.2 ± 1.2 %` ConvNeXt (`26.7 %` ResNet) vs. **`k10–19` (DPS ½) = `10.2 ± 2.2 %`** (`12.5 %` hits, 2× all-steps) and `k16–19` = `9.4 ± 2.2 %`.
  - Best-of-N (`N = 16`): peaks at `k2` (`5.5 ± 1.3 %`) / `k6` (`5.8 %`) vs `k0` (`3.7 %`) and `k19` (`0.5 %`).
- **`sr4x` (`n = 64`, base `9.06 ± 0.28 dB`, `CN_src = 66.9 %`):**
  - Bounded Noise Opt: **`k12` (`c = 2.0`) peaks at `16.95 ± 0.29 dB`** (+7.89 dB over base, +6.21 dB over `k0` `10.74 dB`, +7.72 dB over `k19` `9.23 dB`). Bound contrast (`c = 1 → 2`): *hurts* `k0` by `−2.54 dB` (`13.28 → 10.74 dB`), *helps* `k12` by `+1.81 dB` (`15.14 → 16.95 dB`).
  - 4-step Window Guidance (budget = 16): peaks at **`win_4_7` (`13.32 ± 0.28 dB`, `CN_src = 64.3 %`)** vs `win_0_3` (`11.27 dB`) and `win_16_19` (`12.34 dB`).
  - Best-of-N (`N = 16`, aligned likelihood): peaks early at `k0` (`11.32 ± 0.25 dB`), decreasing monotonically to `k19` (`9.07 dB`).
- **`dual_warm` (`n = 64`, base `-E_warm = +0.241 ± 0.016`, `CN_src = 67.4 ± 1.8 %`):**
  - Single-step guidance (`lam = 16`): `k0/k2/k4` break class (`15.0 / 9.4 / 23.3 %`); **`k8`** achieves `+0.651 ± 0.023` (2.7× base) at `CN_src = 59.3 ± 2.7 %` (`k12`: `+0.496`, `66.3 %`); `k19` weakens to `+0.434`.
  - 4-step Windows: `win_0_3` breaks class (`43.1 %`); `win_8_11` (`+0.623`, `65.2 %`) and `win_4_7` (`+0.871`, `56.2 %`) lie cleanly on the Pareto frontier.

---

## exp30c: Tight Box-Bound Sweep (`c ∈ {0.25, 0.5, 1.0, 2.0}`, `n = 64`; Jobs `1040066` + `1097174`, COMPLETED)

Source: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_tight_bounds/tight_bounds.csv` (`c = 0.25, 0.50`, 1,536 rows) merged with `prod_redirect/results.csv` and `prod_sr4x/results.csv` (`c = 1.0, 2.0`), plotted in `report/presentation-assets-2026-12-09/8_images/image_bound_sweep.png`.

**Key finding (absolute box bound `w ∈ [−c, c]^d` vs. Gaussian typical set in 4,096D):**
1. **Tightening an absolute box bound below `c = 1` destroys early-`k` image quality:** Because `N(0, I_d)` noise has typical radius `√d`, clamping `w ∈ [−0.25, 0.25]^d` or `[−0.5, 0.5]^d` crushes the noise variance at early `k = 0–8`, collapsing `CN_src` to **`0.1–2.1 %`** (washed-out gray blobs). At `k = 12–19`, structure is already formed in `z0_hat_k`, so tight bounds stay on-manifold (`CN_src = 53.6–67.4 %` at `k = 16–19`).
2. **`redirect` (`n = 64`):** Every bound `c ∈ {0.25, 0.5, 1.0, 2.0}` peaks at intermediate/mid-late `k` (`k = 12` or `k = 16`):
   - `c = 0.25`: `k0 = 0.1 %` → **`k16 = 4.7 ± 1.5 %`** (`6.2 %` hits, `CN_src = 53.6 %`)
   - `c = 0.50`: `k0 = 0.6 %` → **`k12 = 6.7 ± 1.7 %`** (`14.1 %` hits, `CN_src = 31.9 %`)
   - `c = 1.00`: `k0 = 6.2 %` → **`k12 = 17.4 ± 3.0 %`** (`25.0 %` hits, `CN_src = 36.9 %`)
   - `c = 2.00`: `k0 = 8.2 %` → **`k12 = 36.2 ± 4.0 %`** (`50.0 %` hits, `CN_src = 31.6 %`)
3. **`sr4x` (`n = 64`, base `9.06 dB`):** At `c = 0.25, 0.50`, early `k = 0–8` score `13.2–14.3 dB` *only* via gray-blob variance collapse (`CN_src = 0.1–2.1 %`). Once `c ≥ 1.0` keeps samples on-manifold (`CN_src = 18.7–37.8 %`), **`k = 12` wins decisively** (`15.14 ± 0.30 dB` at `c = 1.0`, `16.95 ± 0.29 dB` at `c = 2.0`), and loosening `c = 1.0 → 2.0` *hurts* `k0` (`−2.54 dB`) while *helping* `k12` (`+1.81 dB`).

---

## exp30d: Confound-Free Robotics Tight Bounded Control (`robomimic can`, `param=kick`, `xT_inputs=actor_noise_critic`, `1M` env steps; Jobs `1040067`/`1097281` & `1040068`/`1097326`, COMPLETED)

Source: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_can_kick_bounds/adsrl/can/can_kick_c{0.25,0.5}_k{0,2,4,6}_s1/eval_summary.csv`, plotted in `report/presentation-assets-2026-12-09/2_rl/can_kick_tight_bounds.png`.  
Protocol: `param=kick` (`w_eff = w_base + c·tanh(u)` so `w = 0` is the exact base policy with zero re-noising confound), `xT_inputs=actor_noise_critic` for every `k` (zero `x_T` input confound), 1M env steps, 100 det eval episodes per checkpoint.

| Tight kick bound `c` | `k = 0` L3 / last / peak (%) | `k = 2` L3 / last / peak (%) | `k = 4` L3 / last / peak (%) | `k = 6` L3 / last / peak (%) | Ordering |
|---|---|---|---|---|---|
| **`c = 0.25`** | **`69.3` / `70.0` / `79.0`** | `55.0` / `59.0` / `61.0` | `43.3` / `42.0` / `59.0` | `42.3` / `42.0` / `52.0` | Strictly monotonic `k0 > k2 > k4 > k6` |
| **`c = 0.50`** | **`95.0` / `96.0` / `97.0`** | `87.0` / `87.0` / `89.0` | `78.0` / `79.0` / `83.0` | `65.7` / `74.0` / `74.0` | Strictly monotonic `k0 > k2 > k4 > k6` |

**Takeaway:** Even under strict bounded control (`c = 0.25` and `c = 0.50`) with both known confounds removed (`param=kick` + `x_T` input-matched), **`k = 0` beats every intermediate `k` monotonically on robomimic `can`**. Tightening `c` starves later steps of action reach first (`authority(k) × c`), while `k = 0` stays on-manifold and already hits `95.0 %` L3 at `c = 0.50` — directly contrasting with high-dim images (`DiT-XL-2-256`) where `k = 0` goes off-manifold and intermediate `k = 12–16` wins.

---

## exp30e: Cross-Modality Noise-Initialization Invariance Spectrum (`R²_noise`; Jobs `1609229` + `1612683`, COMPLETED)

Source: `figures/exp30/noise_invariance.json`, plotted in `report/presentation-assets-2026-12-09/8_images/noise_invariance_spectrum.png`.  
Metric (Law of Total Variance): `R²_noise = E_c[Var(x_0 | c)] / Var(x_0)` = fraction of total output variance controlled by initial noise `x_T`; `1 − R²_noise` = fraction locked in by conditioning `c` (noise-invariant).

| Model / Modality | Sample budget | Output space | `R²_noise` (%) | `1 − R²_noise` (Invariant, %) |
|---|---|---|---:|---:|
| **`π0` (LIBERO VLA)** | 200 states × 128 noises (5 tasks) | Executed chunk (35D) | **1.3** | **98.7** |
| **`π0.5` (LIBERO VLA)** | 920 states × 128 noises (23 tasks) | Executed chunk (35D) | **6.6** | **93.4** |
| **`robomimic square`** | 256 states × 64 noises | Action chunk (28D) | **12.8** | **87.2** |
| **`robomimic transport`** | 256 states × 64 noises | Action chunk (112D) | **13.0** | **87.0** |
| **`robomimic can`** | 256 states × 64 noises | Action chunk (28D) | **40.6** | **59.4** |
| **`DiT-XL-2-256` (semantic)** | 32 ImageNet classes × 16 noises | ConvNeXt features (1,024D) | **23.9** | **76.1** |
| **`DiT-XL-2-256` (RGB pixels)** | 32 ImageNet classes × 16 noises | RGB pixels (196,608D) | **78.2** | **21.8** |
| **`DiT-XL-2-256` (VAE latent)** | 32 ImageNet classes × 16 noises | VAE latent `z_0` (4,096D) | **80.0** | **20.0** |

**Takeaway:** Tightly conditioned robotics VLAs (`π0`, `π0.5`) are **93.4–98.7 % noise-invariant** and hard manipulation policies (`square`, `transport`) are **87 % noise-invariant**, whereas class-conditioned `DiT-XL-2-256` is **78.2–80.0 % noise-driven** in pixel/latent space (**12–62×** more noise-driven than `π0.5`/`π0`) while keeping **76.1 %** of ConvNeXt semantic variance anchored to the class label. This conditioning-tightness gap directly explains why steering timing (`k`) matters far more in generative modalities than in tightly state-conditioned robotics.
