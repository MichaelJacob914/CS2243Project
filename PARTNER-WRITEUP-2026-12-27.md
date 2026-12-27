# When to steer a diffusion / flow model: robotics and image results for the ICML 2027 paper

**For:** co-authors of "Intervention Timing in Diffusion and Flow Models" who are writing the other sections.
**Covers:** our two modalities only, robot action policies (VLAs) and images. Proteins, motion, theory and the toy
studies are other people's sections and are not covered here.
**Status:** DRAFT, 2026-12-27. Items marked ⏳ land overnight (2026-12-27 ~03:00-06:00) and will be filled in
before this goes out.

---

## 1. The findings in one paragraph

Where along the sampling chain an intervention still pays off is a **noise level, not a position in the chain**.
We show this in both of our modalities with a test that could have refuted it: change the sampler's schedule so the
same step index lands at a different noise level, then see what the window follows. **Which** noise level depends on
the policy or model and the objective, not on the modality. So the prescription is to measure your own model's
curve once, in noise units (training-free for the robot policies), after which it transfers across samplers and step
counts. On top of that, the two method families need **opposite timing**, even on the same task:
- noise-space methods (DSRL, best-of-N selection) work early, while the noise still has authority over the output;
- gradient guidance works late, once the clean estimate is informative.

Guiding at every step, the common default, is not needed in any setting we measured.

## 2. Models, datasets and objectives

| Modality | Model | Benchmark / data | Objective |
|---|---|---|---|
| Robots | π0.5, RoboCasa365 checkpoint | RoboCasa kitchen, 5-6 tasks | task success |
| Robots | π0.5, LIBERO checkpoint | LIBERO-90 / LIBERO-10, LIBERO-Pro, LIBERO-Plus | task success |
| Robots | π0 | LIBERO | task success, guidance energies |
| Robots | SmolVLA | LIBERO-Plus | task success |
| Robots | GR00T N1.5 | RoboCasa, 5 tasks, 2-3 seeds | task success |
| Images | DiT-XL/2 (latent, class-conditional, CFG) | ImageNet, 100 classes | PickScore, HPSv2.1, aesthetic; inverse problems (4x SR, deblur, box inpaint) |
| Images | SD3.5-Medium (latent, text, flow matching) | DrawBench, 100 prompts | PickScore, HPSv2.1, aesthetic |
| Images | ADM (pixel, class-conditional and unconditional, DDPM) | ImageNet | the same rewards plus inverse problems |

Robot steering methods: **DSRL** (Wagenmaker et al. 2025), in which an RL agent picks the noise the frozen policy
samples from; here it is injected at a chosen flow step k rather than only at k = 0. Also best-of-N selection at
step k, gradient guidance at step k (backprop through the network), and adaptive-k DSRL. Image methods:
best-of-8 selection at step k, gradient guidance at single steps / windows / every step, noise optimization, and
their mix.

## 3. Claim-by-claim coverage (the table to check before citing anything)

| # | Claim | Robot evidence | Image evidence | Breadth |
|---|---|---|---|---|
| C1 | The window is a **noise level, not a chain fraction** | π0.5 RoboCasa, 5 tasks (training-free authority); ⏳ π0.5 LIBERO, 6 settings; ⏳ learnability (DSRL training, 2 tasks) | SD3.5 (flow-matching shift); ⏳ ADM (DDPM, Karras spacing) | 2 modalities; ⏳ 2 robot checkpoints + 2 image models |
| C2 | **Which** level is per-model / per-checkpoint | π0.5 RoboCasa vs π0.5 LIBERO vs SmolVLA (15 settings); GR00T as the limiting case | DiT, SD3.5, ADM, ADM-uncond (18 model × objective cells) | 4 VLAs, 4 image models |
| C3 | Noise-space methods early, gradient guidance late | Same task (RoboCasa toaster), all three families; π0 / π0.5 LIBERO guidance | DiT, SD3.5, ADM: best-of-N best at k0, single-step guidance best at k16-18 | both modalities, 5+ models |
| C4 | Every-step guidance is unnecessary | π0.5 LIBERO, RoboCasa toaster (15 conditions) | Rewards: a late window beats every-step (DiT, SD3.5, ADM). Inverse problems: early-to-middle steps match every-step (DiT, ADM) | both modalities |
| C5 | DSRL works only while the noise has authority; k0 is never beaten | π0, π0.5 (LIBERO, Pro, Plus, RoboCasa), SmolVLA, GR00T; authority vs gain Spearman .80 over 21 points | — (image DSRL: §4.7) | 4 VLAs, 4 benchmarks |
| C6 | Conditioning **strength** moves the window, conditioning presence does not | vague vs exact prompt (π0.5, SmolVLA): no timing change | SD3.5 CFG 1 → 9: half-gain .456 → .218; ⏳ DiT CFG 1 / 2 / 4 | ⏳ 2 image models |
| C7 | Step count and state dimension do **not** move it | π0.5 RoboCasa K = 5 / 10 / 20 | DiT and ADM K = 10 / 20 / 50; SD3.5 512-1024 px (4x dimension) | both modalities |
| C8 | Within one policy, the task moves the window (~¼ of the chain) | π0.5 RoboCasa, 200-episode re-evaluation | model term + objective term, additive (A14) | both modalities |

Single-model or single-seed caveats are listed in §6.

## 4. Results

### 4.1 C1: noise level, not chain fraction

On a uniform grid, "noise level" and "fraction of the chain" are the same number read two ways, so no step-count
sweep can tell them apart. The discriminating test re-shapes the schedule. Predictions were written before each run.

**Images, SD3.5 (flow matching, timestep shift 1 / 3 / 6):**

| shift | if fixed fraction | if fixed noise level | measured half-gain [95% CI] |
|---|---|---|---|
| 1.0 | .427 | .204 | **.263** [.220, .307] |
| 3.0 (released) | .427 | .427 | .427 [.348, .513] |
| 6.0 | .427 | .589 | **.588** [.497, .651] |

**Robots, π0.5 RoboCasa365 (shift-3 grid vs the policy's own grid). The statistic is t\*, the noise level where
the injected noise's authority over the executed actions halves:**

| task | own grid | shifted | shift (95% CI) | a fixed fraction needs |
|---|---|---|---|---|
| PickPlaceToasterToCounter | .546 | .587 | +.041 [+.013, +.070] | +.237 |
| CoffeeSetupMug | .633 | .666 | +.034 [+.008, +.075] | +.205 |
| OpenStandMixerHead | .643 | .714 | +.071 [+.048, +.098] | +.201 |
| TurnOnElectricKettle | .561 | .636 | +.075 [+.029, +.114] | +.232 |
| PickPlaceCounterToStove | .604 | .629 | +.024 [+.005, +.054] | +.217 |
| pooled | | | **+.049 [+.021, +.082]** | +.218 |

All five exclude the fixed-fraction reading. The small +.05 drift is real and systematic, so we state the result as
"a noise level, up to a schedule drift of ~.05".

⏳ **Second robot checkpoint (π0.5 LIBERO, 6 settings), second image model (ADM, EDM/Karras spacing), and the
learnable window (DSRL trained under the shifted grid at k = 0 / 6 / 8, toaster and mixer).**

### 4.2 C2: the level is per-model

| policy / checkpoint | settings | t\* range | mean |
|---|---|---|---|
| π0.5 RoboCasa365 | 5 | .546-.643 | .597 |
| π0.5 LIBERO / LIBERO-Plus | 6 | .186-.353 | .249 |
| SmolVLA LIBERO-Plus | 4 | .519-.563 | .539 |
| GR00T N1.5 RoboCasa | 5 | below .25 (authority still 35-64% at its last of 4 steps) | — |

- The same architecture disagrees with itself across checkpoints by .35.
- Two architectures on the same benchmark and tasks differ by ~.3.
- Tasks within one checkpoint move it by only .04-.17.

On the image side, re-expressing all 18 model × objective cells in log-SNR does not collapse the model differences.
Windows span ~6 nats and are ordered more by objective than by model or modality:
- inverse problems are latest (~−4.5);
- aesthetic is earliest (+1.6);
- learned preference rewards and robot task success fall between.

The robot points fall inside the image range (`cross_modality_window.tex`).

### 4.3 C3: opposite timing for the two families, on one task

RoboCasa PickPlaceToasterToCounter, π0.5:
- **DSRL** on task success: best at k0.
- **Gradient guidance** (an OmniGuide-style attractor, backprop through the network): best at k9, +.28 at k9 vs −.01
  at k0 (n = 100).
- **Best-of-8 selection** on the same proxy energy: hurts at k0 / k3 (.11 / .17 vs base .34) and is neutral late.
  It reaches the target without grasping, i.e. it hacks the proxy where the noise has most authority.

Why guidance works late: over 15 guidance conditions, success is one inverted-U function of the executed-action
displacement (R² .93). k0 with 39x the strength matches k9 at equal displacement. With a misaligned energy the
reverse holds: an early push does less than half the damage of a late one (coffee −.09 at k0 vs −.21 at k9, p = .01).

Images: best-of-N is best at k0 and decays (SD3.5 PickScore gain .68 at k0 → .03 at k19). Single-step guidance is
best at k16-18 and hurts at k ≤ 8 on SD3.5. Selection at k0 plus one gradient step at k16 beats both on all three
rewards.

**Rule:** guide late with a trusted energy; guide early, or not at all, with a proxy.

### 4.4 C4: is every-step guidance necessary? No.

- **Robots.** One late step ≈ every step at ~1/10 the gradient evaluations (π0.5 LIBERO: k9 +.48 vs all-step +.38).
- **Image rewards.** A late window beats every-step on DiT and SD3.5 (SD3.5 at .45: +2.81 vs +1.47). The window
  widens with strength. Pixel ADM needs the last 12 of 20 steps, latent models the last 4-8.
- **Image inverse problems.** Steps 4-11 match every-step on ADM and DiT; the late half gives only 28-46%.

### 4.5 C5: DSRL follows the noise's authority

DSRL k-curves, with τ = the chain fraction where DSRL keeps half its k0 gain:

| model | τ |
|---|---|
| π0.5 RoboCasa | .46 (.34-.48) |
| SmolVLA LIBERO-Plus | .74 |
| π0.5 LIBERO-Plus | .82 |
| GR00T | > .75 (flat through its last step) |

The training-free authority profile orders them (Spearman .80 over 21 points).

Past the window, learning is slower while some authority remains. CoffeeSetupMug k5 (authority .33) recovers ~40%
of k0's gain at twice the budget; k8 (authority .04) stays at base.

Adaptive-k DSRL rediscovers the window:
- **Mixer:** .91 ≈ fixed k0 .92, with 77% of choices at k ≤ 4.
- **Toaster:** below fixed k0; 38% of choices at k ≥ 7, where the noise has no authority.

A TD-target clip is needed for stability, not performance: unmodified DSRL diverged in 6 of 8 GR00T runs and on
CoffeeSetupMug. Where it did not diverge it reached .78 vs the clipped .58 at a matched 600k steps.

### 4.6 C6-C8: what moves the window and what does not

| factor | effect on the window | evidence |
|---|---|---|
| Step count (5x) | none on the fraction | DiT, ADM, π0.5 |
| State dimension (4x) | none | SD3.5 512-1024 px |
| Conditioning present / absent | none | ADM class vs uncond; VLA vague vs exact prompt |
| Conditioning **strength** | **moves it earlier** | SD3.5 CFG 1 → 9: +.238 [+.169, +.406]; ⏳ DiT |
| Noise schedule | moves the fraction, **not** the noise level | C1 |
| Model / checkpoint | large (.3-.35 in t) | C2 |
| Task / objective | large (~¼ of the chain within one model) | π0.5 RoboCasa (200-episode re-eval); image A14 |

### 4.7 Negative and limiting results (also in the paper)

- **Amortized image DSRL** (a shared CNN noise policy, PickScore, held-out classes) never beats plain re-noising.
  Per-sample selection and optimization are far stronger.
- **Selection on a proxy energy** is harmful exactly where the noise has most authority.
- **Adaptive k on LIBERO-Pro** is at chance, because the fixed-k curve is flat there, so there was nothing to find.

## 5. The prescription

1. **Measure the model's window once, in noise units.** For robot policies the authority profile is training-free
   and reward-free. Report it as t or log-SNR, never as a step index or chain fraction; then it transfers across
   samplers and step counts.
2. **Noise-space steering** (DSRL, best-of-N, noise selection): intervene before that noise level is reached.
   Starting at the first step was never worse in any setting.
3. **Gradient guidance:** intervene late, with a window rather than every step, and widen the window with strength.
   For inverse problems use the early-to-middle steps. Use an early push or none when the energy is a proxy.
4. **Expect the level to differ** between checkpoints of the same architecture and between objectives. Do not carry
   a number over from another model.

## 6. Caveats a reviewer will raise

- **Seeds.** Most robot DSRL points are seed 0. Second seeds exist for the toaster (k0 +.39, k6 +.12-.22) and the
  kettle. Run-to-run noise of a 100-episode gain is ~±.07.
- **Gradient guidance and the unit claim.** C1 is untested for guidance. Its window sits at the very end of the
  chain, where every schedule converges, so no schedule change can discriminate there.
- **Single image model for C1 and C6** until the ⏳ ADM / DiT cells land.
- **Robot threshold.** The authority threshold (~.35) where DSRL gains vanish was fitted after the fact and tested
  on two points only.

## 7. Code and data map (repository `steering-timing-poc-20261021/adsrl_window`)

| what | where |
|---|---|
| Running log, dated "Where we are" summaries | `STEERING-RESULTS-2026-12-06.md` |
| Per-experiment logs, with predictions written before each run | `exp_<N>_*.md` (robots: 17, 33-36, 38; images: 30, 32, 34, 37) |
| π0 / π0.5 steered sampler (noise injection at step k; shifted grid) | `adsrl_pi0/sampler.py` |
| DSRL trainer (GR00T and π0.5) | `train_adsrl_gr00t.py` (`--policy pi05 --shift`) |
| Training-free authority, RoboCasa | `scripts/exp38/control_authority.py`, `factor_summary.py`, `w1_summary.py`, `w1_gate.py` |
| Training-free authority, LIBERO / SmolVLA | `scripts/exp15/pi05_windows.py`, `scripts/exp38/uniform_authority_summary.py`, `w1_libero_summary.py` |
| 200-episode checkpoint evaluation | `scripts/exp38/eval_checkpoint.py`, `robot_half_gain.py` |
| RoboCasa guidance and selection | `scripts/exp38/robocasa_guidance.py`, `guidance_summary.py` |
| Image benchmark (all methods, every k) | `scripts/exp32/run_bench.py`, `models.py`, `rewards.py` |
| Image half-gain statistics | `scripts/exp32/half_gain_bootstrap.py`, `a17_logsnr_recode.py`, `bench_tables.py` |
| Cross-model window table | `scripts/exp38/model_window_table.py` |
| Paper snippets (LaTeX, one per result, with prose and sources) | `report/paper/snippets/`, checklist `MERGE.md` |
| Paper figures | `report/paper/Figures/michael_figures/`, `report/latex_figures_final/` |

Large outputs (checkpoints, per-sample CSVs, authority state files) are on Kempner netscratch under
`/n/netscratch/qianqian_lab/Lab/mgjacob/` (`exp33_robocasa/exp38/`, `pi05/exp38_uniform/`, `exp32_image_bench/`).
They are not in git. Netscratch has a 60-day purge, so anything a partner needs long-term should be copied off.

## 8. What would help from the other sections

- **One unit across the paper.** If every modality reports its window as a noise level (t or log-SNR) rather than a
  step index or chain fraction, the cross-modality figure (`cross_modality_window.tex`) can hold every section's
  points on one axis.
- **The schedule test is cheap and decisive** wherever the sampler's spacing can be changed. Run the same chain
  fraction at a different noise level and see which one the window follows.
- **Matched comparisons for "every step vs a window"** (same total strength, and same number of gradient
  evaluations) make the C4 claim paper-wide rather than ours alone.
