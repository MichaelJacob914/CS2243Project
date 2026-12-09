# Part E: Charles's final report (adaptive-step DSRL), results inventory

Source: `/n/home12/mgjacob/CS2243Project-charles` at commit `c57e3ea` (read-only). Files read: `report/README.md`,
`report/index.html` (main report, all text including the JS figure captions), `report/windows/index.html` (exp14
"Critical Windows in Transport" sub-report, the only file in `report/windows/`), all 35 JSONs in
`report/assets/data/` (the brief said 36; `ls` shows 35), the file list of `report/assets/figs/`, and `notes/` for context.
Convention: k is counted from the noisiest step (k=0 = the initial noise x_T, i.e. standard DSRL). "det" = deterministic
eval (argmax k, mean noise); "stoch" = sampled. **Rounding: JSON floats are rounded to 3 decimals here. No aggregate was
recomputed unless it is labelled "derived".** Abbreviations: L3 = mean of the last 3 evals; LE = the single last eval.

## Summary

**Coverage.** There are three base models. (1) DPPO MLP diffusion policies on robomimic **can** (K=8 DDIM steps, 1M env
steps), **square** (K=8, 2M) and **transport** (K=20, trained to 3M, then 6M, then 9M). (2) **π0** (flow VLA, 10 steps,
50-step chunks) on LIBERO-10 tasks 4, 6 and 8. (3) **π0.5** on LIBERO-10 #8 and LIBERO-90 #14, #28 and #77. Families
covered: RL on the noise at fixed k (full k sweeps on robomimic; k ∈ {0,3,6,8} for π0 exp7; k ∈ {0,3} for exp9/10/12),
adaptive k (ρ=0.5, before and after the "k-entropy fix"), uniform-random k, residual SAC, fixed-noise CEM, critic best-of-N
(exp13), no-RL zero/Gaussian re-noise per k, noise-layout controls (π0), noise-bound sweeps, equal control strength,
early-dip ablations, decision-window analysis (exp14), k-usage and entropy, stability, episode length, and GPU-hours.

**Five most important findings (numbers copied from the sources):**
1. **Transport is the only robomimic task that separates the methods.** Mean over 3 seeds of each seed's L3 at 9M
   (`transport_seeds_final.json`): k=5 0.911, adaptive k with the fix 0.908, k=3 0.896, adaptive before the fix 0.893,
   random k 0.844, k=0 (DSRL) 0.832. Base policy 0.195. Late steps fail (single seed, LE at 6M): k=14 0.46, k=16 0.59,
   k=19 0.20 (`fig2_sweep.json`).
2. **Can and square saturate.** Can (L3): steps 0–4 end at 0.902–0.957, adaptive at 0.934 (3 seeds), random k at
   0.924, against base 0.421. Square (LE): steps 0–6 end at 0.935–0.98, against base 0.505. Only the last step lags
   (can k=7 0.773 L3; square k=7 0.78 LE). Residual SAC fails (can 0.515 L3; square 0.017; transport 0.003).
3. **A learned k buys little over a fixed early k and costs about 2× the compute.** Transport GPU-hours per run:
   adaptive 48.6–48.8, against 22.2–25.5 for fixed k (`fig5_summary.json`). Normalized AUC over 9M (seed means quoted in
   the HTML): k=5 0.62, random k 0.62, adaptive 0.57, k=0 0.52. Headroom test (exp13): the critic's best (k, noise) over
   20×32 candidates scores 0.878, against 0.873 for the best of 640 noises at k=0 (pooled McNemar p = 0.834).
   Exp14: the policy's discrete choices are half-resolved at DDIM step ~5–6 in every task phase. Regenerating one chunk
   leaves success flat at 0.471–0.485 at every step.
4. **On LIBERO all three methods tie, and the noise layout matters more than k.** π0 (3 seeds, L3 derived from the
   per-seed evals): 0.90–0.98 for k=0, k=3 and adaptive, against plain π0 at 0.76/0.78/0.655. π0.5 (3 seeds):
   0.918–0.993, against an untrained base of 0.74/0.26/0.50/0.20. With the exp7 layout (one noise row repeated over the
   chunk), k>0 runs end at 0.08–0.63. Tiled noise without RL scores 0.01–0.30.
5. **Re-noising at step k already helps without RL, so RL gains must be measured per step.** Can, zero noise at k=1:
   0.815 (base 0.421). Tanh-bounded noise at k=0: 0.705. π0 zero noise on tasks 4/6: 0.81–0.88. A wider noise bound
   gives control back to later steps: can k=6 goes from 0.84 to 0.923 at ±3 and k=4 from 0.902 to 0.965 at ±2, while k=0
   collapses to 0.000 at ±3. Equal control strength at transport k=8: 0.845 L3 at 9M, against 0.823 with standard noise
   at 6M (one seed).

---

## 0. Figure ↔ JSON map (`report/assets/figs/` ↔ `report/assets/data/`)

| Figure (png) | JSON | Shown in `index.html` as |
|---|---|---|
| fig_base_success | fig_base_success.json | Base a |
| app_transport_ddim | app_transport_ddim.json | Base b |
| can_results | can_results.json | Wave 0 |
| norl_per_k | norl_per_k.json | No RL |
| bound_sweep | bound_sweep.json | Bound |
| bound_train | bound_train.json | Bound b |
| fig2_sweep | fig2_sweep.json | Fig 2 |
| fig3a_authority | fig3a_authority.json | Fig 3a |
| fig3bc_distance | fig3bc_distance.json | Fig 3b–c |
| fig4_curves | fig4_curves.json | Fig 4 |
| train_curves | train_curves.json (3.3 MB) | Fig 4b |
| fig5_summary | fig5_summary.json | Fig 5 |
| fig6_k_usage | fig6_k_usage.json | Fig 6 |
| fig7_ablations | fig7_ablations.json | Fig 7 |
| app_perk_curves / app_k_entropy / app_stability / app_ep_len | same names | A1–A4 |
| pi0_curves / pi0_final / pi0_adaptive_k / pi0_dist / pi0_noise_pattern / pi0_zero_noise | same names | π0 a–f |
| pi05_curves / pi05_final / pi0_seeds_curves | same names | Seeds a–c |
| transport_seeds_curves / transport_seeds_final / transport_9M / transport_k_choice | same names | Seeds d–g |
| exp13_headroom / exp13_dip / exp13_equal_strength | same names | X13 a–c |
| transport_6M | transport_6M.json | **not referenced** in index.html (superseded by transport_9M; data as of 2026-11-10 12:27) |
| exp14_width_vs_null, exp14_example_curves, exp14_midpoints_by_phase, exp14_open_vs_rlgain, exp14_stage4_success_vs_value | **no JSON in assets/data** (windows report cites `results/exp14/analysis/analysis.json`) | windows/index.html |
| exp14_stage0_control | none | **not referenced** in either HTML |

Videos (`assets/videos/`, `manifest.json`, `rollout_stats.json`) are described in the README but are **not present** at
this commit. The README says they are illustrative only (10 episodes per method).

---

## A. DPPO MLP diffusion policy (robomimic)

Shared protocol (README, index.html): det eval, 200 episodes per eval for robomimic training runs, and success is
counted per chunk as Σ(r−1) > −1. Can and square use DDIM K=8; transport uses K=20 (step k starts at DDPM index
t = 95 − 5k, from the windows report). Noise bound ±1 (tanh) unless stated. Seeds are 1–3.

### A.0 Base policies (all tasks; one table per task is not needed because these are one number each)

Source `fig_base_success.json` (det DDIM from x_T ~ N(0,I), binomial SE):

| task | K | success | SE | episodes | source |
|---|---|---|---|---|---|
| can | 8 | 0.421 | 0.013 | 1500 (3 seeds) | results/base_recheck (replaces earlier 0.375 from 200 episodes, per HTML) |
| square | 8 | 0.505 | 0.035 | 200 | results/base_eval/square_K8 |
| transport | 20 | 0.195 | 0.016 | 600 | base_eval + base_eval_seed1 |

Transport base success vs K (`app_transport_ddim.json`):

| K | 10 | 20 | 25 | 50 | 100 | (15, excluded) |
|---|---|---|---|---|---|---|
| success | 0.168 | 0.195 | 0.183 | 0.203 | 0.21 | 0.085 |
| SE | 0.015 | 0.016 | 0.019 | 0.020 | 0.017 | – |
| episodes | 600 | 600 | 400 | 400 | 600 | 200 |

K=15 is excluded because "K does not divide 100: DDIM schedule truncated". The HTML says K=20 "loses 1.5 ± 2.3
points" against K=100 and makes critic updates 5× cheaper.

DPPO full fine-tuning reference (`notes/dppo_reference.csv`, read off the DPPO paper's Fig. 5, approximate, a different
protocol, **not plotted**): can 0.95 at 1M; square 0.75 at 2M; transport 0.75 at 5M and 0.88 at 10M.

---

### A.1 Task: can (K=8, 1M env steps)

#### A.1.a RL on the noise, fixed k (one seed, seed 1)

Sources: `can_results.json` (L3 = mean of the last 3 det evals, 600 episodes; no-RL column), `fig2_sweep.json` (LE at
1M; steps to 80% of best), `fig3bc_distance.json` (‖a−a_base‖ of executed actions at the final eval),
`train_curves.json` (training success, stochastic, last logged point at 997,216 steps).

| k | L3 (can_results) | LE (fig2) | steps to 80% of best | no-RL success (can_results `no_rl`) | dist_to_base at final eval | train success (stoch) |
|---|---|---|---|---|---|---|
| 0 (DSRL) | 0.932 | 0.94 | 312,016 | 0.705 (tanh-bounded noise; see A.1.c) | 1.070 | 0.961 |
| 1 | 0.957 | 0.975 | 216,016 | 0.815 | 0.995 | 0.961 |
| 2 | 0.952 | 0.945 | 216,016 | 0.76 | 0.969 | 0.974 |
| 3 | 0.920 | 0.96 | 264,016 | 0.735 | 0.876 | 0.947 |
| 4 | 0.902 | 0.93 | 216,016 | 0.615 | 0.761 | 0.882 |
| 5 | 0.877 | 0.89 | 312,016 | 0.615 | 0.601 | 0.855 |
| 6 | 0.84 | 0.84 | 264,016 | 0.545 | 0.447 | 0.789 |
| 7 | 0.773 | 0.795 | 456,016 | 0.53 | 0.238 | 0.737 |

Raw last 3 evals (`app_perk_curves.json`, at 936k / 984k / 1M): k0 0.925, 0.93, 0.94; k1 0.93, 0.965, 0.975;
k2 0.955, 0.955, 0.945; k3 0.865, 0.935, 0.96; k4 0.905, 0.87, 0.93; k5 0.88, 0.86, 0.89; k6 0.805, 0.875, 0.84;
k7 0.77, 0.755, 0.795.

`fig5_summary.json` (LE; normalized AUC = trapezoid / span; GPU-hours = wall time / runs per GPU): DSRL k0: LE 0.94,
AUC 0.760, 1.768 GPU-h (10.61 wall-h). Best fixed k=1 (an oracle pick): LE 0.975, AUC 0.860, 1.787 GPU-h.
`fig4_curves.json` final: DSRL 0.94 and best fixed (k=1) 0.975 (one seed each).

**Noise-bound sweep, trained** (`bound_train.json`; can seed 1; L3 over 600 episodes ± binomial SE; bound c scales the
tanh noise):

| k \ bound c | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|
| 0 | 0.932 ± 0.010 | 0.927 ± 0.011 | 0.932 ± 0.010 | **0.000** ± 0.000 |
| 4 | 0.902 ± 0.012 | 0.902 ± 0.012 | **0.965** ± 0.008 | 0.933 ± 0.010 |
| 6 | 0.84 ± 0.015 | 0.858 ± 0.014 | 0.868 ± 0.014 | **0.923** ± 0.011 |
| 7 | 0.773 ± 0.017 | 0.765 ± 0.017 | 0.813 ± 0.016 | **0.852** ± 0.015 |

The HTML (Bound b) says k=0 at ±3 scores "0.00 for the whole run" and that wider bounds slow the early learning of
k=4 and k=6.

#### A.1.b Adaptive k and random k (RL)

Sources: `can_results.json` (per-seed L3 and their mean), `fig5_summary.json` (per-seed LE, AUC, GPU-h),
`fig4_curves.json` (mean ± SE of LE), `app_ep_len.json`, `fig7_ablations.json`.

| method | per-seed L3 (s1, s2, s3) | mean L3 | per-seed LE (s1, s2, s3) | fig4 mean ± SE (LE) | AUC (s1, s2, s3) | GPU-h (s1, s2, s3) | episode length when successful (s1, s2, s3) |
|---|---|---|---|---|---|---|---|
| Adaptive k (ρ=0.5) | 0.938, 0.923, 0.940 | 0.934 | 0.94, 0.94, 0.95 | 0.943 ± 0.003 | 0.830, 0.817, 0.816 | 2.650, 2.500, 2.499 | 87.9, 89.1, 89.7 |
| Uniform-random k | 0.932, 0.913, 0.928 | 0.924 | 0.935, 0.905, 0.94 | 0.927 ± 0.011 | 0.786, 0.807, 0.820 | 2.518, 2.480, 2.478 | 104.0, 102.1, 102.5 |

Ablation (`fig7_ablations.json`): ρ=0.25 adaptive, seed 1, Δ final success against the adaptive ρ=0.5 mean = **+0.012**.
"Noise trust region on/off" and "best-of-N at eval" are listed as **pending**. `app_stability.json` gives the ρ=0.25 run
a peak of 0.955 and a final of 0.955. Training success (stoch, `train_curves`): adaptive ρ=0.5 0.939 ± 0.023 (3 runs),
ρ=0.25 0.921, random k 0.943 ± 0.004.

k usage (`fig6_k_usage.json` (a), sampled k in the stochastic eval dumps, mean over 4 adaptive runs including ρ=0.25).
At step 0 the frequencies are 0.121, 0.118, 0.131, 0.141, 0.133, 0.120, 0.119, 0.119. At 1M (k=0..7) they are
**0.158, 0.230, 0.146, 0.166, 0.081, 0.086, 0.059, 0.075**.
Panel (b), P(k | normalized time bin) at the final det eval (argmax k), 10 time bins, rounded to 2 decimals:
k=1 0.81, 0.46, 0.25, 0.10, 0.06, 0.07, 0.07, 0.06, 0.06, 0.09 (k=1 dominates the first tenth of the episode);
k=0 0.10→0.21; k=2 0.06→0.23; k=7 0.00→0.16.
Entropy (`app_k_entropy.json`, stochastic evals, first → last): `pi_k_entropy` ρ0.5 s1/s2/s3 2.025→1.267,
2.027→1.271, 2.025→1.317; ρ0.25 2.025→0.605. `k_entropy` ρ0.5 2.074→1.912, 2.074→1.850, 2.072→2.028; ρ0.25 2.075→1.776.

#### A.1.c Controls without RL on the noise: no-RL, residual SAC, fixed-noise search

No-RL per k (`norl_per_k.json`; frozen base restarted at step k from its clean-action estimate; 200 episodes;
binomial SE ≈ 0.016–0.035):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| zero noise (w=0) | 0.055 | 0.815 | 0.76 | 0.735 | 0.615 | 0.615 | 0.545 | 0.53 |
| Gaussian noise | 0.485 | 0.665 | 0.635 | 0.525 | 0.525 | 0.51 | 0.51 | 0.455 |

Notes: at k=0, Gaussian noise is the base policy itself (0.485 on 200 episodes, against the 1,500-episode base of
0.421). At k=0, tanh(N(0,I)) bounded noise without RL scores **0.705** (`can_results` `no_rl`, from
results/base_recheck; HTML: "0.42 to 0.71"). **HTML only:** "Zero noise at step 1, re-checked on 1,500 episodes:
0.826 ± 0.010". This number is in no JSON; the JSON has 0.815 on 200 episodes.

Baselines (`can_results.json` L3; `fig5_summary.json` LE / AUC / GPU-h; `fig4_curves`):

| method | per-seed L3 | mean L3 | per-seed LE | fig4 LE mean ± SE | AUC | GPU-h | episode length |
|---|---|---|---|---|---|---|---|
| Residual SAC β=0.3 (action-space RL) | 0.530, 0.558, 0.457 | 0.515 | 0.525, 0.595, 0.525 | 0.548 ± 0.023 | 0.409, 0.436, 0.364 | 1.467, 1.444, 1.443 | 115.8, 125.9, 129.4 |
| Fixed-noise search (CEM, one fixed x_T) | 0.09 (1 seed, one eval at 576k) | 0.09 | 0.09 | – | NaN | 0.052 | 213.3 |

Training success (stoch): residual β=0.3 0.500 ± 0.066 (3 runs); residual β=0.1 0.447 (1 run).
`app_stability.json` lists **four** can residual runs (two labelled "seed1", with peak/final 0.54/0.465 and
0.59/0.525). The extra one is probably the β=0.1 run, but this is ambiguous.

#### A.1.d Diagnostics (can)

Authority (`fig3a_authority.json`; 500 dataset states, 64 noise draws, w ~ N(0,I) unclipped, x_T fixed):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| action std over w | 0.131 | 0.096 | 0.090 | 0.080 | 0.071 | 0.061 | 0.051 | 0.036 |
| ‖a − a_base‖ | 1.225 | 0.984 | 0.879 | 0.766 | 0.667 | 0.554 | 0.439 | 0.276 |

Control under wider bounds (`bound_sweep.json`; w clipped to [−1,1] then scaled by c, so the c=1 values differ from
Fig 3a; reference = k=0 at c=1 = 0.0837; **bold** = at or above the reference):

| c \ k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 1.0 | **0.084** | 0.062 | 0.057 | 0.050 | 0.045 | 0.039 | 0.034 | 0.025 |
| 1.5 | **0.141** | **0.103** | **0.096** | **0.086** | 0.075 | 0.065 | 0.055 | 0.039 |
| 2.0 | **0.232** | **0.168** | **0.157** | **0.142** | **0.123** | **0.102** | 0.081 | 0.053 |
| 3.0 | **0.463** | **0.381** | **0.362** | **0.332** | **0.287** | **0.224** | **0.154** | 0.083 |

The HTML says k=7 at ±3 comes closest: "0.083 against 0.084".

Stability (`app_stability.json`, "last eval more than 20% below peak"): no can run collapsed. Can collapse counts are 0
for every method.

Compute (index.html footer): pilot on can, H100, "45 env steps/s per run, 15.7 ms per gradient step; about 1.7 GPU-h
per 1M-step run when packed 6 per GPU".

---

### A.2 Task: square (K=8, 2M env steps)

#### A.2.a RL on the noise, fixed k (one seed, seed 1)

There is **no L3 JSON for square**. The sources are `fig2_sweep.json` (LE at 2M), `app_perk_curves.json` (raw last 3
evals at 1.888M / 1.952M / 2M) and `fig3bc_distance.json`. The training success is stochastic (from `train_curves`, at
1,993,616 steps).

| k | LE (fig2) | last 3 evals | L3 (derived) | steps to 80% of best | dist_to_base at final | train success (stoch) |
|---|---|---|---|---|---|---|
| 0 (DSRL) | 0.965 | 0.94, 0.94, 0.965 | 0.948 | 544,016 | 0.546 | 0.957 |
| 1 | 0.98 | 0.955, 0.96, 0.98 | 0.965 | 416,016 | 0.501 | 0.983 |
| 2 | 0.95 | 0.945, 0.94, 0.95 | 0.945 | 416,016 | 0.496 | 0.957 |
| 3 | 0.95 | 0.965, 0.96, 0.95 | 0.958 | 544,016 | 0.481 | 0.974 |
| 4 | 0.955 | 0.97, 0.955, 0.955 | 0.960 | 352,016 | 0.449 | 0.931 |
| 5 | 0.95 | 0.95, 0.96, 0.95 | 0.953 | 288,016 | 0.422 | 0.966 |
| 6 | 0.935 | 0.9, 0.94, 0.935 | 0.925 | 480,016 | 0.348 | 0.897 |
| 7 | 0.78 | 0.805, 0.85, 0.78 | 0.812 | 416,016 | 0.099 | 0.853 |

`fig5_summary.json`: DSRL k0 LE 0.965, AUC 0.828, 3.797 GPU-h. Best fixed k=1 LE 0.98, AUC 0.849, 3.884 GPU-h.
Episode length when successful: k0 100.6, k1 102.5.

#### A.2.b Adaptive k and random k (RL, 3 seeds)

| method | per-seed LE (fig5) | fig4 mean ± SE | AUC (s1, s2, s3) | GPU-h (s1, s2, s3) | episode length (s1, s2, s3) | train success (stoch) |
|---|---|---|---|---|---|---|
| Adaptive k (ρ=0.5) | 0.97, 0.98, 0.97 | 0.973 ± 0.003 | 0.836, 0.842, 0.849 | 5.645, 5.504, 5.637 | 103.0, 103.5, 99.7 | 0.971 ± 0.003 |
| Uniform-random k | 0.96, 0.97, 0.98 | 0.970 ± 0.006 | 0.836, 0.845, 0.859 | 4.857, 4.778, 4.857 | 117.2, 119.6, 118.8 | 0.954 ± 0.006 |

The HTML ("What we know") says "adaptive (0.96, three seeds) and random k (0.96)" for square. This cannot be checked
against any JSON: there is no per-seed L3 for square.
k usage at 2M (`fig6_k_usage` (a), 3 runs, k=0..7): 0.222, 0.248, 0.164, 0.117, 0.106, 0.053, 0.066, 0.025.
Panel (b): P(k=1 | first time bin) = 0.38, rising to 0.46 in bin 2 and then about 0.24.
Entropy, first → last: `pi_k_entropy` 2.026→1.211, 2.035→1.211, 2.031→1.198; `k_entropy` 2.078→1.872, 2.078→1.827,
2.076→1.862.

#### A.2.c Controls: no-RL and residual SAC

No-RL (`norl_per_k.json`, 200 episodes; base 0.505):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| zero noise | 0.185 | 0.36 | 0.48 | 0.46 | 0.57 | 0.485 | 0.505 | 0.515 |
| Gaussian noise | 0.525 | 0.645 | 0.6 | 0.565 | 0.515 | 0.55 | 0.545 | 0.52 |

Residual SAC β=0.3 (3 seeds): LE 0.005, 0.015, 0.03; fig4 0.017 ± 0.007; AUC 0.084, 0.113, 0.084; GPU-h 2.835,
2.838, 2.831; episode length 400.0, 252.0, 274.0. In `app_stability` **all 3 runs collapsed** (peaks 0.285, 0.395 and
0.255; finals 0.005, 0.015 and 0.03). Training success 0.052 ± 0.031.

#### A.2.d Diagnostics (square)

Authority (`fig3a_authority.json`): action std for k=0..7 is 0.078, 0.067, 0.063, 0.056, 0.047, 0.041, 0.034, 0.013.
‖a−a_base‖ is 0.718, 0.633, 0.577, 0.507, 0.440, 0.380, 0.299, 0.107.
Bound sweep (`bound_sweep.json`; reference k0 at c=1 = 0.0523; bold = at or above the reference):

| c \ k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 1.0 | **0.052** | 0.044 | 0.040 | 0.035 | 0.030 | 0.028 | 0.023 | 0.009 |
| 1.5 | **0.084** | **0.072** | **0.067** | **0.059** | 0.050 | 0.044 | 0.036 | 0.014 |
| 2.0 | **0.125** | **0.109** | **0.105** | **0.095** | **0.079** | **0.065** | 0.052 | 0.019 |
| 3.0 | **0.257** | **0.245** | **0.245** | **0.231** | **0.199** | **0.147** | **0.098** | 0.029 |

---

### A.3 Task: transport (K=20; budgets 3M → 6M → 9M)

#### A.3.a RL on the noise, fixed k

**k = 0, 3, 5: three seeds at 9M.** Sources: `transport_seeds_final.json` / `transport_9M.json` (identical per-seed L3,
200 episodes per eval, data as of 2026-11-15 15:42), `fig2_sweep.json` (LE, steps to 80% of best), `fig5_summary.json`
(AUC and GPU-h, for k0 and for k5 as the oracle best fixed k), `fig3bc_distance.json`.

| k | seed | last 3 evals (env steps ≈ 8.56–8.63M, 8.82–8.89M, 9.0M) | L3 | LE (fig2) | steps to 80% of best | AUC | GPU-h | dist_to_base at final | episode length |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.845, 0.80, 0.85 | 0.832 | 0.85 | 4,280,000 | 0.541 | 22.513 | 1.632 | 262.9 |
| 0 | 2 | 0.78, 0.90, 0.845 | 0.842 | 0.845 | 4,280,000 | 0.531 | 25.221 | 1.689 | 266.9 |
| 0 | 3 | 0.75, 0.85, 0.865 | 0.822 | 0.865 | 5,560,000 | 0.478 | 25.288 | 1.701 | 261.5 |
| **0 mean** | | | **0.832** | (fig4: 0.853 ± 0.006) | | | | | |
| 3 | 1 | 0.925, 0.905, 0.895 | 0.908 | 0.895 | 4,792,000 | – | – | 1.572 | – |
| 3 | 2 | 0.915, 0.89, 0.885 | 0.897 | 0.885 | 4,280,000 | – | – | 1.466 | – |
| 3 | 3 | 0.895, 0.89, 0.865 | 0.883 | 0.865 | 3,256,000 | – | – | 1.532 | – |
| **3 mean** | | | **0.896** | | | | | | |
| 5 | 1 | 0.87, 0.92, 0.92 | 0.903 | 0.92 | 3,512,000 | 0.607 | 22.176 | 1.556 | 253.9 |
| 5 | 2 | 0.865, 0.935, 0.96 | 0.920 | 0.96 | 4,536,000 | 0.597 | 25.456 | 1.504 | 264.5 |
| 5 | 3 | 0.93, 0.915, 0.88 | 0.908 | 0.88 | 3,512,000 | 0.656 | 24.725 | 1.598 | 252.0 |
| **5 mean** | | | **0.911** | (fig4: 0.92 ± 0.023) | | | | | |

Training success (stoch, at 8,995,232 steps, 3 runs): k0 0.826 ± 0.025, k3 0.886 ± 0.016, k5 0.888 ± 0.013.
HTML seed means of the AUC (not stored as a mean in the JSON): k=5 0.62, k=0 0.52.

**k = 8, 11, 14, 16, 19: one seed (seed 1), stopped at 6M.** Sources: `fig2_sweep.json` (LE), `app_perk_curves.json`
(raw last 3 evals at 5.56M / 5.816M / 6.0M), `transport_9M.json` (L3 for k8 and k11 only), `fig3bc_distance.json`,
`train_curves` (training success at 5,987,232 steps).

| k | LE | last 3 evals | L3 | steps to 80% of best | dist_to_base | train success (stoch) |
|---|---|---|---|---|---|---|
| 8 | 0.88 | 0.72, 0.87, 0.88 | 0.823 (transport_9M) | 4,792,000 | 1.407 | 0.864 |
| 11 | 0.75 | 0.675, 0.765, 0.75 | 0.73 (transport_9M) | 5,304,000 | 1.147 | 0.727 |
| 14 | 0.46 | 0.49, 0.42, 0.46 | 0.457 (derived) | 5,048,000 | 0.994 | 0.492 |
| 16 | 0.59 | 0.515, 0.505, 0.59 | 0.537 (derived) | 4,792,000 | 0.786 | 0.541 |
| 19 | 0.20 | 0.225, 0.20, 0.20 | 0.208 (derived) | 1,152,032 | 0.168 | 0.238 |

**Equal control strength (exp13, seed 1, 9M).** Source `exp13_equal_strength.json` (data as of 2026-11-16 14:03).
The noise is scaled per action dimension so that the action spread matches k=0 (HTML: gripper up to ×1.2 at k=3,
×1.4 at k=5 and ×1.8 at k=8). Last 3 det evals; L3 marked "derived" were computed here and agree with the rounded HTML
numbers.

| arm | last 3 evals (env steps) | L3 | HTML |
|---|---|---|---|
| k=3 standard | 0.925 (8.56M), 0.905 (8.816M), 0.895 (9.0M) | 0.908 (derived) | 0.91 |
| k=3 equal | 0.91 (8.576M), 0.845 (8.832M), 0.895 (9.0M) | 0.883 (derived) | 0.88 |
| k=5 standard | 0.87, 0.92, 0.92 | 0.903 (derived) | 0.90 |
| k=5 equal | 0.93, 0.89, 0.905 | 0.908 (derived) | 0.91 |
| k=8 standard (stopped at 6M) | 0.72 (5.56M), 0.87 (5.816M), 0.88 (6.0M) | 0.823 (derived) | 0.82 |
| k=8 equal | 0.85, 0.84, 0.845 | 0.845 (derived) | 0.85 |
| k=0 reference (same in every panel) | 0.845, 0.80, 0.85 | – | – |

Intermediate values the HTML cites: k=8 equal 0.87 at 4.224M; k=0 0.61 at 4.024M; k=8 standard 0.525 at 4.024M (HTML
"0.53"). All match the JSON.

**Transport 6M snapshot (superseded; `transport_6M.json`, data as of 2026-11-10 12:27; not shown in index.html).**
L3 at ≤ 6M: k0 s1 0.793 (s2 0.405 and s3 0.112 were then only at 3M); k3 s1 0.885 (s2 0.322 and s3 0.62 at 3M);
k5 s1 0.868 (s2 0.40 and s3 0.60 at 3M).

#### A.3.b Adaptive k and random k (RL, 3 seeds, 9M)

Sources: `transport_seeds_final.json` (L3), `fig5_summary.json` (LE / AUC / GPU-h; adaptive = run `adaptivedetach_rho0.5`,
i.e. with the k-entropy fix), `fig4_curves`, `app_ep_len`, `app_stability`.

| method | per-seed last 3 evals | per-seed L3 | mean L3 | per-seed LE | fig4 mean ± SE | AUC (s1, s2, s3) | GPU-h (s1, s2, s3) | episode length | peak (app_stability) |
|---|---|---|---|---|---|---|---|---|---|
| Adaptive k, with k-entropy fix | s1 0.895, 0.93, 0.905; s2 0.895, 0.91, 0.92; s3 0.935, 0.86, 0.925 | 0.910, 0.908, 0.907 | **0.908** | 0.905, 0.92, 0.925 | 0.917 ± 0.006 | 0.555, 0.578, 0.578 | 48.595, 48.697, 48.771 | 282.5, 280.0, 275.5 | 0.945, 0.92, 0.935 |
| Adaptive k, before the fix (`adaptive_old`) | s1 0.885, 0.865, 0.91; s2 0.84, 0.845, 0.92; s3 0.94, 0.87, 0.965 | 0.887, 0.868, 0.925 | **0.893** | – | – | – | – | – | – |
| Uniform-random k | s1 0.85, 0.74, 0.825; s2 0.91, 0.90, 0.89; s3 0.81, 0.805, 0.87 | 0.805, 0.90, 0.828 | **0.844** | 0.825, 0.89, 0.87 | 0.862 ± 0.019 | 0.607, 0.652, 0.611 | 42.800, 42.653, 42.664 | 310.4, 308.9, 315.1 | 0.89, 0.92, 0.875 |

Training success (stoch): adaptive 0.901 ± 0.002, random k 0.891 ± 0.006. HTML seed means of the AUC: adaptive 0.57,
random k 0.62.
6M snapshot (`transport_6M.json`): random k L3 0.793, 0.865, 0.760 (mean 0.806); adaptive_old 0.713, 0.85, 0.847
(mean 0.803); adaptive with the fix was then only at 2.18M (in-progress mean 0.178).
Seed-mean curve (`transport_seeds_curves.json`, mean of single evals over seeds). At 4.024M: random k 0.698,
adaptive_old 0.613, k5 0.783, k3 0.753, k0 0.505, adaptive (fix) 0.580. At 9M: random 0.862, adaptive_old 0.932,
k5 0.920, k3 0.882, k0 0.853, adaptive (fix) 0.917. The step-0 evals (before learning) differ by arm: k0 0.012,
k3 0.213, k5 0.302, random 0.295, adaptive_old 0.300, adaptive 0.292.

**Equal-strength adaptive k (exp13, seed 1, 7.04M at data cut).** Det evals 0.90 (6.528M), 0.905 (6.784M) and 0.93
(7.04M). Standard-scale adaptive s1 at 6.584 / 6.84 / 7.096M: 0.92, 0.895, 0.90. At about 5M: equal 0.84 (4.992M)
against standard 0.725 (5.048M). Standard adaptive s1 at 9M: 0.895, 0.93, 0.905 (same as above).

**What adaptive k picks** (`transport_k_choice.json`; argmax k per 8-step chunk in the latest det eval, 200 episodes ×
100 chunks):

| run | env steps | det success | most frequent k (fraction) | mean chosen k, first → last time bin | ‖executed − base‖ at k=0 → k=19 |
|---|---|---|---|---|---|
| standard s1 | 9.0M | 0.905 | k=16 (0.178); k=9 0.113 | 6.86 → 10.94 | 2.366 → 0.227 |
| standard s2 | 9.0M | 0.92 | k=17 (0.229); k=16 0.110 | 7.77 → 12.16 | 1.507 → 0.209 |
| standard s3 | 9.0M | 0.925 | k=14 (0.194); k=1 0.156 | 8.09 → 9.99 | 2.032 → 0.249 |
| equal strength s1 | 7.04M | 0.93 | k=1 (0.241); k=2 0.218 | 1.55 → 7.50 | 1.016 → 0.818 |

HTML derived claims that agree with the JSON: no step gets more than 13% of chunks on average (k=17 averages 0.133).
35–50% of chunks pick step 14 or later. At equal strength, steps 0–5 take 66% of chunks.
fig6 (a) at 8.96M, mean over the 3 fix runs, k=0..19: 0.036, 0.079, 0.056, 0.044, 0.083, 0.039, 0.045, 0.050, 0.037,
0.048, 0.039, 0.046, 0.041, 0.034, 0.057, 0.040, 0.076, 0.088, 0.045, 0.017 (at step 0 every k was about 0.05).
Entropy (fix runs), first → last: `pi_k_entropy` 2.935→1.655, 2.926→1.705, 2.932→1.736; `k_entropy` 2.991→2.893,
2.985→2.866, 2.988→2.865.

#### A.3.c Controls: no-RL, residual SAC, best-of-N via the critic (exp13 headroom)

No-RL (`norl_per_k.json`, 600 episodes, SE ≈ 0.007–0.019; base 0.195):

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| zero noise | 0.032 | 0.15 | 0.285 | 0.265 | 0.27 | 0.30 | 0.30 | 0.235 |
| Gaussian noise | 0.185 | 0.248 | 0.27 | 0.237 | 0.215 | 0.233 | 0.237 | 0.222 |

Residual SAC β=0.3 (3M budget): LE 0.0, 0.0, 0.01; fig4 0.003 ± 0.003; AUC 0.0004, 0.0004, 0.0026; GPU-h 4.887,
4.830, 4.826; training success 0.010 ± 0.003. Not flagged as collapsed (peaks 0.005–0.01).

**Exp13 headroom, a best-of-N control** (`exp13_headroom.json`). The uniform-random-k agent trained to 6M (seed 1) is
used with no further training. 200 episodes per eval seed, 3 eval seeds, 600 pooled. Best-of-640 at k=0 and the
all-k choice both use 640 critic calls per chunk.

| arm | seed 1 | seed 2 | seed 3 | pooled | binomial SE (600) | seed SD |
|---|---|---|---|---|---|---|
| (iv) actor, mean noise (det) | 0.83 | 0.88 | 0.775 | 0.828 | 0.015 | 0.053 |
| (iii) actor, sampled noise | 0.81 | 0.87 | 0.795 | 0.825 | 0.016 | 0.040 |
| (ii) critic best of 640 noises at k=0 | 0.805 | 0.945 | 0.87 | 0.873 | 0.014 | 0.070 |
| (i) critic best (k, noise) over 20 steps × 32 noises | 0.855 | 0.915 | 0.865 | 0.878 | 0.013 | 0.032 |

Pooled paired exact McNemar tests: (i) vs (ii) diff +0.005, p = 0.834 (47 vs 44 discordant); (i) vs (iii) +0.053,
p = 0.0048; (ii) vs (iii) +0.048, p = 0.0106; (iii) vs (iv) −0.003, p = 0.930. The HTML says the step the critic
prefers "did not repeat across seeds".

#### A.3.d Diagnostics (transport)

Authority (`fig3a_authority.json`, 500 states, 64 draws):

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| action std | 0.083 | 0.077 | 0.073 | 0.063 | 0.054 | 0.045 | 0.037 | 0.011 |
| ‖a−a_base‖ | 1.811 | 1.674 | 1.548 | 1.306 | 1.079 | 0.859 | 0.684 | 0.180 |

(All 20 k values are in the JSON and decrease monotonically.)
Bound sweep (`bound_sweep.json`; reference k0 at c=1 = 0.0526; selected k shown, all 20 are in the JSON):

| c \ k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 | last k at or above the reference |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.053 | 0.049 | 0.045 | 0.038 | 0.033 | 0.029 | 0.024 | 0.008 | k=0 only |
| 1.5 | 0.091 | 0.085 | 0.080 | 0.069 | 0.059 | 0.049 | 0.041 | 0.012 | k=12 |
| 2.0 | 0.151 | 0.148 | 0.142 | 0.125 | 0.104 | 0.083 | 0.065 | 0.017 | k=17 |
| 3.0 | 0.329 | 0.346 | 0.348 | 0.333 | 0.290 | 0.215 | 0.152 | 0.025 | k=18 |

**Exp13 early-dip ablation** (`exp13_dip.json`; 3 seeds per arm; evals every 64k steps (50 episodes) from the end of
the 640k warm start; the baseline `base` = exp10 runs with evals every 256k on 200 episodes; data as of 2026-11-12
22:52; runs stopped at 1.66M). Arms: `tr` = noise trust region, `ent005` = `train.ent_coef=auto_0.05` (from
`exp_13_kick_headroom_dip_2026-11-10.md`), `kickzi` = kick parameterization with a zero-initialized actor. Values are
means over 3 seeds:

| k | arm | step 0 | 704k | 1.664M |
|---|---|---|---|---|
| 0 | base (exp10) | 0.012 | (896k: 0.025) | 0.113 |
| 0 | tr | 0.012 | 0.027 | 0.05 |
| 0 | ent005 | 0.012 | 0.0 | 0.04 |
| 0 | kickzi | 0.195 | 0.0 | 0.053 |
| 3 | base (exp10) | 0.213 | (896k: 0.058) | 0.133 |
| 3 | tr | 0.195 | 0.053 | 0.198 |
| 3 | ent005 | 0.225 | 0.053 | 0.127 |
| 3 | kickzi | 0.172 | 0.0 | 0.035 |

HTML conclusion: none of the three fixes removes the dip; kickzi starts exactly at the base policy and recovers slowest.

**Exp14, decision windows (no RL)** (`report/windows/index.html`, data as of 2026-11-12). 330 states (165 from demos,
165 from rollouts), 319 after 11 diverged states were dropped. 128 clean actions × 16 redraws per state; the Gaussian
control is fitted to 256 policy actions.
- Finding 1 (window exists): the action cluster shows a window at **44 of 77** multimodal states; the control-vs-control
  test passes at 0 of 77 (Fisher p = 9e-18). Gripper windows at 60 and 71 of 319 states. Critic value: 11 of 319,
  which fails the pre-registered 10-point margin.
- Toy check: policy window width 3.1 against 5.5 for the control (log-SNR units); the method passed 8 of 9 repeats.
- Finding 2 (does the window move by phase?): no. Half-resolved at DDIM step ~5–6 in every phase. The largest gaps are
  0.42 steps (cluster) and 0.62 (gripper 1). Gripper 0 has a 3.6-step gap, p = 0.044, from 3 states. The critic value
  settles at about step 16–17.
- Finding 3 (undecided share vs RL gain), with Spearman ρ = 0.95 and one-sided exact p = 5.7e-4. RL gain is
  measured at seed 1 as the mean of the evals at 5.56–6.0M minus the no-RL score:

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| share of critic value still undecided | 0.95 | 0.90 | 0.85 | 0.78 | 0.69 | 0.57 | 0.44 | 0.04 |
| RL gain over no RL | +0.61 | +0.64 | +0.60 | +0.59 | +0.52 | +0.22 | +0.30 | −0.01 |

  (Consistency check, not stated in the source: the gains match the seed-1 evals minus the *Gaussian* no-RL row of
  `norl_per_k`, e.g. k14 0.457 − 0.233 and k19 0.208 − 0.222.)
- Finding 4 (simulator, first chunk regenerated, then the base policy runs to the end; 20 states × 5 steps; 25,600
  episodes):

| regeneration step | 4 | 9 | 12 | 15 | 18 |
|---|---|---|---|---|---|
| success rate | 0.485 | 0.479 | 0.474 | 0.471 | 0.472 |
| share of success decided by the chunk | 0.00 | 0.01 | 0.01 | 0.01 | 0.00 |
| share of critic value decided by the chunk | 0.17 | 0.41 | 0.54 | 0.63 | 0.87 |
| critic's chunk ranking within a state (AUC) | 0.57 | 0.52 | 0.55 | 0.54 | 0.54 |
| success gain from the critic's top quarter | +0.032 | +0.027 | +0.020 | +0.020 | +0.005 |

  The critic ranks states by success with AUC 0.86. Other checks: nearest-chunk distance 0.57–0.59; short-horizon
  object effects are windowed at 6, 0 and 0 of 97 states. The critic comes from the random-k agent at 6M (0.79 success).
  Compute: about 0.8 GPU-h and 315 CPU core-h. Recommendation: fixed k ≈ 3–8.

Stability (`app_stability`): no transport run collapsed.

---

## B. π0 (flow VLA, 10 denoising steps, 50-step chunks), LIBERO-10

Protocol: det eval, **50 episodes per eval** (one per initial state), 1M env steps, noise bound b. Plain π0 (200
episodes, `pi0_zero_noise.json` `plain`): task 4 0.76 ± 0.030, task 6 0.78 ± 0.029, task 8 0.655 ± 0.034. Rounds:
exp7 = one 32-number noise row repeated over the 50 steps (k>0 runs also saw the raw 50×32 noise in their
observation); exp8 = structured noise (the agent sets per-channel time averages); exp9 = low-frequency (3 components
per action dimension, "lf3"), π0's planned actions in the observation ("abase"), b=2.5, and for adaptive the k-entropy
fix ("kdetach"); exp10 = seeds 1–2 of exp9. Final = L3 = mean of the last 3 det evals (150 episodes) ± binomial SE
(`pi0_final.json`). "start" = det eval at env step 0, before training, with zero agent output (exp9 only).

### B.1 Task: LIBERO-10 task 4

#### RL on the noise, fixed k (one seed, s0)
| round / arm | run | L3 ± SE | last 3 evals | start |
|---|---|---|---|---|
| exp7 k=0 (DSRL) | pi0_t4_k0_xtfull_s0 | 0.827 ± 0.031 | 0.74, 0.92, 0.82 | – |
| exp7 k=3 | pi0_t4_k3_xtfull_s0 | 0.147 ± 0.029 | 0.10, 0.14, 0.20 | – |
| exp7 k=6 | pi0_t4_k6_xtfull_s0 | 0.333 ± 0.038 | 0.30, 0.36, 0.34 | – |
| exp7 k=8 | pi0_t4_k8_xtfull_s0 | 0.387 ± 0.040 | 0.32, 0.34, 0.50 | – |
| exp8 k=0 structured, b=1 | pi0_t4_k0_xtfull_wstruct_s0 | 0.787 ± 0.033 | 0.82, 0.78, 0.76 | – |
| exp8 k=0 structured, b=2.5 | pi0_t4_k0_xtfull_wstruct_b2.5_s0 | 0.653 ± 0.039 | 0.66, 0.66, 0.64 | – |
| exp8 k=0 repeated + raw noise in obs | pi0_t4_k0_xtfull_xtobs_s0 | 0.213 ± 0.033 | 0.22, 0.28, 0.14 | – |
| exp9 k=0 low-freq | pi0_t4_k0_xtfull_lf3_abase_b2.5_s0 | 0.933 ± 0.020 | 0.94, 0.90, 0.96 | 0.86 |
| exp9 k=3 low-freq | pi0_t4_k3_xtfull_lf3_abase_b2.5_s0 | 0.933 ± 0.020 | 0.98, 0.90, 0.92 | 0.82 |
| exp9 k=0 structured + plan obs, b=1 | pi0_t4_k0_xtfull_wstruct_abase_s0 | 0.847 ± 0.029 | 0.78, 0.88, 0.88 | 0.80 |

#### Adaptive k (RL)
| arm | L3 ± SE | last 3 evals | start |
|---|---|---|---|
| exp7 adaptive ρ=0.5 (before fix) | 0.300 ± 0.037 | 0.34, 0.26, 0.30 | – |
| exp9 adaptive ρ=0.5 low-freq + k-entropy fix | 0.907 ± 0.024 | 0.92, 0.90, 0.90 | 0.86 |

#### Three seeds (exp9 s0 + exp10 s1, s2; `pi0_seeds_curves.json`, data as of 2026-11-10 15:42)
| method | s0 last 3 | s1 last 3 | s2 last 3 | step-0 eval (s0, s1, s2) | eval at ~50k (s0, s1, s2) | mean L3 over seeds (derived) | HTML |
|---|---|---|---|---|---|---|---|
| k=0 | 0.94, 0.90, 0.96 | 0.96, 0.98, 0.98 | 0.88, 0.86, 0.88 | 0.86, 0.86, 0.90 | 0.72, 0.48, 0.58 | 0.927 | 93% |
| k=3 | 0.98, 0.90, 0.92 | 0.92, 1.0, 0.88 | 0.94, 0.96, 0.88 | 0.82, 0.74, 0.84 | 0.76, 0.78, 0.58 | 0.931 | 93% |
| adaptive (fix) | 0.92, 0.90, 0.90 | 0.86, 0.92, 0.92 | 0.92, 0.90, 0.84 | 0.86, 0.88, 0.86 | 0.62, 0.60, 0.74 | 0.898 | 90% |

#### Controls without RL (`pi0_noise_pattern.json`, 100 episodes per point; `pi0_zero_noise.json`, 200 episodes per point)
| noise | k=0 | k=3 | k=6 | k=8 |
|---|---|---|---|---|
| iid Gaussian at every step | 0.82 | 0.76 | 0.79 | 0.78 |
| tiled (one Gaussian row repeated, the exp7 layout) | 0.06 | 0.14 | 0.03 | 0.12 |
| untrained agent's noise, repeated | 0.45 | 0.35 | 0.39 | 0.44 |
| untrained agent's distribution, drawn fresh | 0.78 | 0.87 | 0.84 | 0.86 |

Zero noise at k=0..9: 0.88, 0.85, 0.86, 0.875, 0.875, 0.84, 0.85, 0.865, 0.835, 0.81 (SE 0.023–0.028).

#### Diagnostics
- Steering distance (`pi0_dist.json`, mean |a − a_base| in det evals, first → last): exp7 k0 0.395 → 0.280;
  exp9 k0 0.058 → 0.156; exp9 k3 0.050 → 0.176; exp9 adaptive 0.035 → 0.133; exp9 structured 0.028 → 0.038.
- k chosen by adaptive (`pi0_adaptive_k.json`, fraction of sampled training chunks over the ~50k steps before the last
  eval, k=0..9). exp7 (before fix): 0.048, 0.049, 0.070, 0.020, 0.112, 0.020, 0.125, 0.107, 0.026, **0.421**.
  exp9 (fix): 0.151, 0.111, 0.109, 0.136, 0.081, 0.097, 0.106, 0.090, 0.070, 0.050.
- Learning curve detail (`pi0_curves.json`): exp7 k0 first eval (~52k) 0.16; it falls from 0.82 (751k) to 0.48 (801k).

### B.2 Task: LIBERO-10 task 6

#### RL on the noise, fixed k (s0)
| round / arm | L3 ± SE | last 3 evals | start |
|---|---|---|---|
| exp7 k=0 (DSRL) | 0.967 ± 0.015 | 0.94, 1.0, 0.96 | – |
| exp7 k=3 | 0.453 ± 0.041 | 0.36, 0.48, 0.52 | – |
| exp7 k=6 | 0.627 ± 0.039 | 0.50, 0.78, 0.60 | – |
| exp7 k=8 | 0.593 ± 0.040 | 0.56, 0.50, 0.72 | – |
| exp8 k=0 structured, b=1 | 0.807 ± 0.032 | 0.84, 0.80, 0.78 | – |
| exp8 k=0 structured, b=2.5 | 0.833 ± 0.030 | 0.78, 0.84, 0.88 | – |
| exp8 k=0 repeated + raw noise in obs | 0.473 ± 0.041 | 0.46, 0.42, 0.54 | – |
| exp9 k=0 low-freq | 0.987 ± 0.009 | 1.0, 0.96, 1.0 | 0.82 |
| exp9 k=3 low-freq | 0.98 ± 0.011 | 0.98, 1.0, 0.96 | 0.92 |
| exp9 k=0 structured + plan obs, b=1 | 0.86 ± 0.028 | 0.88, 0.86, 0.84 | 0.86 |

#### Adaptive k
| arm | L3 ± SE | last 3 evals | start |
|---|---|---|---|
| exp7 adaptive (before fix) | 0.627 ± 0.039 | 0.74, 0.52, 0.62 | – |
| exp9 adaptive (fix) | 0.967 ± 0.015 | 0.92, 0.98, 1.0 | 0.92 |

#### Three seeds (`pi0_seeds_curves.json`)
| method | s0 last 3 | s1 last 3 | s2 last 3 | step-0 eval | ~50k eval | mean L3 (derived) | HTML |
|---|---|---|---|---|---|---|---|
| k=0 | 1.0, 0.96, 1.0 | 1.0, 0.92, 0.94 | 0.92, 1.0, 1.0 | 0.82, 0.86, 0.78 | 0.56, 0.92, 0.80 | 0.971 | 97% |
| k=3 | 0.98, 1.0, 0.96 | 0.94, 0.96, 1.0 | 1.0, 0.98, 0.98 | 0.92, 0.76, 0.84 | 0.86, 0.66, 0.84 | 0.978 | 98% |
| adaptive (fix) | 0.92, 0.98, 1.0 | 0.98, 0.96, 1.0 | 0.98, 1.0, 1.0 | 0.92, 0.82, 0.84 | 0.64, 0.88, 0.68 | 0.980 | 98% |

#### Controls without RL
| noise | k=0 | k=3 | k=6 | k=8 |
|---|---|---|---|---|
| iid Gaussian | 0.82 | 0.77 | 0.76 | 0.79 |
| tiled | 0.12 | 0.07 | 0.13 | 0.30 |
| untrained agent's noise, repeated | 0.58 | 0.58 | 0.61 | 0.60 |
| untrained agent's distribution, fresh | 0.82 | 0.82 | 0.84 | 0.82 |

Zero noise at k=0..9: 0.875, 0.87, 0.85, 0.80, 0.86, 0.865, 0.855, 0.85, 0.805, 0.81.

#### Diagnostics
- Distance (first → last): exp7 k0 0.352 → 0.208; exp9 k0 0.095 → 0.189; k3 0.070 → 0.160; adaptive 0.044 → 0.177;
  structured 0.050 → 0.064.
- k chosen at the end: exp7 0.014, 0.029, 0.002, 0.002, 0.057, 0.053, 0.126, 0.109, 0.057, **0.551** (the HTML says
  "up to 61%" during training). exp9 0.154, 0.191, 0.125, 0.120, 0.108, 0.091, 0.092, 0.049, 0.041, 0.029.

### B.3 Task: LIBERO-10 task 8 ("put both moka pots on the stove")

#### RL on the noise, fixed k (s0)
| round / arm | L3 ± SE | last 3 evals | start |
|---|---|---|---|
| exp7 k=0 (DSRL) | 0.887 ± 0.026 | 0.92, 0.80, 0.94 | – |
| exp7 k=3 | 0.08 ± 0.022 | 0.10, 0.06, 0.08 | – |
| exp7 k=6 | 0.133 ± 0.028 | 0.12, 0.18, 0.10 | – |
| exp7 k=8 | 0.293 ± 0.037 | 0.32, 0.26, 0.30 | – |
| exp8 k=0 structured, b=1 | 0.74 ± 0.036 | 0.76, 0.76, 0.70 | – |
| exp8 k=0 structured, b=2.5 | 0.653 ± 0.039 | 0.60, 0.72, 0.64 | – |
| exp8 k=0 repeated + raw noise in obs | 0.213 ± 0.033 | 0.18, 0.18, 0.28 | – |
| exp9 k=0 low-freq | 0.987 ± 0.009 | 0.98, 1.0, 0.98 | 0.78 |
| exp9 k=3 low-freq | 0.953 ± 0.017 | 0.98, 0.92, 0.96 | 0.84 |
| exp9 k=0 structured + plan obs, b=1 | 0.873 ± 0.027 | 0.90, 0.86, 0.86 | 0.62 |

#### Adaptive k
| arm | L3 ± SE | last 3 evals | start |
|---|---|---|---|
| exp7 adaptive (before fix) | 0.293 ± 0.037 | 0.36, 0.20, 0.32 | – |
| exp9 adaptive (fix) | 0.947 ± 0.018 | 0.92, 0.98, 0.94 | 0.72 |

#### Three seeds (`pi0_seeds_curves.json`)
| method | s0 last 3 | s1 last 3 | s2 last 3 | step-0 eval | ~50k eval | mean L3 (derived) | HTML |
|---|---|---|---|---|---|---|---|
| k=0 | 0.98, 1.0, 0.98 | 0.90, 0.98, 0.92 | 0.98, 0.98, 1.0 | 0.78, 0.76, 0.74 | **0.02**, 0.62, 0.72 | 0.969 | 97% |
| k=3 | 0.98, 0.92, 0.96 | 0.96, 0.92, 0.94 | 0.90, 0.98, 0.92 | 0.84, 0.84, 0.74 | **0.0**, **0.02**, 0.56 | 0.942 | 94% |
| adaptive (fix) | 0.92, 0.98, 0.94 | 0.90, 0.96, 0.90 | 0.90, 0.96, 1.0 | 0.72, 0.76, 0.78 | 0.66, 0.92, **0.02** | 0.940 | 94% |

#### Controls without RL
| noise | k=0 | k=3 | k=6 | k=8 |
|---|---|---|---|---|
| iid Gaussian | 0.61 | 0.68 | 0.70 | 0.64 |
| tiled | 0.01 | 0.01 | 0.05 | 0.03 |
| untrained agent's noise, repeated | 0.16 | 0.13 | 0.18 | 0.19 |
| untrained agent's distribution, fresh | 0.50 | 0.51 | 0.49 | 0.48 |

Zero noise at k=0..9: 0.44, 0.435, 0.39, 0.40, 0.455, 0.40, 0.45, 0.365, 0.38, 0.53. All are **below** plain π0 at
0.655.

#### Diagnostics
- Distance (first → last): exp7 k0 0.335 → 0.190; exp9 k0 0.054 → 0.148; k3 0.050 → 0.146; adaptive 0.033 → 0.169;
  structured 0.033 → 0.041.
- k chosen at the end: exp7 0.036, 0.065, 0.131, 0.060, 0.053, 0.009, 0.024, 0.107, 0.107, **0.408**. exp9 0.144,
  0.159, 0.185, 0.140, 0.101, 0.083, 0.053, 0.086, 0.041, 0.008. The HTML adds (no JSON): at the final det eval, k=1 or
  k=2 was chosen in 356 of 799 chunks and k=9 in 6.
- Rollout notes (index.html `ROLL_METHODS`): π0 steered k=0 (exp9 s0) "final success 0.99"; this matches L3 0.987.

Compute (from `notes/blind_review_2026-11-08.md`, context only): exp_7 was "15 π0 runs, ~50 GPU-h".

---

## C. π0.5 (flow VLA), LIBERO

Protocol: det eval, 50 episodes per eval, 1M env steps, 3 seeds (0–2). Final per seed = L3 (150 episodes). The bar is
the mean over seeds, as stored in the JSON (`pi05_final.json`; data as of 2026-11-10 15:42; all 36 runs finished).
Methods (exp12): k=0, k=3, and adaptive with the k-entropy fix, all with the low-frequency noise, π0.5's planned
actions in the observation, and b=2.5. The untrained base is from `pi05_curves.json` `base`. The rollout note says
"plain π0.5 sampling, replanning every 10 steps · success 0.74 (50 episodes)" for #8.

There are no separate no-RL control or diagnostic results for π0.5 in this report beyond the base and step-0 evals.

### C.1 LIBERO-10 #8 "put both moka pots on the stove" (base 0.74)
| method | per-seed L3 (s0, s1, s2) | per-seed last 3 | mean over seeds | step-0 eval (s0, s1, s2) | ~50k eval |
|---|---|---|---|---|---|
| k=0 | 0.927, 0.947, 0.933 | 0.94, 0.88, 0.96 / 0.96, 0.96, 0.92 / 0.92, 0.94, 0.94 | 0.936 | 0.74, 0.88, 0.68 | 0.34, 0.36, 0.72 |
| k=3 | 0.933, 0.88, 0.98 | 0.96, 0.92, 0.92 / 0.94, 0.82, 0.88 / 0.96, 0.98, 1.0 | 0.931 | 0.86, 0.86, 0.82 | 0.68, 0.72, 0.60 |
| adaptive (fix) | 0.927, 0.907, 0.92 | 0.94, 0.92, 0.92 / 0.86, 0.88, 0.98 / 0.92, 0.90, 0.94 | 0.918 | 0.82, 0.78, 0.74 | 0.92, 0.62, 0.64 |

Rollout notes: k=3 s2 "final success 0.98" (matches); adaptive s0 "0.93" (JSON 0.927).

### C.2 LIBERO-90 #14 "put the middle black bowl on the plate" (base 0.26)
| method | per-seed L3 | mean | step-0 eval | ~50k eval |
|---|---|---|---|---|
| k=0 | 0.94, 0.94, 0.973 | 0.951 | 0.24, 0.22, 0.24 | 0.26, 0.40, 0.74 |
| k=3 | 0.927, 0.947, 0.973 | 0.949 | 0.20, 0.24, 0.28 | 0.50, 0.56, 0.48 |
| adaptive (fix) | 0.913, 0.94, 0.973 | 0.942 | 0.24, 0.26, 0.22 | 0.48, 0.32, 0.36 |

### C.3 LIBERO-90 #28 "close the top drawer of the cabinet" (base 0.50)
| method | per-seed L3 | mean | step-0 eval | ~50k eval |
|---|---|---|---|---|
| k=0 | 0.987, 0.98, 0.987 | 0.984 | 0.52, 0.46, 0.50 | 0.84, 0.96, 0.70 |
| k=3 | 0.993, 0.987, 0.993 | 0.991 | 0.58, 0.42, 0.48 | 0.78, 0.88, 0.80 |
| adaptive (fix) | 1.0, 1.0, 0.98 | 0.993 | 0.64, 0.60, 0.54 | 0.62, 0.70, 0.78 |

### C.4 LIBERO-90 #77 "pick up the book and place it in the back compartment of the caddy" (base 0.20)
| method | per-seed L3 | mean | step-0 eval | ~50k eval |
|---|---|---|---|---|
| k=0 | 0.993, 0.993, 0.987 | 0.991 | 0.12, 0.10, 0.12 | 0.14, 0.96, 0.92 |
| k=3 | 0.993, 0.98, 0.987 | 0.987 | 0.06, 0.12, 0.14 | 0.78, 0.88, 0.80 |
| adaptive (fix) | 0.98, 0.96, 0.973 | 0.971 | 0.08, 0.14, 0.20 | 0.68, 0.84, 0.88 |

HTML summary (Seeds b) matches the JSON: "LIBERO-10 #8 0.94/0.93/0.92; LIBERO-90 #14 0.95/0.95/0.94, #28 0.98/0.99/0.99,
#77 0.99/0.99/0.97".

---

## D. Compute summary (all models)

| model / task | method | GPU-h per run (`fig5_summary.json`) | wall-h |
|---|---|---|---|
| DPPO can (1M) | fixed k0 / k1 | 1.768 / 1.787 | 10.61 / 10.72 |
| DPPO can | adaptive s1–s3 | 2.650, 2.500, 2.499 | 13.25, 15.00, 15.00 |
| DPPO can | random k s1–s3 | 2.518, 2.480, 2.478 | 12.59, 14.88, 14.87 |
| DPPO can | residual s1–s3 | 1.467, 1.444, 1.443 | 4.40, 8.66, 8.66 |
| DPPO can | CEM | 0.052 | 0.156 |
| DPPO square (2M) | fixed k0 / k1 | 3.797 / 3.884 | 22.78 / 23.31 |
| DPPO square | adaptive | 5.645, 5.504, 5.637 | 28.22, 27.52, 28.18 |
| DPPO square | random k | 4.857, 4.778, 4.857 | 29.14, 28.67, 29.14 |
| DPPO square | residual | 2.835, 2.838, 2.831 | 17.01, 17.03, 16.99 |
| DPPO transport (9M) | k0 s1–s3 | 22.513, 25.221, 25.288 | 81.06, 75.66, 75.86 |
| DPPO transport | k5 s1–s3 | 22.176, 25.456, 24.725 | 79.90, 76.37, 74.18 |
| DPPO transport | adaptive (fix) | 48.595, 48.697, 48.771 | 145.78, 146.09, 146.31 |
| DPPO transport | random k | 42.800, 42.653, 42.664 | 128.40, 127.96, 127.99 |
| DPPO transport (3M) | residual | 4.887, 4.830, 4.826 | 14.66, 14.49, 14.48 |
| exp14 analysis | – | ~0.8 GPU-h + 315 CPU core-h (windows report) | – |
| π0 exp7 (15 runs) | – | ~50 GPU-h total (notes/blind_review, context) | – |

No GPU-hour numbers are given for π0 exp9/10 or π0.5 exp12 in the report.

---

## E. HTML ↔ JSON disagreements and stale text

1. **Stale header and status boxes.** The page header reads "updated 2026-11-04 · WORK IN PROGRESS · CAN ONLY · 1 SEED",
   but the page contains data up to Nov 16–20. The "Where things stand", "What we know so far (updated Nov 6)" and
   "Claims" boxes are Nov 6 snapshots (transport at 4.0–4.8M) that the 9M JSONs supersede:
   - "at 4.8M, steps 0, 3 and 5 are at 0.77, 0.75 and 0.77; steps 8, 11 at 0.67, 0.59; steps 14–19 at 0.17–0.35";
   - "at 4.0M random k 0.70 (0.63, 0.77, 0.70), best fixed 0.77, adaptive 0.61 (0.49, 0.76, 0.59), DSRL 0.61", and
     Claim 3 "adaptive (0.61) is behind both".
   The final JSON has adaptive with the fix at 0.908, against k0 0.832 and random k 0.844 (L3 at 9M). The 4.0M
   seed-mean curve gives random 0.698 and adaptive_old 0.613, which is consistent with the snapshot.
2. **Windows report (Nov 12) vs the final JSON.** The windows report says "at 8–9M, fixed k=3 and k=5 reach 0.91–0.92,
   against 0.87 for adaptive k (before the entropy fix) and 0.82 for k=0". The final L3 means are k3 0.896, k5 0.911,
   adaptive_old 0.893 and k0 0.832. The windows report also recommends dropping the learned step choice, written before
   adaptive with the fix finished at 0.908.
3. **Metric mismatch between captions.** Fig 2 (`fig2_sweep`) uses the single last eval (e.g. transport k=8 0.88,
   k=11 0.75; can k0 0.94). `transport_9M` and `can_results` use L3 (k=8 0.823, k=11 0.73; can k0 0.932). Both appear in
   the HTML. Fig 4 and Fig 5 also use the last eval (transport k5 0.92 ± 0.023), while Seeds e/f use L3 (k5 0.911).
4. The Fig 4b caption says "transport is still running toward 9M", but `train_curves.json` `status.transport.complete`
   is `true` (9,000,000 / 9,000,000).
5. The Seeds-section intro says "Data as of Nov 10, 12:27". `pi05_*` and `pi0_seeds_curves` are stamped 2026-11-10
   15:42, and `transport_*` 9M are 2026-11-15 15:42. 12:27 matches only the unreferenced `transport_6M.json`.
6. The X13 c caption says "data as of Nov 20". `exp13_equal_strength.json` is stamped 2026-11-16 14:03, but the cited
   values (adaptive equal 0.90 / 0.905 / 0.93 at 6.5–7.0M) match the JSON.
7. The HTML has "zero noise at step 1, re-checked on 1,500 episodes: 0.826 ± 0.010" and, in the status box, "0.81".
   No JSON contains the 1,500-episode re-check; the JSON has 0.815 on 200 episodes.
8. The π0 three-seed caption says "On task 8 every method briefly collapses at the first eval (50k)". Per seed, only
   some seeds collapse (k0 0.02 / 0.62 / 0.72; k3 0.0 / 0.02 / 0.56; adaptive 0.66 / 0.92 / 0.02).
9. Seeds e says adaptive with the fix "at 6.6M was at 0.83, level with DSRL (0.82) and behind k=3 (0.90) and k=5
   (0.91)". No JSON stores L3 at 6.6M, so this cannot be checked. The seed-mean single eval at 6.584M is 0.868 for
   adaptive, 0.853 for k0, 0.917 for k3 and 0.927 for k5.
10. The Fig 7 caption promises "Top-3-k restriction, noise trust region, best-of-N at eval, entropy target for k". The
    JSON holds only ρ=0.25 on can (one seed, +0.012); the other ablations are listed as pending. The best-of-N idea
    appears instead as exp13 headroom on transport. Fig 3b–c: "denoising loss not computed yet". Fig 6:
    "phase labels pending".
11. Square "adaptive (0.96, three seeds) and random k (0.96)" (status box) has no L3 JSON. The LE values are 0.97–0.98.
12. Can residual SAC has 3 seeds in `can_results`/`fig5`, but `app_stability` lists 4 can residual runs (two labelled
    seed 1). This is probably the β=0.1 run that `train_curves` lists (n=1), but it is ambiguous.
13. π0.5 "base" (0.74 / 0.26 / 0.50 / 0.20) is stored as a scalar in `pi05_curves.json` with no episode count. The
    rollout note says 50 episodes for #8. The step-0 evals of the steered runs vary from 0.68 to 0.88 on #8, so the
    source of the base number is not stated.
14. `fig6_k_usage` (a) for can averages over 4 runs including ρ=0.25 ("rho=any"). The other adaptive tables use
    ρ=0.5 only.
