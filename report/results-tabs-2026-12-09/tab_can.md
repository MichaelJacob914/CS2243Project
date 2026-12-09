# DPPO diffusion MLP (`can_pre_diffusion_mlp_ta4_td20`) on robomimic can

**Model card**

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO robomimic pretrain `can_pre_diffusion_mlp_ta4_td20`, `checkpoint/state_5000.pt` (path in `adsrl_window/dsrl/cfg/robomimic/dsrl_can.yaml`, key `base_policy_path`) |
| Architecture | DPPO diffusion MLP, `mlp_dims` [512, 512, 512], residual style (`dsrl_can.yaml`); trained with 20 DDPM denoising steps (td20) |
| Inputs | Low-dim robot and object state, obs_dim 23, one observation step (`dsrl_can.yaml`) |
| Action dim and chunk | 7-d action, chunk of 4 (ta4); the steered noise x_T is 4 x 7 = 28-d |
| K | 8 deterministic DDIM steps over the 20 DDPM steps; k0 (initial noise) .. k7 (last step) |
| Task | One robot arm picks up a can and places it in its bin (robomimic can) |
| Success definition and horizon | Success = first reward > 0 (Michael's protocols: first reward > 0, episode stops, exp20 note 'UNSTATED CHOICES'; Charles's evals: any chunk with reward > -1, exp_2 'Base success re-check'); at most 300 env steps per episode (`max_episode_steps` 300 in `dsrl_can.yaml`) |
| Base success, RL protocol (Charles) | **42.1 % ± 1.3** (1,500 eps = 3 seeds x 500, fresh x_T per chunk; exp_2 base re-check, `fig_base_success.json`). Earlier 37.5 % ± 3.4 (200 eps, exp_1 Task B) is superseded. The no-RL Gaussian-noise row at k0 is the base itself: 48.5 % (200 eps, `norl_per_k.json`) |
| Base success, guidance protocol (Michael, exp20) | 39.0 % (300 eps, reset seeds 1000 + e; derived from raw episodes (no note reports them): 117 / 300 successes in the base rows of exp20 `episodes.csv`, recounted with awk 2026-12-09) |
| Base success, best-of-N protocol (Michael, exp23 / exp28 / exp29) | 39.5 % (200 eps, reset seed 1000 + e, x_T seed (0, e, c)); exp28 and exp29 base reruns agree per episode 1.000 (`figures/exp28/summary.txt`, `figures/exp29/summary.txt`) |
| Base success, other Michael protocols | 44.9 % (4,000 eps, reset seeds 100000 + e; exp28 critic training data). 52.2 % (400 eps, reset 5000 + e, x_T seed 7; exp28e fresh-seed replicate; exp28 note sections 'Runs' (66933216 COMPLETED line) and 'exp28e replicate result') |
| Who ran the experiments | Charles: exp_0 - exp_14 and his report (DSRL per k, adaptive k, random k, bound sweep, residual SAC, CEM, no-RL zero / Gaussian re-noise per k, authority). Michael: exp_15 - exp_29 (window rule and DPPO weight fine-tuning blocks exp15, gradient guidance exp20, best-of-N with attractor exp23 and MC critic exp28 incl. data scaling and replicate, step estimator exp23b, re-noise control exp29) |

## Headline results

- **RL on the noise learns can at every step, best at k1; the last step lags.** Mean of last 3 evals: k0 93.2 %, k1
  95.7 %, k7 77.3 % (base 42.1 %). Adaptive k 93.4 % and uniform-random k 92.4 % (3 seeds) tie DSRL at k0 (Table 1.1, 1.2).
- **Most of the early-step RL gain needs no RL.** Re-noising with w = 0 at k1, frozen policy: 82.6 % (1,500 eps) vs
  base 42.1 %. Over its own no-RL row, DSRL at k1 adds only 14.2 pp (Table 1.1, 4.1).
- **Best-of-N with an MC critic of the frozen policy beats everything else at test time: +47.0 pp (k2, N = 8).** The
  OmniGuide attraction reaches +36.0 pp (k1, N = 4). Both follow the N x k law: the best step moves later as N grows;
  k0 falls from +45.5 (N = 4) to +15.5 pp (N = 64) under the critic (Tables 3.1 - 3.4).
- **About half of the best select gain is re-noising alone.** k2, N = 8: +47.0 = re-noise +25.5 + selection +21.5 pp
  (Table 4.3).
- **Gradient guidance helps a little, and one late step is about as good as all steps:** best single step +14 pp vs
  all steps +16 pp (exp23 quote); select is about 2.5x larger (Table 2.1, 2.2).
- **A wider noise bound gives control back to late steps but kills k0:** k7 77.3 % -> 85.2 % and k6 84.0 % -> 92.3 % at
  bound 3; k0 at bound 3: 0.0 % for the whole run (Table 1.3).

## 1. RL on the noise (DSRL)

**Table 1.1 - DSRL at a fixed step k (bold = best per column; the ‖a − a_base‖ column is not ranked)**
Source: `can_results.json` / exp_2 Wave 0 (L3), `fig2_sweep.json` (LE, steps to 80 % of best), exp_2 Progress Log 2026-11-04 09:10 (first det eval
>= 80 %), `fig3bc_distance.json`; seed 1, 1M env steps, deterministic eval, 200 eps per eval (L3 = mean of last 3
evals = 600 eps; LE = single last eval). No-RL column: `can_results.json` `no_rl` (200 eps; k0 = tanh-bounded noise,
1,500 eps).

| k | Success L3 (%) | Success LE (%) | Gain L3 vs base 42.1 (pp) | No-RL success at same k (%) | Gain L3 over no-RL (pp) | First det eval >= 80 % (env steps) | Steps to 80 % of best (env steps) | Mean ‖a − a_base‖ at final eval |
|---|---|---|---|---|---|---|---|---|
| k0 (DSRL) | 93.2 | 94 | +51.1 | 70.5 | +22.7 | 408k | 312,016 | 1.070 |
| k1 | **95.7** | **97.5** | **+53.6** | 81.5 | +14.2 | **216k** | **216,016** | 0.995 |
| k2 | 95.2 | 94.5 | +53.1 | 76.0 | +19.2 | 312k | **216,016** | 0.969 |
| k3 | 92.0 | 96 | +49.9 | 73.5 | +18.5 | 312k | 264,016 | 0.876 |
| k4 | 90.2 | 93 | +48.1 | 61.5 | +28.7 | **216k** | **216,016** | 0.761 |
| k5 | 87.7 | 89 | +45.6 | 61.5 | +26.2 | 696k | 312,016 | 0.601 |
| k6 | 84.0 | 84 | +41.9 | 54.5 | **+29.5** | 552k | 264,016 | 0.447 |
| k7 | 77.3 | 79.5 | +35.2 | 53.0 | +24.3 | never | 456,016 | 0.238 |

How to read: k0 - k4 all end at 90 - 96 %; only k5 - k7 fall off (k7 77.3 %). Gains columns are derived here
(L3 minus base or minus the no-RL row). Charles's note: compare each fixed-k run with its own no-RL row, not the base.

**Table 1.2 - Adaptive k and uniform-random k vs fixed k (bold = best mean)**
Source: `can_results.json` (L3), `fig5_summary.json` (LE, AUC, GPU-h), `fig4_curves.json` (LE mean ± SE),
`app_ep_len.json`; exp_2 (seed 1) and exp_3 (seeds 2 - 3); 1M env steps, deterministic eval, 200 eps per eval.
ρ = 0.25 row: exp_2 Progress Log 2026-11-04 09:10 (L3); LE from `app_stability.json`.

| Method | Seeds | Success L3 per seed (%) | Mean L3 (%) | Success LE per seed (%) | LE mean ± SE (%) | Normalized AUC per seed | GPU-h per run | Episode length when successful |
|---|---|---|---|---|---|---|---|---|
| Fixed k0 (DSRL) | 1 | 93.2 | 93.2 | 94 | – | 0.760 | 1.768 | – |
| Fixed k1 (oracle pick) | 1 | 95.7 | **95.7** | 97.5 | – | 0.860 | 1.787 | – |
| Adaptive k, ρ = 0.5 | 3 | 93.8, 92.3, 94.0 | 93.4 | 94, 94, 95 | 94.3 ± 0.3 | 0.830, 0.817, 0.816 | 2.650, 2.500, 2.499 | 87.9, 89.1, 89.7 |
| Adaptive k, ρ = 0.25 | 1 | 94.7 | 94.7 | 95.5 | – | – | – | – |
| Uniform-random k | 3 | 93.2, 91.3, 92.8 | 92.4 | 93.5, 90.5, 94 | 92.7 ± 1.1 | 0.786, 0.807, 0.820 | 2.518, 2.480, 2.478 | 104.0, 102.1, 102.5 |

How to read: all methods land within 3.3 pp of each other; learning k costs about 1.4x the GPU-hours of a fixed k
(2.5 vs 1.77 GPU-h). Adaptive episodes are shorter when successful (88 - 90 vs 102 - 104 steps).

**Table 1.3 - Noise-bound sweep: DSRL success with the noise bound scaled by c (bold = best per row)**
Source: exp_4 Progress Log 2026-11-04 23:40 / `bound_train.json`; seed 1, 1M env steps, deterministic eval, L3 over 600 eps ± binomial SE. c = 1 is
the Wave 0 run of Table 1.1.

| k | c = 1 Success (%) | c = 1.5 Success (%) | c = 2 Success (%) | c = 3 Success (%) |
|---|---|---|---|---|
| k0 | **93.2** ± 1.0 | 92.7 ± 1.1 | **93.2** ± 1.0 | 0.0 ± 0.0 |
| k4 | 90.2 ± 1.2 | 90.2 ± 1.2 | **96.5** ± 0.8 | 93.3 ± 1.0 |
| k6 | 84.0 ± 1.5 | 85.8 ± 1.4 | 86.8 ± 1.4 | **92.3** ± 1.1 |
| k7 | 77.3 ± 1.7 | 76.5 ± 1.7 | 81.3 ± 1.6 | **85.2** ± 1.5 |

How to read: more noise range recovers part of the late-step loss (k7 +7.9 pp at c = 3) while k0 at c = 3 "stayed at
~0 for the entire run" (untrained step-0 stochastic eval 0.5 %, mean ‖a − a_base‖ 2.45).

**Table 1.4 - Short-budget parity check of the DSRL code at k0 and k4 (bold = highest per column)**
Source: exp_1 §Verdict and §Fixed k=4 (jobs 57503563, 57555939, 57562281); 200k env steps; mean success over evals at
72k - 192k env steps, 200 eps per eval; ± = SE across seeds (per-seed values in brackets).

| Arm | Seeds | Stochastic success (%) | Deterministic success (%) |
|---|---|---|---|
| Upstream DSRL-NA | 3 | 49.3 ± 3.2 (55.7, 45.6, 46.7) | 46.1 ± 3.0 |
| Our code, k0, x_T not in network inputs (new default) | 3 | 53.3 ± 1.4 (55.2, 50.5, 54.2) | 47.6 ± 3.1 |
| Our code, k4, x_T only in actor-noise and critic inputs | 2 | **55.1** (58.5, 51.8) | **53.6** |

How to read: our k0 matches upstream DSRL (final eval at 200k: 55.5 / 52.5 / 57.0 % stochastic). The note: "k=4
(0.551) is on par with k=0 (0.533) on can at 200k (2 vs 3 seeds; not a claim)".

## 2. Guidance (gradient)

**Table 2.1 - Gradient guidance as reported in the notes (bold = best)**
Source: exp23 Results (2026-12-06), computed by `scripts/exp23/summary.py` from exp20 data; exp20 sweep (job 65938815),
300 eps per condition, deterministic DDIM, attractor energy on the can position; strength set by a target first-chunk
mean action change (.05 / .15 / .4 env units). The exp20 note itself has no results section.

| Setting | Gain vs base (pp) |
|---|---|
| Best single step ("k7 @ .15") | +14 |
| All 8 steps (target .4) | **+16** |
| Best-of-N, attractor (exp23, for scale) | +36 |

How to read: select with the same energy gives about 2.5x more (exp23 'Results': "Select beats gradient ~2.5x").
The "k7 @ .15" label could not be reproduced from the raw rows (see Table 2.2).

**Table 2.2 - Per-step gradient guidance, all settings (derived; bold = best per column)**
Source: derived from raw episodes (no note reports them): awk count of `success` in `/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/can/episodes.csv` (exp20,
job 65938815; 300 eps per cell, reset seeds 1000 + e, x_T seeded by (0, e, chunk); base 39.0 % on the same 300 eps).
Recounted with awk 2026-12-09 (verification): the base and all 39 cells match; each condition's λ is mapped to its target through `exp20/can/calib.json`. Strength: calibrated λ per (setting, target); mean realized displacement rises with the
target in every row (ratio realized / nominal .259, exp20 gate). Gain = success - 39.0.

| Guided steps | Target .05: Success (%) | Gain (pp) | Target .15: Success (%) | Gain (pp) | Target .4: Success (%) | Gain (pp) |
|---|---|---|---|---|---|---|
| k0 | 42.7 | +3.7 | 47.3 | +8.3 | 53.0 | +14.0 |
| k1 | 44.3 | +5.3 | 47.3 | +8.3 | 50.3 | +11.3 |
| k2 | 43.7 | +4.7 | 51.0 | +12.0 | 51.3 | +12.3 |
| k3 | **45.7** | **+6.7** | 46.3 | +7.3 | 45.7 | +6.7 |
| k4 | 42.7 | +3.7 | 46.7 | +7.7 | 50.3 | +11.3 |
| k5 | 43.7 | +4.7 | 46.0 | +7.0 | 51.3 | +12.3 |
| k6 | 44.0 | +5.0 | 48.7 | +9.7 | 49.3 | +10.3 |
| k7 | 44.0 | +5.0 | **52.3** | **+13.3** | 48.7 | +9.7 |
| k6-7 | 42.7 | +3.7 | **52.3** | **+13.3** | 49.7 | +10.7 |
| k5-7 | 43.7 | +4.7 | 47.7 | +8.7 | **55.0** | **+16.0** |
| k4-7 | 43.3 | +4.3 | 50.0 | +11.0 | 54.0 | +15.0 |
| k0-3 | 43.0 | +4.0 | 49.7 | +10.7 | 47.7 | +8.7 |
| all (k0-7) | 45.3 | +6.3 | 50.3 | +11.3 | 54.7 | +15.7 |

How to read: every setting gains 4 - 16 pp with no clear best step (300 eps per cell; no se is reported for these cells).
All steps +15.7 matches the note's "+.16"; the best single step is k0 at target .4 (+14.0), while k7 at .15 gives +13.3.

**Table 2.3 - Sampler cost per call, guided + unguided chunk (bold = cheapest guided)**
Source: exp20 note, section 'Gate', Timing lines (gate file `gate_can.json`); ms per sampler call; A100 for GPU.

| Device, batch | None (ms) | Last step guided (ms) | All steps guided (ms) |
|---|---|---|---|
| CPU, b1 | 3.1 | **4.5** | 15.0 |
| CPU, b64 | 9.1 | **12.8** | 38.1 |
| GPU, b1 | 8.0 | **14.1** | 51.9 |
| GPU, b64 | 8.9 | **14.6** | 24.8 |

How to read: one guided step costs +20 - 45 % of an unguided call (exp20, all tasks), all steps 3 - 5x.

## 3. Best-of-N (select)

Select = branch-and-select at step k: candidate 0 is the unsteered chunk; candidates 1 .. N-1 re-noise the step-k
input with fresh noise; the candidate with the lowest energy runs. At k0 this is plain best-of-N over fresh x_T.

**Table 3.1 - Select with the OmniGuide attraction energy, gain vs base (bold = best step per N)**
Source: exp23 (jobs 66320296; N = 32: 66586221), grid as printed in `figures/exp28/summary.txt`; 200 eps per cell,
paired with base 39.5 %; deterministic DDIM; ± se. Sampler cost: exp23 note 'Results (2026-12-06)'; the N = 32 tie quote: exp23b 'Results' caveat.

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) |
|---|---|---|---|---|---|
| k0 | **+33.5** ± 4.4 | +30.0 ± 4.9 | +9.0 ± 4.7 | −22.0 ± 4.4 | −34.0 ± 3.6 |
| k1 | +32.0 ± 4.3 | **+36.0** ± 4.5 | +34.5 ± 4.6 | +29.5 ± 5.0 | +14.0 ± 5.0 |
| k2 | +28.0 ± 4.3 | +35.5 ± 4.4 | **+35.0** ± 4.5 | +32.0 ± 4.8 | +30.0 ± 4.9 |
| k3 | +17.5 ± 4.2 | +28.0 ± 4.7 | +27.0 ± 4.5 | **+35.0** ± 4.5 | +29.5 ± 4.6 |
| k4 | +18.5 ± 4.4 | +26.5 ± 4.3 | +23.0 ± 4.6 | +26.5 ± 4.6 | +28.0 ± 4.4 |
| k5 | +23.5 ± 4.2 | +25.5 ± 4.5 | +20.5 ± 4.8 | +21.5 ± 4.9 | **+30.5** ± 4.5 |
| k6 | +16.0 ± 4.2 | +28.0 ± 4.3 | +22.5 ± 4.5 | +21.5 ± 4.5 | +24.0 ± 4.8 |
| k7 | +8.5 ± 3.7 | +16.0 ± 4.2 | +21.5 ± 4.2 | +23.0 ± 4.3 | +25.5 ± 4.6 |

How to read: best step k0 -> k1 -> k2 -> k3 -> k5 as N = 2 -> 32; plain best-of-N (k0) turns negative at N = 16
(−22.0). "N32's k5 +.30 vs k3 +.29 is a tie within noise." Sampler cost 1.24x / 1.47x / 1.92x / 2.77x (N 2 / 4 / 8 / 16).

**Table 3.2 - Select with the MC success critic of the frozen policy, β = 0 (bold = best step per N)**
Source: exp28 note sections 'Results' and 'exp28d results' (job 66934536; N = 32 / 64: exp28d 67022044 / 67022070), `figures/exp28/summary.txt`; 200 eps per cell,
paired with base 39.5 %; ± se. Critic: 5-MLP bootstrap ensemble fit on 4,000 base episodes (success 44.9 %, 252,933
chunks; val AUC .897; exp28 'Runs', job 66933216); energy −(mean − β·std).

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) | N = 64 Gain (pp) |
|---|---|---|---|---|---|---|
| k0 | +37.5 ± 4.2 | +45.5 ± 4.0 | +42.0 ± 4.3 | +34.0 ± 4.4 | +24.5 ± 5.1 | +15.5 ± 5.1 |
| k1 | **+43.0** ± 3.9 | +46.0 ± 3.9 | +44.5 ± 4.4 | +44.5 ± 4.2 | +35.5 ± 4.2 | +29.5 ± 4.5 |
| k2 | +39.0 ± 4.0 | **+46.5** ± 3.9 | **+47.0** ± 4.2 | **+45.0** ± 4.2 | +38.0 ± 4.5 | +35.0 ± 4.5 |
| k3 | +30.5 ± 4.0 | +41.0 ± 4.0 | +42.0 ± 4.1 | +42.0 ± 4.3 | **+43.0** ± 4.4 | **+39.5** ± 4.2 |
| k4 | +24.5 ± 4.0 | +29.5 ± 4.4 | +36.0 ± 4.2 | +37.5 ± 4.3 | +29.5 ± 4.6 | +32.0 ± 4.6 |
| k5 | +19.5 ± 3.6 | +24.0 ± 4.3 | +31.0 ± 4.4 | +30.0 ± 4.6 | +20.0 ± 4.7 | +27.0 ± 4.5 |
| k6 | +17.0 ± 3.8 | +24.0 ± 4.1 | +27.0 ± 4.3 | +22.5 ± 4.1 | +23.0 ± 4.2 | +20.5 ± 4.5 |
| k7 | +6.0 ± 2.9 | +13.0 ± 3.5 | +18.0 ± 4.0 | +16.0 ± 3.8 | +22.0 ± 3.6 | +14.5 ± 4.3 |

How to read: all 42 k < 7 cells are positive; best cell k2, N = 8 (+47.0 pp, 86.5 % success). k0 peaks at N = 4
(+45.5) and drops 30 pp by N = 64, while the best step moves k1 -> k2 -> k3.

**Table 3.3 - Select with the MC critic, β = 1 (bold = best step per N)**
Source: as Table 3.2 (β = 1 runs with `--no_base`, paired with the same base 39.5 %).

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) | N = 64 Gain (pp) |
|---|---|---|---|---|---|---|
| k0 | +32.0 ± 3.9 | **+46.0** ± 4.0 | +35.5 ± 4.2 | +35.0 ± 4.1 | +27.5 ± 4.6 | +12.5 ± 4.9 |
| k1 | **+36.5** ± 4.0 | +45.5 ± 4.1 | +44.5 ± 4.1 | +42.5 ± 4.2 | +37.0 ± 4.5 | +36.5 ± 4.5 |
| k2 | +36.0 ± 3.8 | +42.0 ± 4.0 | **+49.0** ± 3.9 | **+46.5** ± 4.3 | **+43.5** ± 4.4 | +37.5 ± 4.6 |
| k3 | +26.0 ± 4.1 | +39.5 ± 4.2 | +41.5 ± 4.3 | +42.0 ± 4.4 | +40.0 ± 4.4 | **+40.0** ± 4.6 |
| k4 | +21.0 ± 4.2 | +27.0 ± 4.5 | +29.5 ± 4.2 | +32.5 ± 4.5 | +28.0 ± 4.3 | +35.5 ± 4.3 |
| k5 | +18.0 ± 3.9 | +19.5 ± 4.5 | +24.5 ± 4.2 | +25.0 ± 4.6 | +27.5 ± 4.5 | +29.0 ± 4.5 |
| k6 | +13.0 ± 3.7 | +15.5 ± 4.5 | +22.5 ± 4.1 | +22.5 ± 4.4 | +20.5 ± 4.3 | +24.0 ± 4.3 |
| k7 | +4.0 ± 3.2 | +8.5 ± 3.8 | +9.5 ± 4.0 | +10.0 ± 3.9 | +14.0 ± 4.1 | +13.5 ± 3.9 |

How to read: the uncertainty penalty does not help on can: k0 at N = 64 is +12.5 (β = 1) vs +15.5 (β = 0); best cell
+49.0 vs +47.0, within noise.

**Table 3.4 - Regret vs the best step at the same N (derived; lower is better; bold = lowest of the three rows of the same energy, per column)**
Source: derived from Tables 3.1 and 3.2 (best gain in the column minus the row's gain). The mean column matches the
regret figure `michael_regret_three_steps.png`.

| Energy, step | N = 2 Regret (pp) | N = 4 Regret (pp) | N = 8 Regret (pp) | N = 16 Regret (pp) | N = 32 Regret (pp) | N = 64 Regret (pp) | Mean Regret (pp) |
|---|---|---|---|---|---|---|---|
| Attractor, k0 | **0.0** | 6.0 | 26.0 | 57.0 | 64.5 | – | 30.7 |
| Attractor, k2 | 5.5 | **0.5** | **0.0** | **3.0** | **0.5** | – | **1.9** |
| Attractor, k7 | 25.0 | 20.0 | 13.5 | 12.0 | 5.0 | – | 15.1 |
| MC critic β = 0, k0 | 5.5 | 1.0 | 5.0 | 11.0 | 18.5 | 24.0 | 10.8 |
| MC critic β = 0, k2 | **4.0** | **0.0** | **0.0** | **0.0** | **5.0** | **4.5** | **2.3** |
| MC critic β = 0, k7 | 37.0 | 33.5 | 29.0 | 29.0 | 21.0 | 25.0 | 29.1 |

How to read: one fixed middle step (k2) loses at most 5.5 pp at any N; plain best-of-N (k0) loses up to 64.5 pp
(attractor) and 24.0 pp (critic) as N grows.

**Table 3.5 - Critic data scaling: select gain with a critic fit on the first M base episodes (bold = best per row)**
Source: exp28 note section 'exp28b / exp28c' (job 66961990; scaling-critic val AUC line) and `figures/exp28/summary.txt` blocks 'critic M100 / M300 / M1000'; critics refit on M episodes; 200 eps per cell, paired with base 39.5 %, β = 0;
se 4.0 - 4.8 pp. M = 4,000 = the full critic of Table 3.2.

| M episodes | Critic val AUC | k0 N = 4 Gain (pp) | k2 N = 4 Gain (pp) | k4 N = 4 Gain (pp) | k0 N = 16 Gain (pp) | k2 N = 16 Gain (pp) | k4 N = 16 Gain (pp) |
|---|---|---|---|---|---|---|---|
| 100 | .75 | +5.5 | **+13.0** | −1.5 | −24.5 | −3.5 | −14.5 |
| 300 | .92 | +5.5 | **+17.5** | −2.0 | −15.0 | −2.5 | −10.0 |
| 1,000 | .93 | +25.5 | **+29.5** | +15.0 | +16.5 | +29.0 | +13.0 |
| 4,000 | .897 | +45.5 | **+46.5** | +29.5 | +34.0 | +45.0 | +37.5 |

How to read: gain grows with data all the way to 4,000 episodes (+13.0 -> +46.5 pp); the best step stays k2 at every
M. "val BCE above the constant predictor at M <= 300: overfit".

**Table 3.6 - Fresh-seed replicate of the critic select (bold = best replicated cell)**
Source: exp28 note section 'exp28e replicate result' (job 12284); 400 eps, reset seeds 5000 + e, x_T seed 7, β = 0, same critics; replicate base 52.2 %
(original 39.5 % on 200 eps); se ~ 3 pp.

| Cell | Original Gain (pp) | Replicate Gain (pp) |
|---|---|---|
| k0, N = 4 | +45.5 | **+39.3** |
| k2, N = 4 | +46.5 | +37.5 |
| k3, N = 4 | +41.0 | +29.6 |
| k0, N = 64 | +15.5 | +3.0 |
| k2, N = 64 | +35.0 | +24.3 |
| k3, N = 64 | +39.5 | +26.0 |

How to read: every cell replicates lower (winner's curse on the grid, higher base); quote "can ~ +.38 at their best
steps (replicate)". The k0 collapse at N = 64 replicates (+39.3 -> +3.0).

Preregistered exp28 checks on can (exp28 note 'Results' prediction checks; 'exp28d results' checks (1) - (2)): P3 (critic within 10 pp of the attractor) CONFIRMED (+47 vs +36); P4 N x k law
CONFIRMED; exp28d (1) k0 >= 10 pp below peak at N = 64 CONFIRMED (−30 pp); (2) best k at N = 64 (k3) >= at N = 16 (k2)
CONFIRMED. Falsified checks are listed under "Did not hold".

## 4. Hybrids and controls

**Table 4.1 - Base re-check and re-noising without RL (bold = highest)**
Source: exp_2 section 'Base success re-check', table (job 57750992); 3 seeds x 500 eps = 1,500 eps per row, K = 8, deterministic DDIM;
binomial SE.

| Condition (frozen policy, no RL) | Success (%) | SE (pp) | Per seed (%) |
|---|---|---|---|
| Base, fresh x_T ~ N(0, I) each chunk | 42.1 | 1.3 | 42.8 / 40.8 / 42.8 |
| w = 0 at k1 (re-noise with zero noise) | **82.6** | 1.0 | 82.4 / 82.0 / 83.4 |
| x_T = tanh(N(0, I)) at k0 (bounded noise) | 70.5 | 1.2 | 68.2 / 71.4 / 71.8 |
| Upstream DSRL init, stochastic eval | 53.3 | between-seed 11.4 | 72.6 / 54.2 / 33.2 |

How to read: "The w=0, k=1 gain is real (+0.40, more than 30 SE) and needs no RL ... RL gains at k>=1 should be
compared against 0.83, not 0.42."

**Table 4.2 - No-RL re-noise at step k, zero vs Gaussian noise (bold = best per row)**
Source: exp_2 section 'No-RL per-k reference' (job 57609034) / Charles `norl_per_k.json`; frozen base restarted at step k from its clean-action estimate;
200 eps per cell, deterministic DDIM, SE ~ 1.6 - 3.5 pp. Base 42.1 % (1,500 eps).

| Noise at step k | k0 (%) | k1 (%) | k2 (%) | k3 (%) | k4 (%) | k5 (%) | k6 (%) | k7 (%) |
|---|---|---|---|---|---|---|---|---|
| w = 0 | 5.5 | **81.5** | 76.0 | 73.5 | 61.5 | 61.5 | 54.5 | 53.0 |
| w ~ N(0, I) | 48.5 | **66.5** | 63.5 | 52.5 | 52.5 | 51.0 | 51.0 | 45.5 |

How to read: the sampler re-noises the posterior mean x0_hat ("mode-seeking ... not DDPM resampling"), so any re-noise
at k >= 1 lifts can from 42 % to 46 - 82 % before any learning. At k0, Gaussian noise is the base policy (48.5 %).

**Table 4.3 - exp29 decomposition: select gain = re-noise only + selection (bold = best per column)**
Source: exp29 note sections 'Interim result' and 'Final' (job 280269), `figures/exp29/summary.txt`; 200 eps per cell, paired with base 39.5 %; re-noise only r_k =
always execute candidate 1 of b_k:N (no energy); selection gain = MC-critic select (β = 0, Table 3.2) − r_k; ± se. Re-noise-only success: exp29 'Interim result' table (r0 - r4, r7); k5 and k6 derived as base 39.5 + re-noise gain.

| k | Re-noise-only Success (%) | Re-noise Gain (pp) | Selection N = 2 (pp) | Selection N = 4 (pp) | Selection N = 8 (pp) | Selection N = 16 (pp) | Selection N = 32 (pp) | Selection N = 64 (pp) |
|---|---|---|---|---|---|---|---|---|
| k0 | 45.0 | +5.5 ± 4.8 | **+32.0** ± 4.1 | **+40.0** ± 4.1 | **+36.5** ± 4.3 | **+28.5** ± 4.5 | +19.0 ± 5.0 | +10.0 ± 4.8 |
| k1 | **65.0** | **+25.5** ± 4.5 | +17.5 ± 3.9 | +20.5 ± 4.0 | +19.0 ± 4.3 | +19.0 ± 4.1 | +10.0 ± 4.7 | +4.0 ± 4.5 |
| k2 | **65.0** | **+25.5** ± 4.2 | +13.5 ± 3.9 | +21.0 ± 3.9 | +21.5 ± 4.2 | +19.5 ± 4.0 | +12.5 ± 4.5 | +9.5 ± 4.6 |
| k3 | 56.5 | +17.0 ± 4.3 | +13.5 ± 4.2 | +24.0 ± 4.4 | +25.0 ± 4.4 | +25.0 ± 4.2 | **+26.0** ± 4.3 | **+22.5** ± 4.5 |
| k4 | 50.0 | +10.5 ± 4.3 | +14.0 ± 4.1 | +19.0 ± 4.7 | +25.5 ± 4.3 | +27.0 ± 4.6 | +19.0 ± 4.6 | +21.5 ± 4.7 |
| k5 | 48.5 (derived) | +9.0 ± 4.0 | +10.5 ± 4.2 | +15.0 ± 4.2 | +22.0 ± 4.6 | +21.0 ± 4.2 | +11.0 ± 5.0 | +18.0 ± 4.6 |
| k6 | 45.5 (derived) | +6.0 ± 3.8 | +11.0 ± 4.1 | +18.0 ± 4.0 | +21.0 ± 4.6 | +16.5 ± 4.3 | +17.0 ± 4.3 | +14.5 ± 4.5 |
| k7 | 47.0 | +7.5 ± 3.5 | −1.5 ± 3.5 | +5.5 ± 3.6 | +10.5 ± 3.9 | +8.5 ± 4.1 | +14.5 ± 4.0 | +7.0 ± 4.5 |

How to read: "On can, about half of the best select gain is re-noising alone (+.255 of +.470)". This replicates
Charles's Gaussian re-noise at k1 (+24 pp in Table 4.2). exp29 does not test RL: it "still needs the
temperature-matched DSRL control".

**Table 4.4 - RL baselines that do not steer one denoising step (bold = best)**
Source: `can_results.json` (L3), `fig5_summary.json` (LE, GPU-h), exp_2 / exp_3 (β = 0.1 L3 and CEM: exp_2 Progress Log 2026-11-04 09:10 and 2026-11-03 19:30); 1M env steps, deterministic eval,
200 eps per eval. CEM: one fixed x_T at k0 (pop 16, 8 eps per candidate, 15 iterations, 576k search env steps), final
eval 200 eps; base at that time 37.5 %.

| Method | Seeds | Success L3 per seed (%) | Mean L3 (%) | Success LE per seed (%) | GPU-h per run |
|---|---|---|---|---|---|
| Residual SAC on actions, β = 0.3 | 3 | 53.0, 55.8, 45.7 | **51.5** | 52.5, 59.5, 52.5 | 1.467, 1.444, 1.443 |
| Residual SAC on actions, β = 0.1 | 1 | 48.7 | 48.7 | – | – |
| Constant-noise CEM (one fixed x_T) | 1 | 9 (one eval at 576k) | 9 | 9 | 0.052 |

How to read: action-space residual RL stays near base (+9 pp), far below DSRL at any k (77 - 96 %). The note on CEM:
"Treat the CEM result as 'how good can a single fixed noise get', not as a tuned replication."

**Table 4.5 - DPPO weight fine-tuning of one block of denoising steps (reference, not steering)**
Source: exp15 §6 (official DPPO @ cc7234a with an offset patch; equal 10-step blocks of DDPM steps, t = 0 = cleanest);
final success, one seed. The note does not state the episode count or how three 10-step blocks sit on can's 20 DDPM
steps.

| Fine-tuned block | Success (%) |
|---|---|
| Late (cleanest steps) | **98 - 100** |
| Middle | 95 - 97 |
| Early (noisiest steps) | 82 - 91 |

How to read: for weight fine-tuning the preference flips: "The late block is best on every task and the blocks
containing the window are worst."

**Select on top of a trained DSRL actor (prelim.).** exp_2 smoke (srun 57598652 / 57599513), checkpoint
`k4_actor_noise_critic_s1`: best-of-N N = 1 72.5 %, N = 8 70.0 % over 40 eps. Not run at scale (exp_2 Progress Log 2026-11-03 19:00).

## 5. Diagnostics

**Table 5.1 - Authority: how far a noise injected at step k moves the action (bold = largest)**
Source: exp_1 Results 'Authority' / `fig3a_authority.json`; no training; 500 dataset states x 64 noise draws w ~ N(0, I) unclipped, x_T
fixed; mean per-dim action std over w and mean ‖a − a_base‖.

| Measure | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| Action std over w | **0.131** | 0.096 | 0.090 | 0.080 | 0.071 | 0.061 | 0.051 | 0.036 |
| ‖a − a_base‖ | **1.225** | 0.984 | 0.879 | 0.766 | 0.667 | 0.554 | 0.439 | 0.276 |

How to read: authority falls monotonically with k; k7 keeps 27 % of k0's action std (derived).

**Table 5.2 - Authority under a wider noise bound (bold = at or above k0 at c = 1)**
Source: exp_4 'Hypothesis' table / `bound_sweep.json`; w clipped to [−1, 1] then scaled by c; mean per-dim action std; reference k0 at
c = 1 = 0.0837.

| Bound c | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| 1.0 | **0.084** | 0.062 | 0.057 | 0.050 | 0.045 | 0.039 | 0.034 | 0.025 |
| 1.5 | **0.141** | **0.103** | **0.096** | **0.085** | 0.075 | 0.065 | 0.055 | 0.039 |
| 2.0 | **0.232** | **0.168** | **0.157** | **0.141** | **0.123** | **0.102** | 0.081 | 0.053 |
| 3.0 | **0.463** | **0.381** | **0.361** | **0.332** | **0.287** | **0.223** | **0.154** | 0.083 |

How to read: at c = 3 every step except k7 exceeds k0's original authority; k7 comes closest (exp_4 'Hypothesis': "spread 0.083 ≈ 0.084").
Untrained actor at wider bounds (step-0 stochastic eval, 200 eps; exp_4 Progress Log 2026-11-04 11:45), c = 1.5 / 2 / 3: k0 56.5 / 28 / 0.5 %, k4 57.5 /
45.5 / 15.5 %, k6 44.5 / 52.5 / 38.5 %, k7 46.5 / 43.5 / 33 %. Prediction (exp_4 'Hypothesis') "k7 at c=3 should reach ≈ .90+": observed 85.2 % (Table 1.3).

**Table 5.3 - Steps chosen by adaptive k (bold = most used)**
Source: `fig6_k_usage.json` (a); sampled k in the stochastic eval dumps, mean over 4 adaptive runs (ρ = 0.5 x 3 seeds
and ρ = 0.25).

| When | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| Step 0 (untrained) | 0.121 | 0.118 | 0.131 | **0.141** | 0.133 | 0.120 | 0.119 | 0.119 |
| 1M env steps | 0.158 | **0.230** | 0.146 | 0.166 | 0.081 | 0.086 | 0.059 | 0.075 |

How to read: the agent learns to prefer early steps, k1 most; at the final det eval k1 takes 81 % of chunks in the first
tenth of the episode, then 6 - 46 %. k-policy entropy (ρ = 0.5, seeds 1 - 3) falls 2.02 - 2.03 -> 1.27 / 1.27 / 1.32 (log 8 = 2.08; `app_k_entropy.json`, metric `pi_k_entropy`, env steps 0 and 1M). Shares by time tenth: `fig6_k_usage.json` (b).

**Table 5.4 - Step estimators for the attractor select, transferred to can (bold = matches the true best step)**
Source: exp23 note, section 'exp23b' Results (job 66588156); 9,981 attractor-active states from exp23's base episodes; calibration on can N = 4
(D* = 0.432 env units); Avoid r* = 0.656 (m1 gap 5, N = 4); entries = chosen step (its gain, pp).

| N | True best k (Gain pp) | push-cal | avoid-D* (no can rollouts) | push-free | fixed-cal k1 | k0 always | max-gain |
|---|---|---|---|---|---|---|---|
| 2 | k0 (+34) | **k0 (+34)** | **k0 (+34)** | **k0 (+34)** | k1 (+32) | **k0 (+34)** | k1 (+32) |
| 4 | k1 (+36) | (cal) | **k1 (+36)** | k2 (+35) | (cal) | k0 (+30) | **k1 (+36)** |
| 8 | k2 (+35) | **k2 (+35)** | **k2 (+35)** | k3 (+27) | k1 (+34) | k0 (+9) | k0 (+9) |
| 16 | k3 (+35) | **k3 (+35)** | **k3 (+35)** | k4 (+27) | k1 (+29) | k0 (−22) | k0 (−22) |
| 32 | k5 (+30) | k3 (+29) | k3 (+29) | k4 (+28) | k1 (+14) | k0 (−34) | k0 (−34) |

How to read: mean regret push-cal 0.3 pp, avoid-D* 0.2 pp, push-free 3.9, fixed-cal 6, k0 31, max-gain 30 pp. Caveat
(note): "near the optimum, the can gain curve is flat. For N 4-16, k1-k3 lie within ~.02 (se ~.045)".

**Other diagnostics**
- Window rule (exp15 'Results' §1 table): rule k* = 1 for can; matches DSRL's best step k1.
- exp20 gate (exp20 note, section 'Gate'): realized / nominal end-effector displacement .259; direction cosine .88 - .93 (all four robomimic tasks);
  energy ratio E/E0 at λ 10 (4 states, pooled over tasks): last step .986 - .990, every step .941 - .979, first step
  1.000.
- MC critic (exp28 'Runs', job 66933216): val AUC .897, BCE .442 vs constant .629.
- Stability (`app_stability.json`, last eval > 20 % below peak): no can run collapsed.
- Base-eval variation, all on the same checkpoint: 37.5 % (200 eps, exp_1), 42.1 % (1,500, exp_2), 48.5 % (200,
  Gaussian at k0), 39.0 % (300, exp20, derived), 39.5 % (200, exp23 / 28 / 29), 44.9 % (4,000, exp28 data), 52.2 %
  (400, exp28e); sources in the model card rows. Each gain in this tab uses its own protocol's base; never average these.
- Eval seeding (exp_2): `eval_env.seed()` has no effect on initial states in Charles's RL evals; "estimates are
  unbiased, but evals cannot be reproduced".
- Compute: DSRL 1M env steps 1.77 - 1.79 GPU-h fixed k, 2.50 - 2.65 adaptive, 2.48 - 2.52 random k (`fig5_summary.json`);
  pilot 45 env steps/s per run, 15.7 ms per gradient step on H100 (exp_0 'Single run' table: 45.2 env steps/s, 15.7 ms). Select: critic data 62 min (30 CPUs), grid 0.9 h (exp28 'Runs');
  exp29 1 h (can + square, 28 CPUs; exp29 'Runs'); exp23b 17 min (can + square, 20 CPUs; exp23b 'Plan / method').

## 6. Figures and videos

| File | Shows for can |
|---|---|
| 1_control/charles_authority_vs_k.png | Authority vs k/(K−1), can among the tasks (Table 5.1) |
| 2_rl/charles_k_sweep.png | DSRL final success vs k, can panel (single last eval, 1 seed; Table 1.1 LE column) |
| 4_best_of_n/michael_gain_vs_N_three_steps.png | Panel "robomimic can (mid k2, last k7)": MC critic gain vs N for k0, k2, k7 (Table 3.2) |
| 4_best_of_n/michael_regret_three_steps.png | Row "robomimic can": mean regret k0 ~.11, k2 ~.02, k7 ~.29 (Table 3.4) |
| 4_best_of_n/michael_robomimic_all_steps.png | Middle column: can, attractor (top) vs MC critic (bottom), all steps (Tables 3.1, 3.2) |
| 7_renoise_confound/charles_no_rl_renoise.png | Panel a: can, w = 0 vs Gaussian re-noise per k, no RL (Table 4.2) |
| 7_renoise_confound/michael_renoise_vs_select.png | exp29: re-noise only vs critic selection, can included (Table 4.3) |
| appendix/charles_learning_curves_all_methods.png | Learning curves for every method, can included |
| appendix/charles_compute_summary.png | Final success, AUC and GPU-hours per method, can included |

Videos: none. Charles's robomimic rollout videos (base / DSRL / fixed k / adaptive) are not in the asset folder (his
repo's `.gitignore` excludes `report/assets/videos/`).

## Did not hold (for the Did-not-hold tab)

- **Old DSRL code at k0 (x_T in every network input):** 18.0 ± 0.8 % stochastic, 14.4 ± 0.5 % deterministic vs
  upstream 49.3 %. Why: "Every run of the old Step 1 code (x_T everywhere) is invalid for comparing k values". Source:
  exp_1 §Verdict, §Task A (k0(old) per-eval columns are invalidated too).
- **Old code at k4 ("all" inputs arm):** 27.2 % stochastic (72k - 192k mean) vs 55.1 % for the fixed input layout.
  Why: same old input layout (x_T in Q(s,a)); exp_1 Analysis: "Q(s,a) should never see x_T". Source: exp_1 §Fixed k=4.
- **Smoke tests at 50k env steps:** adaptive 67.5 % -> 11 - 17 %, k4 62 % -> 18 - 22 %. Why: smoke runs, superseded by
  the 1M Wave 0 finals (Table 1.1, 1.2). Source: exp_1 §Smoke tests.
- **Base 37.5 % ± 3.4 (200 eps):** superseded by 42.1 % ± 1.3 on 1,500 eps ("The true base success is 0.42 ±
  0.013"). Source: exp_1 Task B, exp_2 re-check.
- **Constant-noise diagnostic, one 20-episode batch:** fresh x_T 70 %, w = 0 10 %, four constant w 0 / 0 / 0 / 5 %.
  Why: "most likely an unlucky small sample" (14/20 at a true rate 0.42 has p ≈ 0.01). Source: exp_2 job 57599276.
- **Deterministic step-0 eval of the untrained k0 actor = 0.00 % (stochastic 70 %):** "Flagged, not investigated" in
  exp_2. It measures w = 0 at k0 (5.5 % in Table 4.2), not the base ("Upstream's 7/10 does not measure the base
  policy"). Source: exp_2 log, exp_1 debug job 57485874.
- **Paired "same episode seeds" comparisons in Charles's evals (base_eval_wk, CEM, spot check):** not paired, because
  `eval_env.seed()` has no effect; the success estimates themselves stand. Source: exp_2 eval-protocol bug (not fixed).
- **Prediction (exp_4 'Hypothesis') "If authority is the whole story, k7 at c=3 should reach ≈ .90+":** observed 85.2 %. Source: exp_4.
- **exp20 guidance smoke:** base 42 %, k7 67 % (n = 12). Why: smoke only; the 300-episode sweep gives k7 52.3 % at the
  same target vs base 39.0 % (derived, Table 2.2). Source: exp20 gate.
- **exp23's label "single step +.14 (k7 @ .15)":** the raw exp20 rows give k7 at target .15 +13.3 pp and k0 at target
  .4 +14.0 pp; which cell the +.14 is could not be confirmed. Source: exp23 Results vs exp20 `episodes.csv` (derived).
- **exp28 partial reads ("b2:8 .865 (+.47)", "can .850 at N4 -> .735 at N16"):** preliminary, superseded by the final
  grid (consistent with it). Source: exp28 partial read.
- **Original critic-select gains as point estimates:** every replicated cell is 5 - 16 pp lower (k2 N4 +46.5 -> +37.5;
  k3 N64 +39.5 -> +26.0); check (1) "every replicated gain within ~.10" 6/12 FALSIFIED (can + square). Why (exp28e, paraphrased): the original cells were maxima of a 48-cell grid at se .04 (winner's curse) and the replicate base is higher (.52). Source: exp28 note 'exp28e replicate result'.
- **β = 1 keeps k0 higher at N = 64:** −3 pp (12.5 vs 15.5), FALSIFIED; P5 (β = 1 raises k0 at N = 16) +1.0 pp,
  "within noise", "Not informative at N ≤ 16". Source: exp28 / exp28d.
- **Data-scaling predictions:** "M = 1,000 within .05 of M = 4,000" FALSIFIED (−17 pp); "M = 100 keeps >= half the gain
  at N = 4" FALSIFIED (13.0 vs 46.5). Source: exp28c.
- **exp29 check 3 (selection gain at a later step beats k0 at N = 16):** FAILS on can, k4 +27.0 vs k0 +28.5 pp,
  within noise. Source: exp29.
- **Charles's pending ablations ("noise trust region on/off", "best-of-N at eval"):** listed as `pending` in `fig7_ablations.json`, never
  reported; only ρ = 0.25 exists (+1.2 pp vs adaptive mean). Source: `fig7_ablations.json` (`pending` list; `rows` ρ = 0.25 delta +0.0117).
- **Fourth can residual-SAC run in `app_stability.json`** (two runs labelled seed 1, peak / final 54 / 46.5 % and 59 /
  52.5 %): probably the β = 0.1 run; ambiguous, unresolved. Source: `app_stability.json` (two can `residual_sac` rows with run "seed1").
