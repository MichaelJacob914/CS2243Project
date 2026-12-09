# DPPO diffusion MLP (`square_pre_diffusion_mlp_ta4_td100`) on robomimic square

**Model card**

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO robomimic pretrain `square_pre_diffusion_mlp_ta4_td100_ddim-100steps`, `checkpoint/state_3000.pt` (path in `adsrl_window/dsrl/cfg/robomimic/dsrl_square.yaml` and `scripts/exp15/tasks.py`) |
| Architecture | DPPO diffusion MLP, `mlp_dims` [1024, 1024, 1024], `cond_mlp_dims` [512, 64], residual style (`dsrl_square.yaml`); trained with 100 DDPM denoising steps (td100) |
| Inputs | Low-dim robot and object state, obs_dim 23, one observation step (`dsrl_square.yaml`) |
| Action dim and chunk | 7-d action, chunk of 4 (ta4); the steered noise x_T is 4 x 7 = 28-d |
| K | 8 deterministic DDIM steps over the 100 DDPM steps; k0 (initial noise) .. k7 (last step) |
| Task | One robot arm picks up a square nut and inserts it onto the square peg (robomimic square); success is decided late, at insertion |
| Success definition and horizon | Success = first reward > 0 (Michael's protocols: first reward > 0, episode stops, exp20 note 'UNSTATED CHOICES'; Charles's evals: any chunk with reward > -1, exp_2 'Base success re-check'); at most 400 env steps per episode (`max_episode_steps` 400 in `dsrl_square.yaml`) |
| Base success, RL protocol (Charles) | **50.5 % ± 3.5** (200 eps; exp_1 Task B, `fig_base_success.json`). The no-RL Gaussian-noise row at k0 is the base itself: 52.5 % (200 eps, `norl_per_k.json`) |
| Base success, guidance protocol (Michael, exp20) | 52.7 % (300 eps, reset seeds 1000 + e; derived from raw episodes (no note reports them): 158 / 300 successes in the base rows of exp20 `episodes.csv`, recounted with awk 2026-12-09) |
| Base success, best-of-N protocol (Michael, exp23 / exp28 / exp29) | 46.5 % (200 eps, reset seed 1000 + e, x_T seed (0, e, c)); exp28 and exp29 base reruns agree per episode 1.000 (`figures/exp28/summary.txt`, `figures/exp29/summary.txt`) |
| Base success, other Michael protocols | 49.1 % (4,000 eps, reset seeds 100000 + e; exp28 critic training data). 51.7 % (400 eps, reset 5000 + e, x_T seed 7; exp28e fresh-seed replicate; exp28 note sections 'Runs' (66933216 COMPLETED line) and 'exp28e replicate result'). 40 % (exp15 'Results' §6, DPPO weight fine-tuning; protocol not stated) |
| Who ran the experiments | Charles: exp_0 - exp_14 and his report (DSRL per k, adaptive k, random k, residual SAC, no-RL zero / Gaussian re-noise per k, authority). Michael: exp_15 - exp_29 (window rule and DPPO weight fine-tuning blocks exp15, gradient guidance exp20, best-of-N with attractor exp23 and MC critic exp28 incl. data scaling and replicate, step estimator exp23b, re-noise control exp29) |

## Headline results

- **RL on the noise saturates square at every step except the last.** Mean of last 3 evals: k0 - k5 94.5 - 96.5 %, k6
  92.5 %, k7 81.2 % (base 50.5 %). Adaptive k 95.6 % and uniform-random k 95.5 % (3 seeds) tie the fixed steps
  (Tables 1.1, 1.2).
- **With the OmniGuide attraction energy, test-time steering hurts.** Attractor select is >= 0 in only 1 of 29
  k < 7 cells (k3, N = 2: +0.5 pp; worst cell N = 16, k1: −30.0 pp); gradient guidance on all steps −11.7 / −31.3 pp. "The attractor energy is wrong
  for square's insertion phase" (Tables 2.2, 3.1).
- **An MC success critic of the frozen policy turns select positive everywhere: best +40.5 pp (k4, N = 64), 42 / 42
  k < 7 cells positive.** Fresh-seed replicate: best +30.8 pp (k3, N = 4) (Tables 3.2, 3.6).
- **On square the select gain is selection, not re-noising.** Re-noise alone adds at most +11.5 pp at any k; the best
  cell k4, N = 64 is +40.5 = re-noise +5.0 + selection +35.5 pp (Table 4.2).
- **A fixed middle step beats plain best-of-N at every N.** Mean regret over N: k4 1.8 pp, k0 13.0 pp, k7 21.9 pp
  (derived); k0 at N = 64 falls to +19.5 pp (replicate +3.3) (Tables 3.4, 3.6).
- **Action-space residual SAC collapses:** final 0.5 - 3.0 % in all 3 seeds (Table 4.3).

## 1. RL on the noise (DSRL)

**Table 1.1 - DSRL at a fixed step k (bold = best per column; the ‖a − a_base‖ column is not ranked)**
Source: exp_3 Wave 1 progress log 2026-11-05 16:45 (L3), Charles `fig2_sweep.json` (LE, steps to 80 % of best),
`app_perk_curves.json` (last 3 evals at 1.888M / 1.952M / 2M), `fig3bc_distance.json`; seed 1, 2M env steps,
deterministic eval, 200 eps per eval (L3 = mean of last 3 = 600 eps; LE = single last eval). Charles has no L3 JSON
for square; his derived L3 equals exp_3's values.

| k | Success L3 (%) | Success LE (%) | Last 3 evals (%) | Gain L3 vs base 50.5 (pp) | Steps to 80 % of best (env steps) | Mean ‖a − a_base‖ at final eval |
|---|---|---|---|---|---|---|
| k0 (DSRL) | 94.8 | 96.5 | 94, 94, 96.5 | +44.3 | 544,016 | 0.546 |
| k1 | **96.5** | **98** | 95.5, 96, 98 | **+46.0** | 416,016 | 0.501 |
| k2 | 94.5 | 95 | 94.5, 94, 95 | +44.0 | 416,016 | 0.496 |
| k3 | 95.8 | 95 | 96.5, 96, 95 | +45.3 | 544,016 | 0.481 |
| k4 | 96.0 | 95.5 | 97, 95.5, 95.5 | +45.5 | 352,016 | 0.449 |
| k5 | 95.3 | 95 | 95, 96, 95 | +44.8 | **288,016** | 0.422 |
| k6 | 92.5 | 93.5 | 90, 94, 93.5 | +42.0 | 480,016 | 0.348 |
| k7 | 81.2 | 78 | 80.5, 85, 78 | +30.7 | 416,016 | 0.099 |

How to read: k0 - k5 sit within 2 pp of each other (94.5 - 96.5 %); only k7 drops (81.2 %), where the action barely
moves (‖a − a_base‖ 0.099). Gain column derived here (L3 − 50.5).

**Table 1.2 - Adaptive k and uniform-random k vs fixed k (bold = best mean L3 and best LE mean)**
Source: exp_3 (per-seed L3; means derived here), `fig5_summary.json` (LE, AUC, GPU-h), `fig4_curves.json` (LE mean ±
SE), `app_ep_len.json`; 2M env steps, deterministic eval, 200 eps per eval. Charles's HTML status box ("adaptive 0.96,
random k 0.96") matches the derived L3 means.

| Method | Seeds | Success L3 per seed (%) | Mean L3 (%) | Success LE per seed (%) | LE mean ± SE (%) | Normalized AUC per seed | GPU-h per run | Episode length when successful |
|---|---|---|---|---|---|---|---|---|
| Fixed k0 (DSRL) | 1 | 94.8 | 94.8 | 96.5 | – | 0.828 | 3.797 | 100.6 |
| Fixed k1 (oracle pick) | 1 | 96.5 | **96.5** | 98 | – | 0.849 | 3.884 | 102.5 |
| Adaptive k, ρ = 0.5 | 3 | 93.7, 95.5, 97.5 | 95.6 | 97, 98, 97 | **97.3** ± 0.3 | 0.836, 0.842, 0.849 | 5.645, 5.504, 5.637 | 103.0, 103.5, 99.7 |
| Uniform-random k | 3 | 94.8, 96.0, 95.8 | 95.5 | 96, 97, 98 | 97.0 ± 0.6 | 0.836, 0.845, 0.859 | 4.857, 4.778, 4.857 | 117.2, 119.6, 118.8 |

How to read: every method ends within 2 pp (L3) or 1.5 pp (LE); the task is saturated. Learning k costs about 1.5x the
GPU-hours of a fixed k (5.5 - 5.6 vs 3.8 - 3.9 GPU-h).

No noise-bound sweep and no parity check were run on square.

## 2. Guidance (gradient)

**Table 2.1 - Gradient guidance as reported in the notes**
Source: exp23 Results (2026-12-06), computed by `scripts/exp23/summary.py` from exp20 data; exp20 sweep (job 65938815),
300 eps per condition, deterministic DDIM, attractor energy on the SquareNut position. The exp20 note has no results
section; exp23 quotes only the all-steps rows.

| Setting | Gain vs base (pp) |
|---|---|
| All 8 steps, two strengths | −12 / −31 |

How to read: guidance with the attractor lowers square success; "exp20 gradient also hurts". The two values are the
targets .15 and .4 (matched in Table 2.2).

**Table 2.2 - Per-step gradient guidance, all settings (derived; bold = best per column)**
Source: derived from raw episodes (no note reports them): awk count of `success` in `/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/square/episodes.csv` (exp20,
job 65938815; 300 eps per cell, reset seeds 1000 + e, x_T seeded by (0, e, chunk); base 52.7 % on the same 300 eps).
Recounted with awk 2026-12-09 (verification): the base and all 26 cells match; each condition's λ is mapped to its target through `exp20/square/calib.json`. Strength: calibrated λ per (setting, target), target = first-chunk mean action change
.15 or .4 env units (realized / nominal .244, exp20 gate); the .05 target has no rows in the file. Gain = success −
52.7 (computed from unrounded rates).

| Guided steps | Target .15: Success (%) | Gain (pp) | Target .4: Success (%) | Gain (pp) |
|---|---|---|---|---|
| k0 | 46.3 | −6.3 | 36.7 | −16.0 |
| k1 | **55.3** | **+2.7** | **43.0** | **−9.7** |
| k2 | 52.7 | 0.0 | 37.7 | −15.0 |
| k3 | 49.3 | −3.3 | 36.7 | −16.0 |
| k4 | 44.7 | −8.0 | 32.3 | −20.3 |
| k5 | 42.7 | −10.0 | 28.3 | −24.3 |
| k6 | 35.3 | −17.3 | 21.0 | −31.7 |
| k7 | 37.3 | −15.3 | 15.0 | −37.7 |
| k6-7 | 34.7 | −18.0 | 18.3 | −34.3 |
| k5-7 | 37.7 | −15.0 | 19.3 | −33.3 |
| k4-7 | 39.7 | −13.0 | 20.7 | −32.0 |
| k0-3 | 47.3 | −5.3 | 37.3 | −15.3 |
| all (k0-7) | 41.0 | −11.7 | 21.3 | −31.3 |

How to read: no setting helps beyond noise (best k1 +2.7 pp at .15); late steps hurt most (k7 −37.7 pp at .4). The
all-steps rows reproduce exp23's "−.12 / −.31".

**Table 2.3 - Sampler cost per call, guided + unguided chunk (bold = cheapest guided)**
Source: exp20 note, section 'Gate', Timing lines (gate file `gate_square.json`); ms per sampler call; A100 for GPU.

| Device, batch | None (ms) | Last step guided (ms) | All steps guided (ms) |
|---|---|---|---|
| CPU, b1 | 4.4 | **6.4** | 19.6 |
| CPU, b64 | 18.4 | **25.4** | 70.0 |
| GPU, b1 | 8.6 | **13.8** | 50.3 |
| GPU, b64 | 6.2 | **8.9** | 27.2 |

How to read: one guided step costs +20 - 45 % of an unguided call (exp20, all tasks), all steps 3 - 5x.

## 3. Best-of-N (select)

Select = branch-and-select at step k: candidate 0 is the unsteered chunk; candidates 1 .. N-1 re-noise the step-k
input with fresh noise; the candidate with the lowest energy runs. At k0 this is plain best-of-N over fresh x_T.

**Table 3.1 - Select with the OmniGuide attraction energy, gain vs base (bold = best step per N)**
Source: exp23 note 'Results (2026-12-06)' (job 66320296; N = 32 at k6 / k7 only: 66586221), grid as printed in `figures/exp28/summary.txt`; 200 eps
per cell, paired with base 46.5 %; deterministic DDIM; ± se. "–" = not run.

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) |
|---|---|---|---|---|---|
| k0 | −2.5 ± 4.7 | −15.5 ± 4.4 | −23.5 ± 4.3 | −28.0 ± 4.4 | – |
| k1 | −3.0 ± 4.5 | −13.5 ± 4.5 | −22.0 ± 4.6 | −30.0 ± 4.1 | – |
| k2 | −1.5 ± 4.3 | −8.0 ± 4.7 | −19.0 ± 4.2 | −25.5 ± 4.4 | – |
| k3 | +0.5 ± 4.4 | −7.0 ± 4.7 | −19.5 ± 4.3 | −24.5 ± 4.5 | – |
| k4 | −0.5 ± 4.5 | −3.0 ± 4.5 | −19.5 ± 4.2 | −21.0 ± 4.6 | – |
| k5 | −2.0 ± 4.4 | −2.5 ± 4.6 | −15.5 ± 4.6 | −23.5 ± 4.6 | – |
| k6 | −4.5 ± 4.2 | −10.5 ± 4.3 | −11.0 ± 4.1 | −16.5 ± 4.5 | −21.0 ± 4.2 |
| k7 | **+7.5** ± 3.7 | **+3.0** ± 3.7 | **+5.0** ± 3.9 | **+4.5** ± 4.2 | **+2.0** ± 4.1 |

How to read: "select hurts at k0-k6, more with N (N16 k1 −.30); only k7 is >= 0 (+.03..+.075, n.s.)"; k < 7 cells
>= 0: 1 / 29.

**Table 3.2 - Select with the MC success critic of the frozen policy, β = 0 (bold = best step per N)**
Source: exp28 note sections 'Results' and 'exp28d results' (job 66934518; N = 32 / 64: exp28d 67022005 / 67022037), `figures/exp28/summary.txt`; 200 eps per cell,
paired with base 46.5 %; ± se. Critic: 5-MLP bootstrap ensemble fit on 4,000 base episodes (success 49.1 %, 322,910
chunks; val AUC .900; exp28 'Runs', job 66933216); energy −(mean − β·std).

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) | N = 64 Gain (pp) |
|---|---|---|---|---|---|---|
| k0 | +19.5 ± 4.4 | +32.0 ± 4.1 | +26.5 ± 4.3 | +28.5 ± 4.5 | +20.0 ± 4.9 | +19.5 ± 4.8 |
| k1 | +28.0 ± 4.1 | +35.5 ± 4.1 | +34.0 ± 4.3 | +29.5 ± 4.2 | +30.0 ± 4.3 | +26.0 ± 4.7 |
| k2 | **+29.0** ± 4.1 | +37.0 ± 4.0 | **+39.0** ± 4.2 | +32.5 ± 4.2 | +26.0 ± 4.3 | +27.5 ± 4.4 |
| k3 | +24.5 ± 4.2 | **+39.0** ± 4.1 | +37.0 ± 4.1 | **+39.5** ± 4.0 | +36.0 ± 4.4 | +34.0 ± 4.0 |
| k4 | +24.5 ± 4.2 | **+39.0** ± 4.1 | +37.5 ± 4.2 | +36.0 ± 4.1 | +36.0 ± 4.3 | **+40.5** ± 4.0 |
| k5 | +21.0 ± 4.0 | +31.0 ± 4.3 | +32.5 ± 4.2 | +38.5 ± 4.3 | **+37.0** ± 4.2 | +32.5 ± 4.2 |
| k6 | +20.5 ± 4.2 | +30.0 ± 3.9 | +28.5 ± 4.2 | +35.0 ± 3.9 | +32.5 ± 4.1 | +39.5 ± 4.2 |
| k7 | +8.5 ± 3.7 | +13.0 ± 3.7 | +14.0 ± 4.1 | +21.0 ± 4.4 | +18.0 ± 4.1 | +18.0 ± 4.3 |

How to read: all 42 k < 7 cells are positive (attractor: 1 / 29); best cell k4, N = 64 (+40.5 pp, 87.0 % success).
k0 peaks at N = 4 (+32.0) and loses 12.5 pp by N = 64; the best step is k2 - k4 up to N = 16 and k4 - k5 at N = 32 - 64.

**Table 3.3 - Select with the MC critic, β = 1 (bold = best step per N)**
Source: as Table 3.2 (β = 1 runs paired with the same base 46.5 %).

| k | N = 2 Gain (pp) | N = 4 Gain (pp) | N = 8 Gain (pp) | N = 16 Gain (pp) | N = 32 Gain (pp) | N = 64 Gain (pp) |
|---|---|---|---|---|---|---|
| k0 | +24.0 ± 4.0 | **+34.5** ± 4.0 | +31.0 ± 4.2 | +30.0 ± 4.3 | +22.0 ± 4.4 | +18.5 ± 4.9 |
| k1 | +26.0 ± 4.2 | +30.0 ± 4.1 | +31.0 ± 4.1 | +31.0 ± 4.3 | +34.0 ± 4.5 | +27.5 ± 4.7 |
| k2 | +25.0 ± 4.1 | +32.0 ± 4.4 | +34.0 ± 4.5 | +34.5 ± 4.3 | +33.0 ± 4.3 | +27.0 ± 4.5 |
| k3 | +27.0 ± 4.2 | +30.5 ± 4.2 | +31.5 ± 4.0 | **+37.5** ± 4.3 | +35.5 ± 4.2 | **+34.5** ± 4.5 |
| k4 | **+27.5** ± 4.1 | +31.5 ± 4.2 | **+35.5** ± 4.2 | +37.0 ± 4.2 | **+36.5** ± 4.4 | +32.5 ± 4.4 |
| k5 | +22.5 ± 3.8 | +34.0 ± 4.0 | **+35.5** ± 4.2 | +34.0 ± 4.1 | +34.5 ± 4.2 | +33.0 ± 4.1 |
| k6 | +15.5 ± 3.8 | +27.0 ± 3.9 | +30.5 ± 4.0 | +36.0 ± 4.3 | +33.5 ± 4.0 | +33.0 ± 4.0 |
| k7 | +5.0 ± 3.9 | +9.5 ± 4.1 | +11.5 ± 3.9 | +19.5 ± 4.2 | +21.0 ± 4.3 | +20.0 ± 4.3 |

How to read: the uncertainty penalty does not help on square: best cell +37.5 vs +40.5 (β = 0); k0 at N = 64 +18.5
vs +19.5.

**Table 3.4 - Regret vs the best step at the same N (derived; lower is better; bold = lowest of the rows of the same energy, per column)**
Source: derived from Tables 3.1 and 3.2 (best gain in the column minus the row's gain). Attractor mean over N = 2 - 16
(k0 - k4 not run at N = 32). The critic means match `michael_regret_three_steps.png`.

| Energy, step | N = 2 Regret (pp) | N = 4 Regret (pp) | N = 8 Regret (pp) | N = 16 Regret (pp) | N = 32 Regret (pp) | N = 64 Regret (pp) | Mean Regret (pp) |
|---|---|---|---|---|---|---|---|
| Attractor, k0 | 10.0 | 18.5 | 28.5 | 32.5 | – | – | 22.4 |
| Attractor, k4 | 8.0 | 6.0 | 24.5 | 25.5 | – | – | 16.0 |
| Attractor, k7 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | – | **0.0** |
| MC critic β = 0, k0 | 9.5 | 7.0 | 12.5 | 11.0 | 17.0 | 21.0 | 13.0 |
| MC critic β = 0, k4 | **4.5** | **0.0** | **1.5** | **3.5** | **1.0** | **0.0** | **1.8** |
| MC critic β = 0, k7 | 20.5 | 26.0 | 25.0 | 18.5 | 19.0 | 22.5 | 21.9 |

How to read: with the critic, one fixed middle step (k4) loses at most 4.5 pp at any N; k0 loses 7 - 21 pp and k7
18.5 - 26 pp. With the misaligned attractor the least-bad step is the last one, which has almost no authority.

**Table 3.5 - Critic data scaling: select gain with a critic fit on the first M base episodes (bold = best per row)**
Source: exp28 note section 'exp28b / exp28c' (job 66961990; scaling-critic val AUC line; the 'no clear order' quote) and `figures/exp28/summary.txt` blocks 'critic M100 / M300 / M1000'; critics refit on M episodes; 200 eps per cell, paired with base 46.5 %, β = 0;
se 4.2 - 4.9 pp. M = 4,000 = the full critic of Table 3.2.

| M episodes | Critic val AUC | k0 N = 4 Gain (pp) | k2 N = 4 Gain (pp) | k4 N = 4 Gain (pp) | k0 N = 16 Gain (pp) | k2 N = 16 Gain (pp) | k4 N = 16 Gain (pp) |
|---|---|---|---|---|---|---|---|
| 100 | .79 | −2.0 | **+7.5** | +3.0 | −10.5 | −1.0 | +2.5 |
| 300 | .86 | +11.0 | +11.5 | **+17.0** | +5.0 | +7.5 | +14.0 |
| 1,000 | .89 | +22.0 | +21.5 | +25.5 | +11.5 | +22.0 | **+26.0** |
| 4,000 | .900 | +32.0 | +37.0 | **+39.0** | +28.5 | +32.5 | +36.0 |

How to read: gain grows with data to 4,000 episodes (+7.5 -> +39.0 pp); the best step is k4 from M = 300 on. The
weaker-critic loss from N = 4 to N = 16 at k0 (−8.5 / −6.0 / −10.5 / −3.5 pp) shows "no clear order".

**Table 3.6 - Fresh-seed replicate of the critic select (bold = best replicated cell)**
Source: exp28 note section 'exp28e replicate result' (job 12284); 400 eps, reset seeds 5000 + e, x_T seed 7, β = 0, same critics; replicate base 51.7 %
(original 46.5 % on 200 eps); se ~ 3 pp.

| Cell | Original Gain (pp) | Replicate Gain (pp) |
|---|---|---|
| k0, N = 4 | +32.0 | +26.8 |
| k3, N = 4 | +39.0 | **+30.8** |
| k4, N = 4 | +39.0 | +30.3 |
| k0, N = 64 | +19.5 | +3.3 |
| k3, N = 64 | +34.0 | +25.5 |
| k4, N = 64 | +40.5 | +27.8 |

How to read: every cell replicates lower, but the best stays >= +30 pp (check (2) CONFIRMED, +30.8); quote "square ≈
+.30". The k0 collapse at N = 64 replicates (+26.8 -> +3.3).

Preregistered exp28 checks on square (exp28 note 'Results' prediction checks; 'exp28d results' checks (1) - (2)): P1 best >= +10 pp CONFIRMED (+39.5 at N <= 16; +40.5 with N = 64); P2 >= 50 % of
k < 7 cells >= 0 CONFIRMED (28 / 28; 42 / 42 incl. N = 32 / 64, both β); P4 N x k law CONFIRMED (best k N16 3 >= N2 2;
k0 N16 +28.5 < peak +32.0); exp28d (1) k0 at N = 64 12.5 pp below peak CONFIRMED; (2) best k N64 4 >= N16 3 CONFIRMED.
Falsified checks are listed under "Did not hold".

## 4. Hybrids and controls

**Table 4.1 - No-RL re-noise at step k, zero vs Gaussian noise (bold = best per row)**
Source: exp_2 section 'No-RL per-k reference' (job 57609034) / Charles `norl_per_k.json`; frozen base restarted at step k from its clean-action estimate;
200 eps per cell, deterministic DDIM, SE 2.7 - 3.5 pp. Base 50.5 % (200 eps).

| Noise at step k | k0 (%) | k1 (%) | k2 (%) | k3 (%) | k4 (%) | k5 (%) | k6 (%) | k7 (%) |
|---|---|---|---|---|---|---|---|---|
| w = 0 | 18.5 | 36.0 | 48.0 | 46.0 | **57.0** | 48.5 | 50.5 | 51.5 |
| w ~ N(0, I) | 52.5 | **64.5** | 60.0 | 56.5 | 51.5 | 55.0 | 54.5 | 52.0 |

How to read: unlike can, "square w=0 is below base for k=1-3 (0.36-0.48)"; Gaussian re-noise lifts square by at most
14 pp (k1, 64.5 %). DSRL's 92.5 - 96.5 % at k0 - k6 (Table 1.1) is therefore mostly learned.

**Table 4.2 - exp29 decomposition: select gain = re-noise only + selection (bold = best per column)**
Source: exp29 note sections 'Interim result' and 'Final' (job 280269, shared with can, 1 h), `figures/exp29/summary.txt`; 200 eps per cell, paired with base 46.5 %;
re-noise only r_k = always execute candidate 1 of b_k:N (no energy); selection gain = MC-critic select (β = 0,
Table 3.2) − r_k; ± se. Re-noise-only success: exp29 'Interim result' table (r0 - r4, r7); k5 and k6 derived as base 46.5 + re-noise gain.

| k | Re-noise-only Success (%) | Re-noise Gain (pp) | Selection N = 2 (pp) | Selection N = 4 (pp) | Selection N = 8 (pp) | Selection N = 16 (pp) | Selection N = 32 (pp) | Selection N = 64 (pp) |
|---|---|---|---|---|---|---|---|---|
| k0 | 51.0 | +4.5 ± 4.6 | +15.0 ± 4.4 | +27.5 ± 4.2 | +22.0 ± 4.5 | +24.0 ± 4.1 | +15.5 ± 4.7 | +15.0 ± 4.7 |
| k1 | 55.5 | +9.0 ± 4.3 | +19.0 ± 4.2 | +26.5 ± 4.0 | +25.0 ± 4.4 | +20.5 ± 4.3 | +21.0 ± 4.5 | +17.0 ± 4.8 |
| k2 | 56.0 | +9.5 ± 4.5 | **+19.5** ± 3.9 | +27.5 ± 3.9 | +29.5 ± 4.2 | +23.0 ± 4.3 | +16.5 ± 4.5 | +18.0 ± 4.5 |
| k3 | 56.5 | +10.0 ± 4.4 | +14.5 ± 4.2 | +29.0 ± 4.0 | +27.0 ± 4.2 | +29.5 ± 3.9 | +26.0 ± 4.1 | +24.0 ± 4.2 |
| k4 | 51.5 | +5.0 ± 4.6 | **+19.5** ± 4.2 | **+34.0** ± 4.4 | **+32.5** ± 4.1 | **+31.0** ± 4.0 | **+31.0** ± 4.3 | **+35.5** ± 4.2 |
| k5 | **58.0** (derived) | **+11.5** ± 4.4 | +9.5 ± 4.2 | +19.5 ± 4.2 | +21.0 ± 4.3 | +27.0 ± 4.1 | +25.5 ± 4.2 | +21.0 ± 4.2 |
| k6 | 50.5 (derived) | +4.0 ± 4.4 | +16.5 ± 4.2 | +26.0 ± 4.3 | +24.5 ± 4.2 | **+31.0** ± 4.0 | +28.5 ± 4.1 | **+35.5** ± 4.4 |
| k7 | 48.0 | +1.5 ± 3.8 | +7.0 ± 4.0 | +11.5 ± 4.0 | +12.5 ± 4.3 | +19.5 ± 4.2 | +16.5 ± 4.0 | +16.5 ± 4.0 |

How to read: "Square's gain is almost all selection (re-noise <= +.115 at every k)"; best cell k4, N = 64: +40.5 =
+5.0 + 35.5. Check 3 PASSES on square (exp29 'Final', check 3): k4 +31.0 vs k0 +24.0 selection gain at N = 16.

**Table 4.3 - Action-space residual SAC (not steering a denoising step)**
Source: exp_3 (L3), Charles `fig5_summary.json` (LE, AUC, GPU-h), `fig4_curves.json`, `app_stability.json`; β = 0.3,
3 seeds, 2M env steps, deterministic eval, 200 eps per eval.

| Measure | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Success LE (%) | 0.5 | 1.5 | 3.0 |
| Peak success (%) | 28.5 | 39.5 | 25.5 |
| Normalized AUC | 0.084 | 0.113 | 0.084 |
| GPU-h per run | 2.835 | 2.838 | 2.831 |

How to read: all 3 runs collapsed (LE mean 1.7 ± 0.7 %; exp_3 L3 range 0.5 - 10 %), far below the 50.5 % base.
The untrained residual actor already starts near 0 (step-0 eval <= 4.5 %, exp_3 Progress Log 2026-11-04 12:15).

**Table 4.4 - DPPO weight fine-tuning of one block of denoising steps (reference, not steering)**
Source: exp15 §6 (official DPPO @ cc7234a with an offset patch; equal 10-step blocks of the 100 DDPM steps, t = 0 =
cleanest); final success, one seed, base 40 % in this note (protocol and episode count not stated).

| Fine-tuned block | Success (%) |
|---|---|
| Late (cleanest steps) | **96 - 99** |
| Middle | 43 |
| Early (noisiest steps) | 41 |

How to read: weight fine-tuning works only in the late block; the early and middle blocks stay near that note's base
(40 %): "for weight fine-tuning the preference flips".

## 5. Diagnostics

**Table 5.1 - Authority: how far a noise injected at step k moves the action (bold = largest)**
Source: exp_1 Results 'Authority' / `fig3a_authority.json`; no training; 500 dataset states x 64 noise draws w ~ N(0, I) unclipped, x_T
fixed; mean per-dim action std over w and mean ‖a − a_base‖.

| Measure | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| Action std over w | **0.078** | 0.067 | 0.063 | 0.056 | 0.047 | 0.041 | 0.034 | 0.013 |
| ‖a − a_base‖ | **0.718** | 0.633 | 0.577 | 0.507 | 0.440 | 0.380 | 0.299 | 0.107 |

How to read: "Square's last step is nearly powerless": k7 keeps 17 % of k0's action std (derived), against 43 % at k6.

**Table 5.2 - Authority under a wider noise bound (bold = at or above k0 at c = 1)**
Source: Charles `bound_sweep.json`; no training; w clipped to [−1, 1] then scaled by c; mean per-dim action std;
reference k0 at c = 1 = 0.0523.

| Bound c | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| 1.0 | **0.052** | 0.044 | 0.040 | 0.035 | 0.030 | 0.028 | 0.023 | 0.009 |
| 1.5 | **0.084** | **0.072** | **0.067** | **0.059** | 0.050 | 0.044 | 0.036 | 0.014 |
| 2.0 | **0.125** | **0.109** | **0.105** | **0.095** | **0.079** | **0.065** | 0.052 | 0.019 |
| 3.0 | **0.257** | **0.245** | **0.245** | **0.231** | **0.199** | **0.147** | **0.098** | 0.028 |

How to read: even at c = 3, k7 reaches only 0.028 (55 % of k0 at c = 1, derived); no trained bound sweep exists for
square.

**Table 5.3 - Steps chosen by adaptive k at 2M env steps (bold = most used)**
Source: `fig6_k_usage.json` (a); sampled k in the stochastic eval dumps, mean over 3 adaptive runs (ρ = 0.5).

| When | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 |
|---|---|---|---|---|---|---|---|---|
| 2M env steps | 0.222 | **0.248** | 0.164 | 0.117 | 0.106 | 0.053 | 0.066 | 0.025 |

How to read: the agent prefers k0 - k1 and avoids k7; P(k1 | first tenth of the episode) = 0.38, 0.46 in the second
tenth, then 0.23 - 0.30 (`fig6_k_usage.json` (b)). k-policy entropy (ρ = 0.5, seeds 1 - 3) falls 2.03 - 2.04 -> 1.21 / 1.21 / 1.20 (log 8 = 2.08; `app_k_entropy.json`, metric `pi_k_entropy`, env steps 0 and 2M).

**Other diagnostics**
- Step estimators (exp23 note, section 'exp23b'): 10,898 attractor-active states; "On square, every rule fails (regret .16-.22)" because the
  attractor is misaligned. No estimator was run on the critic energy for square.
- Window rule (exp15 'Results' §1 table): rule k* = 1 for square; matches DSRL's best step k1 (but k0 - k5 are within 2 pp).
- exp20 gate (exp20 note, section 'Gate'): realized / nominal end-effector displacement .244; direction cosine .88 - .93 (all four robomimic tasks).
- MC critic (exp28 'Runs', job 66933216): val AUC .900 but BCE only .624 vs constant .671: "Square's per-chunk BCE gain is small despite the
  AUC: success is decided late (insertion)".
- Stability (`app_stability.json`): all 3 residual SAC runs collapsed; no DSRL run is flagged.
- Base-eval variation, all on the same checkpoint: 50.5 % (200 eps, exp_1), 52.5 % (200, Gaussian at k0), 52.7 %
  (300, exp20, derived), 46.5 % (200, exp23 / 28 / 29), 49.1 % (4,000, exp28 data), 51.7 % (400, exp28e), 40 % (exp15
  DPPO note); sources in the model card rows. Each gain in this tab uses its own protocol's base; never average these.
- Compute: DSRL 2M env steps 3.80 - 3.88 GPU-h fixed k, 5.50 - 5.65 adaptive, 4.78 - 4.86 random k, 2.83 - 2.84
  residual (`fig5_summary.json`); exp_3 effective rate 20.3 env steps/s (fixed k0 - k5; exp_3 Progress Log 2026-11-04 12:15), base eval 4.4 min per 200 eps (exp_1 Task B wall time). Select: critic grid 1.5 h (exp28 'exp28b / exp28c' completion line), exp29 1 h (can + square, 28 CPUs; exp29 'Runs'); sampler 15.8 ms (base) / 28 ms (N = 4)
  per batch-7 call (exp28 'Runs', smoke line).

## 6. Figures and videos

| File | Shows for square |
|---|---|
| 1_control/charles_authority_vs_k.png | Authority vs k/(K−1), square among the tasks (Table 5.1) |
| 2_rl/charles_k_sweep.png | DSRL final success vs k, square panel (single last eval, 1 seed; Table 1.1 LE column) |
| 4_best_of_n/michael_gain_vs_N_three_steps.png | Panel "robomimic square (mid k4, last k7)": MC critic gain vs N for k0, k4, k7 (Table 3.2) |
| 4_best_of_n/michael_regret_three_steps.png | Row "robomimic square": mean regret k0 ~.13, k4 ~.02, k7 ~.22 (Table 3.4) |
| 4_best_of_n/michael_robomimic_all_steps.png | Left column: square, attractor (top, k < 7 below zero except k3 at N = 2, +0.5) vs MC critic (bottom), all steps (Tables 3.1, 3.2) |
| 7_renoise_confound/charles_no_rl_renoise.png | Panel b: square, w = 0 vs Gaussian re-noise per k, no RL (Table 4.1) |
| 7_renoise_confound/michael_renoise_vs_select.png | exp29: re-noise only vs critic selection, square included (Table 4.2) |
| appendix/charles_learning_curves_all_methods.png | Learning curves for every method, square included |
| appendix/charles_compute_summary.png | Final success, AUC and GPU-hours per method, square included |

Videos: none. Charles's robomimic rollout videos are not in the asset folder (his repo's `.gitignore` excludes
`report/assets/videos/`).

## Did not hold (for the Did-not-hold tab)

- **exp28 smoke (30-episode critic, 14-episode select):** base 43 %, b0:4 29 %, b7:4 64 %. Why: "plumbing check only,
  not evidence". Source: exp28 smoke inside job 66933216.
- **exp28 partial read 18:00 ("square beta0: base .465 -> b3:4 / b4:4 .855 (+.39)"):** preliminary, superseded by the
  final grid (consistent: +39.0 pp at both cells). Source: exp28 partial read.
- **exp28 P1 quote "best +.395 (k3, N16)":** holds only for N <= 16; the final grid best is +40.5 (k4, N = 64).
  Source: exp28 note 'Results' table (P1) vs 'exp28d results' table (final grid).
- **Original critic-select gains as point estimates:** every replicated cell is lower (k4 N64 +40.5 -> +27.8; k3 N4
  +39.0 -> +30.8); check (1) "every replicated gain within ~.10" 6/12 FALSIFIED (can + square). Why (exp28e, paraphrased): the original cells were maxima of a 48-cell grid at se .04 (winner's curse) and the replicate base is higher (.52). Source: exp28 note 'exp28e replicate result'.
- **β = 1 keeps k0 higher at N = 64:** −1 pp (18.5 vs 19.5), FALSIFIED; P5 (β = 1 raises k0 at N = 16) +1.5 pp, within
  noise. Source: exp28 / exp28d.
- **Data-scaling predictions:** "M = 1,000 within .05 of M = 4,000" FALSIFIED (−13 pp); "M = 100 keeps >= half"
  FALSIFIED (7.5 vs 39.0); "weaker critic loses more at N = 16": "no clear order". Source: exp28c.
- **Square base 40 % in the DPPO weight fine-tuning note:** differs from every other square base (46.5 - 52.7 %); the
  note does not state its protocol; unresolved. Source: exp15 §6.
