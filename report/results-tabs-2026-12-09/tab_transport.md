# DPPO diffusion MLP (td100) on robomimic transport

**Model card**

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO robomimic pretrained diffusion policy `transport_pre_diffusion_mlp_ta8_td100` (Charles's DSRL checkpoint, `cfg/adsrl/transport.yaml`). exp20 / exp23 / exp28 / exp29 use the same checkpoint ("transport (td100, K=20 as in DSRL)", exp20; "same base checkpoints and K as Charles", exp29). |
| Architecture | Diffusion MLP, 3 x 2048, residual; trained with 100 DDPM steps (cosine schedule). |
| Inputs | Low-dimensional robomimic state (no images). |
| Action dim and chunk | 14 action dims (two arms, 7 each; gripper dims 6 and 13); chunk of 8 steps (ta8), 112 numbers per chunk. |
| K | 20 deterministic DDIM steps; step k starts at DDPM index t = 95 - 5k. K = 20 was chosen in exp1 (-1.5 +- 2.3 pp vs K = 100, Table 5.8). Charles's DSRL runs: k in {0, 3, 5, 8, 11, 14, 16, 19} plus adaptive / random k over all 20. Michael's exp23-exp29 grid: k in {0, 3, 5, 8, 11, 14, 16, 19}; exp20 guidance: every k0-k19. |
| Task | Two-arm transport: one arm opens the container and takes the hammer, the other clears a trash cube from the target bin; the hammer is handed over and placed in the bin (exp13 phases: lid_on, pre_grasp, arm0_holds, handover, arm1_holds, payload_in_bin). |
| Success and horizon | Charles (DSRL): success counted per chunk as sum(r - 1) > -1; deterministic eval. Michael (exp20-exp29): success = first reward > 0, episode stops. Max 800 env steps in both. |
| Base success, Charles | 19.5 % (SE 1.6), 600 episodes (seeds 0 + 1 pooled), deterministic DDIM K = 20 from x_T ~ N(0, I) (`fig_base_success.json`). |
| Base success, exp14 rollouts | 22.4 %, 192 episodes ("matches 0.195 +- 0.016"). |
| Base success, Michael exp23 (select / guidance protocol) | 15.5 %, 200 episodes, reset seed 1000 + e (`exp_23_robomimic_select_2026-12-05.md`, section 'Results (2026-12-06)'). exp28 rerun with the same seeds 14.5 % (per-episode agreement with exp23 base 85.0 %, `figures/exp28/summary.txt` and `exp_29_renoise_control_2026-12-08.md`, section 'Predictions'); exp29 rerun 14.5 % (agreement with exp28 base 88.0 %, `figures/exp29/summary.txt`). |
| Base success, exp28 critic data | 18.2 % over 3,000 base episodes (critic training data, `exp_28_robomimic_value_2026-12-07.md`, section 'exp28b / exp28c'). |
| Who ran it | Charles: exp1-exp14 and his final report (DSRL fixed / adaptive / random k, equal strength, dip ablation, headroom, windows). Michael: exp15 (step rule), exp20 (guidance), exp23 / exp28 (best-of-N), exp29 (re-noise control). |
| Reproducibility | Transport rollouts are not bit-reproducible across jobs (base agreement 85.0 % in exp28, 88.0 % in exp29). Cross-job pairing is weaker than on can / square. |

## Headline results

- **RL on the noise at an early-intermediate step beats DSRL at k0.** 3 seeds, 9M env steps, mean of last 3 evals:
  k5 91.1 %, k3 89.6 %, k0 83.2 % (base 19.5 %). Not yet attributed to the step itself: the k0 actor sees fewer
  inputs than k > 0 actors, and no temperature-matched control was run (Table 1.1, Did not hold).
- **Steering late fails.** One seed at 6M: k14 45.7 %, k16 53.7 %, k19 20.8 % vs k3 88.5 % (Table 1.2).
- **A learned step (adaptive k) ties the best fixed step at about twice the compute.** 90.8 % vs 91.1 %, 48.6-48.8 vs
  22.2-25.5 GPU-h per run; uniform-random k 84.4 % (Table 1.1). A critic's per-state (k, noise) choice has no headroom
  over best-of-640 at k0: 87.8 % vs 87.3 %, p = 0.834 (Table 3.4).
- **Best-of-N with an MC critic of the frozen policy gains up to +26.0 pp, and the best step moves later with N.**
  Best k: k5 (N 2-8), k8 (N 16), k11 (N 32); k0 falls from +22.5 pp (N 4) to +1.0 pp (N 32) (Table 3.2). Re-noising
  alone accounts for +4.0 to +11.0 pp; the critic's choice adds up to +19.5 pp (at k0, N = 4; +18.0 pp at k8, N = 16)
  (Table 4.1).
- **Gradient guidance and attractor-energy select do nothing here.** Best guidance +9.5 pp, all steps +5.0 pp; attractor
  select at most +10.5 pp (se 3.8-4.0), no k structure (Tables 2.1, 3.1).
- **The policy commits at k ~ 5-6 in every task phase** (decision windows, exp14); the critic value resolves only at
  k ~ 16-17 (Tables 5.3-5.5).

## 1. RL on the noise (DSRL)

**Table 1.1 - Fixed k vs adaptive k vs uniform-random k, 3 seeds, 9M env steps**
Source: Charles report `transport_seeds_final.json` (L3), `transport_seeds_curves.json` (LE for k3 and pre-fix adaptive),
`fig4_curves.json` / `fig5_summary.json` (LE +- SE, AUC, GPU-h), `exp_10_seeds_transport_libero_2026-11-09.md`, section
'Results' (SE over seeds and k3 GPU-h). 200 episodes per eval, deterministic eval, seeds 1-3, 9M env steps, noise bound
+-1 (tanh). L3 = mean of the last 3 evals (8.5-9.0M); LE = single last eval at 9.0M. Bold = best mean in that column.

| Method | Mean L3 (%) +- SE | Per-seed L3 (%) | Mean LE (%) +- SE | Per-seed LE (%) | Gain vs base, L3 (pp, derived) | AUC per seed (mean) | GPU-h per run |
|---|---|---|---|---|---|---|---|
| k0 (DSRL) | 83.2 +- 0.6 | 83.2 / 84.2 / 82.2 | 85.3 +- 0.6 | 85.0 / 84.5 / 86.5 | +63.7 | 0.541 / 0.531 / 0.478 (0.52) | 22.5 / 25.2 / 25.3 |
| k3 | 89.6 +- 0.7 | 90.8 / 89.7 / 88.3 | 88.2 | 89.5 / 88.5 / 86.5 | +70.1 | - | 22-25 |
| k5 | **91.1** +- 0.5 | 90.3 / 92.0 / 90.8 | 92.0 +- 2.3 | 92.0 / 96.0 / 88.0 | +71.6 | 0.607 / 0.597 / 0.656 (0.62) | 22.2 / 25.5 / 24.7 |
| Adaptive k, k-entropy fix (rho 0.5) | 90.8 +- 0.1 | 91.0 / 90.8 / 90.7 | 91.7 +- 0.6 | 90.5 / 92.0 / 92.5 | +71.3 | 0.555 / 0.578 / 0.578 (0.57) | 48.6 / 48.7 / 48.8 |
| Adaptive k, before the fix | 89.3 | 88.7 / 86.8 / 92.5 | **93.2** | 91.0 / 92.0 / 96.5 | +69.8 | - | - |
| Uniform-random k | 84.4 | 80.5 / 90.0 / 82.8 | 86.2 +- 1.9 | 82.5 / 89.0 / 87.0 | +64.9 | 0.607 / 0.652 / 0.611 (0.62) | 42.8 / 42.7 / 42.7 |

How to read: on L3, k5 and adaptive k lead (91.1 / 90.8 %) and k0 and random k trail (83.2 / 84.4 %). On the single last
eval, the pre-fix adaptive run is highest (93.2 %), so the ordering among the top four depends on the metric.
- Mean LE for k3 and pre-fix adaptive is the seed mean of single evals at 9M from `transport_seeds_curves.json` (no SE stored).
  `exp_10_seeds_transport_libero_2026-11-09.md` (section 'Results') gives k5 as 0.910 +- 0.005; the JSON mean in
  `transport_seeds_final.json` is 0.9106 (91.1 %).
- Training success (stochastic, at 9M, mean +- SE over 3 runs; Charles report `train_curves.json`, `task="transport"`,
  `metric="success_rate"`, `env_steps=8995232`): k0 82.6 +- 2.5, k3 88.6 +- 1.6, k5 88.8 +- 1.3, adaptive 90.1 +- 0.2,
  random k 89.1 +- 0.6 %.
- Env steps to 80 % of best (per seed; Charles report `fig2_sweep.json`, `task="transport"`, `steps_to_80pct_best`):
  k0 4.28M / 4.28M / 5.56M; k3 4.79M / 4.28M / 3.26M; k5 3.51M / 4.54M / 3.51M. Matthias's Dec 2 report (quoted in
  `exp_17_libero_pro_2026-12-01.md`, section '2026-12-02 evening', not recomputed): "k3 reaches high success ~27 % sooner
  than k0".
- Caveat (`exp_17_libero_pro_2026-12-01.md`, section '2026-12-02 evening'; `cfg/adsrl/transport.yaml`): under
  `steer.xT_inputs=auto` the k0 actor sees the state only, every k > 0 actor also sees x_T. No input-matched k0 arm was
  run on this checkpoint (it was on td20 and DP transport_mh, see tab_other_robomimic.md).

**Table 1.2 - One-seed step sweep over all eight steps at a matched 6M budget**
Source: Charles report. L3 at <= 6M: k0 / k3 / k5 from `transport_6M.json` (`panel_b`, 6M snapshot of the same seed-1
runs that later ran to 9M; used here only for a matched budget), k8 / k11 derived from `transport_9M.json` /
`transport_6M.json` (last 3 evals at 5.56M / 5.816M / 6.0M), k14-k19 derived from `app_perk_curves.json` (last 3 evals).
LE at 6M from `fig2_sweep.json`. Seed 1, 200 episodes per eval, deterministic. No-RL = Gaussian re-noise at step k without
RL (600 episodes, `norl_per_k.json`). RL gain = `exp_14_critical_windows_2026-11-10.md`, section 'Results' (mean of the
5.56M / 5.82M / 6.0M evals minus the Gaussian no-RL row). Distance to base action = `fig3bc_distance.json` (seed 1).
Bold = best.

| k | L3 at <= 6M (%) | LE at 6M (%) | Last 3 evals (%) | No-RL, Gaussian (%) | RL gain over no-RL (pp) | Distance to base action |
|---|---|---|---|---|---|---|
| 0 | 79.3 | - | - | 18.5 | +61 | 1.632 (at 9M) |
| 3 | **88.5** | - | - | 24.8 | **+64** | 1.572 (at 9M) |
| 5 | 86.8 | - | - | 27.0 | +60 | 1.556 (at 9M) |
| 8 | 82.3 | 88.0 | 72.0, 87.0, 88.0 | 23.7 | +59 | 1.407 |
| 11 | 73.0 | 75.0 | 67.5, 76.5, 75.0 | 21.5 | +52 | 1.147 |
| 14 | 45.7 | 46.0 | 49.0, 42.0, 46.0 | 23.3 | +22 | 0.994 |
| 16 | 53.7 | 59.0 | 51.5, 50.5, 59.0 | 23.7 | +30 | 0.786 |
| 19 | 20.8 | 20.0 | 22.5, 20.0, 20.0 | 22.2 | -1 | 0.168 |

How to read: k0-k8 end at 79-89 % after 6M; from k14 on, success halves, and RL at k19 adds nothing over re-noising.
- Training success (stochastic, ~6M; Charles report `train_curves.json`, `task="transport"`, `metric="success_rate"`,
  `env_steps=5987232`): k8 86.4, k11 72.7, k14 49.2, k16 54.1, k19 23.8 %. Env steps to 80 % of best (`fig2_sweep.json`,
  `steps_to_80pct_best`): k8 4.79M, k11 5.30M, k14 5.05M, k16 4.79M, k19 1.15M.
- Charles's Fig 2 (`charles_k_sweep.png`, `CS2243Project-charles/report/index.html`, `MAIN_FIGS` `fig2_sweep`) plots LE
  with k0 / k3 / k5 at 9M and the late steps at 6M (unmatched budgets).

**Table 1.3 - Equal control strength (noise rescaled per action dim so the action spread matches k0), seed 1**
Source: Charles report `exp13_equal_strength.json` (panels `3`, `5`, `8`, `adaptive`), `exp_13_kick_headroom_dip_2026-11-10.md`
(Progress Log 2026-11-14 06:19 and 2026-11-20 12:30), and `CS2243Project-charles/report/index.html` (`X13 c`). 200
episodes per eval, deterministic, last 3 evals at <= 9M. Per-dim scale vectors from exp13 Phase 0A (Table 5.2). Bold =
better arm at each k.

| k | Standard noise, L3 (%) | Equal strength, L3 (%) | Equal strength, last 3 evals (%) |
|---|---|---|---|
| 0 (reference, standard only) | 83.2 | - | - |
| 3 | **90.8** | 88.3 | 91.0, 84.5, 89.5 |
| 5 | 90.3 | **90.8** | 93.0, 89.0, 90.5 |
| 8 | 82.3 (stopped at 6M) | **84.5** | 85.0, 84.0, 84.5 |
| Adaptive k (prelim., 7.04M) | 92.0, 89.5, 90.0 (last 3 at 6.58-7.10M) | - | 90.0, 90.5, 93.0 (6.53-7.04M) |

How to read: matching strength does not make the steps tie with k0 (one seed): k3 / k5 / k8 at equal strength end at
88.3 / 90.8 / 84.5 % vs k0 83.2 %. k8 at equal strength peaked near 95 % around 6M and settled at 84.5 %.
- The adaptive equal-strength run failed in the 2026-11-16 filesystem outage and was resubmitted; no 9M number exists.
  At ~5.2M the equal-strength adaptive run picked k = 0-5 in 79 % of chunks (exp10 Results; the progress log says
  "k=1-5"); at 7.04M steps 0-5 take 66 % (Table 1.4).
- The exp13 note states no verdict on its preregistered "matched strength makes k = 0 / 3 / 5 / 8 tie".

**Table 1.4 - Which step adaptive k picks (argmax k per 8-step chunk, latest deterministic eval)**
Source: Charles report `transport_k_choice.json`; 200 episodes x 100 chunks per run.

| Run | Env steps | Success (%) | Most frequent k (share of chunks) | Mean chosen k, first -> last time bin | Distance executed - base action, at k0 -> k19 |
|---|---|---|---|---|---|
| Standard, s1 | 9.0M | 90.5 | k16 (17.8 %); k9 11.3 % | 6.86 -> 10.94 | 2.366 -> 0.227 |
| Standard, s2 | 9.0M | 92.0 | k17 (22.9 %); k16 11.0 % | 7.77 -> 12.16 | 1.507 -> 0.209 |
| Standard, s3 | 9.0M | 92.5 | k14 (19.4 %); k1 15.6 % | 8.09 -> 9.99 | 2.032 -> 0.249 |
| Equal strength, s1 | 7.04M | 93.0 | k1 (24.1 %); k2 21.8 % | 1.55 -> 7.50 | 1.016 -> 0.818 |

How to read: with standard noise, adaptive k spreads over all 20 steps (no step above 13 % on average) and 35-50 % of
chunks pick k >= 14, where the action moves only 0.2-0.7 from base. At equal strength it moves to steps 0-5 (66 %).
- Entropy (fix runs, first -> last; Charles report `app_k_entropy.json`, `task="transport"`, `metric="pi_k_entropy"`,
  `adaptivedetach_rho0.5_s{1,2,3}`): pi_k_entropy 2.935 -> 1.655, 2.926 -> 1.705, 2.932 -> 1.736.

**Table 1.5 - Early-dip ablation (det success falls right after the warm start in every arm)**
Source: Charles report `exp13_dip.json` (panels `0`, `3`), `exp_13_kick_headroom_dip_2026-11-10.md` (Progress Log
2026-11-11 09:40). Means over 3 seeds. Arms: `tr` = noise trust region 0.3, `ent005` = starting entropy 0.05, `kickzi` =
kick parameterization with zero-initialized actor. Evals every 64k steps on 50 episodes after the 640k warm start;
`base (exp10)` = the exp10 runs (200 episodes, evals every 256k). Runs stopped by the user at 1.66M ("once concluded").

| k | Arm | Step 0 (%) | 704k (%) | 1.664M (%) |
|---|---|---|---|---|
| 0 | base (exp10) | 1.2 | 2.5 (at 896k) | 11.3 |
| 0 | tr | 1.2 | 2.7 | 5.0 |
| 0 | ent005 | 1.2 | 0.0 | 4.0 |
| 0 | kickzi | 19.5 | 0.0 | 5.3 |
| 3 | base (exp10) | 21.3 | 5.8 (at 896k) | 13.3 |
| 3 | tr | 19.5 | 5.3 | 19.8 |
| 3 | ent005 | 22.5 | 5.3 | 12.7 |
| 3 | kickzi | 17.2 | 0.0 | 3.5 |

How to read: none of the three fixes prevents the dip (preregistered expectation "kick + zero-init removes the dip"
failed); kickzi starts at the base policy and recovers slowest. Proposed next suspect (untested): early critic error.

## 2. Guidance (gradient)

**Table 2.1 - One gradient step vs all steps, OmniGuide attraction energy**
Source: `exp_20_robomimic_guidance_2026-12-03.md` (sections 'Gate' and 'Sweep'), numbers as quoted in
`exp_23_robomimic_select_2026-12-05.md` (section 'Results (2026-12-06)') and `STEERING-RESULTS-2026-12-06.md` (section 5).
200 episodes per condition, one seed (no seed-1 replicate results recorded), deterministic DDIM base, reset seeds 1000 + e.
Settings: every single step k0-k19, last 2 / 3 / 5 / 10 steps, k0-9, all steps; strength matched to a first-chunk action
change of .15 / .4 / .05 env units (79 conditions = 26 settings x 3 targets + 1 base, derived from `exp_20` section 'Sweep').
Energy: per-arm end-effector attractor (robot0 -> lid handle, robot1 -> trash cube, each off once its object is lifted
3 cm). Gain vs the sweep's own unsteered base.

| Setting | Gain (pp) |
|---|---|
| Best single step (k2, target .4) | +9.5 |
| All steps | +5.0 |
| Every setting | abs(gain) <= 10, se 3.5, "no k structure" |

How to read: guidance does not move transport success at any step. No per-step table is stored in the notes.
- Gate (`exp_20_robomimic_guidance_2026-12-03.md`, section 'Gate'): realized / nominal end-effector displacement .249
  (all four robomimic tasks .244-.259); energy at lambda 10 (across the four robomimic tasks, 4 states each): last step
  E/E0 .986-.990, every step .941-.979, first step 1.000 (no leverage at the noisiest step).
- Cost per sampler call, ms (none / last step / all steps; `exp_20_robomimic_guidance_2026-12-03.md`, section 'Gate'):
  CPU batch 1: 18 / 22 / 82; CPU batch 64: 77 / 87 / 319; GPU batch 1: 20 / 28 / 149; GPU batch 64: 23 / 30 / 72.

## 3. Best-of-N (select)

**Table 3.1 - OmniGuide attraction energy, gain vs base by step k and N**
Source: `exp_23_robomimic_select_2026-12-05.md` (sections 'Design', 'Jobs', 'Results (2026-12-06)', 'td20 select'; jobs
66320300 / 66320303), `figures/exp28/summary.txt` (transport `attractor` table). 200 episodes per cell, one seed, paired
by episode id with base 15.5 %. Candidate 0 = the unsteered chunk. Gain (pp) +- se. Bold = best k for that N.

| k | N = 2 | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|
| 0 | +7.5 +- 3.7 | +5.0 +- 3.8 | +4.0 +- 3.6 | -4.0 +- 3.3 |
| 3 | +10.0 +- 3.9 | +8.0 +- 3.8 | +3.0 +- 3.6 | -2.0 +- 3.5 |
| 5 | +4.0 +- 3.7 | **+9.5** +- 4.0 | +2.0 +- 3.7 | +3.5 +- 3.6 |
| 8 | +7.5 +- 3.7 | +8.0 +- 3.8 | +8.5 +- 3.7 | +2.0 +- 3.7 |
| 11 | +7.5 +- 3.7 | +8.5 +- 3.8 | +6.5 +- 3.9 | -1.5 +- 3.4 |
| 14 | +5.0 +- 3.6 | +8.5 +- 3.7 | +5.0 +- 3.9 | +9.0 +- 3.6 |
| 16 | **+10.5** +- 3.8 | +7.0 +- 3.7 | **+10.5** +- 3.9 | **+10.5** +- 4.0 |
| 19 | +2.0 +- 3.0 | +3.0 +- 3.2 | +5.5 +- 3.2 | +9.0 +- 3.2 |

How to read: every cell is within ~3 se of zero; the best k jumps around (k16 / k5 / k16 / k16). exp23 classifies
transport as "energy not aligned / no effect".

**Table 3.2 - MC success critic of the frozen policy (no RL), gain vs base by step k and N**
Source: `exp_28_robomimic_value_2026-12-07.md` (sections 'exp28b / exp28c', 'Results', 'exp28d results', 'exp28e transport
N = 32 result'; grid jobs 66962030 / 66962053, N = 32 job 12303), `figures/exp28/summary.txt` (transport `critic b0` table).
200 episodes per cell, one seed, gains paired with the exp23 base 15.5 % (cross-job pairing; per-episode base agreement
85.0 %). Critic: 5-MLP bootstrap ensemble on 3,000 base episodes (286,633 chunks, success 18.2 %), val AUC .897, val BCE
.659 vs constant .495 ("miscalibrated but ranks well"); energy = -(mean - beta std), beta = 0. N = 32 run only at k 0 / 5 /
8 / 11 / 16. Gain (pp) +- se. Bold = best k for that N.

| k | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 |
|---|---|---|---|---|---|
| 0 | +18.0 +- 4.1 | +22.5 +- 3.9 | +14.0 +- 3.8 | +13.0 +- 4.3 | +1.0 +- 3.7 |
| 3 | +17.0 +- 4.1 | +21.5 +- 4.4 | +18.5 +- 4.1 | +16.0 +- 4.1 | - |
| 5 | **+19.5** +- 4.1 | **+26.0** +- 4.3 | **+23.5** +- 4.2 | +14.0 +- 4.3 | +7.5 +- 3.9 |
| 8 | +17.5 +- 3.6 | +23.5 +- 4.1 | +21.5 +- 3.9 | **+26.0** +- 4.4 | +14.5 +- 3.9 |
| 11 | +13.5 +- 4.0 | +22.0 +- 4.0 | +15.5 +- 4.3 | +20.0 +- 4.2 | **+18.5** +- 3.9 |
| 14 | +15.5 +- 3.8 | +11.5 +- 3.9 | +15.0 +- 3.9 | +19.0 +- 4.2 | - |
| 16 | +11.0 +- 3.9 | +16.0 +- 3.8 | +17.5 +- 4.2 | +18.0 +- 3.7 | +17.0 +- 4.0 |
| 19 | +3.0 +- 3.1 | +5.0 +- 3.3 | +4.0 +- 3.1 | +4.0 +- 3.2 | - |

How to read: 33 / 33 cells at k < 19 are >= 0. The best step moves 5 -> 8 -> 11 as N goes 8 -> 16 -> 32, while k0
drops from +22.5 (N 4) to +1.0 pp (N 32). Preregistered checks (best >= +15 pp; k0 at N 16 below its peak; k0 at N 32 <=
its N 16 value; best k at N 32 >= 8) all CONFIRMED.

**Table 3.3 - Regret of fixed steps under the MC critic (pp lost vs the best step at the same N; derived from Table 3.2)**
Source: derived here from Table 3.2 (same protocol). Lower is better; bold = lowest regret at that N.

| Step | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | Mean over N |
|---|---|---|---|---|---|---|
| k0 (plain best-of-N) | 1.5 | 3.5 | 9.5 | 13.0 | 17.5 | 9.0 |
| k8 (best fixed intermediate) | 2.0 | 2.5 | 2.0 | **0.0** | 4.0 | **2.1** |
| k16 | 8.5 | 10.0 | 6.0 | 8.0 | 1.5 | 6.8 |
| k19 (last step) | 16.5 | 21.0 | 19.5 | 22.0 | - | 19.8 (N <= 16) |
| Best step at this N (regret 0.0) | k5 | k5 | k5 | k8 | k11 | - |

How to read: one fixed intermediate step (k8) loses at most 4.0 pp at any N; k0 loses up to 17.5 pp at N = 32.
Michael's figures use k16 as the transport "last step"; the true last step k19 is much worse.

**Table 3.4 - Headroom: critic-chosen (k, noise) vs best-of-640 at k0, DSRL critic**
Source: `exp_13_kick_headroom_dip_2026-11-10.md` (section 'Results -> Phase 0B seed replicate'), Charles report
`exp13_headroom.json`. Policy and critic: uniform-random-k DSRL agent at 6M (one checkpoint per seed), Q^A = min of twin
critics, no further training. 200 episodes per arm per seed, 600 pooled; arms paired by initial state (max initial-obs
difference 0.0). Arms (i) and (ii) use 640 critic calls per chunk. Bold = best pooled.

| Arm | Seed 1 (%) | Seed 2 (%) | Seed 3 (%) | Pooled (%) +- binomial SE | Seed SD (pp) |
|---|---|---|---|---|---|
| (i) Critic best (k, noise) over 20 steps x 32 noises | 85.5 | 91.5 | 86.5 | **87.8** +- 1.3 | 3.2 |
| (ii) Critic best of 640 noises at k0 | 80.5 | 94.5 | 87.0 | 87.3 +- 1.4 | 7.0 |
| (iii) Actor, sampled noise (N = 1, k uniform) | 81.0 | 87.0 | 79.5 | 82.5 +- 1.6 | 4.0 |
| (iv) Actor, mean noise (k uniform) | 83.0 | 88.0 | 77.5 | 82.8 +- 1.5 | 5.3 |

| Paired comparison (pooled, exact McNemar) | Discordant (x only / y only) | Difference (pp) | p |
|---|---|---|---|
| (i) vs (ii) | 47 / 44 | +0.5 | 0.834 |
| (i) vs (iii) | 77 / 45 | +5.3 | 0.0048 |
| (ii) vs (iii) | 75 / 46 | +4.8 | 0.0106 |
| (iii) vs (iv) | 63 / 65 | -0.3 | 0.930 |

How to read: selecting by the DSRL critic adds ~5 pp over the actor, but choosing the step per state adds nothing over
choosing among the same number of noises at k0 (+0.5 pp, p = 0.834).
- Successful episodes are shorter under (i) / (ii) in every seed: 283-296 vs 336-351 steps for (iii). 640-candidate arms
  cost +22-30 % wall time per arm over N = 1.

**Table 3.5 - Selecting one chunk by the DSRL critic, then running the base policy (exp14 Stage 4)**
Source: `exp_14_critical_windows_2026-11-10.md` (section 'Results', Stage 4) and `CS2243Project-charles/report/windows/index.html`
(Finding 4). 20 rollout states, 32 noisy points x 8 regenerations per (state, level), 25,600 episodes continued with the
base policy to 800 steps. Critic Q^A from the random-k agent at 6M. Gain = success of the critic's top-quarter chunks minus
all chunks, with 95 % interval. Bold = largest gain.

| Regeneration step | 4 | 9 | 12 | 15 | 18 |
|---|---|---|---|---|---|
| Success, all chunks (%) | 48.5 | 47.9 | 47.4 | 47.1 | 47.2 |
| Gain of top-quarter chunks (pp) | **+3.2** [0.4, 7.1] | +2.7 [0.2, 6.0] | +2.0 [-0.5, 4.7] | +2.0 [-0.6, 4.8] | +0.5 [-1.0, 1.6] |
| Same, non-degenerate states only (pp) | +4.3 | +3.4 | +2.5 | +2.6 | +0.6 |

How to read: one selected chunk moves final success by at most a few pp, and less the later the step.

## 4. Hybrids and controls

**Table 4.1 - Re-noise only vs critic select (exp29): how much of the select gain is just re-noising at step k**
Source: `exp_29_renoise_control_2026-12-08.md` (section 'Final: transport'; job 280286), `figures/exp29/summary.txt`
(transport table). 200 episodes per cell, one seed. r_k = always execute candidate 1 of b_k:N (step-k input re-noised, no
critic). Base rerun 14.5 % (agreement with exp28's base 88.0 %; gains here are vs 14.5 %, so they differ by 1.0 pp from
Table 3.2). Selection gain = b_k:N - r_k. Gain (pp) +- se. Bold = largest selection gain at that N.

| k | Re-noise only, success (%) | Re-noise gain (pp) | Selection, N = 2 | N = 4 | N = 8 | N = 16 | N = 32 |
|---|---|---|---|---|---|---|---|
| 0 | 18.5 | +4.0 +- 3.7 | **+15.0** +- 4.2 | **+19.5** +- 4.4 | +11.0 +- 4.2 | +10.0 +- 4.4 | -2.0 +- 3.9 |
| 3 | 22.0 | +7.5 +- 3.9 | +10.5 +- 4.4 | +15.0 +- 4.3 | +12.0 +- 4.3 | +9.5 +- 4.5 | - |
| 5 | 25.5 | +11.0 +- 3.9 | +9.5 +- 4.2 | +16.0 +- 4.5 | **+13.5** +- 4.5 | +4.0 +- 4.4 | -2.5 +- 4.4 |
| 8 | 23.5 | +9.0 +- 4.0 | +9.5 +- 4.1 | +15.5 +- 4.5 | **+13.5** +- 4.6 | **+18.0** +- 4.7 | +6.5 +- 4.5 |
| 11 | 24.0 | +9.5 +- 3.7 | +5.0 +- 4.2 | +13.5 +- 4.4 | +7.0 +- 4.3 | +11.5 +- 4.6 | +10.0 +- 4.5 |
| 14 | 19.0 | +4.5 +- 3.6 | +12.0 +- 3.9 | +8.0 +- 4.0 | +11.5 +- 4.0 | +15.5 +- 4.4 | - |
| 16 | 19.5 | +5.0 +- 3.5 | +7.0 +- 4.1 | +12.0 +- 3.6 | **+13.5** +- 4.1 | +14.0 +- 4.3 | **+13.0** +- 4.3 |
| 19 | 23.0 | +8.5 +- 3.2 | -4.5 +- 3.4 | -2.5 +- 3.6 | -3.5 +- 3.9 | -3.5 +- 3.8 | - |

How to read: the best cells (k5 N 4 and k8 N 16, both +27.0 pp) split into +11.0 / +9.0 pp re-noise and +16.0 / +18.0 pp
critic choice. k0's selection gain falls from +19.5 (N 4) to -2.0 pp (N 32); at N = 16 k8 / k16 are +18.0 / +14.0 pp, and
at N = 32 k11 / k16 keep +10.0 / +13.0 pp (k8 +6.5 pp).
- Preregistered checks: 0 PASS (base within .05; r0 - base +4.0 pp); 2 CONFIRMED (+16.0 >= +8 pp); 3 PASS (at N 16, k8
  +18.0 vs k0 +10.0; margin within ~2 se). exp29 does not test RL at k vs DSRL ("still needs the temperature-matched
  DSRL control").

**Table 4.2 - No RL, no selection: restart the frozen policy at step k from its clean-action estimate**
Source: Charles report `norl_per_k.json` (`task="transport"`), `exp_2_wave0_can_2026-11-03.md` (section 'No-RL per-k
reference'). 600 episodes per point, SE ~0.7-1.9 pp. Zero noise = w = 0 at step k; Gaussian = w ~ N(0, I). At k0,
Gaussian = the base policy itself. Base 19.5 %. Bold = best row value.

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| Zero noise (%) | 3.2 | 15.0 | 28.5 | 26.5 | 27.0 | **30.0** | **30.0** | 23.5 |
| Gaussian noise (%) | 18.5 | 24.8 | **27.0** | 23.7 | 21.5 | 23.3 | 23.7 | 22.2 |

How to read: without RL, zero noise at k >= 5 lifts success 4.0-10.5 pp over base 19.5 %, Gaussian re-noise at k >= 3
2.0-7.5 pp ("on transport, w=0 is above gauss at k>=5"); zero noise at k0 (x_T = 0) fails (3.2 %). exp29 measures the
same mode-seeking sampler effect under select.

**Table 4.3 - Action-space RL baseline (not noise steering): residual SAC, beta = 0.3, 3M env steps**
Source: Charles report `fig5_summary.json` / `fig4_curves.json` (LE, GPU-h), `train_curves.json` (`task="transport"`,
`group="Residual SAC, β=0.3"`, `metric="success_rate"`, `env_steps=2995232`), `exp_5_transport_6M_2026-11-05.md` (section
'Setup'). 3 seeds, 200 episodes per eval, single last eval.

| Method | Per-seed LE (%) | Mean LE (%) +- SE | Training success (%) | GPU-h per run |
|---|---|---|---|---|
| Residual SAC | 0.0 / 0.0 / 1.0 | 0.3 +- 0.3 | 1.0 +- 0.3 | 4.9 / 4.8 / 4.8 |

How to read: residual action RL does not learn transport ("0-1 % success after 3M steps", `exp_5_transport_6M_2026-11-05.md`, section 'Setup').

## 5. Diagnostics

**Table 5.1 - Authority: how far an injection at step k moves the action (no training)**
Source: Charles report `fig3a_authority.json` (exp1). 500 dataset states x 64 noise draws, w ~ N(0, I) unclipped, x_T
fixed. All 20 k are in the JSON and fall monotonically; 8 shown.

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| Action std over w | 0.083 | 0.077 | 0.073 | 0.063 | 0.054 | 0.045 | 0.037 | 0.011 |
| Distance to base action | 1.811 | 1.674 | 1.548 | 1.306 | 1.079 | 0.859 | 0.684 | 0.180 |

**Table 5.1b - Authority under wider noise bounds (action std; w clipped to [-1, 1], scaled by c)**
Source: Charles report `bound_sweep.json`. Reference = k0 at c = 1 (0.0526).

| c | k0 | k3 | k5 | k8 | k11 | k14 | k16 | k19 | Last k at or above the reference |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.053 | 0.048 | 0.045 | 0.038 | 0.033 | 0.029 | 0.024 | 0.008 | k0 only |
| 1.5 | 0.091 | 0.085 | 0.080 | 0.069 | 0.059 | 0.049 | 0.041 | 0.012 | k12 |
| 2.0 | 0.151 | 0.148 | 0.142 | 0.125 | 0.104 | 0.083 | 0.065 | 0.016 | k17 |
| 3.0 | 0.329 | 0.346 | 0.348 | 0.333 | 0.290 | 0.215 | 0.152 | 0.025 | k18 |

How to read: at the standard bound, control falls steadily with k; k19 keeps only ~10 % of k0's displacement.

**Table 5.2 - Equal-strength calibration (exp13 Phase 0A)**
Source: `exp_13_kick_headroom_dip_2026-11-10.md` (section 'Results -> Phase 0A', Progress Log 2026-11-10 21:00 and
2026-11-12 15:45/16:05; job 59582989). 500 states, 64 draws, w = clip(N(0, 1), -1, 1) x c. Reference k0, c = 1: mean
per-dim std 0.0526, L2 distance over the 112-d chunk 1.55.

| k | Std ratio to k0 at c = 1 | c_k (match mean std) | Per-dim std ratio at c_k (min-max) | L2 distance at c_k | Gripper-dim c (dims 6, 13) |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.55 | 1.00, 1.00 |
| 3 | 0.92 | 1.06 | 0.87-1.07 | 1.46 | 1.19, 1.16 |
| 5 | 0.85 | 1.12 | 0.73-1.14 | 1.37 | 1.37, 1.32 |
| 8 | 0.73 | 1.26 | 0.46-1.30 | 1.22 | 1.76, 1.72 |

- The runs in Table 1.3 use per-dim vectors (ranges k3 1.004-1.195, k5 1.006-1.371, k8 1.010-1.779; fresh-draw per-dim
  std ratio within 0.997-1.017). The all-k vectors for adaptive k reach 26.6 at k19 (gripper); at k 14-18 the denoiser
  sees 3.5-9x its trained noise level.

**Table 5.3 - Decision windows (exp14, preregistered; no RL)**
Source: `exp_14_critical_windows_2026-11-10.md` (section 'Results' and Progress Log 2026-11-11 11:20) and
`CS2243Project-charles/report/windows/index.html` (Findings 1-3). 330 states (165 demo, 165 rollout), 11 diverged dropped
-> 319. 128 clean actions x 16 redraws per state; Gaussian null through the identical sampler. Critic Q^A from the
random-k agent at 6M. Preregistered summary outcome: "Windows exist at one place."

| Rule (preregistered) | Outcome | Numbers |
|---|---|---|
| 1. A window exists | holds (action cluster, grippers); fails for value | Cluster label narrower than null at 44 / 77 clustered states vs 0 / 77 null-vs-null (Fisher p = 9e-18). Gripper 0: 60 / 319, gripper 1: 71 / 319. Value 11 / 319 (3.4 points, below the 10-point margin). |
| 2. Windows differ across phases | fails | Max phase-median gap: cluster label 0.42 steps (p = 0.66), gripper 1 0.62 (p = 0.86), value 0.75 (p = 0.087); gripper 0 3.64 (p = 0.044, place phase n = 3). |
| 3. Open fraction ranks steps like the RL gains | holds | Spearman rho = 0.95, exact one-sided p = 5.7e-4; driven by late steps (k 14-19). |

How to read: the action mode and grippers are half-decided at k ~ 5-6 (log-SNR ~ -1.4) in every phase; the critic value
resolves late (k ~ 16-17) with no window.
- Midpoints: cluster label k ~ 5.5-5.9, grippers k ~ 4.5-5.7, value k ~ 16-17. Cluster-label widths ~ 3-4.5 log-SNR vs
  null 4-8. Gripper nulls are degenerate at 205-223 states, so gripper tests rest on ~80-100 states.
- Short-horizon object effects (Stage 3, 97 states): object displacement windowed at 6 / 97, end-effector 0 / 97, which
  object each gripper approaches 0 / 97.

**Table 5.4 - Rule 3 inputs: undecided critic value vs RL gain per step**
Source: `exp_14_critical_windows_2026-11-10.md` (section 'Results'). Open fraction = median share of the critic value
still undecided at k (plan form). RL gain = seed-1 fixed-k run, mean of the 5.56M / 5.82M / 6.0M evals minus the
Gaussian no-RL success (600 episodes).

| k | 0 | 3 | 5 | 8 | 11 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|
| Value still undecided (share) | 0.955 | 0.906 | 0.859 | 0.781 | 0.690 | 0.567 | 0.445 | 0.044 |
| RL gain over no RL (pp) | +61 | +64 | +60 | +59 | +52 | +22 | +30 | -1 |

How to read: the ranking match (rho = 0.95) comes from the late steps; among k <= 11 both are nearly flat, so this does
not discriminate among early steps.

**Table 5.5 - Regenerating one chunk at step k, then the base policy to the end (exp14 Stage 4)**
Source: `exp_14_critical_windows_2026-11-10.md` (section 'Results', Stage 4). 20 rollout states x 5 levels, 32 points x
8 regenerations, 25,600 episodes.

| Regeneration step | 4 | 9 | 12 | 15 | 18 |
|---|---|---|---|---|---|
| Success (%) | 48.5 | 47.9 | 47.4 | 47.1 | 47.2 |
| Share of success decided by the chunk | -0.001 | 0.009 | 0.005 | 0.013 | 0.001 |
| Share of critic value decided by the chunk | 0.17 | 0.41 | 0.54 | 0.63 | 0.87 |
| Critic's within-state chunk ranking (AUC) | 0.57 | 0.52 | 0.55 | 0.54 | 0.54 |

How to read: one chunk barely decides success, while the critic believes it decides much of the value. The critic ranks
states well (between-state AUC 0.86) but chunks within a state poorly (pooled within-state AUC 0.51).

**Table 5.6 - Per-state best step under the DSRL critic (exp13 Phase 0B, 300 states per seed, N = 32 noises per k)**
Source: `exp_13_kick_headroom_dip_2026-11-10.md` (section 'Results -> Phase 0B seed replicate'). Q gaps in critic units
(Q ~ -170).

| Seed | Argmax at k0 / at k <= 3 | Mean argmax k | Split-half agreement (chance) | Median Q gap best-k vs k0, raw / cross-validated | Phase effect p |
|---|---|---|---|---|---|
| s1 | 16 % / 41 % | 5.9 | 0.17 (0.07) | 1.02 / 0.16 | 0.013 |
| s2 | 12 % / 41 % | 6.0 | 0.16 (0.07) | 0.95 / 0.17 | 0.41 |
| s3 | 14 % / 45 % | 5.9 | 0.22 (0.07) | 1.37 / 0.24 | 0.17 |

How to read: the preferred step varies by state but barely repeats (agreement 0.16-0.22) and the cross-validated gain
over k0 is small; the s1 phase effect did not replicate.

**Table 5.7 - Step rules and window midpoints**
Source: `exp_15_window_rule_2026-11-24.md` (sections 'Rule', 'Results' 1-3; preregistered 2026-11-24),
`exp_17_libero_pro_2026-12-01.md` (section 'Re-plan'), `exp_14_critical_windows_2026-11-10.md` (section 'Analysis').

| Quantity | Value |
|---|---|
| Rule k* = floor(window midpoint) - 1 (mode label) | k* = 4; "window midpoint ~6" (exp15) |
| Best DSRL step observed | k5 (Table 1.1); rule "matches" per exp15 |
| Whole-action window vs Gaussian null (exp15 section 3) | 9.0 vs 13.6 steps (decides 4.6 steps before the null) |
| Gap = null midpoint - window midpoint (exp17) | 4.6 |
| exp14 half-resolved step | ~5-6 in every phase |

- exp15 does not say which transport checkpoint the "9.0 vs 13.6" refers to; 13.6 - 9.0 = 4.6 equals exp17's gap for this
  checkpoint (derived), so it is listed here.

**Table 5.8 - Base success vs number of DDIM steps K**
Source: `exp_1_regression_base_eval_2026-11-03.md` (section 'Results -> Task B') / Charles report
`app_transport_ddim.json`. Deterministic DDIM from x_T ~ N(0, I).

| K | 10 | 20 | 25 | 50 | 100 | 15 (excluded) |
|---|---|---|---|---|---|---|
| Success (%) | 16.8 | 19.5 | 18.3 | 20.3 | 21.0 | 8.5 |
| SE (pp) | 1.5 | 1.6 | 1.9 | 2.0 | 1.7 | - |
| Episodes | 600 | 600 | 400 | 400 | 600 | 200 |

- K = 15 is excluded: "K does not divide 100: DDIM schedule truncated".

**Base-eval variation (other numbers on the same policy).**
- Step-0 deterministic evals of untrained DSRL actors (seed means; Charles report `transport_seeds_curves.json` and
  `transport_6M.json`, `env_steps=0`): k0 1.2, k3 21.3, k5 30.2, random k 29.5, adaptive before fix 30.0, adaptive
  29.2 %. Seed-1 late steps (`exp_3_wave1_square_transport_2026-11-04.md`, Progress Log 2026-11-04 12:15;
  `app_perk_curves.json`): k8 29.5, k11 19.0, k14 27.5, k16 27.0, k19 17.0 %. Zero noise at k0 also fails (3.2 %, Table 4.2).
- All runs dip to 1-10 % around 0.9-1.4M env steps and recover after ~1.6M (`CS2243Project-charles/report/index.html`,
  Status finding 1; `exp_3_wave1_square_transport_2026-11-04.md`, Progress Log 2026-11-05 16:45; Table 1.5).

**Compute.**
- GPU-h per 9M run: fixed k 22.2-25.5, uniform-random k 42.7-42.8, adaptive k 48.6-48.8 (Table 1.1). Fixed k ran at
  ~100k env steps/h, adaptive / random ~62-65k/h (`exp_5_transport_6M_2026-11-05.md`, Progress Log 2026-11-06 01:05 and
  12:30).
- exp28 (`exp_28_robomimic_value_2026-12-07.md`, sections 'exp28b / exp28c', 'exp28d', 'exp28e transport N = 32 result'):
  critic data 3,000 episodes in 2.4 h; grids up to ~4.5 h; N = 32 2.3 h. exp29 (`exp_29_renoise_control_2026-12-08.md`,
  section 'Runs'): 2.5 h on 28 CPUs.

## 6. Figures and videos

| File | Shows | Tables |
|---|---|---|
| `2_rl/charles_transport_3seeds_final.png` | 3 seeds, 9M: k0 83 %, k3 90 %, k5 91 %, adaptive 91 %, random k 84 % | 1.1 |
| `2_rl/charles_transport_9M_curves.png` | Same runs as learning curves | 1.1 |
| `2_rl/charles_k_sweep.png` (transport panel) | Final success vs k (single last eval; one seed; k0-k5 at 9M, k8-k19 at 6M) and env steps to 80 % of best | 1.2 |
| `1_control/charles_authority_vs_k.png` | Action change vs k | 5.1 |
| `1_control/charles_decision_step_by_phase.png` | Half-decided step ~5-6 of 20 in every phase | 5.3 |
| `1_control/charles_window_width_vs_null.png` | Windows narrower than the Gaussian null (44 / 77 vs 0 / 77) | 5.3 |
| `4_best_of_n/michael_robomimic_all_steps.png` (transport panels) | All steps, attractor (top) vs MC critic (bottom) | 3.1, 3.2 |
| `4_best_of_n/michael_gain_vs_N_three_steps.png` (transport panel) | k0 vs best intermediate (k8) vs "last" step; the panel uses k16 as its last step | 3.2 |
| `4_best_of_n/michael_regret_three_steps.png` (transport row) | Mean regret over N: k8 ~0.02, k16 ~0.07, k0 ~0.09 | 3.3 |
| `5_choosing_k/charles_no_headroom.png` | Critic's (k, w) 87.8 % vs best-of-640 at k0 87.3 % | 3.4 |
| `7_renoise_confound/charles_no_rl_renoise.png` (panel c) | No RL: zero / Gaussian re-noise at step k, 600 episodes per point | 4.2 |
| `7_renoise_confound/michael_renoise_vs_select.png` (transport panel) | exp29: re-noise only vs critic select | 4.1 |
| `appendix/charles_undecided_share_vs_rl_gain.png` | Undecided value share vs RL gain per k (rho = 0.95) | 5.4 |
| `appendix/charles_learning_curves_all_methods.png` | Learning curves, every method and task | 1.1 |
| `appendix/charles_compute_summary.png` | Final success, AUC and GPU-hours per method | 1.1 |

Videos: none for transport. Charles's robomimic rollout videos are not in the copied assets (his repo ignores
`report/assets/videos/`).

## Did not hold (for the Did-not-hold tab)

- **"k3 / k5 beat k0 because of the step"** (Table 1.1, 89.6 / 91.1 vs 83.2 %): not established on this checkpoint. Two
  untested alternatives: the k0 actor sees the state only while k > 0 actors also see x_T ("flags a confound", exp17;
  input-matched k0 was run only on other policies), and re-noising at k > 0 helps without RL (Table 4.2; exp29: "still
  needs the temperature-matched DSRL control"). Source: exp17, exp29.
- **3M snapshot ordering** (exp3): k0 / k3 / k5 / k8 / k11 / k14 / k16 / k19 = 38.7 / 48.7 / 44.0 / 20.3 / 25.0 / 19.8 /
  21.7 / 15.0 %; adaptive 48 %, random k 55 %. Superseded by 9M (Table 1.1). Source: exp3 / exp5.
- **"Adaptive k is not better than random k"** (exp5 at 4.0M: adaptive 60 % vs random 69 %; report Claim 3 "adaptive (0.61)
  is behind both"). Reversed at 9M: adaptive with fix 90.8 %, before fix 89.3 %, random k 84.4 %. Source: exp5, Charles
  HTML status boxes (Nov 6 snapshot).
- **4.8M status-box sweep** ("steps 0, 3 and 5 are at 0.77, 0.75 and 0.77; steps 8, 11 at 0.67, 0.59; steps 14-19 at
  0.17-0.35"): Nov 6 snapshot, superseded by the 6M / 9M tables. Source: Charles HTML.
- **Windows report (Nov 12)**: "fixed k=3 and k=5 reach 0.91-0.92, against 0.87 for adaptive k (before the entropy fix) and
  0.82 for k=0", recommending dropping the learned step. Final L3: k3 89.6, k5 91.1, adaptive before fix 89.3, adaptive with
  fix 90.8, k0 83.2 %. Source: Charles windows report vs `transport_seeds_final.json`.
- **"At 6.6M adaptive k (fix) was at 0.83, level with DSRL (0.82)"** (`exp_10_seeds_transport_libero_2026-11-09.md`,
  section 'Results'; `CS2243Project-charles/report/index.html`, caption `Seeds e`): confirmed from
  `transport_seeds_curves.json` (mean of each seed's last 3 evals at <= 6.584M = 83.1 % for adaptive, 82.2 % for k0;
  superseded by the 9M final in Table 1.1). For reference, the single-eval mean at 6.584M is 86.8 % for adaptive (3 seeds)
  and 85.3 % for k0 (seeds 2-3 only; seed 1 was evaluated at 6.512M at 79.5 %). Source: `transport_seeds_curves.json`,
  `exp_10_seeds_transport_libero_2026-11-09.md`, `CS2243Project-charles/report/index.html`.
- **Transport 6M snapshot as a final** (`transport_6M.json`; exp15 section 2 "at 6M env steps: k3 .885, k5 .868, k8 .823,
  k0 .793"): seed-1 L3 at <= 6M, superseded by the 3-seed 9M numbers; used in Table 1.2 only as a matched-budget
  reference. Source: Charles report, exp15.
- **exp10 interim at 8.5M** (adaptive fix 90 %, k3 90 %, k5 91 %, k0 83 %): superseded by the 9M final. Source: exp10.
- **Seed-1-only headroom reading "best-of-N at k=0 adds nothing"** (run P: (ii) 80.5 % vs (iii) 81.0 %): "was seed noise";
  3 seeds give +4.8 pp, p = 0.0106. Source: exp13 Phase 0B.
- **Seed-1 phase dependence of the critic's best step** (p = 0.013, "loose" phase median argmax k 9): "did not replicate"
  (s2 p = 0.41, s3 p = 0.17). Source: exp13 Phase 0B.
- **First-pass base vs K** ("K=20 and K=10 both 0.140 vs K=100 0.215", 200 episodes): superseded by the pooled 600-episode
  table (Table 5.8). Source: exp1.
- **exp28 "transport (partial)" row** (best +26.0 pp, 22 / 22 cells >= 0): partial grid, superseded by the full grid (33 /
  33, Table 3.2). Source: exp28.
- **exp20 seed-1 guidance replicate**: job 65938635 FAILED at start (`calib.json` not yet written); resubmitted as
  65938985 (`afterok:65936377`), but no seed-1 replicate results are recorded in `exp_20` or `exp_23`. Table 2.1 is one
  seed. Source: `exp_20_robomimic_guidance_2026-12-03.md`, section 'Sweep'.
- **Equal-strength adaptive run**: job 60087686 FAILED after 55 min in the 2026-11-16 outage, resubmitted (62382400, pending
  at the last log entry); only the 7.04M preliminary numbers exist (Table 1.3). Source: exp13.
