# DPPO diffusion policies m1 / m2 / m3 on D3IL Avoid

**Model card**

| Field | Value |
|---|---|
| Base models and checkpoints | Three separate DPPO pretrained diffusion MLPs (`scripts/exp15/tasks.py`): **m1** = `avoid_d56_r12_pre_diffusion_mlp_ta4_td20` state_10000; **m2** = `avoid_d57_r12_pre_diffusion_mlp_ta4_td20` state_15000; **m3** = `avoid_d58_r12_pre_diffusion_mlp_ta4_td20` state_15000. Each has its own D3IL data folder (`d3il/avoid_m1..m3`). They are different models; this tab never pools them inside a per-cell table. |
| Architecture | Diffusion MLP, hidden dims [512, 512, 512] (`cfg/adsrl/avoid_m1.yaml`); trained with 20 denoising steps (td20), sampled with DDIM 8 steps. CPU inference. |
| Inputs | Low-dimensional state, obs_dim 4, one conditioning step. No images. |
| Action dim and chunk | 2-d xy deltas, chunk of 4 actions (ta4). |
| K | **K = 8** (DDIM); steps k0 (initial noise) .. k7 (last step). |
| Task | D3IL Avoid: move through three rows of obstacles to a finish line. The target gap g (5, 6, 7 or 8) is the gap passed at level 3. A **cell** = one policy x one target gap (e.g. "m2 g7"). Env `avoiding-m<g>` rewards passing level-3 gap g (+1) and the finish line (+1); after a collision or leaving the corridor the reward is a permanent -0.1 (exp25 note, from D3IL code). |
| Success definition and horizon | Select / guidance / hybrid experiments: **target-gap rate** = fraction of episodes that pass level 3 through gap g (exp21-exp27; paired with the unsteered base on the same episode ids). DSRL (exp25): stochastic success of env `avoiding-m<g>` on 100-episode evals. Horizon: max_episode_steps 100 (`cfg/adsrl/avoid_m1.yaml`); about 20 chunks per episode (`scripts/exp28/compare_figs.py`). "Support" of a cell = the base target-gap rate. |
| Base success, m1 | 400 eps (exp21 job 66005760): gap 5 **25.8 %** (103 eps; 25.75 % in `figures/exp21/avoid_select_nk.csv`), gap 6 **35.5 %** (142 eps), gaps 7 and 8 **0 %** (never visited), collided before level 3 155 eps, collisions 39 %. 32-eps gate: 16 %, collisions 41 %. exp25 lists gap 6 as 36 %. exp27 critic data, 4,000 eps: gaps 5-8 22 / 37 / 0 / 0 %, collisions 41 %. |
| Base success, m2 | 400 eps (exp21-exp24): gap 5 **21 %** (21.25 % in `figures/exp24/aligned_nk.csv`; exp25 lists 18-21 %), gap 6 **3 %**, gap 7 **50 %** (collisions 26.5 %), gap 8 **0 %**. exp27 critic data, 4,000 eps: 20 / 3 / 49 / 0 %, collisions 30 %. |
| Base success, m3 | 400 eps: gap 5 **18.5 %** (collisions 42.5 %), gap 6 **5 %**, gap 7 **1 %**, gap 8 **35 %** (collisions 42.5 %). exp27 critic data, 4,000 eps: 19 / 5 / 1 / 38 %, collisions 39 %. |
| Base success, DSRL envs | exp25: "base ≈ .2-.6" (20-60 %) across the six DSRL cells (not listed per cell). |
| Who ran it | Michael (exp15-exp29). exp21-exp27 Avoid runs on CPU (exp_21 'robomimic Avoid (fork)'; exp_25 Setup, device=cpu); the earlier exp15 Avoid DSRL runs were on GPU (exp_25 'Link between the envs'). Charles's exp14 2-D point-mass toy is a different task and is not in this tab. |

## Headline results
- **Best-of-N: the best step moves later as N grows, under every energy, and k0 collapses at large N.** m1 g5 attractor: best k0 / k2 / k5 / k6 at N = 2 / 4 / 8 / 32, while k0 falls from +52.25 to -24.5 pp (Table 3.1). MC critic of the frozen policy on m1 g5: k0 +73.5 pp at N=4 but +3 pp (71.25 % collisions) at N=64, while k4 keeps +71.75 pp (Table 3.7). The law holds in 15 of 16 DSRL-critic runs and 6 of 6 MC-critic cells (Section 3, Pooled).
- **The MC critic of the frozen policy (no RL) is the best energy on Avoid.** Best gains +74.25 / +64.25 / +78.5 / +49.5 / +81.5 / +56.5 pp on m1 g5 / m1 g6 / m2 g5 / m2 g7 / m3 g5 / m3 g8, at most 5.8 % collisions; at least as good as the best DSRL critic in 4 of 6 cells and within 0.5 pp in the other 2 (Table 3.50).
- **A two-probe rule picks the select step with about 1 pp regret.** Frozen rule on the MC critic: regret 1.0 pp (95 % CI [0.8, 2.2]) vs 5.1 pp for push-cal and 9.7 pp for always-k0 (N <= 16, 24 cell x N pairs); 2.7 / 3.6 / 2.0 pp on the OmniGuide attraction and repulsion energies (Tables 5.9-5.11).
- **Low-support targets: only a late gradient step works, and one late step equals guiding every step.** m2 g8 (support 0 %): k7 +98 pp (2 % collisions), every select 0; m1 g7: k7 +83 pp vs all steps +51 pp (Tables 2.3, 2.5, 5.6).
- **DSRL prefers early steps on every cell, independent of the target.** Stochastic success at 8k env steps: k0 ≈ k2 > k4 >> k6 in 6 of 6 cells (e.g. m1 g5 100 / 94 / 82 / 34 %); early steps are unstable (10 of 12 k0 runs below 20 % at the 12k eval vs 0 of 12 at k4). Select's best step does not predict DSRL's best step (Tables 1.1, 1.4, 1.6, 1.8).
- **Select matches DSRL's success without RL, but needs more rollouts for its critic.** Critic select at the probe-rule step (N=16) reaches 95.5-98.5 % on 5 of 6 cells vs 93-100 % for DSRL at 8k env steps; the critic uses 74k-81k chunks per policy vs 2,000-3,752 chunks (8k-15k env steps at 4 env steps per chunk) for one DSRL run (Tables 5.13, 5.17).

## 1. RL on the noise (DSRL)

Protocol for the step sweeps, Tables 1.1, 1.4, 1.6 and 1.8 (exp25, `exp_25_dsrl_vs_select_2026-12-06.md`): DSRL at a fixed step k in {0, 2, 4, 6}, 2 seeds (1, 2) per arm, 15k env steps (3,752 chunks of 4 env steps) per run, CPU, exp15 hyperparameters (layers 2048 x 3, UTD 20), env `avoiding-m<g>` with its true reward. Metric: stochastic success at 8k env steps (100-episode stochastic evals), mean of 2 seeds. The deterministic eval is not used (degenerate at k0, see "Did not hold"). Window rule = exp15 policy-level step k* = floor(window midpoint) - 1. "Aligned select" = best select step at N=16 with the collision-aware energy (margin .04); "attractor select" = same with the attractor energy (both from exp24, written before the DSRL runs).

### m1 (avoid_d56)

**Table 1.1 - DSRL step sweep on m1: success (%) at 8k env steps by steering step (bold = best step per cell)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, Results table 'DSRL's best step (stochastic success at 8k env steps, mean of 2 seeds)' (success columns) and 'Predictions' table (window rule, select best k). 2 seeds x 100 stochastic eval episodes per arm, mean of seeds; env steps = chunks.

| Cell | k0 (%) | k2 (%) | k4 (%) | k6 (%) | Window rule k | Aligned select best k | Attractor select best k |
|---|---|---|---|---|---|---|---|
| m1 g5 | **100** | 94 | 82 | 34 | k3 | k3 | k5 |
| m1 g6 | **100** | 98 | 90 | 56 | k3 | k2 (seed 1: k3) | k4 (seed 1: k5) |

How to read: both m1 cells rank k0 > k2 > k4 > k6. The window rule (k3) and aligned select (k2-k3) both point later than DSRL's best step.

**Table 1.2 - Earlier DSRL runs on m1 g5 (env `avoiding-m5`)**
Sources per row: exp_15_window_rule_2026-11-24.md, Results §1 table (D3IL Avoid m1 row), §2 and §6; exp_17_libero_pro_2026-12-01.md, '[2026-12-02] Gap study' table (Avoid row); exp_25_dsrl_vs_select_2026-12-06.md, Setup, 'Gate (job 66801315 ...)'. Deterministic evals.

| Source | Arms | Metric | Result |
|---|---|---|---|
| exp15 §1-§2 (one seed; exp25 restates these runs as "GPU, 3 seeds for k0 / k3 / k6") | k0, k2-k4, k6 | env steps to solve; cap | k2-k4 reach 100 % at 12k env steps, k0 at 28k; k6 capped at 80-90 % |
| exp15 §6 | adaptive k vs best fixed k | final success, wall time | adaptive k never beat the best fixed k; costs 1.4-2x the wall time |
| exp17 gap study (2026-12-02) | k0, k3 (window), k6; seeds s1 (exp15) / s2 / s3 | det. success, last eval | k0 100 / 100 / 100; k3 100 / 100 / 100; k6 87-91 %. "tie (saturated)" |
| exp25 gate 66801315 (6k env steps, det.) | k0, k3, k6 on m1 g5; k3 on m1 g6 | det. success after 6k | m1 g5: k0 100, k3 100, k6 40; m1 g6: k3 100 |

How to read: on m1 g5 every step up to k4 eventually solves the task; k6 caps below 100 %. The step only changes speed.

- Stability: m1 g5 k0 seed 1 collapsed at the 12k eval and "stays at 0 at 15k" (exp_25 Results, 'Stability').

**Table 1.3 - DSRL trained on the selection energy instead of the true reward, m1 g6 (prelim., one seed): success (%) at 8k / 12k / 15k env steps (bold = best step at 15k)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, 'Part 2: reward swap' results table (m1 g6 rows). Seed 1 only, stochastic evals (100 eps). The author calls this "suggestive at most".

| Reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | 35 / 0 / 0 | 1 / 57 / 73 | 23 / 80 / **100** | 45 / 40 / 56 |
| collision-aware | 35 / 0 / 0 | 0 / 67 / 54 | 30 / 79 / **90** | 43 / 53 / 42 |

How to read: with an energy reward k4 is best on m1 g6 (the only cell where the prediction "attractor reward -> later best step" held), but the collision-aware reward did not fix the early steps, "contrary to the prediction".

### m2 (avoid_d57)

**Table 1.4 - DSRL step sweep on m2: success (%) at 8k env steps by steering step (bold = best step per cell)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, Results 'DSRL's best step' table and 'Predictions' table (m2 rows); same protocol as Table 1.1.

| Cell | k0 (%) | k2 (%) | k4 (%) | k6 (%) | Window rule k | Aligned select best k | Attractor select best k |
|---|---|---|---|---|---|---|---|
| m2 g5 | 95 | **96** | 93 | 30 | ≈k4 | k1 (seed 1: k1, k0 within 0 pp) | k4 |
| m2 g7 | **100** | 95 | 83 | 56 | ≈k4 | k4 (flat k1-k5) | k4 |

How to read: m2 g7 is a cell where select predicted k4 and DSRL has k0 100 % vs k4 83 %. On m2 g5 k0-k4 are within 3 pp.

- Stability: "both m2 g5 k0 DSRL runs (seeds 1 and 2) collapsed at the 12k eval". At that eval m2 g5 k0 seed 1 has training-episode success 75 % and |a - a_base| jumps from about 1.1 to 1.8, so the actor snapshot really changed (first sentence quoted from exp_26_value_energy_2026-12-07.md, 'Result 2026-12-07 09:10', side observation citing exp25; 75 % and |a - a_base|: exp_25 Results, 'Stability').

**Table 1.5 - DSRL trained on the selection energy, m2 g5 (prelim., one seed): success (%) at 8k / 12k / 15k env steps (bold = best at 8k)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, 'Part 2: reward swap' results table (m2 g5 rows). Seed 1, stochastic evals. "-" = missing in the notes.

| Reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | **94** / 0 / 84 | 93 / 93 / - | 68 / 78 / 72 | 17 / 29 / 33 |
| collision-aware | **98** / 1 / 100 | 91 / 95 / 98 | 72 / 80 / 84 | 19 / 30 / 30 |

How to read: both energies train like the true reward here (k0-k2 best at 8k); k0 again drops at the 12k eval.

### m3 (avoid_d58)

**Table 1.6 - DSRL step sweep on m3: success (%) at 8k env steps by steering step (bold = best step per cell)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, Results 'DSRL's best step' table and 'Predictions' table (m3 rows); same protocol as Table 1.1. Seed-1 m3 runs hit the 5 h limit at about 12-13k env steps (8k values unaffected).

| Cell | k0 (%) | k2 (%) | k4 (%) | k6 (%) | Window rule k | Aligned select best k | Attractor select best k |
|---|---|---|---|---|---|---|---|
| m3 g5 | 92 | **93** | 82 | 29 | ≈k4 | k0 (seed 1: k0) | k7 ("nothing works") |
| m3 g8 | 72 | **76** | 64 | 53 | ≈k4 | k0 | k0 |

How to read: select predicted k0 on both cells and k0 is within 1-4 pp of the best; but the same early preference appears on every cell, so the prediction does not discriminate.

- Stability: seed-1 m3 g8 k0 collapsed (0 % at 12k); seed-1 m3 g5 k0 stayed stable (97 %) (exp_25 Results, 'Stability').

**Table 1.7 - DSRL trained on the selection energy, m3 g5 (prelim., one seed): success (%) at 8k / 12k / 15k env steps (bold = best at 15k)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, 'Part 2: reward swap' results table (m3 g5 rows). Seed 1, stochastic evals.

| Reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | 86 / 61 / 59 | 92 / 80 / 28 | 65 / 71 / **74** | 26 / 28 / 32 |
| collision-aware | 88 / 48 / **100** | 85 / 86 / 80 | 78 / 79 / 76 | 23 / 30 / 35 |

How to read: "One sign of exploitation: on m3 g5 with the attractor, k2 decays from .92 to .28 by 15k; with the collision-aware reward it stays at .80."

### Pooled over m1-m3

**Table 1.8 - DSRL stability at the 12k stochastic eval: runs with success < 20 %, out of 12 runs per step (bold = most stable)**
Source: exp_25_dsrl_vs_select_2026-12-06.md, Results, 'Stability (12k stochastic eval, all 12 runs per step ...)' bullet; STEERING-RESULTS-2026-12-06.md §8. 6 cells x 2 seeds per step; stochastic evals (100 eps).

| Step | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| Runs below 20 % at 12k | 10 / 12 | 5 / 12 | **0 / 12** | **0 / 12** |

How to read: the early, fast steps are unstable; "most recover by 15k" (one, m1 g5 k0 s1, stays at 0). The cause is "unexplained".

- **Step ranking.** DSRL ranks the steps the same in all 6 cells: k0 ≈ k2 > k4 >> k6 at 8k env steps (exp_25 Results 'DSRL's best step'; STEERING-RESULTS-2026-12-06.md §8).
- **Hypothesis "DSRL's best step = aligned select's best step, per task": not supported.** Two cells disagree with select (m2 g7, m1 g5). The written prediction "on m3 g5, m3 g8 and m2 g5, k0 learns at least as fast as k4" holds (92 vs 82, 72 vs 64, 95 vs 93 %; Tables 1.4, 1.6; exp_25 Results) but holds in every other cell too, so it does not discriminate.
- **Window rule.** Its per-policy step (m1 k3, m2 ≈k4, m3 ≈k4) is not DSRL's best: k4 learns more slowly than k0-k2 in 6 of 6 cells. It is right that the preference does not depend on the target, and that k6 caps out.
- **Reward swap** (Tables 1.3, 1.5, 1.7): the prediction held on 1 of 3 cells (m1 g6), one seed.
- Cross-policy window context (exp_17_libero_pro_2026-12-01.md, 'Re-plan (2026-12-01 late)' and '[2026-12-02] Gap study'): the Avoid gap between the Gaussian-null and the window midpoint is 0.8 steps, and the window step ties k0 there ("tie, saturated").
- Compute: gate run ~3.5 cores, 8 GB, ~4.6 env steps/s; in production 8 runs per 28-CPU job ran at ~0.7-1.2 env steps/s, most reaching 15k in 3.8-4.5 h; ~7 runs hit the 5 h limit at ~11-13k (compared at the last env step every run reached). final.pt 548 MB per run (exp_25 Setup 'Evaluation' and 'Gate', Part 2 progress note 2026-12-07 02:20).

## 2. Guidance (gradient)

Protocol for this section (exp21 waves 1-3, exp22 B, exp24, exp26): the energy gradient is added at one step k or a set of steps (k2-4, k6-7, all = k0-k7). The strength λ is calibrated per step to a first-chunk action change of .002 / .004 / .008 env units, so the three columns of each table are the three calibrated strengths, ordered by λ (λ values in brackets). 400 paired episodes per condition, seed 0; gain = target-gap rate minus base, in pp; collisions in % in parentheses. Energies: **attractor** = lateral attractor toward the target-gap centre while y < 0.26 (gap 5: x* = 0.2625), no obstacle term; **collision-aware attractor** = attractor + obstacle term (weight 100) with margin m; **DSRL critic** = E = -Q(s, a) of an exp25 DSRL critic.

### m1 (avoid_d56)

**Table 2.1 - m1 g5, attractor energy: gradient gain (pp) by step and strength (bold = best setting per strength)**
Source: exp_21_redirect_select_2026-12-03.md, 'Avoid results (job 66005760 ...)' table, gradient column (disp .002 / .004 / .008); 400 paired eps per condition, se of the paired difference ~2-3.5 pp; collisions not listed per cell.

| Setting | Action change .002 | .004 | .008 |
|---|---|---|---|
| k0 | +20 | +16 | -6 |
| k1 | +25 | **+18** | +10 |
| k2 | +25 | +8 | **+13** |
| k3 | **+28** | +3 | +4 |
| k4 | +24 | +1 | -13 |
| k5 | +20 | -18 | -24 |
| k6 | -1 | -19 | -26 |
| k7 | -19 | -21 | -26 |
| k2-4 | +3 | -16 | -21 |
| k6-7 | -15 | -20 | -26 |
| all | -9 | -24 | -26 |

How to read: the best gradient on m1 g5 is +28 pp (k3, weakest strength, 44 % collisions per exp_22 'When is select useless?' table), far below select (+69 pp, Table 3.1). Late steps and larger strengths "drive the robot into obstacles (up to 100 % collisions)" (exp_21, bullets under 'Avoid results').

- Gate (32 eps, prelim.; exp_21 'robomimic Avoid (fork)', Gate line): gradient k3 at action change .003: 28 % success, 72 % collisions.
- Collision-aware energy (exp_22 'Results B', paragraph 'Gradient with the obstacle term'): with margin .04 the best gap-5 setting is k6-7 +49 pp (weakest λ); with margins .01 / 0 the best is k3 +36 / +30 pp. "Stronger lambda still crashes at every margin."
- DSRL-critic energy (exp_26 'Gradient with -Q (all 6 runs done 05:20)' table, best over the three strengths; select values: exp_26 'Final results' table): critic trained at k0: best single step k7 +29 pp (18 % collisions), all steps +19 pp; critic trained at k6: best single step k7 +20 pp, all steps +33 pp (22 %). Select on the same critics reaches +72 / +70 pp (Tables 3.4, 3.5).

**Table 2.2 - m1 g6, attractor energy: gradient gain (pp) (collisions %) [λ] by step and strength (bold = best setting per strength)**
`figures/exp24/cost_gain.csv`, panel 'm1 gap 6, attractor energy', family 'gradient' (data: the exp21 wave 2-3 m1 gap-6 runs under exp21/avoid/m6, collected by scripts/exp24/cost_gain_figure.py; exp_24 'Paper figures'), 400 paired eps per condition, seed 0.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| k0 | **+17** (40.75) [5820] | -2.5 (62.75) [15300] | -5.25 (62.25) [67500] |
| k1 | +15.5 (43.25) [4350] | -6.75 (66.25) [12000] | -13 (62) [67500] |
| k2 | +6.75 (50.5) [4920] | -10.75 (69) [14000] | -11.25 (61.25) [59700] |
| k3 | +6.25 (55.5) [6090] | -13.5 (72.25) [14600] | -12.25 (64.75) [54600] |
| k4 | -3 (63.25) [5320] | -10.5 (68.5) [9880] | +1 (55.25) [30700] |
| k5 | -6.5 (67.75) [4020] | -5.5 (59.5) [8340] | +2 (55) [22700] |
| k6 | -20 (77.25) [2770] | -7.25 (64) [5380] | +5.75 (48) [12800] |
| k7 | -33.5 (97) [1490] | +0.75 (62.75) [3000] | **+49.5** (15) [5960] |
| k2-4 | -6.25 (68.5) [2240] | -0.5 (57.25) [6230] | -15.5 (74.25) [17700] |
| k6-7 | -31 (94.25) [1080] | +5.5 (56.75) [1890] | +46.25 (18.25) [3320] |
| all | -21.5 (83) [629] | **+38.75** (23.75) [1340] | +28.75 (35.75) [2370] |

How to read: only k7 at the strongest λ (+49.5 pp, 15 % collisions) and k6-7 (+46.25 pp) work; all steps reach +38.75 pp. exp_21 'Wave 3 results' quotes the same cell as k7 +49, k6-7 +46, all +39 pp; the exp_24 12-cell regime table rounds k7 to +50.

- Collision-aware energy (exp_22 'Results B', paragraph 'Gradient with the obstacle term'): margin .04 best is all steps +42 pp (20 % collisions); margins .01 / 0: k7 +51 / +50, k6-7 +48, all +45 pp ("= no-obstacle k7 +.49"). exp24 aligned-energy gradient (margin .04): best +42 pp (all), "k7 lower" (exp_24 'Gradient and hybrid under the aligned energy, all 4 cells' table).
- Quick check (prelim., 160 eps; exp_22 'Unstated choices', obstacle margin 0.04 "TOO WIDE"): with margin .04 the k7 gradient drops the target rate to 10.6 % (base 37.5 %); margin .04 was declared "TOO WIDE" for gap 6 (corridor ~2 cm).

**Table 2.3 - m1, best gradient per target gap: gain (pp) (collisions %) (bold = best per gap)**
Sources: exp_21 'Avoid results' table (g5) and 'Wave 2 results' / 'Wave 3 results' (g7, g8); figures/exp24/cost_gain.csv m1 gap 6 gradient rows (g6, Table 2.2); exp_22 'When is select useless?' table (g5 collisions); attractor energy; 400 eps per condition.

| Gap (support) | Best single early/middle step | k7 | k6-7 | All steps |
|---|---|---|---|---|
| g5 (25.8 %) | **k3 +28 (44)** | -19 (at .002) | -15 (at .002) | -9 (at .002) |
| g6 (35.5 %) | k0 +17 (40.75) | **+49.5 (15)** | +46.25 (18.25) | +38.75 (23.75) |
| g7 (0 %) | early k ~0 (80-90) | **+83 (18)** at .008 | +79 | +51 |
| g8 (0 %) | 0 | 0 | 0 | 0 (collisions 46-99 % across conditions) |

How to read: on m1 the gradient only wins where the target is rare (g7, never visited by the base); there one k7 step beats guiding every step by 32 pp. Gap 8 ("at the wall") is unreachable by any method.

### m2 (avoid_d57)

**Table 2.4 - m2, best gradient per target gap: gain (pp) (collisions %) (bold = best per gap)**
Sources: exp_21 'Wave 3 results'; exp_22 'When is select useless?' table; exp_24 'Held-out cells, first results (job 66588421)', 'Held-out: m3 g8 gradient and m2 g8 (job 66588445)', the 12-cell regime table and 'Hybrid results, m2 g7 / g8 (job 66626104)'; attractor energy; 400 eps.

| Gap (support) | Best gradient setting | Notes |
|---|---|---|
| g5 (21 %) | **k2 +20 (41)** | "gradient weak (<= +.20 gap 5)"; select reaches +62 pp |
| g6 (3 %) | **k6-7 +35 (37)** | exp22 / exp24 tables; exp21 wave 3 text gives +34 for the same setting (not reconciled) |
| g7 (50 %, held out) | **k7 +16 (34)** at the middle strength | "every other gradient setting is <= +.03 and most are strongly negative, because they collide"; the hybrid job (66626104) re-measures k7 alone at +15 |
| g8 (0 %, held out) | **k7 +98 (2)** = k6-7 +98 (2) | full grid in Table 2.5 |

**Table 2.5 - m2 g8 (held out), attractor energy: gradient gain (pp) (collisions %) [λ] by step and strength (bold = best setting per strength)**
`figures/exp24/cost_gain.csv`, panel 'm2 gap 8, attractor energy', gradient rows (exp24 job 66588445, exp24/heldout/m2/m8; exp_24 'Held-out: m3 g8 gradient and m2 g8'), 400 paired eps per condition.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| k0 | 0 (52.25) [1810] | 0 (71.25) [5320] | 0 (87.25) [59000] |
| k1 | 0 (58.5) [2210] | 0 (71.25) [4650] | +0.5 (87.5) [53900] |
| k2 | 0 (70.25) [2620] | 0 (71.5) [7050] | +0.75 (85.5) [53300] |
| k3 | 0 (67.25) [1790] | 0 (69) [4400] | +2 (91.25) [24300] |
| k4 | 0 (66.75) [2000] | +1.5 (78.25) [5820] | +41 (55.25) [28400] |
| k5 | **+0.25** (74.75) [2480] | **+18.75** (71.25) [7460] | +76.75 (22.75) [25700] |
| k6 | 0 (83) [1010] | **+18.75** (66.75) [3070] | +85 (14) [9340] |
| k7 | 0 (92) [629] | +6.25 (93.25) [1250] | **+98** (2) [2510] |
| k2-4 | 0 (68) [672] | 0 (66) [1510] | 0 (88.25) [4350] |
| k6-7 | 0 (87.75) [383] | +2 (94.5) [787] | **+98** (2) [1670] |
| all | 0 (69.75) [165] | +1 (85) [475] | +59 (41.25) [974] |

How to read: nothing reaches gap 8 at the two smaller strengths (best +18.75 pp); at the strongest λ one k7 step reaches +98 pp with 2 % collisions, while all steps give +59 pp with 41.25 % collisions and k0-k3 stay at about 0 (at most +2 pp) with 85-91 % collisions.

- m2 g5, other energies (exp_24 'Gradient under the aligned energy' and its all-4-cells table; exp_26 'Gradient with -Q' table): collision-aware (margin .04) gradient best k5 +22 pp vs attractor k2 +20 pp; aligned select on the same cell +78 pp (b3:64), +71 pp at N=16. DSRL-critic energy (exp26): critic trained at k0: best single step k3 +20, k7 +6, all +37 pp (30 %); critic trained at k6: best single step k4 +6, k7 +5, all +24 pp (23 %).

### m3 (avoid_d58)

**Table 2.6 - m3 g5, attractor energy: gradient gain (pp) (collisions %) [λ] by step and strength (bold = best setting per strength)**
`figures/exp24/cost_gain.csv`, panel 'm3 gap 5, attractor energy', gradient rows (exp21 wave 3 m3 runs under exp21/avoid/m3/m5, collected by scripts/exp24/cost_gain_figure.py), 400 paired eps per condition, seed 0.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| k0 | +9.5 (40.25) [1350] | +17.25 (56.5) [4970] | -1.5 (78.75) [40700] |
| k1 | **+18.5** (52) [2420] | +14.5 (62.75) [8530] | +17.25 (63) [47700] |
| k2 | +13.75 (58) [2160] | +31.75 (47.5) [6970] | +27.75 (53) [37200] |
| k3 | +10 (64) [1690] | +18.5 (61) [4350] | +22.75 (58.5) [35200] |
| k4 | +6.25 (70.5) [1490] | +16.25 (64) [2840] | **+35.25** (46) [11300] |
| k5 | -2 (76.5) [1130] | +45 (35.75) [3070] | +33.25 (48) [12500] |
| k6 | +5 (70) [851] | +43.5 (37) [1850] | +3.75 (77.75) [6020] |
| k7 | -7.5 (86) [502] | +60.75 (20) [1010] | -6.5 (88) [2000] |
| k2-4 | +7.75 (71.75) [974] | +50.5 (30.25) [2740] | -8.5 (85.75) [6660] |
| k6-7 | -3 (83) [410] | +59.75 (20.75) [657] | +0.5 (81) [1210] |
| all | +1.5 (79.75) [264] | **+61** (20.5) [568] | -3 (84.5) [1040] |

How to read: at the middle strength k7 alone (+60.75 pp, 20 %) equals all steps (+61 pp, 20.5 %); the notes round both to +61. Select with this energy reaches only +18.5 pp (figures/exp21/avoid_select_nk.csv, m3 gap 5, N=2 k0).

**Table 2.7 - m3 g5, collision-aware energy (margin .04): gradient gain (pp) (collisions %) [λ] by step and strength (bold = best setting per strength)**
`figures/exp24/cost_gain.csv`, panel 'm3 gap 5, collision-aware energy', gradient rows (exp24 grad_aligned_0, job 66800230, exp24/grad_aligned/m3/m5), 400 paired eps per condition. k2-4 and k6-7 were not run with this energy.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| k0 | +3 (55.25) [1350] | -2.5 (71.5) [4970] | -2.25 (76.5) [40700] |
| k1 | +1 (56.25) [2420] | +0.25 (70.75) [8530] | +11.75 (65.25) [47700] |
| k2 | +5 (49.5) [2160] | +32 (41.25) [6970] | +20.5 (58.25) [37200] |
| k3 | +11.75 (49) [1690] | +31.5 (40.5) [4350] | +19 (59.75) [35200] |
| k4 | +13.25 (51.25) [1490] | +31.75 (42.25) [2840] | **+36.75** (43) [11300] |
| k5 | +12.25 (44.5) [1130] | +56.75 (19.5) [3070] | +29.5 (50) [12500] |
| k6 | +22.5 (27) [851] | +55.5 (19.5) [1850] | +0.25 (80.75) [6020] |
| k7 | +15 (28) [502] | +49 (28.25) [1010] | -6.5 (87.5) [2000] |
| all | **+34** (16) [264] | **+59.5** (22) [568] | -4.25 (85.75) [1040] |

How to read: the obstacle term does not help the gradient (best all +59.5 pp vs +61 pp without it), while select with the same energy reaches +75.75 pp (Table 3.35).

**Table 2.8 - m3, best gradient per target gap: gain (pp) (collisions %) (bold = best per gap)**
Sources: exp_22 'When is select useless?' table; exp_24 12-cell regime table, 'Held-out m3 gap 7 (job 66588457)', 'Held-out: m3 g8 gradient and m2 g8 (job 66588445)' and the 8-cell hybrid table (k7 +37 at the small λ); attractor energy; 400 eps.

| Gap (support) | Best gradient | Other settings |
|---|---|---|
| g5 (18.5 %) | **k7 +61 (20) = all +61 (20)** | Table 2.6 |
| g6 (5 %) | **all +15 (80)** | "winner gradient (weak)" |
| g7 (1 %, held out) | **k6-7 +19 (80)** | k7 +14 (76), k1 +13 (87); "every gradient setting collides heavily" |
| g8 (35 %, held out) | **k7 +65 (0)** at strengths .004 and .008 (target rate 100 %) | k6 +63 (2); all +63 (0) at .008 but +32 (28) at .004; k7 at the smallest strength +37 (28) |

- m3 g8, collision-aware energy (exp_24 'Gradient and hybrid under the aligned energy, all 4 cells' table): gradient +65 pp (k7, ceiling), same as the attractor; aligned select +51 pp (b0:16).
- m3 g5, DSRL-critic energy (exp_26 'Gradient with -Q' table, seed-2 critics; select best from the same table): critic trained at k0: best single step k7 / k5 +6 pp, all +17 pp (52 %), vs select best +80 pp; critic trained at k6: k7 +1, all +3 pp, vs select best +47 pp.

### Pooled over m1-m3

**Table 2.9 - Cells where gradient wins: one late step vs every step, gain (pp) (bold = better of the two)**
Sources: Tables 2.2, 2.3, 2.5, 2.6, 2.8; exp_24 12-cell regime table and STEERING-RESULTS-2026-12-06.md §1. m1 g6 is a tie with select (+49) in the regime table, not a gradient win; attractor energy; 400 eps per condition.

| Cell | Late single step | All steps |
|---|---|---|
| m1 g6 | **k7 +49.5** | +38.75 |
| m1 g7 | **k7 +83** | +51 |
| m2 g8 | **k7 +98** | +59 |
| m3 g5 | k7 +60.75 | **+61** |
| m3 g8 | **k7 +65** | +63 |

How to read: "Whenever gradient wins, a single late step (k6-k7) is within noise of, or better than, guiding at every step."

**Table 2.10 - Does the collision term help the gradient? Best gradient gain (pp) per energy, 4 cells (bold = best gradient per cell)**
Source: exp_24 'Gradient and hybrid under the aligned energy, all 4 cells (grad_aligned_1 done 2026-12-07 01:30)' table (all four columns); 400 eps per cell; aligned select for reference.

| Cell | Attractor: best gradient | Collision-aware (.04): best gradient | Collision-aware select (reference) |
|---|---|---|---|
| m1 g6 | **+50 (k7)** | +42 (all) | +61 (b4:64) |
| m2 g5 | +20 (k2) | **+22 (k5)** | +78 (b3:64) |
| m3 g5 | **+61 (all / k7)** | +60 (all; k5 +57, k7 +49) | +76 (b2:64) |
| m3 g8 | **+65 (k7)** | **+65 (k7)** | +51 (b0:16) |

How to read: "The collision term never helps the gradient family (4 cells)" (STEERING-RESULTS-2026-12-06.md §7); with the aligned energy select beats every gradient setting in 3 of 4 cells (m3 g8: k7 at ceiling).

- **Gradient on a learned critic is weak** (exp_26 'Final results', verdict 3; 'Gradient with -Q' table): <= +37 pp in all 6 (policy, critic) runs; select on the same critic beats it by +24 to +63 pp (corrected 2026-12-07 from "+.4-.6").

## 3. Best-of-N (select)

Protocol for this section: branch-and-select `b<k>:N` = at step k draw N candidates (re-noised at k and denoised to the end), score each finished chunk with the energy and execute the lowest-energy one; one selection per chunk. 400 paired episodes per condition (same episode ids as the base), seed 0 unless stated; se of the paired difference ~2-3.5 pp. Gain = target-gap rate minus base, in pp; collisions (% of episodes) in parentheses where the source has them. In every k x N grid, **bold = best step k in that N column**. Energies: **attractor** (no obstacle term); **collision-aware attractor** = attractor + obstacle term (weight 100) with margin m (m = 0 is the plain attractor in `margin_sweep.csv`); **DSRL critic** = -Q(s, a) of an exp25 DSRL critic trained at k0 (broad action data) or at k6 (narrow) (seed-1 critics for m1 / m2, seed-2 critics for m3; exp26); **MC critic of the frozen policy** = Q fitted on 4,000 frozen-policy episodes (outcome labels, 5-MLP bootstrap ensemble), energy -(mean - β·std) of the logit, β = 0 or 1 (exp27). Protocol sources: exp_21_redirect_select_2026-12-03.md (branch-and-select design; se in 'Avoid results'), exp_22_step_estimator_2026-12-04.md ('Part B': obstacle term w 100), exp_26_value_energy_2026-12-07.md ('Setup', critic seeds), exp_27_base_critic_2026-12-07.md ('Design', 'Runs').

### m1 (avoid_d56)

#### m1 gap 5 (base 25.75 %)

**Table 3.1 - m1 g5, attractor energy: select gain (pp) by step k and N (bold = best k per N)**
`figures/exp21/avoid_select_nk.csv` (exp21 waves 1-3, jobs 66005760 and later), 400 paired eps per cell; collisions not in the CSV.

| Step k | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=32 |
|---|---|---|---|---|---|---|---|---|
| k0 | **+52.25** | +53.5 | +32.75 | +3.25 | -4.5 | -15 | -18.5 | -24.5 |
| k1 | +48.75 | **+65** | +66 | +52.5 | +44 | +15.75 | +5.5 | -11 |
| k2 | +45.25 | +64.5 | **+69** | +62 | +54.25 | +37.75 | +30 | +4.5 |
| k3 | +42.25 | +62 | +68.5 | **+68.25** | +63 | +55.25 | +43.75 | +25.5 |
| k4 | +35 | +56.25 | +65.75 | +67.75 | +67.5 | +63 | +59.25 | +44.25 |
| k5 | +26.25 | +43.25 | +52.5 | +66 | **+68.5** | **+67.5** | **+66** | +58.25 |
| k6 | +13.75 | +24.75 | +33.25 | +42.25 | +45.75 | +55 | +59.25 | **+62.25** |
| k7 | +4.5 | +8.25 | +10 | +13.25 | +15 | +18.25 | +19.75 | +23.25 |

How to read: the best step moves k0 -> k1 -> k2 -> k3 -> k5 -> k6 as N grows from 2 to 32, and k0 turns negative from N=8 on. At its best (k2-k3, N=4) select reaches a 94.8 / 94.3 % target rate with ~5 % collisions vs 39 % for the base (exp_21_redirect_select_2026-12-03.md, section 'Avoid results', job 66005760); at N=16 k0 has 93 % collisions (exp_21, section 'Wave 2 results') and at N=32 k0 99 % (exp_22_step_estimator_2026-12-04.md, section 'Ground truth').

**Table 3.2 - m1 g5, collision-aware energy: best step and gain (pp) (collisions %) per N and margin (bold = best energy per row)**
N=2 / 16 / 32: exp_24_iterated_select_2026-12-06.md, section 'Collision-aware select N-scan, Avoid m1 gap 5' (job 66586319) and `margin_sweep.csv` (N=16); N=4 / 8 and the k0 at N=8 row: exp_22_step_estimator_2026-12-04.md, section 'Results B and commitment curves', collision-aware table; margin .02: exp_24, section 'Prospective probe-rule test: obstacle margin .02' (jobs 66670336 / 66670348 / 66670351). The attractor column matches figures/exp21/avoid_select_nk.csv at the notes' precision except N=32, where the CSV gives +62.25 and the exp24 N-scan table +.63 (both kept). 400 eps per cell.

| N | Attractor only | Margin 0 (w 100) | Margin .01 | Margin .02 | Margin .04 |
|---|---|---|---|---|---|
| 2 | k0 +52 | - | **k0 +53 (19)** | - | k0 +38 (28) |
| 4 | k2 +69 | k2-3 +69 (5) | **k2 +70 (4)** | - | k1 +63 (9) |
| 8 | k5 +69 | k5 +69 (6) | k4-5 +69 (5) | **k3 +72 (2)** | k2-3 +71 (3) |
| 16 | k5 +66 (8.25) | - | k5 +68.25 (6) | k4 +71.5 (2.75) | **k3 +71.75 (2.5)** |
| 32 | k6 +62.25 (exp24 note: +63) | - | k6 +63 (11) | - | **k4 +71 (3)** |
| k0 at N=8 | -4.5 (79) | -4 (78) | +3 (71) | - | +36 (38) |
| k0 at N=16 | -18.5 (92.75) | - | -18.25 (92.5) | -12.75 (87) | -3.75 (78) |

How to read: a wider margin moves the best step earlier (k5 -> k3 at N=16) and lifts the best gain from +66 to +72 pp; k0 still collapses at large N under every margin.

**Table 3.3 - m1 g5, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k5 | +66 | 8.25 | -18.5 | 92.75 |
| 0.01 | k5 | +68.25 | 6 | -18.25 | 92.5 |
| 0.02 | k4 | +71.5 | 2.75 | -12.75 | 87 |
| 0.04 | k3 | +71.75 | 2.5 | -3.75 | 78 |

**Table 3.4 - m1 g5, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk.csv` (exp26, seed-1 critic), 400 eps per cell, seed-0 rollouts.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+29.25** (15.25) | **+53.5** (6.25) | +46.5 (7) | +30.25 (10.75) | +41.75 (15.25) | +50.5 (19.25) |
| k1 | +22.5 (14.75) | +50.5 (4.75) | **+65.5** (1) | +64 (1.25) | +57.25 (4.75) | +60.75 (9) |
| k2 | +19.75 (17) | +47.25 (5.25) | +62.5 (1.5) | **+69** (1.25) | +70.5 (1.25) | +68.25 (4.75) |
| k3 | +17.25 (19.5) | +42 (6.25) | +56.5 (1.5) | +66.75 (0.5) | **+71** (0.75) | **+72** (1.25) |
| k4 | +12.75 (24.75) | +32.5 (11.75) | +46 (5.5) | +58.75 (4) | +65.25 (1.75) | +68.75 (1) |
| k5 | +8.5 (28.25) | +20.5 (19.5) | +29.75 (13.75) | +38.5 (10) | +47.5 (6.5) | +54.25 (2.5) |
| k6 | +2 (32.5) | +7.25 (27.75) | +9.5 (27) | +15.5 (19.5) | +22 (17.5) | +23 (14.75) |
| k7 | +0.5 (37) | +2.5 (34) | +3.75 (32.5) | +3.25 (33.25) | +4.5 (31.25) | +6 (29.5) |

**Table 3.5 - m1 g5, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.4.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+34.25** (16.5) | +56.25 (13) | +40 (34.25) | +14 (60.25) | +15.25 (59) | +23.25 (51) |
| k1 | +31.25 (13) | **+60.75** (3) | **+69.75** (4) | +61.25 (12.75) | +45 (29.25) | +27.25 (47) |
| k2 | +28.75 (15.75) | +60 (3.5) | +69.5 (3.75) | +65.25 (9) | +56.25 (18) | +39 (35.25) |
| k3 | +25.75 (19.75) | +54 (6.5) | +68.75 (2) | +68.75 (5.25) | +62 (12.25) | +52.25 (22) |
| k4 | +17.5 (23.25) | +42.5 (11.5) | +60.5 (5) | **+69.5** (3) | **+68** (5.75) | **+66** (8.25) |
| k5 | +13 (28.75) | +28 (20) | +45.25 (10.25) | +59.75 (7) | +67.5 (3.75) | +65.75 (5.75) |
| k6 | +6.5 (30.5) | +12 (28.5) | +20.25 (23.25) | +29.25 (19.75) | +36 (17.25) | +44.5 (11.75) |
| k7 | +0.75 (38) | +4.5 (32.5) | +4.75 (32.5) | +6.25 (32.25) | +6.75 (30.5) | +9.25 (28.25) |

How to read: the narrow-data k6 critic is exploited sooner at k0 (+56.25 pp at N=4 -> +23.25 pp, 51 % collisions at N=64) than the k0 critic (+50.5 pp at N=64); best overall +72 pp (k0 critic, k3) and +70 pp (k6 critic, k1 / k4). The k0 critic dips to +30.25 pp at N=16 and recovers (noted irregularity).

**Table 3.6 - m1 g5, critic-seed replicate: k0 gain (pp) by N for two critic seeds (bold = best step overall)**
exp_26_value_energy_2026-12-07.md, section 'Result 2026-12-07 09:10: critic-seed replicate' (e26-m1s2), 400 eps per cell; seed-1 rows are the Table 3.4 / 3.5 k0 rows at the notes' precision.

| Critic | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 (coll. %) | Best step N=2 -> N=64 | Best gain (pp) |
|---|---|---|---|---|---|---|---|---|
| trained at k0, seed 1 | +29 | +54 | +47 | +30 | +42 | +51 (19) | k0 -> k3 | **+72** |
| trained at k0, seed 2 | +17 | +28 | +45 | +60 | +55 | +52 (23) | k0 -> k1 | +60 |
| trained at k6, seed 1 | +34 | +56 | +40 | +14 | +15 | +23 (51) | k0 -> k4 | +70 |
| trained at k6, seed 2 | +33 | +61 | +61 | +46 | +24 | -1 (75) | k0 -> k4 | +71 |

**Table 3.7 - m1 g5, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (exp27, job 66933429), 400 eps per cell; critic on 4,000 m1 episodes (73,828 chunks), validation AUC .877.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+57.5** (14.25) | **+73.5** (0.75) | +69.5 (4.75) | +60.25 (14) | +34.25 (40) | +3 (71.25) |
| k1 | +51.25 (19.5) | **+73.5** (0.75) | +73.75 (0.5) | +73.25 (1) | +71.25 (3) | +62.75 (11.5) |
| k2 | +47 (22.5) | +72.25 (2) | +74 (0.25) | +73.5 (0.75) | +71.5 (2.75) | +64 (10.25) |
| k3 | +41 (25.5) | +70.75 (3.5) | **+74.25** (0) | **+74** (0.25) | +71.5 (2.75) | +67.5 (6.75) |
| k4 | +34.5 (28.75) | +66.5 (7.25) | +74 (0.25) | +73.75 (0.5) | **+73** (1.25) | **+71.75** (2.5) |
| k5 | +24.75 (35.25) | +52.5 (18.25) | +69.25 (5) | +72 (2.25) | +72.5 (1.75) | +70.75 (3.5) |
| k6 | +14.75 (34.25) | +31.75 (31) | +45.25 (26) | +59.75 (13.25) | +64 (10) | +68.5 (5.75) |
| k7 | +3.75 (38.5) | +8.5 (36.75) | +13 (35.75) | +16.25 (36.25) | +20.5 (34.75) | +23.75 (35.25) |

**Table 3.8 - m1 g5, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.7.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+57.75** (14) | +73.25 (1) | +72 (2.25) | +67.75 (6.5) | +57.5 (16.75) | +33.25 (41) |
| k1 | +51.25 (19.5) | **+73.5** (0.75) | +73.75 (0.5) | +73.5 (0.75) | +73 (1.25) | +72 (2.25) |
| k2 | +46.5 (23.5) | +72.75 (1.5) | **+74.25** (0) | +73.75 (0.5) | **+73.5** (0.75) | +71.5 (2.75) |
| k3 | +41 (26) | +70 (4.25) | **+74.25** (0) | **+74** (0.25) | **+73.5** (0.75) | +72.25 (2) |
| k4 | +34.75 (28.75) | +65.5 (7.75) | +73.5 (0.75) | **+74** (0.25) | **+73.5** (0.75) | **+72.5** (1.75) |
| k5 | +25.25 (33.75) | +53 (17) | +67.75 (6.5) | +72 (2.25) | +73.25 (1) | +72 (2.25) |
| k6 | +15 (33.5) | +29.25 (33.75) | +43.75 (27.25) | +60 (13.25) | +64.25 (9.5) | +68.25 (6) |
| k7 | +4.75 (37) | +7.75 (37.75) | +12.5 (36) | +15.5 (37.25) | +20.25 (35.5) | +24 (35) |

How to read: k0 peaks at N=4 (+73.5 pp) and collapses to +3 pp (71.25 % collisions) at N=64 with β = 0; β = 1 keeps k0 at +33.25 pp. The best step moves k0 -> k4 from N=2 to N=64; collisions at the best cell 0 %.

#### m1 gap 6 (base 35.5 %)

**Table 3.9 - m1 g6, attractor energy: select gain (pp) (collisions %) by step k and N (bold = best k per N)**
`figures/exp24/cost_gain.csv` (exp21 waves 2-3 grid plus N=64), 400 eps per cell.

| Step k | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|---|---|---|
| k0 | +30 (29.75) | +30 (34.25) | +13.25 (50) | -8.25 (72.25) | -11.5 (74.75) | -3 (66.75) | +6.25 (58.25) | +14 (50.5) | +1.75 (62.75) |
| k1 | **+37** (20.5) | **+42.5** (20) | +45.25 (18.25) | +36.25 (28) | +29.75 (34.75) | +2.75 (61.5) | -5.5 (70) | -8.5 (72.75) | +3.75 (60.75) |
| k2 | +34.25 (20.25) | +41 (21) | **+46.5** (16.5) | +45.75 (18.25) | +38.5 (26) | +22.75 (41.5) | +15.5 (49) | -4.75 (69.25) | -9.25 (73.75) |
| k3 | +28.25 (24.75) | +36.5 (23.75) | +43.75 (19.5) | **+49.25** (14.25) | +46 (18.25) | +39.5 (24.75) | +28.5 (35.75) | +7.75 (56.75) | -10 (74.5) |
| k4 | +21 (30.75) | +30.5 (28.5) | +36.5 (26) | +41.75 (21.5) | **+49.25** (14.5) | **+45.25** (19.25) | **+42.25** (22.25) | +27 (37.5) | +5 (59.5) |
| k5 | +13 (35.5) | +23 (30.25) | +25.25 (31.25) | +32.5 (28.5) | +35.5 (25.75) | +39.25 (23.75) | +40.25 (23.75) | **+38** (26.5) | +26.25 (38.25) |
| k6 | +6.5 (38.5) | +11 (37) | +14.75 (35.25) | +17 (34.75) | +17.75 (34.75) | +20.75 (34.5) | +24 (31.75) | +26.75 (33.5) | **+31.5** (31.5) |
| k7 | +4 (38) | +4.5 (38.5) | +6 (36.25) | +6.25 (37.25) | +7.25 (36.5) | +8.75 (36.25) | +9 (35.25) | +9.75 (35.75) | +12 (35) |

How to read: best k1 -> k2 -> k3 -> k4 -> k5 -> k6 as N grows 2 -> 64; the best gain peaks at +49.25 pp (N=6-8) and falls at larger N.

**Table 3.10 - m1 g6, collision-aware energy (margin .04): select gain (pp) by step k and N (bold = best k per N)**
`figures/exp24/aligned_nk.csv` (exp24 aligned-energy test, job 66635163), 400 eps per cell; collisions not in the CSV.

| Step k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | +25 | +39.75 | +36.5 | +41.5 |
| k1 | **+28.25** | **+48.25** | +54.75 | +50.25 |
| k2 | +25 | +41.5 | **+56** | **+58.75** |
| k3 | +19 | +34.5 | +50 | +58.25 |
| k4 | +10.25 | +24 | +41.5 | +51 |
| k5 | +6.25 | +13.75 | +25.25 | +31.75 |
| k6 | +4.5 | +6 | +11 | +14 |
| k7 | +2.25 | +2.75 | +4.5 | +4.75 |

**Table 3.11 - m1 g6, best step and gain (pp) (collisions %) per N and energy (bold = best energy per row)**
exp_24_iterated_select_2026-12-06.md sections 'Aligned-energy test, m1 g6' (job 66635163), 'Results, 2026-12-07 early morning' large-N table (jobs 66800128 / 66800142 / 66800175) and 'Prospective probe-rule test: obstacle margin .02'; exp_22_step_estimator_2026-12-04.md 'Results B and commitment curves' (margins 0 / .01 at N=4 / 8); k0 at N=16 row: figures/exp24/margin_sweep.csv; 400 eps per cell.

| N | Attractor only | Margin 0 (w 100) | Margin .01 | Margin .02 | Margin .04 | Margin .06 |
|---|---|---|---|---|---|---|
| 2 | **k1 +37** | - | - | - | k1 +28 | k2 +11 |
| 4 | k2 +46 | k1-2 +49 (14) | **k1 +56 (9)** | - | k1 +48 (14) | k1 +12 |
| 8 | k4 +49 (14) | k4 +51 (14) | k4 +56 (7) | **k3 +62 (2)** | k2 +56 (7) | k1 +22 |
| 16 | k4 +42 (22) | - | - | **k4 +62 (2)** | k2 +59 (5) | k1 +26 (28) |
| 32 | k5 +38 (27) | - | - | - | **k3 +59 (5)** | - |
| 64 | k6 +32 (32) | - | - | - | **k4 +61 (4)** | - |
| k0 at N=16 | +6.25 (58.25) | - | - | +25.75 (38.75) | +41.5 (22.5) | +10.25 (25.75) |

How to read: the written prediction (best step at N=16 earlier than k4 with the aligned energy) holds: k4 -> k2. Margin .06 is "too wide on m1 g6: it closes the corridor of gap 6". With margin .04, k0 keeps rising to N=64 (+42 -> +54 -> +59 pp at N = 16 / 32 / 64) while the best step still moves k2 -> k4.

**Table 3.12 - m1 g6, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k4 | +42.25 | 22.25 | +6.25 | 58.25 |
| 0.02 | k4 | +62.25 | 2.25 | +25.75 | 38.75 |
| 0.04 | k2 | +58.75 | 5.25 | +41.5 | 22.5 |
| 0.06 | k1 | +25.75 | 28.5 | +10.25 | 25.75 |

- Seed-1 replicate (exp_24_iterated_select_2026-12-06.md, section 'Seed-1 replicate', jobs 66670511 / 66670525 / 66670565): attractor best k at N = 2 / 4 / 8 / 16 is k0 / k2 / k3 / k5 (seed 0: k1 / k2 / k4 / k4), N=16 best +37 pp (seed 0 +42); margin .04 best k is k1 / k1 / k2 / k3, N=16 best +57 pp (4 %) (seed 0 +59 (5)).

**Table 3.13 - m1 g6, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk_second.csv` (exp26 second gap, job e26-m1g6 66872979, seed-1 critic), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +30.5 (14.5) | **+52.5** (4.5) | +56.75 (6.25) | +52 (12.25) | +38.75 (25.5) | +26.25 (38.25) |
| k1 | **+34** (11.75) | +52.25 (5) | **+61.75** (2.25) | **+62.75** (1.75) | +58.5 (6) | +59.25 (5.25) |
| k2 | +29 (15.75) | +50 (3.5) | +61 (2.5) | +62 (1.75) | +61 (3.5) | +60.25 (4.25) |
| k3 | +24.25 (18.75) | +45.5 (8.75) | +57.25 (2) | +61.25 (1.75) | **+62.25** (2.25) | **+61.75** (2.75) |
| k4 | +16 (22.75) | +36.75 (9.5) | +50.75 (3.75) | +55.75 (3) | +61 (1.5) | +60.25 (3.25) |
| k5 | +7.5 (29) | +20.25 (17.75) | +30.75 (11.5) | +42.25 (7.75) | +47 (6.25) | +51.75 (6) |
| k6 | +4.5 (30.25) | +10.5 (24) | +12.75 (22.5) | +19 (15) | +20.25 (16.75) | +25 (14.75) |
| k7 | +1.25 (38.5) | +2.75 (35.75) | +3.5 (33.5) | +4.5 (32.75) | +3.5 (33.25) | +5.25 (33.25) |

**Table 3.14 - m1 g6, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.13.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+37.75** (16.75) | +43.75 (18.5) | +40.25 (24.25) | +34 (30.5) | +19.5 (45) | +5 (59.5) |
| k1 | +35 (16) | **+53.5** (8.75) | +57.25 (7.25) | +58.5 (6) | +58 (6.5) | +53.25 (11.25) |
| k2 | +35 (18.25) | +53 (8) | **+59.5** (5) | +59.75 (4.75) | +59.5 (5) | +57 (7.5) |
| k3 | +30.25 (20.25) | +49 (10.75) | +59.25 (4.25) | **+60.5** (3.75) | +60.25 (4.25) | **+60.5** (4) |
| k4 | +23.25 (23.25) | +44 (11) | +55 (7.25) | +59.5 (3) | **+60.5** (3.75) | +60 (4.5) |
| k5 | +11.75 (29.75) | +26 (23.25) | +39 (14) | +48.5 (7.25) | +54.5 (5.75) | +57 (5.25) |
| k6 | +5.25 (33.75) | +12.75 (30.25) | +21 (24.75) | +27 (21.5) | +32.75 (18) | +38.5 (12.75) |
| k7 | +2.25 (37.25) | +4.5 (36.25) | +4.75 (36.75) | +7 (34.25) | +10.5 (29.75) | +11 (30.5) |

How to read: best +62.75 pp (k0 critic) and +60.5 pp (k6 critic) vs +59-61 pp for the collision-aware energy (exp_26, section 'Result 2026-12-07 14:25' table); the k6 critic's k0 falls to +5 pp (59.5 % collisions) at N=64.

**Table 3.15 - m1 g6, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (job 66933481), 400 eps per cell; critic validation AUC .867.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +49 (14) | +58 (6.75) | +55.5 (9) | +52.5 (12.5) | +42 (26) | +19 (53.25) |
| k1 | **+52.25** (11.25) | +61 (3.5) | +62 (2.5) | +62.25 (2.25) | +60.5 (5) | +55.5 (14) |
| k2 | +49 (12.75) | +61.5 (3) | +62.75 (1.75) | +60.75 (3.75) | +61.5 (3.75) | +59 (6.75) |
| k3 | +46.25 (14.75) | **+62** (2.5) | **+63.75** (1) | +63.25 (1.75) | +62.5 (2.25) | +62.25 (3.25) |
| k4 | +39.25 (20) | +59.5 (5) | +63.25 (1.25) | **+63.75** (1) | +62.75 (2) | +63.75 (1.5) |
| k5 | +28.25 (28) | +50.25 (12.5) | +58.5 (6.25) | +62.5 (2) | **+64.25** (0.25) | **+64** (1.25) |
| k6 | +16.25 (35.25) | +32.25 (25) | +43 (19) | +47.25 (16.25) | +53.25 (11.25) | +57.75 (7) |
| k7 | +5.5 (37.75) | +10.75 (36.75) | +15 (35.75) | +19.75 (32.25) | +22.75 (30.75) | +25.25 (30.25) |

**Table 3.16 - m1 g6, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.15.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +51.25 (11.75) | +57.25 (7.5) | +55.5 (9) | +55.75 (9.25) | +54.25 (14) | +46.5 (26.75) |
| k1 | **+52.25** (10.5) | +61.5 (3) | +62 (2.5) | +62.25 (2.5) | +62.75 (3.5) | +62 (6.75) |
| k2 | +49.5 (12) | **+62** (2.5) | +62.75 (2) | +63 (1.5) | +62.25 (2.5) | +62.5 (4) |
| k3 | +45.75 (15.25) | **+62** (2.5) | +62.75 (1.75) | +63 (1.75) | +62.25 (2.25) | +61 (4.75) |
| k4 | +38.5 (21) | +59.5 (5) | **+63.25** (1.25) | +63 (1.5) | +62.5 (2.5) | +62.75 (2) |
| k5 | +28.25 (27.25) | +51 (12.5) | +59.5 (5) | **+63.25** (1.5) | **+63.5** (1) | **+63.75** (1) |
| k6 | +16 (36.5) | +31.75 (25.25) | +42.75 (19.75) | +47.25 (17) | +53.5 (10.75) | +56.75 (7.75) |
| k7 | +6.75 (37) | +10.75 (37) | +14.75 (36.75) | +18.5 (33.25) | +21.75 (31.5) | +24 (31.5) |

How to read: best +64.25 pp (k5, N=32), collisions 0.3 % at the best cell (`summary.txt`); k0 at N=64 is +19 pp with β = 0 and +46.5 pp with β = 1 (DSRL k0 critic: +26.25 pp).

#### m1 gap 7 and gap 8 (base 0 %)
- Gap 7: every select condition has |gain| <= 5 pp (exp21 wave 3); best select 0 (exp22 support table).
- Gap 8: every select condition (N 2-16, k0-k7) reaches gap 8 in 0 / 400 episodes (exp21 wave 2).

### m2 (avoid_d57)

#### m2 gap 5 (base 21.25 %)

**Table 3.17 - m2 g5, attractor energy: select gain (pp) by step k and N (bold = best k per N)**
`figures/exp21/avoid_select_nk.csv` (exp21 wave 3), 400 eps per cell. N=32 / 64 are in Table 3.20.

| Step k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | **+27** | **+47.5** | +38.75 | +9 |
| k1 | +21.75 | +44 | +56.25 | +40.75 |
| k2 | +20.25 | +43.75 | +60.75 | +54.75 |
| k3 | +14.5 | +37.25 | **+62** | +59.75 |
| k4 | +12.25 | +29.25 | +54.5 | **+61.5** |
| k5 | +6 | +17.25 | +33 | +51.25 |
| k6 | +2 | +6.75 | +12.25 | +21 |
| k7 | +0.5 | -0.75 | 0 | +1 |

**Table 3.18 - m2 g5, collision-aware energy (margin .04): select gain (pp) by step k and N (bold = best k per N)**
`figures/exp24/aligned_nk.csv` (job 66635159), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | **+23.75** | **+43** | **+62** | +68 |
| k1 | +15.25 | +31.5 | +49.25 | **+70.5** |
| k2 | +15.25 | +25.25 | +43.75 | +65.5 |
| k3 | +9.25 | +21.25 | +42 | +65 |
| k4 | +7 | +16.5 | +27 | +51.5 |
| k5 | +3.75 | +7.25 | +12.5 | +26.25 |
| k6 | +1 | +3.5 | +7 | +11.75 |
| k7 | -0.25 | -2.75 | -1.25 | -1.25 |

**Table 3.19 - m2 g5, best step and gain (pp) (collisions %) per N and energy (bold = best energy per row)**
exp_24_iterated_select_2026-12-06.md sections 'Aligned-energy test, m2 g5' (job 66635159, "prediction CONFIRMED"), 'Results, 2026-12-07 early morning' large-N table and 'Prospective probe-rule test: obstacle margin .02'; k0 at N=16 row: figures/exp24/margin_sweep.csv; 400 eps per cell.

| N | Attractor only | Margin .02 | Margin .04 | Margin .06 |
|---|---|---|---|---|
| 2 | **k0 +27** | - | k0 +24 | k0 +24 |
| 4 | **k0 +47** | - | k0 +43 | k0 +39 |
| 8 | k3 +62 (14) | **k0 +65 (11)** | k0 +62 (8) | k1 +47 |
| 16 | k4 +61 (16) | **k2 +76 (3)** | k1 +70 (4) | k1 +65 (5) |
| 32 | k5 +55 (21) | - | **k2 +77 (1)** | - |
| 64 | k5 +51 (28) | - | **k3 +78 (0)** | - |
| k0 at N=16 | +9 | +59 | +68 | +47 |

How to read: with the aligned energy the best step at N=16 moves from k4 to k1 and k0 rises from +9 to +68 pp; but k0 then falls with N (+68 -> +48 -> +24 pp, collisions 9 -> 31 -> 55 % at N = 16 / 32 / 64).

**Table 3.20 - m2 g5, all four energies to N=64: best step, best gain (pp), k0 gain (pp) and k0 collisions (%) per N**
`figures/exp26/energy_law.csv` (seed 0, same 400 episodes for every energy); DSRL critics are seed 1.

| Energy | N | Best k | Best gain (pp) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| attractor | 2 | k0 | +27 | +27 | 25.25 |
| attractor | 4 | k0 | +47.5 | +47.5 | 26 |
| attractor | 8 | k3 | +62 | +38.75 | 38.75 |
| attractor | 16 | k4 | +61.5 | +9 | 69.75 |
| attractor | 32 | k5 | +55 | -8.25 | 87 |
| attractor | 64 | k5 | +51.25 | -18 | 96.75 |
| collision-aware | 2 | k0 | +23.75 | +23.75 | 20.5 |
| collision-aware | 4 | k0 | +43 | +43 | 15.75 |
| collision-aware | 8 | k0 | +62 | +62 | 7.75 |
| collision-aware | 16 | k1 | +70.5 | +68 | 9 |
| collision-aware | 32 | k2 | +76.75 | +47.75 | 31 |
| collision-aware | 64 | k3 | +78 | +23.75 | 55 |
| DSRL critic (trained at k0) | 2 | k1 | +32.75 | +30.5 | 23.25 |
| DSRL critic (trained at k0) | 4 | k0 | +57.5 | +57.5 | 13.75 |
| DSRL critic (trained at k0) | 8 | k2 | +60.75 | +56 | 18.75 |
| DSRL critic (trained at k0) | 16 | k2 | +54 | +53.5 | 24.25 |
| DSRL critic (trained at k0) | 32 | k1 | +40.5 | +35.25 | 43 |
| DSRL critic (trained at k0) | 64 | k1 | +27.5 | +27 | 51.75 |
| DSRL critic (trained at k6) | 2 | k1 | +33.75 | +32.25 | 14.25 |
| DSRL critic (trained at k6) | 4 | k1 | +66.75 | +66 | 6.25 |
| DSRL critic (trained at k6) | 8 | k1 | +76.25 | +69.75 | 8.25 |
| DSRL critic (trained at k6) | 16 | k1 | +76 | +67.75 | 10.75 |
| DSRL critic (trained at k6) | 32 | k3 | +75.5 | +63.75 | 14.75 |
| DSRL critic (trained at k6) | 64 | k2 | +76.75 | +53.75 | 25 |

How to read: under every energy k0's gain peaks and then falls; the peak N orders the energies by how easily they are exploited (attractor N=2-4, DSRL critic N=4-8, collision-aware N=16) (exp_26, section 'Cross-energy summary figure').

**Table 3.21 - m2 g5, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k4 | +61.5 | 16 | +9 | 69.75 |
| 0.02 | k2 | +75.5 | 3.25 | +58.75 | 19.25 |
| 0.04 | k1 | +70.5 | 3.5 | +68 | 9 |
| 0.06 | k1 | +65.25 | 5.25 | +47.5 | 24.75 |

- Seed-1 replicate (exp_24, section 'Seed-1 replicate'): attractor best k k0 / k0 / k2 / k4 (N 2 / 4 / 8 / 16), N=16 best +63 pp (seed 0 +61); margin .04 k0 / k0 / k0 / k1, +72 pp (4 %) (seed 0 +70 (4)).

**Table 3.22 - m2 g5, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk.csv` (seed-1 critic), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +30.5 (23.25) | **+57.5** (13.75) | +56 (18.75) | +53.5 (24.25) | +35.25 (43) | +27 (51.75) |
| k1 | **+32.75** (22.75) | +57.25 (14) | +58.25 (15) | +53.25 (23) | **+40.5** (36.5) | **+27.5** (51) |
| k2 | +28.5 (19.25) | +55.5 (14.25) | **+60.75** (11.5) | **+54** (18.75) | **+40.5** (36) | +21.5 (55.5) |
| k3 | +23.75 (19.25) | +48.25 (15.5) | +54.5 (16.5) | +45.75 (23.75) | +36 (38.5) | +23.25 (52) |
| k4 | +15 (19.5) | +35.25 (20.75) | +41.75 (20.25) | +43.75 (21) | +35 (29.25) | +18.25 (47.5) |
| k5 | +8.25 (21) | +19.75 (18.25) | +28.75 (17.5) | +29.5 (21) | +24.5 (27.25) | +16 (33.5) |
| k6 | +2.5 (24) | +9 (21) | +10.75 (22.5) | +13 (23.5) | +10.5 (23.5) | +11.25 (25.25) |
| k7 | +0.75 (24.25) | +0.25 (26) | +0.75 (27.5) | +2.25 (25.5) | +2.5 (25) | +2.25 (27.25) |

**Table 3.23 - m2 g5, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.22.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +32.25 (14.25) | +66 (6.25) | +69.75 (8.25) | +67.75 (10.75) | +63.75 (14.75) | +53.75 (25) |
| k1 | **+33.75** (10.75) | **+66.75** (4.75) | **+76.25** (1.75) | **+76** (2) | +74 (3.5) | +75.5 (3.25) |
| k2 | +32.5 (12) | +64 (4) | +75.75 (1.25) | **+76** (2) | +75 (2.75) | **+76.75** (2) |
| k3 | +25.25 (13.75) | +59 (3) | +72.5 (2.75) | +74.75 (2.25) | **+75.5** (2.25) | +75.75 (2.25) |
| k4 | +17.25 (18.25) | +48.5 (6.5) | +63.75 (4) | +70.25 (3.25) | +73 (2.5) | +71.5 (3.5) |
| k5 | +11.25 (16) | +28.25 (13) | +39.75 (10.25) | +48.5 (8.75) | +53.25 (7.5) | +60.5 (5) |
| k6 | +4.5 (22.25) | +9.5 (20.25) | +16 (16.5) | +20.75 (14.75) | +23.25 (16.5) | +27.75 (14) |
| k7 | +2 (23.5) | +1.25 (23.75) | +3.25 (24) | +3 (24.75) | +3.75 (22.5) | +3.75 (24.75) |

How to read: here the broad-data k0 critic is exploited sooner (k0 +57.5 -> +27 pp at N=64) than the k6 critic (+69.75 -> +53.75 pp): the coverage prediction is reversed on m2.

**Table 3.24 - m2 g5, critic-seed replicate: k0 gain (pp) by N for two critic seeds (bold = best step overall)**
exp_26_value_energy_2026-12-07.md, section 'Result 2026-12-07 09:10: critic-seed replicate' (e26-m2s2), 400 eps per cell.

| Critic | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 (coll. %) | Best step N=2 -> N=64 | Best gain (pp) |
|---|---|---|---|---|---|---|---|---|
| trained at k0, seed 1 | +30 | +57 | +56 | +54 | +35 | +27 (52) | k1 -> k1 | +61 |
| trained at k0, seed 2 | +33 | +63 | +64 | +52 | +32 | +18 (60) | k1 -> k3 | +76 |
| trained at k6, seed 1 | +32 | +66 | +70 | +68 | +64 | +54 (25) | k1 -> k2 | **+77** |
| trained at k6, seed 2 | +28 | +49 | +61 | +60 | +44 | +24 (54) | k0 -> k2 | +69 |

How to read: with seed-2 critics the peak -> N=64 drop is 46 pp (k0 critic) vs 37 pp (k6 critic); the reversal "is not seed noise".

**Table 3.25 - m2 g5, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (job 66933456), 400 eps per cell; critic on 4,000 m2 episodes (80,805 chunks), validation AUC .861.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+46.75** (17) | +71.5 (7.25) | +75.5 (3.25) | +67.25 (10.75) | +38.5 (36.25) | -8.25 (52.25) |
| k1 | +43.75 (16.75) | **+75** (2.75) | +78.25 (0.5) | +77.75 (1) | +76.25 (2.5) | +63.5 (14) |
| k2 | +39 (16.5) | +73.75 (3.5) | **+78.5** (0.25) | +77 (1.75) | +77 (1.75) | +75.5 (3) |
| k3 | +39 (13) | +68.5 (6.75) | +78 (0.75) | **+78.25** (0.5) | +77.5 (1.25) | +75.75 (3) |
| k4 | +25.5 (19.5) | +55.25 (10.75) | +70 (5.75) | +77.25 (1.25) | **+78** (0.75) | **+76.75** (2) |
| k5 | +16.5 (20.75) | +39.5 (14.5) | +55 (10.75) | +63.5 (9) | +70.25 (6.75) | +74.25 (3.75) |
| k6 | +8.5 (23.75) | +18.75 (21.25) | +27.25 (18.75) | +36.5 (15.75) | +41 (13.25) | +45.5 (14.75) |
| k7 | +2.5 (25) | +4.25 (24.75) | +6.25 (25.25) | +9.75 (22.5) | +11 (22.25) | +12.25 (21.5) |

**Table 3.26 - m2 g5, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.25.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+45.5** (18.75) | +73 (4.5) | +75.75 (2.5) | +73.5 (4.75) | +51.5 (24) | +4 (49) |
| k1 | +45.25 (16) | +73.75 (2.75) | +77.5 (1.25) | +77.75 (1) | +77.25 (1.5) | +73.5 (4.75) |
| k2 | +41.75 (15.5) | **+74** (3) | **+78.5** (0.25) | **+78.5** (0.25) | +78 (0.75) | +77 (1.75) |
| k3 | +38.25 (14.25) | +68.5 (6) | +77.75 (0.5) | +78.25 (0.5) | +78.25 (0.5) | **+77.75** (1) |
| k4 | +26.75 (18) | +58 (9.75) | +69 (6) | +77.5 (0.75) | **+78.75** (0) | **+77.75** (1) |
| k5 | +16.5 (20.75) | +38.5 (16.25) | +52.75 (12.75) | +61.75 (9) | +70.25 (4.5) | +74.5 (2.75) |
| k6 | +9.75 (21.75) | +18.75 (20.75) | +26.75 (18) | +35.5 (15.25) | +39.5 (13.5) | +42.5 (14) |
| k7 | +2.5 (25.5) | +4.25 (25) | +6.75 (24) | +8.5 (24) | +10.5 (23.5) | +12 (22.5) |

How to read: best +78.5 pp (k2, N=8); k0 falls from +75.5 (N=8) to -8.25 pp (N=64); β = 1 lifts k0 at N=64 only to +4 pp.

#### m2 gap 6 (base 3 %)
- Select |gain| <= 5 pp everywhere (exp21 wave 3); best select +4 pp (exp22 support table).

#### m2 gap 7 (held-out cell; base 50 %, collisions 26.5 %)

**Table 3.27 - m2 g7, best step and gain (pp) (collisions %) per N and energy (bold = best energy per row)**
Source: exp_24_iterated_select_2026-12-06.md. Attractor and margins .04 / .06: section 'Aligned-energy test, m2 g7', attractor row = held-out job 66588421, margins = aligned test job 66635161 ("prediction partly confirmed (ceiling)"); margin .02: section 'Prospective probe-rule test: obstacle margin .02'; k0 at N=16 row: figures/exp24/margin_sweep.csv. 400 eps per cell, se ~3 pp (section 'Held-out cells, first results').

| N | Attractor only | Margin .02 | Margin .04 | Margin .06 |
|---|---|---|---|---|
| 2 | k1 +20 (24) | - | **k1 +36 (8)** | k1 +27 |
| 4 | k3 +25 (23) (k1-k3 tie) | - | **k1-2 +47 (3)** | k1 +44 |
| 8 | k3 +23 (27) | k3 +46 (3) | **k1-4 +47 (2)** | k1 +46 |
| 16 | k4 +19 (32) (k5 +18) | k4 +46 (3) | **k3-4 +48 (2)** (k1 +46) | k3 +47 (k1 +44) |
| k0 at N=16 | -27 (78) | +24 | +31 | +26 |

How to read: the aligned energy reaches a 98 % target rate (ceiling); the gain is flat across k1-k5 (within 2 pp), so the best step is not identified.

**Table 3.28 - m2 g7, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k4 | +18.75 | 31.5 | -27.25 | 77.5 |
| 0.02 | k4 | +46.25 | 3.25 | +24.5 | 25.5 |
| 0.04 | k4 | +48 | 2 | +31.25 | 18.75 |
| 0.06 | k3 | +47.5 | 2.5 | +26.25 | 23.75 |

**Table 3.29 - m2 g7, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk_second.csv` (job e26-m2g7 66872984, seed-1 critic), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+23.25** (17) | +39 (9) | +43 (6.75) | +41.75 (8.25) | +39.25 (10.75) | +31.75 (18) |
| k1 | +22.5 (13.25) | **+39.5** (8) | +45.25 (4.25) | **+46.5** (3.5) | +45.5 (4.25) | +43.5 (6.5) |
| k2 | +21 (13.5) | +37.5 (9.25) | **+45.5** (3.75) | +46 (3.75) | **+48** (2) | +43.25 (6.75) |
| k3 | +15.5 (17.25) | +34 (9) | +41 (6.75) | +44 (5.5) | +45.5 (4.5) | **+46.75** (3.25) |
| k4 | +11.5 (19.25) | +24.5 (13.75) | +36.5 (9) | +41.25 (7.5) | +44.25 (5.25) | +45 (5) |
| k5 | +8.5 (20.5) | +17 (16) | +23.5 (17.5) | +28 (16.5) | +33.5 (14.5) | +36.5 (12) |
| k6 | +4.25 (23.5) | +7.25 (19.75) | +6.25 (21.25) | +10 (21.75) | +13 (21.25) | +16 (24) |
| k7 | +3.5 (24.75) | +4 (26.25) | +2.25 (25.25) | +3.5 (24.75) | +2.75 (23.75) | +1.5 (26) |

**Table 3.30 - m2 g7, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.29.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+33.75** (5.75) | **+48.75** (0.5) | +48.75 (1.25) | +49.25 (0.75) | +48.5 (1.5) | +47.5 (2.5) |
| k1 | +31.5 (5.75) | **+48.75** (0.25) | **+49.75** (0.25) | +49.25 (0.75) | +48.75 (1.25) | +49 (1) |
| k2 | +31.25 (7.5) | +47.5 (0.5) | +49.25 (0.75) | +48.5 (1.25) | **+49.25** (0.75) | +49 (1) |
| k3 | +28.25 (8.5) | +41.75 (3.5) | +49.25 (0.5) | **+49.75** (0) | **+49.25** (0.75) | +48.25 (1.75) |
| k4 | +20.75 (10.25) | +38 (4.25) | +45.75 (1.75) | +48 (1.5) | **+49.25** (0.5) | **+49.25** (0.75) |
| k5 | +15.75 (13.5) | +28 (6.5) | +38.5 (2.75) | +40.5 (4.5) | +43.5 (3) | +45 (3.75) |
| k6 | +9 (22.25) | +14.25 (13.5) | +22.75 (10.25) | +25.75 (10) | +27.25 (8.25) | +31 (7.25) |
| k7 | +3.5 (23.5) | +4.75 (22.75) | +6.75 (22) | +8.25 (21) | +7.75 (20.5) | +10.25 (20) |

How to read: a ceiling cell. The k6 critic's k0 shows no fall up to N=64 (+48.75 -> +47.5 pp); the k0-peaks-then-falls prediction fails here for the k6 critic.

**Table 3.31 - m2 g7, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (job 66933494), 400 eps per cell; critic validation AUC .851.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+45** (3.75) | +47.75 (2.5) | +46.5 (3.5) | +37.5 (12.5) | +25.25 (24.75) | 0 (50) |
| k1 | +43.25 (4.25) | **+49.5** (0.5) | +48 (2) | +42.75 (7.25) | +34.75 (15.25) | +24.75 (25.25) |
| k2 | +40 (5) | +49 (0.75) | +48.75 (1.25) | +45.25 (4.75) | +40.75 (9.25) | +25.25 (24.75) |
| k3 | +37.25 (7.5) | +48 (1.75) | **+49** (1) | +45.5 (4.5) | +41.75 (8.25) | +32 (18) |
| k4 | +30.5 (11) | +47 (2) | +48.25 (1.5) | **+47.25** (2.75) | +42.75 (7.25) | +37.5 (12.5) |
| k5 | +24.25 (12.25) | +40.75 (5.5) | +46.75 (2.25) | **+47.25** (2.5) | **+46.25** (3.75) | +43 (7) |
| k6 | +15.25 (17.25) | +25.75 (13.75) | +36.25 (8.75) | +40.25 (7.25) | +42.25 (7) | **+43.75** (5.75) |
| k7 | +4.75 (25) | +9.5 (23) | +13.75 (19.25) | +14.5 (19.5) | +17.5 (19.5) | +17.75 (20.5) |

**Table 3.32 - m2 g7, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.31.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+43.75** (3.75) | +48.25 (1.75) | +45.75 (4.25) | +38.25 (11.75) | +31.75 (18.25) | +26 (24) |
| k1 | +42.5 (4.5) | **+49.5** (0.5) | +48.25 (1.75) | +42.25 (7.75) | +38.25 (11.75) | +34 (16) |
| k2 | +39 (6.5) | +48.75 (1) | **+48.75** (1.25) | +45.25 (4.75) | +41 (9) | +34 (16) |
| k3 | +36.5 (8.75) | +48.5 (1.25) | **+48.75** (1.25) | +47 (3) | +41 (9) | +35.75 (14.25) |
| k4 | +30.5 (10) | +46.5 (2) | +48.25 (1.75) | **+48.5** (1.5) | +43.25 (6.75) | +40 (10) |
| k5 | +24.25 (13) | +40.75 (5.75) | +47 (2.25) | +48.25 (1.25) | **+47.25** (2.75) | **+45.25** (4.75) |
| k6 | +14.5 (18.5) | +24.5 (15.25) | +34 (10.75) | +40.25 (7) | +44 (5) | +44 (5.5) |
| k7 | +5.5 (24) | +8.75 (22.25) | +12.75 (20.75) | +15 (19) | +17.25 (18.5) | +18.25 (19.25) |

How to read: best +49.5 pp at N=4 (k1); k0 falls to 0 pp (50 % collisions) at N=64, while β = 1 keeps it at +26 pp.

#### m2 gap 8 (held-out cell; base 0 %)

**Table 3.33 - m2 g8, attractor energy: select gain (pp) (collisions %) by step k and N**
`figures/exp24/cost_gain.csv` (job 66588445), 400 eps per cell. No cell reaches gap 8, so nothing is bolded.

| Step k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0 (37.25) | 0 (67) | 0 (87.5) | 0 (74.75) |
| k1 | 0 (27.5) | 0 (42) | 0 (70) | 0 (95.5) |
| k2 | 0 (30) | 0 (41.25) | 0 (67.75) | 0 (92.75) |
| k3 | 0 (32.25) | 0 (40.25) | 0 (65.25) | 0 (89.75) |
| k4 | 0 (29.5) | 0 (38.25) | 0 (57.5) | 0 (81.75) |
| k5 | 0 (28.75) | 0 (36) | 0 (52.5) | 0 (66.25) |
| k6 | 0 (29.25) | 0 (30.5) | 0 (39) | 0 (48.5) |
| k7 | 0 (26.25) | 0 (25.75) | 0 (27) | 0 (29.5) |

How to read: selection cannot reach a gap the policy never visits; it only adds collisions (up to 95.5 %). A k7 gradient step reaches +98 pp on the same cell (Table 2.5).

### m3 (avoid_d58)

#### m3 gap 5 (base 18.5 %, collisions 42.5 %)

**Table 3.34 - m3 g5, attractor energy: select gain (pp) (collisions %) by step k and N (bold = best k per N)**
`figures/exp24/cost_gain.csv` (exp21 wave 3 grid plus N=32 / 64), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+18.5** (36.75) | **+10.75** (61) | -9.25 (90) | -14 (95.5) | -17 (98.5) | -16.75 (98.25) |
| k1 | +16 (30.25) | +9.75 (47) | -1.25 (72) | -12 (92.5) | -16.75 (98.25) | -18.5 (100) |
| k2 | +14.25 (32.25) | **+10.75** (45.5) | -2.75 (69.75) | -13.25 (92.5) | -16.5 (98) | -17.75 (99.25) |
| k3 | +8.25 (36) | +5 (44) | -1.25 (66) | -11.25 (89.75) | -17.5 (98.75) | -18.5 (100) |
| k4 | +6.25 (32.75) | +2.75 (42.75) | -3 (61) | -13 (87) | -15.75 (95.75) | -18 (99.5) |
| k5 | +4.75 (32.75) | +4.25 (35.75) | -1.5 (49.75) | -8 (75.25) | -13.5 (89) | -16.5 (97.5) |
| k6 | +5 (28.5) | +3.75 (29.75) | +2.5 (33.75) | 0 (45.5) | -4.75 (58.25) | -7.25 (69.75) |
| k7 | +2.5 (33) | +2.25 (30.75) | **+5.25** (27.5) | **+3.25** (29.75) | **+3.5** (26) | **+3** (30.75) |

How to read: the attractor energy is misaligned on m3: every k < 6 at N >= 16 is at or below -8 pp with 75-100 % collisions; the best is +18.5 pp at N=2.

**Table 3.35 - m3 g5, collision-aware energy (margin .04): select gain (pp) (collisions %) by step k and N (bold = best k per N)**
`figures/exp24/cost_gain.csv` (job 66610246 for N <= 16, large-N jobs for N = 32 / 64), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+24.75** (23.25) | **+48** (13.5) | **+61.5** (13.25) | **+70.75** (10.5) | +59.75 (21.75) | +45.5 (36) |
| k1 | +22 (19.25) | +38.5 (11.75) | +54.5 (7.5) | +68.5 (5.5) | **+75** (5.5) | +74.75 (6.75) |
| k2 | +21.75 (17.5) | +38 (13.5) | +47.5 (10.25) | +66 (6) | +73.5 (5.75) | **+75.75** (5.75) |
| k3 | +12.25 (25) | +29.5 (13.5) | +36.25 (12.75) | +53.25 (8.75) | +71 (4.5) | +74 (5) |
| k4 | +11.25 (23.25) | +20.25 (19.25) | +26 (15.5) | +40.25 (13.25) | +52.5 (10.5) | +64.75 (8.5) |
| k5 | +8.25 (25.25) | +14 (16.5) | +14.25 (19) | +21.75 (13.75) | +27.25 (14.75) | +32.75 (16.75) |
| k6 | +6.25 (26.25) | +8.75 (21.75) | +6 (18.5) | +9 (16.25) | +10.5 (18.25) | +12.5 (21.5) |
| k7 | +2.75 (31.75) | +3.5 (27.25) | +4.25 (24.25) | +3.75 (23.25) | +4 (23.5) | +4.75 (23.25) |

How to read: "KEY RESULT": with the obstacle term select rises to +70.75 pp at k0, N=16 and beats the best gradient (+61 pp; exp_24, section 'Collision-aware select on m3 gap 5 (job 66610246): KEY RESULT'); at N = 32 / 64 k0 falls again (+59.75 / +45.5 pp) and the best step moves to k1 / k2.

**Table 3.36 - m3 g5, best step and gain (pp) (collisions %) per N and margin (bold = best energy per row)**
exp_24_iterated_select_2026-12-06.md sections 'Collision-aware select on m3 gap 5' (job 66610246), 'Prospective probe-rule test: obstacle margin .02' and 'Results, 2026-12-07 early morning' large-N table; k0 at N=16 margins .02 / .04: figures/exp24/margin_sweep.csv; 400 eps per cell.

| N | Attractor only | Margin .01 | Margin .02 | Margin .04 |
|---|---|---|---|---|
| 2 | k0 +18 (37) | k0 +19 (33) | - | **k0 +25 (23)** |
| 4 | k0 +11 (61) | k0 +17 (51) | - | **k0 +48 (14)** |
| 8 | k7 +5 (28) | k7 +5 | k0 +30 (48) | **k0 +61 (13)** |
| 16 | k7 +3 (30) | k7 +3 | k1 +28 (45) | **k0 +71 (10)** (k1 +69 (6)) |
| 32 | k7 +4 | - | - | **k1 +75 (6)** |
| 64 | k7 +3 | - | - | **k2 +76 (6)** |
| k0 at N=16 | -14 (95) | -8 (90) | +21 | +71 (10) |

How to read: margin .02 is not enough on m3 ("the narrower margin still lets candidates through obstacles (collisions .45-.54)"). The prediction "with the aligned energy the gain saturates at k0-k1" failed: "The collision-aware energy is also exploitable once N is large".

**Table 3.37 - m3 g5, all four energies to N=64: best step, best gain (pp), k0 gain (pp) and k0 collisions (%) per N**
`figures/exp26/energy_law.csv` (seed 0, same 400 episodes); DSRL critics are seed 2.

| Energy | N | Best k | Best gain (pp) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| attractor | 2 | k0 | +18.5 | +18.5 | 36.75 |
| attractor | 4 | k0 | +10.75 | +10.75 | 61 |
| attractor | 8 | k7 | +5.25 | -9.25 | 90 |
| attractor | 16 | k7 | +3.25 | -14 | 95.5 |
| attractor | 32 | k7 | +3.5 | -17 | 98.5 |
| attractor | 64 | k7 | +3 | -16.75 | 98.25 |
| collision-aware | 2 | k0 | +24.75 | +24.75 | 23.25 |
| collision-aware | 4 | k0 | +48 | +48 | 13.5 |
| collision-aware | 8 | k0 | +61.5 | +61.5 | 13.25 |
| collision-aware | 16 | k0 | +70.75 | +70.75 | 10.5 |
| collision-aware | 32 | k1 | +75 | +59.75 | 21.75 |
| collision-aware | 64 | k2 | +75.75 | +45.5 | 36 |
| DSRL critic (trained at k0) | 2 | k0 | +39 | +39 | 18.75 |
| DSRL critic (trained at k0) | 4 | k0 | +72.5 | +72.5 | 5.25 |
| DSRL critic (trained at k0) | 8 | k1 | +79.25 | +76.5 | 4.25 |
| DSRL critic (trained at k0) | 16 | k1 | +80 | +75.5 | 6 |
| DSRL critic (trained at k0) | 32 | k2 | +80.25 | +72 | 9.5 |
| DSRL critic (trained at k0) | 64 | k1 | +78.5 | +69.25 | 12.25 |
| DSRL critic (trained at k6) | 2 | k1 | +21.75 | +20.5 | 34.5 |
| DSRL critic (trained at k6) | 4 | k2 | +46.5 | +42 | 33.5 |
| DSRL critic (trained at k6) | 8 | k1 | +47.25 | +41.5 | 39.25 |
| DSRL critic (trained at k6) | 16 | k1 | +46.25 | +26 | 55.5 |
| DSRL critic (trained at k6) | 32 | k4 | +44.25 | +12.25 | 69.5 |
| DSRL critic (trained at k6) | 64 | k5 | +36 | -0.25 | 81.75 |

**Table 3.38 - m3 g5, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k7 | +3.25 | 29.75 | -14 | 95.5 |
| 0.01 | k7 | +3.25 | 27.75 | -8.5 | 89.5 |
| 0.02 | k1 | +27.75 | 44.75 | +21 | 60.5 |
| 0.04 | k0 | +70.75 | 10.5 | +70.75 | 10.5 |

- Seed-1 replicate (exp_24, section 'Seed-1 replicate'): attractor best k k0 / k0 / k1 / k7 (all <= +2 pp from N=8), N=16 best +1 pp (seed 0 +3); margin .04 k1 / k0 / k0 / k0, +69 pp (12 %) (seed 0 +71 (10)).

**Table 3.39 - m3 g5, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk.csv` (job e26-m3q0 66839791; critic from DSRL m3 g5 seed 2), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+39** (18.75) | **+72.5** (5.25) | +76.5 (4.25) | +75.5 (6) | +72 (9.5) | +69.25 (12.25) |
| k1 | +37.75 (15.75) | +71.5 (3.5) | **+79.25** (2) | **+80** (1.25) | +79.5 (2) | **+78.5** (3) |
| k2 | +36 (15.25) | +67.75 (5.25) | +77.75 (2.25) | +79.75 (1.25) | **+80.25** (1.25) | +78 (3.5) |
| k3 | +30.25 (21.25) | +60.75 (7.25) | +71.25 (3.5) | +77 (1.75) | +77.75 (1.75) | +76.25 (4.5) |
| k4 | +22.5 (22.75) | +49 (11.5) | +61.5 (7.75) | +68 (4) | +69.25 (4.5) | +71.25 (2.75) |
| k5 | +11 (27.25) | +28.25 (16) | +41.5 (11) | +46.75 (13) | +52.75 (7.75) | +53.75 (8) |
| k6 | +6.75 (28.5) | +14.5 (22) | +20.25 (19.25) | +23.25 (18.25) | +27 (13.5) | +29.25 (18) |
| k7 | +2.75 (36.25) | +2.25 (35.5) | +4.25 (33.75) | +4.5 (33.75) | +5.5 (34.25) | +6 (32) |

**Table 3.40 - m3 g5, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source (job e26-m3q6 66839797) and protocol as Table 3.39.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +20.5 (34.5) | +42 (33.5) | +41.5 (39.25) | +26 (55.5) | +12.25 (69.5) | -0.25 (81.75) |
| k1 | **+21.75** (29) | +46.25 (23) | **+47.25** (32) | **+46.25** (35.25) | +27.25 (54.25) | +17.75 (63.75) |
| k2 | +20.75 (27.25) | **+46.5** (25.5) | +46 (31.25) | +38.5 (41.5) | +28.25 (53.25) | +20 (61.5) |
| k3 | +16 (27.5) | +40.5 (23.75) | +46.75 (28.75) | +44.25 (34) | +37.75 (43.25) | +31.75 (49.25) |
| k4 | +15.25 (28) | +32 (21.5) | +41 (22.5) | +45.5 (27.75) | **+44.25** (33.75) | +33.25 (45.5) |
| k5 | +5.25 (34) | +21.75 (24.5) | +29.25 (23) | +35.75 (20.5) | +36.25 (26) | **+36** (32) |
| k6 | +3 (36.25) | +7.75 (28.75) | +12.75 (28.5) | +17.75 (24.5) | +18.75 (22.25) | +19 (27) |
| k7 | +2.25 (38.75) | +3.25 (36.75) | +4 (37.75) | +3.75 (34.25) | +2.75 (36.25) | +4.5 (37) |

How to read: the narrow-data k6 critic is exploited much sooner: its k0 reaches -0.25 pp with 81.75 % collisions at N=64 and its best is +47.25 pp, vs +80.25 pp for the k0 critic.

**Table 3.41 - m3 g5, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (job 66933466), 400 eps per cell; critic on 4,000 m3 episodes (77,470 chunks), validation AUC .840.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +41 (26.5) | **+78** (3.25) | **+81.25** (0.25) | +80 (1.5) | +79.25 (2.25) | +76.25 (5.25) |
| k1 | **+41.75** (21.75) | +76.25 (3.25) | +81 (0.5) | **+81.25** (0.25) | **+81.5** (0) | +81.25 (0.25) |
| k2 | +35 (27.5) | +73.25 (6) | +80.5 (1) | **+81.25** (0.25) | **+81.5** (0) | **+81.5** (0) |
| k3 | +32.75 (26.75) | +65 (12.75) | +77.5 (2.25) | +80.25 (1) | +81.25 (0.25) | **+81.5** (0) |
| k4 | +25.25 (30.5) | +52.5 (20.5) | +68 (8.25) | +76 (3.75) | +77.5 (3.5) | +79.5 (2) |
| k5 | +14.25 (32.25) | +35.5 (26) | +51.5 (17.75) | +58.75 (15.25) | +67.5 (11.25) | +69.5 (9.75) |
| k6 | +9.25 (30.5) | +19.25 (28.25) | +26.25 (27.75) | +33 (26.75) | +39.25 (26) | +44.25 (24.5) |
| k7 | +3.25 (37.25) | +7 (32.75) | +10.25 (30) | +12 (30.25) | +14.25 (27.25) | +14.75 (26) |

**Table 3.42 - m3 g5, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.41.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+45.25** (24.5) | **+76** (5.25) | +79.75 (1.75) | +80.25 (1.25) | +79.75 (1.75) | +78.25 (3.25) |
| k1 | +41.75 (24) | +75 (3.75) | **+81.25** (0.25) | +81 (0.5) | **+81.5** (0) | +81 (0.5) |
| k2 | +38.25 (25.75) | +72.5 (7) | +80 (1.5) | **+81.25** (0.25) | +81.25 (0.25) | +81.25 (0.25) |
| k3 | +32.25 (26.25) | +63 (13) | +77.75 (2.25) | +80.25 (1.25) | +80.5 (1) | **+81.5** (0) |
| k4 | +24 (29.75) | +51.5 (20.75) | +68.5 (8) | +74.75 (6) | +77 (4) | +78.25 (2.75) |
| k5 | +14.75 (32.25) | +34.5 (29) | +49.5 (21) | +59.5 (16.25) | +67.75 (11.25) | +70 (9.5) |
| k6 | +10.5 (27.5) | +17.75 (27.75) | +26 (27.25) | +33.5 (28) | +39.5 (26.75) | +45.5 (23.25) |
| k7 | +3.75 (35.5) | +7.75 (32.75) | +9.75 (30.5) | +12.5 (29.25) | +13.5 (28.75) | +14.5 (26.5) |

How to read: best +81.5 pp (k1-k3, N >= 32), 0 % collisions; k0 stays at +76.25 pp at N=64. Check P3 is FALSE here ("neither critic is exploited").

#### m3 gap 6 and gap 7 (base 5 % and 1 %)
- Gap 6: select ~0 (|gain| <= 5 pp, exp21 wave 3).
- Gap 7 (held out, job 66588457): select -1 pp everywhere; collisions rise with N to 90 %.

#### m3 gap 8 (held-out cell; base 35 %, collisions 42.5 %)

**Table 3.43 - m3 g8, best step and gain (pp) (collisions %) per N and margin (bold = best energy per row)**
Source: exp_24_iterated_select_2026-12-06.md. Attractor: section 'Held-out cells, first results' (job 66588421); margins .01 / .04: section 'Collision-aware select on m3 gap 8' (job 66610228); margin .02: section 'Prospective probe-rule test: obstacle margin .02'; N=16 margin .02 values: figures/exp24/margin_sweep.csv. 400 eps per cell.

| N | Attractor only | Margin .01 | Margin .02 | Margin .04 |
|---|---|---|---|---|
| 2 | k1 +7 | k1 +12 | - | **k1 +18 (40)** |
| 4 | <= +7 (k1-k6: -6 to -18, 70-80 % coll.) | <= +5 | - | **k2 +14** |
| 8 | <= +7 (k1-k6: -6 to -18, 70-80 % coll.) | <= +5 | k0 +11 (54) | **k0 +17** |
| 16 | k0 +17 (48) | k0 +22 (43) | k0 +39 (26) | **k0 +51 (14)** |

How to read: "Not monotone in N: N=4 / 8 at k0 give only +12 / +17 ... no explanation yet." Even the aligned select (+51 pp) stays below the k7 gradient (+65 pp).

**Table 3.44 - m3 g8, margin sweep at N=16: best step, best gain (pp), collisions (%), and k0**
`figures/exp24/margin_sweep.csv`, 400 eps per cell.

| Margin | Best k | Best gain (pp) | Collisions at best (%) | k0 gain (pp) | k0 collisions (%) |
|---|---|---|---|---|---|
| 0 (attractor only) | k0 | +17 | 48 | +17 | 48 |
| 0.01 | k0 | +21.75 | 43.25 | +21.75 | 43.25 |
| 0.02 | k0 | +38.75 | 26.25 | +38.75 | 26.25 |
| 0.04 | k0 | +50.75 | 14.25 | +50.75 | 14.25 |

**Table 3.45 - m3 g8, DSRL-critic energy (critic trained at k0): select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp26/value_nk_second.csv` (job e26-m3g8 66873013, seed-2 critic), 400 eps per cell.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | **+29** (18.75) | +39 (21.25) | +41.75 (22.5) | +26.25 (39.25) | +14.75 (51) | +10 (54.75) |
| k1 | +26.75 (17.75) | **+44.75** (10.5) | **+53.75** (10.25) | +56.5 (8.75) | +52.25 (13) | +47 (18.25) |
| k2 | +22.5 (16.25) | +42.25 (13.5) | +51.5 (10) | +56 (9.25) | +52.25 (13) | +48.75 (17) |
| k3 | +19.5 (20.5) | +39.75 (15) | +51.25 (8.5) | **+57** (8) | **+53.75** (12) | +50 (15.25) |
| k4 | +16.5 (23.25) | +28.75 (18.25) | +44.75 (10.25) | +53 (10.75) | **+53.75** (10.25) | **+54** (11.25) |
| k5 | +11.25 (30) | +21 (21) | +29.25 (18.5) | +37.75 (15.5) | +45.25 (14) | +47.5 (15.25) |
| k6 | +9.25 (29.25) | +10 (28.5) | +13.5 (23.25) | +19.5 (24.5) | +23.75 (23.25) | +26.25 (22.75) |
| k7 | +4.5 (35.5) | +7.5 (34) | +7.25 (32.5) | +8.5 (32) | +6.5 (36) | +7.75 (32.75) |

**Table 3.46 - m3 g8, DSRL-critic energy (critic trained at k6): select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.45.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +33.5 (21.25) | +33 (30.25) | +27 (40.5) | +11.25 (56) | -2.5 (69.75) | -18.5 (83.5) |
| k1 | **+38.25** (15.25) | **+52.5** (10.25) | **+55.5** (10) | **+55** (11) | +47.25 (20) | +42.25 (23) |
| k2 | +33.25 (21) | +49.5 (10.5) | **+55.5** (9.25) | +54.5 (11.5) | **+52.25** (13.25) | **+46.75** (19.25) |
| k3 | +30.75 (20) | +48.5 (10.5) | +53.75 (10) | +53.25 (11.5) | +52 (13.25) | +46.5 (19) |
| k4 | +21 (24) | +43.25 (14.75) | +51 (10.5) | +51.25 (11.5) | +51.25 (12.75) | +46 (18.5) |
| k5 | +16.25 (26) | +28.25 (19.75) | +39.5 (15) | +43.75 (15.75) | +45 (16.25) | +40.5 (22.25) |
| k6 | +8 (33) | +16 (29.75) | +22 (23.75) | +23.25 (24.25) | +30 (22) | +29.5 (25.5) |
| k7 | +1.75 (39.5) | +5.25 (37.75) | +7.25 (34.75) | +10.25 (31.75) | +12.5 (29.25) | +12.5 (33.25) |

**Table 3.47 - m3 g8, MC critic of the frozen policy, β = 0: select gain (pp) (collisions %) (bold = best k per N)**
`figures/exp27/exp27.csv` (job 66933504), 400 eps per cell; critic validation AUC .837.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +53.75 (9.5) | +35.5 (29.5) | -6.75 (71.75) | -29.5 (94.5) | -35 (100) | -35 (100) |
| k1 | **+56.5** (5.75) | **+55.25** (9.75) | +30.25 (34.75) | -9 (74) | -29.5 (94.5) | -34.75 (99.75) |
| k2 | +53.75 (8.25) | +53.75 (11.25) | +30.5 (34.5) | -8.75 (73.75) | -29.25 (94.25) | -35 (100) |
| k3 | +50 (9.5) | +52.75 (12.25) | +31.5 (33.25) | -6.5 (71.5) | -27.25 (92.25) | -34.5 (99.5) |
| k4 | +46 (9.25) | +54.25 (10) | +37.25 (27.5) | +6.25 (58.75) | -22.75 (87.75) | -33 (98) |
| k5 | +33.5 (17) | +52 (9.5) | +47.25 (16.5) | +23.25 (41.5) | -4 (69) | -24.75 (89.75) |
| k6 | +20.75 (24.25) | +42.25 (13.5) | **+48** (8.75) | **+46.75** (15.75) | **+37** (26.75) | +24.25 (40.25) |
| k7 | +9.5 (35.5) | +16.75 (28.5) | +21.25 (27.25) | +25.5 (23.25) | +26.75 (21.5) | **+30** (19.5) |

**Table 3.48 - m3 g8, MC critic of the frozen policy, β = 1: select gain (pp) (collisions %) (bold = best k per N)**
Same source and protocol as Table 3.47.

| Step k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | +55.5 (6.75) | +41.25 (23.75) | +1.25 (63.75) | -27 (92) | -34.5 (99.5) | -35 (100) |
| k1 | **+56.75** (5.75) | +56 (9) | +34.25 (30.75) | -4.75 (69.75) | -26.5 (91.5) | -34.5 (99.5) |
| k2 | +53.75 (8) | **+56.5** (8.5) | +35.25 (29.75) | -1 (66) | -27 (92) | -34 (99) |
| k3 | +50.75 (9.25) | +53.5 (11.5) | +35.5 (29.5) | -3.25 (68.25) | -25.5 (90.5) | -33.25 (98.25) |
| k4 | +46 (9.75) | +55.25 (9.25) | +39.25 (25.75) | +9 (56) | -18 (83) | -30.75 (95.75) |
| k5 | +33.75 (17.75) | +53.5 (7.75) | **+47.75** (16.5) | +25 (39.75) | +1.75 (63.25) | -20.25 (85.25) |
| k6 | +20.5 (24.75) | +40.75 (13.5) | +45.5 (11.25) | **+48** (15.25) | **+37.5** (26.5) | **+30.5** (34) |
| k7 | +9.75 (34.5) | +16 (30) | +22.25 (25.5) | +26.25 (21.5) | +28.25 (21.75) | +29.5 (20.5) |

How to read: the strongest N x k effect in the set: k0 goes from +53.75 pp (N=2) to -35 pp (100 % collisions) at N >= 32, and the best step moves k1 -> k7 (N=2 -> N=64). β = 1 does not help here (check P4 FALSE, "no change").

### Pooled over m1-m3

**Table 3.49 - Best select gain (pp) per energy, all six cells with base support >= 18 % (bold = best method per cell, gradient included)**
Tables 3.1-3.48 and Table 2.9; best over all k and N; 400 eps per cell. Collision-aware = best margin and N.

| Cell (support) | Attractor | Collision-aware | DSRL critic (best of the two) | MC critic, β = 0 | Best gradient (attractor) |
|---|---|---|---|---|---|
| m1 g5 (25.75 %) | +69 (k2, N=4) | +71.75 (k3, N=16, m .04; m .02 k3 N=8 is +72 at the notes' 2-decimal precision, Table 3.2) | +72 (k3, N=64; trained at k0) | **+74.25** (k3, N=8) | +28 (k3) |
| m1 g6 (35.5 %) | +49.25 (k4, N=8) | +62.25 (k4, N=16, m .02) | +62.75 (k1, N=16; trained at k0) | **+64.25** (k5, N=32) | +49.5 (k7) |
| m2 g5 (21.25 %) | +62 (k3, N=8) | +78 (k3, N=64, m .04) | +76.75 (k2, N=64; trained at k6) | **+78.5** (k2, N=8) | +20 (k2) |
| m2 g7 (50 %) | +25 (k3, N=4) | +48 (k4, N=16, m .04) | **+49.75** (k1, N=8; trained at k6) | +49.5 (k1, N=4) | +16 (k7) |
| m3 g5 (18.5 %) | +18.5 (k0, N=2) | +75.75 (k2, N=64, m .04) | +80.25 (k2, N=32; trained at k0) | **+81.5** (k1, N=32) | +61 (k7 / all) |
| m3 g8 (35 %) | +17 (k0, N=16) | +50.75 (k0, N=16, m .04) | +57 (k3, N=16; trained at k0) | +56.5 (k1, N=2) | **+65** (k7) |

How to read: an aligned energy turns select from useless (m3 g5 attractor +18.5) to the best method; the MC critic needs no RL and matches or beats every other energy in 4 of 6 cells. On the six low-support cells (m1 g7 / g8, m2 g6 / g8, m3 g6 / g7, support < 6 %) select gives <= +4 pp.

**Table 3.50 - MC critic of the frozen policy, per-cell summary (bold = best of the three critics per cell)**
exp27 `figures/exp27/summary.txt` and `exp27.csv`; 400 eps per cell; DSRL critic = best of the exp26 critics. Also exp_27_base_critic_2026-12-07.md, section 'Results', table and prediction checks. k0 trajectory = β = 0 gain at N=2 -> peak -> N=64 (notes' precision).

| Cell | Best MC β = 0 (pp) | Best MC β = 1 (pp) | Best DSRL critic (pp) | k0 gain N=2 -> peak -> N=64 (pp) | Best k at N=2 / N=64 | k0 at N=64: β 0 / β 1 / DSRL k0 critic (pp) | Collisions at best (%) |
|---|---|---|---|---|---|---|---|
| m1 g5 | **+74.25** | **+74.25** | +72 | 58 -> 74 -> 3 | k0 / k4 | +3 / +33 / +51 | 0 |
| m1 g6 | **+64.25** | +63.75 | +62.75 | 49 -> 58 -> 19 | k1 / k5 | +19 / +46.5 / +26.25 | 0.3 |
| m2 g5 | +78.5 | **+78.75** | +76.75 | 47 -> 76 -> -8 | k0 / k4 | -8 / +4 / +27 | 0.3 |
| m2 g7 | +49.5 | +49.5 | **+49.75** | 45 -> 48 -> 0 | k0 / k6 | 0 / +26 / +32 | 0.5 |
| m3 g5 | **+81.5** | **+81.5** | +80.25 | 41 -> 81 -> 76 | k1 / k2 | +76 / +78 / +69 | 0 |
| m3 g8 | +56.5 | +56.75 | **+57** | 54 -> 54 -> -35 | k1 / k7 | -35 / -35 / +10 | 5.8 |

How to read: the MC critic is at least as good as the best DSRL critic in 4 of 6 cells and within 0.5 pp in the other 2 (m2 g7, m3 g8); pessimism (β = 1) raises k0 at N=64 by +30 / +28 / +12 / +26 / +2 pp on m1 g5 / m1 g6 / m2 g5 / m2 g7 / m3 g5 and not at all on m3 g8, with the peak within 5 pp.

- **N x k law tallies.** OmniGuide energies: "Select's best step moves later as N grows, about one step per doubling of N (N=2 -> 64), under both energies. It replicates on seed 1 in all 6 cells"; new-seed N=16 gains within 3 pp of seed 0 (m1 g6, m2 g5, m3 g5) (quote: STEERING-RESULTS-2026-12-06.md, line 156; gains: exp_24, section 'Seed-1 replicate'). DSRL-critic energy: the law holds in 15 of 16 critic runs (6 gap-5 + 4 seed-2 + 6 second-gap; corrected from "17 of 18"); k0 peaks at N=4-8 then falls in 6 of 6 gap-5 panels; best step later with N in 5 of 6 (exp_26_value_energy_2026-12-07.md, 'Final results' verdict 1 and 'exp26 overall'). MC critic: P1 (law) 6/6 (exp_27_base_critic_2026-12-07.md, 'Prediction checks').
- **Coverage effect** (narrow-data k6 critic exploited sooner): holds on m1 and m3 (all 5 critic pairs), reversed on m2 (all 3): policy-dependent (exp_26, section 'Result 2026-12-07 14:25', prediction 3).
- **exp27 preregistered checks**: P1 6/6, P2 6/6, P3 5/6, P4 5/6, all four CONFIRMED against their thresholds (exp_27, 'Prediction checks'; figures/exp27/summary.txt, 'prediction tally').
- **Large-N verdict (exp_24, section 'Results, 2026-12-07 early morning'; margin-sweep quote: section 'Paper figures')**: "The best step moves about one step later per doubling of N, under both energies, and the best gain saturates (aligned ~ +.76-.78; attractor falls)." Margin sweep: "Monotone in every cell up to m = .04."
- Revised regime statement (exp_24, section 'Collision-aware select on m3 gap 8'): "select needs target support AND an energy aligned with success."

## 4. Hybrids and controls

Protocol for this section (exp24): **iterated select** `s<k1>-<k2>:<n>` = select with n candidates at k1, then again with n candidates at k2 (three stages: `s<k1>-<k2>-<k3>:<n>`); compute = total denoising passes (stages x n, vs N for one-step select). **Select-then-guide** `h<k>x<n>@k7` = select with n candidates at step k, then one k7 gradient step on the selected sample, at three calibrated strengths λ. 400 paired episodes per condition, seed 0; gain in pp, collisions in % in parentheses. Energy = attractor unless stated.

### m1 (avoid_d56)

**Table 4.1 - m1 g5, iterated select vs one-step select at matched compute: gain (pp) (bold = best per compute level)**
Source: exp_24_iterated_select_2026-12-06.md, 'Iterated select, Avoid m1 gap 5 (job 66587748, completed in 1 h 48 min)' table; 400 eps per cell, se ~2.5 pp.

| Compute (denoising passes) | Best one-step select | Best two-stage | Three-stage |
|---|---|---|---|
| 4 | **+69.0** (N=4, k2) | +65.7 (s2-3:2) | - |
| 8 | **+69.0** (N=4) / +68.5 (N=8, k5) | +68.8 (s4-5:4) | - |
| 12 | **+67.5** (N=12) | - | s1-3-6:4 +52.0 (22); s2-4-6:4 +59.0 (15) |
| 16 | **+66.0** (N=16, k5) | **+66.0** (s5-7:8) | - |

How to read: a second or third selection stage never beats one well-timed step; three stages are worse and collide more. The best first step of the two-stage select is k2 / k4 / k5 for n = 2 / 4 / 8. Caveat in the notes: gap 5 is near ceiling (about 95 % target rate reachable).

- Gate 66587673 (batch 16; exp_24 Results, 'Gate 66587673'): one-event parity max |diff| 0 at every k; s<k>:8 == b<k>:8 (diff 0) at k 0 / 4 / 7; first-chunk E/E0 0.976 for s1-5:4 vs 0.978 after its first stage.

**Table 4.2 - m1 g6, iterated select vs one-step select at matched compute: gain (pp) (bold = best per compute level)**
Source: exp_24, 'Iterated select, Avoid m1 gap 6 (job 66587750, 1 h 13 min ...)' table; 400 eps per cell. The full iterated-select grid (every s<k1>-<k2>:<n>) is in `figures/exp24/cost_gain.csv`.

| Compute (denoising passes) | Best one-step select | Best two-stage | Three-stage |
|---|---|---|---|
| 4 | **+46.5** (N=4, k2) | +43.5 (s1-2:2) | - |
| 8 | **+49.2** (N=8, k4) | +48.5 (s3-5:4) | - |
| 12 | **+45.3** (N=12) | - | s1-3-6:4 +33.5 (31); s2-4-6:4 +41.0 (23) |
| 16 | +42.2 (N=16, k4) | **+46.8** (s4-7:8) | - |

How to read: two stages at 16 passes (+46.8 pp) stay below the best one-step select at half the cost (N=8, +49.2 pp).

**Table 4.3 - m1 g6, select-then-k7-gradient hybrid: gain (pp) (collisions %) [λ] by hybrid and strength (bold = best hybrid per strength)**
`figures/exp24/cost_gain.csv`, panel 'm1 gap 6, attractor energy', family 'select + k7 gradient' (exp24 job 66626083), 400 eps per cell; NFE = network evaluations per chunk (exp24 ideal count).

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| h1x4@k7 (NFE 32) | -23 (85) [1490] | +54.25 (10.25) [3000] | +56.5 (8) [5960] |
| h1x8@k7 (NFE 60) | **+9.25** (54.75) [1490] | **+59** (5.5) [3000] | +50.75 (13.25) [5960] |
| h3x4@k7 (NFE 26) | -26.25 (89.25) [1490] | +45.25 (19.25) [3000] | +54 (10) [5960] |
| h3x8@k7 (NFE 46) | -16 (80.5) [1490] | +53.75 (10.75) [3000] | +52 (12.25) [5960] |
| h5x4@k7 (NFE 20) | -32.5 (96.5) [1490] | +36.25 (28.25) [3000] | **+57.5** (7) [5960] |
| h5x8@k7 (NFE 32) | -28.75 (93) [1490] | +47.75 (16.75) [3000] | +55 (9.5) [5960] |

How to read: at the middle λ, h1x8@k7 reaches +59 pp with 5.5 % collisions while its parts give +30 pp (select b1:8) and +0.75 pp (k7 alone, 62.75 % collisions): the hybrid beats both parts here (exp_24 'Hybrid results, m1 g5 / g6'). With the collision-aware energy the hybrid reaches +61 pp (h0x16), equal to collision-aware select (+61 pp, b4:64) (exp_24 all-4-cells aligned table).

- m1 g5 hybrid (exp_24 'Hybrid results, m1 g5 / g6', job 66626083): the k7 step alone crashes at every λ (collisions 93-100 %, gain -19 to -26 pp) and every hybrid cell gives -21 to -26 pp with 95-100 % collisions; select alone (+69 pp) wins.
- m1 g7 hybrid (exp_24 'Hybrid, all 8 cells', job 66626103, 46 min): best +91 pp with 9 % collisions (h1x8) vs k7 alone +83 pp (18 %); select alone 0.

### m2 (avoid_d57)

**Table 4.4 - m2 g8, select-then-k7-gradient hybrid: gain (pp) (collisions %) [λ] by hybrid and strength (bold = best hybrid per strength)**
`figures/exp24/cost_gain.csv`, panel 'm2 gap 8, attractor energy', family 'select + k7 gradient' (exp24 job 66626104), 400 eps per cell.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| h1x4@k7 (NFE 32) | 0 (53.75) [629] | +43.5 (58) [1250] | **+100** (0) [2510] |
| h1x8@k7 (NFE 60) | 0 (44.25) [629] | **+74.25** (26.5) [1250] | **+100** (0) [2510] |
| h3x4@k7 (NFE 26) | 0 (55.75) [629] | +33.75 (65.25) [1250] | **+100** (0) [2510] |
| h3x8@k7 (NFE 46) | 0 (48.5) [629] | +65.75 (34.75) [1250] | +99.75 (0) [2510] |
| h5x4@k7 (NFE 20) | 0 (73.75) [629] | +24.25 (75.5) [1250] | **+100** (0) [2510] |
| h5x8@k7 (NFE 32) | 0 (61) [629] | +44.25 (56.25) [1250] | **+100** (0) [2510] |

How to read: at the middle λ the hybrid reaches up to +74.25 pp (h1x8, 26.5 % collisions) where the k7 step alone gives +6.25 pp (93.25 %); at the largest λ every hybrid gives +99.75 to +100 pp with 0 % collisions (k7 alone +98 pp, 2 %). Select alone is 0.

- m2 g5 (attractor; exp_24 'Hybrid, all 8 cells' and 'Hybrid under the aligned energy'): select alone +62 pp wins; k7 alone "crashes (-.13 to -.21)", the hybrid "crashes". Collision-aware energy: best hybrid h2x16@k7:480 +31 pp vs b2:16 about +70 pp; "With larger lambda the hybrid collapses (collisions .7-.9)."
- m2 g7 (exp_24 'Hybrid results, m2 g7 / g8', job 66626104): best hybrid h1x4@k7 or h3x4@k7 at the middle λ +18 pp (32 %), below select alone (b3:4 +25 pp, 23 %) and about equal to the k7 step alone (+15 pp); at the small and large λ the hybrid collides (60-97 %).

### m3 (avoid_d58)

**Table 4.5 - m3 g5, select-then-k7-gradient hybrid, attractor energy: gain (pp) (collisions %) [λ] (bold = best hybrid per strength)**
`figures/exp24/cost_gain.csv`, panel 'm3 gap 5, attractor energy', family 'select + k7 gradient' (exp24 job 66626151), 400 eps per cell.

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| h1x4@k7 (NFE 32) | **+2** (79) [502] | +48.25 (33.25) [1010] | -14.75 (96.25) [2000] |
| h1x8@k7 (NFE 60) | -2.75 (84) [502] | +48.25 (33.25) [1010] | -16.5 (97.75) [2000] |
| h3x4@k7 (NFE 26) | **+2** (79.25) [502] | +50.75 (30.75) [1010] | -15.25 (96.75) [2000] |
| h3x8@k7 (NFE 46) | -1.75 (83.25) [502] | +41.5 (40) [1010] | -17 (98.5) [2000] |
| h5x4@k7 (NFE 20) | +1.5 (79.5) [502] | **+51.25** (30.25) [1010] | -16 (97.5) [2000] |
| h5x8@k7 (NFE 32) | +1 (80) [502] | +45 (36.5) [1010] | -16.25 (97.75) [2000] |

How to read: at the middle λ the hybrid gives +41.5 to +51.25 pp (30-40 % collisions), below the k7 step alone (+60.75 pp, 20 %); at the other λ both crash.

**Table 4.6 - m3 g5, select-then-k7-gradient hybrid, collision-aware energy (margin .04): gain (pp) (collisions %) [λ] (bold = best hybrid per strength)**
`figures/exp24/cost_gain.csv`, panel 'm3 gap 5, collision-aware energy', family 'select + k7 gradient' (exp24 hybrid_aligned), 400 eps per cell. Select-alone references: figures/exp24/aligned_nk.csv (m3 g5, collision-aware, k0 at N=8 / 16).

| Setting | Weakest λ: gain (coll.) [λ] | Middle λ | Strongest λ |
|---|---|---|---|
| h0x8@k7 (NFE 67) | **+38.75** (24) [502] | -5.5 (84) [1010] | -8.25 (88.5) [2000] |
| h0x16@k7 (NFE 131) | +34.25 (36.5) [502] | -14 (94.5) [1010] | -8.25 (88.75) [2000] |
| h1x8@k7 (NFE 60) | +26 (27) [502] | +7.25 (69.75) [1010] | -6.75 (87.5) [2000] |
| h1x16@k7 (NFE 116) | +33.25 (26) [502] | -4.75 (84.75) [1010] | -5.25 (85.5) [2000] |
| h2x16@k7 (NFE 101) | +32 (25) [502] | -4 (83.5) [1010] | -7.5 (87) [2000] |
| h3x8@k7 (NFE 46) | +32 (24.75) [502] | **+7.75** (69.25) [1010] | -10.5 (90.5) [2000] |

How to read: best h0x8@k7:502 +38.75 pp (24 %) vs collision-aware select alone b0:8 / b0:16 about +61.5 / +70.75 pp (collisions ~10 %): adding the k7 step hurts select here ("+.39 vs ≈ +.7").

- m3 g8 (exp_24 'Hybrid results, m3 g5 / g8', job 66626151; aligned: all-4-cells table): at the smallest λ the hybrid reaches +57 to +65 pp (0-7 % collisions) vs k7 alone +37 pp (28 %); at larger λ both give +65 pp (0 %). With the collision-aware energy the hybrid is also at the ceiling (+65 pp).
- Hybrid gate 66626082 (run on m3 g8; exp_24 'Select-then-guide hybrid (plan + gate)'), all passed: guided without event = old output (diff 0); λ-0 guided with an event = steered_ddim_sample (diff 0); h<k>x8@k7:0 = b<k>:8 at k 0 / 3 / 6 (diff 0); at λ 1310 the guided step lowers the selected energy E/E0 .960 -> .788 (k2) and .977 -> .856 (k5), lower in 100 % / 81 % of states; 27 ms vs 16 ms for select (batch 16).

### Pooled over m1-m3

**Table 4.7 - Hybrid vs its parts, 8 cells: gain (pp) (collisions %) (bold = best method per cell)**
Source: exp_24_iterated_select_2026-12-06.md, 'Hybrid, all 8 cells' table (jobs 66626083 / 66626103 / 66626104 / 66626151); attractor energy; 400 eps per cell.

| Cell | Select alone | k7 gradient alone | Select-then-k7 hybrid (best) |
|---|---|---|---|
| m1 g5 | **+69** | crashes (-19 to -26) | crashes (-21 to -26) |
| m1 g6 | +49 | +49 (15) | **+59 (6)** |
| m1 g7 | 0 | +83 (18) | **+91 (9)** |
| m2 g5 | **+62** | crashes (-13 to -21) | crashes |
| m2 g7 | **+25** | +15 | +18 |
| m2 g8 | 0 | +98 (2) | **+100 (0)** |
| m3 g5 | +18 | **+61 (20)** | +51 |
| m3 g8 | +17 | **+65 (0)** (+37 at the small λ) | **+65 (0)**, already at the small λ |

How to read: the hybrid is at least as good as the better part where k7 alone works (m1 g6, m1 g7, m2 g8, m3 g8) and "buys up to +.10 and fewer collisions"; it crashes where k7 crashes (m1 g5, m2 g5) and is below the better part on m2 g7 and m3 g5. With the collision-aware energy the hybrid is below select in 2 cells (m3 g5, m2 g5), equal on m1 g6, at the ceiling on m3 g8 (corrected from "worse than select alone"; exp_24 all-4-cells aligned table).

- **Iterated select** (m1 only; exp_24 'Iterated select, Avoid m1 gap 5'): "At matched compute, a second or third selection stage never beats one well-timed step. Three stages are worse and collide more."
- **Controls.** Re-noise-only, zero-noise and structured-noise controls were not run on Avoid (exp_29_renoise_control_2026-12-08.md ran its re-noise-only control on robomimic can / square / transport only). The energy-free re-noise at step k on Avoid is measured as the commitment curve (Table 5.1).

## 5. Diagnostics

### Commitment and policy-level quantities (one column per policy)

**Table 5.1 - Commitment curve: P(level-3 gap differs from base) after an energy-free re-noise at step k, % ± se (descriptive, not bolded)**
Source: exp_22 'Results B and commitment curves' (energy-free re-noise, P(level-3 gap differs)); values and se from the 'Avoid m1..m3' rows of figures/exp24/commitment.csv (exp_24 'pi0.5 commitment curve'), plotted in exp24 (`figures/exp24/commitment.csv`); 400 episodes per k per policy; no selection.

| Step k | m1 (avoid_d56) | m2 (avoid_d57) | m3 (avoid_d58) |
|---|---|---|---|
| k0 | 65.5 ± 2.38 | 64.75 ± 2.39 | 67.25 ± 2.35 |
| k1 | 62.5 ± 2.42 | 61.5 ± 2.43 | 69.5 ± 2.3 |
| k2 | 62.25 ± 2.42 | 62 ± 2.43 | 68 ± 2.33 |
| k3 | 56.5 ± 2.48 | 59.25 ± 2.46 | 65.5 ± 2.38 |
| k4 | 52.75 ± 2.5 | 51.5 ± 2.5 | 64 ± 2.4 |
| k5 | 42.25 ± 2.47 | 44.75 ± 2.49 | 51.5 ± 2.5 |
| k6 | 29.25 ± 2.27 | 28.5 ± 2.26 | 40.5 ± 2.45 |
| k7 | 11.75 ± 1.61 | 13.5 ± 1.71 | 22 ± 2.07 |

How to read: a fresh sample at k0 changes the level-3 gap in about two thirds of episodes for every policy; m1 and m2 close to 12-14 % at k7, m3 commits later (22 % at k7).

**Table 5.2 - Policy-level quantities used by the step rules and critics**
Sources: k*: exp_15 Results §1 and exp_25 'Predictions'; states: exp_22 'Estimators'; D* m1, closed-loop push and m2 2.66e-3: exp_22 'Results (A)'; calibration cells: exp_22 'Unstated choices'; D* m2 2.658e-3 / m3 1.835e-3: exp_24 'Held-out test' plan; MC-critic data and rates: exp_27 'Runs' (collection line).

| Quantity | m1 (avoid_d56) | m2 (avoid_d57) | m3 (avoid_d58) |
|---|---|---|---|
| Window-rule step k* (exp15 / exp25) | k3 | ≈k4 | ≈k4 |
| Estimator states (active chunk starts from 64 unsteered eps, exp22) | 891 | 1013 | 1081 |
| Per-policy D* (push calibration, env units) | 2.01e-3 (open loop, cal. cell m1 g5 N=4) | 2.658e-3 (cal. cell m2 g5 N=8; open-loop push at best k 2.66e-3) | 1.835e-3 (cal. cell m3 g5 N=2) |
| Closed-loop push at the true best select k | about 1.4-1.6e-3 (gaps 5 and 6, every N) | about 2.3-2.5e-3 | - |
| MC-critic data (exp27): episodes, chunks | 4,000, 73,828 | 4,000, 80,805 | 4,000, 77,470 |
| Base gap 5 / 6 / 7 / 8 rates in those 4,000 eps (%) and collisions (%) | 22 / 37 / 0 / 0; 41 | 20 / 3 / 49 / 0; 30 | 19 / 5 / 1 / 38; 39 |

- Estimator cost (exp22): "about 90 s on 1-2 CPUs per policy".
- Window-rule context (exp_17 'Re-plan (2026-12-01 late)'): Avoid's gap between the Gaussian-null and window midpoints is 0.8 steps (m1).

### m1 (avoid_d56)

**Table 5.3 - m1 g5, step rules vs truth: target-gap rate (%) of the chosen step per N (bold = rule matches the true best step)**
Source: exp_22_step_estimator_2026-12-04.md, 'Results (A)' table, m1 g5 rows (attractor energy, 400 eps per cell); push-cal calibrated on this cell at N=4; fixed window = k3 at every N. Rates are target-gap rates, not gains.

| N | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| True best step, rate | k0 78 | k1 91 | k2 95 | k3 94 | k5 94 | k5 93 | k5 92 | k6 88 |
| push-cal pick, rate | **k0 78** | **k1 91** | (cal.) | **k3 94** | k4 93 | **k5 93** | **k5 92** | k5 84 |
| Fixed window k3, rate | 68 | 88 | 94 | **94** | 89 | 81 | 69 | 51 |

**Table 5.4 - m1 g6 (held out for push-cal), step rules vs truth: target-gap rate (%) of the chosen step per N (bold = rule matches the true best step)**
Source: exp_22, 'Results (A)' table, m1 g6 rows; same protocol as Table 5.3; push-cal calibrated on m1 g5 N=4.

| N | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| True best step, rate | k1 72 | k1 78 | k2 82 | k3 85 | k4 85 | k4 81 | k4 78 | k5 73 |
| push-cal pick, rate | k0 66 | **k1 78** | **k2 82** | k4 77 | **k4 85** | k5 75 | k5 76 | **k5 73** |
| Fixed window k3, rate | 64 | 72 | 79 | **85** | 81 | 75 | 64 | 43 |

How to read: on held-out gap 6 push-cal's mean regret is 2.8 pp vs 8.9 pp for the fixed window step; the window step loses 30 pp at N=32 (exp_22 'Results (A)', text under the table).

- Open-loop energy gain at N=8, k0 (exp_22, bullets under 'When is select useless?'): gap 5 .043 vs gap 8 .047 (energy units): "open-loop gain does not predict usefulness" (gap 8 is unreachable).
- Base-eval variation, m1 g5: 16 % on the 32-episode gate vs 25.8 % on 400 episodes; 22 % in the 4,000-episode critic data. Gap 6: 35.5 % (400 eps), 36 % (exp25 table), 37 % (4,000 eps). Sources: exp_21 'robomimic Avoid (fork)' gate and 'Wave 2 results'; exp_25 'Predictions'; exp_27 'Runs'.

### m2 (avoid_d57)

**Table 5.5 - m2 g7 (held out, attractor energy), regret (pp) of preregistered step rules per N (bold = lowest mean)**
Source: exp_24, 'Held-out cells, first results (job 66588421)', m2 gap 7 regret table; 400 eps per cell, se ~3 pp; predictions written in `logs/exp24/heldout_predictions.json` before any rollout. Steps picked are in parentheses.

| Rule | N=2 | N=4 | N=8 | N=16 | Mean |
|---|---|---|---|---|---|
| push-cal (k0 / k0 / k3 / k4) | 5 | 22 | 0 | 0 | 6.8 |
| push-free (k0 / k4 / k5 / k6) | 5 | 6 | 6 | 9 | 6.5 |
| max-gain (k0 everywhere) | - | - | - | - | 28 |
| fixed k3 | 6 | 0 | 0 | 9 | **3.8** |

How to read: on this held-out cell the fixed k3 beats both push estimators; push-cal's N=4 miss (picks k0) is "the same pattern as m2 g5" (the m2 calibration picks k0 at N=4).

- m2 g5 (exp_22 'Results (A)' and 'Ground truth'): m1's D* transferred to m2 gives regret 11 / 29 / 11 pp at N = 4 / 8 / 16 (fails); per-policy calibration (cell m2 g5 N=8) is "exact at N = 2, 4, 16". exp22 truth: best k at N = 2 / 4 / 8 / 16 is k0 / k0 / k3 / k4 (target rates 48-83 %).
- Base-eval variation, m2 g5: 21 % (exp21), 21.25 % (exp24 CSV), 18-21 % (exp25), 20 % (4,000-episode critic data). Sources: exp_21 'Wave 3 results'; figures/exp24/aligned_nk.csv base column; exp_25 'Predictions'; exp_27 'Runs'.

### m3 (avoid_d58)
- m3 g5 "sits right at the boundary" of the 0.2 support rule (exp22); it is a gradient cell with the attractor but the best select cell with an aligned energy.
- Aligned-energy estimator example (exp_24 'Does the step estimator follow the aligned energy?'): "m3 g5 N=16, push-cal k6 (.28) vs truth k0 (.89)". These are most likely target-gap rates (28 % vs 89 %; base 18.5 % + k0 gain +70.75 pp = 89.25 %, derived), not gains.
- m3 g8: the support rule predicted select (support 35 %) but gradient wins: the attractor energy is misaligned there (the rule's only held-out miss; exp_24 12-cell regime table).
- Base-eval variation, m3 g8: 35 % (exp24) vs 38 % (4,000-episode critic data) (exp_24 'Held-out test' plan; exp_27 'Runs').

### Pooled over m1-m3

**Table 5.6 - Regime table, 12 cells: best select vs best gradient, gain (pp) (collisions %) (bold = winner)**
Source: exp_24_iterated_select_2026-12-06.md, 'Held-out m3 gap 7 (job 66588457) and the 12-cell regime table' (select and gradient on the attractor energy; exp21 / exp22 data for the 8 fitted cells, exp24 held-out jobs for the 4 held-out cells); 400 eps per cell. Rule: support >= ~20 % -> select, else gradient (threshold "read post hoc from 8 cells").

| Cell | Support (%) | Best select | Best gradient | Winner | Rule |
|---|---|---|---|---|---|
| m1 g5 | 26 | **+69** | +28 (k3, 44) | select | select |
| m1 g6 | 35.5 | **+49** | **+50** (k7, 15) | tie | select ~ |
| m1 g7 | 0 | 0 | **+83** (k7, 18) | gradient | gradient |
| m1 g8 | 0 | 0 | 0 | none | - |
| m2 g5 | 21 | **+62** | +20 (k2, 41) | select | select |
| m2 g6 | 3 | +4 | **+35** (k6-7, 37) | gradient | gradient |
| m2 g7 (held out) | 50 | **+25** | +16 (k7, 34) | select | select: PASS |
| m2 g8 (held out) | 0 | 0 | **+98** (k7, 2) | gradient | gradient: PASS |
| m3 g5 | 18.5 | +18 | **+61** (all, 20) | gradient | gradient ("borderline") |
| m3 g6 | 5 | ~0 | **+15** (all, 80) | gradient (weak) | gradient |
| m3 g7 (held out) | 1 | -1 | **+19** (k6-7, 80) | gradient (weak) | gradient: PASS |
| m3 g8 (held out) | 35 | +17 | **+65** (k7, 0) | gradient | select: FAIL |

How to read: the rule is right on 3 of 4 held-out cells. "Every cell with support < .06 gives select <= +.04." Revised statement: "select needs target support AND an energy aligned with success" (with the collision-aware energy, select reaches +51 pp on m3 g8, still below k7 +65 pp).

**Table 5.7 - Step estimators on the attractor energy: mean regret (pp) vs the true best select step (bold = lowest)**
Source: exp_22, 'Results (A)' text (regrets .018 / .022 / .079 / .45) and STEERING-RESULTS-2026-12-06.md §2 push-cal table; regret in target-rate units; 400 eps per cell.

| Rule | Cells | Mean regret (pp) |
|---|---|---|
| push-cal, calibrated on m1 g5 N=4 | m1, 15 cell x N | **1.8** |
| push-cal, per-policy calibration (m1 g5 N=4, m2 g5 N=8, m3 g5 N=2) | 29 test cells | 2.2 |
| push-free | 29 test cells | 7.9 |
| max-gain / gain-safe (always choose k0) | 29 test cells | 45 |

- The open-loop obstacle-risk proxy is flat (.07-.10) at every k, so it cannot pick a step (exp_22 'Results (A)').

**Table 5.8 - Step estimators on the collision-aware energy (margin .04): mean regret (pp) over 22 (cell, N) pairs (bold = lowest)**
Source: exp_24, 'Does the step estimator follow the aligned energy? (job 66669662, 4 min)' table; cells m1 g5 / g6, m2 g5 / g7, m3 g5 / g8; D* fixed from the exp22 attractor calibration. Verdict "NO" (push-cal does not transfer to an aligned energy).

| Rule | Mean regret (pp) |
|---|---|
| push-cal (fixed D*) | 14.6 |
| push-free | 22.0 |
| fixed k3 | 11.2 |
| max-gain (picks k0 in 21 of 22) | **7.6** |
| k0 (best-of-N) | **7.6** |

How to read: "the push estimator does not detect alignment". (The probe-rule script scores push-cal on held-out episodes 50-399 and gets 14.9 pp for the same setting, Table 5.9; the notes do not reconcile 14.6 vs 14.9.)

**Table 5.9 - Two-probe step rule vs alternatives: mean regret (pp) (bold = lowest per setting)**
exp24 `scripts/exp24/probe_rule.py`: probe = episodes 0-49 at N=16, scored on held-out episodes 50-399; regret vs the best step at the same N. Sources: exp_24 'Two-probe step rule' table (seed 0), 'Prospective probe-rule test: obstacle margin .02', 'Results, 2026-12-07 early morning' (seed-1 rows, all 6 cells); STEERING-RESULTS-2026-12-06.md §2 probe-rule table (pair counts).

| Setting | (cell, N) pairs | Always k0 | push-cal | Probe rule |
|---|---|---|---|---|
| Attractor, seed 0 | 30 | 28.1 | 4.4 | **2.7** |
| Collision-aware (m .04), seed 0 | 22 | 7.7 | 14.9 | **3.6** |
| Margin .02, prospective (rule frozen) | 24 | 13.0 | 7.7 | **2.0** |
| Attractor, seed-1 replicate (6 cells) | 24 | 21.8 | 5.4 | **3.0** |
| Collision-aware, seed-1 replicate (6 cells) | 24 | 8.0 | 14.1 | **3.3** |

How to read: the probe rule beats both single rules in every setting, including the prospective margin-.02 run. With 25 probe episodes the regrets are 2.7 / 3.4 pp (attractor / collision-aware). Probe calls: attractor "exploitable" on 5 of 6 cells (exception m3 g8, where k0 at N=16 is indeed best); collision-aware "aligned" on m2 g5, m3 g5, m3 g8, "exploitable" on m1 g5 / g6, m2 g7; margin .02: m1 g5 / g6, m2 g5 / g7 "exploitable", m3 g5 / g8 "aligned" ("both calls are right").

**Table 5.10 - Bootstrap 95 % CIs of the mean regret (pp) (bold = probe rule)**
`figures/exp24/probe_rule_bootstrap.txt`, 500 resamples, episode noise only (cells fixed); exp_24 'Bootstrap intervals for the probe rule'.

| Setting | Always k0 | push-cal | Probe rule | Probe - k0 | Probe - push-cal |
|---|---|---|---|---|---|
| Attractor | [27.2, 29.4] | [3.9, 5.3] | **[2.4, 3.8]** | [-26.3, -24.3] | [-2.0, -0.8] |
| Collision-aware | [7.0, 8.5] | [14.0, 16.1] | **[2.9, 4.4]** | [-4.7, -3.4] | [-12.5, -10.4] |
| Margin .02 | [12.4, 14.0] | [6.8, 8.8] | **[1.7, 2.8]** | [-11.6, -10.2] | [-6.4, -4.7] |
| Seed-1 attractor | [21.1, 23.1] | [5.0, 6.5] | **[2.6, 4.0]** | [-19.8, -17.9] | [-3.0, -2.0] |
| Seed-1 aligned | [7.6, 9.1] | [13.4, 15.4] | **[3.0, 4.4]** | [-5.5, -3.9] | [-11.7, -9.7] |

How to read: the CIs of the probe-rule regret exclude 0 in all 5 settings, and its difference to both alternatives excludes 0 in all 5.

**Table 5.11 - Frozen two-probe rule on the MC critic of the frozen policy (prospective): mean regret (pp) (bold = lowest)**
exp27b, `figures/exp27/probe_rule_n16.txt` / `_n32.txt`; exp_27_base_critic_2026-12-07.md 'exp27b result' table; 6 cells; rule frozen before the critic grids; held-out episodes 50-399. Preregistered: N <= 16 regret <= 5 pp and <= min(push-cal, k0) + 1 pp; N <= 32 <= 8 pp. Both CONFIRMED.

| Scope | Probe rule | push-cal only | k0 only | Probe 95 % CI | Probe - push-cal CI | Probe - k0 CI |
|---|---|---|---|---|---|---|
| N <= 16 (frozen), 24 cell x N | **1.0** | 5.1 | 9.7 | [0.8, 2.2] | [-4.6, -3.1] | [-9.2, -7.5] |
| N <= 32 (extension), 30 | **1.0** | 5.6 | 14.2 | [0.9, 3.4] | [-5.1, -2.2] | [-13.8, -10.7] |

- Single-rule CIs: N <= 16 k0 [9.2, 10.5], push-cal [4.7, 5.9]; N <= 32 k0 [13.7, 15.0], push-cal [5.2, 6.4] (figures/exp27/probe_rule_n16.txt and _n32.txt, last line).

**Table 5.12 - MC critic: true best step vs the probe rule's pick, per cell and N ("best / probe"; bold = match)**
`figures/exp27/probe_rule_n16.txt` and `_n32.txt` (held-out episodes 50-399).

| Cell | Probe call | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| m1 g5 | exploitable -> push-cal | **k0 / k0** | k0 / k2 | k2 / k4 | k3 / k5 | k4 / k5 |
| m1 g6 | exploitable -> push-cal | k1 / k0 | **k2 / k2** | k3 / k4 | k3 / k5 | **k5 / k5** |
| m2 g5 | exploitable -> push-cal | **k0 / k0** | k1 / k0 | k1 / k2 | k3 / k4 | **k4 / k4** |
| m2 g7 | exploitable -> push-cal | **k0 / k0** | k1 / k0 | k2 / k1 | k4 / k3 | k5 / k4 |
| m3 g5 | aligned -> k0 | **k0 / k0** | **k0 / k0** | **k0 / k0** | k1 / k0 | k1 / k0 |
| m3 g8 | exploitable -> push-cal | k1 / k0 | k1 / k3 | **k5 / k5** | **k6 / k6** | **k6 / k6** |

How to read: the rule often picks a neighbouring step, which costs little because the gain is flat near the optimum (mean regret 1.0 pp, Table 5.11).

**Table 5.13 - DSRL vs critic select per cell: success (%) (bold = higher of the two)**
DSRL: exp_25 Results 'DSRL's best step' table, stochastic success at 8k env steps, mean of 2 seeds, 100-episode evals, best of k0 / k2 / k4 / k6. Select: MC critic (β = 0; gain from figures/exp27/exp27.csv, beta 0, N=16, at the step in figures/exp27/probe_rule_n16.txt; best anywhere from exp_27 Results table / figures/exp27/summary.txt), step picked by the frozen probe rule at N=16 (no hindsight), 400 eps, seed 0; success = base + gain (derived, as plotted by `scripts/exp28/compare_figs.py`). The two use different eval protocols (env success vs target-gap rate).

| Cell | Base, select episodes (%) | DSRL best step: success (%) | DSRL k0 (%) | Select step (probe rule, N=16) | Select success (%) (derived) | Best select anywhere, MC critic (gain, pp) |
|---|---|---|---|---|---|---|
| m1 g5 | 25.75 | k0: **100** | 100 | k5 | 97.75 | +74.25 |
| m1 g6 | 35.5 | k0: **100** | 100 | k5 | 98.0 | +64.25 |
| m2 g5 | 21.25 | k2: 96 | 95 | k4 | **98.5** | +78.5 |
| m2 g7 | 50 | k0: **100** | 100 | k3 | 95.5 | +49.5 |
| m3 g5 | 18.5 | k2: 93 | 92 | k0 | **98.5** | +81.5 |
| m3 g8 | 35 | k2: 76 | 72 | k6 | **81.75** | +56.5 |

How to read: training-free select with a frozen-policy critic reaches 95.5-98.5 % on five cells, within about 2-5 pp of DSRL where DSRL is at 100 %, and above DSRL on m2 g5, m3 g5 and m3 g8. DSRL here is measured early (8k env steps); final DSRL success saturates near 100 % (exp_25 'Predictions', citing exp15).

**Table 5.14 - Sampler cost per call: overhead vs the unsteered sampler**
Sources: exp_21 'Avoid results' overhead line (CPU, batch 16) and 'Wave 2 results' (N scan); exp_24 Results 'Gate 66587673' and the hybrid gate (batch 16); exp_26 progress log 02:55, timing pilot 66839430 (batch 13, m3 g5); network evaluations (NFE) by the exp24 "ideal" count (PENDING choice: a branch at k adds 8 - k evaluations per extra candidate, a backward pass counts as 2; consistent with every row of `cost_gain.csv`, checked).

| Method | NFE per chunk | Measured overhead / wall time |
|---|---|---|
| Base sampler | 8 | exp26: 30 ms per call (batch 13) |
| Select b<k>:N | 8 + (N - 1)(8 - k) (e.g. b0:2 16, b4:8 36, b2:64 386) | exp21 wave 1: N=4 +8 %, N=8 +33 %; exp21 wave 2: N=2 +30 % to N=16 +300 %; exp24: b2:4 13.0 ms, b2:8 17.8 ms; exp26: b.:64 157 ms |
| Iterated select | e.g. s3-5:4 32 | exp24: s2-6:4 27.5 ms, s1-3-6:4 41.1 ms |
| Gradient, one step | 10 | exp21: +33 % (k7) .. +115 % (k0); exp26: k7 53 ms |
| Gradient, k6-7 / k2-4 / all | 12 / 14 / 24 | exp21: k2-4 +133 %, all +261 %; exp26: all 206 ms |
| Select-then-k7 hybrid | 20-131 (Tables 4.3-4.6) | exp24: 27 ms vs 16 ms for select (batch 16) |

- exp26: about 250 s per 400-episode condition (m3 g5) (exp_26 progress log 02:55).

**Table 5.15 - Select wall time relative to the base sampler, by N (range over steps k)**
`figures/exp24/cost_gain.csv` column wall_x_base; 400-episode runs; ranges over the k values run.

| N | m1 g6, attractor | m2 g8, attractor | m3 g5, attractor | m3 g5, collision-aware |
|---|---|---|---|---|
| 2 | 1.26-1.34x | 1.36-1.40x | 1.33-1.34x | 1.69-1.72x |
| 4 | 1.74-1.75x | 1.51-1.52x | 1.74-1.75x | 1.89x |
| 8 | 2.18-2.46x | 1.39-1.41x | 2.48-2.50x | 1.86-1.87x |
| 16 | 3.86-4.01x | 1.82-1.84x | 3.92-4.20x | 2.55-2.59x |
| 32 | 7.36-7.79x | - | 7.95-10.76x | 4.84-4.92x |
| 64 | 13.55-14.21x | - | 14.19-17.60x | 9.41-9.96x |

**Table 5.16 - Cost vs gain: best gain (pp) (collisions %) per family and its NFE, 4 panels (bold = best gain per panel)**
`figures/exp24/cost_gain.csv`; best row per family = max gain over the CSV rows (derived from the CSV; rechecked 2026-12-09); 400 eps per row.

| Panel | Gradient | Select | Iterated select | Select-then-k7 hybrid |
|---|---|---|---|---|
| m1 g6, attractor | k7:5960, NFE 10: +49.5 (15) | b4:8, NFE 36: +49.25 (14.5), 2.46x wall | s3-5:4, NFE 32: +48.5 (16.5), 3.13x wall | **h1x8@k7:3000, NFE 60: +59 (5.5)** |
| m2 g8, attractor | k7:2510, NFE 10: +98 (2) | b0:2, NFE 16: 0 (37.25) | - | **h1x4@k7:2510, NFE 32: +100 (0)** |
| m3 g5, attractor | **all:568, NFE 24: +61 (20.5)** (k7:1010, NFE 10: +60.75 (20)) | b0:2, NFE 16: +18.5 (36.75) | - | h5x4@k7:1010, NFE 20: +51.25 (30.25) |
| m3 g5, collision-aware | all:568, NFE 24: +59.5 (22) | **b2:64, NFE 386: +75.75 (5.75), 9.89x wall** | - | h0x8@k7:502, NFE 67: +38.75 (24) |

How to read: with the attractor energy one k7 gradient step (10 NFE) reaches +49.5 pp on m1 g6, which select only matches at 36 NFE; with the collision-aware energy select keeps rising with compute: +48 pp at 32 NFE, +61.5 at 64, +70.75 at 128 and +75.75 pp at 386 NFE (m3 g5; cost_gain.csv rows b0:4 / b0:8 / b0:16 / b2:64; exp_24 'Paper figures').

**Table 5.17 - Environment interaction: DSRL vs the MC critic's data (chunks of 4 actions)**
Sources: exp_25 (8k comparison point, 15k budget, 4 steps x 2 seeds; DSRL budgets are env steps); `cfg/adsrl/avoid_m1.yaml` act_steps: 4 (chunks = env steps / 4); exp_27 'Runs' (chunks per policy, collection time, grid job times); `scripts/exp28/compare_figs.py` (figure michael_rollout_cost.png).

| Item | Env interaction (chunks of 4 env steps) |
|---|---|
| One DSRL run, to the 8k comparison point | 2,000 (8,000 env steps) |
| One DSRL run, full | 3,752 (15,008 env steps) |
| DSRL sweep behind Tables 1.1 / 1.4 / 1.6, per cell (4 steps x 2 seeds x 15k) | 30,016 (120,064 env steps) |
| MC-critic data per policy (4,000 eps; shared by all target gaps of that policy) | m1 73,828; m2 80,805; m3 77,470 |
| OmniGuide energies (attractor, collision-aware) | 0 beyond the evaluation itself |
| Two-probe rule | 50 probe episodes at N=16 (25 also tested) |

How to read: the critic's data costs about 21-39x one DSRL run (on the mean of 77,368 chunks; 19.7-40.4x per policy) and about 2.6x the whole per-cell DSRL sweep, but is collected once per policy and needs no RL training; exp27 collection took 39 min on 27 CPUs for 3 x 4,000 episodes, and each critic grid job 2.1-3.0 h on 28 CPUs.

## 6. Figures and videos

Files in `report/presentation-assets-2026-12-09/` (folder in brackets) that show the Avoid policies m1-m3. Charles's figures cover other tasks and are not listed. Captions checked against the image files and, for the videos, the recorded conditions in scripts/demo/slurm/avoid_demo.sbatch.

| File | Shows (Avoid part) |
|---|---|
| [1_control] michael_commitment.png | Commitment curve by step (Table 5.1): Avoid still open early; also π0.5 for contrast |
| [2_rl] michael_avoid_dsrl_curves.png | DSRL at k0 / k2 / k4 / k6, 12 runs each: k0 collapses in 10 / 12 runs, k4 in 0 / 12 (Tables 1.1, 1.4, 1.6, 1.8) |
| [3_guidance] michael_gradient_cost_gain.png | Gain vs network evaluations on Avoid: one late gradient step is the cheapest gain (Table 5.16) |
| [4_best_of_n] michael_gain_vs_N_three_steps.png | Gain vs N for k0, the best fixed middle step and the last step; 9 settings, 6 of them the Avoid MC-critic cells |
| [4_best_of_n] michael_regret_three_steps.png | The same as one regret number per step and setting |
| [4_best_of_n] michael_avoid_all_steps.png | Avoid, all steps k0-k7, gain vs N (MC critic of the frozen policy; Tables 3.7-3.48) |
| [5_choosing_k] michael_probe_rule.png | Two-probe rule regret 1.0-3.6 pp vs k0-always and calibrated-always, 6 Avoid settings (Tables 5.9-5.11) |
| [6_comparing_families] michael_avoid_dsrl_vs_select.png | Per Avoid cell: base, DSRL best step, critic select at the probe-rule step, N=16 (Table 5.13) |
| [6_comparing_families] michael_rollout_cost.png | Env interaction: one DSRL run 2,000-3,752 chunks (8k-15k env steps) vs critic data ≈ 77k chunks per policy (Table 5.17) |
| [videos] avoid_1_base_policy_modes.mp4 | Same start, same policy (m2), different noise -> different gaps; unsteered m2 reaches gap 5 in 21 % of episodes (exp_21 'Wave 3 results') |
| [videos] avoid_2_when_to_branch.mp4 | Attractor energy, m2: step 0 with N=8 reaches gap 5; step 0 with N=64 is gamed (collision); step 5 with N=64 reaches gap 5 |
| [videos] avoid_3_collision_aware_energy.mp4 | Collision-aware energy is still gamed at step 0, N=64; step 3, N=64 reaches gap 5 (400 eps: +24 pp vs +78 pp, exp_24 'Large N' table; matches m2 g5 in Table 3.20) |
| [videos] avoid_4_learned_value_exploited.mp4 | m3 with a DSRL critic (k6, seed 2; exp_26 'Final results': k0 at N=64 -0 pp with 82 % collisions, best k5 +36 pp): step 0, N=4 reaches gap 5; step 0, N=64 collides; step 5, N=64 reaches gap 5 |
| [appendix] michael_branching_fan.png | Illustration: candidates branched at an early vs a late step |
| [appendix] michael_avoid_attractor_nk.png | N x k law with the attractor energy (exp21; Tables 3.1, 3.9, 3.17, 3.34) |
| [appendix] michael_avoid_collision_aware_nk.png | N x k law with the collision-aware energy (exp24; Tables 3.10, 3.18, 3.35) |
| [appendix] michael_margin_sweep.png | Collision-margin sweep at N=16 (exp24; Tables 3.3, 3.12, 3.21, 3.28, 3.38, 3.44) |
| [appendix] michael_energy_law.png | Best step vs N under four energies, m2 g5 / m3 g5 (exp26; Tables 3.20, 3.37) |
| [appendix] michael_dsrl_critic_nk.png | Select with DSRL's own critic as the energy (exp26; gap-5 DSRL-critic tables) |
| [appendix] michael_exp17_curves.png | DSRL step sweep on LIBERO-PRO, Avoid and transport (1-3 seeds per curve; early window-rule test); only the Avoid panel belongs here |

## Did not hold (for the Did-not-hold tab)
- **"Selection cannot leave the support; gradient leaves it by crashing"** (exp21 wave 2, from m1 g8: every select and gradient condition 0 / 400, gradient collisions 46-99 %). Corrected in wave 3: "Late single gradient step can leave the support (correction of the gap-8 reading above, which held only for gap 8)" (m1 g7 k7 +83 pp). Source: exp_21 wave 2 / wave 3.
- **DSRL k0 deterministic-eval "AUC 0.800" rows** (exp25 first summary). Retracted: "a deterministic actor and the deterministic Avoid reset make all 50 episodes identical, so success is 0 or 1"; "the first summary's 'AUC 0.800' rows for k0 were exactly this". Arms are compared on stochastic evals instead. Source: exp_25, Measurement problems.
- **exp25 preregistered learning-speed metric** (mean deterministic success over the early evals; first env step with success >= 90 %). Not measurable: "No evaluations ran between 1k and 4k env steps" (initial rollouts bypass the eval callback), so curves start at 5k / 8k "where most arms have already learned". Source: exp_25.
- **exp25 stochastic table file** `figures/exp25_stoch_table.txt` contains only an error line ("/.venv-pi05/bin/python: No such file or directory"); the table exists only in the note (used here). Source: the file itself (one line) and exp_25 'Measurement problems' (names it as the table file).
- **"The N x k law holds for a learned energy in 17 of 18 critic runs"** (exp26). Corrected 2026-12-07 to "15 of 16". Source: exp_26.
- **"Select beats gradient on -Q by +.4-.6"** (exp26). Corrected 2026-12-07 to "+.24 to +.63" because the earlier range "held on m3 only". Source: exp_26 / STEERING §9.
- **"The tolerated push measures how far the energy can be trusted, so an aligned energy has a larger tolerated push"** (exp24). Retracted: "the push estimator does not detect alignment" (aligned-energy push-cal regret 14.6 pp vs 7.6 pp for k0). Source: exp_24.
- **"Aligned-energy hybrid is worse than select alone"** (exp24). Corrected: "holds for 2 of 4 cells only" (m3 g5, m2 g5; equal on m1 g6, ceiling on m3 g8). Source: exp_24.
- **Seed-1 probe-rule regrets, "first, partial" rows** (3 cells): attractor k0 18.0 / push-cal 1.7 / probe 1.7 pp; aligned 4.3 / 19.4 / 4.0 pp. Superseded by the all-6-cell rows (Table 5.9). Source: exp_24.
- **exp26 partial reads during the 2026-12-07 cluster outage** (e.g. m3 g8 DSRL-critic-at-k6 "k0 gain .34 -> -.03 at N=32, collisions .70"; "m1 g6 and m3 g8 follow predictions 1 and 3"). Superseded by the completed second-gap grids (Tables 3.13-3.14, 3.29-3.30, 3.45-3.46); consistent with them. Source: exp_26.
- **exp26 m3 26-episode preview** (base 4 %; b0:4 92 %, 4 % collisions; b0:64 81 %; b7:4 4 %; b7:64 12 %; k7 15 %; all 23 %). The author marks it "not a result". Source: exp_26 timing pilot 66839430.
- **exp26 first 400-episode m3 rows** (critic trained at k0, N=2 success: b1:2 56 %, b2:2 55 %, b3:2 49 %, b4:2 41 %, b5:2 30 %). Preliminary; superseded by Table 3.39 (consistent). Source: exp_26.
- **exp28 "partial read at 18:00" success rates for Avoid** ("m1 g5 b3:8 1.000 (base .258)"; "m3 g5 b0:8 .998 (base .185)"; "m1 g5: .993 at N4 -> .600 at N32" for k0). Preliminary; superseded by the exp27 final grids (Tables 3.7, 3.41). Source: exp_28.
- **exp21 32-episode gate** (m1 base 16 %, 41 % collisions; b3:4 94 % success with 6 % collisions; gradient k3 at .003 28 % with 72 % collisions). Superseded by the 400-episode runs (base 25.8 %). Source: exp_21.
- **exp24 m3 g8 gradient "first results"** ("A late gradient step wins: k7 +.37 (collisions .28, below base), k6-7 +.31, k6 +.22") while the job was still running. Superseded by the final job 66588445 (k7 +65 pp at the two larger strengths; +37 pp is the smallest-strength value). Source: exp_24.
- **Iterated / three-stage select as a better use of compute** (exp24 hypothesis): did not hold on m1 g5 or m1 g6 (Tables 4.1, 4.2). Recorded as a negative result, not a retraction. Source: exp_24.
- **exp24 prediction "with the aligned energy the gain saturates at k0-k1"**: FAILED (driven by m2 g5 / m3 g5; k0 falls at N = 32 / 64 and the best step moves later). Recorded as a negative result. Source: exp_24 large N.
- **exp25 hypothesis "DSRL's best step = aligned select's best step, per task"**: not supported (negative result). Source: exp_25.

### Numbers not resolved (both kept, with sources)
- m2 g6 best gradient k6-7: +34 pp (exp21 wave 3 text) vs +35 pp (exp22 support table and exp24 regime table).
- m2 g7 k7 gradient alone: +16 pp (held-out job 66588421, regime table) vs +15 pp (hybrid job 66626104 and 8-cell table).
- m1 g6 k7 gradient: +49 (exp21 wave 3), +50 (exp24 regime table), +49.5 (`cost_gain.csv`, used here).
- Push-cal regret under the collision-aware energy: 14.6 pp (exp24 estimator job) vs 14.9 pp (`probe_rule.py`, episodes 50-399).
- exp15 m1 g5 DSRL: "One seed unless stated" (exp_15 Results header) vs "GPU, 3 seeds for k0 / k3 / k6" (exp25's restatement).
- m2 g5 base: 21 % / 21.25 % / 18-21 %; m1 g6 base: 35.5 % vs 36 % (exp25).
- exp24 m3 g5 aligned-estimator example ".28" / ".89": unlabelled in the note; most likely target-gap rates.
- exp25 m2 g5 reward-swap k2 at 15k: missing in the note.
