# Results inventory, part A: exp_0 .. exp_9 (2026-11-03 .. 2026-11-09)

Source notes (all in `adsrl_window/`): exp_0_setup_pilot, exp_1_regression_base_eval, exp_2_wave0_can,
exp_3_wave1_square_transport, exp_4_bound_sweep_can, exp_5_transport_6M, exp_6_furniture, exp_7_pi0_libero,
exp_8_structured_noise, exp_9_lowfreq_abase. Numbers are copied verbatim from the notes; anything computed here is
labelled "derived". "det" = deterministic eval (actor mean), "stoch" = stochastic eval. Unless a row says otherwise,
robomimic finals are "mean of the last 3 det evals, 200 eps each, 1 seed".

## Summary

- **Coverage.** Base models: DPPO diffusion MLP policies on robomimic can / square (DDIM K=8) / transport (K=20 chosen);
  DPPO Furniture-Bench diffusion MLP (ta8/td100) on one_leg_low / lamp_low / round_table_low; π0 (`pi0_libero`, openpi)
  on LIBERO-10 (LIBERO-Long) tasks 4, 6, 8 (base evals on tasks 0-9). **No π0.5 and no D3IL Avoid results in these notes.**
- **Families.** Almost everything is family (1), RL on the noise (DSRL fixed k, adaptive k = ADSRL, uniform-random k),
  plus RL-adjacent baselines (residual SAC on actions, constant-noise CEM). **No gradient-guidance results.** Best-of-N:
  a single smoke number (can, N=1 0.725 vs N=8 0.70, 40 eps). Many diagnostics (authority vs k, w=0-at-k, base evals).
- **Finding 1 (can, Wave 0, exp_2):** final det success k0 .932, k1 .957, k2 .952, k3 .920, k4 .902, k5 .877, k6 .840,
  k7 .773; adaptive ρ.5 .938, ρ.25 .947; uniform-k .932; residual β.1 .487 / β.3 .530; CEM .09. True base 0.421 (n=1500),
  but w=0 at k=1 with no RL already gives 0.826 (n=1500): most early fixed-k gain is the mode-seeking re-noise, not RL.
- **Finding 2 (square / transport, exp_3, exp_5):** square fixed k0-7 .948/.965/.945/.958/.960/.953/.925/.812, adaptive
  .937/.955/.975, uniform .948/.960/.958 (saturated). Transport at 3M: k0/3/5/8/11/14/16/19 .387/.487/.440/.203/.250/
  .198/.217/.150; at 4.792M: k3 .75, k5 .77, k0 .77 ... k19 .17; adaptive mean .60 vs random-k mean .69 at 4.024M
  (adaptive not better than random k). Residual SAC ≈0 on square/transport.
- **Finding 3 (can noise-bound sweep, exp_4):** widening the bound c helps late steps (k7 .773 → .813 / .852 at c=2 / 3;
  k6 .840 → .923 at c=3) but kills k=0 at c=3 (.000 for the entire run; step-0 stoch .005).
- **Finding 4 (π0 / LIBERO-10, exp_7 → exp_9):** DSRL-π0's tiled 32-d noise is off-distribution (mean base 0.87 full vs
  0.15 tiled over 10 tasks); exp_7 k>0 / adaptive runs ended below plain π0 (e.g. task 8 k3 det 0.08). exp_8 control:
  raw 1600-d x_T in the obs alone breaks k=0 (task 4 det 0.14 vs 0.82). exp_9 fix (lowfreq m=3 + a_base obs):
  k=0 0.93/0.99/0.99, k=3 0.93/0.98/0.95, adaptive(detach) 0.91/0.97/0.95 on t4/t6/t8 — near ceiling, methods inseparable.
- **Finding 5 (furniture, exp_6):** sweep cancelled by user before results; only k=0 DSRL stabilization: `stab_ags8_buf8M`
  det 0.72 at 44M env steps (base 0.42–0.45); without fixes k=0 collapsed (LC2 det 0.000).

---

## 1. DPPO diffusion MLP — robomimic **can** (DDIM K=8)

Checkpoint: DPPO `robomimic-pretrain/can/.../checkpoint/state_*.pt` (exact path in `dsrl/cfg/robomimic/dsrl_can.yaml`;
note does not spell out the file name).

### 1.1 RL on the noise

**exp_1 §Verdict — k=0 regression vs upstream DSRL-NA** (3 seeds/arm; mean success over evals at 72k–192k env steps; SE across seeds). Status: final.

| arm | stoch | det | job |
|---|---|---|---|
| upstream DSRL-NA | 0.493 +- 0.032 (0.557, 0.456, 0.467) | 0.461 +- 0.030 | 57503563 (s1, s2), 57555939 (s3) |
| train_adsrl k=0, x_T in all inputs (old) | 0.180 +- 0.008 (0.174, 0.171, 0.195) | 0.144 +- 0.005 | 57503563, 57555939 — **invalidated**: "Every run of the old Step 1 code (x_T everywhere) is invalid for comparing k values" |
| train_adsrl k=0, xT_inputs=none (new default at k=0) | 0.533 +- 0.014 (0.552, 0.505, 0.542) | 0.476 +- 0.031 | 57555939 |

- Final eval at 200k (k=0 none): 0.555/0.525/0.570 stoch. Step-0 evals of k=0-none reproduce upstream's per-seed init actor: det s1 0.000 vs upstream 0.000, s2 0.355 vs 0.395; stoch s3 0.285 vs 0.275.

**exp_1 §Task A — per-eval regression curves** (job 57503563, 200 eps, can). The k0 columns use the OLD code (x_T in all inputs) → **invalidated** for k comparisons (reason above); upstream columns valid.

| env steps | up s1 stoch | up s2 stoch | k0(old) s1 stoch | k0(old) s2 stoch | up s1 det | up s2 det | k0(old) s1 det | k0(old) s2 det |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.675 | 0.495 | 0.665 | 0.705 | 0.000 | 0.395 | 0.565 | 0.485 |
| 48k | 0.290 | 0.375 | 0.210 | 0.255 | 0.250 | 0.240 | 0.130 | 0.145 |
| 72k | 0.460 | 0.435 | 0.160 | 0.250 | 0.405 | 0.365 | 0.180 | 0.195 |
| 96k | 0.465 | 0.490 | 0.105 | 0.195 | 0.345 | 0.435 | 0.040 | 0.220 |
| 120k | 0.595 | 0.415 | 0.170 | 0.105 | 0.545 | 0.435 | 0.180 | 0.090 |
| 144k | 0.635 | 0.345 | 0.155 | 0.165 | 0.550 | 0.280 | 0.145 | 0.145 |
| 168k | 0.610 | 0.515 | 0.205 | 0.175 | 0.680 | 0.525 | 0.115 | 0.145 |
| 192k | 0.575 | 0.535 | 0.250 | 0.135 | 0.590 | 0.485 | 0.165 | 0.130 |
| 200k (final) | | | 0.280 | 0.315 | | | 0.230 | 0.240 |

- Note: "Mean over 72k-192k (stoch): upstream 0.505, k0 0.172. Gap ~0.33 with per-eval SE ~0.035." Step-0 eval 0.50–0.71 stoch vs 0.375 base eval (different eval seed).

**exp_1 §Fixed k=4, xT_inputs all vs actor_noise_critic** (job 57562281, 2 seeds, 200k env steps; stoch). Status: final ("all" arm = old behaviour, shown to be worse).

| env steps | all s1 | all s2 | anc s1 | anc s2 |
|---|---|---|---|---|
| 48k | 0.090 | 0.045 | 0.370 | 0.590 |
| 96k | 0.215 | 0.280 | 0.565 | 0.485 |
| 144k | 0.210 | 0.345 | 0.635 | 0.600 |
| 192k | 0.290 | 0.420 | 0.700 | 0.545 |
| 200k | 0.275 | 0.355 | 0.680 | 0.545 |

- 72–192k mean (stoch): all 0.272 (0.250, 0.294); actor_noise_critic 0.551 (0.585, 0.518). Det: 0.262 vs 0.536. |a − a_base| ~0.67 for both (vs ~1.3–1.6 at k=0). Note: "k=4 (0.551) is on par with k=0 (0.533) on can at 200k (2 vs 3 seeds; not a claim)".

**exp_1 §Smoke tests** (job 57503563, 50k env steps, 1 seed; preliminary/smoke):
- adaptive: k_entropy 1.3–1.9 (log 8 = 2.08), pi_k_entropy 1.05–1.25 by 32k+; |a − a_base| 0.61 → 0.93–1.04; success 0.675 → 0.11–0.17 at 50k.
- fixed k=4 (kill/resume test): |a − a_base| ~0.6 (vs 1.4–1.7 for k=0); success 0.62 → 0.18–0.22.

**exp_2 Wave 0 — all methods on can, seed 1, 1M env steps** (xT_inputs=auto; det, mean of last 3 evals, 200 eps). Status: final per progress log (Results section never written).

| run | final det | first det eval ≥0.8 at |
|---|---|---|
| fixed k0 (DSRL) | .932 | 408k |
| fixed k1 | .957 | 216k |
| fixed k2 | .952 | 312k |
| fixed k3 | .920 | 312k |
| fixed k4 | .902 | 216k |
| fixed k5 | .877 | 696k |
| fixed k6 | .840 | 552k |
| fixed k7 | .773 | never |
| adaptive ρ=0.5 | .938 | 216k |
| adaptive ρ=0.25 | .947 | 408k |
| uniform-random k | .932 | 408k |

- Interim det success at 0 / 72k / 120k (exp_2 log 2026-11-03 19:58): k0 0.00/0.31/0.49, k1 0.775/0.625/0.725, k2 0.76/0.525/0.665, k3 0.655/0.685/0.725, k4 0.56/0.445/0.495, k5 0.60/0.57/0.665, k6 0.585/0.495/0.61, k7 0.545/0.505/0.54, adaptive ρ0.5 0.71/0.55/0.72, ρ0.25 0.69/0.56/0.625, uniform-k 0.64/0.41/0.57. "k0 det is 0.00 at step 0 (stoch 0.70) ... Flagged, not investigated."
- Caveat (note): compare each fixed-k run against its own w=0 row (§1.4), not base.

**exp_3 Wave 1, can seeds 2–3** (C1 pack, 1M; det mean of last 3). Status: final per progress log (Results never written).
- adaptive ρ0.5 s2/s3 .923/.940; uniform-k s2/s3 .913/.928. (Seed 1 = Wave 0 above.) Residual s2/s3 finals not given in the note.
- First evals (det, step 0 → first trained eval at 120k): adaptive s2/s3 .605/.685 → .665/.62; uniform-k s2/s3 .635/.615 → .77/.55; residual s2/s3 .14/.095 → .32/.245.

**exp_4 Noise-bound sweep (steer.w_scale = c), can, seed 1, 1M env steps** (det, mean of last 3 evals, 200 eps; c=1 = Wave 0 runs). Status: final per progress log (Results "(pending)").

| k | c=1 (Wave 0) | c=1.5 | c=2 | c=3 |
|---|---|---|---|---|
| 0 | .932 | .927 | .932 | .000 ("stayed at ~0 for the entire run") |
| 4 | .902 | .902 | .965 | .933 |
| 6 | .840 | .858 | .868 | .923 |
| 7 | .773 | .765 | .813 | .852 |

- Step-0 stoch eval (untrained actor, 200 eps): k0 c1.5 .565, c2 .28, c3 .005; k4 .575/.455/.155; k6 .445/.525/.385; k7 .465/.435/.33. k0 c3 mean |a − a_base| 2.45.
- Hypothesis in note (prediction, not result): k7 at c=3 should reach ≈.90+ if authority is the whole story; observed .852.

**Other RL baselines (not noise steering) — exp_2 / exp_3**
- Residual SAC (action residual da ∈ [−β, β], obs [s, a_base]), seed 1, 1M: final det β=0.1 .487, β=0.3 .530 (exp_2 log 09:10). Step-0 det (untrained actor mean) 0.42 (β=0.1), 0.39 (β=0.3). Status: final. By: "baselines agent".
- exp_3 flag: residual β=0.3 step-0 on can .095–.14 (seeds 2/3) vs .39 for Wave 0 seed 1; |a − a_base| det ≈0.48 on can; attributed to random actor-init mean β·tanh(μ_init), "not a code change".
- Constant-noise CEM (one fixed w at k=0; pop 16, 8 eps/candidate, 15 iters, 576k search env steps): final w 0.09 ± 0.02 success (200 eps, det) vs base 0.375; best candidate 0.375 over 8 eps; scores ~0 until iteration 11, candidate mean ~0.1 after. Caveat (note): "Treat the CEM result as 'how good can a single fixed noise get', not as a tuned replication." By: baselines agent. Status: final.

### 1.2 Guidance
- None in exp_0..exp_9.

### 1.3 Best-of-N
- exp_2 log 2026-11-03 19:00 (baseline smoke, srun 57598652/57599513): best-of-N on checkpoint `k4_actor_noise_critic_s1` — N=1: 0.725, N=8: 0.70 over 40 eps. Status: smoke/preliminary (40 eps; also run "on a fresh adaptive ckpt", no number given).

### 1.4 Diagnostics / controls / base evals

**Base policy (exp_1 Task B, deterministic DDIM from x_T ~ N(0,I))**: can K=8 0.375, SE 0.034, n=200. Status: superseded by recheck below (within 1.4 SE).

**exp_2 base re-check** (job 57750992; 3 seeds × 500 eps, K=8). By: "base-recheck agent". Status: final.

| condition | success (n=1500) | binomial SE | per-seed |
|---|---|---|---|
| base, fresh x_T ~ N(0,I) each chunk | 0.421 | 0.013 | 0.428 / 0.408 / 0.428 |
| w = 0 at k = 1 | 0.826 | 0.010 | 0.824 / 0.820 / 0.834 |
| x_T = tanh(N(0,I)) at k = 0 | 0.705 | 0.012 | 0.682 / 0.714 / 0.718 |
| upstream init stochastic eval (seeds 1/2/3) | 0.533 | (between-seed SE 0.114) | 0.726 / 0.542 / 0.332 |

- Note: "The true base success is 0.42 ± 0.013"; "The w=0, k=1 gain is real (+0.40, more than 30 SE) and needs no RL ... RL gains at k≥1 should be compared against 0.83, not 0.42."

**exp_2 no-RL per-k reference** (job 57609034; 200 eps; w=0 / w~N(0,I) at step k; SE ~0.035). By: "base-eval-wk agent". Status: final.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| w=0 | 0.055 | 0.815 | 0.760 | 0.735 | 0.615 | 0.615 | 0.545 | 0.530 |
| w~N(0,I) | 0.485 | 0.665 | 0.635 | 0.525 | 0.525 | 0.510 | 0.510 | 0.455 |

- Note: "The gauss sanity check FAILS: gauss is not equal to base" — sampler re-noises the posterior mean x0_hat (mode-seeking), "not DDPM resampling". At k=0 gauss 0.485 vs 0.375 "probably eval noise".

**exp_2 constant-noise diagnostic** (job 57599276, one 20-episode batch): fresh x_T per chunk 0.70, w=0 0.10, four random constant w ~ N(0,I) 0.00/0.00/0.00/0.05; x_T = w via base_action matched k=0 path (max diff 0.0). Later note: 14/20 at true rate 0.42 has p ≈ 0.01, "most likely an unlucky small sample". Status: preliminary.

**exp_1 debug job 57485874**: upstream det eval at init (actor mean w=0, x_T=0) 0/10 success on can vs 7/10 stochastic. Explained in exp_2 recheck ("Upstream's 7/10 does not measure the base policy").

**Authority (no training)**
- exp_1 (`results/authority/`, 500 dataset states × 64 w), mean per-dim action std / mean ‖a − a_base‖ for k=0..7: 0.131/1.22, 0.096/0.98, 0.090/0.88, 0.080/0.77, 0.071/0.67, 0.061/0.55, 0.051/0.44, 0.036/0.28.
- exp_4 (`results/authority_wscale/authority_can_K8_dataset_clip1_c*.csv`, w ~ clip(N(0,I), ±1)·c, mean per-dim action std):

| k | c=1 | c=1.5 | c=2 | c=3 |
|---|---|---|---|---|
| 0 | 0.084 | 0.141 | 0.232 | 0.463 |
| 4 | 0.045 | 0.075 | 0.123 | 0.287 |
| 6 | 0.034 | 0.055 | 0.081 | 0.154 |
| 7 | 0.025 | 0.039 | 0.053 | 0.083 |

**Bugs / invalidations (can)**
- exp_1: x_T (28 iid dims) in every network input broke k=0 learning → old-code runs invalidated (see §1.1).
- exp_1: duplicate final-eval rows at an eval boundary — fixed 2026-11-03 14:20.
- exp_2: eval-protocol bug, NOT fixed: `eval_env.seed()` has no effect on initial states; "estimates are unbiased, but evals cannot be reproduced and 'same episode seeds' comparisons (base_eval_wk comment, CEM, the spot check) are not paired."
- exp_2: packs idled ~1.5–4 GPU-h after finishing (bare `wait` on `nvidia-smi dmon`); no effect on results.

### 1.5 Throughput / compute (can)
- exp_0 single run (DSRL-NA can, H100, job 57464151): 45.2 env steps/s; 15.7 ms/grad step; updates 88.7% of `learn`; initial eval 36.6 s (~3.3% of wall); base rollout 1501 vec steps 57 s; SM% mean 52%; MaxRSS 17.4 GB.
- exp_0 packing (eval off), agg env steps/s no-MPS / MPS: N=1 46.0 / 44.3; N=2 51.4 / 83.6; N=4 54.7 / 139.8; N=6 54.8 / 167.4; N=8 54.3 / 179.2; MPS speedup 1.0x/1.9x/3.2x/3.8x/4.0x. ms/grad no-MPS 17.4/31.1/58.6/87.6/117.9, MPS 18.1/19.1/22.9/28.7/35.7.
- exp_0 cost per 1M env steps: single ~6.4 h; 4/GPU+MPS ~8.3 h (~2.1 GPU-h); 6/GPU ~10.3 h (~1.7); 8/GPU ~12.8 h (~1.6).
- exp_1 (6-pack MPS): training-only env steps/s per run upstream 30–31, k0 30, k4 27–33, adaptive 26; 4-pack upstream 38–42, k0 38–39; overall 28 env steps/s (200k in 119 min), adaptive 22.6, k4 24.1; aggregate ~175 env steps/s = 3.9x single.
- exp_2: pack A (6/GPU) 24.3–24.5 steps/s; pack B k6 23.6, k7 22.4, uniform 21.6, adaptive 19.9. Residual smoke ~67 env steps/s single run. CEM 9.4 min wall.
- exp_3 C1: adaptive 15.9, uniform-k 16.1, residual ~30 env steps/s. exp_4 projection ~11.4 h/run; packs took 10:52 and 10:46.

---

## 2. DPPO diffusion MLP — robomimic **square** (DDIM K=8)

### 2.1 RL on the noise

**exp_3 Wave 1, square, 2M env steps** (det, mean of last 3 evals). Status: final per progress log 2026-11-05 16:45 (Results "Pending").

| run | final det |
|---|---|
| fixed k0..k7 (seed 1) | .948 / .965 / .945 / .958 / .960 / .953 / .925 / .812 |
| adaptive ρ=0.5 s1/s2/s3 | .937 / .955 / .975 |
| uniform-k s1/s2/s3 | .948 / .960 / .958 |
| residual SAC β=0.3 (3 seeds) | .005–.10 |

- First evals, det, step 0 → first trained eval (96k; residual 160k): k0 .23→.355, k1 .465→.435, k2 .525→.735, k3 .485→.595, k4 .445→.515, k5 .435→.445, k6 .495→.39, k7 .535→.48, adaptive s1/s2/s3 .525/.455/.50 → .50/.465/.545, uniform-k .495/.495/.45 → .51/.545/.53, residual s1/s2/s3 .015/0/0 → .095/.035/.025.
- Flag (note): untrained residual β=0.3 near 0 on square (≤.045).

### 2.2 Guidance / 2.3 Best-of-N
- None.

### 2.4 Diagnostics / base evals
- Base (exp_1 Task B): K=8 0.505, SE 0.035, n=200.
- exp_2 no-RL per-k reference (200 eps, w=0 / w~N(0,I)): k0 0.185/0.525, k1 0.360/0.645, k2 0.480/0.600, k3 0.460/0.565, k4 0.570/0.515, k5 0.485/0.550, k6 0.505/0.545, k7 0.515/0.520. Note: "square w=0 is below base for k=1-3 (0.36-0.48), unlike can".
- Authority (exp_1), std/‖a − a_base‖ k=0..7: 0.078/0.72, 0.067/0.63, 0.063/0.58, 0.056/0.51, 0.047/0.44, 0.041/0.38, 0.034/0.30, 0.013/0.11 ("Square's last step is nearly powerless").

### 2.5 Throughput
- exp_3 (train rate / eff env steps/s): fixed k0–k5 23.4 / 20.3; k6/k7 20.8 / 21.7; adaptive 19.0 / 17.5; uniform-k 15.8 / 14.4; residual 33. Base eval wall 4.4 min per 200 eps.

---

## 3. DPPO diffusion MLP — robomimic **transport** (DDIM K=20 used for training)

### 3.1 RL on the noise

**exp_3 step-0 evals** (stoch/det, untrained actor): k0 .355/.015, k3 .37/.165, k5 .34/.295, k8 .335/.295, k11 .27/.19, k14 .33/.275, k16 .29/.27, k19 .22/.17; adaptive s1–s3 det .29/.29/.32; uniform-k det .265/.295/.325; residual det 0/0/.005.

**exp_3 at the 3M budget** (det, mean of last 3; fixed k seed 1). Status: 3M snapshot, final for exp_3; runs continued in exp_5 (and exp_10, not in this part).

| run | det at 3M |
|---|---|
| fixed k0 / k3 / k5 / k8 / k11 / k14 / k16 / k19 | .387 / .487 / .440 / .203 / .250 / .198 / .217 / .150 |
| adaptive ρ=0.5 s1/s2/s3 | .328 / .615 / .485 (mean .48) [exp_5 log] |
| random (uniform) k s1/s2/s3 | .517 / .610 / .532 (mean .55) [exp_5 log] |
| residual SAC β=0.3 | ~0 ("0–1% success after 3M steps", exp_5) |

- Base reference in note: "base ~.19-.30". Earlier snapshot (exp_3 log 11-05 16:45): adaptive latest .315/.635/.455, uniform .44/.525/.49 at 2.69M (preliminary, superseded by 3M).
- Note: "Transport early-training drop (to 1-10% around 0.9-1.4M) recovered after ~1.6M."

**exp_5 continuation 3M → 6M** (same runs resumed; residual not continued). Status: preliminary snapshots only — the note's Results section is empty; no 6M finals in this note (continued to 9M in exp_10).

| snapshot | k0 | k3 | k5 | k8 | k11 | k14 | k16 | k19 |
|---|---|---|---|---|---|---|---|---|
| 3.256M (first post-resume eval, det) | .535 | .495 | .49 | .21 | .34 | .13 | .265 | .13 |
| 3.768M (det) | .575 | .70 | .71 | .505 | .51 | .19 | .44 | .19 |
| 4.792M (det; mean of last 3 at 4.28–4.79M) | .77 | .75 | .77 | .67 | .59 | .32 | .42 | .17 |

| snapshot | adaptive ρ=0.5 s1/s2/s3 | random k s1/s2/s3 |
|---|---|---|
| 3.256M (det) | .33 / .635 / .475 | .515 / .655 / .58 |
| 4.024M (mean of last 2) | .45 / .75 / .59 (mean .60) | .64 / .76 / .67 (mean .69) |

- Caveat (note): replay buffer 500k chunks (4M env steps), FIFO overwrite of the warm start from ~4M on. Report v10 compares methods at the furthest common step (4.0M summary, 4.8M fixed-k sweep).

### 3.2 Guidance / 3.3 Best-of-N
- None.

### 3.4 Diagnostics / base evals

**exp_1 Task B, base success vs DDIM K** (binomial SE; pooled seed 0 (200) + seed 1 (400) where both). Status: final (pooled); the 200-ep first pass ("K=20 and K=10 both 0.140 vs K=100 0.215 (diff 7.5 +- 3.8 pts, inconclusive)") is superseded.

| K | success | SE | n |
|---|---|---|---|
| 100 | 0.210 | 0.017 | 600 (0.215 / 0.2075) |
| 50 | 0.203 | 0.020 | 400 |
| 25 | 0.183 | 0.019 | 400 |
| 20 | 0.195 | 0.016 | 600 (0.140 / 0.2225) |
| 15 | 0.085 | 0.020 | 200 (schedule truncated at t=84, "not comparable") |
| 10 | 0.168 | 0.015 | 600 (0.140 / 0.1825) |

- Note: vs K=100, K=20 is −1.5 +- 2.3 pts, K=10 −4.2 +- 2.2 pts; K=20 chosen ("exp_1 decision: K=20").

**exp_2 no-RL per-k reference** (K=20, 600 eps, SE ~0.018; w=0 / w~N(0,I)): k0 0.032/0.185, k3 0.150/0.248, k5 0.285/0.270, k8 0.265/0.237, k11 0.270/0.215, k14 0.300/0.233, k16 0.300/0.237, k19 0.235/0.222. Note: "On transport, w=0 is above gauss at k>=5."

**Authority (exp_1)**, std/‖a − a_base‖:
- K=10, k=0..9: 0.081/1.78, 0.072/1.63, 0.068/1.51, 0.063/1.36, 0.056/1.19, 0.050/1.04, 0.044/0.89, 0.038/0.73, 0.029/0.54, 0.011/0.19
- K=20 (k=0,5,10,15,19): 0.083/1.81, 0.073/1.55, 0.057/1.15, 0.041/0.78, 0.011/0.18
- K=100 (k=0,25,50,75,99): 0.088/1.88, 0.081/1.66, 0.064/1.27, 0.048/0.91, 0.012/0.17
- exp_3: |a − a_base| det ≈0.96 for untrained residual β=0.3 on transport.

### 3.5 Throughput
- exp_3 (first ~35 min): fixed k 33.8–34.2 env steps/s (4/GPU); adaptive 22.5–22.8; uniform-k 22.7–23.1; residual 62.8–64.6. Step-0 eval 20–25 min; 640k warm start ~1 h 10 min.
- exp_5: fixed ~100k–102k env steps/h; adaptive/random ~62k–65k/h. Base eval wall 13–16 min per 200 eps.

---

## 4. DPPO Furniture-Bench diffusion MLP (ta8 / td100, `state_8000.pt`)

Checkpoints: `<furn>_low_dim_pre_diffusion_mlp_ta8_td100/<date>/checkpoint/state_8000.pt` (one_leg 2024-07-22_20-01-16,
lamp 2024-07-23_01-28-20, round_table 2024-07-23_01-28-26). exp_6 status: "Paused — sweep cancelled 2026-11-07 (user
switched to the π0/LIBERO direction)". Phase 0 delegated to a subagent (per note). 1 seed throughout.

### 4.1 one_leg_low

**RL on the noise — learning checks (fixed k0, n=1024, K=20)** (det eval 1024 eps). Status: preliminary; none ends above base (0.41–0.45).

| run | utd / batch | updates | train success (stoch) | det eval |
|---|---|---|---|---|
| LC1 58358241 | 8 / 256 | 12k | 0.46 → 0.21 | 0.444 → 0.458 (4.3M) → 0.331 (7.9M) → 0.108 (11.5M); \|a−a_base\| 0.49 → 1.21 (cancelled) |
| LC2 58371275 | 32 / 1024 | 20k | 0.47 → 0.005 | 0.439 → 0.000 (4.3M), \|a−a_base\| 1.31 (cancelled: "collapsed fully") |
| LC3 58377125 | 64 / 256 | 225k (cancelled 3h57m) | 0.46 → 0.19 → 0.40–0.46 | 0.448 (table; 0.45 in log) → 0.27/0.34/0.42/0.29/0.24/0.37/0.44/0.44 over 30M; table: last 0.44 (26M); "never above base" |
| LC4 58382134 | 64 / 256 + trust region 0.3 | 230k | 0.46 → 0.16 → 0.55 (16M) → 0.44 | 0.417 (table; 0.42 in log) → 0.36 (4.3M) → 0.54 (7.9M) → 0.54 → 0.60 (15.1M) → 0.48 → 0.42 → 0.37 (26M) → 0.42 (29.6M) |

- Verdict (note): "neither LC3 nor LC4 ends above base (0.41–0.45 at this K=20). The trust region removes the early collapse and gives a transient gain (+15 pts at 15M) that is not held."
- Adaptive n=2048 pilot (f6_pbig2048 58365079): det eval 0.433 at 5.8M, no stall; the k0 n=2048 run "printed one training episode then made no progress" (no error) — failed-run, not reproduced.

**RL on the noise — k=0 stabilization pilot (K=10, utd 64, NC 32, batch 256)** (det eval 1024 eps; base 0.40–0.45). Status: preliminary (pilot), 1 seed + one replicate.

| run (job) | variant | det eval curve | status |
|---|---|---|---|
| stab_ags8_buf8M (58465133) | actor 8× per 64 critic steps, 8M buffer | 0.42 → 0.19 → 0.55 → 0.43 → 0.58 → 0.51 → 0.53 → 0.58 → 0.60 → 0.56 → 0.63 → 0.57 → **0.72** (44M env steps, 349k updates); train success 0.70 | adopted into configs ("learns") |
| stab_ags8_buf8M_s2 (58529901) | seed replicate | 0.43 → 0.19 → 0.40 → 0.41 | running at last log |
| stab_ws0.5 (58465108) | w_scale 0.5 | 0.44 → 0.37 → 0.50 → 0.47 → 0.49 → 0.53 (18.7M); \|a−a_base\| ≈0.5; "plateaus at 0.44–0.53" | marginal |
| stab_ws0.5_ags8_buf8M (58492373) | combination | 0.45 → 0.38 ... 0.42–0.55; 0.59 at 29.6M | running at last log |
| stab_ws0.5_b1024_u256 (58509866) | ws0.5, batch 1024, utd 256 | 0.44 → 0.49 → 0.56 (7.9M) | running at last log |
| stab_ws0.5_b1024_u128 (58509863) | ws0.5, batch 1024, utd 128 | 0.43 → 0.48 → 0.47 | running at last log |
| stab_ws0.5_b2048_u256 (58509865) | ws0.5, batch 2048, utd 256 | 0.42 → 0.46 | running at last log |
| (00:40 summary of the three ws0.5 batch variants) | | 0.53 / 0.46 / 0.56 at 7.9–11.5M | |
| stab_b1024_u128_ags16_buf8M (58529906) | no w_scale | 0.45 → 0.25, \|a−a_base\| 1.01 | cancelled ("same early collapse") |
| stab_ws0.25 (58502710) | w_scale 0.25 | 0.43, 0.43, 0.43 | cancelled ("bound is too tight") |
| stab_ags4_buf8M (58502712) | actor 4× per 64 | 0.43 → 0.28 → 0.41 → 0.38 → 0.55 → 0.58 → 0.57 | failed-run: PhysX `cudaMainGjkEpa` crash after 2.4 h (23M) on H100 |
| stab_n256 (58465131) | n=256 | 0.41 → 0.37 → 0.34 → 0.31 after 107k updates | cancelled (falling, below base) |
| stab_tr_lr1e-4 (58465110) | trust region 0.3 + lr 1e-4 | 0.43 → 0.37 → 0.24 → 0.36 → 0.29 after 129k updates | cancelled |
| stab_n256_tr_lr1e-4_ags16 (58465132) | combination | 0.40 → 0.16 → 0.18 → 0.34 → 0.37 → 0.30 after 169k updates | cancelled |

- Throughput of stab_ags8_buf8M incl. evals: 2.64k env steps/s = 9.5M/h on H100 (≈228M per 24 h).

**Main sweep**: 19 runs (fixed k {0,2,4,7} of K=10, adaptive ρ=0.5 and uniform-k on [0,2,3,4,5,6,7,8], residual β=0.05 on one_leg) launched 2026-11-07 10:30 and **cancelled by user 11:00** — no results.

**Other RL baseline — residual SAC smoke** (β=0.3, 64 envs): untrained-actor det eval 0.00 (base 0.44), |a−a_base| 0.92; 0.20 after 3 training episodes; train success 0.00. Note: "β=0.3 is far too large here" → β=0.05 chosen.

**Diagnostics / base evals** (w = x_T ~ N(0,I), deterministic DDIM, 1024 eps; ±1.96·SE):
- K=100 0.414 (±0.03); K=20 0.421 / 0.418 (2 seeds); K=10 0.405; DPPO DDPM-100 sampler 0.408.
- GPU smoke (64 envs, K=20): 0.44 (±0.12). K=10 chosen (−0.9 pts vs K=100).

**Throughput (one_leg, H100, 1 process/GPU, K=20 unless noted)**: n=64 k0 utd2 base 540 env steps/s, 91 s/episode; n=256 base 2.1k, k0 utd 4/16 1.86k/1.37k (3.6/10.7 updates/s), adaptive 1.85k/1.32k; n=1024 base 5.1k, k0 utd 4/16/64 4.71k/3.89k/2.26k (2.3/7.6/17.7 updates/s; 153/186/319 s/episode), adaptive utd 4/16 4.74k/3.75k; k0 utd 32 batch 1024 2.75k; n=2048 adaptive utd 16 6.14k (base 7.9k). Sim 1.61 s per 1024-env chunk; grad step ≈31 ms k0, ≈36–37 ms adaptive, ≈41 ms at batch 1024. Update cost benchmark (K=10, ms/grad step): batch 256 → 21.0 (18.5 with actor every 8th), 1024 → 27.2 (23.5), 2048 → 40.0 (33.5). MPS: 4 processes crash; 2 processes without MPS ~7% lower aggregate (eval 306 s vs 140 s alone).

### 4.2 lamp_low
- **Base** (A100, 1024 eps): K=100 0.033 (±0.011); K=20 0.040 / 0.036; K=10 0.025 (±0.010); DDPM-100 0.043. Note: "Low lamp/round_table base success is real for these checkpoints, not a DDIM artifact."
- RL: sweep cancelled; lamp fixed_k0 (58697200) "ended after 4 min with exit 0 (not investigated)". Smoke 58450888 (adaptive, uniform-k, residual β=0.05, kill/resume) ran end to end — no success numbers.
- Throughput (A100, K=10, n=1024, k0 utd16): base 3.6k env steps/s, training 2.91k, 5.7 updates/s, 352 s/episode; 1024-ep eval 299 s; sim+acting 2.27 s per vec step.
- Failed: lamp/round_table crash on H100 at any batch size (PhysX GJK/EPA kernel) → A100 only.

### 4.3 round_table_low
- **Base** (A100, 1024 eps): K=100 0.033 (±0.011); K=20 0.050; K=10 0.050 (±0.013); A100 probe 256 envs K=20 0.035 (±0.02).
- RL: sweep cancelled, no results.

---

## 5. π0 (`pi0_libero`, openpi flow VLA, Euler N=10) — LIBERO-10 (LIBERO-Long)

Checkpoint `gs://openpi-assets/checkpoints/pi0_libero` (the s3 bucket no longer exists). Steps k ∈ {0..9}. All RL runs
1 seed (seed 0), 1M env steps unless noted; eval: stoch 50 eps + det one episode per init state (50). Phase 0 delegated
to a subagent; reviews by "Fable" (per notes). exp_7 status: "Sweep complete (2026-11-08); fixed k>0 and adaptive
underperform — investigating before analysis" (cause later attributed to tiled noise + raw x_T obs, exp_8/exp_9).

### 5.0 Cross-task statements (not split per task in the notes)
- exp_7 Phase 0 base, mean over 10 tasks: full noise 0.866 (0.87 in the k-table); tiled 0.15; k2-full 0.13; k5-full 0.20; k8-full 0.39; k5-tiled 0.16; k8-tiled 0.22.
- exp_7 sweep, mean |a − a_base| at end (range over tasks 4/6/8): k0 0.20–0.25, k3 0.34–0.37, k6 ~0.18, k8 ~0.12, adaptive 0.13–0.18.
- exp_7 adaptive chose k=9 ~45% and k=0 only ~1–5% (per-task histograms below).
- exp_9: all 12 runs completed 1M in 3.3–4.3 h; "each eval has about ±0.06 SE"; "1 seed per cell".

### 5.1 LIBERO-10 task 4 ("white mug on left plate, yellow-white mug on right plate")

**RL on the noise**

| exp / run | setting | metric | value | status |
|---|---|---|---|---|
| exp_7 learning check 58746513 | k=0, tiled w, 400k | stoch 50-ep evals every ~25k | 0.38, 0.12, 0.16, 0.08, 0.20, 0.86, 0.34, 0.60, 0.42, 0.60, 0.00, 0.50, 0.68, 0.58, 0.62, 0.78, 0.56 | preliminary |
| exp_7 learning check, final eval (job 58768865, A100) | k=0, 400k, 200 eps | det / stoch, \|a−a_base\| | 0.52 / 0.59, 0.44 (vs base 0.72) | final for check |
| exp_7 adaptive check 58750263 + resumed 58762999 | adaptive ρ=0.5, 400k | stoch 50-ep evals | 0.22→0.36→0.30→0.54→0.38→0.46→0.48→0.38→0.42 \| resumed 0.40, 0.50, 0.50, 0.60, 0.50, 0.42, 0.56; k use spread over all 10 | preliminary |
| exp_7 fixed k6 check 58764361 | k=6, full x_T, to 229k | stoch evals | 0.30 (start), 0.28, 0.14, 0.28, 0.20, 0.12, 0.34, 0.24, 0.16, 0.30 ("no clear trend") | cancelled at 55 min |
| exp_7 GPU smoke 58792094/58794207 | adaptive, full x_T | stoch / det | start 0.40 / 0.86; 17,371: 0.38 / 0.78; 32,761: 0.04 / 0.00 | smoke |
| exp_7 sweep | k=0 (DSRL), tiled w | stoch (mean last 3) / det (final) | 0.73 / 0.82 | final as run |
| exp_7 sweep | k=3, tiled w, x_T full obs | stoch / det | 0.17 / 0.20 | final as run; confounded (tiled noise + 1600-d x_T obs, exp_8) |
| exp_7 sweep | k=6 | stoch / det | 0.33 / 0.34 | same caveat |
| exp_7 sweep | k=8 | stoch / det | 0.34 / 0.50 | same caveat |
| exp_7 sweep | adaptive ρ=0.5 | stoch / det | 0.29 / 0.30; final k hist (k0..9) 65 48 84 25 129 17 125 80 29 469 | same caveat |
| exp_8 structured b=1.0 | k=0, structured layout, x_T obs | det (stoch) at end | 0.76 (0.84); range through training 0.74–0.86 | final (interim log; Results never written) |
| exp_8 structured b=2.5 | k=0 | det (stoch) at end | 0.64 (0.78) | final (interim log) |
| exp_8 control (tiled + x_T obs) | k=0, force_xt_obs | det (stoch) final | 0.14 (0.20) vs exp7 k0 0.82 | final; "The 1600-d x_T observation alone destroys k=0 DSRL learning" |
| exp_9 lowfreq m=3 + abase, b=2.5 | k=0 | det, mean last 3 | 0.93 | final |
| exp_9 lowfreq + abase | k=3 | det, mean last 3 | 0.93 | final |
| exp_9 lowfreq + abase | adaptive (k-entropy detach, ρ=0.5) | det, mean last 3 | 0.91 | final |
| exp_9 structured + abase, b=1 | k=0 | det, mean last 3 | 0.85 | final |
| exp_9 table row "exp7 tiled k=0 (mean of last 3)" | | det | 0.83 | as quoted in exp_9 (differs from exp_7 log: det final 0.82, stoch mean-last-3 0.73) |
| exp_9 progress (17:50) | t4_k0_lf3 | det start → ~52k → ~102k | 0.86 → 0.72 → 0.78 | preliminary |
| exp_9 progress | wstruct_abase b=1 | det | 0.80 → 0.84 → 0.76 | preliminary |
| exp_9 t4_k3_lf3 59007658 | | | failed-run: LIBERO worker EOFError at 13 min (4th occurrence); resubmitted 59013803 | |
| exp_7 t4_ad 58796596 | | | failed-run: LIBERO worker EOFError after ~11 min; resubmitted 58812242 | |

- exp_9 adaptive final det k histogram, task 4: "k=0 and k=3 most common, k=9 rare" (no counts given).

**Diagnostics / base evals**
- Plain π0 (full N(0,I) noise): 0.72 (exp_7 Phase 0, 50 eps); 0.72 (200 eps, seed 1, job 58767251); 0.76 (SE 0.030, zero-noise job 200 eps). exp_8/exp_9 use 0.76.
- Tiled noise (DSRL-π0 layout), no RL: 0.12.
- Starting points (random tiled w, no RL; job 58737084): k2-full 0.04, k5-full 0.10, k8-full 0.20, k5-tiled 0.00, k8-tiled 0.06.
- Zero-noise baseline (w=0 at k, 200 eps, SE ≈ 0.025), k=0..9: 0.88, 0.85, 0.86, 0.875, 0.875, 0.84, 0.85, 0.865, 0.835, 0.81 ("removing the noise helps at every k (+5 to +12 points)").
- Noise-pattern diagnostic (100 eps each, k=0/3/6/8): iid N(0,I) 0.82/0.76/0.79/0.78; tiled N(0,I) 0.06/0.14/0.03/0.12; fresh agent tiled (tanh(N(0,1)), rms 0.63) 0.45/0.35/0.39/0.44; fresh agent iid 0.78/0.87/0.84/0.86.
- exp_9 eval_at_start (z=0) of lowfreq runs: 0.82–0.86.

### 5.2 LIBERO-10 task 6 ("white mug on plate, pudding right of plate")

**RL on the noise**

| exp / run | setting | metric | value | status |
|---|---|---|---|---|
| exp_7 sweep | k=0 (DSRL), tiled | stoch (mean last 3) / det (final) | 0.95 / 0.96 | final as run |
| exp_7 sweep | k=3 | stoch / det | 0.51 / 0.52 | final as run; confounded (exp_8) |
| exp_7 sweep | k=6 | stoch / det | 0.57 / 0.60 | same caveat |
| exp_7 sweep | k=8 | stoch / det | 0.57 / 0.72 | same caveat |
| exp_7 sweep | adaptive ρ=0.5 | stoch / det | 0.68 / 0.62; k hist 12 19 1 4 37 54 154 101 47 500 | same caveat |
| exp_8 structured b=1.0 | k=0 | det (stoch) at end | 0.78 (0.84); range 0.72–0.94 | final (interim log) |
| exp_8 structured b=2.5 | k=0 | det (stoch) | 0.88 (0.86) | final (interim log) |
| exp_8 control t6 | tiled + x_T obs | — | failed-run 58944002 (LIBERO EOFError at 15 min, 3rd occurrence) → resubmitted 58978647; no final number in note | |
| exp_9 lowfreq + abase b=2.5 | k=0 / k=3 / adaptive(detach) | det, mean last 3 | 0.99 / 0.98 / 0.97 | final |
| exp_9 structured + abase b=1 | k=0 | det, mean last 3 | 0.86 | final |
| exp_9 table row "exp7 tiled k=0 (mean of last 3)" | | det | 0.97 | as quoted (exp_7 log: det final 0.96, stoch mean-last-3 0.95) |
| exp_9 progress (17:50) | t6_k3_lf3 / t6_k0_lf3 / wstruct_abase | det | 0.92 → 0.86 → 0.94 → 0.90 / 0.82 → 0.56 → 0.94 / 0.86 → 0.76 → 0.94 | preliminary |
| exp_7 t6_k0 58796597 | | | failed-run: EOFError after ~11 min → 58812245 | |

- exp_9 adaptive final k histogram, task 6: "spread over k=0–4, few late" (no counts).

**Diagnostics / base evals**
- Plain π0: 0.78 (exp_7 Phase 0, 50 eps); 0.79 (200 eps, seed 1); 0.78 (SE 0.029, zero-noise job).
- Tiled: 0.06. Starting points: k2-full 0.08, k5-full 0.12, k8-full 0.30, k5-tiled 0.06, k8-tiled 0.08.
- Zero-noise (w=0 at k=0..9): 0.875, 0.87, 0.85, 0.80, 0.86, 0.865, 0.855, 0.85, 0.805, 0.81.
- Noise-pattern (k=0/3/6/8): iid 0.82/0.77/0.76/0.79; tiled 0.12/0.07/0.13/0.30; fresh agent tiled 0.58/0.58/0.61/0.60; fresh agent iid 0.82/0.82/0.84/0.82.
- exp_9 eval_at_start (z=0): 0.82–0.92.

### 5.3 LIBERO-10 task 8 ("both moka pots on stove")

**RL on the noise**

| exp / run | setting | metric | value | status |
|---|---|---|---|---|
| exp_7 sweep | k=0 (DSRL), tiled | stoch (mean last 3) / det (final) | 0.83 / 0.94 | final as run |
| exp_7 sweep | k=3 | stoch / det | 0.15 / 0.08 | final as run; confounded (exp_8) |
| exp_7 sweep | k=6 | stoch / det | 0.10 / 0.10 | same caveat |
| exp_7 sweep | k=8 | stoch / det | 0.18 / 0.30 | same caveat |
| exp_7 sweep | adaptive ρ=0.5 | stoch / det | 0.27 / 0.32; k hist 49 106 134 71 60 11 32 140 155 468 | same caveat |
| exp_8 smoke 58929946 | k=0 structured b=2.5, 21.5k | stoch (12 eps) / det (50) | 10.5k 0.58 / 0.74; 21.5k 0.33 / 0.40; eval_only det 0.36 | smoke ("too short to read anything into") |
| exp_8 structured b=1.0 | k=0 | det (stoch) at 952k | 0.76 (0.62); range 0.68–0.96 | interim (exp_9 quotes 0.70 for this run — see ambiguities) |
| exp_8 structured b=2.5 | k=0 | det (stoch) at 954k | 0.72 (0.82); dipped to 0.10 at 151k | interim |
| exp_8 control (tiled + x_T obs) | k=0 | det | 0.06–0.20 throughout (vs exp7 k0 0.94) | at ~850k (interim) |
| exp_8 warmup observation | random z, 12-env rounds | train success | tiled 0/12 + 0/12 vs structured 0.75 (9/12) | "tiny samples" |
| exp_9 smoke 59000504 | k=3 lowfreq m=3 + abase b=2.5, 33k | det / stoch (12 eps) | det 0.92 (10.6k), 0.02 (21.6k), 0.02 (33k); stoch 0.67, 0.17, 0.00; entropy 32.7 → −2.6, temperature 0.26 → 0.0025 | smoke |
| exp_9 adaptive smoke (keep) 59015676 | adaptive, lowfreq+abase | stoch / det | start 0.67 / 0.72; 10.4k 0.50 / 0.50; 22k 0.25 / 0.46; 33.7k 0.33 / 0.30; head log_std ≈ −0.8 | smoke |
| exp_9 adaptive check (detach) 59016545 | 20k steps | (order as in note) | 10.7k 0.42 / 0.74; 21.8k 0.08 / 0.04; det k_hist 714 of 1296 on k=9; log_std −0.35 | smoke ("Far too early to judge") |
| exp_9 lowfreq + abase b=2.5 | k=0 / k=3 / adaptive(detach) | det, mean last 3 | 0.99 / 0.95 / 0.95 | final |
| exp_9 structured + abase b=1 | k=0 | det, mean last 3 | 0.87 | final |
| exp_9 table row "exp7 tiled k=0 (mean of last 3)" | | det | 0.89 | as quoted (exp_7 log: det final 0.94, stoch mean-last-3 0.83) |
| exp_9 progress (17:50) | t8_k0_lf3 / t8_k3_lf3 / wstruct_abase | det start → ~52k → ~102k | 0.78 → 0.02 → 0.76 / 0.84 → 0.00 → 0.88 / 0.62 → 0.64 → 0.84 | preliminary |

- exp_9 adaptive final det k histogram, task 8 (k0..9): 115 187 169 63 77 70 29 46 37 6 ("mostly k=1–2 ... No drift toward late steps").

**Diagnostics / base evals**
- Plain π0: 0.66 (exp_7 Phase 0, 50 eps); 0.675 (200 eps, seed 1); 0.655 ± 0.034 (zero-noise job, 200 eps).
- Tiled: 0.02. Starting points: k2-full 0.00, k5-full 0.02, k8-full 0.04, k5-tiled 0.04, k8-tiled 0.02.
- Zero-noise (w=0 at k=0..9, 200 eps, SE ≈ 0.035): 0.44, 0.435, 0.39, 0.40, 0.455, 0.40, 0.45, 0.365, 0.38, 0.53; |a−a_base| 0.089 → 0.026 ("Removing the noise hurts at every k on this task").
- Noise-pattern (k=0/3/6/8; 14/16 conditions done): iid 0.61/0.68/0.70/0.64; tiled 0.01/0.01/0.05/0.03; fresh agent tiled 0.16/0.13/0.18/–; fresh agent iid 0.50/0.51/0.49/–.
- exp_9 eval_at_start (z=0): 0.72–0.84; Fable note: det at 10.6k (z≈0, 3 low-freq modes zeroed) 0.92 vs plain π0 0.655.

### 5.4 LIBERO-10 other tasks (base evals only; exp_7 Phase 0, 50 eps, SE ≈ 0.06; starting points job 58737084)
Columns: full noise / tiled / k2-full / k5-full / k8-full / k5-tiled / k8-tiled.
- task 0 (alphabet soup + tomato sauce in basket): 0.96 / 0.32 / 0.30 / 0.34 / 0.46 / 0.34 / 0.32. Sanity 58742186 with full 50×32 Gaussian w: k2 0.86, k5 0.94, k8 0.94; tiled w at k9 (t=0.1) 0.80. Throughput (task 0, H100): k0 12 envs 470k env steps/h, 245 updates/s; 20 envs ≈510k/h; adaptive 236 updates/s (443k/h); 2 runs packed 243k + 199k = 440k/h → 1 run/GPU. Smoke: π0 call 0.041 s (b1) H100, 0.085 s A100, 0.058 s RTX PRO 6000 (after XLA flag fix; first attempt failed compiling).
- task 1 (cream cheese + butter in basket): 0.98 / 0.30 / 0.30 / 0.42 / 0.78 / 0.46 / 0.56
- task 2 (stove on + moka pot on it): 0.96 / 0.08 / 0.08 / 0.10 / 0.34 / 0.04 / 0.18
- task 3 (black bowl in bottom drawer, close it): 0.92 / 0.30 / 0.14 / 0.34 / 0.46 / 0.24 / 0.38
- task 5 (book in back compartment of caddy): 0.88 / 0.16 / 0.14 / 0.22 / 0.44 / 0.24 / 0.24
- task 7 (alphabet soup + cream cheese in basket): 0.94 / 0.16 / 0.16 / 0.32 / 0.62 / 0.18 / 0.32
- task 9 (yellow-white mug in microwave, close it): 0.86 / 0.02 / 0.02 / 0.04 / 0.22 / 0.04 / 0.04

### 5.5 π0 guidance / best-of-N
- None in exp_7..exp_9.

### 5.6 π0 throughput (other)
- exp_9: lowfreq+abase fixed-k 375–381k env steps/h (≈13% slower than exp_7 420–460k/h); adaptive 380–405k/h (vs exp_7 t8 adaptive 410–430k/h; exp_7 t8 adaptive took 3.7 h). exp_8 smoke ~24 s per 5.5k updates.

---

## Ambiguities / inconsistencies found
1. exp_9's "exp7 tiled k=0 (mean of last 3)" row (0.83 / 0.97 / 0.89 for t4/t6/t8) matches neither exp_7's det final (0.82 / 0.96 / 0.94) nor its stoch mean-of-last-3 (0.73 / 0.95 / 0.83); probably a det mean-of-last-3 recomputed from CSVs, not stated in exp_7.
2. exp_9 quotes exp_8 structured b=1 det as 0.70 / 0.76 / 0.78 (t8/t4/t6); exp_8's interim log has t8 0.76 at 952k (t4/t6 agree). exp_8's Results section was never written.
3. Plain π0 differs by eval: task 8 0.66 / 0.675 / 0.655; task 4 0.72 / 0.72 / 0.76; task 6 0.78 / 0.79 / 0.78 (50 eps vs 200-ep seed 1 vs 200-ep zero-noise job).
4. can base: 0.375 (n=200), 0.485 (gauss at k=0, n=200), 0.421 (n=1500, authoritative per note).
5. exp_3 / exp_5 transport: no 6M finals in these notes (continued in exp_10, outside part A).
6. exp_7 "fresh agent" noise-pattern rows test tanh scale + tiling only, not a trained agent's pattern (Fable caveat).
