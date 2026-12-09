# Results inventory, part B: exp10 – exp14

Sources (read in full): `adsrl_window/exp_10_seeds_transport_libero_2026-11-09.md`, `exp_11_pi05_port_2026-11-09.md`,
`exp_12_pi05_libero_2026-11-09.md`, `exp_13_kick_headroom_dip_2026-11-10.md`, `exp_14_critical_windows_2026-11-10.md`.
All numbers are copied from those notes; anything I computed is labelled "derived". "Who ran it": the notes never name a
person; runs are written by the project agent, run dirs live under `/n/netscratch/olveczky_lab/Lab/charleszhang/`, and
reviews are by "Fable" (named reviewer); decisions attributed to "user" are marked.

## Summary

Coverage. (1) DPPO diffusion MLP policy on **robomimic transport** (DDIM K=20): RL on the noise (fixed k 0/3/5, uniform-random k,
adaptive k with/without k-entropy fix; equal-control-strength fixed and adaptive arms; early-dip ablation), best-of-N under the
critic Q^A (critic-chosen (k,w) vs best-of-640 at k=0), and diagnostics (authority calibration, per-state headroom, critical
windows / resolved and open fractions, single-chunk success). (2) A **2D point-mass toy** (exp14 Stage 0 gate only).
(3) **π0** on **LIBERO-10 tasks 4/6/8** (RL on the noise: k0, k3, adaptive). (4) **π0.5** (`pi05_libero`) base evals on all
**LIBERO-90** tasks and LIBERO-10 tasks 4/6/8, and RL on the noise (k0, k3, adaptive) on **LIBERO-10 task 8, LIBERO-90 tasks 14/28/77**.
No gradient-guidance results appear in these five notes.

Most important findings:
1. **Transport, later fixed step beats DSRL (exp10, 9M steps, 3 seeds, final = mean of last 3 det evals):** k=0 0.832 ± 0.006,
   k=3 0.896 ± 0.007, k=5 0.910 ± 0.005; adaptive k (entropy fix) 0.908 ± 0.001 ties k=5 but costs 49 vs 22–25 GPU-h/run and
   learns slower (AUC 0.57 vs 0.62); uniform-random k 0.84 (≈ DSRL). Base policy 0.195.
2. **No headroom for learned k (exp13 Phase 0B, 3 seeds × 200 paired episodes):** critic-chosen (k, w) 0.878 ± 0.013 vs
   best-of-640 at k=0 0.873 ± 0.014, paired McNemar p = 0.83; both beat the plain policy (0.825) by ~+0.05 (p = 0.005, 0.011).
   Per-state argmax-k split-half agreement 0.16–0.22 vs 0.07 chance; s1 phase effect (p = 0.013) did not replicate (0.41, 0.17).
3. **Critical windows (exp14, preregistered, 319 states): "Windows exist at one place."** Rule 1 holds (cluster label narrower
   than null at 44/77 clustered states vs 0/77 null-vs-null, Fisher p = 9e-18); Rule 2 fails (cluster-label phase-median gap
   0.42 steps, p = 0.66); windows sit at k ≈ 5–6 in every phase; value resolves late (k ≈ 16–17) with no window. Rule 3 holds:
   value open fraction ranks steps like the RL gains, Spearman ρ = 0.95, exact p = 5.7e-4 (driven by late steps). Stage 4:
   regenerating one chunk leaves success flat (0.485 → 0.472), R_success ≈ 0; within-state critic AUC 0.52–0.57.
4. **LIBERO saturates, methods tie.** π0 LIBERO-10 t4/6/8 (3 seeds): all methods 0.90–0.98, AUC differs ≤ 0.03. π0.5 on
   L10 t8 / L90 t14/28/77 (base 0.74 / 0.26 / 0.50 / 0.20): all methods 0.918–0.993, within 2.5 points.
5. **Early dip and equal strength (exp13, transport):** none of trust region / kick + zero-init actor / starting entropy 0.05
   prevents the early dip (kickzi worst: 0.17–0.21 → 0.00). Equal control strength, seed 1, 9M (mean last 3 det):
   k3_eq 0.883, k5_eq 0.908, k8_eq 0.845 (standard noise s1: k0 0.832, k3 0.908, k5 0.903, k8 0.823 at its 6M budget).
   Adaptive eq run had reached 7.04M (last det 0.905/0.90/0.93) and was resubmitted after a filesystem-outage failure; no final number.

---

# 1. DPPO diffusion MLP policy (robomimic, `adsrl` torch code), DDIM K = 20

Policy: DPPO diffusion MLP (3×2048, residual), `cfg/adsrl/transport.yaml`, trained with 100 DDPM steps (cosine), steered with
DDIM K = 20 (step k ↔ DDPM index t = 95 − 5k). Base (unsteered) transport success 0.195 (exp10; exp14 rollouts 0.224 on 192 eps,
"matches 0.195 ± 0.016").

## 1.1 robomimic transport

### 1.1.A RL on the noise (DSRL family)

#### exp10 Results — fixed k vs uniform vs adaptive, 9M env steps, 3 seeds (status: FINAL, completed 2026-11-15)
Final = mean of the last 3 det evals (200 episodes each) per seed; ± = SE over seeds. AUC = normalized area under the det
success curve over 0–9M. Seed 1 of each fixed arm comes from exp3/exp5, extended to 9M. Base 0.195.

| Method | Final success | Per seed (s1 / s2 / s3) | AUC | GPU-h per run |
|---|---|---|---|---|
| k=0 (DSRL) | 0.832 ± 0.006 | 0.83 / 0.84 / 0.82 | 0.52 | 22–25 |
| k=3 | 0.896 ± 0.007 | 0.91 / 0.90 / 0.88 | – | 22–25 |
| k=5 | 0.910 ± 0.005 | 0.90 / 0.92 / 0.91 | 0.62 | 22–25 |
| uniform-random k | 0.84 | 0.80 / 0.90 / 0.83 | 0.62 | 43 |
| adaptive k, before entropy fix | 0.89 | 0.89 / 0.87 / 0.93 | – | – |
| adaptive k, entropy fix (detach), ρ = 0.5 | 0.908 ± 0.001 | 0.91 / 0.91 / 0.91 | 0.57 | 49 |

- At 6.6M steps adaptive k (fix) was at 0.83, level with k=0 (0.82) and behind k=3 (0.90) and k=5 (0.91); it caught up only
  in the last 2M steps.
- Expected (preregistered in Setup): "Transport: k3/k5 ≥ k0 at 3M if the exp3 seed-1 ordering holds" → held with 3 seeds and 3× budget (note's Analysis).
- Analysis claims: k3/k5 finish 6–8 points above k0 with seed SEs under 0.01; adaptive ties best fixed step, costs ~2×
  ("noise critic is evaluated for all 20 steps"); random step choice does not help.
- Reference from Goal: seed 1 at 3M (exp3): k0/k3/k5 0.39/0.49/0.44.
- Final 9M det (single last eval, progress log): s1 k0 0.85, k3 0.895, k5 0.92; s2 k0 0.845, k3 0.885, k5 0.96; s3 k0 0.865,
  k3 0.865, k5 0.88; adaptive pre-fix s2/s3 0.92/0.965; uniform s2/s3 0.89/0.87; adaptive-fix 9M det 0.905/0.92/0.925
  (last-3 mean 0.908).
- Interim (2026-11-15 09:55, at 8.5M; superseded by final): adaptive-fix last-3 mean 0.90; seeds 0.91/0.89/0.90, level with k3 0.90 and k5 0.91, above k0 0.83.
- Runs: transport packs `scripts/slurm/exp3_wave1.sbatch`, MPS 3 runs per H100, 2-day packs chained. Adaptive-fix pack 59209585 → 59545677 → 59545678 (NODE_FAIL 2026-11-14 00:32, requeued, resumed from latest.pt at ~7.24M, "lost about 0.1M of training").
- History of budget: planned 3M → extended to 6M (user approved, 2026-11-10 13:15) → user asked for 9M (13:45); the 6M jobs were cancelled before saving a checkpoint.

#### exp10 — step chosen by adaptive k (fix), final det eval (`scripts/plots_kchoice.py`) (FINAL; diagnostic of the RL arm)
- Uses all 20 steps; no step above 13% of chunks on average; favourite late step 16 / 17 / 14 by seed.
- 35–50% of chunks pick k ≥ 14, where the executed action is only 0.2–0.7 from the unsteered base action (vs about 2 at k ≤ 5).
- Mean chosen step rises from about 7.5 (first 40% of episode) to about 11 after the midpoint.
- Equal-strength adaptive run (exp13, seed 1, at 5.2M) picks k = 0–5 in 79% of chunks (progress log 09:55 says "k=1–5 in 79%"; see Ambiguities).
- Superseded interim version (2026-11-15 09:55, at 8.5M): no step >12% of chunks; 32–42% of chunks pick k ≥ 14, action moves 0.2–0.7 vs about 1.8 at early k; mean k rises from ~8 to ~10.

#### exp10 — transport interim det-eval trajectories (progress log; status: preliminary/monitoring, superseded by the final table)
Det success, 200 episodes per eval unless noted. "s2/s3" = seeds 2/3.

Fixed k, seeds 2/3 (3M phase, jobs 59206693/59206694, both COMPLETED 22.1 h / 22.3 h):

| env steps | k0 s2/s3 | k3 s2/s3 | k5 s2/s3 |
|---|---|---|---|
| 0 (step-0 eval) | 0.005 / 0.015 | 0.28 / 0.195 | 0.36 / 0.25 |
| 896k | 0.05 / 0.015 | 0.085 / 0.075 | 0.02 / 0.03 |
| 1.15M | 0.05 / 0.11 | 0.03 / 0.05 | 0.045 / 0.025 |
| 1.41M | 0.15 / 0.035 | 0.135 / 0.075 | 0.09 / 0.01 |
| 1.66M | 0.115 / 0.075 | 0.03 / 0.18 | 0.04 / 0.11 |
| 1.92M | 0.005 / 0.035 | 0.065 / 0.115 | 0.095 / 0.12 |
| 2.18M | 0.23 / 0.15 | 0.10 / 0.435 | 0.20 / 0.15 |
| 2.43M | 0.12 / 0.055 | 0.15 / 0.53 | 0.22 / 0.44 |
| last 3 at 2.69M / 2.94M / 3M, s2 | 0.36 / 0.385 / 0.47 | 0.23 / 0.345 / 0.39 | 0.44 / 0.38 / 0.38 |
| last 3 at 2.69M / 2.94M / 3M, s3 | 0.135 / 0.12 / 0.08 | 0.445 / 0.66 / 0.755 | 0.615 / 0.585 / 0.60 |

- Seed-1 (exp3) references: at 896k k0 0.010, k3 0.015, adaptive 0.045; at 1.66M k0 0.15, k3 0.19, adaptive 0.175;
  at ~3.26M k0 s1 0.535. Note: the early dip below step-0 eval "not a failure" (same pattern in seed 1).

Fixed k, 3M → 9M continuation (det; seed 1 resumed from 6M, s2/s3 from 3M):

| log time | s1 (k0/k3/k5) | s2 (k0/k3/k5) | s3 (k0/k3/k5) |
|---|---|---|---|
| 11-10 17:11 | 6.26M: 0.825/0.94/0.905 | 3.26M: 0.52/0.435/0.48 | 3.26M: 0.16/0.78/0.675 |
| 11-10 18:19 | 6.51M: 0.795/0.88/0.95 | 3.51M: 0.55/0.655/0.56 | 0.315/0.84/0.78 |
| 11-10 21:29 | 6.77M: 0.82/0.885/0.845 | 3.77M: 0.52/0.55/0.58 | 0.375/0.81/0.785 (k5 0.875 at 4.02M, 22:21) |
| 11-11 09:12 | 8.05M: 0.81/0.885/0.885 | 5.05M: 0.78/0.855/0.86 | 0.665/0.90/0.965 (k5 at 5.30M) |
| 11-11 10:19 | 8.30M: 0.735/0.925/0.925 | 5.30M: 0.66/0.885/0.805 | 0.715/0.965/0.965 |
| 11-11 12:19 | 8.56M: 0.845/0.925/0.87 | 5.30–5.56M: 0.795/0.885/0.805 | 5.56M: 0.785/0.87/0.95 |
| 11-11 14:19 | 8.56–8.82M: 0.845/0.925/0.92 | 5.56M: 0.795/0.925/0.885 | 5.82M: 0.71/0.935/0.88 |
| 11-11 16:19 | 8.8–9.0M: 0.80/0.905/0.92 | 5.82M: 0.63/0.86/0.86 | 5.8–6.1M: 0.71/0.925/0.915 |
| 11-11 18:19 | 9M final: 0.85/0.895/0.92 | 6.07M: 0.82/0.87/0.88 | 6.07–6.33M: 0.80/0.87/0.86 |
| 11-11 20:19 | – | 6.33M: 0.835/0.875/0.93 | 6.33–6.58M: 0.83/0.87/0.915 |
| 11-11 22:19 | – | 6.58M: 0.815/0.92/0.94 | 6.58–6.84M: 0.89/0.915/0.965 |
| 11-12 00:19 | – | 6.84M: 0.895/0.895/0.93 | 6.84–7.10M: 0.81/0.865/0.895 |
| 11-12 02:19 | – | 6.84–7.10M: 0.79/0.895/0.93 | 7.10M: 0.805/0.815/0.895 |
| 11-12 04:19 | – | 7.10–7.35M: 0.825/0.91/0.90 | 7.35M: 0.87/0.855/0.93 |
| 11-12 06:19 | – | 7.35–7.61M: 0.73/0.955/0.895 | 7.61M: 0.915/0.94/0.90 |
| 11-12 08:19 | – | 7.61M: 0.73/0.885/0.895 | 7.86M: 0.805/0.875/0.92 |
| 11-12 10:19 | – | 7.86M: 0.83/0.95/0.90 | 7.86–8.12M: 0.805/0.945/0.96 |
| 11-12 12:25 | – | 8.12M: 0.76/0.885/0.93 | 8.12–8.38M: 0.855/0.88/0.935 |
| 11-12 15:19 | – | k0 8.38M 0.88; k3/k5 8.12M 0.885/0.93 | 8.38M: 0.855/0.88/0.935 |
| 11-12 19:19 | – | k0 8.63M 0.78; k3/k5 8.38M 0.845/0.845 | 8.63M: 0.75/0.895/0.93 |
| 11-12 21:19 | – | k0 8.89M 0.90; k3/k5 8.63M 0.915/0.865 | 8.89M: 0.85/0.89/0.915 |
| 11-12 23:19 | – | k0 9.0M 0.845; k3/k5 8.89M 0.89/0.935 | 9.0M final: 0.865/0.865/0.88 |
| 11-13 01:19 | – | final k3 0.885, k5 0.96 | – |

Adaptive pre-fix (s1/s2/s3) and uniform-random k (s1/s2/s3), 6M → 9M:

| log time | adaptive pre-fix | uniform k |
|---|---|---|
| 11-10 18:19 | 6.26M: 0.72/0.87/0.91 | 0.85/0.89/0.795 |
| 11-10 21:29 | 6.51M: 0.82/0.915/0.85 | 6.26M: 0.85/0.89/0.795 |
| 11-10 22:21 | – | 6.51M: 0.83/0.775/0.765 |
| 11-11 09:12 | 7.02M: 0.77/0.91/0.855 | 0.785/0.91/0.79 |
| 11-11 10:19 | 7.28M: 0.82/0.92/0.855 | 0.89/0.92/0.83 |
| 11-11 14:19/16:19 | 7.54M: 0.78/0.945/0.87 | 7.54M: 0.845/0.875/0.845 |
| 11-11 18:19/20:19 | 7.79M: 0.765/0.895/0.925 | 7.79M: 0.87/0.86/0.875 |
| 11-11 22:19 | 7.79–8.05M: 0.765/0.895/0.95 | 8.05M: 0.86/0.865/0.84 |
| 11-12 00:19 | 8.05M: 0.815/0.905/0.95 | 8.05M: 0.86/0.865/0.84 |
| 11-12 02:19 | 8.30M: 0.83/0.89/0.90 | 8.30M: 0.87/0.83/0.865 |
| 11-12 06:19 | – | 8.56M: 0.85/0.91/0.81 |
| 11-12 08:19 | 8.56M: 0.885/0.84/0.94 | – |
| 11-12 10:19 | 8.56–8.82M: 0.885/0.84/0.87 | 8.82M: 0.74/0.90/0.805 |
| 11-12 12:25 | s2/s3 8.82M: 0.845/0.87 | s2/s3 8.82M: 0.90/0.805 |
| 11-12 15:19 | s2/s3 8.82M: 0.845/0.87 | s2/s3 9.0M: 0.89/0.87 |
| 11-12 17:19 | s2/s3 final 9M: 0.92/0.965 | s2/s3 final 9M: 0.89/0.87 |

Adaptive k with entropy fix (detach), seeds 1/2/3 (det unless noted):

| env steps | s1 / s2 / s3 |
|---|---|
| 0 (step-0) | 0.325 / 0.225 / 0.325 |
| 896k | stoch 0.125 / 0.145 / 0.18; det 0.08 / 0.075 / 0.135 |
| 1.15M | 0.04 / 0.08 / 0.105 |
| 1.41M | 0.095 / 0.12 / 0.10 |
| 1.66M | 0.075 / 0.18 / 0.16 |
| 1.92M | 0.16 / 0.165 / 0.215 |
| 2.43M | 0.24 / 0.385 / 0.375 |
| 2.69M | 0.25 / 0.36 / 0.31 |
| 3M | 0.355 / 0.54 / 0.465 |
| 3.26M | 0.46 / 0.535 / 0.455 |
| 3.51M | 0.215 / 0.525 / 0.56 |
| 3.77M | 0.585 / 0.635 / 0.555 |
| 4.02M | 0.54 / 0.575 / 0.625 |
| 4.28M | 0.645 / 0.68 / 0.635 |
| 4.54M | 0.625 / 0.68 / 0.665 |
| 4.79M | 0.75 / 0.595 / 0.60 |
| 5.05M | 0.725 / 0.625 / 0.695 |
| 5.30M | 0.74 / 0.77 / 0.73 |
| 5.56M | 0.825 / 0.835 / 0.71 |
| 5.82M | 0.78 / 0.83 / 0.765 |
| 6.07M | 0.775 / 0.76 / 0.765 |
| 6.33M | 0.87 / 0.84 / 0.86 |
| 6.58M | 0.92 / 0.845 / 0.84 |
| 6.84M | 0.895 / 0.89 / 0.91 |
| 7.10M | 0.90 / 0.895 / 0.835 |
| 7.49M | det 0.80 / 0.89 / 0.915 (stoch 0.82 / 0.90 / 0.885) |
| 7.75M | 0.925 / 0.805 / 0.905 |
| 8.00M | 0.89 / 0.885 / 0.87 |
| 8.26M | 0.945 / 0.89 / 0.895 |
| 8.52M | 0.895 / 0.895 / 0.935 |
| 8.77M | 0.93 / 0.91 / 0.86 |
| 9M | 0.905 / 0.92 / 0.925 (last-3 mean 0.908) |

- Throughput note: adaptive pack ~75k env steps/h; "adaptive costs ~1.3x" (11-09 20:19).
- Code: k-entropy fix ported to robomimic (`steer.k_entropy_bias`, default keep); new test 4/4, adsrl suite 88 pass + 1 known unrelated eval-seeding failure; Fable review "fine to launch".

#### exp13 — early-dip ablation, transport, k ∈ {0, 3}, seeds 1–3 (status: CANCELLED by user at 1.66M "once concluded"; result = NULL)
Arms: (a) trust region bound 0.3 (`tr`); (b) kick + zero-init actor (`kickzi`: `steer.param=kick steer.actor_zero_init=true
steer.actor_log_std_init=-1.4 train.ent_coef=auto_0.05`); (c) starting entropy 0.05 (`ent005`). Early det evals every 64k env
steps to 1.6M, 50 episodes. 18 runs, jobs 59633793/827/833/861/866/884. Baseline = exp10 fixed k0/k3 s1–3 at 3M.
Preregistered expectation: "Kick + zero-init removes the dip ... A lower starting entropy should shrink it." → **failed**.

| arm | k | step 0 | 704k (first eval after 640k warm start) | 1.66M |
|---|---|---|---|---|
| kickzi | k0/k3 | 0.17–0.21 | 0.00 (then ≤ 0.08 through 1.66M; worst arm) | k3 0.02–0.055, k0 0.015–0.11 |
| trust region | k3 | 0.14–0.23 | 0.00–0.12 | 0.16–0.22 |
| trust region | k0 | stays 0–0.3 | – | 0.01–0.11 |
| ent 0.05 | k3 | 0.18–0.26 | 0.00–0.16 | 0.11–0.16 |
| ent 0.05 | k0 | ≈0–0.18 | – | 0.03–0.05 |

- Conclusion (note): "none of the three fixes prevents the dip"; det success falls within the first 64k learning steps
  (640k → 704k) in every arm; "Starting exactly at the base action (kickzi) does not help and slows recovery". Next suspect:
  early critic error (untested; proposed critic-only warm-up arm). Checkpoints kept, resumable.
- Smoke (job 59582842, 10k learning steps, step-0 det): k3 kick+zero-init 0.165 with |a − a_base| = 0.000 (200 ep); adaptive
  kick+zero-init 0.26, |a − a_base| = 0.000 (50 ep); k3 absolute+zero-init (w = 0) 0.195 (200 ep). Kick stoch eval at step 0
  0.09 vs 0.39 absolute. ent auto_0.05: alpha starts 0.05 (0.032 after ~2k updates, vs 0.55 default).
- Bug fixed before launch: `resolve_xt_inputs` mapped auto → `none` at fixed k=0 even with kick; fixed (repro tests failed on old code, job 59594937; pass now).

#### exp13 — equal control strength, fixed k ∈ {3, 5, 8}, seed 1, 9M (status: FINAL, 1 seed; completed 2026-11-14 05:21)
Per-dim w-scale vectors `results/exp13/authority/w_scale_dims_k{3,5,8}_transport_K20.npy`; k=0 reference = exp10 fixed_k0_s1.
Jobs 59633888 → 59633900 → 59633907.

- **Final (mean of last 3 det evals at ≤ 9M, seed 1): k3_eq 0.883, k5_eq 0.908, k8_eq 0.845.** Standard noise seed 1: k0 0.832,
  k3 0.908, k5 0.903, k8 0.823 (k8 "at its 6M budget"). k8_eq peaked near 0.95 around 6M and settled at 0.845.
- Preregistered expectation: "If k only acts as an authority dial, matched strength makes k=0/3/5/8 tie." The note does not
  state a verdict on this for the fixed runs (see Ambiguities).
- Interim det trajectory (from exp10 progress log; monitoring):

| env steps | k3_eq / k5_eq / k8_eq |
|---|---|
| 1.92M | 0.115 / 0.08 / 0.365 |
| 2.18M | 0.075 / 0.09 / 0.485 |
| 2.43M | 0.145 / 0.22 / 0.625 |
| 2.69M | 0.345 / 0.38 / 0.59 |
| 2.94M | 0.34 / 0.415 / 0.73 |
| 3.2M | 0.48 / 0.49 / 0.78 |
| 3.46M | 0.50 / 0.64 / 0.85 |
| 3.71M | 0.675 / 0.565 / 0.865 |
| k8 3.97M | 0.80 |
| 3.97M (k3,k5) / 4.22M (k8) | 0.665 / 0.76 / 0.87 |
| 4.22M (k3,k5) / 4.48M (k8) | 0.71 / 0.705 / 0.845 |
| 4.48M | 0.67 / 0.74 / 0.845 |
| k8 4.74M | 0.89 |
| 4.74M (k3,k5) / 4.99M (k8) | 0.79 / 0.87 / 0.92 |
| 4.99M (k3,k5) / 5.25M (k8) | 0.78 / 0.875 / 0.865 |
| 5.25M | 0.85 / 0.90 / 0.865 |
| 5.50M | 0.77 / 0.895 / 0.915 |
| 5.76M | 0.86 / 0.76 / 0.93 |
| 6.02M | 0.74 / 0.915 / 0.955 |
| 6.27M | 0.86 / 0.89 / 0.94 |
| 6.53M | 0.845 / 0.91 / 0.905 |
| 6.78M | 0.82 / 0.915 / 0.88 |
| 7.04M | 0.875 / 0.88 / 0.81 |
| k3 7.30M; k5,k8 7.04M | 0.855 / 0.88 / 0.81 |
| k3 7.55M; k5,k8 7.30M | 0.885 / 0.925 / 0.925 |
| 7.55M | 0.885 / 0.85 / 0.84 |
| 7.81M | 0.89 / 0.815 / 0.885 |
| 8.06M | 0.73 / 0.88 / 0.91 |
| 8.32M | 0.885 / 0.915 / 0.925 |
| 8.58M | 0.91 / 0.93 / 0.85 |
| 8.83M | 0.845 / 0.89 / 0.84 |

#### exp13 — equal control strength, adaptive k (`adaptivedetach_rho0.5_eq_s1`), seed 1, target 9M (status: PRELIMINARY / unfinished in this note)
Per-k (20 × 14) all-k scales `w_scale_dims_allk_transport_K20.npy` (up to 26.6 at k=19, gripper); user approved uncapped
scales 2026-11-12 16:05. Jobs 60087683 → 60087684 → 60087686; 60087686 FAILED 2026-11-16 17:02 after 55 min with an empty log
("consistent with the outage"); resubmitted on gpu_h200 as 62382400 (pending at last log entry, 2026-11-20). Note header still "Status: Running".

| env steps | det |
|---|---|
| 0 (step-0) | 0.33 |
| 0.70M | 0.0 ("early-training dip") |
| 0.83M | 0.08 |
| 0.96M | 0.06 |
| 1.15M | 0.0 |
| 1.28M | 0.06 |
| 1.41M | 0.12 |
| 1.54M | 0.02 |
| 1.66M | 0.08 |
| 1.92M | 0.065 (standard adaptive s1 0.16, k0 s1 0.105 at the same step) |
| 2.18M | 0.11 |
| 2.43M | 0.09 |
| 2.69M | 0.12 |
| 2.94M | 0.17 |
| 3.20M | 0.215 |
| 3.46M | 0.295 |
| 3.71M | 0.43 |
| 3.97M | 0.47 |
| 4.22M | 0.61 |
| 4.48M | 0.665 |
| 4.74M | 0.74 |
| 4.99M | 0.84 |
| 5.25M | 0.84 |
| 6.78M | last 3 det 0.905 / 0.90 / 0.905 (standard-noise adaptive s1 at same steps 0.87 / 0.92 / 0.895) |
| 7.04M | last det 0.905 / 0.90 / 0.93 at 6.53–7.04M |

- Throughput: 1.65× slower per env step than fixed-k eq (76.8k s vs 46.4k s wall to 1.92M); GPU kernel-busy 35% (dmon).
- k choice: picks k = 0–5 (or 1–5) in 79% of chunks at ~5.2M (exp10).
- All-k calibration facts: fresh-draw per-dim std ratio to k=0 within 0.975–1.038 for every k; per (h, a) position 0.67–1.96 at
  k = 13–16; k=3/5/8 rows vs old files max rel. diff 3.4e-4; replicate (seeds 2/3) max rel. diff ≤ 3.2% for k ≤ 18 and 5.2% at
  k=19; in-sample error ≤ 0.001 for k ≤ 18, 0.003 at k=19; file sha256 32b73634…, sum 456.213. Scale range (min–max) per k:
  k1 1.00–1.10, k2 1.00–1.14, k3 1.00–1.20, k4 1.01–1.27, k5 1.01–1.37, k6 1.01–1.48, k7 1.01–1.62, k8 1.01–1.78, k9 1.01–1.95,
  k10 1.01–2.15, k11 1.01–2.38, k12 1.01–2.66, k13 1.01–3.00, k14 1.01–3.46, k15 1.02–4.10, k16 1.02–5.03, k17 1.04–6.54,
  k18 1.12–9.29, k19 1.96–26.6; largest non-gripper 1.57 (k16), 1.78 (k17), 2.28 (k18), 6.06 (k19). First damping-0.5 try
  oscillated (fresh-draw ratio down to 0.45 at k = 11–17); kept as `w_scale_dims_allk_damp0.5_*` (superseded).
- Fable safety review: injected noise s_k·v·w ≤ ~1.4 for |w| = 1; 0.67 (gripper) and 0.15 (other dims) at k=19; k = 14–18
  feeds the denoiser 3.5–9× its trained noise level.

### 1.1.B Best-of-N / branch-and-select (under the trained critic Q^A)

#### exp13 Phase 0B — critic-chosen (k, w) vs best-of-640 at k=0 (status: FINAL; s1 single-seed reading superseded by 3-seed replicate)
Critic/policy: uniform-random-k agent `final.pt` at 6M (s1: 0.79 success at 6M), Q^A = min of twin critics. N = 32 w per k.
(i) critic-chosen (k, w) over 20 × 32 = 640 candidates; (ii) best-of-640 at k=0 (equal decode compute); (iii) stochastic policy
(N = 1, k uniform); (iv) deterministic (k still uniform under frozen π(k), w = tanh(mean)). 200 episodes per arm per run.
Preregistered: "If (i) does not beat (ii), learned k has little headroom." → (i) does not beat (ii): **no headroom**.

Seed 1, unpaired run U (job 59582989; eval-seeding bug ⇒ arms unpaired) and paired run P (job 59586146):

| arm | success U | success P | pooled (400 ep) ± SE | mean success ep len (U / P) | wall s per arm (U / P) | L2 \|a − a_base\| (P) | mean \|a − a_base\| per dim (P) | mean k chosen |
|---|---|---|---|---|---|---|---|---|
| (i) critic-chosen (k, w), 20 × 32 | 0.875 ± 0.023 | 0.855 ± 0.025 | 0.865 ± 0.017 | 295 / 295 | 434 / 621 | 1.88 | 0.091 | ~6.5; k-hist falls from k=0 (937) to k=19 (147) |
| (ii) best-of-640 at k=0 | 0.84 ± 0.026 | 0.805 ± 0.028 | 0.823 ± 0.019 | 285 / 286 | 438 / 623 | 2.05 | 0.100 | 0 |
| (iii) stochastic policy | 0.84 ± 0.026 | 0.81 ± 0.028 | 0.825 ± 0.019 | 345 / 345 | 334 / 510 | 1.40 | 0.071 | 9.5 |
| (iv) deterministic (k uniform) | 0.81 ± 0.028 | 0.83 ± 0.027 | 0.82 ± 0.019 | 334 / 334 | 339 / 509 | 1.47 | 0.075 | 9.5 |

- Paired exact McNemar (run P): (i) vs (ii) 24 vs 14, p = 0.14; (i) vs (iii) 30 vs 21, p = 0.26; (ii) vs (iii) 24 vs 25, p = 1.0;
  (iii) vs (iv) 22 vs 26, p = 0.67.
- 640-candidate arms cost +22–30% wall per arm over N=1. Smoke: arm cost at 640 decodes/chunk ~10% above the plain policy.
- Q^A overestimation check: at fixed k, Q-argmax w only ~5% further from base than an average candidate (k=0: 2.35 vs 2.23);
  within-(s, k) Spearman(Q, distance) = 0.08. Arm (ii) gains +4.1 Q over its candidate mean but no success over the policy (s1 reading).

3-seed replicate (uniformk_s1/s2/s3 `final.pt` at 6M; s2/s3 job 59591203; all paired, max initial-obs diff 0.0; 200 ep/arm/seed):

| arm | s1 | s2 | s3 | pooled (600 ep) ± binom SE | seed SD |
|---|---|---|---|---|---|
| (i) critic-chosen (k, w) | 0.855 | 0.915 | 0.865 | **0.878 ± 0.013** | 0.032 |
| (ii) best-of-640 at k=0 | 0.805 | 0.945 | 0.87 | **0.873 ± 0.014** | 0.070 |
| (iii) stochastic policy | 0.81 | 0.87 | 0.795 | **0.825 ± 0.016** | 0.040 |
| (iv) deterministic (k uniform) | 0.83 | 0.88 | 0.775 | **0.828 ± 0.015** | 0.053 |

| paired McNemar (x-only / y-only, p) | s1 | s2 | s3 | pooled | mean diff |
|---|---|---|---|---|---|
| (i) vs (ii) | 24 / 14, p 0.14 | 7 / 13, p 0.26 | 16 / 17, p 1.0 | **47 / 44, p 0.83** | +0.005 (+0.05, −0.03, −0.005) |
| (i) vs (iii) | 30 / 21, p 0.26 | 20 / 11, p 0.15 | 27 / 13, p 0.038 | **77 / 45, p 0.005** | +0.053 |
| (ii) vs (iii) | 24 / 25, p 1.0 | 22 / 7, p 0.008 | 29 / 14, p 0.032 | **75 / 46, p 0.011** | +0.048 |
| (iii) vs (iv) | 22 / 26, p 0.67 | 16 / 18, p 0.86 | 25 / 21, p 0.66 | **63 / 65, p 0.93** | −0.003 |

- Wall time per arm (s2 / s3): (iii) 357 / 358 s, (iv) 368 / 357 s, (i) 479 / 498 s, (ii) 445 / 502 s.
- Pre-success L2 (per-dim mean) to a_base, s2 / s3: (iii) 1.45 (0.073) / 1.42 (0.072), (i) 1.98 (0.095) / 1.86 (0.089),
  (ii) 2.21 (0.104) / 2.11 (0.100).
- Successful episodes shorter under (i)/(ii) in every seed: 283–296 vs 336–351 steps for (iii).
- Superseded: the s1-only reading that "best-of-N at k=0 adds nothing" was seed noise (note). Caveats: one 6M checkpoint per seed;
  Q^A from uniform-k data; arm (iv) still draws k uniformly.

#### exp14 Stage 4 — selecting chunks by Q^A (single chunk, 20 states) (FINAL; descriptive)
Picking the critic's top-quarter chunks raises success, per level k = 4 / 9 / 12 / 15 / 18: +0.032 [0.004, 0.071] / +0.027
[0.002, 0.060] / +0.020 [−0.005, 0.047] / +0.020 [−0.006, 0.048] / +0.005 [−0.010, 0.016] (all 20 states); non-degenerate states
only: +0.043 / +0.034 / +0.025 / +0.026 / +0.006. (Full Stage 4 in 1.1.C.)

### 1.1.C Diagnostics / controls / base evals (transport)

#### exp13 Phase 0A — authority calibration (job 59582989; FINAL)
500 dataset states, 64 w per state, w = clip(N(0,1), −1, 1)·c, same draws for every (k, c); c grid {1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5}.
Reference k=0, c=1: mean per-dim action std 0.0526, mean |a − a_base| 0.069 (L2 over 112-d chunk 1.55).

| k | std ratio at c=1 | c_k (match mean std) | c_k (log-LSQ over dims) | per-dim std ratio at c_k (min–max) | mean \|a − a_base\| at c_k | L2 at c_k | gripper-dim c (dims 6, 13) |
|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 | 0.069 | 1.55 | 1.00, 1.00 |
| 3 | 0.92 | 1.06 | 1.04 | 0.87–1.07 | 0.066 | 1.46 | 1.19, 1.16 |
| 5 | 0.85 | 1.12 | 1.09 | 0.73–1.14 | 0.064 | 1.37 | 1.37, 1.32 |
| 8 | 0.73 | 1.26 | 1.21 | 0.46–1.30 | 0.060 | 1.22 | 1.76, 1.72 |

- Scaled noise at c_8 stays in [−1.26, 1.26], RMS 0.90 (N(0,1): RMS 1, 4.6% beyond ±2); gripper-matched c ≈ 1.75 stays inside ±2 (RMS ≈ 1.26).
- At c_8 the 6 arm-pose dims per arm are 1.2–1.3× over-matched, grippers 0.46–0.50×. c=2 at k=0 gives 2.9× the std.
- Per-dim vector calibration (job 59624201): ranges k3 1.004–1.195, k5 1.006–1.371, k8 1.010–1.779 (max gripper dim 6).
  Fresh-draw per-dim std ratio: k3 0.999–1.003, k5 0.998–1.009, k8 0.997–1.017 (unscaled 0.78–0.98 / 0.62–0.97 / 0.31–0.94);
  per (h, a) position 0.98–1.02 / 0.96–1.05 / 0.89–1.16.
- Comparison cited: exp4 on can, k7 c3 0.85 vs k0 c1 0.93.

#### exp13 Phase 0B — per-state headroom (300 states per seed, N = 32 w per k, Q^A) (FINAL, 3 seeds)
s1 details: argmax-k histogram (k = 0..19) [48, 23, 28, 24, 26, 22, 10, 17, 16, 14, 12, 10, 9, 7, 5, 5, 8, 8, 7, 1]; k=0 wins 16%,
k ≤ 3 41%; mean 5.9, median 5. k=19 is −10 Q below k=0. Q gap (best k − k=0): median 1.02, mean 2.38, p90 5.0 Q (Q ≈ −170);
gap/std median 0.77, gap/range 0.18. Cross-validated gap: median 0.16, mean 1.30, positive on 53%. Phase permutation test p = 0.013
(vs time decile p = 0.91), driven by "loose" phase (n = 39; median argmax-k 9, 49% at k ≥ 10, CV gap 2.9); other phases (lid_on 46,
pre_grasp 103, arm0_holds 63, handover 8, arm1_holds 37, payload_in_bin 4) median argmax-k 3–6, CV gap ≤ 0.35. Phase mean τ:
0.10 / 0.38 / 0.58 / 0.77 / 0.89 / 0.97 (loose 0.68).

| seed | frac argmax k=0 / k≤3 | mean argmax-k | split-half agreement (chance) | gap median (raw) | gap median (CV), frac > 0 | gap/std₀ median | argmax-k vs phase p / vs time p | loose: n, median argmax-k, CV gap |
|---|---|---|---|---|---|---|---|---|
| s1 | 0.16 / 0.41 | 5.9 | 0.17 (0.07) | 1.02 | 0.16, 53% | 0.77 | 0.013 / 0.91 | 39, 9, 2.9 |
| s2 | 0.12 / 0.41 | 6.0 | 0.16 (0.07) | 0.95 | 0.17, 59% | 0.74 | 0.41 / 0.16 | 35, 7, 1.2 |
| s3 | 0.14 / 0.45 | 5.9 | 0.22 (0.07) | 1.37 | 0.24, 56% | 0.79 | 0.17 / 0.27 | 41, 4, 1.1 |

- Pooled argmax-k histogram (900 states): [127, 81, 91, 83, 78, 57, 47, 48, 37, 33, 27, 29, 25, 27, 18, 21, 20, 22, 23, 6].
- Status: s1 phase dependence **did not replicate** (superseded by 3-seed reading).
- Bug noted: exp_2 eval-seeding bug makes `env.seed()` a no-op for robomimic initial states → run U unpaired (McNemar on it "meaningless"); fixed by per-worker RNG seeding in run P.

#### exp14 — critical windows in the transport diffusion policy (status: FINAL; preregistered; Fable review "every number reproduces exactly")
Setup: 330 states (165 rollout + 165 demo; 5 phases × 60 + 30 ambiguous t=0), 11 diverged states excluded → 319 (330-state
sensitivity run gives identical rule outcomes). Stage 2a P = 128 noisy points × M = 16 regenerations (DDPM ancestral, no clamps);
Stage 2b open fraction with DDIM-20; Gaussian null through the identical sampler. Critic Q^A from uniformk_s1 at 6M.
Preregistered summary-table outcome: **"Windows exist at one place."**

| Rule (preregistered) | Outcome | Numbers |
|---|---|---|
| 1. A window exists | holds | Cluster label narrower than null at 44 / 77 clustered states vs 0 / 77 null-vs-null (Fisher p = 9e-18). grip0 60 / 319 vs 1 (p = 1e-18), grip1 71 / 319 vs 0 (p = 5e-24). Value 11 / 319 vs 0 (p = 4.5e-4) but difference 3.4 points < 10 → fails for value. |
| 2. Windows differ across phases | fails | Max phase-median gap (steps): cluster label 0.42 (p = 0.66), grip0 3.64 (p = 0.044; place phase n = 3), grip1 0.62 (p = 0.86), value 0.75 (p = 0.087) |
| 3. Open fraction ranks steps like RL gains | holds | Spearman ρ = 0.95 (0.952 in review), exact one-sided p = 5.7e-4 (= 23/40320); steering form identical; 4.79M gains 0.95; stochastic 0.95; 6.0M alone 0.81, p = 0.011 |

- Gripper caveat: null degenerate (constant) at 223 / 205 states, policy censored at 240 / 220 (grip0 / grip1); tests rest on ~80–100 states.
- Where things resolve: midpoints cluster label k ≈ 5.5–5.9, grippers k ≈ 4.5–5.7 in every phase; value k ≈ 16–17. Cluster-label
  widths ≈ 3–4.5 log-SNR vs null 4–8; value widths ≈ null. Window "k ≈ 5–6 (log-SNR ≈ −1.4)".
- Exploratory (not a rule): PC1, arm0, arm1, slow midpoints vary by phase (max diff 4–7 steps, permutation p 0.001–0.02).
- Rule 3 inputs, k = 0 / 3 / 5 / 8 / 11 / 14 / 16 / 19:
  - Value open fraction (median, plan form): 0.955 / 0.906 / 0.859 / 0.781 / 0.690 / 0.567 / 0.445 / 0.044.
  - RL gain g_k (det, mean of 5.56M / 5.82M / 6.0M evals of `fixed_k{k}_s1` minus no-learning gauss success, 600 eps):
    +0.61 / +0.64 / +0.60 / +0.59 / +0.52 / +0.22 / +0.30 / −0.01. (These are seed-1 fixed-k RL runs from earlier experiments, at 6M.)
  - Note's reading: ranking driven by late steps 14–19; among k ≤ 11 both nearly flat; "does not discriminate among early steps".
- Stage 1 (256 stochastic samples per state): share clustered before_contact 0.27, open_grasp 0.22, trash 0.33, handover 0.20,
  place 0.27, ambiguous 0.00; null false-positive rate 0 in every phase. 7–11% of sample entries outside [−1, 1] (smoke: 10.5%,
  max 1.77). Gripper-0 target split (2nd target ≥ 20%) at 28/60 before-contact, 20/52 open_grasp, 20/57 trash, 22/60 handover,
  16/60 place, 28/30 ambiguous; gripper-1 at 9 / 22 / 20 / 15 / 23 / 8. (Stage 1 executions rerun after restore bug B1/C1;
  rule outcomes unchanged.)
- Stage 3 (97 non-diverged states, 16-point subsample, exploratory, BH): narrower than null — object displacement 6/97 (7 BH-significant);
  eef displacement 0/97 (1 BH); which object each gripper approaches 0/97 (63 / 61 censored).
- Stage 4 (20 rollout states 3, 6, 8, 22 / 60, 74, 76, 85 / 123, 126, 135, 144 / 185, 190, 195, 204 / 256, 258, 261, 264;
  k = 4 / 9 / 12 / 15 / 18 chosen where median value R = 0.09 / 0.32 / 0.49 / 0.70 / 0.88; 32 points × 8 regenerations; 25,600
  episodes continued with base policy to 800 steps):
  - Success 0.476 overall; per level 0.485 / 0.479 / 0.474 / 0.471 / 0.472; per state 0.0–1.0 (74, 85 never succeed; 256 always).
  - R_success −0.001 / 0.009 / 0.005 / 0.013 / 0.001 vs value R on same chunks 0.17 / 0.41 / 0.54 / 0.63 / 0.87.
  - Critic vs success: pooled AUC 0.86 (between-state; state-mean-Q AUC 0.866; within-state-centered pooled AUC 0.510 / "0.51").
    Mean within-state AUC 0.57 over the 17 states with 0 < success < 1; 0.53 without states 258, 261. Per level 0.57 / 0.52 / 0.55 / 0.54 / 0.54.
  - Top-quarter selection gains: see 1.1.B.
- Checks: top-of-chain |R(t=99)| ≤ 0.034 (3.6% of energy tests p < 0.01); memorization nearest-training-chunk distance at
  k = 0 / 10 / 17 / 18 / 19: 0.58 / 0.58 / 0.59 / 0.57 / 0.59 (Results) — the 11:20 log gives 0.57 / 0.58 / 0.57 / 0.56 / 0.59
  (pre-final analysis; see Ambiguities). Two-rise descriptive: policy vs null-replicate rate cluster label 5% vs 30%, value 39% vs 31%,
  grippers ≤ 1% vs ≤ 2.5%.
- Diverged states: 11 of 330 (all rollout, phases open_grasp / trash), Stage 1 samples reach ~1e30 with x̂0 clipping off; stage3 skipped [72, 75, 122].
- State collection: 192 rollouts, success 0.224; 18,138 chunk states; demos 24,604 rows from 300 demos. Phase counts (unlabeled /
  before_contact / open_grasp / trash / handover / place): rollouts 638 / 2095 / 8616 / 4013 / 2488 / 288; demos 349 / 3457 / 8242 / 3190 / 7745 / 1621.
- Bugs that would have invalidated runs (all fixed before the affected data was used):
  - Null not run through identical sampler (biased width test toward windows): test pre-fix max |ΔR|/SE 12.7 at k=19, |ΔO|/SE 11.0; post-fix 2.25 / 2.28; after Design change 3: 2.29 / 1.98. Gate run seed 6 (22:29) superseded.
  - Restore non-determinism (PandaGripper `current_action` outside MuJoCo state): same chunk diverged 4–7.5 cm; after fix sim state 2e-11, obs 4e-13; without gripper restore obs diverge 7.4 cm.
  - B1 stale OSC controller cache: first chunk per worker off 26–63 mm (eef), up to 46 mm (objects), corrupting 64 Stage 1 chunks → Stage 1 executions rerun. C1 OSC nullspace target differed per worker (59–91 mm after 10 chunks). Post-fix: ≤ 2.5e-7 mm, 5 chunks ≤ 6e-8 mm.
  - B2 Stage 4 budget negative for 6 states with t ≥ 800 → states restricted to rollout states with 800 − t ≥ 80.
  - Analysis exclusion bug (`KeyError: 72`, job 59860365 FAILED) → fixed, test-first; final analysis jobs 59901402 / 59901419.
- Compute: Stages 1–2 job 59737117, 1 H200, 33 min; Stage 3 job 59751800, 66 min on 112 CPUs ≈ 123 core-h (estimate 93);
  Stage 4 job 59859920, 48 CPUs, 3.2 h ≈ 155 core-h. Stage 4 job 59759945 cancelled after 80 min with no output (filesystem I/O; ~150 core-h spent on start-up).
- Next steps (note): keep a fixed early step (k ≈ 3–8); proposed but not run: steer every chunk with critic at fixed k ∈ {4, 9, 15}.

## 1.2 2D point-mass toy (exp14 Stage 0 gate; same dppo DiffusionModel class, 100 DDPM, DDIM 20) — diagnostic

Criteria: (a) cluster-label width at start state below null with non-overlapping 95% intervals; (b) midpoint within 1.0 log-SNR of
−ln λ_max; (c) past-obstacle PC1 matches null. Toy trained 30k steps in 35 s, loss 0.046.

| run (job) | design | (a) label width policy [CI] vs null [CI] | (b) midpoint vs −ln λ_max | (c) past-obstacle PC1 policy vs null | status |
|---|---|---|---|---|---|
| Stage 0, seed 1 (59624808) | P = 16, preregistered | 3.06 [2.44, 3.39] vs 5.52 [3.09, 8.10] → FAIL | −1.51 vs −1.16 → pass | 4.64 [3.11, 5.95] vs 5.48 [3.65, 5.99] → pass | FAILED (a); start-state two-rise false positive ΔBIC 14.9 |
| gate seed 6 (59634280) | P = 64, biased exact-posterior null | 3.88 [3.20, 4.25] vs 6.86 [4.85, 8.57] → pass | −1.23 vs −1.14 (λ_max 3.12) | 4.56 [4.07, 5.12] vs 4.75 [3.93, 5.10] (ΔBIC −0.7) | SUPERSEDED (biased null) |
| gate seed 7 (59641582) | P = 64, null through identical sampler | 3.41 [2.75, 3.98] vs 6.46 [4.91, 7.95] → pass | −0.88 vs −1.15 | 4.42 [3.91, 4.78] vs 4.13 [3.63, 4.70] | PASSED; PC2 two-rise false positive ΔBIC 17.2 (null 5.1) |
| gate seed 8 (59650757) | final procedure (DC 1–3) | 4.42 [3.29, 5.05] vs 7.10 [4.58, 8.52] → FAIL (overlap 0.47) | −1.34 vs −1.19 | 4.12 [3.85, 4.67] vs 4.16 [3.77, 4.68] | FAILED (a) |
| seeds 9–16 (59651324) | final procedure, diagnostic | widths 2.88–3.77 vs null 4.98–6.43, all pass | −0.97 to −1.28 vs ≈ −1.16 | all pass | 8/8 pass; two-rise fires 5/90 policy curves, 0/90 null |

- Power diagnostic (job 59625978, seeds 2–5): P = 16 (5 seeds): (a) 2/5, (b) 5/5, (c) 5/5, two-rise false positive 2/5, null-vs-null 0/5.
  P = 64 (4 seeds): 4/4, 4/4, 4/4, 0/4, 0/4. Label widths P = 16: 3.06/5.52, 4.06/3.72, 2.14/5.45, 3.45/6.01, 3.80/8.69; P = 64:
  3.19/6.13, 3.43/6.48, 3.79/6.77, 3.20/6.46. R(t=99) ≤ 0.03 in every P = 64 run.
- Gate accepted (user, Design change 4) on 9-seed evidence: (a) 8/9; (b), (c), null-vs-null 9/9; power ≈ 0.9 at P = 64.
- Estimator checks (job 59624768): null recovers closed-form R (max error ≤ 0.026, λ = 0.01–2); open fraction under exact ODE = 1 − R (≤ 0.036); closed-form null width 4.39.
- Sanity: |R(t=99)| ≤ 0.016 (seed 7), ≤ 0.017 (seed 6); energy-test p 0.31/0.82/0.35 (seed 7), 0.32/0.72/0.64 (seed 6), 0.375/0.112 (seed 1).

---

# 2. π0 (flow VLA, DSRL-π0 fork, `train_adsrl_pi0.py`)

## 2.1 LIBERO-10, tasks 4 / 6 / 8 — RL on the noise (exp10; FINAL)
exp9 recipe: lowfreq noise, 3 modes, abase obs, b = 2.5, 1M env steps, evals every 50k, stoch + det, eval_at_start. Seeds 0 (= exp9),
1, 2. Final = mean of last 3 det evals (50 det episodes each); AUC over 0–1M. Preregistered expectation: "LIBERO all ≥0.9 final;
differences only in early learning" → largely held (task 4 adaptive 0.90).

| Task | base | k=0 final / AUC | k=3 final / AUC | adaptive (detach) final / AUC |
|---|---|---|---|---|
| 4 | 0.76 | 0.93 / 0.87 | 0.93 / 0.84 | 0.90 / 0.84 |
| 6 | 0.78 | 0.97 / 0.94 | 0.98 / 0.95 | 0.98 / 0.94 |
| 8 | 0.66 | 0.97 / 0.89 | 0.94 / 0.86 | 0.94 / 0.89 |

- Note: "All three methods reach 0.90–0.98 with overlapping seeds, and AUCs differ by at most 0.03."
- Single final det evals (progress log): t4 k0 s1/s2 0.98/0.88, k3 s1/s2 0.88/0.88, adaptive s2 0.84; t6 s1 k0 0.94, k3 1.0, adaptive 1.0;
  t6 s2 adaptive 1.0, k0 1.0, k3 0.98; t8 s2 adaptive 1.0, k0 1.0, k3 0.92.
- Interim: det at 300–400k 0.72–1.0 for every run; t4 adaptive s1 at 951k 0.92; t8 s1 at 800–850k k0 0.92, k3 0.98, adaptive 0.92;
  s2 t6 at 500–650k adaptive 1.0, k0 0.96, k3 1.0; s2 t8 ~500k adaptive 0.90, k0 0.96, k3 0.92.
- Compute: ~3.5 h per run, 1 H100 each, 18 runs. 6 seed-2 jobs imported the exp11-refactored sampler (π0 path regression-checked).

## 2.2 π0 base references cited (diagnostic)
- exp11 cites π0 (exp7, query_freq 20) on LIBERO-10: task 4 0.72, task 6 0.78, task 8 0.66 (exp10 table gives base 0.76 for task 4; see Ambiguities).
- π0 throughput (exp7): 0.21 s/call at b16 on H100 (0.29–0.31 at b≈10 on A100-40GB), 179–240 env steps/s at query_freq 20.
- π0 regression tests after the exp11 refactor: H200 job 59218136: 30 passed, 3 failed (test_zero_w_renoise_state[4,9] ≤ 8.6e-4 vs
  atol 1e-6; broadcast critic 1.6e-4 vs 1e-5); A100 job 59213215: 29 passed, 4 failed; control with original sampler (59214974, A100)
  fails with identical values (4.5952e-4, 2.1851e-4, 2.004943 for ckpt k0) → "pre-existing hardware/numerics tolerance issues, not the port".

---

# 3. π0.5 (`pi05_libero`, upstream openpi @ 215abfb; fine-tuned on LIBERO-Spatial/Object/Goal/10, not LIBERO-90)

Reported (openpi) suite success: 98.8 / 98.2 / 98.0 / 92.4 (avg 96.85). Action horizon 10.

## 3.1 Port correctness (exp11; FINAL; diagnostic)
- π0.5 tests 37/37 pass (job 59218135, H200). Dummy: k=0 == upstream `sample_actions(noise=w)` (atol 1e-5); implied noise at k = 1..9
  reproduces plain sampling (max err ≤ 1.3e-5 vs random-w effect 0.6–6.5); mixed-k batch == per-k (1e-6). Real ckpt: k=0 batch-1 ==
  Policy.infer(noise) (1e-5); batched vs batch-1 ≤ 0.008 env units (different noise: 0.6–2.0); implied-noise no-op at k = 1, 3, 5, 8
  err 2.5e-3–3.2e-3 vs random-w effect 1.8–2.0; plan_feature shape (B, 70).
- Failed earlier run: job 59215299, dummy tests 29 passed, all ckpt tests errored (lerobot import) → fixed norm-stats loading.

## 3.2 LIBERO-90 (all 90 tasks) — plain π0.5 base eval (exp11; FINAL; full N(0,I) noise, query_freq 5, 20 eps/task, H200)
- Mean 0.29; 50 tasks at 0, 7 in (0, 0.2), 10 in [0.2, 0.7], 12 in (0.7, 1), 11 at 1.0. "±0.1 SE" at 20 eps.
- Tasks with success 0.2–0.7:

| task | success | mean len (succ) | instruction |
|---|---|---|---|
| 12 | 0.60 | 114 | put the black bowl at the back on the plate |
| 13 | 0.20 | 194 | put the black bowl at the front on the plate |
| 14 | 0.35 | 101 | put the middle black bowl on the plate |
| 28 | 0.35 | 180 | close the top drawer of the cabinet |
| 38 | 0.45 | 374 | put the right moka pot on the stove |
| 60 | 0.55 | 148 | pick up the black bowl on the left and put it in the tray |
| 64 | 0.60 | 332 | stack the right bowl on the left bowl and place them in the tray |
| 77 | 0.30 | 150 | pick up the book and place it in the back compartment of the caddy |
| 79 | 0.40 | 303 | pick up the book and place it in the left compartment of the caddy |
| 82 | 0.25 | 269 | pick up the book and place it in the left compartment of the caddy |

- Per-task (0–89): 0 .10, 1 0, 2 .85, 3–8 0, 9 1, 10 .95, 11 0, 12 .6, 13 .2, 14 .35, 15–17 0, 18 .1, 19 1, 20 .95, 21 0, 22 .95,
  23 0, 24 1, 25–27 0, 28 .35, 29 .8, 30 .75, 31–32 0, 33 .95, 34 0, 35 .05, 36–37 0, 38 .45, 39–45 0, 46 1, 47 .95, 48–49 0, 50 .95,
  51 1, 52 0, 53 .05, 54 .9, 55 1, 56 .9, 57 1, 58 0, 59 .05, 60 .55, 61 1, 62–63 0, 64 .6, 65–66 0, 67–68 1, 69 .05, 70 .75, 71 0,
  72 1, 73 0, 74 .05, 75–76 0, 77 .3, 78 0, 79 .4, 80–81 0, 82 .25, 83–89 0.
- Throughput (H200, 20–25 envs): π0.5 0.234 s per call at mean batch 18 (≈ 13 ms per chunk per env); 179 env steps/s on LIBERO-90;
  sim 28–38 ms/step.

## 3.3 LIBERO-10 tasks 4 / 6 / 8 — plain π0.5 base eval (exp11; FINAL; query_freq 5, 50 eps)
- Task 4: 1.00 (π0 0.72); task 6: 0.96 (π0 0.78); task 8: 0.66 (π0 0.66). Tasks 4 and 6 "saturated (no RL headroom)".
- Throughput 159–170 env steps/s on tasks 6/8; sim 68 ms/step on task 8.

## 3.4 Base re-check at query_freq 10 (exp12 Step 1, job 59248272, 50 eps; FINAL)

| suite | task | qf10 success | qf5 success (exp11) | mean len succ (qf10) |
|---|---|---|---|---|
| libero_10 | 8 | 0.74 | 0.66 | 415 |
| libero_90 | 14 | 0.26 | 0.35 (20 eps) | 104 |
| libero_90 | 28 | 0.50 | 0.35 (20 eps) | 175 |
| libero_90 | 77 | 0.20 | 0.30 (20 eps) | 128 |

All within [0.1, 0.85] → no task dropped; differences from qf5 "within noise at 20 eps (SE ≈ 0.1)".

## 3.5 RL on the noise on π0.5 (exp12; FINAL, completed 2026-11-10 17:11)
Methods k0 (fixed k = 0, standard DSRL), k3 (fixed k = 3), ad (adaptive, ρ 0.5, k_entropy_bias detach); seeds 0/1/2; exp9 recipe
(xt_layout full, w_layout lowfreq, n_modes 3, obs_extra abase, action_magnitude 2.5), 1M env steps, 12 envs, query_freq 10,
evals every 50k (50 stoch + 50 det). Det success, mean of last 3 evals per seed, then mean over seeds; seed values in brackets.
Preregistered: "k0 and ad improve over base on all 4 tasks" (held); "ad ≥ k0 if adaptive k helps on π0.5" (not supported: ties).

| Task (untrained π0.5, qf10) | k=0 | k=3 | adaptive (k-entropy fix) |
|---|---|---|---|
| LIBERO-10 #8 (0.74) | 0.936 [.93 .95 .93] | 0.931 [.93 .88 .98] | 0.918 [.93 .91 .92] |
| LIBERO-90 #14 (0.26) | 0.951 [.94 .94 .97] | 0.949 [.93 .95 .97] | 0.942 [.91 .94 .97] |
| LIBERO-90 #28 (0.50) | 0.984 [.99 .98 .99] | 0.991 [.99 .99 .99] | 0.993 [1.0 1.0 .98] |
| LIBERO-90 #77 (0.20) | 0.991 [.99 .99 .99] | 0.987 [.99 .98 .99] | 0.971 [.98 .96 .97] |

- Note: methods within 2.5 points on every task, smaller than seed spread (up to 0.10 within one method). Most gain within ~200k steps.
- Single last det eval per run (progress log), s0/s1/s2: L10 t8 adaptive 0.92/0.98/0.94, k0 0.96/0.92/0.94, k3 0.92/0.88/1.0
  (as logged 11-10 03:02); L90 t14 s0 k0 0.94, k3 0.92, adaptive 0.90; t14 s1/s2: adaptive 0.92/0.98, k0 0.92/1.0, k3 0.98/0.98;
  t28 s0 k0 1.0 / k3 1.0 / adaptive 1.0; t28 s1 adaptive 1.0, k0 0.98, k3 0.98; t28 s2 k0 1.0, k3 0.98, adaptive 1.0; t77 k0 1.0/1.0/0.98,
  k3 s0/s1/s2 0.98/0.96/1.0, adaptive 0.98/0.94/0.98.
- Interim (monitoring): L10 t8 step-0 det 0.68–0.88; L90 t14 step-0 k0 0.24, k3 0.20. ~300k: L10 t8 adaptive 0.84/0.82/0.84,
  k0 0.98/0.92(254k)/0.84, k3 0.72(254k)/0.82/0.24 (s2 at 152k); L90 t14 s0 k0 0.78, k3 0.90 (301k), adaptive 0.82 (201k).
  ~650k: L10 t8 adaptive 0.88/0.84/0.94, k0 0.92/0.84/0.96, k3 0.92/0.90/0.88; L90 t14 s0 k0 0.90, k3 0.92 (650k), adaptive 0.92 (550k).
  L90 t14 s1/s2 at 400–650k: k0 0.92/0.94, k3 0.54/0.88, adaptive 0.90/0.98; t28 s0/s1 at 450–650k: k0 0.94/0.96, k3 0.98/0.98, adaptive 1.0/1.0;
  t77 at 250–800k all 0.96–1.0.
- Smoke (job 59248273, L90 t28, adaptive, 30k steps; stoch / det): 0: 0.52 / 0.50; 14k: 0.64 / 0.66; 23k: 0.62 / 0.62; 31k: 0.74 / 0.80.
  Resume OK at env_steps 14022. 222–242k env steps/h in training rounds; MaxRSS 30.7 GB, GPU 23.1 GB.
- Failed runs (re-run cleanly): 8 kempner jobs 59336706–59336765 FAILED within 3 min (`wandb.util.generate_id` missing in wandb 0.31;
  fixed, no data lost); 59438061 (L90 t14 ad s1) and 59491028 (L90 t77 k3 s0) crashed in step-0 eval with LIBERO worker SIGABRT,
  resubmitted 59442060 / 59512130.
- Compute: ~120k env steps/h per run; 1M took 8–9 h; estimate 245 GPU-h.

---

## Ambiguities / discrepancies found

1. exp10 LIBERO-10 task 4 π0 base = 0.76 (exp10 table) vs 0.72 (exp11 citing exp7). Tasks 6/8 agree (0.78 / 0.66).
2. exp13 equal-strength adaptive k-choice: exp10 progress log says "k=1–5 in 79% of chunks", exp10 Results says "k=0–5 in 79%".
3. exp14 memorization distances: Progress Log (11:20, preregistered analysis) 0.57 / 0.58 / 0.57 / 0.56 / 0.59 vs Results (final) 0.58 / 0.58 / 0.59 / 0.57 / 0.59; I treat Results as final. Also the 2026-11-12 14:20 log says the report's finding-3 "undecided shares" table (0.96, 0.91, …) uses 330 states while its caption says 319 (differ ≤ 0.01); that table's full values are not in exp14.
4. exp13 equal-strength fixed runs: no explicit verdict on the preregistered "authority dial ⇒ tie" prediction. Numbers (k3_eq 0.883, k5_eq 0.908, k8_eq 0.845 vs k0 0.832) are 1 seed, and the Phase 0A note says a scalar c leaves late-k gripper authority at ~half, so "equal strength" is only mean-std matched (per-dim vectors do match per-dim std within ~2%).
5. exp13 adaptive-eq last numbers disagree in framing: "6.78M: last 3 det 0.905/0.90/0.905" (11-16) vs "7.04M, last det 0.905/0.90/0.93 at 6.53–7.04M" (11-20). No 9M final in this note.
6. exp10 k=0 per-seed finals (0.83/0.84/0.82) vs exp13 "standard noise seed 1 k0 0.832" — exp13's seed-1 number equals exp10's 3-seed mean; possibly coincidence or mislabel.
7. exp12 L10 t8 k3 single-run finals: log at 01:03 says k3 s1 0.88; log at 03:02 "k3 0.92/0.88/1.0" while 01:35 had s0/s2 at 900k 0.96/0.96; I copied the 03:02 values.
8. exp14 RL gains use `fixed_k{k}_s1` transport runs at k ∈ {0,3,5,8,11,14,16,19} from earlier experiments (not exp10–14); one seed only.
