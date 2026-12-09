# Compute and cost

One table per base model and task; every number was checked on 2026-12-09 against the experiment notes (exp_0-exp_29, IN_FLIGHT_2026-12-03.md), Charles's report (CS2243Project-charles/report/: README.md, windows/index.html, assets/data/*.json) and the figures/exp*/ files named in each table's source line.
Definitions used below:
- **GPU-h per run** (Charles, `fig5_summary.json`) = wall time / runs packed per GPU. Packed runs share a GPU through
  MPS, so GPU-h is smaller than wall-h.
- **Env steps** are the training budget per run as stated by the source (robomimic and furniture count simulator steps;
  a chunk is 8 simulator steps for robomimic and furniture).
- **Network evaluations per decision (NFE)** follow exp24's "ideal" count, a recorded but PENDING choice: the base chunk
  costs K denoiser evaluations; a select branch at step k adds K − k evaluations per extra candidate; a gradient step
  adds 2 (a backward pass counts as 2). Example at K = 8: select at k4 with N = 8 costs 8 + 7 x 4 = 36 (matches the CSV).
- **Sampler overhead** = time of one steered sampler call relative to the unsteered call, as measured by each note.
- Who ran: Charles = exp_0-exp_14 and his report; Michael = exp_15-exp_29.

---

## 1. DPPO diffusion MLP, robomimic can (K = 8)

**Table 1.1 - DSRL-family training cost per run, can, 1M env steps (Charles)**
Source: CS2243Project-charles/report/assets/data/ (`fig5_summary.json`, rows task = can: gpu_hours, wall_hours, env_steps); seeds 1-3 where listed; GPU-h = wall-h / runs per GPU (the JSON's description); final success = can_results.json "final" (mean of the last 3 det evals per seed, then over seeds). Bold = cheapest steering-on-the-noise method.

| Method | Env steps | GPU-h per run | Wall-h per run | Final success (%) |
|---|---|---|---|---|
| Fixed k0 (DSRL) | 1M | **1.768** | 10.61 | 93.2 |
| Fixed k1 (best fixed, oracle pick) | 1M | 1.787 | 10.72 | 95.7 |
| Adaptive k (ρ = 0.5), s1 / s2 / s3 | 1M | 2.650 / 2.500 / 2.499 | 13.25 / 15.00 / 15.00 | 93.4 (mean) |
| Uniform-random k, s1 / s2 / s3 | 1M | 2.518 / 2.480 / 2.478 | 12.59 / 14.88 / 14.87 | 92.4 (mean) |
| Residual SAC β = 0.3 (action space), s1 / s2 / s3 | 1M | 1.467 / 1.444 / 1.443 | 4.40 / 8.66 / 8.66 | 51.5 (mean) |
| Constant-noise CEM (one fixed x_T) | 576k search env steps | 0.052 | 0.156 | 9 |

How to read: adaptive and random k cost 2.48-2.65 GPU-h per run against 1.77-1.79 for fixed k, for no gain on can (93.4 / 92.4 vs 93.2 %).

**Table 1.2 - Throughput, can DSRL runs (Charles)**
Source: exp_0 Results "Single run", "Packing" and "Revised cost for can"; exp_1 Results throughput paragraph ("Training-only env steps/s per run"); exp_2 Progress Log 2026-11-03 19:58 and 19:30, Setup "Residual SAC"; exp_3 2026-11-04 12:15 entry ("Can C1 rates"); exp_4 2026-11-04 23:40 and 11:45 entries; H100; env steps per second per run unless stated. No bold: a log of
measured rates, not a comparison.

| Setting | Throughput | Other |
|---|---|---|
| exp_0 single run (DSRL-NA, job 57464151) | 45.2 env steps/s | 15.7 ms per gradient step; updates 88.7 % of `learn`; SM 52 %; MaxRSS 17.4 GB |
| exp_0 packing, N runs per GPU with MPS (eval off) | aggregate 44.3 / 83.6 / 139.8 / 167.4 / 179.2 env steps/s for N = 1 / 2 / 4 / 6 / 8 | MPS speedup 1.0x / 1.9x / 3.2x / 3.8x / 4.0x; no-MPS aggregate only 46-55 |
| exp_0 cost per 1M env steps | single ~6.4 h; 4 per GPU ~8.3 h (~2.1 GPU-h); 6 per GPU ~10.3 h (~1.7 GPU-h); 8 per GPU ~12.8 h (~1.6 GPU-h) | - |
| exp_1, 6-pack MPS | ~28 env steps/s per run (200k in 119 min); adaptive 22.6, fixed k4 24.1 | aggregate ~175 env steps/s = 3.9x single |
| exp_2 packs | 24.3-24.5 env steps/s (pack A, 6 per GPU); k6 23.6, k7 22.4, uniform-k 21.6, adaptive 19.9 | residual smoke ~67 env steps/s alone; CEM 9.4 min wall |
| exp_3 pack C1 | adaptive 15.9, uniform-k 16.1, residual ~30 env steps/s | exp_4 packs took 10:52 and 10:46 (projection ~11.4 h per run) |

**Table 1.3 - Training-free steering cost, can (Michael)**
Source: exp_23 Results (can bullet, "Sampler cost") and "Jobs"; exp_23b "Plan / method" ("Cost: 17 min"); exp_28 "Runs" (66933216 and 66934536 entries), exp28b / exp28c job lines and the exp28d line; exp_29 "Runs"; exp_20 "Timing per sampler call". 200 episodes per
condition; CPU jobs. Bold = cheapest steering setting with a measured cost.

| Item | Cost |
|---|---|
| Best-of-N sampler cost vs base, attractor energy (exp23) | 1.24x / 1.47x / 1.92x / 2.77x for N = 2 / 4 / 8 / 16 |
| NFE per decision (ideal count, derived from the exp24 rule at K = 8) | base 8; select at k with N candidates 8 + (N − 1)(8 − k); one gradient step +2 |
| Gradient guidance, ms per sampler call, none / last step / all steps (exp20 gate, all four tasks' table) | CPU batch 1: 3.1 / **4.5** / 15.0; CPU batch 64: 9.1 / 12.8 / 38.1; GPU (A100) batch 1: 8.0 / 14.1 / 51.9; GPU batch 64: 8.9 / 14.6 / 24.8 |
| MC critic of the frozen policy: data (exp28) | 4,000 base episodes, 252,933 chunks; collection 62 min on 30 CPUs |
| MC critic select grid (exp28) | 0.9 h (job 66934536); N = 32 / 64 extension 1.1-1.2 h |
| Critic data-scaling study (exp28c, can + square in one job, 66961990) | 48 min; critics refit on the first 100 / 300 / 1,000 episodes |
| Re-noise-only control (exp29, can + square) | job 280269, shared, 28 CPUs; listed as "1 h" in exp_29 Runs (time limit or run time not stated) |
| Step-estimator study (exp23b, can + square) | 17 min, 20 CPUs |
| exp23 select grids | 3 shared jobs, 32 CPUs each (4 packed runs x (7 sim workers + 1 main)) |

How to read: one late gradient step adds ~1.4 ms (CPU batch 1); best-of-N at N = 16 nearly triples sampler time.

---

## 2. DPPO diffusion MLP, robomimic square (K = 8)

**Table 2.1 - DSRL-family training cost per run, square, 2M env steps (Charles)**
Source: CS2243Project-charles/report/assets/data/ (`fig5_summary.json`, rows task = square); final success = fig5_summary.json "final_success" = the last deterministic eval (report/README.md line 34). Bold =
cheapest steering-on-the-noise method.

| Method | Env steps | GPU-h per run | Wall-h per run | Final success, last eval (%) |
|---|---|---|---|---|
| Fixed k0 (DSRL) | 2M | **3.797** | 22.78 | 96.5 |
| Fixed k1 (best fixed, oracle pick) | 2M | 3.884 | 23.31 | 98 |
| Adaptive k, s1 / s2 / s3 | 2M | 5.645 / 5.504 / 5.637 | 28.22 / 27.52 / 28.18 | 97 / 98 / 97 |
| Uniform-random k, s1 / s2 / s3 | 2M | 4.857 / 4.778 / 4.857 | 29.14 / 28.67 / 29.14 | 96 / 97 / 98 |
| Residual SAC β = 0.3, s1 / s2 / s3 | 2M | 2.835 / 2.838 / 2.831 | 17.01 / 17.03 / 16.99 | 0.5 / 1.5 / 3 |

**Table 2.2 - Throughput, square DSRL runs (exp_3, Charles)**
Source: exp_3 Progress Log 2026-11-04 12:15, "Square rates" table; base-eval time from exp_1 Results ("Wall time per 200 episodes"). Training rate / effective env steps per second per run, packed on H100. Bold = fastest steering
method.

| Method | Train rate / effective (env steps/s) |
|---|---|
| Fixed k0-k5 | **23.4 / 20.3** |
| Fixed k6 / k7 | 20.8 / 21.7 (train rate for k6 / k7; effective not given) |
| Adaptive k | 19.0 / 17.5 |
| Uniform-random k | 15.8 / 14.4 |
| Residual SAC | 33 |

- Base eval wall time: 4.4 min per 200 episodes (exp_1 Results, 10 envs, 6 evals packed with MPS).

**Table 2.3 - Training-free steering cost, square (Michael)**
Source: exp_20 "Timing per sampler call"; exp_28 "Runs" (smoke line, 66933216 and 66934518 entries, exp28d line); exp_29 "Runs". No bold: one cost per item.

| Item | Cost |
|---|---|
| Gradient guidance, ms per sampler call, none / last / all (exp20) | CPU batch 1: 4.4 / 6.4 / 19.6; CPU batch 64: 18.4 / 25.4 / 70.0; GPU batch 1: 8.6 / 13.8 / 50.3; GPU batch 64: 6.2 / 8.9 / 27.2 |
| Select sampler time (exp28 smoke, batch-7 call) | base 15.8 ms; N = 4 28 ms |
| MC critic data (exp28) | 4,000 base episodes, 322,910 chunks (collected with can in the 62-min job) |
| MC critic select grid (exp28) | 1.5 h (job 66934518); N = 32 / 64 extension 1.1-1.2 h |
| Re-noise-only control (exp29) | same job 280269 as can (shared, 28 CPUs; "1 h" as listed in exp_29 Runs) |

---

## 3. DPPO diffusion MLP, robomimic transport (td100, K = 20)

**Table 3.1 - DSRL-family training cost per run, transport (Charles)**
Source: CS2243Project-charles/report/assets/data/ (`fig5_summary.json`, rows task = transport) and exp_10 Results transport table (GPU-h for k3); seeds 1-3; final success = transport_seeds_final.json "means" (mean of the last 3 det evals at ≤ 9M per seed, then over seeds); residual = fig5_summary.json "final_success" (last det eval, README.md line 34), mean of 3 seeds. Bold = cheapest steering-on-the-noise method.

| Method | Env steps | GPU-h per run (s1 / s2 / s3) | Wall-h per run (s1 / s2 / s3) | Final success (%) |
|---|---|---|---|---|
| Fixed k0 (DSRL) | 9M | 22.513 / 25.221 / 25.288 | 81.06 / 75.66 / 75.86 | 83.2 |
| Fixed k3 | 9M | 22-25 (exp10 table) | - | 89.6 |
| Fixed k5 | 9M | **22.176** / 25.456 / 24.725 | 79.90 / 76.37 / 74.18 | 91.1 |
| Adaptive k, k-entropy fix | 9M | 48.595 / 48.697 / 48.771 | 145.78 / 146.09 / 146.31 | 90.8 |
| Uniform-random k | 9M | 42.800 / 42.653 / 42.664 | 128.40 / 127.96 / 127.99 | 84.4 |
| Residual SAC β = 0.3 | 3M | 4.887 / 4.830 / 4.826 | 14.66 / 14.49 / 14.48 | 0.3 (last eval, mean) |

How to read: adaptive k ties k5 (90.8 vs 91.1 %) at 48.6-48.8 GPU-h per run vs 22.2-25.5; exp_10 Discussion gives the reason: the "noise critic is
evaluated for all 20 steps".

**Table 3.2 - Throughput, transport DSRL runs (Charles)**
Source: exp_3 2026-11-04 13:00 entry; exp_5 2026-11-06 01:05 and 12:30 entries; exp_10 2026-11-09 20:19 and 2026-11-10 04:19 entries; exp_13 2026-11-13 16:30 entry; base-eval time from exp_1 Results ("Wall time per 200 episodes"). H100, MPS packs (3-4 runs per GPU). Bold = fastest
steering method.

| Setting | Throughput |
|---|---|
| exp_3, first ~35 min, 4 runs per GPU | fixed k **33.8-34.2** env steps/s; adaptive 22.5-22.8; uniform-k 22.7-23.1; residual 62.8-64.6 |
| exp_5 (3M → 6M) | fixed ~100k-102k env steps/h; adaptive and random ~62k-65k env steps/h |
| exp10 adaptive pack | ~75k env steps/h ("adaptive costs ~1.3x", 11-09 log) |
| exp13 equal-strength adaptive | 1.65x slower per env step than equal-strength fixed k (76.8k s vs 46.4k s wall to 1.92M); GPU kernel-busy 35 % |
| Warm start / evals | 640k-step warm start ~1 h 10 min; step-0 eval 20-25 min; base eval 13-16 min per 200 episodes |

**Table 3.3 - Best-of-N under the trained critic Q^A (exp13 headroom, Charles)**
Source: exp_13 "Phase 0B seed replicate" table and its wall-time line (s2 / s3); "Phase 0B" bullets (+22–30 %) and 2026-11-10 17:27 entry (~10 %); CS2243Project-charles/report/assets/data/exp13_headroom.json (pooled). Uniform-random-k agent at 6M; 200 episodes per arm per seed; wall time per arm,
seeds 2 / 3. Bold = cheapest arm.

| Arm | Candidates per chunk | Wall per arm (s), s2 / s3 | Success, pooled 600 episodes (%) |
|---|---|---|---|
| (iii) actor, sampled noise | 1 | **357 / 358** | 82.5 |
| (iv) actor, mean noise | 1 | 368 / 357 | 82.8 |
| (ii) critic best of 640 noises at k0 | 640 | 445 / 502 | 87.3 |
| (i) critic best (k, noise), 20 steps x 32 noises | 640 | 479 / 498 | 87.8 |

How to read: 640 critic-scored candidates per chunk cost +22–30 % wall time per arm over N = 1 (exp_13 Phase 0B, seed-1 runs; smoke: ~10 % at 640 decodes per chunk), for +4.8-5.3 pp (derived: 87.3 − 82.5, 87.8 − 82.5).

**Table 3.4 - Critical-window measurement cost (exp14, Charles)**
Source: exp_14 Progress Log 2026-11-11 10:55, 12:45, 13:10 and 2026-11-12 00:00 entries; total from CS2243Project-charles/report/windows/index.html ("Compute. About 0.8 GPU-hours and 315 CPU core-hours"). No bold: one study.

| Stage | Hardware | Cost |
|---|---|---|
| Stages 1-2 (sampling, resolved and open fractions) | 1 H200 | 33 min (job 59737117) |
| Stage 3 (short-horizon effects, subsampled) | 112 CPUs | 66 min ≈ 123 core-h (estimate was 93) |
| Stage 4 (25,600 episodes continued to 800 steps) | 48 CPUs | 3.2 h ≈ 155 core-h |
| Stage 4 first attempt (job 59759945) | - | cancelled after 80 min, no output; ~150 core-h spent on start-up |
| Total (Charles's windows report) | - | about 0.8 GPU-h and 315 CPU core-h |

**Table 3.5 - Training-free steering cost, transport (Michael)**
Source: exp_20 "Timing per sampler call"; exp_28 exp28b / exp28c job lines (66962011), exp28d line ("transport_b COMPLETED (~4.5 h)") and the "exp28e transport N = 32 result" header; exp_29 "Runs"; exp_19 2026-12-03 22:40 entry (exp20 sweep). 200 episodes per condition. No bold: one cost per
item.

| Item | Cost |
|---|---|
| Gradient guidance, ms per sampler call, none / last / all (exp20) | CPU batch 1: 18 / 22 / 82; CPU batch 64: 77 / 87 / 319; GPU batch 1: 20 / 28 / 149; GPU batch 64: 23 / 30 / 72 |
| MC critic data (exp28b) | 3,000 base episodes (26 workers), 286,633 chunks; collection 2.4 h (job 66962011) |
| MC critic select grids (exp28b) | transport_b grid job ~4.5 h; N = 32 extension 2.3 h (exp28e job 12303) |
| Re-noise-only control (exp29) | job 280286, listed as "2.5 h" in exp_29 Runs (time limit or run time and CPU count not stated) |
| exp20 guidance sweep | jobs hit the 5 h limit with ~19-22 of 40 conditions done; continuation 66001408 |

---

## 4. DPPO-zoo transport td20 (`transport_pre_diffusion_mlp_ta8_td20@8000`, K = 20)

**Table 4.1 - Cost items, td20 transport (Michael)**
Source: exp_17 2026-12-03 entries (overnight results; td20 seeds 4/5; gap study final); exp_20 "Timing per sampler call"; exp_23 "td20 select". No bold: one cost per item.

| Item | Cost |
|---|---|
| DSRL runs (exp17 td20 gap study) | 2M env steps per run; td20 seeds 4/5 (job 65591277) "hit the 14 h limit at 1.79M"; input-matched k0 at 1.92M: "job timed out" |
| Gradient guidance, ms per sampler call, none / last / all (exp20) | CPU batch 1: 11 / 13 / 51; CPU batch 64: 42 / 49 / 174; GPU batch 1: 19 / 24 / 70; GPU batch 64: 22 / 29 / 149 |
| Best-of-N grid, attractor energy (exp23) | 2 h 08 min (job 66586242), 200 episodes per cell, 32 cells |

---

## 5. Diffusion Policy (Chi et al.) low-dim transformers (tool_hang_ph, transport_mh, square_mh)
No compute or cost number found in the notes for these policies (grep of exp_15-exp_17, 2026-12-09).

---

## 6. D3IL Avoid, DPPO diffusion MLP m1 / m2 / m3 (K = 8, CPU)
The sources state these costs pooled over the three Avoid policies (same architecture and environment); per-policy values
are given where they exist.

**Table 6.1 - DSRL training cost, Avoid (exp25, Michael)**
Source: exp_25 Setup ("Arms", "CPU cost per run", storage line), Progress 2026-12-06 23:45, 2026-12-07 02:20 and 04:40 cleanup entries; exp_15 Discussion (adaptive k). Fixed k ∈ {0, 2, 4, 6} x 6 cells x 2 seeds = 48 runs, 15k env steps each, CPU. No bold: one
method.

| Item | Cost |
|---|---|
| Gate run | ~3.5 cores, 8 GB, ~4.6 env steps/s |
| Production | 8 runs per 28-CPU job (100 GB, 5 h limit); ~0.7-1.2 env steps/s per run; most runs reached 15k env steps in 3.8-4.5 h |
| Storage | final.pt 548 MB per run; exp25 = 35 GB after deleting 50 duplicate latest.pt (28.7 GB) |
| Failures from the limit | ~7 runs hit 5 h at ~11-13k env steps without final.pt; recommendation "6 runs per job or a 7 h limit" |
| Adaptive k (exp15, pooled over Avoid, DP tasks and π0.5) | "1.4-2x the wall time" of fixed k |

**Table 6.2 - Sampler overhead per call, Avoid (Michael)**
Source: exp_21 Results (wave 1 "Overhead" line) and "Wave 2 results" (gap 5 N scan); exp_24 iterated-select timing line ("Wall time per call (batch 16)") and hybrid gate ("Time 27 ms vs select 16 ms"); exp_26 timing line ("Per call (batch 13)"). CPU. Bold = cheapest steering setting in each row.

| Source and batch | Measurement |
|---|---|
| exp21, batch 16, vs base call | select N = 4 **+8 %**, N = 8 +33 %; gradient one step +33 % (k7) to +115 % (k0); k2-4 +133 %; all steps +261 % |
| exp21 wave 2 | select +30 % (N = 2) to +300 % (N = 16) |
| exp24, batch 16, ms per call | b2:4 **13.0**, b2:8 17.8, iterated s2-6:4 27.5, s1-3-6:4 41.1; hybrid 27 vs select 16 (m3 g8 gate) |
| exp26, batch 13, ms per call | base 30, select b.:64 157, gradient k7 **53**, all steps 206; ~250 s per 400-episode condition |

**Table 6.3 - Network evaluations per decision vs gain, Avoid (exp24 `cost_gain.csv`, Michael)**
Source: figures/exp24/cost_gain.csv (columns nfe, n, gain, collision, wall_x_base) and exp_24 section "figures/exp24/cost_gain.png". NFE = ideal count (PENDING rule above); wall x base where the CSV has it; 400 episodes per
cell; gain in pp vs base (collision rate as a fraction in brackets). Best row per family per panel = the row with the highest gain (rechecked with awk on cost_gain.csv, 2026-12-09). Bold = highest
gain per panel.

| Panel | Family, setting | NFE | Wall x base | Gain (pp) |
|---|---|---|---|---|
| m1 gap 6, attractor | Gradient k7:5960 | 10 | - | 49.5 (.15) |
| m1 gap 6, attractor | Iterated select s3-5:4 | 32 | 3.1347 | 48.5 (.165) |
| m1 gap 6, attractor | Select b4:8 | 36 | 2.4558 | 49.25 (.145) |
| m1 gap 6, attractor | Select + k7 gradient h1x8@k7:3000 | 60 | - | **59** (.055) |
| m2 gap 8, attractor | Gradient k7:2510 | 10 | - | 98 (.02) |
| m2 gap 8, attractor | Select b0:2 | 16 | 1.3662 | 0.0 (.3725) |
| m2 gap 8, attractor | Select + k7 gradient h1x4@k7:2510 | 32 | - | **100** (.0) |
| m3 gap 5, attractor | Gradient all:568 | 24 | - | **61** (.205) |
| m3 gap 5, attractor | Select b0:2 | 16 | 1.3281 | 18.5 (.3675) |
| m3 gap 5, attractor | Select + k7 gradient h5x4@k7:1010 | 20 | - | 51.25 (.3025) |
| m3 gap 5, collision-aware | Gradient all:568 | 24 | - | 59.5 (.22) |
| m3 gap 5, collision-aware | Select b2:64 | 386 | 9.8904 | **75.75** (.0575) |
| m3 gap 5, collision-aware | Select + k7 gradient h0x8@k7:502 | 67 | - | 38.75 (.24) |

How to read: one late gradient step (10 NFE) matches select at 32-36 NFE on m1 g6; with an aligned energy select keeps
rising with compute (+61 pp at 64 NFE, +71 at 128, +75.75 at 386 on m3 g5; 64 / 128 NFE from the exp_24 cost_gain section, 386 from the CSV).

**Table 6.4 - Critic data for best-of-N, Avoid (exp27 MC critic of the frozen policy, Michael)**
Source: exp_27 Model line and collection entry (job 66933395), grid line ("All six grid jobs COMPLETED (2.1-3.0 h)"); exp_22 ("Cost: about 90 s on 1-2 CPUs per policy"). 4,000 base episodes per policy; 5-MLP bootstrap ensemble. No bold: data sizes.

| Policy | Base episodes | Chunks | Collection |
|---|---|---|---|
| m1 | 4,000 | 73,828 | 39 min for all three policies (27 CPUs, 3 x 4,000 episodes) |
| m2 | 4,000 | 80,805 | (same job) |
| m3 | 4,000 | 77,470 | (same job) |

- Grid jobs per cell: 2.1-3.0 h on 28 CPUs. Step-estimator states: about 90 s on 1-2 CPUs per policy (exp22).

---

## 7. π0 (`pi0_libero`, flow, 10 Euler steps), LIBERO-10 (Charles)

**Table 7.1 - DSRL training cost, π0 on LIBERO-10**
Source: exp_7 Sweep settings, 2026-11-07 16:45 and 20:35 entries and GPU-check entries (jobs 58728462-64, 58730443); exp_9 throughput bullets and Results header ("All 12 runs completed 1M env steps (3.3–4.3 h each)"); exp_10 Plan (LIBERO); exp_11 "Throughput (H200 ...)" paragraph. Numbers pooled over tasks as the sources state them (task 0
throughput, tasks 4 / 6 / 8 runs); 1M env steps per run. Bold = fastest per row group.

| Item | Cost |
|---|---|
| exp_7 total | 15 π0 runs; a priori estimate ≈51 GPU-h (exp_7 2026-11-07 20:35 entry); no measured total |
| exp_7 throughput (task 0, H100) | k0 12 envs **470k env steps/h** (245 updates/s); 20 envs ≈ 510k/h; adaptive 236 updates/s (443k/h); 2 runs packed 243k + 199k = 440k/h → 1 run per GPU |
| exp_7 runs | t8 k3 / k0 at 420–460k env steps/h; "exp7 t8 adaptive took 3.7 h" and "exp7 t8 k3 took 3.7 h" (both quoted in exp_9) |
| exp_9 low-frequency noise + a_base runs | fixed k 375-381k env steps/h (≈ 13 % slower than exp_7); adaptive 380-405k/h; all 12 runs finished 1M in 3.3-4.3 h |
| exp10 seeds | planned ~3.5 h per run, 1 H100 each, 18 runs (exp_10 Plan; no measured time) |
| π0 call latency | 0.041 s (batch 1, H100), 0.085 s (A100), 0.058 s (RTX PRO 6000); 0.21 s per call at batch 16 on H100 (0.29-0.31 at batch ≈ 10, A100-40GB); 179-240 env steps/s at query_freq 20 |

---

## 8. π0.5 (`pi05_libero`, flow, 10 Euler steps) (Charles for exp11-12, Michael for exp15-24)

**Table 8.1 - DSRL training cost, π0.5 on LIBERO-10 #8 and LIBERO-90 #14 / #28 / #77 (exp11-12)**
Source: exp_12 Setup (36 runs, 12 envs, query_freq 10), compute estimate ("≈ 245 GPU-h expected"), Step 2 smoke, 2026-11-09 21:02 entry and Results ("~120k env steps/h ... 8–9 h"); exp_11 "Throughput (H200 ...)" paragraph. 1M env steps per run, 12 envs, query_freq 10; 36 runs; pooled over the four tasks as stated. No
bold: one method family.

| Item | Cost |
|---|---|
| Training throughput | ~120k env steps/h per run; 1M took 8-9 h |
| Total | estimate 245 GPU-h |
| Smoke (L90 #28, adaptive) | 222-242k env steps/h in training rounds; MaxRSS 30.7 GB, GPU 23.1 GB |
| Base-eval latency (H200) | 0.234 s per call at mean batch 18 (≈ 13 ms per chunk per env); 179 env steps/s on LIBERO-90; 159-170 env steps/s on LIBERO-10 #6 / #8 |

**Table 8.2 - Cost items, π0.5 on LIBERO-PRO libero_object x0.3 (exp17-19, exp21; Michael)**
Source: exp_17 Setup ("8 CPUs / 48 GB per run") and 2026-12-01 22:20 entry; exp_18 2026-12-02 entries; exp_19 2026-12-03 13:15 entry, evening CPU-feasibility entry, smoke line, grid summary (median sampler time) and estimator entry; IN_FLIGHT_2026-12-03.md "Cost so far"; exp_21 shifted-suite timing ("5-7x"). Bold = cheapest steered setting per row.

| Item | Cost |
|---|---|
| DSRL single task (exp17 P1, 400k env steps) | 8 CPUs / 48 GB per run (measured on E1: ~27 GB RSS, ~1.5 cores average); multi-task P2 was resubmitted with 120 GB after an OOM at the 48 GB limit |
| Constant-noise tickets (exp18) | 1 h 20 min per run, 70 GB peak RSS; smoke search 6 episodes 128 s |
| Zero-shot transfer evals (exp18) | 504 evals, ~10 min each |
| Guidance sweep (exp19, GPU) | ~5 min start-up + 7.4 min per condition (requeue, 13:15 entry); a 150-episode condition estimated at ~15 CPU-hours vs ~5 GPU-minutes (CPU-feasibility entry) |
| Guidance, CPU (16 cores, JAX, batch 1, guided + unguided) | base 13.4 s, k9 15.6 s (**+17 %**), all steps 36.5 s (+173 %); one guided step ~2.2 s (~1x a forward pass) |
| Guidance, A100 | batch 4: base .33 s, k9 .36 s, k8-9 .38 s; IN_FLIGHT: one guided step ~6 %, steps 0-4 27 % |
| exp19 grid, median over all suites | k9 **+4 %**, k8-9 +9 %, k5-9 +26 %, all steps +52 % |
| Select, reach energy (exp21, n = 8) | 5-7x sampler cost |
| Pre-deployment step estimator (exp19) | no rollouts; 24 start states; ~40 min |

**Table 8.3 - Cost items, π0.5 on unperturbed LIBERO suites (exp21, exp24; Michael)**
Source: exp_21 Results timing line ("timing.json, batch 10") and generic-prompt result ("select at most +.07 (b0:16, 10x sampler cost)"); exp_24 "pi0.5 redirect on libero_10" table, commitment-curve job line and header (job 66587235, 56 min), flip-rate probe header (job 66651191, 31 min). Sampler time relative to the unsteered call. Bold = cheapest steered setting.

| Suite and source | Measurement |
|---|---|
| libero_object redirect (exp21, batch 10) | base 0.28 s per call; k9 **+3 %**; k5-9 and k0-4 +13 %; all steps +26 %; select n = 4 / 8 ~2.5x / ~5x |
| libero_object generic prompt (exp21) | select b0:16 at 10x sampler cost (+7 pp at best) |
| libero_10 redirect (exp24, 100 episodes) | k9 0.95x / 0.92x; k8 0.97x / **0.90x**; k5 0.92x / 0.91x; k8-9 1.00x / 0.94x; all 1.19x / 1.15x; k0 0.98x / 0.92x; select N = 8 5.0x; re-noise r0 1.34x (small / large strength) |
| Commitment curve (exp24) | 56 min on 4 kempner_requeue GPUs; flip-rate probe 31 min |

How to read: on π0.5 a last-step gradient changes sampler time by −8 % to +17 % (0.92x on libero_10 to +17 % on CPU); every-step guidance 15-173 %; select 2.5-10x.

---

## 9. DPPO Furniture-Bench diffusion MLP (ta8 / td100), Charles

**Table 9.1 - Throughput, one_leg_low (exp_6 Phase 0)**
Source: exp_6 Results "Phase 0: throughput" and the bullets under it; stab_ags8_buf8M row from Progress Log 2026-11-07 00:40; update cost at K = 10 from 2026-11-06 22:20. H100, 1 process per GPU, K = 20 unless noted, batch 256,
noise-critic steps = utd / 2. Bold = highest training throughput.

| Setting | Base-rollout env steps/s | Training env steps/s | Gradient updates/s | s per episode |
|---|---|---|---|---|
| n = 64, k0 utd 2 | 540 | - | - | 91 |
| n = 256, k0 utd 4 / 16 | 2.1k | 1.86k / 1.37k | 3.6 / 10.7 | 97 / 132 |
| n = 256, adaptive utd 4 / 16 | 2.1k | 1.85k / 1.32k | 3.6 / 10.3 | 97 / 137 |
| n = 1024, k0 utd 4 / 16 / 64 | 5.1k | 4.71k / 3.89k / 2.26k | 2.3 / 7.6 / 17.7 | 153 / 186 / 319 |
| n = 1024, adaptive utd 4 / 16 | 5.2k | 4.74k / 3.75k | 2.3 / 7.3 | 152 / 192 |
| n = 1024, k0 utd 32, batch 1024 | 5.2k | 2.75k | 10.8 | 262 |
| n = 2048, adaptive utd 16 | 7.9k | **6.14k** | 6.0 | 235 |
| stab_ags8_buf8M (K = 10, n = 1024, utd 64), incl. evals | - | 2.64k (= 9.5M per hour, ≈ 228M per 24 h) | - | - |

- Sim + acting per vector step: 1.61 s (n = 1024, H100), 2.07 s (n = 2048). One gradient step incl. distillation: ≈ 31 ms
  fixed k0, ≈ 36-37 ms adaptive (8-point grid), ≈ 41 ms at batch 1024. Update cost at K = 10 (ms per step, actor every
  8th step in brackets): batch 256 21.0 (18.5), 1024 27.2 (23.5), 2048 40.0 (33.5).
- Packing: MPS with 4 processes crashes IsaacGym; 2 processes without MPS give ~7 % lower aggregate throughput (1024-episode
  eval 306 s vs 140 s alone). One run per GPU (exp_6 2026-11-06 14:25 and 14:36 entries; Results bullets).
- Planned sweep (never run): a priori 200-400 GPU-h for 36 runs; per-run budgets 150M env steps (one_leg) set so adaptive
  fits in 24 h (≈ 3.9 s per vector step) (exp_6 "Compute estimate" and Next Steps).

**Table 9.2 - Throughput, lamp_low (A100)**
Source: exp_6 Results "Phase 0: throughput" (lamp row and bullets); sim creation from the 2026-11-06 13:45 entry; round_table probe from the 14:30 entry. K = 10, n = 1024, fixed k0 utd 16. No bold: one setting.

| Setting | Base-rollout env steps/s | Training env steps/s | Gradient updates/s | s per episode |
|---|---|---|---|---|
| n = 1024, k0 utd 16 | 3.6k | 2.91k | 5.7 | 352 (125 chunks) |

- Sim + acting 2.27 s per vector step; 1024-episode eval 299 s; sim creation at 1024 envs 465 s. lamp and round_table
  run on A100 only (H100 PhysX crash).
- round_table_low: no throughput measured; A100 probe at 256 envs took 1.34 s of sim per chunk.

---

## 10. Toy diffusion policy, 2D point mass (exp14 Stage 0, Charles)

**Table 10.1 - Cost of the toy gate runs**
Source: exp_14 Progress Log 2026-11-10 21:46-23:35, 2026-11-12 14:10. No bold: one study.

| Run | Hardware | Wall time |
|---|---|---|
| Stage 0 seed 1 (train 30k steps in 35 s + measurement) | 1 H100 | ~5 min |
| Power diagnostic, seeds 2-5 at P = 16 and 64 | 32 CPU cores | 1.5 min |
| Gate seed 6 | 16 CPUs | 6.7 min |
| Gate seed 7 | 16 CPUs | 1.3 min |
| Gate seed 8 | test partition | 1.0 min |
| Power, seeds 9-16 | test partition | 3.7 min |
| Animation data (toy redraws) | 8 CPUs | 13 min |
