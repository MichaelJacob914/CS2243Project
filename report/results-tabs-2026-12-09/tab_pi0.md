# π0 on LIBERO-10 (LIBERO-Long)

**Model card**

| Field | Value |
|---|---|
| Base model and checkpoint | π0 `pi0_libero` (Physical Intelligence, openpi), `gs://openpi-assets/checkpoints/pi0_libero` (the s3 bucket named in exp_7 no longer exists) |
| Architecture | Flow-matching vision-language-action model (openpi), Euler integration with 10 flow steps. RL code: the DSRL-π0 JAX fork (jaxrl2), `train_adsrl_pi0.py` |
| Inputs | π0: camera images, robot state and the task instruction (openpi LIBERO policy). DSRL agent: 64×64 pixels + 8-d state, plus (by round) nothing (exp7 k0), the raw 50×32 noise x_T (exp7 k>0, exp8) or π0's planned chunk a_base (exp9, exp10) |
| Action dim and chunk | 50-step chunks in a 32-d model action space, 7 real LIBERO channels; π0 is queried every 20 env steps (query_freq 20) |
| K | 10 flow steps; k ∈ {0..9}, k0 = the initial noise (standard DSRL), k9 = the last step |
| Task | LIBERO-10 tasks 4 ("white mug on left plate, yellow-white mug on right plate"), 6 ("white mug on plate, pudding right of plate"), 8 ("both moka pots on stove"); base evals on all 10 tasks |
| Success definition and horizon | LIBERO task success; benchmark init states, 10 no-op settle steps, max 520 steps. Reward −1 per chunk, 0 on success. Deterministic eval = one episode per init state (50 episodes); stochastic eval = 50 episodes |
| Base success, task 4 | 72 % (exp7 Phase 0, 50 eps); 72 % (exp7 rerun, seed 1, 200 eps); 76 % ± 3.0 (exp7 zero-noise job, 200 eps; used by exp8-exp10 and Charles's report); 82 % (exp7 noise-pattern iid row at k0, 100 eps). Sources per row in Table 1.3 |
| Base success, task 6 | 78 % (Phase 0, 50 eps); 79 % (seed 1, 200 eps); 78 % ± 2.9 (zero-noise job, 200 eps); 82 % (noise-pattern iid, 100 eps). See Table 2.3 |
| Base success, task 8 | 66 % (Phase 0, 50 eps); 67.5 % (seed 1, 200 eps); 65.5 % ± 3.4 (zero-noise job, 200 eps); 61 % (noise-pattern iid, 100 eps). exp10 table uses 66 %. See Table 3.3 |
| Who ran it | Charles: exp_7, exp_8, exp_9, exp_10 and his final report (`CS2243Project-charles/report/assets/data/pi0_*.json`). Michael: π0 decision windows (exp_16). Reviews by "Fable" are quoted from the notes. Model facts: exp_7 Setup (checkpoint, steering math, episode protocol, hyperparameters), exp_7 Progress Log 2026-11-07 15:47 (gs:// bucket), exp_9 Setup (7 real channels, a_base) |

## Headline results

- **On π0, the steering step does not matter once the noise layout is fixed: k0, k3 and adaptive k all end at 90-98 %.**
  3 seeds, 1M env steps: task 4 93 / 93 / 90 %, task 6 97 / 98 / 98 %, task 8 97 / 94 / 94 % (k0 / k3 / adaptive),
  against plain π0 at 76 / 78 / 66 %. AUCs differ by at most 0.03 (Tables 1.1, 2.1, 3.1).
- **The noise layout matters more than k.** DSRL-π0's own layout (one 32-d noise row repeated over the 50-step chunk)
  drops untrained π0 from 66-98 % to 2-32 % (10 tasks, mean 86.6 % → 15 %; Table 4.1). With a low-frequency layout and
  π0's plan in the agent's input, k0 DSRL ends 2.0-10.6 pp higher than with the tiled layout (Tables 1.2, 2.2, 3.2).
- **The agent must not see the raw 1600-d noise.** Adding x_T to the observation of tiled k0 DSRL drops it from
  82.7 / 96.7 / 88.7 % to 21.3 / 47.3 / 21.3 % (tasks 4 / 6 / 8; Tables 1.2, 2.2, 3.2). This, plus the tiled noise,
  explains the exp7 k>0 failures (see "Did not hold").
- **Removing π0's sampling noise is itself a strong control.** w = 0 at any k gives 81-88 % on task 4 and 80-87.5 % on
  task 6 (plain 76 / 78 %), but 36.5-53 % on task 8 (plain 65.5 %) (Tables 1.4, 2.4, 3.4).
- **π0 makes no early decision.** Its decision windows equal the Gaussian null on all 5 tested LIBERO-10 tasks
  (midpoints 5.5-6.2 vs null 5.6-6.2 of 10 steps; spread λ1 1.2-2.4) (Section 4.2; exp_16 "Results (2026-11-30)", "π0 windows"). This fits the k0 = k3 tie.

---

## 1. LIBERO-10 task 4 ("white mug on left plate, yellow-white mug on right plate")

### 1.1 RL on the noise (DSRL)

**Table 1.1 - Final success of DSRL at k0, k3 and adaptive k, 3 seeds (bold = best in column)**

Source: exp_10_seeds_transport_libero_2026-11-09.md, "Results" table "LIBERO-10 tasks 4/6/8 (π0, ...)" row 4 (final / AUC; seed 0 = exp_9 run); Charles report `CS2243Project-charles/report/assets/data/pi0_seeds_curves.json` panel "LIBERO-10 task 4" (per-seed curves: mean of last 3 = JSON column, `success[0]` = step-0 eval, `success[1]` = eval at ~50k); 3 seeds (0, 1, 2); deterministic eval, 50 episodes per eval; final = mean of the last 3 evals per seed (150 episodes), then mean over seeds; 1M env steps; low-frequency noise (3 DCT modes per real channel) + a_base observation, bound b = 2.5; adaptive = k-entropy fix (detach), ρ = 0.5; AUC over 0-1M (exp_10). Gain = exp_10 success − 76 % (derived here).

| Method | Success (%), exp_10 note | Success (%), Charles JSON (mean of per-seed L3) | Gain (pp) | AUC | Step-0 eval s0 / s1 / s2 (%) | Eval at ~50k s0 / s1 / s2 (%) |
|---|---|---|---|---|---|---|
| k0 (DSRL) | **93** | 92.7 | **+17** | **0.87** | 86 / 86 / 90 | 72 / 48 / 58 |
| k3 | **93** | **93.1** | **+17** | 0.84 | 82 / 74 / 84 | 76 / 78 / 58 |
| adaptive k | 90 | 89.8 | +14 | 0.84 | 86 / 88 / 86 | 62 / 60 / 74 |

How to read: the three methods are within 3 pp, below the ±6 pp SE of a single 50-episode eval (exp_9 "Results": "each eval has about ±0.06 SE"). All gain 14-17 pp over plain π0.
Caveat (exp_10 Progress Log 2026-11-09 12:19): 6 seed-2 jobs ran the exp11-refactored sampler (π0 path regression-checked).

### 1.2 Guidance (gradient)
Not run on π0 (all guidance studies used π0.5).

### 1.3 Best-of-N (select)
Not run on π0.

### 1.4 Hybrids and controls

**Table 1.2 - k0 DSRL by noise layout and agent input, plus the 1600-d x_T control (bold = best)**

Source: Charles report `CS2243Project-charles/report/assets/data/pi0_final.json`, `rows` with task 4 (rounds exp7 k0, exp8 xtobs, exp9 struct / k0 / k3 / adaptive: `final`, `se`, `start_success`); cross-check `exp_9_lowfreq_abase_2026-11-08.md` "Results" table (t4 column: 0.93 / 0.93 / 0.91 / 0.85; exp7 tiled k0 0.83) and `exp_8_structured_noise_2026-11-08.md` Setup / Progress Log 2026-11-08 14:45; seed 0; deterministic eval, 50 episodes per eval; L3 = mean of the last 3 evals (150 episodes) ± binomial SE; 1M env steps; start = det eval at step 0 with zero agent output (exp_9 only). exp_7 k0 also: det final eval 82 %, stochastic mean of last 3 73 % (exp_7 Progress Log 2026-11-08 09:05).

| Round | Noise layout | Agent input | Bound b | Step | Success (%) L3 ± SE | Start (%) |
|---|---|---|---|---|---|---|
| exp_7 | tiled (one 32-d row repeated over 50 steps; DSRL-π0) | pixels + state | 1 | k0 | 82.7 ± 3.1 | – |
| exp_8 control | tiled | pixels + state + raw x_T (1600-d) | 1 | k0 | 21.3 ± 3.3 | – |
| exp_9 | structured (rank-1 per channel) | pixels + state + a_base | 1 | k0 | 84.7 ± 2.9 | 80 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k0 | **93.3 ± 2.0** | 86 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k3 | **93.3 ± 2.0** | 82 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | adaptive (fix) | 90.7 ± 2.4 | 86 |

How to read: the low-frequency layout + a_base adds +10.6 pp over DSRL-π0's tiled layout at k0 (93.3 vs 82.7 %); the raw x_T input alone drops tiled k0 to 21.3 %.

### 1.5 Diagnostics

**Table 1.3 - Base success of plain π0 on task 4, by evaluation (bold = value used as base by exp_8-exp_10)**

Source: exp_7_pi0_libero_2026-11-07.md: "Results / Phase 0" table (job 58737040, full and tiled columns); Progress Log 2026-11-07 19:00 (seed-1 rerun, job 58767251); Progress Log 2026-11-08 01:00 (zero-noise plain row, SE 0.030; also `pi0_zero_noise.json` `plain`); Progress Log 2026-11-08 ~12:00 (noise-pattern iid row); exp_9 "Results" row "eval_at_start (z=0)" (exp_9 start); each row is a separate evaluation; never averaged.

| Evaluation | Noise | Episodes | Success (%) |
|---|---|---|---|
| exp_7 Phase 0 (job 58737040) | full N(0,I) | 50 | 72 |
| exp_7 base rerun, seed 1 (job 58767251) | full N(0,I) | 200 | 72 |
| exp_7 zero-noise job, plain row (job 58814436) | full N(0,I) | 200 | **76 ± 3.0** |
| exp_7 noise-pattern diagnostic, iid row at k0 | full N(0,I) | 100 | 82 |
| exp_7 Phase 0, DSRL-π0 tiled noise, no RL | tiled | 50 | 12 |
| exp_9 eval at start (z = 0: x_T with its 3 low-frequency modes zeroed; not plain π0) | low-frequency, z = 0 | 50 | 82-86 |

**Table 1.4 - Zero noise (w = 0) injected at step k, no RL (bold = best)**

Source: exp_7 Progress Log 2026-11-08 01:00 ("Zero-noise baseline, task 4 done", job 58814436) and Charles report `pi0_zero_noise.json` (task 4); 200 episodes per k, SE ≈ 2.5 pp; plain π0 in the same job 76 %. Gain derived here.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Success (%) | **88** | 85 | 86 | 87.5 | 87.5 | 84 | 85 | 86.5 | 83.5 | 81 |
| Gain (pp) | **+12** | +9 | +10 | +11.5 | +11.5 | +8 | +9 | +10.5 | +7.5 | +5 |

How to read: exp_7 (Progress Log 2026-11-08 01:00): "removing the noise helps at every k (+5 to +12 points)". An agent can beat plain π0 on this task just by learning w ≈ 0.

**Table 1.5 - Noise pattern injected at step k, no RL (bold = best per column)**

Source: exp_7 Progress Log 2026-11-08 ~12:00 "Noise-pattern diagnostic results" (task 4, job 58929617) and Charles report `pi0_noise_pattern.json` (task 4); 100 episodes per cell. "Untrained agent" = the fresh fixed-k actor, effectively tanh(N(0,1)) per element (rms 0.63); Fable caveat (Progress Log 2026-11-08 ~10:50): it tests tiling and the tanh scale, not a learned pattern.

| Noise (no RL) | k0 (%) | k3 (%) | k6 (%) | k8 (%) |
|---|---|---|---|---|
| iid N(0,I), fresh per step | **82** | 76 | 79 | 78 |
| one N(0,I) row, tiled over 50 steps | 6 | 14 | 3 | 12 |
| untrained agent's noise, tiled | 45 | 35 | 39 | 44 |
| untrained agent's distribution, fresh per step | 78 | **87** | **84** | **86** |

How to read: tiling one row breaks π0 at every k (3-14 %); the same values drawn fresh per step are harmless (76-87 %).

- Starting points of exp_7 conditions (exp_7 "Results / Phase 0: starting point" table, row 4; random tiled w at step k, no RL; job 58737084, 50 eps): k2 with full x_T 4 %, k5 full 10 %, k8 full 20 %, k5 tiled x_T 0 %, k8 tiled 6 %.
- Steering distance (Charles report `pi0_dist.json`, `runs` with task 4, `mean_a_minus_base` first → last; mean action distance to a_base in det evals; exp_7's first point is at ~52k, exp_9's at step 0): exp_7 k0 0.395 → 0.280; exp_9 k0 0.058 → 0.156; k3 0.050 → 0.176; adaptive 0.035 → 0.133; structured 0.028 → 0.038.
- Step chosen by adaptive k (exp_9, k-entropy fix; Charles report `pi0_adaptive_k.json`, panel task 4 / exp9, last column of `frac`; share of sampled training chunks over the last ~50k steps, k0..k9): 15.1, 11.1, 10.9, 13.6, 8.1, 9.7, 10.6, 9.0, 7.0, 5.0 %. exp_9 final det eval ("Results", adaptive step choice): "k=0 and k=3 most common, k=9 rare".

---

## 2. LIBERO-10 task 6 ("white mug on plate, pudding right of plate")

### 2.1 RL on the noise (DSRL)

**Table 2.1 - Final success of DSRL at k0, k3 and adaptive k, 3 seeds (bold = best in column)**

Source: exp_10 "Results" LIBERO table, row 6; Charles report `pi0_seeds_curves.json` panel "LIBERO-10 task 6"; protocol as Table 1.1 (3 seeds, det, 50 eps per eval, mean of last 3, 1M env steps, low-frequency + a_base, b = 2.5). Gain = exp_10 success − 78 % (derived).

| Method | Success (%), exp_10 note | Success (%), Charles JSON (mean of per-seed L3) | Gain (pp) | AUC | Step-0 eval s0 / s1 / s2 (%) | Eval at ~50k s0 / s1 / s2 (%) |
|---|---|---|---|---|---|---|
| k0 (DSRL) | 97 | 97.1 | +19 | 0.94 | 82 / 86 / 78 | 56 / 92 / 80 |
| k3 | **98** | 97.8 | **+20** | **0.95** | 92 / 76 / 84 | 86 / 66 / 84 |
| adaptive k | **98** | **98.0** | **+20** | 0.94 | 92 / 82 / 84 | 64 / 88 / 68 |

How to read: all three within 1 pp, at the ceiling; 19-20 pp over plain π0.

### 2.2 Guidance (gradient)
Not run on π0.

### 2.3 Best-of-N (select)
Not run on π0.

### 2.4 Hybrids and controls

**Table 2.2 - k0 DSRL by noise layout and agent input, plus the 1600-d x_T control (bold = best)**

Source: Charles report `pi0_final.json`, `rows` with task 6; protocol as Table 1.2 (seed 0, det, L3 ± SE over 150 episodes, 1M env steps). exp_7 k0 also: det final 96 %, stochastic mean of last 3 95 % (exp_7 Progress Log 2026-11-08 09:05).

| Round | Noise layout | Agent input | Bound b | Step | Success (%) L3 ± SE | Start (%) |
|---|---|---|---|---|---|---|
| exp_7 | tiled | pixels + state | 1 | k0 | 96.7 ± 1.5 | – |
| exp_8 control | tiled | pixels + state + raw x_T | 1 | k0 | 47.3 ± 4.1 | – |
| exp_9 | structured | pixels + state + a_base | 1 | k0 | 86.0 ± 2.8 | 86 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k0 | **98.7 ± 0.9** | 82 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k3 | 98.0 ± 1.1 | 92 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | adaptive (fix) | 96.7 ± 1.5 | 92 |

How to read: on task 6 the tiled k0 run is already at 96.7 %; the low-frequency layout adds +2.0 pp (within noise). The x_T input still halves tiled k0 (47.3 %).
Note: the exp_8 task-6 control first failed (job 58944002, LIBERO EOFError) and was resubmitted (58978647) (exp_8 Progress Log 2026-11-08 14:45); the exp_8 note has no final number, Charles's JSON does.

### 2.5 Diagnostics

**Table 2.3 - Base success of plain π0 on task 6, by evaluation (bold = value used as base by exp_8-exp_10)**

Source: as Table 1.3 (exp_7 "Results / Phase 0" table; Progress Log 2026-11-07 19:00 seed-1 rerun "tasks 8/6: 0.675/0.79"; Progress Log 2026-11-08 01:50 zero-noise task 6, SE 0.029; noise-pattern entry 2026-11-08 ~12:00; exp_9 "Results" eval_at_start row); never averaged.

| Evaluation | Noise | Episodes | Success (%) |
|---|---|---|---|
| exp_7 Phase 0 | full N(0,I) | 50 | 78 |
| exp_7 base rerun, seed 1 | full N(0,I) | 200 | 79 |
| exp_7 zero-noise job, plain row | full N(0,I) | 200 | **78 ± 2.9** |
| exp_7 noise-pattern diagnostic, iid row at k0 | full N(0,I) | 100 | 82 |
| exp_7 Phase 0, tiled noise, no RL | tiled | 50 | 6 |
| exp_9 eval at start (z = 0; not plain π0) | low-frequency, z = 0 | 50 | 82-92 |

**Table 2.4 - Zero noise (w = 0) injected at step k, no RL (bold = best)**

Source: exp_7 Progress Log 2026-11-08 01:50 ("Zero-noise baseline complete", task 6, job 58814436) and `pi0_zero_noise.json` (task 6); 200 episodes per k; plain π0 78 % in the same job. Gain derived.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Success (%) | **87.5** | 87 | 85 | 80 | 86 | 86.5 | 85.5 | 85 | 80.5 | 81 |
| Gain (pp) | **+9.5** | +9 | +7 | +2 | +8 | +8.5 | +7.5 | +7 | +2.5 | +3 |

**Table 2.5 - Noise pattern injected at step k, no RL (bold = best per column)**

Source: exp_7 Progress Log 2026-11-08 ~12:00 (task 6, job 58929618) and `pi0_noise_pattern.json` (task 6); 100 episodes per cell; same caveat as Table 1.5.

| Noise (no RL) | k0 (%) | k3 (%) | k6 (%) | k8 (%) |
|---|---|---|---|---|
| iid N(0,I), fresh per step | **82** | 77 | 76 | 79 |
| one N(0,I) row, tiled | 12 | 7 | 13 | 30 |
| untrained agent's noise, tiled | 58 | 58 | 61 | 60 |
| untrained agent's distribution, fresh per step | **82** | **82** | **84** | **82** |

- Starting points (exp_7 "Phase 0: starting point" table, row 6; random tiled w at k, no RL, 50 eps): k2 full x_T 8 %, k5 full 12 %, k8 full 30 %, k5 tiled 6 %, k8 tiled 8 %.
- Steering distance (`pi0_dist.json`, task 6, first → last): exp_7 k0 0.352 → 0.208; exp_9 k0 0.095 → 0.189; k3 0.070 → 0.160; adaptive 0.044 → 0.177; structured 0.050 → 0.064.
- Step chosen by adaptive k (exp_9; `pi0_adaptive_k.json` panel task 6 / exp9, last column; share of sampled training chunks, k0..k9): 15.4, 19.1, 12.5, 12.0, 10.8, 9.1, 9.2, 4.9, 4.1, 2.9 %. exp_9 "Results": "spread over k=0–4, few late".

---

## 3. LIBERO-10 task 8 ("both moka pots on stove")

### 3.1 RL on the noise (DSRL)

**Table 3.1 - Final success of DSRL at k0, k3 and adaptive k, 3 seeds (bold = best in column)**

Source: exp_10 "Results" LIBERO table, row 8; Charles report `pi0_seeds_curves.json` panel "LIBERO-10 task 8"; protocol as Table 1.1. Gain = exp_10 success − 66 % (exp_10's base; derived).

| Method | Success (%), exp_10 note | Success (%), Charles JSON (mean of per-seed L3) | Gain (pp) | AUC | Step-0 eval s0 / s1 / s2 (%) | Eval at ~50k s0 / s1 / s2 (%) |
|---|---|---|---|---|---|---|
| k0 (DSRL) | **97** | **96.9** | **+31** | **0.89** | 78 / 76 / 74 | 2 / 62 / 72 |
| k3 | 94 | 94.2 | +28 | 0.86 | 84 / 84 / 74 | 0 / 2 / 56 |
| adaptive k | 94 | 94.0 | +28 | **0.89** | 72 / 76 / 78 | 66 / 92 / 2 |

How to read: k0 leads by 3 pp, within eval noise; every method is near the ceiling, 28-31 pp over plain π0.
Note: some seeds collapse at the first eval (~50k: 0-2 %) and recover; this happens per seed, not "every method" as Charles's caption says (Charles report index.html, figure "Seeds c" caption).

### 3.2 Guidance (gradient)
Not run on π0.

### 3.3 Best-of-N (select)
Not run on π0.

### 3.4 Hybrids and controls

**Table 3.2 - k0 DSRL by noise layout and agent input, plus the 1600-d x_T control (bold = best)**

Source: Charles report `pi0_final.json`, `rows` with task 8; protocol as Table 1.2. exp_7 k0 also: det final 94 %, stochastic mean of last 3 83 % (exp_7 Progress Log 2026-11-08 09:05).

| Round | Noise layout | Agent input | Bound b | Step | Success (%) L3 ± SE | Start (%) |
|---|---|---|---|---|---|---|
| exp_7 | tiled | pixels + state | 1 | k0 | 88.7 ± 2.6 | – |
| exp_8 control | tiled | pixels + state + raw x_T | 1 | k0 | 21.3 ± 3.3 | – |
| exp_9 | structured | pixels + state + a_base | 1 | k0 | 87.3 ± 2.7 | 62 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k0 | **98.7 ± 0.9** | 78 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | k3 | 95.3 ± 1.7 | 84 |
| exp_9 | low-frequency, 3 modes | pixels + state + a_base | 2.5 | adaptive (fix) | 94.7 ± 1.8 | 72 |

How to read: the low-frequency layout adds +10.0 pp over the tiled layout at k0 (98.7 vs 88.7 %); x_T in the input drops tiled k0 to 21.3 % (exp_8 Progress Log 2026-11-08 14:45: "0.06–0.20 throughout" at ~850k, interim).

### 3.5 Diagnostics

**Table 3.3 - Base success of plain π0 on task 8, by evaluation (bold = value used as base by Charles's report)**

Source: as Table 1.3 (exp_7 "Phase 0" table; Progress Log 2026-11-07 19:00 seed-1 rerun 0.675; Progress Log 2026-11-08 00:04 / 22:50 zero-noise task 8 "0.655 ± 0.034"; noise-pattern entry 2026-11-08 ~12:00; exp_9 eval_at_start row; exp_9 Progress Log 2026-11-08 ~17:30 Fable review for the 10.6k smoke eval); bold value = plain π0 line in Charles report captions "π0 a" / "π0 f" (0.655); never averaged. exp_10 "Results" table states 66 %.

| Evaluation | Noise | Episodes | Success (%) |
|---|---|---|---|
| exp_7 Phase 0 | full N(0,I) | 50 | 66 |
| exp_7 base rerun, seed 1 | full N(0,I) | 200 | 67.5 |
| exp_7 zero-noise job, plain row | full N(0,I) | 200 | **65.5 ± 3.4** |
| exp_7 noise-pattern diagnostic, iid row at k0 | full N(0,I) | 100 | 61 |
| exp_7 Phase 0, tiled noise, no RL | tiled | 50 | 2 |
| exp_9 eval at start (z = 0; not plain π0) | low-frequency, z = 0 | 50 | 72-84 |
| exp_9 smoke det eval at 10.6k (z ≈ 0; Fable note) | low-frequency, z ≈ 0 | 50 | 92 |

**Table 3.4 - Zero noise (w = 0) injected at step k, no RL (bold = best)**

Source: exp_7 Progress Log 2026-11-08 00:04 (task 8, job 58814436) and `pi0_zero_noise.json` (task 8); 200 episodes per k, SE ≈ 3.5 pp; plain π0 65.5 % in the same job. Gain derived.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Success (%) | 44 | 43.5 | 39 | 40 | 45.5 | 40 | 45 | 36.5 | 38 | **53** |
| Gain (pp) | −21.5 | −22 | −26.5 | −25.5 | −20 | −25.5 | −20.5 | −29 | −27.5 | **−12.5** |

How to read: exp_7 (Progress Log 2026-11-08 00:04): "Removing the noise hurts at every k on this task". Action distance to a_base falls from 0.089 (k0) to 0.026 (k9) (same entry).

**Table 3.5 - Noise pattern injected at step k, no RL (bold = best per column)**

Source: exp_7 Progress Log 2026-11-08 ~12:00 (task 8, job 58929616) and Charles report `pi0_noise_pattern.json` (task 8); 100 episodes per cell. The exp_7 note had 14 of 16 cells; the two k8 untrained-agent cells come from the JSON.

| Noise (no RL) | k0 (%) | k3 (%) | k6 (%) | k8 (%) |
|---|---|---|---|---|
| iid N(0,I), fresh per step | **61** | **68** | **70** | **64** |
| one N(0,I) row, tiled | 1 | 1 | 5 | 3 |
| untrained agent's noise, tiled | 16 | 13 | 18 | 19 |
| untrained agent's distribution, fresh per step | 50 | 51 | 49 | 48 |

- Starting points (exp_7 "Phase 0: starting point" table, row 8; random tiled w at k, no RL, 50 eps): k2 full x_T 0 %, k5 full 2 %, k8 full 4 %, k5 tiled 4 %, k8 tiled 2 %.
- Steering distance (`pi0_dist.json`, task 8, first → last): exp_7 k0 0.335 → 0.190; exp_9 k0 0.054 → 0.148; k3 0.050 → 0.146; adaptive 0.033 → 0.169; structured 0.033 → 0.041.
- Step chosen by adaptive k (exp_9 "Results", adaptive step choice): final det eval histogram k0..k9 = 115, 187, 169, 63, 77, 70, 29, 46, 37, 6 chunks of 799 (total derived; Charles caption "π0 c" also gives 799) ("mostly k=1–2 ... No drift toward late steps"); share of sampled training chunks (`pi0_adaptive_k.json` panel task 8 / exp9, last column) 14.4, 15.9, 18.5, 14.0, 10.1, 8.3, 5.3, 8.6, 4.1, 0.8 %.

---

## 4. LIBERO-10, all tasks: base roster and decision windows

### 4.1 Base roster (no steering)

**Table 4.1 - Plain π0 and random-noise starting points on LIBERO-10 tasks 0-9 (bold = full-noise base)**

Source: exp_7 "Results": tables "Phase 0: base pi0 on LIBERO-10" (job 58737040, full / tiled; "Mean full 0.866", "SE per cell ≈ 0.06") and "Phase 0: starting point of each steering condition" (job 58737084; mean row); 50 episodes per cell (SE ≈ 6 pp); query every 20 steps. "kK-full" = random tiled w injected at step K with a full 50×32 Gaussian x_T before it; "kK-tiled" = x_T tiled too. This is a per-task roster (one row per task), not a comparison across tasks.

| Task | Full N(0,I) (%) | Tiled (%) | k2-full (%) | k5-full (%) | k8-full (%) | k5-tiled (%) | k8-tiled (%) |
|---|---|---|---|---|---|---|---|
| 0 alphabet soup + tomato sauce in basket | **96** | 32 | 30 | 34 | 46 | 34 | 32 |
| 1 cream cheese + butter in basket | **98** | 30 | 30 | 42 | 78 | 46 | 56 |
| 2 stove on + moka pot on it | **96** | 8 | 8 | 10 | 34 | 4 | 18 |
| 3 black bowl in bottom drawer, close it | **92** | 30 | 14 | 34 | 46 | 24 | 38 |
| 4 (see Section 1) | **72** | 12 | 4 | 10 | 20 | 0 | 6 |
| 5 book in back compartment of caddy | **88** | 16 | 14 | 22 | 44 | 24 | 24 |
| 6 (see Section 2) | **78** | 6 | 8 | 12 | 30 | 6 | 8 |
| 7 alphabet soup + cream cheese in basket | **94** | 16 | 16 | 32 | 62 | 18 | 32 |
| 8 (see Section 3) | **66** | 2 | 0 | 2 | 4 | 4 | 2 |
| 9 yellow-white mug in microwave, close it | **86** | 2 | 2 | 4 | 22 | 4 | 4 |
| Mean over 10 tasks (as stated in exp_7) | **86.6** | 15 | 13 | 20 | 39 | 16 | 22 |

How to read: the tiled layout alone drops π0 from 86.6 % to 15 % on average; even at k8 a tiled offset keeps it at 22-39 %.

- Sanity check, task 0 (job 58742186; exp_7 Progress Log 2026-11-07 16:38 and the note under the starting-point table): a full 50×32 Gaussian w injected at k2 / k5 / k8 gives 86 / 94 / 94 % (base 96 %); a tiled w at k9 gives 80 %. exp_7: "the sampler is fine, the tiled noise is the problem".

### 4.2 Decision windows (exp_16)
- Measured on LIBERO-10 tasks 0 / 2 / 4 / 6 / 8 (job 64879686, `pi05_windows.py --model pi0`, executed part 5 steps as in openpi's LIBERO example; exp_16 Progress Log 2026-11-30 "π0 venv installed"): window midpoints 5.5-6.2 of 10 steps, equal to the Gaussian null on all 5 tasks (null 5.6-6.2); spread λ1 1.2-2.4 (π0.5: 0.02-0.06) (exp_16 "Results (2026-11-30, seed 0)", paragraph "π0 windows").
- exp_16 reading (same paragraph): "Like π0.5, π0 makes no early decision; its earlier window comes from its larger spread."
- Per-task midpoints are not listed in the note, and the output folder has no summary file. exp_15 measured windows on π0.5 only, not on π0.

### 4.3 Compute
- exp_7: 15 runs, expected ≈3.4 h per run and ≈51 GPU-h (exp_7 Progress Log 2026-11-07 20:35, a pre-launch estimate; no measured total in the note); measured 470k (k0) / 443k (adaptive) env steps/h on H100 (exp_7 Progress Log 2026-11-07 16:30 / 16:45); exp_9 quotes exp_7 t8 k3 / k0 at 420-460k env steps/h at the same stage (exp_9 Progress Log 2026-11-08 17:10); π0 call 0.211 s at batch 16 on H100 (exp_7 Progress Log 2026-11-07 15:58).
- exp_9: 1M env steps in 3.3-4.3 h per run (exp_9 "Results"); low-frequency + a_base 375-381k env steps/h (about 13 % slower than exp_7) (exp_9 Progress Log 2026-11-08 17:10).
- exp_10: planned ~3.5 h per run, 1 H100 each, 18 runs, ≈63 GPU-h (exp_10 Setup; a plan, not a measured total).

---

## 5. Figures and videos
- `presentation-assets-2026-12-09/appendix/charles_pi0_tiled_noise.png` - noise-pattern diagnostic on tasks 4 / 6 / 8 by injection step (Tables 1.5, 2.5, 3.5; Charles report figure "π0 e"); its index caption cites the 10-task means 87 % → 15 % (exp_7 "Phase 0" mean row; Table 4.1).
- No other figure or video in the asset index shows π0. Charles's π0 rollout videos are not in his repository (see the index's "Missing" note).

---

## Did not hold (for the Did-not-hold tab)

- **exp_7 sweep, task 4, k3 / k6 / k8 / adaptive (before the k-entropy fix).** L3 det 14.7 / 33.3 / 38.7 / 30.0 % (Charles `pi0_final.json`, task 4, round exp7); exp_7 Progress Log 2026-11-08 09:05 stoch/det 0.17/0.20, 0.33/0.34, 0.34/0.50, 0.29/0.30. Confounded: tiled 32-d noise plus the raw 1600-d x_T in the agent input. exp_8 Progress Log 2026-11-08 14:45: "exp7 k>0 runs were handicapped twice, by tiled noise (diagnostic) and by the raw x_T input." Source: `exp_7_pi0_libero_2026-11-07.md` Progress Log 2026-11-08 09:05, `exp_8_structured_noise_2026-11-08.md` Progress Log 2026-11-08 14:45, `pi0_final.json`.
- **exp_7 sweep, task 6, k3 / k6 / k8 / adaptive.** L3 det 45.3 / 62.7 / 59.3 / 62.7 %. Same confound. Source: `pi0_final.json` (task 6, round exp7); `exp_7` Progress Log 2026-11-08 09:05; `exp_8` Progress Log 2026-11-08 14:45.
- **exp_7 sweep, task 8, k3 / k6 / k8 / adaptive.** L3 det 8.0 / 13.3 / 29.3 / 29.3 % (exp_7 log det final 0.08 / 0.10 / 0.30 / 0.32). Same confound; exp_9 Goal: "(1) tiling one 32-d row over 50 steps puts pi0 off-distribution; (2) a raw 1600-d x_T in the agent obs breaks k=0 DSRL". Source: `pi0_final.json` (task 8, round exp7), `exp_7` Progress Log 2026-11-08 09:05, `exp_9_lowfreq_abase_2026-11-08.md` Goal.
- **exp_7 adaptive k drifts to the last step.** Final chosen-k histograms put, in exp_7's words, "~45%" of chunks on k9 and "~1–5%" on k0 (exp_7 Progress Log 2026-11-08 09:05; e.g. task 4: 65 48 84 25 129 17 125 80 29 469). Confounded run (above) and trained before the k-entropy fix; with the fix (exp_9 Results) the drift disappeared ("No drift toward late steps"). Source: `exp_7` Progress Log 2026-11-08 09:05, `exp_9` Results.
- **exp_7 reading "every k>0 run ends far below plain π0 ... the trained agent is actively making the policy worse".** Explained by the two confounds above, not by the step; with the exp_9 layout k3 matches k0 (Tables 1.1, 2.1, 3.1). Source: `exp_7` Progress Log 2026-11-08 09:05, `exp_9` Analysis.
- **exp_8 structured noise with x_T in the agent input, k0, b = 1 and b = 2.5.** L3 det: task 4 78.7 / 65.3 %, task 6 80.7 / 83.3 %, task 8 74.0 / 65.3 %. The exp_8 Setup: "Unlike exp7 k=0, x_T (1600-d) is now in the agent obs", and its own control shows "The 1600-d x_T observation alone destroys k=0 DSRL learning" (Progress Log 2026-11-08 14:45). Superseded by exp_9's structured + a_base runs (84.7 / 86.0 / 87.3 %). exp_9 Setup quotes b = 1 as 0.76 / 0.78 / 0.70 (tasks 4 / 6 / 8): these are the last single evals; exp_8's interim 0.76 for task 8 was the eval at 952k. Source: `exp_8` Setup & Progress Log 2026-11-08 14:45, `exp_9` Setup, `pi0_final.json` (rounds exp8, exp9).
- **exp_7 learning checks on task 4 (400k env steps, tiled noise).** k0 final det 52 % / stoch 59 % (200 eps) vs base 72 %; adaptive stoch evals ending 0.56; fixed k6 + full x_T 0.12-0.34 ("no clear trend", cancelled at 55 min). Preliminary checks superseded by the 1M sweep (itself confounded for k>0). Source: `exp_7` Progress Log 2026-11-07 19:00.
- **Smoke runs.** exp_7 adaptive GPU smoke (det 0.86 → 0.00 at 32,761 steps; `exp_7` Progress Log 2026-11-07 21:15); exp_8 smoke task 8 structured b = 2.5 (det 0.74 → 0.40 at 21.5k, "too short to read anything into"; `exp_8` Progress Log 2026-11-08 10:25); exp_9 smokes on task 8 (k3 det 0.92 → 0.02 at 21.6k, Progress Log 17:10; adaptive keep 0.72 → 0.30 at 33.7k and adaptive detach 0.74 → 0.04 at 21.8k, "Far too early to judge", Progress Log 19:30). Early collapses that the full runs recovered from.
- **Charles's caption "On task 8 every method briefly collapses at the first eval (50k steps)".** Per seed only some runs collapse (k0 2 / 62 / 72 %, k3 0 / 2 / 56 %, adaptive 66 / 92 / 2 %). Source: Charles report `index.html`, figure "Seeds c" (`pi0_seeds_curves`) caption; `pi0_seeds_curves.json` panel "LIBERO-10 task 8", `success[1]`.
- **Failed runs (no data lost).** LIBERO worker EOFError killed exp_7 t4_ad 58796596 and t6_k0 58796597 (`exp_7` Progress Log 2026-11-07 ~21:50), exp_8 t6 control 58944002 (`exp_8` Progress Log 2026-11-08 14:45), exp_9 t4_k3 59007658 (`exp_9` Progress Log 2026-11-08 17:50); all resubmitted fresh and completed.
