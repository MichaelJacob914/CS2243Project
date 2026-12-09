# π0.5 on LIBERO (LIBERO-10, LIBERO-90, libero_object, libero_spatial, LIBERO-PRO)

**Model card**

| Field | Value |
|---|---|
| Base model and checkpoint | π0.5 `pi05_libero` (Physical Intelligence, upstream openpi @ 215abfb). Fine-tuned on LIBERO-Spatial / Object / Goal / 10, **not** on LIBERO-90 |
| Architecture | Flow-matching vision-language-action model (openpi), Euler integration with 10 flow steps. Port to the steered sampler checked in exp_11 (k0 equals openpi's `sample_actions(noise=w)` to 1e-5) |
| Inputs | π0.5: camera images, robot state, task prompt (exp_21 / exp_24 replace the prompt with generic prompts where stated). DSRL agent: image, robot state and π0.5's proposed action a_base (no task id unless stated) |
| Action dim and chunk | Action horizon 10, 7 real LIBERO channels (plan feature 10 × 7 = 70). DSRL queries π0.5 every 10 env steps (query_freq 10); some base evals use query_freq 5 (marked qf5) |
| K | 10 flow steps; k ∈ {0..9}, k0 = the initial noise (the only step DSRL normally steers), k9 = the last step. "all" = guidance at every step |
| Tasks | LIBERO-10 #8 (DSRL) and all 10 tasks (guidance, select); LIBERO-90 #14, #28, #77 (DSRL) plus multi-task groups; libero_object and libero_spatial unperturbed (guidance, select); LIBERO-PRO `libero_object_temp_x0.3` (main suite), `temp_y0.3`, a `swap` suite, `temp_x0.5` |
| Success definition | LIBERO task success. Redirect studies: lift of a non-instructed target object by 3 cm (episode ends at that lift); "instruction success" = the original task still succeeds. Commitment: first lifted object differs from base. DSRL det eval = one episode per init state (50) |
| Base success | Differs by suite, task, prompt, query_freq and episode count; every value is listed with its source in Section 5.1 (Tables 5.1-5.6). openpi reports 98.8 / 98.2 / 98.0 / 92.4 % on Spatial / Object / Goal / 10 (exp_11 "π0.5 facts") |
| Who ran it | Charles: exp_11 (port, base evals), exp_12 (DSRL 3 seeds) and his report (`pi05_*.json`). Michael: exp_15 - exp_24 (windows, DSRL step studies, multi-task, LIBERO-PRO, tickets, guidance, select, commitment) |

## Headline results

- **DSRL on π0.5: k0, k3 and adaptive k tie.** 3 seeds, 1M env steps: LIBERO-10 #8 93.6 / 93.1 / 91.8 %, LIBERO-90
  #14 95.1 / 94.9 / 94.2 %, #28 98.4 / 99.1 / 99.3 %, #77 99.1 / 98.7 / 97.1 % against bases 74 / 26 / 50 / 20 %
  (Tables 1.1, 1.3-1.5). Steering after the window hurts: k9 45 % vs k0 74 % on LIBERO-90 #14 (Table 1.6).
- **One gradient step at the last flow step k9 matches guidance at every step, at a fraction of the sampler time.**
  libero_object redirect: k9 48 % vs all 38 % (paired +10 pp, se 4.6) at +3 % vs +26 % sampler time (Table 2.4).
  LIBERO-10 held-out inits: k9 +33 / +38 pp vs all +24 / +23 pp (Table 2.2). LIBERO-PRO grid: k9 = all within noise in
  every (suite, energy) cell at +4 % vs +52 % median sampler time (Section 2.5). Guidance at k0 does almost nothing.
- **Best-of-N cannot redirect π0.5: 0 of 1,200 episodes**, and adds at most +7 pp on generic prompts (Section 3). The
  reason: a fresh noise sample at k0 changes π0.5's first lifted object in only 4.5-12.5 % of episodes (2.5-13.0 % across all k, flat in k; Tables
  5.9-5.11; `exp_24` "Flip-rate probe results").
- **Where to steer depends on what must be kept.** LIBERO-10 redirect, 3 init sets: early / mid steps (k2-k7, small λ)
  give +14 to +26 pp lift while keeping 45-53 % instruction success; k9 gives the largest lift (+30 to +38 pp) but keeps
  0-4 % (Table 2.3).
- **Multi-task: similar-task interference at k0 shrinks at the window step, but its size did not replicate.** Group
  {74, 77, 79}: k0 mean 40 / 67 % (seeds 0 / 1) vs k6 72 / 73 %; a task one-hot removes it (86 % vs single-task 71 %)
  (Tables 1.10, 1.11).
- **Constant-noise tickets at k0 hurt unseen tasks** in all 3 ticket seeds (−8.5 / −8.5 / −10.5 pp); tickets at k3 /
  k6 / k9 are near neutral (Table 4.2).

---

## 1. RL on the noise (DSRL)

Common recipe (Charles's exp_12 Setup, reused unchanged by the DSRL runs of exp_15 - exp_17; exp_18 only evaluates exp_17's agents): low-frequency noise (3 DCT modes per real
channel), a_base in the agent input, bound b = 2.5, 12 envs, query_freq 10, evals every 50k env steps (50 stochastic +
50 deterministic episodes). Adaptive k = hybrid SAC with the k-entropy fix (detach), ρ = 0.5.

### 1.1 LIBERO-10

**Table 1.1 - LIBERO-10 #8 ("put both moka pots on the stove"): final success, 3 seeds (bold = best in column)**

Source: exp_12_pi05_libero_2026-11-09.md, section "Results" table (row "LIBERO-10 #8"); Charles report `report/assets/data/pi05_final.json` (`rows[].final`, per seed) and `pi05_curves.json` (panel "LIBERO-10 #8", `success[0]` = step-0 eval, `success[1]` = eval at ~50k); seeds 0-2; deterministic eval, 50 episodes per eval; per-seed final = mean of the last 3 evals (L3, 150 episodes), then mean over seeds; 1M env steps. Base 74 % (exp_12 "Step 1: base re-check" table, job 59248272, 50 eps). Gain derived (success − base).

| Method | Success (%), mean over seeds | Per-seed L3 s0 / s1 / s2 (%) | Gain (pp) | Step-0 eval s0 / s1 / s2 (%) | Eval at ~50k s0 / s1 / s2 (%) |
|---|---|---|---|---|---|
| k0 (DSRL) | **93.6** | 92.7 / 94.7 / 93.3 | **+19.6** | 74 / 88 / 68 | 34 / 36 / 72 |
| k3 | 93.1 | 93.3 / 88.0 / 98.0 | +19.1 | 86 / 86 / 82 | 68 / 72 / 60 |
| adaptive k | 91.8 | 92.7 / 90.7 / 92.0 | +17.8 | 82 / 78 / 74 | 92 / 62 / 64 |

How to read: methods within 1.8 pp, smaller than the seed spread (k3 88.0-98.0 %). exp_12 Analysis: "most of the gain comes within ~200k env steps".

**Table 1.2 - LIBERO-10 #8: steering step vs the window rule, one seed (bold = best)**

Source: exp_15_window_rule_2026-11-24.md, "Results" §4 table ("π0.5 DSRL validation"), row "LIBERO-10 #8"; seed 0; 400k env steps; metric = mean det success over the evals at 50k-400k (learning speed, not final); 50 episodes per eval (± ~6 pp). exp_15 states base 80 % for this table (source not given; see Table 5.1).

| Step | Success (%), mean of evals 50k-400k | First eval ≥ 90 % at |
|---|---|---|
| k0 | 71 | 300k |
| k7 (window rule) | **73** | never |

### 1.2 LIBERO-90

**Table 1.3 - LIBERO-90 #14 ("put the middle black bowl on the plate"): final success, 3 seeds (bold = best)**

Source: exp_12 "Results" table (row "LIBERO-90 #14"); `pi05_final.json` rows and `pi05_curves.json` panel "LIBERO-90 #14"; protocol as Table 1.1. Base 26 % (exp_12 "Step 1: base re-check" table, qf10, 50 eps). Gain derived.

| Method | Success (%), mean over seeds | Per-seed L3 (%) | Gain (pp) | Step-0 eval (%) | Eval at ~50k (%) |
|---|---|---|---|---|---|
| k0 (DSRL) | **95.1** | 94.0 / 94.0 / 97.3 | **+69.1** | 24 / 22 / 24 | 26 / 40 / 74 |
| k3 | 94.9 | 92.7 / 94.7 / 97.3 | +68.9 | 20 / 24 / 28 | 50 / 56 / 48 |
| adaptive k | 94.2 | 91.3 / 94.0 / 97.3 | +68.2 | 24 / 26 / 22 | 48 / 32 / 36 |

**Table 1.4 - LIBERO-90 #28 ("close the top drawer of the cabinet"): final success, 3 seeds (bold = best)**

Source: exp_12 "Results" table (row "LIBERO-90 #28"); `pi05_final.json` rows and `pi05_curves.json` panel "LIBERO-90 #28"; protocol as Table 1.1. Base 50 % (exp_12 "Step 1: base re-check" table, qf10, 50 eps). Gain derived.

| Method | Success (%), mean over seeds | Per-seed L3 (%) | Gain (pp) | Step-0 eval (%) | Eval at ~50k (%) |
|---|---|---|---|---|---|
| k0 (DSRL) | 98.4 | 98.7 / 98.0 / 98.7 | +48.4 | 52 / 46 / 50 | 84 / 96 / 70 |
| k3 | 99.1 | 99.3 / 98.7 / 99.3 | +49.1 | 58 / 42 / 48 | 78 / 88 / 80 |
| adaptive k | **99.3** | 100 / 100 / 98.0 | **+49.3** | 64 / 60 / 54 | 62 / 70 / 78 |

**Table 1.5 - LIBERO-90 #77 ("pick up the book and place it in the back compartment of the caddy"): final success, 3 seeds (bold = best)**

Source: exp_12 "Results" table (row "LIBERO-90 #77"); `pi05_final.json` rows and `pi05_curves.json` panel "LIBERO-90 #77"; protocol as Table 1.1. Base 20 % (exp_12 "Step 1: base re-check" table, qf10, 50 eps). Gain derived.

| Method | Success (%), mean over seeds | Per-seed L3 (%) | Gain (pp) | Step-0 eval (%) | Eval at ~50k (%) |
|---|---|---|---|---|---|
| k0 (DSRL) | **99.1** | 99.3 / 99.3 / 98.7 | **+79.1** | 12 / 10 / 12 | 14 / 96 / 92 |
| k3 | 98.7 | 99.3 / 98.0 / 98.7 | +78.7 | 6 / 12 / 14 | 78 / 88 / 80 |
| adaptive k | 97.1 | 98.0 / 96.0 / 97.3 | +77.1 | 8 / 14 / 20 | 68 / 84 / 88 |

How to read (Tables 1.3-1.5): exp_12 Analysis: "on every task they are within 2.5 points, smaller than the seed spread"; exp_12's stated expectation "ad ≥ k0 if adaptive k helps on π0.5 as it did on π0" (Setup, "Expected") was not borne out (ties).

**Table 1.6 - LIBERO-90 #14: steering step, 1-2 seeds (bold = best)**

Source: exp_15 "Results" §4 table, row "LIBERO-90 #14", and the bullet under it (two-seed means); 400k env steps; metric = mean det success over evals at 50k-400k (learning speed); 50 episodes per eval; first eval ≥ 90 % in brackets. Window rule step: k6 in exp_15 (midpoint 6.96 rounded to 7.0); exp_16's floor rule gives k5 (exp_16 Progress Log 2026-11-30, "Window-k arms submitted").

| Step | Seed 0 (%) | Seed 1 (%) | Two-seed mean (%), as stated |
|---|---|---|---|
| k0 | 74 [350k] | **77** [351k] | **76** |
| k4 | 76 [300k] | – | – |
| k6 (window rule) | **84** [150k] | 68 [250k] | **76** |
| k9 (past the window) | 45 [never] | – | – |

How to read: k0 and k6 tie over two seeds (76 vs 76 %); k9 loses 29 pp against k0 on seed 0.

**Table 1.7 - LIBERO-90 #77: steering step, 1-2 seeds (bold = best)**

Source: exp_15 "Results" §4 table, row "LIBERO-90 #77", and the bullet under it (two-seed means); protocol as Table 1.6. Window rule step k6.

| Step | Seed 0 (%) | Seed 1 (%) | Two-seed mean (%), as stated |
|---|---|---|---|
| k0 | 96 [100k] | **92** [101k] | **94** |
| k4 | 96 [100k] | – | – |
| k6 (window rule) | **99** [50k] | 88 [150k] | 93 |
| k9 (past the window) | 74 [200k] | – | – |

**Table 1.8 - LIBERO-90 #28: steering step, one seed (bold = best)**

Source: exp_15 "Results" §4 table, row "LIBERO-90 #28"; protocol as Table 1.6.

| Step | Seed 0 (%) |
|---|---|
| k0 | **87** [101k] |
| k6 (window rule) | 86 [250k] |

**Table 1.9 - Multi-task group {14, 28, 77}: one agent, no task label, per-task det success at matched per-task env steps (bold = best per row and task)**

Source: exp_15 "Results" §5 table ("Multi-task π0.5"); seed 0; 1.2M env steps = 400k per task; 50 episodes per eval; single = single-task k0 agents (seeds 0 / 1 where two values).

| Per-task env steps | #14 multi k0 (%) | #14 multi k6 (%) | #14 single (%) | #28 multi k0 (%) | #28 multi k6 (%) | #28 single (%) | #77 multi k0 (%) | #77 multi k6 (%) | #77 single (%) |
|---|---|---|---|---|---|---|---|---|---|
| ~100k | 78 | **84** | 44 / 62 | 82 | 80 | **92** | **100** | **100** | 92 / 92 |
| ~200k | **90** | 82 | 76 / 78 | 86 | 82 | **94** | **100** | 98 | 98 / 88 |
| ~400k | 90 | 90 | **94** / 90 | **98** | 96 | 88 | **100** | 90 | **100** / 98 |

How to read: the shared agent matches single-task agents at equal per-task budget (faster on #14). Mean transfer (exp_16 Results, line "exp15 group 14/28/77 (dissimilar)"): k0 +4, k6 +1, adaptive +5 pp.

**Table 1.10 - Similar group S = book→caddy {74, 77, 79}, round 1, seed 0 (bold = best multi-task arm per column)**

Source: exp_16_multitask_windows_2026-11-30.md, "Results (2026-11-30, seed 0)", first table (group S) and the "Window steps used" line; 400k env steps per task; speed = mean det success over evals at ≥ 50k per-task env steps (50 episodes per task per eval, ± ~7 pp); transfer = multi-task speed − single-task k0 speed (seed 0). Window steps: midpoints 6.0 / 7.9 / 8.1 → per-task k5 / k6 / k7, shared k6. Base screen (exp_16 Progress Log 2026-11-30 "Screen complete", 50 eps, qf10): 74 4 %, 77 24 %, 79 50 %.

| Arm | #74 (%) | #77 (%) | #79 (%) | Mean transfer (pp) |
|---|---|---|---|---|
| single-task k0 (reference) | 21 | 96 | 97 | – |
| S k0 | 11 | 72 | 37 | −31 |
| S shared window k6 | **56** | 81 | **79** | **+1** |
| S per-task window k5 / k6 / k7 | 50 | 89 | 68 | −2 |
| S adaptive | 47 | **94** | 73 | 0 |

**Table 1.11 - Similar group S, round 2: second seed, step dose-response and task one-hot (bold = best multi-task run per column)**

Source: exp_16 "Results, round 2 (2026-12-01)" table and the bullets under it; protocol as Table 1.10; "mean" = mean over the 3 tasks. The task one-hot is appended to the agent's state input only. S k0 seed 0 on #74 reads 11 % in round 1 and 12 % here (same run).

| Run | #74 (%) | #77 (%) | #79 (%) | Mean (%) |
|---|---|---|---|---|
| k0, seed 0 | 12 | 72 | 37 | 40 |
| k0, seed 1 | 46 | 86 | 68 | 67 |
| k2, seed 0 | 38 | 94 | 49 | 60 |
| k4, seed 0 | 65 | 90 | 86 | 80 |
| k6, seed 0 | 56 | 81 | 79 | 72 |
| k6, seed 1 | 50 | 88 | 82 | 73 |
| k8, seed 0 | 54 | 92 | 80 | 75 |
| k9, seed 0 | 41 | 92 | 68 | 67 |
| task one-hot, k0 | **68** | 94 | **96** | **86** |
| task one-hot, k6 | 65 | **98** | **96** | **86** |
| single-task k0 (seed 0) | 21 | 96 | 97 | 71 |

How to read: the k0 deficit replicates in direction, not size (gap to k6: 32 pp seed 0, 6 pp seed 1); the dose-response peaks at k4 (80 %), not at the window k6. With the task id, k0 = k6 = 86 %, above single-task agents (71 %).

**Table 1.12 - Dissimilar group D = {77, 14, 59}, seed 0 (bold = best multi-task arm per column)**

Source: exp_16 "Results (2026-11-30, seed 0)", second table (group D); protocol as Table 1.10. Windows: midpoints 7.9 / 7.0 / 5.6 → per-task k6 / k5 / k4, shared k5. Base screen (exp_16 Progress Log 2026-11-30, 50 eps): 77 24 %, 14 26 %, 59 32 %.

| Arm | #77 (%) | #14 (%) | #59 (%) | Mean transfer (pp) |
|---|---|---|---|---|
| single-task k0 (reference) | 96 | 74 | 77 | – |
| D k0 | **98** | 80 | **87** | **+6** |
| D shared window k5 | 91 | **87** | 84 | +5 |
| D per-task window k6 / k5 / k4 (to 300k per task) | 96 | 82 | **87** | **+6** |
| D adaptive | 97 | 78 | 82 | +4 |

How to read: dissimilar tasks transfer mildly positively (+4 to +6 pp) at every step choice.

- **Two-task pairs (exp_16 "Results, round 2", bullet "Pairs"; seed 0, 400k per task, speed metric).** Same scene / different goal {77, 79}: k0 88 / 75 %, window k7 82 / 72 % (single 96 / 97 %), consistent with "interferes at k0". Same goal / different scene {74, 79}: k0 49 / 98 % (#74 gains +28 pp over single), window k6 8 / 43 % ("collapse, unexplained; one seed").
- **Adaptive k in the groups** does not specialize by task: mean chosen step 3.4-3.8 on every task (4.5 on #14 in group D) (exp_16 "Results (2026-11-30)", Reading).
- **Submitted, no results in the notes** (exp_16 Progress Log 2026-12-01; exp_17 Progress Log 2026-12-01 "LIBERO-90 E1 / ablation submitters stay paused"): paper E1 single-task sweep (tasks 74 / 59 / 14 / 0 × k {0, 3, 6, 9} × 3 seeds), recipe ablation on #14 (tiled noise + a_base; low-frequency without a_base), round-3 groups (bowl→plate {12, 14, 30}, tray {59, 60, 64}, D2 {30, 60, 79}), ladder pairs {12, 14}, {12, 30}, {59, 60}, {14, 59}. The exp_15 multi-task adaptive arm is reported only as its transfer (+5 pp).
- **Tickets:** the constant-noise ticket study (exp_18, Setup) ran on LIBERO-PRO x0.3, not LIBERO-90; see Table 4.2.

### 1.3 libero_object (unperturbed)
Not run on this suite (openpi reports 98.2 %; exp_11 "π0.5 facts").

### 1.4 libero_spatial (unperturbed)
Not run on this suite (openpi reports 98.8 %; exp_11 "π0.5 facts").

### 1.5 LIBERO-PRO

#### libero_object_temp_x0.3 (objects shifted 0.3 in x)

- **Single-task step study P1 (exp_17_libero_pro_2026-12-01.md; 400k env steps; det, 50 episodes per eval; final eval).** Arms: k0 and k6 seeds 0-2; window arms (k5 on tasks 0 / 5 / 9, k7 on task 2) seeds 0-2; k3 and k9 seed 0 only. Base: Table 5.5. Source: exp_17 Progress Log 2026-12-02 "P1 complete" (3-seed finals) and 2026-12-01 22:20 "Interim" (seed-0 values).
  - Task 2 (salad dressing, name from exp_19): k0 83 % (3 seeds), k6 57 %, k7 (window) 82 %. Seed 0 only: k3 96 %, k9 16 %.
  - Task 5: flat ~53 % for every k (no learning).
  - Task 6: k0 96 %, k6 98 %.
  - Task 9 (orange juice, name from exp_19): k0 88 %, k5 (window) 81 %, k6 85 %; seed 0: every k ends 76-88 %.
  - Tasks 0 and 1: no final numbers in the note. (prelim.) seed 0 at 50k: task 0 k0 96 % vs k6 58 %; task 1 k0 96 % vs k6 46 %.
  - exp_17 ("P1 complete"): "Every task is a tie across k within seed noise"; the prediction "window = Gaussian null -> k0..k6 tie" was confirmed (exp_17 "Re-plan").
  - Window rule step per task (exp_17 Progress Log 2026-12-01 22:20 "Windows"): 0 → k5, 1 → k6, 2 → k7, 3 → k7, 4 → k5, 5 → k5, 6 → k6, 7 → k6, 8 → k6, 9 → k5.

**Table 1.13 - Zero-shot transfer of the P1 agents to the other x0.3 tasks (bold = best per column)**

Source: exp_18_tickets_2026-12-02.md, section "DSRL zero-shot transfer" table and bullets (gains converted to pp); final P1 checkpoints; det eval, 50 episodes on each of the 9 other x0.3 tasks (504 evals); rows pool agents trained on different source tasks (the k7 row = task-2 agents only). Caveat (exp_18): base from stochastic episodes on inits 25-49; DSRL det evals on all 50 inits.

| Step | Agents | Own-task gain (pp) | Transfer gain, all other tasks (pp) | Transfer gain, never-trained tasks 3, 4, 7, 8 (pp) |
|---|---|---|---|---|
| k0 | 16 | +49 | 0 | −3 |
| k3 | 6 | +50 | +2 | −1 |
| k5 | 9 | +38 | +1 | −1 |
| k6 | 16 | +45 | +2 | −1 |
| k7 | 3 | **+80** | **+5** | **+3** |
| k9 | 6 | +35 | 0 | +1 |

How to read: single-task DSRL agents do not transfer on average at any step (−3 to +5 pp). Single cells: task-1 agents → task 9 +30 to +50 pp; task-5 k3 agent → tasks 0 / 8 −47 / −74 pp.

**Table 1.14 - Multi-task P2: one agent on x0.3 tasks {0, 1, 2, 5, 6, 9} (bold = best)**

Source: exp_17 Progress Log 2026-12-03 "Overnight results" (P2 final, k6 s1 per task, unseen x0.3 tasks) and "Multi-task k6 s1 transfer" (k6 s1 on t3 / t8); exp_17 Setup "Unstated choices" (200k per task); 200k env steps per task (1.2M total); det, 50 episodes per task; final eval; mean over the 6 tasks.

| Arm | Seed 0 (%) | Seed 1 (%) |
|---|---|---|
| k0 | 83 | **89** |
| k6 | **92** | 81 |

How to read: exp_17: "tie". k6 seed 1 per task: t0 100, t1 98, t2 64, t5 52, t6 100, t9 72 %. On unseen x0.3 tasks: t3 k0 88 / 78 % (s0 / s1) vs k6 68 / 92 %; t8 k0 96 / 98 % vs k6 100 / 100 % (base t3 80 %, t8 78 %, 50 eps).

#### libero_object_temp_y0.3 (objects shifted 0.3 in y; transfer only, no agent trained here)

**Table 1.15 - P2 multi-task agents (trained on x0.3) evaluated on y0.3 (bold = best per row)**

Source: exp_17 Progress Log 2026-12-03 "Overnight results" (shift / held-out transfer, base y0.3 50-ep screen) and "[2026-12-03] Multi-task k6 s1 transfer" (k6 s1 cells and the 4-task means) (jobs e17-xfer-mt, e17-xfer-mt-k6s1); det, 50 episodes per cell; 2 seeds per arm. Base = 50-episode y0.3 screen. One suite; one row per task.

| Task | Base (%) | k0 seed 0 (%) | k0 seed 1 (%) | k6 seed 0 (%) | k6 seed 1 (%) |
|---|---|---|---|---|---|
| t0 | 48 | 6 | 10 | **84** | 64 |
| t1 | 38 | **46** | 40 | 38 | 42 |
| t6 | 44 | 30 | 30 | **62** | 14 |
| t8 | 26 | 16 | 0 | **44** | 38 |
| Mean of 4 tasks | 39 | 25 | 20 | **57** | 40 |

How to read: k6 agents are at or above base in both seeds (57 / 40 vs 39 %), k0 agents below in both (25 / 20 %); per task, k6 seed 1 is below k0 on t6 (14 vs 30 %).

- Single-task P1 agents on their own task at y0.3 (exp_17 2026-12-03 "Overnight results"; det, 50 eps; seeds listed): t0 k0 14 / 78 / 0 % vs k6 78 / 40 / 38 %; t1 k0 80 / 36 / 56 % vs k6 28 / 62 / 44 %; t6 k0 18 / 34 % vs k6 20 / 54 %; k5 on t0 0 % in 3 seeds. exp_17: "Noisy, no clear ordering."

#### swap and temp_x0.5
DSRL not run on these suites (no DSRL run on them in exp_15 - exp_19).

---

## 2. Guidance (gradient)

Gradient guidance at step k (OmniGuide-style, full Jacobian); λ is calibrated per step so that the first-chunk executed
action change ("matched change") is equal across steps (exp_19 Progress Log 2026-12-03 ~14:30 "Strength calibration"; exp_21 Design). Gain = paired difference vs base on the same episode ids.

### 2.1 LIBERO-10

**Table 2.1 - Redirect to a non-instructed object, inits 0-9 (bold = best per column)**

Source: exp_24_iterated_select_2026-12-06.md, section "pi0.5 redirect on libero_10 (job 66670591, 30 min; 100 episodes, inits 0-9)" table; all 10 tasks × inits 0-9 = 100 episodes per condition; one seed; λ calibrated to matched change .3 / .6; base lift of the redirect target 24 %, base instruction success 70 %; sampler time relative to base.

| Condition | Gain (pp) at .3 (se) | Gain (pp) at .6 (se) | Instruction success at .3 / .6 (%) | Sampler time at .3 / .6 (× base) |
|---|---|---|---|---|
| k9 | +15 (4.8) | +30 (7.0) | 19 / 4 | 0.95 / 0.92 |
| k8 | +14 | **+31** (5.8) | 30 / 8 | 0.97 / 0.90 |
| k5 | **+18** | +30 (5.8) | **50** / 21 | 0.92 / 0.91 |
| k8-9 | +5 | +27 | 30 / 9 | 1.00 / 0.94 |
| all | +5 | +28 (6.5) | 32 / 12 | 1.19 / 1.15 |
| k0 (λ 4.7e5 / 6.5e5) | −1 | +6 | 49 / **29** | 0.98 / 0.92 |

How to read: one late step (k8 or k9) lifts the target as well as all steps (+30 / +31 vs +28 pp) without the extra sampler time; k0 does almost nothing even at λ 6.5e5.

**Table 2.2 - Redirect, large λ (matched change .6), replicated on held-out init sets (bold = best per column)**

Source: exp_24 section "Results, 2026-12-07 early morning (overnight batch)", table "π0.5 libero_10 replicate (66800325, done)" (jobs 66670591, 66800325); 100 episodes per cell; one seed; cell = lift gain (pp, se), instruction success left (%).

| Condition | Inits 0-9 | Inits 10-19 | Inits 20-29 |
|---|---|---|---|
| k9 | +30 (7), 4 % | **+33 (6), 0 %** | **+38 (7), 2 %** |
| all | +28 (7), 12 % | +24 (7), 6 % | +23 (6), 8 % |
| k5 | +30 (6), 21 % | +26 (6), 23 % | – |
| k2 | **+36 (5), 38 %** | – | – |

How to read: k9 beats all-steps guidance on both held-out init sets (+33 / +38 vs +24 / +23 pp).

**Table 2.3 - Lift vs instruction trade-off by step and strength, 3 init sets (cell = lift gain (pp) / instruction success left (%); bold = highest instruction success at each init set and λ)**

Source: exp_24 section "Results, 2026-12-07 early morning (overnight batch)", table "π0.5 k2 replicate (e24-redirk2 66817476, done)" (jobs 66670591, 66800325, 66817476) and `figures/exp24/libero_tradeoff.csv` (all rows including k8, which is omitted from the markdown table; λ values from its `condition` column; its `instr_lift` column = the instruction-success cells); 100 episodes per cell; one seed; small / large λ = calibrated to matched change .3 / .6; base instruction success 70 %.

| Step (λ small / large) | Inits 0-9, small | Inits 0-9, large | Inits 10-19, small | Inits 10-19, large | Inits 20-29, small | Inits 20-29, large |
|---|---|---|---|---|---|---|
| k2 (111000 / 162000) | +25 / 49 | +36 / **38** | +20 / **47** | +22 / **37** | +21 / **53** | +26 / **38** |
| k5 (13000 / 29600) | +18 / **50** | +30 / 21 | +26 / **47** | +26 / 23 | +21 / 50 | +26 / 25 |
| k7 (3060 / 6950) | +14 / 48 | +31 / 18 | +22 / 45 | +24 / 16 | – | – |
| k8 (1350 / 2700) | +14 / 30 | +31 / 8 | +11 / 28 | +21 / 6 | – | – |
| k9 (463 / 926) | +15 / 19 | +30 / 4 | +9 / 13 | +33 / 0 | +12 / 18 | +38 / 2 |
| all (263 / 494) | +5 / 32 | +28 / 12 | +9 / 27 | +24 / 6 | +11 / 29 | +23 / 8 |

How to read: at matched lift ≈ +30 pp (inits 0-9, large λ) the instruction success left falls with the step: k2 38, k5 21, k7 18, k8 8, k9 4 % (base 70 %).
Preregistered (exp_24, "Queued 2026-12-07" prediction and the bullets under the k2-replicate table): part 1 "k2 lift within ±8 pp of k9 at the large target" FAILED on inits 10-29 (+22 / +26 vs +33 / +38); part 2 "k2 keeps ≥ 25 % instruction, k9 ≤ 5 %" HELD (37 / 38 vs 0 / 2 %).

### 2.2 LIBERO-90
Not run on this suite.

### 2.3 libero_object (unperturbed)

**Table 2.4 - Redirect rate at matched first-chunk action change (bold = best per column)**

Source: exp_21_redirect_select_2026-12-03.md, "Results (2026-12-03...)", paragraph "Redirect (libero_object; ...)" bullets (v2 runs, jobs 66004924 / 66004933); tasks 0-9 × inits 0-9 = 100 episodes per cell; one seed; base redirect 0 of 100 (instructed object lifted 99 of 100), so the rate equals the gain.

| Condition | Redirect (%) at .15 | Redirect (%) at .3 | Redirect (%) at .6 |
|---|---|---|---|
| k0 | 0 | 3 | 15 |
| k2 | **2** | 6 | 25 |
| k4 | 1 | 2 | 20 |
| k6 | **2** | 8 | 25 |
| k7 | **2** | 9 | 32 |
| k8 | **2** | 11 | 25 |
| k9 | 0 | 13 | **48** |
| k8-9 | 0 | 7 | 35 |
| k5-9 | 0 | **14** | 35 |
| k0-4 | 1 | 6 | 25 |
| all | 0 | **14** | 38 |

How to read: at .6 one step at k9 beats every multi-step set (paired: k9 − all +10 pp, se 4.6; k9 − k8-9 +13, se 4.9; k9 − k5-9 +13, se 4.9; k9 − k7 +16, se 5.6), with a smaller executed change over the episode (.32 vs .44 for all). At .3, k9 = all (−1 pp, se 3.3).

- Early steps need huge strength: λ 5.7e5 at k0 vs 817 at k9, with action change 1.48 at k0. Per task, the k9 redirect rate varies 10-90 % (exp_21 "Redirect" bullets).
- Sampler time (batch 10): base 0.28 s per call; k9 +3 %, k5-9 and k0-4 +13 %, all +26 % (exp_21 "Results", timing.json line).

**Table 2.5 - Generic prompt "pick up the object and place it in the basket": reach energy toward the instructed object (bold = best)**

Source: exp_21 "Wave 2 results (2026-12-04)", "Generic prompt, pi0.5" bullet "libero_object"; tasks 0-9 × inits 0-19 = 200 episodes per condition; matched change .6; base 67 %; se ~2-3 pp.

| Condition | k0 | k2 | k4 | k6 | k7 | k8 | k9 | k8-9 | k5-9 | all |
|---|---|---|---|---|---|---|---|---|---|---|
| Gain (pp) | −20.5 | +14 | +16.5 | +17 | +20 | +24.5 | +23.5 | **+25.5** | +23 | +23.5 |

### 2.4 libero_spatial (unperturbed)

**Table 2.6 - Generic prompt "pick up the black bowl and place it on the plate" (bold = best)**

Source: exp_21 "Wave 2 results (2026-12-04)", "Generic prompt, pi0.5" bullet "libero_spatial"; 200 episodes per condition; matched change .6; base 83 %; se ~2-3 pp. The note lists only these conditions ("k8 +.08, ..., k0 −.065").

| Condition | k0 | k8 | k9 | k5-9 | all | k8-9 |
|---|---|---|---|---|---|---|
| Gain (pp) | −6.5 | +8 | +11 | +12 | +12.5 | **+13** |

### 2.5 LIBERO-PRO

Grid-wide (exp_19 broad grid, Progress Log "[2026-12-03 22:40] Grid 99%"; suites x0.3 / y0.3 / swap / x0.5 × energies reach / xy / gated / hover / place; all 10
tasks × inits 0-14, 150 episodes per condition; gain = mean paired gain over matched changes .15 and .3; FINAL at
99 %, 74,340 / 75,000 episodes): k0 ~0 everywhere (−14 to +10 pp); the best single step is k9 in 11 of 20 (suite,
energy) cells; k9 vs all equal within noise in every cell, at +4 % vs +52 % median sampler time (k8-9 +9 %, k5-9 +26 %).

#### libero_object_temp_x0.3

**Table 2.7 - EEF attractor to the object to pick: selection run and held-out confirmation (bold = best held-out gain)**

Source: exp_19_guidance_2026-12-03.md, Progress Log "[2026-12-03 night] Held-out confirmation (init 25-49 ...)" (paired diffs, se, episode disp) and "Sweep complete" (56 conditions); tasks 0, 1, 2, 5, 6, 9; 150 episodes per condition; one seed; paired vs base (base 39.3 % on inits 0-24, x_T seed 0; 40.7 % on held-out inits 25-49). Condition = step:λ.

| Condition | Gain (pp), inits 0-24 (se) | Gain (pp), held-out inits 25-49 (se) | Episode action change, 0-24 / 25-49 |
|---|---|---|---|
| all:670 | +11.3 (5.7) | **+10.7 (5.3)** | .29 / .32 |
| k9:470 | +9.3 (4.7) | +6.7 (4.5) | .14 / .18 |
| k7:2200 | see Did not hold | 0.0 | – |
| k5:8700 | see Did not hold | −2.0 | – |
| k4:18000 | see Did not hold | −0.7 | .50 / .99 |
| k2:71000 | see Did not hold | −3.3 | – |
| k1:130000 | see Did not hold | 0.0 | .46 / .70 |

How to read: only guiding every step or the last step replicates on held-out inits (+10.7 / +6.7 pp); early and middle single steps fall back to base. IN_FLIGHT_2026-12-03.md: "Early steps need 10^3-10^4 times the strength".

- Strength calibration (exp_19 Progress Log 2026-12-03 ~14:30; first chunk, λ 1024): action change k0 .0013, k1 .0023, k2 .0043, k3 .0086, k4 .017, k5 .035, k6 .072, k7 .14, k8 .28, k9 .66, all 1.52 ("doubles per step"); energy ratio E/E0 1.000 (k0-k2) to .753 (k9), .538 (all).
- Over the full sweep (exp_19 Progress Log "[2026-12-03 night] Sweep complete" and "[2026-12-03 evening] Re-roll control"): success is flat at base for action change below ~.1; at matched change ~.13, k1-k4 give 39-41 %; very strong guidance (change > 1.5) hurts (27 %; Re-roll control; Sweep complete gives 25-33 % for change > ~1).
- Per task (exp_19 "[2026-12-03 evening] Re-roll control", pooled over steps): task 2 base success / lift / success-given-lift 4 / 20 / 20 % → 30 / 78 / 38 % at moderate strength (base fails to reach); task 1 success-given-lift 36 → 60 % (moderate) → 73 % (strong); task 9 40 → 21 %; task 0 52 → 47 % (moderate) → 15 % (strong); tasks 5 and 6 neutral at moderate strength, hurt at strong.
- Broad grid on x0.3 (exp_19 "[2026-12-03 22:40] Grid 99%"; inits 0-14): gains −11 to +11 pp; reach energy k9 +9 vs all +5 pp; the place energy hurts (all −11, k5-9 −10, k2 +1 pp).

**Table 2.8 - x0.3, reach energy, held-out inits 15-29 (bold = best per column)**

Source: exp_21 "Wave 2 results (2026-12-04)", line "Held-out replicate (inits 15-29, 150 eps / suite)", x0.3 entry; 150 episodes; two matched changes (as in the exp_19 grid).

| Condition | Gain (pp), change 1 | Gain (pp), change 2 |
|---|---|---|
| k9 | **+10.7** | +8.0 |
| all | +6.0 | **+13.3** |

#### libero_object_temp_y0.3

**Table 2.9 - y0.3: grid cell and held-out replicate (bold = best per column)**

Source: exp_19 Progress Log "[2026-12-03 22:40] Grid 99%" (grid, inits 0-14, 150 eps; gated energy cell "y0.3/gated .20 vs .21") and exp_21 "Wave 2 results", "Held-out replicate" y0.3 entry (inits 15-29, reach energy, 150 eps, two matched changes). Grid gains on y0.3 range +5 to +26 pp over energies. Grid base 31 % (exp_19 "[2026-12-03 evening] Grid interim").

| Condition | Grid, gated energy (pp) | Held-out, change 1 (pp) | Held-out, change 2 (pp) |
|---|---|---|---|
| k9 | +20 | +22 | +15 |
| all | **+21** | **+23** | **+17** |

#### swap suite (base suite not named in exp_19 / exp_21)

**Table 2.10 - swap: grid cell and held-out replicate (bold = best per column)**

Source: as Table 2.9 (grid cell = reach energy, "swap/reach .22 vs .24"; exp_21 "Held-out replicate" swap entry). Grid gains on swap range +10 to +24 pp.

| Condition | Grid, reach energy (pp) | Held-out, change 1 (pp) | Held-out, change 2 (pp) |
|---|---|---|---|
| k9 | +22 | +33 | +18 |
| all | **+24** | **+35** | **+20** |

#### libero_object_temp_x0.5

**Table 2.11 - x0.5: held-out replicate (bold = best per column)**

Source: exp_21 "Wave 2 results", "Held-out replicate" x0.5 entry (inits 15-29, reach, 150 eps). Grid base 1 % and grid gains +4 to +9 pp (exp_19 "[2026-12-03 22:40] Grid 99%").

| Condition | Held-out, change 1 (pp) | Held-out, change 2 (pp) |
|---|---|---|
| k9 | **+8** | **+7** |
| all | +7 | **+7** |

- Held-out k0 over the four suites: −4 to +9 pp (pooled range in exp_21 "Held-out replicate").

---

## 3. Best-of-N (select)

Branch-and-select at step k: N candidates (candidate 0 = unsteered), the energy picks one. No full k × N grids exist for
π0.5.

### 3.1 LIBERO-10

**Table 3.1 - Select vs redirect target, inits 0-9 (bold = best)**

Source: exp_24 "pi0.5 redirect on libero_10 (job 66670591 ...)" table, row "select b0 / b4 / b8, N=8"; 100 episodes; N = 8; base lift of target 24 %, instruction 70 %.

| Condition | Gain (pp) | Instruction success (%) | Sampler time (× base) |
|---|---|---|---|
| select at k0, N = 8 | −1 | 69-70 | 5.0 |
| select at k4, N = 8 | **0** | 69-70 | 5.0 |
| select at k8, N = 8 | −1 | 69-70 | 5.0 |

How to read: select cannot redirect π0.5 on LIBERO-10 (inits 0-9; select was not run on the held-out init sets). One gradient step at k9 gives +30 pp (Table 2.1).

### 3.2 LIBERO-90
Not run on this suite.

### 3.3 libero_object (unperturbed)
- Redirect (exp_21 "Results", "Redirect" bullets, v2; 100 episodes per condition, inits 0-9): **0 of 1,200 episodes redirected** over k in 0..9 and N = 4, 8. Candidates barely differ (executed action change .03-.08, largest at k0). Sampler cost ~2.5× (N = 4) and ~5× (N = 8).
- Generic prompt, reach energy (exp_21 "Wave 2 results", libero_object and "Select barely moves the choice" bullets; 200 episodes, base 67 %): at most +7 pp (k0, N = 16, 10× sampler cost); N = 4 / 8 at every k +2.5 to +4.5 pp. The non-instructed object is lifted first in 61 of 200 base episodes and 50 of 200 at k0, N = 16. Candidates differ by .02-.09 in action.

### 3.4 libero_spatial (unperturbed)
- Generic prompt, reach energy (exp_21 "Wave 2 results", libero_spatial bullet; 200 episodes, base 83 %; wrong bowl first in 23 of 200): select −1 to +3 pp at every k.

### 3.5 LIBERO-PRO (exp_21 "Branch-and-select vs gradient guidance, reach energy, shifted suites" and "Results" timing line; reach energy, N = 8, inits 0-14, 150 episodes; sampler 5-7× at batch 8)
- x0.3: select −1 to +6 pp (best at k6) vs gradient k9 +13 pp.
- y0.3: select −5 to +1 pp vs gradient k9 +19 pp.
- swap: select +3 to +5 pp vs gradient k9 +28 pp.
- x0.5: select 0 to +2 pp vs gradient k9 +7 pp.
- Held-out inits 15-29: select at k6, N = 8 gives +1 to +7 pp (pooled over the four suites; exp_21 "Held-out replicate", "b6:8"). Candidates differ by .02-.19 in executed action (more at early k).

---

## 4. Hybrids and controls

### 4.1 LIBERO-10

**Table 4.1 - Re-noise only at k0 (no energy, no selection; single row, no bold)**

Source: exp_24 "pi0.5 redirect on libero_10 (job 66670591 ...)" table, row "r0"; 100 episodes, inits 0-9.

| Condition | Gain in target lift (pp) | Instruction success (%) | Sampler time (× base) |
|---|---|---|---|
| r0 (fresh noise at k0) | 0 | 70 | 1.34 |

How to read: re-noising at k0 changes nothing (r0 = base), which is why select has nothing to choose from.

### 4.2 LIBERO-90
- Task one-hot in the agent input (exp_16 "Results, round 2"; Table 1.11): removes the similar-task interference (86 % at both k0 and k6). User (2026-12-01, quoted in exp_16): no further task-id experiments.

### 4.3 libero_object / libero_spatial
No hybrids run. The energy-free re-noise curves are in Section 5.3.

### 4.4 LIBERO-PRO x0.3

**Table 4.2 - Constant-noise tickets injected at step k, mean of 3 ticket seeds (cell = success % (gain pp); bold = best per column)**

Source: exp_18 section "Replication (ticket seeds 1 and 2 COMPLETED 2026-12-02 ...)" table and bullets (deltas converted to pp, rounded); setup from exp_18 "Setup" / "Unstated choices"; random search over 64 constant noises (4 episodes per search task), search tasks 0, 1, 2, 5, 6, 9 on inits 0-24; eval on held-out inits 25-49, 25 episodes per task and condition; base pooled over 12 runs (300 episodes per task): search tasks 36.8 %, unseen tasks (3, 4, 7, 8) 39.5 %. k0 = the Golden Ticket method.

| Step | Shared ticket, search tasks | Shared ticket, unseen tasks | Top-3 mean, search | Top-3 mean, unseen | Per-task ticket, own task |
|---|---|---|---|---|---|
| k0 | 44.2 (+7) | 30.0 (−10) | 43.6 (+7) | 32.9 (−7) | 51.3 (+15) |
| k3 | **47.8 (+11)** | 37.3 (−2) | 44.0 (+7) | 37.6 (−2) | **53.3 (+17)** |
| k6 | 47.1 (+10) | 37.0 (−3) | **45.0 (+8)** | 37.4 (−2) | 50.4 (+14) |
| k9 | 41.6 (+5) | **38.0 (−2)** | 41.8 (+5) | **39.6 (0)** | 41.1 (+4) |

How to read: in all 3 seeds a constant k0 ticket hurts unseen tasks (shared ticket −8.5 / −8.5 / −10.5 pp); k3 / k6 / k9 tickets stay within −7 to +4 pp. On search tasks k0 and later steps are similar once seeds 1-2 are added.

- Per unseen task, all shared tickets, 3 seeds (exp_18 "Replication" bullets): task 8 (base 78 %) k0 40, k3 67, k6 67, k9 80 %; task 3 (base 80 %) k0 91, k3 84, k6 83, k9 78 %. Tasks 4 and 7: 0 % in every condition (exp_18 "Results", seed-0 tickets).

**Table 4.3 - Guidance no-op and re-roll controls on x0.3 (controls, no bold)**

Source: exp_19 Progress Log "[2026-12-03 evening] Re-roll control" (base seeds 0 / 1, agreement, per task) and "[2026-12-03 12:15]" (λ = 4 rows); tasks 0, 1, 2, 5, 6, 9; inits 0-24; 150 episodes per condition.

| Control | Success (%) | Note |
|---|---|---|
| base, x_T seed 0 | 39.3 | reference |
| base, x_T seed 1 (re-roll) | 39.3 | per-episode agreement .72; per task 0 56, 1 36, 2 8, 5 48, 6 64, 9 24 % |
| guidance at k3 / k4 / k5 / k6 with λ = 4 (no-op, action change 0.0006) | 40.7 / 40.7 / 38.7 / 43.3 | "lambda 4 rows = base replicates" |

---

## 5. Diagnostics

### 5.1 Base success by suite (each evaluation listed separately; never averaged)

**Table 5.1 - LIBERO-10 base success, by task and evaluation**

Source: as given per row: exp_11 "π0.5 facts" (openpi) and "Results" (LIBERO-10, 50 eps); exp_12 "Step 1: base re-check"; exp_15 "Results" §3 table (windows) and §4 table (base .80); exp_24 "Flip-rate probe results" table and the "pi0.5 redirect on libero_10" table (r0 row, instruction .70); exp_16 Progress Log 2026-12-01 (unperturbed pipeline at 20 eps) and exp_17 "Why LIBERO-PRO" (~0.85-1.0).

| Task | Evaluation (source) | Protocol | Episodes | Success (%) |
|---|---|---|---|---|
| suite | openpi reported (via exp_11) | – | – | 92.4 |
| #0 | exp_15 windows | qf5 | 6 | 100 |
| #2 | exp_15 windows | qf5 | 6 | 100 |
| #4 | exp_11 base eval | qf5 | 50 | 100 |
| #4 | exp_15 windows | qf5 | 6 | 100 |
| #6 | exp_11 base eval | qf5 | 50 | 96 |
| #6 | exp_15 windows | qf5 | 6 | 100 |
| #8 | exp_11 base eval | qf5 | 50 | 66 |
| #8 | exp_12 re-check (job 59248272; used by exp_12 and Charles's report) | qf10 | 50 | 74 |
| #8 | exp_15 windows | qf5 | 6 | 67 |
| #8 | exp_15 §4 DSRL table (source not stated) | – | – | 80 |
| all 10 | exp_24 flip probe, prompt "pick up an object" | – | 200 | 74 |
| all 10 | exp_24 flip probe, prompt "complete the task" | – | 200 | 74 |
| all 10 | exp_24 redirect study: instruction success (inits 0-9) | – | 100 | 70 |
| each | exp_17 LIBERO-PRO pipeline, unperturbed libero_10 | qf10 | 20 per task | ~85-100 per task |

**Table 5.2 - LIBERO-90 base success roster (one row per task; bold = the three DSRL tasks)**

Source: exp_11 "Results" per-task line (all 90 tasks, full N(0,I) noise, qf5, 20 eps per task, "±0.1 SE" from exp_11 Analysis), exp_16 screens (Progress Log 2026-11-30 "Partial 50-episode screen" and "Screen complete"; "Results, round 2" bullet "Round 3 submitted" for screen2; qf10, 50 eps), exp_12 re-check (qf10, 50 eps), exp_15 windows (qf5, 6 eps). exp_16: "exp11's 20-episode numbers were optimistic".

| Task | exp_11, 20 eps (%) | exp_16 screen, 50 eps (%) | exp_12, 50 eps (%) | exp_15, 6 eps (%) |
|---|---|---|---|---|
| 0 | 10 | 4 | – | – |
| 2 | 85 | 58 | – | – |
| 12 | 60 | 56 | – | – |
| 13 | 20 | 2 | – | – |
| **14** | 35 | 26 | 26 | 33 |
| 18 | 10 | 0 | – | – |
| **28** | 35 | 52 | 50 | 33 |
| 29 | 80 | 60 | – | – |
| 30 | 75 | 52 | – | – |
| 35 | 5 | 2 | – | – |
| 38 | 45 | 64 | – | – |
| 47 | 95 | 100 | – | – |
| 50 | 95 | 96 | – | – |
| 53 | 5 | 4 | – | – |
| 54 | 90 | 90 | – | – |
| 56 | 90 | 98 | – | – |
| 59 | 5 | 32 | – | – |
| 60 | 55 | 56 | – | – |
| 64 | 60 | 56 | – | – |
| 69 | 5 | 4 | – | – |
| 70 | 75 | 72 | – | – |
| 74 | 5 | 4 | – | – |
| **77** | 30 | 24 | 20 | 0 |
| 79 | 40 | 50 | – | – |
| 82 | 25 | 70 | – | – |

- exp_11 "Results" over all 90 tasks: mean 29 %; 50 tasks at 0 %, 7 in (0, 20) %, 10 in [20, 70] %, 12 in (70, 100) %, 11 at 100 %.
- exp_16 eligibility rule ("Task selection rule", fixed before training; widened rule in Progress Log 2026-11-30): base in [4, 50] % → tasks 0, 14, 53, 59, 69, 74, 77, 79; widened to [4, 70] % before screen 2.

**Table 5.3 - libero_object (unperturbed) base success**

Source: as given per row: exp_11 "π0.5 facts"; exp_21 "Results" ("instructed object lifted 99/100"); exp_21 "Wave 2 results" (base .67); exp_17 "Why LIBERO-PRO" (~0.85-1.0) and exp_16 Progress Log 2026-12-01 (20 eps).

| Evaluation (source) | Episodes | Success (%) |
|---|---|---|
| openpi reported (via exp_11) | – | 98.2 |
| exp_21 redirect study: instructed object lifted (tasks 0-9, inits 0-9) | 100 | 99 |
| exp_21 / exp_24 generic prompt "pick up the object and place it in the basket" | 200 | 67 |
| exp_17 LIBERO-PRO pipeline, unperturbed libero_object | 20 per task | ~85-100 per task |

**Table 5.4 - libero_spatial (unperturbed) base success**

Source: exp_11 "π0.5 facts" (openpi reported 98.8); exp_21 "Wave 2 results", libero_spatial bullet (base .83, 200 eps).

| Evaluation (source) | Episodes | Success (%) |
|---|---|---|
| openpi reported (via exp_11) | – | 98.8 |
| exp_21 / exp_24 generic prompt "pick up the black bowl and place it on the plate" | 200 | 83 |

**Table 5.5 - LIBERO-PRO libero_object_temp_x0.3 base success, one row per task**

Source: exp_17 "Why LIBERO-PRO" table, x0.3 column (20 eps, qf10); exp_18 "Results" line "Base per task" (seed-0 pooled, 100 eps, inits 25-49, stochastic); exp_19 "[2026-12-03 evening] Re-roll control" per task (25 eps, inits 0-24); exp_17 2026-12-03 "Overnight results" 50-episode base t3 80 %, t8 78 %. Task names in brackets from exp_19 (same Re-roll entry); exp_19 calls task 9 "orange juice".

| Task | exp_17 screen, 20 eps (%) | exp_18 base, 100 eps (%) | exp_19 re-roll, 25 eps (%) |
|---|---|---|---|
| 0 (alphabet soup) | 40 | 47 | 56 |
| 1 (cream cheese) | 40 | 44 | 36 |
| 2 (salad dressing) | 5 | 2 | 8 |
| 3 | 85 | 79 | – |
| 4 | 0 | 0 | – |
| 5 | 55 | 41 | 48 |
| 6 | 60 | 62 | 64 |
| 7 | 0 | 0 | – |
| 8 | 80 | 78 | – |
| 9 (orange juice) | 35 | 30 | 24 |

- Pooled x0.3 bases (exp_19 "Calibrated half running" / "Held-out confirmation"; exp_18 "Results" and "Replication"): exp_19 sweep 39.3 % (tasks 0 1 2 5 6 9, inits 0-24, 150 eps) and 40.7 % (inits 25-49); exp_18 seed 0 search 37.7 % / unseen 39.3 %; exp_18 pooled over 12 runs search 36.8 % / unseen 39.5 %.

**Table 5.6 - LIBERO-PRO libero_object_temp_y0.3 base success, one row per task**

Source: exp_17 "Why LIBERO-PRO" table, y0.3 column (20 eps) and 2026-12-03 "Overnight results" ("Base y0.3 (50-ep screen)"; supersedes for tasks 0, 1, 6, 8).

| Task | 20-eps screen (%) | 50-eps screen (%) |
|---|---|---|
| 0 | 75 | 48 |
| 1 | 35 | 38 |
| 2 | 0 | – |
| 3 | 0 | – |
| 4 | 0 | – |
| 5 | 100 | – |
| 6 | 50 | 44 |
| 7 | 0 | – |
| 8 | 15 | 26 |
| 9 | 0 | – |

- y0.3 grid base (exp_19 "Grid interim"): 31 %.
- x0.5 (exp_17 "Why LIBERO-PRO" table, 20 eps): 0 % on every task except task 1 (5 %); exp_19 grid base 1 % ("Grid 99%").
- swap suites (exp_17 "Why LIBERO-PRO", 50 eps; bimodal, 6 of 30 tasks in 5-80 %): libero_10_swap task 1 24 %, task 5 64 %; goal_swap task 1 80 %, task 8 56 %; object_swap task 0 54 %, task 6 54 %; interim (exp_16 Progress Log 2026-12-01, last entry) goal 0 / 2 0 %, goal 3 94 %, object 1 100 %, object 2 0 %, libero_10 task 0 0 %. Smoke libero_10_swap task 0: 0 of 4 (leaderboard π0.5 on LIBERO-10 "Pos": 8 %) (exp_16 Progress Log 2026-12-01). Which swap suite the exp_19 / exp_21 grid used is not named.
- Other shift screens (exp_17 "Why LIBERO-PRO" table, 20 eps per task): x0.1 and y0.1 keep 55-100 % per task; x0.2 / x0.4 / y0.2 / y0.4 died with their host job (see Did not hold).

### 5.2 Decision windows

**Table 5.7 - LIBERO-10 windows (exp_15 §3)**

Source: exp_15 "Results" §3 table ("π0.5 windows"); script `pi05_windows.py` (named in exp_16); base from 6 episodes (qf5, exp_15 §3 last bullet); midpoints in flow steps of 10.

| Task | Base (%) | Action window midpoint | Gaussian-null midpoint | Spread λ1 |
|---|---|---|---|---|
| #0 | 100 | 6.2 | 6.1 | .026 |
| #2 | 100 | 7.3 | 7.5 | .058 |
| #4 | 100 | 6.2 | 5.8 | .022 |
| #6 | 100 | 8.0 | 5.8 | .016 |
| #8 | 67 | 8.0 | 8.2 | .026 |

**Table 5.8 - LIBERO-90 windows (exp_15 §3 and exp_16)**

Source: exp_15 "Results" §3 table (base 6 eps) and exp_16 "Results (2026-11-30)" line "Window steps used" plus Progress Log 2026-11-30 "Window-k arms submitted" (6.96 / 7.93; midpoints → window step by the floor rule).

| Task | Base (%) | Action window midpoint | Gaussian-null midpoint | Spread λ1 | Window step (exp_16 rule) |
|---|---|---|---|---|---|
| #14 | 33 | 7.0 (exp_16: 6.96) | 7.1 | .33 | k5 |
| #28 | 33 | 7.5 | 8.3 | .082 | – |
| #77 | 0 | 7.9 (exp_16: 7.93) | 8.2 | .10 | k6 |
| #74 | – | 6.0 | – | – | k5 |
| #79 | – | 8.1 | – | – | k7 |
| #59 | – | 5.6 | – | – | k4 |

- exp_15 "Results" §3 bullets: windows in log-SNR +1.0 to +2.8, inside the DPPO-family range (−0.3 to +3.2); "the late step index comes mostly from π0.5's uniform flow-time grid". The window equals the Gaussian null on 7 of 8 tasks (#6 is the visible exception). "Consequence: on π0.5, O_action ≥ 0.9 up to step ~5, so steps 0–5 keep nearly full control and should perform alike."
- LIBERO-PRO x0.3 (exp_17 Progress Log 2026-12-01 22:20 "Windows"): midpoints 6.1-8.3 vs null 5.8-8.2; window steps listed in Section 1.5.
- exp_16 "Results (2026-11-30)" last paragraph ("π0 windows"): π0.5 spread λ1 .02-.06 vs π0 1.2-2.4 (same LIBERO-10 tasks).
- exp_17 gap claim ("Re-plan" section): π0.5 is the gap-0 point (window = null), where the window step ties k0.

### 5.3 Commitment: how often fresh noise changes the decision

**Table 5.9 - libero_object, generic prompt: P(first lifted object differs from base) after re-noise at step k (bold = highest)**

Source: exp_24 "pi0.5 commitment curve (job 66587235, completed in 56 min)" table, row "object"; `figures/exp24/commitment.csv`; paired, same x_T stream; 200 episodes per k, inits 0-19; se ≈ 2 pp; base success 67 %.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| P(differs) (%) | 7.5 | 9.5 | 8.0 | **10.0** | 7.0 | 7.0 | 8.5 | 9.0 | 7.0 | 5.5 |

**Table 5.10 - libero_spatial, generic prompt: P(first lifted object differs from base) after re-noise at step k (bold = highest)**

Source: as Table 5.9, row "spatial"; base success 83 %.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| P(differs) (%) | 12.5 | **13.0** | 8.5 | 12.0 | 9.5 | 4.5 | 12.5 | 10.0 | 9.0 | 12.0 |

How to read (Tables 5.9-5.10): flat in k; exp_24 (commitment Reading): "this floor is closed-loop divergence from small action differences, not a noise-driven decision" (D3IL Avoid m1 for contrast, exp_24 "Avoid curves for comparison": .66 → .12 from k0 to k7). Executed-chunk change falls from .083 (k0) to .034 (k9) on object; success-flip rate ≈ first-lift flip rate.

**Table 5.11 - LIBERO-10 flip-rate probe (all 10 tasks)**

Source: exp_24 "Flip-rate probe results (job 66651191 ...)", libero_10 table; 200 episodes per condition; r0 / r5 = re-noise at k0 / k5.

| Prompt | Base success (%) | P(first lifted differs), r0 (%) | P(first lifted differs), r5 (%) | P(success flips), r0 (%) |
|---|---|---|---|---|
| "pick up an object" | 74 | 4.5 | 4.5 | 13 |
| "complete the task" | 74 | 5.5 | 2.5 | 16 |

- Flips concentrate in tasks 0-2 (exp_24 flip-probe bullets). exp_24: "Even with a content-free prompt, pi0.5 reaches the base success of the original tasks (.74). It infers the task from the scene." The planned select-redirect phase was dropped (prediction ≈ 0).

### 5.4 Guidance cost and step estimators
- Sampler-time overhead differs by source and batch (all copied, not reconciled): exp_21 redirect (batch 10; "Results" timing line) k9 +3 %, all +26 %; exp_19 grid (median; "Grid 99%") k9 +4 %, all +52 %; exp_24 LIBERO-10 (Table 2.1) k9 0.92-0.95× and all 1.15-1.19× base; IN_FLIGHT_2026-12-03.md (A100) one guided step ~6 %, steps 0-4 27 %; exp_19 CPU ("CPU feasibility", 16 cores, batch 1) k9 +17 %, all +173 %.
- (prelim.) Pre-deployment estimator, exp_19 ("Framing" section, "[2026-12-03 night] Pre-deployment estimator"; no rollouts, 24 start states, ~40 min): efficiency (1 − E/E0) / action change at .15 ranks k9 .48, all .45, k8 .36, k7 .32, k1 .32, k6 .31, k0 .31, k5 .30, k2 .30, k4 .30, k3 .29; against the sweep success interpolated at .15 (k9 48, all 47, k8 40, k7 46, k1 41, k6 42, k0 36, k5 40, k2 40, k4 42, k3 40 %): Spearman .57 (n = 11); top two = the two held-out replicating settings. Caveat: "trivial 'always late' prior predicts the same"; one policy, suite and energy; choices PENDING.

### 5.5 Port, adaptive k and compute
- Port correctness (exp_11 Progress Log 2026-11-09 11:42, 37 / 37 tests): k0 equals upstream `sample_actions(noise=w)` (atol 1e-5); the implied noise at k1-k9 reproduces plain sampling (max error ≤ 1.3e-5 vs random-w effect 0.6-6.5); real checkpoint batch-1 equals `Policy.infer` (1e-5); batched vs batch-1 ≤ 0.008 env units.
- Adaptive k (exp_16 groups, "Results (2026-11-30)" Reading): mean chosen step 3.4-3.8 on every task (4.5 on #14); no specialization by task.
- Compute: exp_12 ~120k env steps/h per run, 1M in 8-9 h (exp_12 Analysis), ≈245 GPU-h expected before launch (exp_12 Setup "Compute estimate"; no measured total in the note); exp_11 0.234 s per π0.5 call at mean batch 18 (H200), 179 env steps/s on LIBERO-90 (exp_11 "Throughput"); exp_17 runs 8 CPUs / 48 GB (measured ~27 GB RSS in E1; exp_17 "Unstated choices"); exp_18 tickets 1 h 20 per run, 70 GB peak RSS (exp_18 Progress Log 2026-12-02); exp_19 150-episode condition ~15 CPU-hours vs ~5 GPU-minutes (exp_19 "CPU feasibility").

---

## 6. Figures and videos
- `presentation-assets-2026-12-09/2_rl/charles_pi05_dsrl_final.png` - DSRL on π0.5, 4 LIBERO tasks, 3 seeds: k0 / k3 / adaptive tie at 92-99 % (Tables 1.1, 1.3-1.5; Charles report index.html caption "Seeds b").
- `presentation-assets-2026-12-09/3_guidance/michael_pi05_libero_tradeoff.png` - LIBERO-10 redirect lift vs instruction kept, by step and strength (Table 2.3).
- `presentation-assets-2026-12-09/1_control/michael_commitment.png` - π0.5 object / spatial flip rates (flat, 4.5-13 %) next to the D3IL Avoid commitment curves (Tables 5.9, 5.10).
- `presentation-assets-2026-12-09/appendix/michael_exp17_curves.png` - top two rows: DSRL learning curves by step on LIBERO-PRO x0.3 tasks 0, 1, 2, 5, 6, 9 (1-3 seeds per curve; Section 1.5). The bottom row shows other policies.
- `presentation-assets-2026-12-09/videos/pi05_libero10_t5_i2.mp4`, `pi05_libero10_t2_i0.mp4`, `pi05_libero10_t0_i6.mp4`, `pi05_libero10_t9_i1.mp4` - LIBERO-10 redirect episodes: no steering vs guidance at flow step 0 vs at the last flow step (k9). No experiment note describes these videos; the aggregate redirect rates are in Tables 2.1-2.3.

---

## Did not hold (for the Did-not-hold tab)

- **exp_19 single-step guidance gains on x0.3 inits 0-24.** k1:130000 +10.0, k4:18000 +10.0, k2:71000 +8.0, k7:2200 +6.7, k5:8700 +5.3 pp (paired vs base 39.3 %). On held-out inits 25-49: 0.0, −0.7, −3.3, 0.0, −2.0 pp. exp_19: "early / mid single steps: regress to base" / "does not replicate"; `IN_FLIGHT_2026-12-03.md` ("Done"): "early and middle steps do not replicate". Source: `exp_19_guidance_2026-12-03.md` Progress Log "[2026-12-03 night] Held-out confirmation", `IN_FLIGHT_2026-12-03.md`.
- **exp_19 interim "place HURTS on y0.3".** Base 31 %, reach all:180 62 %, place all:180 31 %. Corrected: "came from the first tasks only (task-major order); on all 10 tasks y0.3/place is +.05..+.07". Source: `exp_19` Progress Log "[2026-12-03 evening] Grid interim" and "[2026-12-03 22:40] Grid 99%".
- **exp_19 interim grid (29 %).** "best late single step at +3-7 % vs +33-55 % sampler time"; "gated / hover / reach give +.15..+.36 on swap and y0.3". Superseded by the 99 % grid (+4 % vs +52 %; swap +10 to +24, y0.3 +5 to +26 pp). Source: `exp_19` Progress Log "Grid interim" and "Grid 99%".
- **exp_19 uncalibrated old-grid rows and λ = 4 rows.** λ 256 / 64 / 16 rows near base (e.g. all:256 46.7 %, λ64 k7 38.0 %); "lambda 4 is a no-op". Superseded by the calibrated grid (action change below 0.01 except late steps). Source: `exp_19` Progress Log "[2026-12-03 12:15]", "[2026-12-03 ~14:30]", "[2026-12-03 ~15:00]".
- **exp_21 redirect v1 (jobs 66004667 / 66004673).** INVALID targets: drew redirect targets from `<obj>_to_robot0_eef` relative vectors; "do not pool with v2". Source: `exp_21_redirect_select_2026-12-03.md` "Jobs".
- **exp_18 seed-0 ticket reading "k3 / k6 tickets beat k0 on search tasks".** Seed 0: shared ticket search 34.7 (−3) / 44.7 (+7) / 43.3 (+6) / 38.0 (0) % at k0 / k3 / k6 / k9; top-3 mean +1 / +9 / +11 / +5 pp ("~2 sigma"). "The seed-0 search-task advantage of k3/k6 over k0 did NOT replicate (seeds 1, 2: k0 tickets +.08 to +.13)." Source: `exp_18_tickets_2026-12-02.md` "Results" and "Replication".
- **exp_15 seed-0 reading "the window step learns ~2× faster" on LIBERO-90 #14 and #77.** Seed 0: #14 k6 84 % [first ≥ 90 at 150k] vs k0 74 % [350k]; #77 k6 99 % [50k] vs k0 96 % [100k]. "seed 1 did not replicate it"; two-seed means tie (76 vs 76 %, 94 vs 93 %). Source: `exp_15_window_rule_2026-11-24.md` "Results" §4.
- **exp_16 size of the similar-task interference at k0.** Seed 0 mean transfer −31 pp (#79 97 → 37 %). "Interference at k0 replicates in direction but not size (gap to k6: .32 seed 0, .06 seed 1)". Source: `exp_16_multitask_windows_2026-11-30.md` "Results (2026-11-30, seed 0)" and "Results, round 2 (2026-12-01)".
- **exp_17 interim P1 seed-0 readings on x0.3.** "k0 learns as fast or faster than k3/k6/k9"; task 2 seed 0 k6 40 %. Superseded by P1 complete: "Every task is a tie across k within seed noise" (task 2 k6 57 %). Source: `exp_17_libero_pro_2026-12-01.md` Progress Log "[2026-12-01 22:20] Interim" and "[2026-12-02] P1 complete".
- **exp_24 inits-0-9 reading "k2 lifts as much as k9 at large λ".** Inits 0-9: k2 +36 vs k9 +30 pp. Preregistered part 1 (k2 within ±8 pp of k9) FAILED on inits 10-29: k2 +22 / +26 vs k9 +33 / +38 pp. Source: `exp_24_iterated_select_2026-12-06.md` "Results, 2026-12-07 early morning" ("π0.5 libero_10 replicate" & "π0.5 k2 replicate").
- **exp_11 20-episode LIBERO-90 base numbers.** e.g. #14 35, #28 35, #77 30, #59 5, #82 25 % (qf5). exp_16: "exp11's 20-episode numbers were optimistic" (50-eps screens 26, 52, 24, 32, 70 %); kept in Table 5.2 as a separate evaluation. Source: `exp_11_pi05_port_2026-11-09.md` "Results", `exp_16` Progress Log "[2026-11-30] Partial 50-episode screen" & "Screen complete".
- **Failed measurements (no numbers).** exp_24 flip probe on libero_goal FAILED (the target is a region, `wooden_cabinet_1_middle_region`; no fallback); exp_17 shift screens x0.2 / x0.4 / y0.2 / y0.4 died with their host job (only y0.5 finished; numbers not given). Source: `exp_24` "Flip-rate probe results", `exp_17` Progress Log "[2026-12-01 22:20]".
- **Failed runs, re-run with no data lost.** exp_12: 8 jobs failed within 3 min (wandb 0.31), 2 runs crashed with LIBERO SIGABRT (`exp_12` Progress Log 2026-11-09 18:30 & Analysis); exp_17: P2 pack OOM-killed (rerun at 120 GB; `exp_17` Progress Log 2026-12-01 22:20), P2 k6 seed 1 crashed 3× (EGL) and the retry loop exited 0 hiding it (fixed, resumed as 65747774; `exp_18` Progress Log 2026-12-02, last entry); exp_19 grid EGL worker aborts (y03-gated l2, swap-place l2; x0.5/xy resumed as 66001393; `exp_19` Progress Log "Grid interim" & "Grid 99%"); exp_15 multi-task adaptive arm preempted on requeue (resubmitted as 64866162; `exp_16` Progress Log 2026-11-30).
