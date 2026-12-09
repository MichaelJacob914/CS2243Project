# DPPO Furniture-Bench diffusion MLP on FurnitureBench (one_leg_low, lamp_low, round_table_low)

**Model card**

Source: exp_6_furniture_2026-11-06.md, status line, "Decisions (user, 2026-11-06)", "Setup (Phase 0, as implemented)", "Sweep setup", Results "Phase 0: base policy", Progress Log 2026-11-06 13:00 and 2026-11-07 11:00.

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO pretrained diffusion MLP, Furniture-Bench low-dim, ta8 / td100: `<furn>_low_dim_pre_diffusion_mlp_ta8_td100/<date>/checkpoint/state_8000.pt` (one_leg 2024-07-22_20-01-16, lamp 2024-07-23_01-28-20, round_table 2024-07-23_01-28-26); normalization `dsrl/dppo/log/furniture/<task>/normalization.pth` |
| Architecture | DPPO furniture network: 7 x 1024 MLP, cond_mlp [512, 64], layernorm (`cfg/adsrl/*_low.yaml`); trained with 100 DDPM steps |
| Inputs | State observation: one_leg 58-dim; lamp and round_table 44-dim (16 robot + 4 parts x 7) |
| Action dim and chunk | 10-dim action, chunk of 8 (act_steps 8) |
| K | DDIM K = 10 chosen for the sweep and the stabilization pilot (within ~5 pts of K = 100 on all three tasks). The first learning checks (LC1-LC4) used K = 20. Noise scale per step at K = 10: 0.99, 0.96, 0.90, 0.82, 0.72, 0.61, 0.48, 0.33, 0.18, 0.025 (k = 1 nearly duplicates k0; k = 9 is almost a no-op) |
| Task | Three high-precision assembly tasks in IsaacGym, low randomness. one_leg has one part pair; lamp and round_table have two |
| Success definition and horizon | Success = all part pairs assembled (env flag, sticky); success does not end the episode. one_leg 700 steps (88 chunks); lamp and round_table 1000 steps (125 chunks). Reward: one_leg sparse; lamp and round_table partial credit per pair (decided for the sweep) |
| Base success (det DDIM, x_T ~ N(0, I), 1024 episodes) | one_leg 40.5 % (K = 10), 42.1 / 41.8 % (K = 20, 2 seeds), 41.4 % (K = 100). lamp 2.5 % (K = 10), 4.0 / 3.6 % (K = 20). round_table 5.0 % (K = 10), 5.0 % (K = 20). Full table per task in sections A5, B5, C5 |
| Eval protocol | Deterministic eval on the shared sim, 1024 episodes per eval (one per env); stochastic success from training episodes |
| Who ran | Charles (exp_6, 2026-11-06 .. 11-07; the note says "Phase 0 delegated to a subagent"). One seed per condition (user decision) |
| Status | **Paused. Sweep cancelled by the user 2026-11-07 11:00 (switched to π0 / LIBERO).** |

## Headline results

- **No step comparison exists on FurnitureBench.** The 19-run sweep (fixed k ∈ {0, 2, 4, 7} of K = 10, adaptive k,
  uniform-random k, residual) was launched 2026-11-07 10:30 and cancelled 30 min later with no results (Table 0.1).
- **k0 DSRL at default settings did not beat the base policy on one_leg (prelim.).** No learning check ended above base (exp_6 19:30 entry: "neither LC3 nor LC4 ends above base (0.41–0.45 at this K=20)"; measured
  K = 20 base 42.1 / 41.8 %); LC2 collapsed to 0.0 %; LC4's trust region peaked at 60 % at 15.1M env steps and fell back
  to 42 % (Table A1.1).
- **One stabilized k0 run learns (prelim., 1 seed).** `stab_ags8_buf8M` reached 72 % det at 44M env steps against a
  K = 10 base of 40.5 % (+31.5 pp, derived). Its seed-2 replicate was at 41 % when last logged (Table A1.2).
- **lamp and round_table start near zero.** Base success is 2.5-5.0 % at every K, "real for these checkpoints, not a
  DDIM artifact" (DPPO's own DDPM-100 sampler: lamp 4.3 %) (Tables B5.1, C5.1).
- **Hardware limits.** lamp and round_table crash on H100 (PhysX GJK/EPA kernel) at any batch size and run only on A100;
  MPS crashes IsaacGym, so one run per GPU (exp_6 Analysis, "Hopper bug" and "No GPU packing").

## What was cancelled or never finished

**Table 0.1 - The planned sweep (cancelled before any result)**
Source: exp_6 "Sweep setup" and Progress Log 2026-11-07 10:30 / 11:00. 1 seed per run; budgets one_leg 150M env steps,
lamp / round_table 125M; n_envs 1024, utd 64, K = 10. No bold: nothing was measured.

| Task | Conditions launched (jobs) | Status |
|---|---|---|
| one_leg_low (H100) | fixed k0 / k2 / k4 / k7, adaptive ρ = 0.5, uniform-random k (both on the grid [0, 2, 3, 4, 5, 6, 7, 8]), residual SAC β = 0.05 (58697182 .. 58697197) | Cancelled by user 11:00, no results |
| lamp_low (A100) | fixed k0 / k2 / k4 / k7, adaptive, uniform-random k (58697200 .. 58697231) | Cancelled; fixed k0 (58697200) had already "ended after 4 min with exit 0 (not investigated)" |
| round_table_low (A100) | fixed k0 / k2 / k4 / k7, adaptive, uniform-random k (58697232 .. 58697243) | Cancelled before starting (afterany on the one_leg jobs) |

- The original plan (36 runs: 8-point fixed-k grid, adaptive, random k, residual β = 0.3, constant-noise CEM per task) was
  reduced to 19 runs by the user before launch; CEM was dropped (exp_6 "Setup (planned)" and "Sweep setup").
- Never finished: the seed-2 replicate of the stabilized k0 run and four other stabilization variants (still running at
  the last log entry, no final number; exp_6 2026-11-07 00:40 entry); the adaptive / random-k / residual comparison on every task.
- The note keeps the stabilized config and launcher "for a later restart"; runs would resume from checkpoints (exp_6 11:00 entry).

---

## A. one_leg_low

### A1. RL on the noise (DSRL)

**Table A1.1 - k0 DSRL learning checks at K = 20 (prelim.; none ended above base)**
Source: exp_6 Results "Phase 0: learning checks" and Progress Log 2026-11-06 14:38-19:30. Fixed k0, n_envs 1024, K = 20,
1 seed; det eval 1024 episodes per point; env steps in brackets. Base at K = 20: 42.1 / 41.8 %. Bold = highest last det
eval.

| Run (job) | utd / batch | Updates reached | Train success, stoch (%) | Det success curve (%) | Last det success (%) | Outcome |
|---|---|---|---|---|---|---|
| LC1 (58358241) | 8 / 256 | 12k | 46 → 21 | 44.4 → 45.8 (4.3M) → 33.1 (7.9M) → 10.8 (11.5M); \|a − a_base\| 0.49 → 1.21 | 10.8 | Cancelled (degrading) |
| LC2 (58371275) | 32 / 1024 | 20k | 47 → 0.5 | 43.9 → 0.0 (4.3M); \|a − a_base\| 1.31 | 0.0 | Cancelled: "collapsed fully" |
| LC3 (58377125) | 64 / 256 | 225k | 46 → 19 → 40-46 | 44.8 → 27 / 34 / 42 / 29 / 24 / 37 / 44 / 44 over 30M | **44** (26M) | Cancelled at 3 h 57 min: "never above base" |
| LC4 (58382134) | 64 / 256 + noise trust region 0.3 | 230k | 46 → 16 → 55 (16M) → 44 | 41.7 → 36 (4.3M) → 54 (7.9M) → 54 → 60 (15.1M) → 48 → 42 → 37 (26M) → 42 (29.6M) | 42 (29.6M) | Finished per the 19:30 entry ("LC4 ... finished"); the 19:35 entry says "cancelled ~35 min early" (entries disagree) |

How to read: no default setting ends above base. The note's verdict: "The trust region removes the early collapse and
gives a transient gain (+15 pts at 15M) that is not held."

**Table A1.2 - k0 stabilization pilot at K = 10 (prelim.; runs that reached their limit or were running at the last log)**
Source: exp_6 Progress Log 2026-11-06 19:50 .. 2026-11-07 00:40. Fixed k0, K = 10, n_envs 1024, utd 64, noise critic 32,
batch 256 unless the variant says otherwise; det eval 1024 episodes every 5 episodes; 1 seed (plus one seed replicate).
Gain is against the K = 10 base 40.5 % (derived; the note quotes the base as "0.42–0.45" (00:40 entry) and "0.40–0.44" (21:20 entry)). Bold = best last det eval.
Cancelled and crashed variants are listed under "Did not hold" at the end.

| Run (job) | Variant | Det success curve (%) | Last det success (%) | Gain (pp, derived) | Status at last log |
|---|---|---|---|---|---|
| stab_ags8_buf8M (58465133) | actor updated 8x per 64 critic steps, 8M buffer | 42 → 19 → 55 → 43 → 58 → 51 → 53 → 58 → 60 → 56 → 63 → 57 → 72 | **72** (44M env steps, 349k updates; train success 70) | **+31.5** | Adopted into the sweep configs ("learns") |
| stab_ags8_buf8M_s2 (58529901) | seed replicate of the above | 43 → 19 → 40 → 41 | 41 | +0.5 | Running ("tracking s1") |
| stab_ws0.5 (58465108) | noise bound w_scale 0.5 | 44 → 37 → 50 → 47 → 49 → 53 (18.7M) | 53 | +12.5 | "plateaus at 0.44-0.53"; \|a − a_base\| ≈ 0.5 |
| stab_ws0.5_ags8_buf8M (58492373) | both of the above | 45 → 38, then 42-55 | 59 (29.6M) | +18.5 | Running |
| stab_ws0.5_b1024_u256 (58509866) | ws 0.5, batch 1024, utd 256 | 44 → 49 → 56 (7.9M) | 56 | +15.5 | Running |
| stab_ws0.5_b1024_u128 (58509863) | ws 0.5, batch 1024, utd 128 | 43 → 48 → 47 → 53 (00:40 entry, 7.9-11.5M) | 53 | +12.5 | Running |
| stab_ws0.5_b2048_u256 (58509865) | ws 0.5, batch 2048, utd 256 | 42 → 46 | 46 | +5.5 | Running |

How to read: only the 8x-actor / 8M-buffer run clearly rises (72 % at 44M, last 9 evals above base). Every run shows the
early dip (to 19 % in both seeds of that run); large batches show no early dip. One seed; the replicate is unfinished.

- Adaptive k at n = 2048 (pilot `f6_pbig2048`, 58365079): det 43.3 % at 5.8M env steps, "no stall" (exp_6 Progress Log 15:30; prelim.; no later
  number).

### A2. Guidance (gradient)
Not run on this task (sweep cancelled before any steering beyond k0 DSRL).

### A3. Best-of-N (select)
Not run on this task.

### A4. Hybrids and controls

**Table A4.1 - Residual SAC smoke on one_leg (prelim.)**
Source: exp_6 Progress Log 2026-11-06 14:08. Residual SAC on actions, β = 0.3, 64 envs, det eval; 1 seed. The 14:08 entry does not restate K; its base (44 %) is the 13:30 GPU smoke at K = 20 (±12 from that entry). Bold =
base (the residual never matches it).

| Condition | Det success (%) | \|a − a_base\| |
|---|---|---|
| Base policy (GPU smoke, 64 envs) | **44** (±12) | 0 |
| Residual β = 0.3, untrained actor | 0.0 | 0.92 |
| Residual β = 0.3, after 3 training episodes | 20 | - |

How to read: the note says "β=0.3 is far too large here"; β = 0.05 was chosen for the sweep and never run past a smoke.

- Constant-noise CEM: the furniture smoke (58486394) passed "search + final eval + skip-if-finished"; no success number (exp_6 21:20 entry).
  CEM was dropped from the reduced sweep (19:35 entry).

### A5. Diagnostics

**Table A5.1 - one_leg base success vs sampler (no steering)**
Source: exp_6 Results "Phase 0: base policy" and Progress Log 13:30-15:05. H100, w = x_T ~ N(0, I), deterministic DDIM,
1024 episodes per cell (64 for the smoke); ±1.96 SE in brackets. Bold = the K used for the sweep.

| Sampler | Success (%) |
|---|---|
| DDIM K = 100 | 41.4 (±3) |
| DDIM K = 20 | 42.1 / 41.8 (2 seeds) |
| **DDIM K = 10** | **40.5** |
| DDPM-100 (DPPO's own sampler) | 40.8 |
| DDIM K = 20, GPU smoke (64 envs) | 44 (±12) |

How to read: K = 10 is 0.9 pp below K = 100, inside the "within ~5 pts" rule.

- Collapse diagnostic: the failing runs drive the action away from the base: \|a − a_base\| 0.49 → 1.21 (LC1), 1.31 at
  collapse (LC2), 1.01 (cancelled `stab_b1024_u128_ags16_buf8M`), against ≈ 0.5 for the bounded ws 0.5 run (exp_6 Progress Log 15:00, 15:12, 21:20, 00:40). The note's
  reading: "the actor drives the noise to the box edges before the critic is fit" (exp_6 Analysis, "Early collapse of k0 DSRL").

### A6. Figures and videos
None. The presentation asset index (`report/presentation-assets-2026-12-09/00_INDEX.md`) has no FurnitureBench figure or
video.

---

## B. lamp_low

### B1. RL on the noise (DSRL)
No result. Fixed k0 (58697200) "ended after 4 min with exit 0 (not investigated)" before the sweep was cancelled (exp_6 11:00 entry). The
pre-sweep smoke 58450888 (A100: adaptive, uniform-random k, residual β = 0.05, kill and resume) "ran end to end"; it
reports no success numbers (exp_6 21:20 and 19:30 entries).

### B2. Guidance (gradient)
Not run on this task.

### B3. Best-of-N (select)
Not run on this task.

### B4. Hybrids and controls
Not run on this task (residual and CEM only smoke-tested, no numbers).

### B5. Diagnostics

**Table B5.1 - lamp base success vs sampler (no steering)**
Source: exp_6 Results "Phase 0: base policy". A100, deterministic DDIM from x_T ~ N(0, I), 1024 episodes per cell;
±1.96 SE in brackets. Bold = the K used for the sweep.

| Sampler | Success (%) |
|---|---|
| DDIM K = 100 | 3.3 (±1.1) |
| DDIM K = 20 | 4.0 / 3.6 (2 runs) |
| **DDIM K = 10** | **2.5** (±1.0) |
| DDPM-100 (DPPO's own sampler) | 4.3 |

How to read: base success is 2.5-4.3 % under every sampler; the note: "Low lamp/round_table base success is real for these
checkpoints, not a DDIM artifact."

### B6. Figures and videos
None.

---

## C. round_table_low

### C1. RL on the noise (DSRL)
No result (all round_table sweep jobs cancelled before starting).

### C2. Guidance (gradient)
Not run on this task.

### C3. Best-of-N (select)
Not run on this task.

### C4. Hybrids and controls
Not run on this task.

### C5. Diagnostics

**Table C5.1 - round_table base success vs sampler (no steering)**
Source: exp_6 Results "Phase 0: base policy" and Progress Log 14:30. A100, deterministic DDIM from x_T ~ N(0, I), 1024
episodes per cell (256 for the probe); ±1.96 SE in brackets. Bold = the K used for the sweep.

| Sampler | Success (%) |
|---|---|
| DDIM K = 100 | 3.3 (±1.1) |
| DDIM K = 20 | 5.0 |
| **DDIM K = 10** | **5.0** (±1.3) |
| DDIM K = 20, A100 probe (256 envs) | 3.5 (±2) |

How to read: K = 10 is 1.7 pp above K = 100; base success is 3.3-5.0 %.

### C6. Figures and videos
None.

---

## Did not hold (for the Did-not-hold tab)

- **LC4 transient gain on one_leg.** Det 60 % at 15.1M env steps (+15 pts over base), back to 42 % at 29.6M. Note: "a
  transient gain (+15 pts at 15M) that is not held." Replaced by the 8x-actor stabilization (Table A1.2). Source: exp_6
  19:30 entry.
- **LC1 and LC2 (k0, utd 8 and utd 32).** LC1 det 44.4 → 10.8 %; LC2 det 43.9 → 0.0 % ("collapsed fully"). Both
  cancelled. Source: exp_6 Results, learning checks.
- **Cancelled stabilization variants (one_leg, K = 10).** `stab_n256` (58465131) 41 → 37 → 34 → 31 % after 107k updates,
  "falling, below base"; `stab_tr_lr1e-4` (58465110) 43 → 37 → 24 → 36 → 29 % after 129k updates, "below base, no trend";
  `stab_n256_tr_lr1e-4_ags16` (58465132) 40 → 16 → 18 → 34 → 37 → 30 % after 169k updates; `stab_ws0.25` (58502710) 43,
  43, 43 %, "the bound is too tight to change behaviour"; `stab_b1024_u128_ags16_buf8M` (58529906) 45 → 25 %, \|a −
  a_base\| 1.01, "same early collapse". Source: exp_6 Progress Log 21:20-00:40.
- **Crashed run `stab_ags4_buf8M` (58502712).** 43 → 28 → 41 → 38 → 55 → 58 → 57 %, then died after 2.4 h (23M env
  steps) with the PhysX `cudaMainGjkEpa` kernel failure on H100; "the process then exits 0, so the job looks COMPLETED".
  Source: exp_6 00:15 entry.
- **k0 at n = 2048 (pilot `f6_pbig2048`).** "printed one training episode then made no progress until its 40-min cut (no
  error)"; "not recommended until reproduced". Source: exp_6 15:10 entry and Next Steps.
- **lamp fixed k0 sweep run (58697200).** "ended after 4 min with exit 0 (not investigated; likely the setup/crash path)".
  Source: exp_6 11:00 entry.
- **The whole sweep.** 19 runs launched 2026-11-07 10:30, cancelled 11:00 by the user; no results on any task. Source:
  exp_6 status line and 11:00 entry.
- **Residual SAC β = 0.3.** Base 44 % → 0.0 % with the untrained residual actor; "β=0.3 is far too large here". Replaced by
  β = 0.05 (never run beyond a smoke). Source: exp_6 14:08 entry.
