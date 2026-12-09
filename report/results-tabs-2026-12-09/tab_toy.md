# Toy diffusion policy on the 2D point-mass task (exp14 Stage 0 gate)

Among the experiment notes (exp_0-exp_29, STEERING-RESULTS-2026-12-06.md, IN_FLIGHT_2026-12-03.md), only exp_14 has a toy
task (grep "toy", 2026-12-09): the 2D point-mass toy that gated exp14's critical-window measurement (D3IL Avoid has its own tab). Nothing was steered on the toy: it is a
known-answer control showing that the window estimator finds a real decision window and does not invent one.

**Model card**

Source: exp_14_critical_windows_2026-11-10.md, status line, Setup "Stages" (Stage 0) and "Estimators", Progress Log 2026-11-10 21:46, Design change 4.

| Field | Value |
|---|---|
| Base model and checkpoint | Toy diffusion policy trained for exp14 Stage 0 ("same trained toy model" for every gate and power run; exp_14 gives no checkpoint path; Stage 0 outputs in results/exp14/stage0/). Trained 30k steps in 35 s, loss 0.046 (exp_14 21:46 entry) |
| Architecture | Same dppo `DiffusionModel` class as the transport policy; 100 DDPM steps, cosine schedule |
| Inputs | Observation = 2D position |
| Action dim and chunk | Chunk of 8 x 2 velocities |
| K | DDIM K = 20 for sampling; regenerations use DDPM ancestral sampling (same pipeline code as transport) |
| Task | Point mass from start (−1, 0) to goal (1, 0) around an obstacle disc at the origin (radius 0.5). Demos go above or below (50 / 50) via waypoints (0, ±0.8) |
| Success definition and horizon | None. No rollouts were scored; the measured quantity is when the route choice (above / below) is decided during denoising |
| Base success | Not measured |
| Who ran | Charles (exp_14, 2026-11-10; the note names no person; reviewer "Fable") |
| Status | Gate accepted by the user (exp_14 Design change 4) on 9-seed evidence |

**What is measured.** At a state, P clean actions are noised to level k and regenerated M = 16 times. The resolved
fraction R(k) is the intraclass correlation of a feature across regenerations (0 = undecided, 1 = decided). The width of
the R curve (in log-SNR units) is compared with a Gaussian null: a Gaussian fitted to 256 policy actions at the same state,
run through the identical sampler. A real decision gives a curve narrower than the null (exp_14 Setup "Estimators": "Resolved fraction" and "Gaussian null"; "Expected results").

**Preregistered gate (pass = all three).** (a) At the start state the cluster label's (route's) width is below the
null's, with non-overlapping 95 % intervals. (b) Its midpoint is within 1.0 log-SNR unit of −ln λ_max (λ_max = top
eigenvalue of the action covariance; the speciation time of Biroli et al.). (c) At a state past the obstacle, the PC1
curve matches its null (intervals overlap). (exp_14 Setup "Stages", Stage 0; Design change 3 dropped the two-rise clause of (c).)

## Headline results

- **The estimator finds the known route window.** At the accepted gate run (seed 7) the route label's width is 3.41
  [2.75, 3.98] against 6.46 [4.91, 7.95] for the Gaussian null (Table 5.1).
- **The window sits at the speciation time.** Midpoint −0.88 vs −ln λ_max = −1.15 (seed 7); −0.97 to −1.28 vs ≈ −1.16
  over seeds 9-16 (Tables 5.1, 5.2).
- **No false windows.** Past the obstacle the policy matches the null, and the null-vs-null check never fires, in every
  run of the final procedure (Table 5.2).
- **Power needs 64 noisy points per level.** Criterion (a) passes in 2 / 5 runs at P = 16 and 4 / 4 at P = 64; 8 / 9 with
  the final procedure (power ≈ 0.9) (Table 5.2).
- **The two-rise test gives false positives** (ΔBIC 14.9 at the start state with P = 16; 17.2 on PC2 at seed 7), so the
  user dropped it from the window rule (Design change 3) (Table 5.1).

## 1. RL on the noise (DSRL)
Not run on this task (the toy only gates the exp14 measurement).

## 2. Guidance (gradient)
Not run on this task.

## 3. Best-of-N (select)
Not run on this task.

## 4. Hybrids and controls
Not run on this task.

## 5. Diagnostics

**Table 5.1 - Stage 0 gate runs, one row per measurement seed**
Source: exp_14 Progress Log 2026-11-10 21:46, 22:29, 22:55, 23:25 and 23:35 entries (exp_14_critical_windows_2026-11-10.md). Same trained toy model; P noisy points x M = 16
regenerations per level; widths in log-SNR units with 95 % bootstrap intervals; midpoints in log-SNR. One measurement seed
per row. Bold = the gate run the user accepted.

| Run (job) | Design | (a) Route width, policy [95 % CI] | (a) Route width, null [95 % CI] | (b) Midpoint vs −ln λ_max | (c) Past-obstacle PC1 width, policy vs null | Outcome |
|---|---|---|---|---|---|---|
| Seed 1 (59624808) | P = 16, as preregistered | 3.06 [2.44, 3.39] | 5.52 [3.09, 8.10] | −1.51 vs −1.16 (pass) | 4.64 [3.11, 5.95] vs 5.48 [3.65, 5.99] (pass) | **FAIL (a)**: intervals overlap; two-rise false positive on the route label (ΔBIC 14.9) |
| Seed 6 (59634280) | P = 64, exact-posterior null | 3.88 [3.20, 4.25] | 6.86 [4.85, 8.57] | −1.23 vs −1.14 (pass) | 4.56 [4.07, 5.12] vs 4.75 [3.93, 5.10] (pass) | Pass, then **superseded** (biased null) |
| **Seed 7 (59641582)** | **P = 64, null through the identical sampler** | **3.41 [2.75, 3.98]** | **6.46 [4.91, 7.95]** | **−0.88 vs −1.15 (pass)** | **4.42 [3.91, 4.78] vs 4.13 [3.63, 4.70] (pass)** | **PASS**; null-vs-null "narrower": none; PC2 two-rise false positive (ΔBIC 17.2, null 5.1) |
| Seed 8 (59650757) | Final procedure (Design changes 1-3) | 4.42 [3.29, 5.05] | 7.10 [4.58, 8.52] | −1.34 vs −1.19 (pass) | 4.12 [3.85, 4.67] vs 4.16 [3.77, 4.68] (pass) | **FAIL (a)**: intervals overlap by 0.47 |
| Seeds 9-16 (59651324) | Final procedure, diagnostic | 2.88-3.77 | 4.98-6.43 | −0.97 to −1.28 vs ≈ −1.16 | all pass | 8 / 8 pass (a), (b), (c) and null-vs-null |

How to read: the policy's route width is below the null's in every row (3.41 vs 6.46 at the accepted gate); the
failures are interval overlaps, not reversed point estimates (a reversed point estimate occurs only in the P = 16 power
diagnostic, seed 2, Table 5.3).

**Table 5.2 - Power of the gate: pass counts by design**
Source: exp_14 Progress Log 22:30 (power diagnostic, job 59625978, seeds 2-5; seed 1 = the 21:46 run), 23:25 (seed 8) and 23:35
(seeds 9-16, job 59651324); final-row 8 / 9 and 9 / 9 counts as stated in Design change 4. Same trained toy model; one row per design. Bold = the design adopted.

| Design | Runs | (a) route narrower than null | (b) midpoint within 1 of −ln λ_max | (c) past obstacle matches null | Two-rise false positive at start | Null-vs-null "narrower" |
|---|---|---|---|---|---|---|
| P = 16 (preregistered) | 5 (seeds 1-5) | 2 / 5 | 5 / 5 | 5 / 5 | 2 / 5 | 0 / 5 |
| P = 64 | 4 (seeds 2-5) | 4 / 4 | 4 / 4 | 4 / 4 | 0 / 4 | 0 / 4 |
| **P = 64, final procedure** | **9 (seeds 8-16)** | **8 / 9** | **9 / 9** | **9 / 9** | descriptive only (fires on 5 / 90 policy curves, 0 / 90 null curves, seeds 9-16) | **0 / 9** |

How to read: with 16 points the null's interval is too wide (±2.5 vs ±1 at P = 64), so (a) fails by power, not by
error. The final procedure detects the window in 8 of 9 runs.

**Table 5.3 - Route-label width per measurement seed (power diagnostic)**
Source: exp_14 Progress Log 22:30. Width in log-SNR units, policy / null. One cell per seed; no bold (no comparison
across cells).

| Design | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|
| P = 16 | 3.06 / 5.52 | 4.06 / 3.72 | 2.14 / 5.45 | 3.45 / 6.01 | 3.80 / 8.69 |
| P = 64 | - | 3.19 / 6.13 | 3.43 / 6.48 | 3.79 / 6.77 | 3.20 / 6.46 |

How to read: at P = 64 the policy is 3.2-3.8 against a null of 6.1-6.8 in every seed; at P = 16 one seed even reverses
(4.06 vs 3.72).

**Estimator checks (no table; exp_14 21:40, job 59624768; sampler-sanity numbers from the 21:46, 22:29 and 22:55
entries; R(t = 99) ≤ 0.03 from the 22:30 entry).** The null procedure recovers the closed-form R (max error ≤
0.026 for λ = 0.01-2). The open fraction under the exact ODE map equals 1 − R (≤ 0.036). The closed-form null width is
4.39. Sampler sanity: regeneration from t = 99 gives \|R\| ≤ 0.016 (seed 7) and ≤ 0.017 (seed 6); energy tests against
fresh samples p = 0.31 / 0.82 / 0.35 (seed 7), 0.32 / 0.72 / 0.64 (seed 6), 0.375 / 0.112 (seed 1). R(t = 99) ≤ 0.03 in
every P = 64 run.

**Design consequences recorded in exp_14.** Stage 2a uses P = 64 for the toy (Design change 1) and P = 128 on transport
(Design change 4). The null runs through the identical sampler (Design change 2). Rule 1 is the width test only; two-rise
is reported as a descriptive (Design change 3).

## 6. Figures and videos
- Not in `report/presentation-assets-2026-12-09/` (its index has no toy file). `charles_window_width_vs_null.png` there
  is transport, not the toy.
- Original gate figure (seed-7 run, "replaced" at 22:55): `report/assets/figs/exp14_stage0_control.png` in this repo, and
  the same file in `/n/home12/mgjacob/CS2243Project-charles/report/assets/figs/` (grep finds no reference in
  CS2243Project-charles/report/index.html or report/windows/index.html, 2026-12-09).
- exp_14 (2026-11-12 14:20) records an animated toy figure `report/assets/anim/exp14_toy_window.{mp4,webm}` and an explainer
  video `report/assets/video/critical_windows_explainer.mp4`. Neither directory exists under `adsrl_window/report/assets/`
  or in Charles's repo (checked 2026-12-09); location unknown.

---

## Did not hold (for the Did-not-hold tab)

- **Stage 0 as preregistered (P = 16, seed 1).** Route width 3.06 [2.44, 3.39] vs null 5.52 [3.09, 8.10]: "the null's
  16-point bootstrap interval overlaps the policy's, so (a) fails." The preregistered expectation was "Stage 0 passes".
  Replaced by the P = 64 design (Design change 1). Source: exp_14 21:46.
- **Gate seed 6 pass.** Width 3.88 vs null 6.86, passed, but "used the biased exact-posterior null" and is superseded by
  seed 7. Source: exp_14 22:29 and Design change 2.
- **Gate seed 8 (final procedure).** Width 4.42 [3.29, 5.05] vs 7.10 [4.58, 8.52]: "the intervals overlap by 0.47", (a)
  fails. Not replaced; counted in the 8 / 9 pass rate the user accepted. Source: exp_14 23:25.
- **Two-rise branch of the window rule.** Fired falsely at the start state (ΔBIC 14.9, P = 16) and on PC2 past the
  obstacle (ΔBIC 17.2, seed 7): "it would create spurious windows on transport". Dropped by the user (Design change 3).
  Source: exp_14 22:55 and Design change 3.
- **Top-of-chain check at P = 16.** Failed twice in the power diagnostic (one energy-test p = 0.004 among 18 tests; one
  \|R(t=99)\| = 0.056 vs the 0.05 threshold); the note calls both "threshold artefacts". It does not gate. Source: exp_14
  22:30.
- **Charles's windows report: "In log-SNR units, the policy's width is 3.1 against 5.5 for the control. The method passed
  this check in 8 of 9 repeats"** (CS2243Project-charles/report/windows/index.html, "Toy check" figure caption). 3.1 / 5.5
  match the seed-1 P = 16 run (3.06 / 5.52, exp_14 21:46), which failed (a), although the same caption describes "64
  chunks × 16 redraws per step"; the accepted gate (seed 7, exp_14 22:55) is 3.41 vs 6.46, and the 8 / 9 rate is the final
  procedure's (Design change 4). Which run the caption's 3.1 / 5.5 came from is not stated in either source.
