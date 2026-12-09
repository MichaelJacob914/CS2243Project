# Results inventory, part C: exp15 - exp22 + STEERING-RESULTS-2026-12-06 + IN_FLIGHT-2026-12-03

## Summary (coverage and headline findings)
- Sources (all in `adsrl_window/`, read in full): `exp_15_window_rule_2026-11-24.md`, `exp_16_multitask_windows_2026-11-30.md`,
  `exp_17_libero_pro_2026-12-01.md`, `exp_18_tickets_2026-12-02.md`, `exp_19_guidance_2026-12-03.md`,
  `exp_20_robomimic_guidance_2026-12-03.md`, `exp_21_redirect_select_2026-12-03.md`, `exp_22_step_estimator_2026-12-04.md`,
  `STEERING-RESULTS-2026-12-06.md` (later summary of exp19-exp28; last entries dated 2026-12-07 evening), `IN_FLIGHT_2026-12-03.md`.
- STEERING-RESULTS also quotes numbers from exp23-exp28 (notes not in this part's scope). Those numbers are copied here with the tag
  "(via STEERING, expNN)"; the exp23-28 notes themselves were NOT read and should be cross-checked in their own inventory part.
- Models covered: D3IL Avoid DPPO m1/m2/m3; robomimic can, square, transport (td100, K=20), DPPO-zoo transport td20, lift (windows only);
  Diffusion Policy (Chi et al.) transformers tool_hang_ph / transport_mh / square_mh; pi0.5 on LIBERO-10, LIBERO-90, LIBERO-PRO
  (object x/y shifts, swap), unperturbed libero_object / libero_spatial; pi0 on LIBERO-10 (windows only); 42-56-policy DPPO zoo (windows).
- Not reported in these files (submitted, no numbers here): LIBERO-90 paper E1 sweep, recipe ablation (tiled / no a_base), round-3 groups
  and similarity-ladder pairs, exp20 transport/td20 grid results (only STEERING's one-line null), exp22 queued runs 66586319.
- Headline 1 (guidance, one late step ~ all steps): pi0.5 redirect at matched change .6: k9 .48 vs all .38 (paired +.10, se .046), k9 +3 %
  vs all +26 % sampler time (exp21); exp19 held-out: all:670 +.107 (.053), k9:470 +.067 (.045), early/mid single steps regress to ~0;
  exp19 grid: k9 vs all equal within noise in every cell at +4 % vs +52 % median sampler time. Avoid m1 g7: k7 +.83 vs all +.51.
- Headline 2 (branch-and-select): on Avoid m1 gap 5 (base .258) select at k2/k3 N=4 gives +.69 (.948/.943) with 5 % collisions vs 39 % base;
  best k moves later with N (m1 g5 N 2/4/8/32 -> k0/k2/k5/k6). On pi0.5 select never redirects (0/1200) and adds <= +.07.
- Headline 3 (DSRL step): pi0.5 windows equal the Gaussian null; k0..k6 tie (LIBERO-90 two-seed #14 k0 .76 vs k6 .76; LIBERO-PRO P1 all ties),
  past the window hurts (#14 k9 .45 vs k0 .74). DPPO td20: k8 mean .19 vs k0 .02 (5/5 seeds) and vs input-matched k0 .06; DP transport_mh
  gap k2-k0 shrinks +.12 -> +.02 once k0 also sees x_T.
- Headline 4 (multi-task / tickets): similar-task interference at k0 (S group transfer -.31, seed 0) is removed at the window step (+.01),
  but seed 1 gap is only .06; task one-hot removes it (.86 vs single .71). Constant k0 tickets hurt unseen tasks in all 3 ticket seeds
  (shared0 -.085/-.085/-.105); k3/k6/k9 near neutral.
- Headline 5 (step estimators): push-cal regret .018 (m1, 15 cells), .022 (29 cells, per-policy cal); two-probe rule regret .027/.036
  (held out) and .020 prospective; exp25 negative: select's best step does NOT predict DSRL's best step.

Conventions: numbers copied verbatim; "derived" marks anything I computed (none of the tables below contain derived numbers unless marked).
Status keys: FINAL / PRELIMINARY (interim, later superseded or still running at the time) / SUPERSEDED / RETRACTED-CORRECTED / FAILED / INVALID.

---

## 1. D3IL Avoid, DPPO pretrained diffusion MLP m1 (avoid_d56)
Policy description (exp21): "D3IL Avoid m1 (DPPO's `avoiding-m5` env + its pretrained diffusion MLP, DDIM K=8, chunk 4 of 2-d xy deltas)", CPU.
Note: exp21 heads this section "robomimic Avoid (fork)"; it is D3IL Avoid, not robomimic.

### 1.1 m1, environment task (DSRL reward; success = gap 5 + finish)
**Diagnostic (window rule, exp15 §1, preregistered 2026-11-24):** rule k* = 3 (K = 8). Gap (null midpoint - window midpoint) = 0.8 (exp17 re-plan).
Window rule per exp25 (via STEERING §6): m1: 3.

**RL on the noise (DSRL)**
| exp / section | arms | metric | result | status |
|---|---|---|---|---|
| exp15 §1, §2 | k0, k2-k4, k6, one seed | env steps to solve; cap | "k2–k4 solve it at 12k env steps, k0 at 28k, k6 capped at .8–.9" | FINAL (one seed) |
| exp15 §6 | adaptive k | vs best fixed k | "Adaptive k never beat the best fixed k (... here: Avoid ...)", costs "1.4–2× the wall time" | FINAL |
| exp17 gap study (2026-12-02) | k0 vs k3 (window), k6, seeds s1 (exp15) / s2 / s3 (e17-gap) | det success, last eval | k0 1.0 / 1.0 / 1.0; k3 1.0 / 1.0 / 1.0 (k6 .87-.91); "tie (saturated)" | FINAL |
| exp25 via STEERING §8 | 6 cells (m1/m2/m3 x 2 gaps), k0/2/4/6, 2 seeds, 48 CPU DSRL runs, envs avoiding-m{g} with collision-aware reward | step ranking at 8k env steps (stochastic evals, 100 eps) | "k0 ≈ k2 > k4 >> k6 at 8k env steps"; at 12k eval "10/12 k0 and 5/12 k2 runs drop below .2 success, against 0/12 for k4 and k6; most recover by 15k" (cause unexplained) | FINAL per STEERING (pooled over m1/m2/m3; per-policy numbers in exp25 note) |
| exp25 via STEERING §8 | reward swap (train DSRL on selection energy), one seed | early-step failure | "makes early steps fail only on m1 g6 ... suggestive, not a result" | PRELIMINARY |
- exp25 preregistered prediction / outcome: aligned select predicts k0-k1 on m3 g5, m3 g8, m2 g5; window rule k3/k4. Outcome: "Negative result.
  Training-free select does not predict DSRL's best step"; "The window rule's k3 / k4 is also slower than k0-k2". Caveat quoted: "no evals between
  1k and 4k env steps ... the deterministic eval at k0 is degenerate."

### 1.2 m1 policy-level diagnostics (energy-free)
- Base rollouts, gate (exp21, 32 eps): success .16, mode 5 = 5, mode 6 = 14, collisions 41 %.
- Base rollouts, job 66005760 (exp21, 400 eps): success .258 (mode 5 = 103, mode 6 = 142, collisions 39 %).
  Wave 2 restatement: "gap 5 103, gap 6 142, collided before level 3 155; gaps 7 / 8 never."
- Commitment curve (exp22 Results B, 2026-12-06; re-noise at k, no selection; P(level-3 gap differs from base), 400 eps):
  k0..k7 = .66 .62 .62 .56 .53 .42 .29 .12. STEERING §3: "P(gap differs) .66 → .12 from k0 to k7."
- exp22 estimator states: 891 active chunk starts from 64 unsteered episodes; cost "about 90 s on 1-2 CPUs per policy".
- Closed-loop push at the true best select k (exp22): "about 1.4-1.6e-3 (m1, gaps 5 and 6, every N)". D* (m1 g5 N=4 calibration) = 2.01e-3 open loop.

### 1.3 m1, target gap 5 (base target rate .26 / .258; base support .26)
Energy (exp21): lateral attractor toward gap-5 centre x* = 0.2625 while y < 0.26, no obstacle term ("attractor"). 400 paired episodes per condition,
"se of the paired difference ~.02-.035". Gain = change in target rate vs base.

**Best-of-N (branch-and-select), attractor energy, exp21 wave 1 (job 66005760) — FINAL**
| step k | select N=4 gain | select N=8 gain |
|---|---|---|
| 0 | +.33 | -.05 (79 % coll.) |
| 1 | +.66 | +.44 |
| 2 | +.69 (.948) | +.54 |
| 3 | +.69 (.943) | +.63 |
| 4 | +.66 | +.68 |
| 5 | +.53 | +.69 (.943) |
| 6 | +.33 | +.46 |
| 7 | +.10 | +.15 |
- Collisions under best select ~5 % vs 39 % base ("(.95 vs .26 base) ... FEWER collisions than base (5 % vs 39 %)").
- Gate (32 eps): b3:4 .94 success (6 % collisions).
- Overhead (CPU, batch 16, vs base call): select N=4 +8 %, N=8 +33 %.

**Best-of-N, N scan (exp21 wave 2 and wave 3, 400 eps) — FINAL**
- Wave 2: N=2 best k0 (+.52, falls to +.05 at k7); N=4 best k2-k3 (+.69); N=8 best k5 (+.69); N=16 best k5 (+.66, k0 -.19 with 93 % collisions).
  Sampler cost +30 % (N=2) to +300 % (N=16).
- Wave 3 restatement: "m1 gap 5 (base .26): N2 k0 +.52, N4 k2-3 +.69, N8 k5 +.69, N16 k5 +.66."
- exp22 truth table (target-gap rate, not env success), true best k / rate per N:
  | N | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 32 |
  |---|---|---|---|---|---|---|---|---|
  | true best | k0 .78 | k1 .91 | k2 .95 | k3 .94 | k5 .94 | k5 .93 | k5 .92 | k6 .88 |
  | push-cal prediction (cal cell = N4) | k0 .78 | k1 .91 | (cal) | k3 .94 | k4 .93 | k5 .93 | k5 .92 | k5 .84 |
  | fixed window k3 | .68 | .88 | .94 | .94 | .89 | .81 | .69 | .51 |
  exp22 text: "m1 gap 5 best k by N = 2/3/4/6/8/12/16/32: k0/k1/k2/k3/k5/k5/k5/k6 (rates .78-.95, base .26)"; "m1 gap 5 N=32 at k0: 99 % collisions."
- STEERING §2: "m1 g5: N 2 / 4 / 8 / 32 → k0 / k2 / k5 / k6"; N=16 attractor-only best "k5-6".
- Open-loop energy gain (exp22): N=8, k0: gap 5 .043 (vs gap 8 .047): "open-loop gain does not predict usefulness".

**Best-of-N, collision-aware energy (obstacle weight w = 100), exp22 Results B (2026-12-06, compiled by coordinator), gain / collision rate — FINAL**
| N | no obstacle term (exp21) | margin .04 | margin .01 | margin 0 |
|---|---|---|---|---|
| N4 best | k2 +.69 | k1 +.63 (.09) | k2 +.70 (.04) | k2-3 +.69 (.05) |
| N8 best | k5 +.69 | k2-3 +.71 (.03) | k4-5 +.69 (.05) | k5 +.69 (.06) |
| N8 at k0 | -.045 (.79) | +.36 (.38) | +.03 (.71) | -.04 (.78) |
- STEERING §2 aligned table: m1 g5 N=16 attractor-only k5-6 vs aligned k3-4 +.72. STEERING §3b margin sweep: best step "m1 g5 k5 → k3" as margin 0 → .04.
- STEERING §2: at margin .02 "m1 / m2 crash rarely and the best step is intermediate (k2-k4, +.62 to +.76)" (pooled m1/m2 statement).

**Guidance (gradient at step k), attractor energy, exp21 wave 1, gain at first-chunk action change .002 / .004 / .008 env units — FINAL**
| setting | .002 | .004 | .008 |
|---|---|---|---|
| k0 | +.20 | +.16 | -.06 |
| k1 | +.25 | +.18 | +.10 |
| k2 | +.25 | +.08 | +.13 |
| k3 | +.28 | +.03 | +.04 |
| k4 | +.24 | +.01 | -.13 |
| k5 | +.20 | -.18 | -.24 |
| k6 | -.01 | -.19 | -.26 |
| k7 | -.19 | -.21 | -.26 |
| k2-4 | +.03 | -.16 | -.21 |
| k6-7 | -.15 | -.20 | -.26 |
| all | -.09 | -.24 | -.26 |
- Overhead: gradient single step +33 % (k7) .. +115 % (k0), k2-4 +133 %, all +261 %.
- Gate (32 eps): gradient k3 at disp .003: .28 success, 72 % collisions.
- exp22 support table: best gradient gain +.28 (k3, collisions .44).
- Late steps / larger strength "drive the robot into obstacles (up to 100 % collisions)".

**Guidance with obstacle term (exp22 B)**: wide margin (.04): gap 5 best k6-7 +.49 (weakest lambda; no-obstacle best k3 +.28). Margins .01 / 0: gap 5 best
k3 +.36 / +.30. "Stronger lambda still crashes at every margin." FINAL.

**Compound methods (via STEERING §4, exp24)**: iterated select (2-3 stages, k1 < k2, n 2/4/8) "never beats the best one-step select at ≤ its cost" (m1 g5 and
g6 pooled statement); select-then-k7-gradient hybrid "crashes where k7 alone crashes (m1 g5, m2 g5)".

### 1.4 m1, target gap 6 (base target rate .355; base support .355)
**Best-of-N, attractor energy (exp21 wave 3) — FINAL**: N2 k1 +.37, N3 k1 +.43, N4 k2 +.46, N6 k3 +.49, N8 k4 +.49, N12 k4 +.45, N16 k4 +.42, N32 k5 +.38.
- exp21 m1 gap 6 N8 k0, no obstacle term: -.11 with .75 collisions (quoted in exp22 B).
- exp22 truth (target rate):
  | N | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 32 |
  |---|---|---|---|---|---|---|---|---|
  | true best | k1 .72 | k1 .78 | k2 .82 | k3 .85 | k4 .85 | k4 .81 | k4 .78 | k5 .73 |
  | push-cal (cal on m1 g5 N4; held out) | k0 .66 | k1 .78 | k2 .82 | k4 .77 | k4 .85 | k5 .75 | k5 .76 | k5 .73 |
  | fixed window k3 | .64 | .72 | .79 | .85 | .81 | .75 | .64 | .43 |
  Regret on held-out gap 6: push-cal 0.028 vs window 0.089; window regret .30 at gap 6 N=32.
- STEERING §2 aligned table: N=16 attractor-only k4 +.42; aligned k2 +.59, collisions .05.

**Best-of-N, collision-aware energy (w 100), exp22 B — FINAL**
| N | no obstacle term | margin .04 | margin .01 | margin 0 |
|---|---|---|---|---|
| N4 best | k2 +.46 | k1 +.48 (.14) | k1 +.56 (.09) | k1-2 +.49 (.14) |
| N8 best | k4 +.49 | k2 +.56 (.07) | k4 +.56 (.07) | k4 +.51 (.14) |
- STEERING §3b: "Margin .06 over-penalises (m1 g6 +.26)."

**Guidance**
- exp21 wave 3 (attractor): k7 +.49, k6-7 +.46, all +.39 (strength not stated in the line). FINAL.
- exp22 support table: best gradient +.50 (k7, collisions .15). NOTE: +.50 here vs +.49 in exp21 wave 3 (same cell; source of difference not stated).
- exp22 B obstacle term: wide margin gap 6 best all-steps +.42 (coll .20); margins .01 / 0: k7 +.51 / +.50, k6-7 +.48, all +.45 ("= no-obstacle k7 +.49").
- exp22 quick check, margin .04 (160 eps): gradient k7 target rate .106 vs base .375 -> margin .04 declared "TOO WIDE" (status: retained as "too-wide margin" data point).
- STEERING §3b cost/gain: under attractor energy one k7 gradient step (+2 evaluations) reaches +.49; "Select at 3× the cost reaches .49".

**Compound methods (via STEERING §4, exp24)**: iterated select, g6: "two-stage at 16 passes +.468 < one-step N=8 +.492". Hybrid select + k7: m1 g6 +.59 vs .49 / .49 (both parts).
**Learned value energy (via STEERING §9, exp26)**: second gap m1 g6: best -Q select gain +.60-.63 vs collision-aware +.59-.61; narrow-data critic exploited sooner on m1 g6.

### 1.5 m1, target gap 7 (base 0: never visited)
- Select (exp21 wave 3): |gain| <= .05. FINAL.
- Gradient (exp21 wave 3): k7 @ .008 +.83 with 18 % collisions, k6-7 +.79, all +.51, "early k ~0 with 80-90 % collisions". FINAL.
- exp22 support table: support 0, best select 0, best gradient +.83 (k7, .18).
- STEERING §1: "m1 g7: k7 +.83 vs all +.51"; §4 hybrid "m1 g7 +.91 vs .83".

### 1.6 m1, target gap 8 (base 0; "at the wall")
- exp21 wave 2: every select (N 2-16, k0..7) and gradient condition reaches gap 8 in 0/400; gradient raises collisions to 46-99 %. FINAL.
- RETRACTED-CORRECTED generalization: exp21 wave 2 reading "Selection cannot leave the support; gradient leaves it by crashing" was corrected in wave 3:
  "Late single gradient step can leave the support (correction of the gap-8 reading above, which held only for gap 8)".
- exp22 support table: 0 / 0 / 0. STEERING §5: "m1 g8: nothing reaches it."
- Open-loop gain N=8 k0 gap 8 .047 (exp22).

---

## 2. D3IL Avoid DPPO m2 (avoid_d57)
- Commitment curve (exp22 B, 400 eps): k0..k7 .65 .61 .62 .59 .52 .45 .28 .14. FINAL.
- Estimator states 1013. Closed-loop push at true best k "about 2.3-2.5e-3"; open-loop push at best k 2.66e-3.
- Window rule per exp25 (via STEERING): m2 ≈ 4. DSRL: see 1.1 (exp25 pooled).

### 2.1 m2 gap 5 (base .21; support .21)
- Select, attractor (exp21 wave 3): N2 k0 +.27, N4 k0 +.47, N8 k3 +.62, N16 k4 +.61. exp22 truth: N 2/4/8/16 -> k0/k0/k3/k4 (rates .48-.83). FINAL.
- Gradient, attractor: "m2: gradient weak (<= +.20 gap 5 ...)"; exp22 support table best +.20 (k2, collisions .41).
- push-cal: m1's D* transferred to m2 regrets N4 .11, N8 .29, N16 .11 (fails). Per-policy calibration cell m2 g5 N8: "exact at N = 2, 4, 16".
- STEERING §2 aligned table: N=16 attractor-only k4 +.61 (k0 +.09); aligned k1 +.70, collisions .04. Margin sweep: best step m2 g5 k4 → k1.
- STEERING §7 (2026-12-06/07 night): collision-aware energy at large N: "k0 gain on m2 g5: +.68 → +.48 → +.24 at N=16 → 32 → 64; collisions .09 → .55."
- Hybrid select + k7 crashes on m2 g5 (STEERING §4).
- Learned value (exp26 via STEERING §9): coverage effect (narrow-data k6 critic exploited sooner) fails on m2 g5 ("both critics exploited about equally, k0 slightly more").

### 2.2 m2 gap 6 (support .03)
- Select |gain| <= .05 (exp21 wave 3); exp22 support table best select +.04.
- Gradient: "+.34 k6-7 gap 6" (exp21 wave 3) vs exp22 support table "+.35 (k6-7, .37)". NOTE: .34 vs .35 for the same setting (both copied).

### 2.3 m2 gap 7 (held-out cell for the step rules; base support not stated in these files)
- STEERING §2: attractor at large N "m2 g7: N=16 k0 -.27, collisions .78"; aligned table m2 g7 attractor +.19, aligned +.48 "(ceiling; flat over k1-k5)".
- push-cal on held-out m2 g7: regret .068 vs fixed k3 .038, push-free .065.
- Margin sweep: k0 gain m2 g7 -.27 → +.31.
- exp26 (via STEERING): m2 g7 "a ceiling cell, flat at +.47-.49"; best -Q select +.48-.50 vs collision-aware +.48; narrow-data critic effect reversed on m2 g7.
- NOTE: STEERING §3's list of support < .06 cells (m2 g6, m3 g6, m3 g7, m1 g7, m1 g8, m2 g8) does not include m2 g7; §2 lists m2 g7 among cells following the N-law.

### 2.4 m2 gap 8
- STEERING §1: gradient "m2 g8: k7 +.98 vs all +.59"; §3: listed among cells with base support < .06 where select <= +.04; §3b: select at 3x cost reaches 0;
  §4 hybrid "m2 g8 +1.00".

---

## 3. D3IL Avoid DPPO m3 (avoid_d58)
- Commitment curve (exp22 B): k0..k7 .67 .69 .68 .66 .64 .52 .41 .22 ("m3 later"). Estimator states 1081. Calibration cell m3 g5 N2. Window rule (exp25) ≈ 4.

### 3.1 m3 gap 5 (base .185, collisions .425; support .185)
- Select, attractor (exp21 wave 3): N2 k0 +.18; "large N at early k mostly collides (N16: -.14 at k0, 95 % collisions)". exp22 support best select +.18.
- Gradient: "m3 gap 5: k7 +.61 = all +.61"; exp22 support "+.61 (all, .20)". STEERING §1 same; §3b k7 one step +.61 vs select at 3x cost .18.
- Aligned (STEERING §2): N=16 attractor-only k7 +.03 (k0 -.14) -> aligned k0 +.71, collisions .10; margin sweep m3 g5 -.14 → +.71, best k7 → k0.
- STEERING §2: at margin .02 on m3 "collisions ~.5 and the best step stays early with small gains".
- STEERING §7: under aligned energy select + k7 gradient "+.39 vs ≈ +.7 on m3 g5" (worse than select alone).
- exp22: m3 g5 "sits right at the boundary" of the 0.2 support rule.
- exp26 (via STEERING §9): m3 with the k6 critic, k0 reaches -.00 with .82 collisions at N=64; best step up to k5.

### 3.2 m3 gap 6 (support .05)
- Select ~0 (exp21 wave 3 |gain| <= .05); gradient best +.15 (all, collisions .80) (exp22 support table).

### 3.3 m3 gap 7
- STEERING §3: among cells with support < .06, select <= +.04. No further numbers in these files.

### 3.4 m3 gap 8 (held-out cell; support .35)
- STEERING §1: gradient k7 +.65 = all +.63. §2 aligned table: attractor +.17 -> aligned k0 +.51. §3: 0.2-support rule "missed m3 g8 (support .35), where the attractor
  energy is misaligned"; "With the aligned energy, select there rises to +.51, still below k7 gradient +.65." §4 hybrid "m3 g8 reaches the ceiling at a smaller λ."
- exp26: best -Q select +.56-.57 vs collision-aware +.51; narrow-data critic exploited sooner on m3 g8.

---

## 4. D3IL Avoid, cross-cell aggregates (step-selection rules, energy laws) — numbers pooled over cells, not per task
**Step estimators (exp22 part A, FINAL)**
- push-cal (calibrated on m1 g5 N=4): mean regret 0.018 on m1 (15 cells); held-out gap 6: 0.028 vs window 0.089.
- max-gain and gain-safe "always choose k0 (regret 0.45)"; open-loop obstacle-risk proxy flat 0.07-0.10 at every k.
- Per-policy calibration (`--cal avoid_m1:5:4 avoid_m2:5:8 avoid_m3:5:2`): mean regret 0.022 over 29 test cells; push-free 0.079.
- Support rule (POST HOC, from 8 cells): support >= ~0.2 -> select wins or ties; < 0.2 -> late gradient. STEERING §3: "right on 3 of 4 held-out cells"; missed m3 g8.

**Probe rule (via STEERING §2, exp24) — regret in target-rate units, episodes 50-399; probe uses episodes 0-49**
| energy / setting | probe rule | push-cal | k0 |
|---|---|---|---|
| attractor (30 cell × N) | .027 | .044 | .281 |
| aligned, margin .04 (22) | .036 | .149 | .077 |
| prospective: margin .02 (24), rule frozen | .020 | .077 | .130 |
| seed-1 replicate, attractor (24, all 6 cells) | .030 | .054 | .218 |
| seed-1 replicate, aligned (24, all 6 cells) | .033 | .141 | .080 |
- Same section, text: "push-cal regret is .146 over 22 cells, while max-gain / k0 give .076" (aligned energy, D* fixed from attractor). NOTE: text .146 vs table .149 for the
  aligned margin .04 push-cal entry; and text says "Held-out regret is .027 ... and .036 ... vs push-cal .044 / .149 and k0 .281 / .077". Both copied.
- Avoid 29 cells push-cal .022 vs max-gain .45 (always k0), push-free .079 (STEERING table; = exp22).
- Bootstrap CIs (STEERING §7): probe-rule regret CIs "now exclude 0 in all 5 settings".
- Replication (STEERING §2): new noise seed reproduces both laws on m1 g6, m2 g5, m3 g5; N=16 gains within .03 of seed 0; "Select's best step moves later as N grows,
  about one step per doubling of N (N=2 → 64), under both energies. It replicates on seed 1 in all 6 cells."
- STEERING §7: under aligned energy, select (+.76-.78 at N=64) beats every gradient setting (best +.60 / +.22); "The collision term never helps the gradient family (4 cells)."

**Learned value energy E = -Q(s,a) from exp25 DSRL critics (via STEERING §9, exp26; FINAL 2026-12-07)**
- N×k law: k0 gain peaks at N=4-8 then falls in 6 of 6 (policy, critic) panels; best step later with N in 5 of 6. Best gains +.66-.80 (hand-written collision-aware +.71-.78).
- Gradient on -Q weak (<= +.37); "select beats it by +.24 to +.63 across the 6 runs (corrected 2026-12-07)" — RETRACTED-CORRECTED earlier figure (original value not given).
- Cross-energy: peak N by exploitability: attractor 2-4, learned -Q 4-8, collision-aware 16 (m2/m3 gap 5, same 400 eps).
- Critic-seed replicate (seed-2 critics m1/m2): N×k law holds for all 4; coverage effect replicates on m1, fails on m2.
- Second gaps: k0 peaks then falls in 5 of 6 critic runs (exception m2 g7).

**Base-policy MC critic, no RL (via STEERING, exp27; FINAL per STEERING)**: critic on 4,000 frozen-policy rollouts, 5-MLP bootstrap ensemble, energy -(mean − β·std).
Avoid 6 cells, 400 eps: best gains +.50 to +.82; >= best DSRL critic on 4/6, within .005 on 2/6; N×k law 6/6; β = 1 raises k0 at N=64 in 5/6 (up to +.30), peak within .05.
Frozen two-probe rule (prospective, 6 cells): regret .010 (CI [.008, .022]) vs push-cal .051, k0 .097 (N <= 16); .010 vs .056 / .142 at N <= 32.

**Cost/gain (via STEERING §3b, exp24)**: "With the collision-aware energy, select keeps rising with compute: +.61 at 64 evaluations, +.71 at 128" (network evaluations per chunk, ideal count).

---

## 5. robomimic can (DPPO td20 ta4, DDIM K=8; DSRL configs, Charles's checkpoints)
**Diagnostic**: exp15 rule k* = 1. exp20 gate: realized / nominal OSC displacement .259; direction cosine (all four tasks) .88-.93.
**RL on the noise (DSRL), Charles sweep (exp15 §1/§2)**: k1 .957 > k2 .952 > k0 .932; "k7 .77 / .81 vs .93–.97 for k0–6" (can .77); wider noise bound at k7 recovers .77 → .85 (exp4). FINAL (as cited).
**DPPO weight fine-tuning, equal 10-step blocks (exp15 §6)**: late .98-1.0, middle .95-.97, early .82-.91. FINAL.
**Guidance (exp20)**
- Gate: parity exact (max diff 0.0); energy at lambda 10 (4 states, all four tasks pooled): last step E/E0 .986-.990, every step .941-.979, first step 1.000.
- Timing per sampler call (guided + unguided chunk), ms, none / last step / all: CPU b1 3.1/4.5/15.0, b64 9.1/12.8/38.1; GPU (A100) b1 8.0/14.1/51.9, b64 8.9/14.6/24.8.
- Smoke (12 eps, disp .15): base .42, k7 .67 (n = 12). PRELIMINARY.
- Sweep result (via STEERING §1): "can: single step +.14 vs all +.16." (exp20 note itself has no sweep results.) FINAL per STEERING.
**Best-of-N (via STEERING §2, exp23)**: N 2/4/8/16 → k0/k1/k2/k3, "≈ +.35, about 2.5× gradient's best"; push-cal regret .003; Avoid's D* with no robomimic rollouts: .002 after normalising by k0 spread.
**Best-of-N with base MC critic (via STEERING, exp28)**: can +.47 (attractor +.36); N to 64: k0 -.30 from peak, best k 1→3; data scaling 100 → +.13, 300 → +.175, 1,000 → +.295, 4,000 → +.465;
fresh-seed replicate (400 eps, base .52 — base stated jointly for square/can) +.39; k0 at N=64 → +.03.

## 6. robomimic square (DPPO td100, DDIM K=8)
**Diagnostic**: rule k* = 1. exp20 kinematics ratio .244.
**DSRL (Charles, exp15)**: k1 .965, flat .945-.965 for k0-5, k7 .81.
**DPPO blocks (exp15 §6)**: late .96-.99, middle .43, early .41 (base .40).
**Guidance (exp20)**: timing ms CPU b1 4.4/6.4/19.6, b64 18.4/25.4/70.0; GPU b1 8.6/13.8/50.3, b64 6.2/8.9/27.2. No sweep number for square in these files.
**Best-of-N (via STEERING §5/§2)**: "robomimic square: select hurts at every k < 7 (misaligned energy)"; push-cal regret .16-.22. "An aligned energy for robomimic square (not attempted)".
**MC critic select (via STEERING, exp28)**: square .465 → +.405 (42/42 k<7 cells positive; attractor: 1/29); N to 64: k0 -.13 from peak, best k 2→4; data scaling 100 → +.075,
300 → +.17, 1,000 → +.26, 4,000 → +.39; fresh-seed replicate (base .52) +.31; k0 at N=64 → +.03; β = 1 does not help on robomimic.

## 7. robomimic transport (DSRL config, td100, K=20; Charles's checkpoints)
**Diagnostic**: rule k* = 4 (K=20); exp15 §2 "window midpoint ~6"; gap 4.6 (exp17). exp15 §3: "transport 9.0 vs 13.6" (window vs null) — see ambiguity note A3.
exp20 kinematics ratio .249.
**DSRL (Charles, 3 seeds)**:
- exp15 §1: k5 .910 > k3 .896 > k0 .832. exp17 re-plan: "k3/k5 .90/.91 vs k0 .83".
- exp15 §2, at 6M env steps: k3 .885, k5 .868, k8 .823, k0 .793, k11 ~.59, k14–19 .21–.54.
- exp16 paper direction: "no-RL base 0.19/0.25/0.27 at k0/3/5; equal +0.64 gains" (starting-point caveat).
- exp17 2026-12-02 evening (Matthias's report): "k3 reaches high success ~27 % sooner than k0"; CONFOUND flagged: under steer.xT_inputs=auto, k0 actor sees state only,
  every k>0 actor also sees x_T.
**Guidance (exp20)**: timing ms CPU b1 18/22/82, b64 77/87/319; GPU b1 20/28/149, b64 23/30/72. Sweep (via STEERING §1/§5): "transport / td20: null for every setting";
"neither family moves success (|gain| ≤ .10, se .035, no k structure)". exp20 jobs 65936377 hit 5 h limit with ~19-22 of 40 conditions; continuation 66001408; 66209174 CANCELLED (restore failed).
**MC critic select (via STEERING, exp28)**: transport +.26 (attractor +.105); "Transport N=32: best step 5 → 8 → 11 as N = 8 → 16 → 32, k0 +.225 → +.01" (critic on 3,000 rollouts).

## 8. DPPO-zoo transport td20 (transport_pre_diffusion_mlp_ta8_td20@8000, K=20)
Base: .17 (exp15 §6); "base stoch .14" (exp17 gap study). Gap 6.1. exp15 rule k8 ("rule k8").
**RL on the noise (DSRL)**
- exp15 §6, final eval at 2M: k0 .04, rule k8 .26, adaptive .10. FINAL (seed 1).
- exp17 gap study, det success, 50 eps:
  | seed | k0 (state only) | k8 | k0 input-matched (actor sees x_T) |
  |---|---|---|---|
  | s1 (exp15) | .04 | .26 | – |
  | s2 | .00 | .04 | .06 |
  | s3 | .04 | .32 | .04 |
  | s4 | .00 | .14 | .08 |
  | s5 | .00 | .20 | – |
  | mean | .02 | .19 | .06 |
  Status FINAL (2026-12-03 night, 2M). "k8 > state-only k0 in 5 of 5 seeds; k8 > input-matched k0 in 2 of 3 matched seeds (s3 .32 vs .04, s4 .14 vs .08; s2 .04 vs .06)."
  "td20 k0 falls below the base policy in every seed; k8 keeps it in 2" (written at 3 seeds).
- SUPERSEDED interim values: input-matched s2 .06, s3 .02 (1.92M, timed out), s4 .08; state-only s4 .08 at 1.54M, s5 .00 at 1.54M; at 1.79M (14 h limit): k0 s4 .04, k8 s4 .08, k0 s5 .02, k8 s5 .20.
  Earlier gap table (3 seeds): k0 .04 / .00 / .04, k8 .26 / .04 / .32, "2 of 3".
- IN_FLIGHT: "steering at step 8 beats step 0 in 5 of 5 seeds (.19 vs .02 mean), even when the step-0 actor also sees x_T."
**Weight fine-tuning / other RL (exp15 §6)**: DPPO late block .89–.93 (transport late (t 0–9) .89–.93, middle ~.29, early ~.18 — the transport DPPO block results; exp15 places them on
"the same frozen policy (DPPO's transport mlp ta8 td20)"); IDQL and DQL "fell to ~0 on that policy by 3–4M env steps".
**Guidance (exp20)**: timing ms CPU b1 11/13/51, b64 42/49/174; GPU b1 19/24/70, b64 22/29/149; kinematics .248. Sweep: null (STEERING). Checkpoint lost in 2026-12-03 purge,
still missing on 2026-12-04 (Drive rate limit); td20 continuation cannot run until restored.

## 9. robomimic lift (DPPO MLP) — diagnostic only
exp15 §3: window 8.1 vs Gaussian null 16.0 ("DPPO robomimic policies decide 2–8 steps before their null").

## 10. Diffusion Policy (Chi et al. 2023) low-dim transformers, DDIM wrapper
General (exp15 §1): spread λ1 ≈ 0.001 vs 0.1–0.9 for DPPO family; DP CNNs "effectively deterministic (per-dim action std ~3e-4 across noises ...)" and excluded.
### 10.1 tool_hang_ph
- Rule k* = 2. Constant-noise CEM (100-ep final evals): k1 .85, k2/k3 .80, k0 .64, k4 .63. Rule matches. FINAL (one seed).
- Matthias Tool Hang 3 seeds referenced (exp17) — numbers not in these files.
### 10.2 transport_mh (gap 2.9)
- Rule k* = 2. CEM rises to k6 .51 (k2 .44). DSRL (exp15): k2 .57 > k0 .51 > adaptive .45. Rule MISSES (per exp15).
- exp17 gap study, interim table: k0 .51 / .29 / .29, k2 .57 / .39 / .37, "3 of 3 (s2, s3 at 1.02M of 2M; still running)". SUPERSEDED.
- Final 2M (exp17 2026-12-03): k0 .46/.38/.68, k2 .64/.62/.62 ("k2 ahead in s1, s2; s3 k0 ahead"). Input-matched k0 at 1.66M .52/.44/.58 (SUPERSEDED) ->
  final 2M s1 .68, s2 .64, s3 .52 (mean .61) vs state-only k0 (.51) and k2 (.63). Extra seeds at 1.15M (PRELIMINARY, running): k0 .54/.44, k2 .64/.64 (s4/s5).
  "k2 - k0: +.12 state-only, +.02 input-matched": "here the input, not the step, carries the gain." IN_FLIGHT: "step 2 .63 vs step 0 .51, but a step-0 actor that also sees x_T reaches .61."
### 10.3 square_mh
- Rule k* = 2. CEM k0 .87, others .68–.81. DSRL k0 .91 / k2 .89 / adaptive .90. Rule MISSES.

## 11. Cross-policy window diagnostics (DPPO zoo, 42 checkpoints + robomimic + DP; exp15 §7, exp17)
- Per-state windows vary (IQR 5–10 of 20 steps on manipulation/furniture). Branch-16 / bisect-16 (~6 % of full measurement's denoiser calls): Spearman ~0.56 with per-state
  window; mean error 2.2 vs 2.6 steps for per-task constant; better on 38 of 56 policies. "Drift" estimate fails; ridge regression worse than per-task constant.
- DPPO-family log-SNR window range −0.3 to +3.2. exp17: gap (null - window midpoint) over 56 policies −1 to +8 steps.
- Preregistered rule pass/fail (exp15 §1): matches best step on can, square, transport, Avoid, tool_hang; misses transport_mh, square_mh.
- exp17 preregistered-style claim "gain of window step over k0 grows with gap": points π0.5 0 (tie), Avoid 0.8 (tie, saturated), DP transport_mh 2.9 (+.12 state-only, +.02 input-matched),
  robomimic transport 4.6 (Charles: .90/.91 vs .83), td20 6.1 (.19 vs .02).

---

## 12. π0.5 (openpi pi05_libero, flow, 10 Euler steps) on LIBERO-10
### 12.1 Windows (exp15 §3; base from 6 episodes, qf5) — FINAL
| task | base | action window midpoint | Gaussian-null midpoint | λ1 |
|---|---|---|---|---|
| LIBERO-10 #0 | 1.00 | 6.2 | 6.1 | .026 |
| LIBERO-10 #2 | 1.00 | 7.3 | 7.5 | .058 |
| LIBERO-10 #4 | 1.00 | 6.2 | 5.8 | .022 |
| LIBERO-10 #6 | 1.00 | 8.0 | 5.8 | .016 |
| LIBERO-10 #8 | .67 | 8.0 | 8.2 | .026 |
(one row per task; same measurement). Log-SNR +1.0 to +2.8 over all 8 π0.5 tasks; window = null on 7 of 8 (π0.5 tasks pooled; #6 is the visible exception).
### 12.2 LIBERO-10 #8, DSRL (exp15 §4; base .80; 400k)
k0 .71 [first ≥.9 at 300k]; rule k7 .73 [never]. Mean det success over evals 50k–400k. FINAL (one seed).
### 12.3 libero_10 guidance (via STEERING §1/§7, exp24)
- k9 +.30 / k8 +.31 vs all +.28, at 0.90-0.92x vs 1.15x sampler time; k0 +.06 even at λ 6.5e5.
- Held-out inits 10-29: k9 +.33 / +.38 vs all +.24 / +.23.
- Trade-off (3 init sets x 10 tasks, one seed): early/mid steps (k2-k7, small λ) redirect +.18-.26 while keeping .45-.53 instructed-object lift (base .70); k8 / k9 / all
  keep <= .32; k9 alone highest lift +.30-.38 but instruction <= .04.
- Generic prompt (STEERING §3): fresh sample changes first lifted object in 4.5-12.5 % of episodes on libero_object / spatial / 10 (pooled range).
- libero_goal "could not be run: its task targets are regions, so the reach energy has no object."

## 13. π0 (pi0_libero) on LIBERO-10 0/2/4/6/8 — windows only (exp16, FINAL)
Midpoints 5.5–6.2, equal to Gaussian null on all 5 tasks (5.6–6.2); spread λ1 1.2–2.4 (π0.5: .02–.06). Per-task values not listed in the note.

## 14. π0.5 on LIBERO-90
Eval noise: 50 episodes ± ~0.06 (exp15) / ±0.07 (exp16). Ambiguous base line: exp15 "Charles's 50-episode qf10 base: .74 / .26 / .50 / .20" (task mapping not stated; see A1).
### 14.1 Base screen (exp16, plain π0.5, qf10, 50 eps) — FINAL
Screen 1 (17 tasks): 0 .04, 12 .56, 13 .02, 14 .26, 18 .00, 28 .52, 35 .02, 38 .64, 53 .04, 59 .32, 60 .56, 64 .56, 69 .04, 74 .04, 77 .24, 79 .50, 82 .70
("exp11's 20-episode numbers were optimistic"). Screen 2: 2 .58, 29 .60, 30 .52, 47 1.0, 50 .96, 54 .90, 56 .98, 70 .72.
Eligibility rule (fixed before training) [0.04, 0.50] -> eligible 0, 14, 53, 59, 69, 74, 77, 79; widened rule [0.04, 0.70] (fixed before screen 2).

### 14.2 LIBERO-90 #14 (black bowl→plate)
- Window (exp15): midpoint 7.0, null 7.1, λ1 .33, base .33 (6 eps). exp16: midpoint 6.96 -> floor rule k 5 ("exp15 used k 6 for #14 by rounding the midpoint to 7.0").
- DSRL single task (exp15 §4, 400k; mean det success 50k-400k [first eval ≥ .9]): k0 .74 [350k], seed 1 .77 [351k]; rule k6 .84 [150k], seed 1 .68 [250k]; k4 .76 [300k];
  k9 .45 [never]. Two-seed means k0 .76 vs k6 .76. FINAL. ("Seed 0 favored the rule's step (~2× faster) ... seed 1 did not replicate it.")
- exp15 §2: k9 mean success .45 vs .74 (k0).
- exp16 single-task k0 seed 0 speed .74.
- Recipe ablation (tiled / no a_base, k0/k6): submitted, no results in these files.

### 14.3 LIBERO-90 #77 (book→caddy, back compartment)
- Window: 7.9 / null 8.2 / λ1 .10 / base .00 (6 eps); exp16 mid 7.93 -> k 6.
- DSRL: k0 .96 [100k], seed 1 .92 [101k]; k6 .99 [50k], seed 1 .88 [150k]; k4 .96 [100k]; k9 .74 [200k]. Two-seed means k0 .94 vs k6 .93. FINAL.
- exp16 single-task k0 seed 0 speed .96.
### 14.4 LIBERO-90 #28 (close drawer)
- Window 7.5 / null 8.3 / λ1 .082 / base .33. DSRL: k0 .87 [101k]; k6 .86 [250k]. FINAL (one seed).
### 14.5 LIBERO-90 #74 / #79 / #59 single task (exp16, k0 seed 0, speed = mean det success at >= 50k)
74 .21; 79 .97; 59 .77. Windows: 74 mid 6.0 (k5), 79 mid 8.1 (k7), 59 mid 5.6 (k4).

### 14.6 Multi-task group {14, 28, 77} (exp15 §5; 1.2M env steps = 400k per task) — FINAL (one seed)
| per-task steps | #14 multi k0 / k6 | #14 single | #28 multi k0 / k6 | #28 single | #77 multi k0 / k6 | #77 single |
|---|---|---|---|---|---|---|
| ~100k | .78 / .84 | .44 / .62 | .82 / .80 | .92 | 1.0 / 1.0 | .92 / .92 |
| ~200k | .90 / .82 | .76 / .78 | .86 / .82 | .94 | 1.0 / .98 | .98 / .88 |
| ~400k | .90 / .90 | .94 / .90 | .98 / .96 | .88 | 1.0 / .90 | 1.0 / .98 |
(single = k0 seeds 0/1). Mean transfer (exp16 restatement): k0 +.04, k6 +.01, adaptive +.05 (adaptive arm 64843025 -> resubmitted 64866162; result given only as transfer).

### 14.7 Similar group S = book→caddy {74, 77, 79} (exp16; 400k per task; seed 0 unless stated) — FINAL
Window steps: mids 6.0/7.9/8.1 -> per-task k 5/6/7, shared k 6. Single k0: 74 .21, 77 .96, 79 .97 (mean .71).
| arm | 74 | 77 | 79 | mean transfer |
|---|---|---|---|---|
| S k0 | .11 | .72 | .37 | −.31 |
| S shared window k6 | .56 | .81 | .79 | +.01 |
| S per-task window 5/6/7 | .50 | .89 | .68 | −.02 |
| S adaptive | .47 | .94 | .73 | .00 |
Round 2 (2026-12-01):
| run | 74 | 77 | 79 | mean |
|---|---|---|---|---|
| k0 seed 0 / seed 1 | .12 / .46 | .72 / .86 | .37 / .68 | .40 / .67 |
| k6 seed 0 / seed 1 | .56 / .50 | .81 / .88 | .79 / .82 | .72 / .73 |
| k2 / k4 / k8 / k9 (seed 0) | .38/.65/.54/.41 | .94/.90/.92/.92 | .49/.86/.80/.68 | .60/.80/.75/.67 |
| task one-hot, k0 / k6 | .68 / .65 | .94 / .98 | .96 / .96 | .86 / .86 |
- NOTE: S k0 seed 0 task 74 is .11 in round 1 and .12 in round 2 (same run, both copied).
- Interference "replicates in direction but not size (gap to k6: .32 seed 0, .06 seed 1)".
- Adaptive k: chosen-step means k 3.4–3.8 on every task (4.5 on #14 in D group); does not specialize.
- Preregistered dose-response prediction (interference shrinks toward k~6, slower past window): observed peak at k4 (.80), k9 .67 — partially matches (peak at k4, not k6).
- One-hot task id removes interference (.86 vs single .71; 74: .21 -> .68); user: no further task-id experiments.

### 14.8 Dissimilar group D = {77, 14, 59} (exp16; mean base .27) — FINAL
Window: mids 7.9/7.0/5.6 -> per-task 6/5/4, shared 5. Single k0: 77 .96, 14 .74, 59 .77.
| arm | 77 | 14 | 59 | mean transfer |
|---|---|---|---|---|
| D k0 | .98 | .80 | .87 | +.06 |
| D shared window k5 | .91 | .87 | .84 | +.05 |
| D per-task 6/5/4 (to 300k/task) | .96 | .82 | .87 | +.06 |
| D adaptive | .97 | .78 | .82 | +.04 |

### 14.9 Two-task pairs (exp16, seed 0, 2 tasks x 400k) — FINAL (one seed)
- Same scene / different goal {77, 79}: k0 .88/.75; window k7 .82/.72 (single .96/.97). Prediction "interferes at k0": consistent (below single).
- Same goal / different scene {74, 79}: k0 .49/.98 (74 gains .28); window k6 .08/.43 ("collapse, unexplained; one seed"). Prediction "transfers": holds at k0 only.
- Further pairs {12,14}, {12,30}, {59,60}, {14,59} and round-3 groups bowl→plate {12,14,30} (mean .45), tray {59,60,64} (mean .48), D2 {30,60,79} (mean .53): submitted, no results here.

## 15. π0.5 on LIBERO-PRO (RLinf/LIBERO-PRO @ 0bcf736)
### 15.1 Base screens (exp16 log / exp17) — FINAL unless noted
- Smoke: libero_10_swap task 0, 0/4 (leaderboard π0.5 Pos on LIBERO-10: .08).
- Unperturbed through same code: libero_goal 10 tasks mean 0.94; libero_10 / goal / object ~0.85-1.0 on every task.
- Swap interim (exp16): goal 0 .00, 1 .80, 2 .00, 3 .94; object 0 .54, 1 1.00, 2 .00; libero_10 0 .00. exp17: `_swap` suites bimodal, 6 of 30 tasks in 5-80 %:
  L10 1 .24, 5 .64; goal 1 .80, 8 .56; object 0 .54, 6 .54.
- Bug fixed: env_pro.base_suite stripped 'libero_object' to 'libero'.

### 15.2 libero_object_temp_x0.3 (main suite) — per task
20-ep screen (exp17 table, x0.3 column); exp18 seed-0 pooled base (100 eps, init 25-49, stochastic noise); exp19 seed-1 re-roll base (25 eps, init 0-24); window rule k (exp17, 2026-12-01).
| task | screen x0.3 (20 ep) | exp18 base (seed 0) | exp19 re-roll base | window rule k |
|---|---|---|---|---|
| 0 alphabet soup | .40 | .47 | .56 | 5 |
| 1 cream cheese | .40 | .44 | .36 | 6 |
| 2 salad dressing | .05 | .02 | .08 | 7 |
| 3 | .85 | .79 | – | 7 |
| 4 | 0 | 0 | – | 5 |
| 5 | .55 | .41 | .48 | 5 |
| 6 | .60 | .62 | .64 | 6 |
| 7 | 0 | 0 | – | 6 |
| 8 | .80 | .78 | – | 6 |
| 9 orange juice | .35 | .30 | .24 | 5 |
(This table is a per-task base-eval roster of one suite; each row is one task.) exp17 50-ep: x0.3 t3 .80, t8 .78. Windows: action midpoints 6.1-8.3, null 5.8-8.2.

**DSRL single task, P1 (exp17; Charles's exp12 recipe, 400k; det success)**
- Interim seed 0 (SUPERSEDED by P1 complete): t0 k0 .96 at 50k vs k6 .58; t1 .96 vs .46; t2 k0/k3 end .82/.96, k6 .40, k9 .16; t5 flat ~0.5 for every k (no learning to 250k);
  t9 all k end .76-.88.
- P1 complete (2026-12-02; k0/k6 seeds 0-2, window arms k5 on 0/5/9, k7 on 2 seeds 0-2, k3/k9 seed 0 only; k3/k9 seeds 1-2 cancelled): t2 final k0 .83 (3 s) vs k6 .57 vs k7 .82;
  t5 flat ~.53 for all k (no learning); t6 k0 .96 vs k6 .98; t9 k0 .88 vs k5 .81 vs k6 .85. "Every task is a tie across k within seed noise". t0, t1 final not listed. FINAL.
- Prediction (window = null -> k0..k6 tie): CONFIRMED.
- Compute: 8 CPUs / 48 GB per run (measured E1 ~27 GB RSS, ~1.5 cores average).
**DSRL zero-shot transfer (exp18; final checkpoints, det 50 eps on each of the 9 other x0.3 tasks; 504 evals, ~10 min each) — FINAL**
| k | agents | own-task delta vs base | transfer delta, all other tasks | transfer delta, tasks 3 4 7 8 |
|---|---|---|---|---|
| 0 | 16 | +.49 | +.00 | -.03 |
| 3 | 6 | +.50 | +.02 | -.01 |
| 5 | 9 | +.38 | +.01 | -.01 |
| 6 | 16 | +.45 | +.02 | -.01 |
| 7 | 3 (task 2 only) | +.80 | +.05 | +.03 |
| 9 | 6 | +.35 | +.00 | +.01 |
(rows pool agents trained on different source tasks; task 7 row = task 2 agents). Cells: task 1 agents -> task 9 +.3 to +.5; task 5 k3 -> tasks 0/8 -.47/-.74.
Caveat: base from stochastic episodes on init 25-49; DSRL det evals on all 50 inits.

**Constant-noise tickets at step k (exp18; RL-free noise search = best-of-64 constant noise; search tasks 0 1 2 5 6 9, init 0-24; eval held-out init 25-49, 25 eps per task/condition)**
Seed 0 (SUPERSEDED in its k3/k6 > k0 search-task reading):
| k | shared0 search | shared0 unseen | top-3 mean search | top-3 mean unseen | per-task own |
|---|---|---|---|---|---|
| 0 (Golden Ticket) | .347 (-.03) | .300 (-.09) | .384 (+.01) | .310 (-.08) | .473 (+.10) |
| 3 | .447 (+.07) | .400 (+.01) | .464 (+.09) | .387 (-.01) | .513 (+.14) |
| 6 | .433 (+.06) | .430 (+.04) | .489 (+.11) | .400 (+.01) | .513 (+.14) |
| 9 | .380 (+.00) | .370 (-.02) | .422 (+.05) | .397 (+.00) | .413 (+.04) |
Seed-0 base: search mean .377, unseen (3 4 7 8) mean .393. "+.09/+.11 vs +.01 (top-3 mean, 450 eps each, SE ~.03 per arm, ~2 sigma)".
Replication, mean of 3 ticket seeds (base pooled over 12 runs, 300 eps per task: search .368, unseen .395) — FINAL:
| k | shared0 search | shared0 unseen | top-3 search | top-3 unseen | per-task own |
|---|---|---|---|---|---|
| 0 | .442 (+.07) | .300 (-.10) | .436 (+.07) | .329 (-.07) | .513 (+.15) |
| 3 | .478 (+.11) | .373 (-.02) | .440 (+.07) | .376 (-.02) | .533 (+.17) |
| 6 | .471 (+.10) | .370 (-.03) | .450 (+.08) | .374 (-.02) | .504 (+.14) |
| 9 | .416 (+.05) | .380 (-.02) | .418 (+.05) | .396 (+.00) | .411 (+.04) |
- "The seed-0 search-task advantage of k3/k6 over k0 did NOT replicate (seeds 1, 2: k0 tickets +.08 to +.13)."
- Replicates in all 3 seeds: k0 shared0 on unseen -.085/-.085/-.105; k3/k6/k9 -.07..+.04.
- Per unseen task, all shared tickets, 3 seeds: task 8 (base .78) k0 .40, k3 .67, k6 .67, k9 .80; task 3 (base .80) k0 .91, k3 .84, k6 .83, k9 .78. Seed 0: task 8 .78 -> .24/.60 at k0.
- Tasks 4 and 7: 0 in every condition.
- IN_FLIGHT summary: "a fixed noise at step 0 hurts unseen tasks (-.07 to -.10), at steps 3-9 it is neutral."
- Compute: smoke search 6 eps 128 s, eval 8 eps 58 s, 20 GB peak RSS; full run 1h20 per run, 70 GB peak RSS.

**Multi-task DSRL, P2 = one agent on {0, 1, 2, 5, 6, 9} (exp17; 200k per task, 1.2M total) — FINAL**
- k0 s0 .83, k0 s1 .89; k6 s0 .92, k6 s1 .81 (t0 1.0, t1 .98, t2 .64, t5 .52, t6 1.0, t9 .72). "tie".
- FAILED then rerun: first P2 pack 65380597 OOM-killed (48-50 GB at 48G limit) -> RUN_MEM=120G. k6 seed 1 crashed 3x (robosuite read_pixels / EGL, exit -6) at 600k; the
  retry loop exited 0 hiding the failure (BUG, fixed: exits 1 after 3 failures); resumed as 65747774.
- Transfer of P2 agents to unseen x0.3 tasks: t3 k0 s0/s1 .88/.78 vs k6 s0 .68, k6 s1 .92; t8 .96/.98 vs 1.0, k6 s1 1.0.

**Guidance at one flow step, exp19 sweep (tasks 0 1 2 5 6 9, init 0-24, 150 eps per condition, energy = EEF attractor to object to pick, full Jacobian)**
Gate (FINAL): λ=0 parity exact; unguided vs SteeredPi0.infer 3.3e-3 max (identity path 1.8e-3; bf16); k0 λ 4 moves actions 0.001, k9 λ 16 by 0.05; kinematics realized/predicted 0.246
(cosine 0.99) -> POS_SCALE = 0.05 * 0.246.
- λ = 4 (no-op, = base replicates): k3/k4/k5/k6 .407/.407/.387/.433, disp 0.0006. "lambda 4 rows = base replicates (.39-.43)".
- λ = 1024 (success / mean episode disp / E/E0 on active chunks / lifted): k0 .393/.0010/1.000/.77; k1 .387/.0022/1.000/.77; k2 .427/.0078/.997/.77; k7 .433/.078/.961/.90;
  k8 .407/.184/.932/.93; k9 .380/.349/.910/.82; all .400/.441/.902/.73; k2:256 .420/.0020. Clip never binds: |push| 5e-4 (k0) .. 2.5e-2 (k9).
- Old-grid rows (uncalibrated, near base): λ256 k3 .413 k4 .380 k5 .380, all:256 .467 (disp .13); λ64 k0 .387 k5 .413 k6 .407 k7 .380 k8 .393; λ16 k0 .420 k1 .407 k2 .373
  k3 .400 k8 .373 k9 .413 all .380. disp floor ~.0006 (bf16).
- Strength calibration (first chunk, λ 1024, tasks x init 0-1): action change k0 .0013, k1 .0023, k2 .0043, k3 .0086, k4 .017, k5 .035, k6 .072, k7 .14, k8 .28, k9 .66, all 1.52
  ("doubles per step"); E/E0 1.000 (k0-k2) .. .753 (k9), .538 (all).
- Calibrated, paired vs base .393 (x_T seed 0): k0:250000 +.007 (disp .70, E/E0 .99); k1:130000 +.100 (se .049, disp .46, E/E0 .96); k2:71000 +.080 (disp .88, E/E0 .95);
  all:256 +.073; k8:1024 +.013; k9:1024 -.013; all:1024 +.007. More: all:670 .507 (disp .29, E/E0 .91; +.11 vs base); k0:25000 .447 (disp .018, E/E0 1.00); k1:13000 .420; all:20 .400.
- Re-roll control: base with x_T seed 1 = .393 (per-episode agreement .72).
- Sweep complete (56 conditions; FINAL for init 0-24): k1:130000 .493, k4:18000 .493, k9:470 .487, k7:2200 .460, k5:8700 .447, k2:71000 .473, all:670 .507; disp > ~1 -> .25-.33
  (k0:820000 changes actions by 5.4 with E/E0 1.00); at matched disp ~.13, k1..k4 .39-.41; "very strong (disp > 1.5) hurts (.27)". "No generalized step pattern" at init 0-24.
- Per-task strength bands (pooled over steps; success / lifted / success|lifted): task 2 base .04/.20/.20 -> moderate (.03-.5) .30/.78/.38; task 1 lift 1.0, success|lifted .36 -> .60
  (moderate) -> .73 (strong); task 9 success|lifted .40 -> .21 (moderate); task 0 .52 -> .47 (moderate) -> .15 (strong); tasks 5, 6 neutral moderate, hurt strong.
  Overall flat .40-.44 through moderate strength.
- **Held-out confirmation (init 25-49, 150 eps, base .407) — FINAL**; paired diff (se), sweep -> held-out [episode disp]:
  all:670 +.113 (.057) -> +.107 (.053) [.29 / .32] replicates; k9:470 +.093 (.047) -> +.067 (.045) [.14 / .18] replicates (weaker); k7:2200 +.067 -> +.000; k5:8700 +.053 -> -.020;
  k1:130000 +.100 -> .000; k4:18000 +.100 -> -.007; k2:71000 +.080 -> -.033 (disp grows .46 -> .70 for k1, .50 -> .99 for k4). The init-0-24 single-step gains (k1, k2, k4, k5, k7)
  are therefore SUPERSEDED as non-replicating.
- IN_FLIGHT summary: "only guiding the last step (+.07) or every step (+.11) helps; early and middle steps do not replicate"; "Early steps need 10^3-10^4 times the strength".
- **Pre-deployment estimator (no rollouts; 24 start states; ~40 min)**: efficiency (1 - E/E0)/disp at .15: k9 .48, all .45, k8 .36, k7 .32, k1 .32, k6 .31, k0 .31, k5 .30, k2 .30, k4 .30,
  k3 .29. Sweep success interpolated at disp .15: k9 .48, all .47, k8 .40, k7 .46, k1 .41, k6 .42, k0 .36, k5 .40, k2 .40, k4 .42, k3 .40. Spearman .57 (n = 11); top two = the two
  held-out replicating settings. Caveat: trivial "always late" prior predicts the same. PRELIMINARY (one policy/suite/energy; choices PENDING).
- Compute: ~5 min startup + 7.4 min/condition on GPU; requeue preempted repeatedly. CPU (16 cores, JAX, batch 1, guided + unguided): base 13.4 s, k9 15.6 s (+17%), all 36.5 s (+173%);
  load 49 s, compile 15-35 s; GPU A100 batch 4 base .33 s; 150-ep condition ~15 CPU-hours vs ~5 GPU-minutes; one guided step ~2.2 s on CPU (~1x a forward pass). IN_FLIGHT: "On an A100, one
  guided step adds about 6% per sampling call and steps 0-4 add 27%."

**exp19 broad grid, x0.3 (all 10 tasks x init 0-14, 150 eps, 5 energies, targets .15/.3; FINAL at 99 %, 74,340 / 75,000 eps)**
- x0.3 gains −.11..+.11; x0.3/reach k9 .09 vs all .05; place hurts on x0.3 (all −.11, k5-9 −.10; k2 +.01).
- Grid-wide (all suites): k0 ~0 everywhere (−.14..+.10); best single step k9 in 11 of 20 (suite, energy) cells; k9 vs all equal within noise in every cell at +4 % vs +52 % median
  sampler time (k8-9 +9 %, k5-9 +26 %). Interim (29 %): best late single step at +3-7 % vs +33-55 % sampler time; λ for matched disp falls ~1000x from k2 to k9. Smoke timing (batch 4)
  base .33 s, k9 .36 s, k8-9 .38 s.
**exp21 branch-and-select, reach energy, x0.3 (n = 8, inits 0-14)**: select −.01..+.06 (best b6) vs gradient k9 +.13; select 5-7x sampler cost; candidates differ by .02-.19 in executed action.
**exp21 held-out replicate (inits 15-29, 150 eps)**: k9 +.107/+.080 vs all +.060/+.133 (two matched changes); k0 −.04..+.09 and b6:8 +.01..+.07 (ranges pooled over 4 suites).

### 15.3 libero_object_temp_y0.3
- Base: 20-ep screen (exp17 table, y0.3 column) t0 .75, t1 .35, t2 0, t3 0, t4 0, t5 1.0, t6 .50, t7 0, t8 .15, t9 0. 50-ep screen (FINAL, supersedes for these tasks): t0 .48, t1 .38,
  t6 .44, t8 .26 (mean of the 4 = .39 as stated).
- **Multi-task P2 agents (trained on x0.3) evaluated on y0.3 (det, 50 eps)** — FINAL (2 seeds per arm):
  | task | base | k0 s0 | k0 s1 | k6 s0 | k6 s1 |
  |---|---|---|---|---|---|
  | t0 | .48 | .06 | .10 | .84 | .64 |
  | t1 | .38 | .46 | .40 | .38 | .42 |
  | t6 | .44 | .30 | .30 | .62 | .14 |
  | t8 | .26 | .16 | .00 | .44 | .38 |
  (per-task rows; one table per suite as the arms are shared.) Mean over 4 tasks (base .39): k6 s0 .57, k6 s1 .40, k0 s0 .25, k0 s1 .20. IN_FLIGHT: "multi-task step 6 transfers better
  under the y0.3 shift (2 seeds)".
- **Single-task P1 agents on own task at y0.3**: t0 k0 .14/.78/.00 vs k6 .78/.40/.38; t1 k0 .80/.36/.56 vs k6 .28/.62/.44; t6 k0 .18/.34 vs k6 .20/.54; k5 t0 .00 x3; k3/k9 one seed each.
  "Noisy, no clear ordering." FINAL.
- **Guidance grid**: y0.3 +.05..+.26; y0.3/gated k9 .20 vs all .21. Interim (29 %) "gated / hover / reach give +.15..+.36 on swap and y0.3"; interim "place HURTS on y0.3 (base .31; reach all:180
  .62; place all:180 .31; lift .44 -> .73; success|lifted .70 -> .27-.42)" — RETRACTED-CORRECTED: "came from the first tasks only (task-major order); on all 10 tasks y0.3/place is +.05..+.07".
- exp21 select (reach, n=8): −.05..+.01 vs k9 +.19. Held-out replicate: k9 +.22/+.15 vs all +.23/+.17.

### 15.4 LIBERO-PRO swap suite used in the exp19 grid ("swap"; exact base suite not named, see A6)
- Grid: swap +.10..+.24; swap/reach k9 .22 vs all .24. exp21 select +.03..+.05 vs k9 +.28. Held-out replicate: k9 +.33/+.18 vs all +.35/+.20.
- Crashed GPU line swap-place l2 (EGL worker abort), resumed.

### 15.5 libero_object_temp_x0.5
- Screen x0.5 (20 ep): all tasks 0 except task 1 .05. Grid base .01; gains +.04..+.09. exp21 select .00..+.02 vs k9 +.07. Replicate: k9 +.08/+.07 vs all +.07/+.07.
- x0.5/xy crashed once (EGL), resumed as 66001393.

### 15.6 Other shift screens (exp17, 20 eps per task) — difficulty dial (per-task base, no steering)
| object task | x0.1 | x0.3 | x0.5 | y0.1 | y0.3 |
|---|---|---|---|---|---|
| 0 | 1.0 | .40 | 0 | 1.0 | .75 |
| 1 | 1.0 | .40 | .05 | 1.0 | .35 |
| 2 | .90 | .05 | 0 | .90 | 0 |
| 3 | .95 | .85 | 0 | 1.0 | 0 |
| 4 | .55 | 0 | 0 | 1.0 | 0 |
| 5 | 1.0 | .55 | 0 | 1.0 | 1.0 |
| 6 | 1.0 | .60 | 0 | 1.0 | .50 |
| 7 | .95 | 0 | 0 | 1.0 | 0 |
| 8 | 1.0 | .80 | 0 | 1.0 | .15 |
| 9 | 1.0 | .35 | 0 | .90 | 0 |
x0.2 / x0.4 / y0.2 / y0.4 screen died with its host job (only y0.5 finished; numbers not given). FAILED.

## 16. π0.5 on unperturbed libero_object (tasks 0-9)
### 16.1 Redirect energy (exp21; attractor to a non-instructed object; inits 0-9, 100 eps) — FINAL (v2 runs)
Base: redirect 0/100, instructed object lifted 99/100.
- **Best-of-N (select)**: 0/1200 redirects over k in 0..9, n = 4, 8; candidates' executed action change .03-.08 (largest at k0). Cost n = 4 / 8 ~2.5x / ~5x.
- **Gradient**, redirect rate at matched first-chunk change .15 / .3 / .6:
  | setting | .15 | .3 | .6 |
  |---|---|---|---|
  | k0 | .00 | .03 | .15 |
  | k2 | .02 | .06 | .25 |
  | k4 | .01 | .02 | .20 |
  | k6 | .02 | .08 | .25 |
  | k7 | .02 | .09 | .32 |
  | k8 | .02 | .11 | .25 |
  | k9 | .00 | .13 | .48 |
  | k8-9 | .00 | .07 | .35 |
  | k5-9 | .00 | .14 | .35 |
  | k0-4 | .01 | .06 | .25 |
  | all | .00 | .14 | .38 |
  At .6 paired: k9 − all +.10 (se .046), k9 − k8-9 +.13 (.049), k9 − k5-9 +.13 (.049), k9 − k7 +.16 (.056); episode executed change k9 .32 vs all .44. At .3 k9 = all (−.01, se .033).
  λ: k0 5.7e5 vs k9 817; k0 action change 1.48. Per task k9 rate .1-.9.
- Timing (batch 10): base 0.28 s per call; k9 +3 %, k5-9 / k0-4 +13 %, all +26 %.
- INVALID: jobs 66004667 / 66004673 ($PI05/exp21/redirect/) drew redirect targets from `<obj>_to_robot0_eef` relative vectors; "do not pool with v2".
- STEERING §1: "redirect +.48 vs all +.38 (paired +.10, se .046) ... +3 % sampler time vs +26 % ... Early steps ... (k0 .15)".
### 16.2 Generic prompt "pick up the object and place it in the basket" (exp21 wave 2; tasks 0-9 x inits 0-19, 200 eps; reach energy to instructed object) — FINAL
Base .67; non-instructed object lifted first in 61/200.
- Select: at most +.07 (b0:16, 10x sampler cost); b{k}:4/8 +.025..+.045 at every k; non-instructed first lift 61 -> 50 at b0:16; candidates differ .02-.09.
- Gradient at .6: k8 +.245, k9 +.235, k8-9 +.255, all +.235, k5-9 +.23, k7 +.20, k6 +.17, k4 +.165, k2 +.14, k0 −.205. (se ~.02-.03)

## 17. π0.5 on libero_spatial, generic prompt "pick up the black bowl and place it on the plate" (exp21 wave 2, 200 eps) — FINAL
Base .83; wrong bowl first in 23/200. Select −.01..+.03. Gradient at .6: k8-9 +.13, all +.125, k5-9 +.12, k9 +.11, k8 +.08, ..., k0 −.065.

---

## 18. Bugs, invalidations, infrastructure events affecting results
- exp21 redirect v1 (66004667/66004673): INVALID targets (relative-vector keys). v2 reruns are the valid data.
- exp17: steer.xT_inputs=auto confound (k0 actor state-only, k>0 sees x_T) affects td20 and DP transport_mh gap arms and Charles's/Matthias's transport/tool_hang k-comparisons; controlled by input-matched k0 arms.
- exp18/exp17: pi05_train.sbatch retry loop exited 0 after 3 crashes (hid P2 k6 s1 failure); fixed.
- exp16/17: env_pro.base_suite bug ('libero_object' -> 'libero'); fixed before screen results.
- exp15: checkpoint fix (model and replay buffer carry same generation tag).
- exp16: #14 window step: exp15 rounded midpoint 6.96 to 7.0 -> k6; floor rule gives k5 (exp16 applies floor).
- exp19: λ=4 conditions are no-ops; calibration nonlinear at large λ (k2 target .3 gave disp .88; k0 .70); early-step disp unstable on new states.
- exp20: seed-1 replicate 65938635 FAILED (calib.json not yet written); afterok replicates 65938985/65939024 "will not start"; jobs cancelled/resized from other sessions.
- exp21/exp22: netscratch purge 2026-12-03 ~21:37 emptied all DPPO checkpoints/normalization under dsrl-robot/log (gdown kept 2024 mtimes). Restored lift/can/square/transport,
  Avoid m1-m3, gym; "68 files had their mtime set to the arrival time"; zoo/ incl. td20 state_8000 still missing (Drive rate limit, 25 downloads refused). Restore job 66209141 FAILED by design;
  continuations 66209174/66209203 CANCELLED.
- exp22: obstacle margin .04 "TOO WIDE" (gap-6 corridor ~2 cm); kept as data point.
- exp26 (via STEERING): select-vs-gradient margin "corrected 2026-12-07".

## 19. Ambiguities / discrepancies found (for the caller)
- A1. exp15 §3: "Charles's 50-episode qf10 base: .74 / .26 / .50 / .20" — four numbers, task mapping not stated (8 tasks in the table; exp15 §4 gives LIBERO-10 #8 base .80).
- A2. Charles transport DSRL: exp15 §1 k5 .910 > k3 .896 > k0 .832 (3 seeds) vs §2 "at 6M env steps: k3 .885, k5 .868, k8 .823, k0 .793" (different metric/time point, not stated which).
- A3. Transport window midpoint: exp15 §2 "~6" (rule k*=4) vs §3 "transport 9.0 vs 13.6" (window vs null) — possibly different transport policies (td100 vs td20) or units; not resolved in the notes.
- A4. DP transport_mh seed 1 k0: gap-study table .51 (s1 = exp15 run) vs final "k0 .46/.38/.68 ... k2 ahead in s1"; the s1 label/value changes. Also input-matched seeds labelled s1-s3 while gap seeds are s1-s5.
- A5. td20 base: .17 (exp15) vs "base stoch .14" (exp17).
- A6. exp19 grid "swap" suite: base suite (object/goal/libero_10 swap) not named in exp19/exp21.
- A7. m1 g6 best gradient +.49 (exp21) vs +.50 (exp22 table); m2 g6 k6-7 +.34 (exp21) vs +.35 (exp22); aligned push-cal regret .146 (STEERING text) vs .149 (STEERING table).
- A8. S-group k0 seed 0 task 74: .11 (exp16 round 1 table) vs .12 (round 2 table).
- A9. exp21 labels the Avoid section "robomimic Avoid (fork)"; it is D3IL Avoid.
- A10. STEERING newer than exp19-22 notes; no direct numeric contradictions with them besides the restatements above; STEERING's exp20 numbers (can +.14 vs +.16; transport/td20 null) have no counterpart in exp_20 note (which ends before results).
- A11. Sampler-overhead figures differ by source/batch: IN_FLIGHT (A100) one guided step ~6 %, steps 0-4 27 %; exp19 grid k9 +4 %, all +52 % (median); exp21 redirect (batch 10) k9 +3 %, all +26 %;
  exp19 CPU k9 +17 %, all +173 %; libero_10 (exp24) k9 0.90-0.92x vs all 1.15x.
