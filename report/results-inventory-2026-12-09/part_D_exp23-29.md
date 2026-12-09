# Results inventory, part D: exp23 - exp29 (2026-12-05 .. 2026-12-08)

## Summary (coverage and key findings)
- **Coverage.** All quantitative results in exp_23 .. exp_29 plus figure data in figures/exp24, exp25_stoch_table.txt
  (broken, see 11.2), exp26, exp27, exp28, exp29. Models: Avoid m1/m2/m3 (12 policy x gap cells), robomimic can /
  square / transport / td20, and pi0.5 LIBERO (exp24 side study). Families: best-of-N (attractor, collision-aware
  margins .01-.06, DSRL critic -Q, MC critic of the frozen policy), gradient, hybrid, iterated select, DSRL (exp25),
  re-noise control (exp29), step-picking rules. Full k x N grids for every cell where notes or CSVs have them.
- **1. N x k law holds for every energy.** k0's select gain peaks at moderate N then collapses; the best step moves
  later with N. MC critic m1 g5 k0 +0.735 (N4) -> +0.030 (N64) while k4 keeps +0.718; collision-aware m2 g5 k0
  +.68 -> +.48 -> +.24 (N 16/32/64); can critic k0 .455 -> .155; transport best k 5 -> 8 -> 11 (N 8/16/32).
  Tallies: exp27 P1 6/6; exp26 15 of 16 critic runs (corrected from 17 of 18); exp28 3/3 tasks.
- **2. Energy alignment decides whether select helps.** Square: attractor 1/29 k<7 cells >= 0 vs MC success critic
  42/42, best +.405 (k4 N64; fresh-seed replicate +.308). m3 g5: attractor +.03 vs collision-aware (margin .04) +.71.
  MC critic of the frozen policy (no RL) is the best Avoid energy: m1 g5 +.743, m2 g5 +.785, m3 g5 +.815.
- **3. Step picking.** The frozen two-probe rule has regret .027 / .036 / .020 (attractor / aligned / margin .02
  prospective) and .010 on the MC critic (push-cal .051, k0 .097). push-cal alone fails under aligned energies (.146).
- **4. Negatives and controls.** Iterated select never beats one step at matched compute. DSRL's best step is
  task-independent (k0 ~ k2 > k4 >> k6, 6/6 cells); select does not predict it. Re-noise alone is +.255 of can's
  +.470 but only +.050 of square's +.405. pi0.5: k0 flip rate .045-.125, so select cannot redirect it.
- **5. Gradient regime.** Where gradient wins, one late step (k6-k7) matches all steps (m2 g8 k7 +.98; m3 g8 k7 +.65).
  Gradient on a learned critic is weak (<= +.37). The hybrid helps only where k7 alone works (m1 g6 +.59, m2 g8 +1.00).

## Conventions
- "gain" = paired difference in success vs the unsteered base on the same episode ids (Avoid: the cell's target-gap
  rate = task success of avoiding-m<g>). "a / b" or "a (b)" after a gain = gain / collision rate, unless stated.
- Steps k count from the noisiest (k0 = initial noise). Avoid, can, square: K = 8 (k0-k7). transport / td20: K = 20,
  grid k {0, 3, 5, 8, 11, 14, 16, 19}. pi0.5: k0-k9.
- `b<k>:<N>` = branch-and-select at step k with N candidates; `s<k1>-<k2>:<n>` = iterated select; `h<k>x<n>@k7:<lam>` =
  select then a k7 gradient step; `r<k>` = re-noise-only control; `k7`, `k6-7`, `all` = gradient guidance steps.
- Numbers are copied verbatim from the notes (short form, e.g. +.69) or from the figure CSV / TXT files (full precision,
  e.g. 0.4925). Anything I computed is labelled "derived".
- Status tags: FINAL; PRELIMINARY / PARTIAL (later superseded or completed); SUPERSEDED; CORRECTED (author's own
  correction quoted); ANECDOTAL (author says "not a result"); INVALID (measurement problem).
- Policy ids (per caller): m1 = avoid_d56, m2 = avoid_d57, m3 = avoid_d58 (DPPO pretrain checkpoints
  `avoid_d5{6,7,8}_r12_pre_diffusion_mlp_ta4_td20`, scripts/exp15/tasks.py).
- se: Avoid 400-episode cells se ~ .02-.03; robomimic 200-episode cells se ~ .04 (as stated in the notes).

---

# 1. D3IL Avoid, policy m1 (avoid_d56)

## 1.0 m1 policy-level diagnostic: commitment curve (exp22 data, plotted in exp24 `figures/exp24/commitment.csv`)
P(level-3 gap differs from base) after an energy-free re-noise at step k; 400 episodes per k. FINAL (exp22 data).

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| p_differs | 0.655 | 0.625 | 0.6225 | 0.565 | 0.5275 | 0.4225 | 0.2925 | 0.1175 |
| se | 0.0238 | 0.0242 | 0.0242 | 0.0248 | 0.025 | 0.0247 | 0.0227 | 0.0161 |

exp24 text: "m1: .66 -> .12 at k7".

## 1.1 m1, gap 5 (base .258; "support" .26)

### Best-of-N select

**exp24 "Iterated select, Avoid m1 gap 5" (job 66587748, 1 h 48 min). FINAL.** 400 eps/cell, se ~ .025, compute =
total denoising passes (S x n vs N).

| compute | best one-step b | best two-stage s | three-stage |
|---|---|---|---|
| 4 | +.690 (N=4, k2) | +.657 (s2-3:2) | - |
| 8 | +.690 (N=4) / +.685 (N=8, k5) | +.688 (s4-5:4) | - |
| 12 | +.675 (N=12) | - | s1-3-6:4 +.520 (coll .22), s2-4-6:4 +.590 (coll .15) |
| 16 | +.660 (N=16, k5) | +.660 (s5-7:8) | - |

- Best first step of the two-stage select: k2 / k4 / k5 for n = 2 / 4 / 8. Caveat in notes: gap 5 near ceiling (about
  .95 target rate reachable).
- Gate 66587673 (this cell, batch 16): one-event parity max |diff| 0 at every k; s<k>:8 == b<k>:8 (diff 0) at k 0/4/7;
  first-chunk E/E0 0.976 for s1-5:4 vs 0.978 after its first stage. Wall time per call: b2:4 13.0 ms, b2:8 17.8 ms,
  s2-6:4 27.5 ms, s1-3-6:4 41.1 ms.

**exp24 "Collision-aware select N-scan, Avoid m1 gap 5" (exp22 job 66586319, 36 min). FINAL.** Obstacle w 100; base .258;
400 eps; best cell per N (gain / collisions).

| energy | N=2 best | N=16 best | N=32 best |
|---|---|---|---|
| attractor only (exp21) | k0 +.52 | k5 +.66 | k6 +.63 |
| + obstacle, margin .01 | k0 +.53 / .19 | k5 +.68 / .06 | k6 +.63 / .11 |
| + obstacle, margin .04 | k0 +.38 / .28 | k3-4 +.72 / .02-.03 | k4 +.71 / .03 |

**exp24 margin sweep at N=16 (`figures/exp24/margin_sweep.csv`). FINAL.**

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 (attractor) | 5 | 0.66 | 0.0825 | -0.185 | 0.9275 |
| .01 | 5 | 0.6825 | 0.06 | -0.1825 | 0.925 |
| .02 | 4 | 0.715 | 0.0275 | -0.1275 | 0.87 |
| .04 | 3 | 0.7175 | 0.025 | -0.0375 | 0.78 |

Notes' table: best k m=0 -> .04: k5 -> k3; best gain +.66 -> +.72; k0 gain -.19 -> -.04; k0 collisions .93 -> .78.

**exp24 prospective margin .02 truth (jobs 66670336 / 66670348 / 66670351). FINAL.** N=8 best k3 +.72/.02; N=16 best
k4 +.72/.03; N=16 k0 -.13.

**exp24 seed-1 replicate (seed1b jobs 66800201 / 66800210 / 66800214).** Only pooled regrets reported for m1 g5 (see
section 4).

**exp26 learned value E = -Q (DSRL critics, seed-1, avoiding-m5).** FINAL. Summary row ("Final results", 400 eps,
seed 0 rollouts):

| critic | k0 at its peak | k0 at N=64 | best at N=4 | best at N=64 | best overall |
|---|---|---|---|---|---|
| DSRL-k0 | +.54 (N=4) | +.51 (.19) | k0 +.54 | k3 +.72 (.01) | k3 +.72 |
| DSRL-k6 | +.56 (N=4) | +.23 (.51) | k1 +.61 | k4 +.66 (.08) | k1 / k4 +.70 |

- Irregularity noted: DSRL-k0 critic, k0 dips at N=16 (+.30, se .03), recovers to +.51 at N=64.
- Critic-seed replicate (e26-m1s2), k0 gain at N = 2/4/8/16/32/64 (collisions at N=64); best step N=2 -> N=64; best:
  - DSRL k0, seed 1: .29 .54 .47 .30 .42 .51 (.19); k0 -> k3; +.72
  - DSRL k0, seed 2: .17 .28 .45 .60 .55 .52 (.23); k0 -> k1; +.60
  - DSRL k6, seed 1: .34 .56 .40 .14 .15 .23 (.51); k0 -> k4; +.70
  - DSRL k6, seed 2: .33 .61 .61 .46 .24 -.01 (.75); k0 -> k4; +.71

Full grid, DSRL-k0 critic (`figures/exp26/value_nk.csv`; 400 eps/cell; gain vs base (collision rate)):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.2925 (0.1525) | 0.535 (0.0625) | 0.465 (0.07) | 0.3025 (0.1075) | 0.4175 (0.1525) | 0.505 (0.1925) |
| k1 | 0.225 (0.1475) | 0.505 (0.0475) | 0.655 (0.01) | 0.64 (0.0125) | 0.5725 (0.0475) | 0.6075 (0.09) |
| k2 | 0.1975 (0.17) | 0.4725 (0.0525) | 0.625 (0.015) | 0.69 (0.0125) | 0.705 (0.0125) | 0.6825 (0.0475) |
| k3 | 0.1725 (0.195) | 0.42 (0.0625) | 0.565 (0.015) | 0.6675 (0.005) | 0.71 (0.0075) | 0.72 (0.0125) |
| k4 | 0.1275 (0.2475) | 0.325 (0.1175) | 0.46 (0.055) | 0.5875 (0.04) | 0.6525 (0.0175) | 0.6875 (0.01) |
| k5 | 0.085 (0.2825) | 0.205 (0.195) | 0.2975 (0.1375) | 0.385 (0.1) | 0.475 (0.065) | 0.5425 (0.025) |
| k6 | 0.02 (0.325) | 0.0725 (0.2775) | 0.095 (0.27) | 0.155 (0.195) | 0.22 (0.175) | 0.23 (0.1475) |
| k7 | 0.005 (0.37) | 0.025 (0.34) | 0.0375 (0.325) | 0.0325 (0.3325) | 0.045 (0.3125) | 0.06 (0.295) |

Full grid, DSRL-k6 critic (same source):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.3425 (0.165) | 0.5625 (0.13) | 0.4 (0.3425) | 0.14 (0.6025) | 0.1525 (0.59) | 0.2325 (0.51) |
| k1 | 0.3125 (0.13) | 0.6075 (0.03) | 0.6975 (0.04) | 0.6125 (0.1275) | 0.45 (0.2925) | 0.2725 (0.47) |
| k2 | 0.2875 (0.1575) | 0.6 (0.035) | 0.695 (0.0375) | 0.6525 (0.09) | 0.5625 (0.18) | 0.39 (0.3525) |
| k3 | 0.2575 (0.1975) | 0.54 (0.065) | 0.6875 (0.02) | 0.6875 (0.0525) | 0.62 (0.1225) | 0.5225 (0.22) |
| k4 | 0.175 (0.2325) | 0.425 (0.115) | 0.605 (0.05) | 0.695 (0.03) | 0.68 (0.0575) | 0.66 (0.0825) |
| k5 | 0.13 (0.2875) | 0.28 (0.2) | 0.4525 (0.1025) | 0.5975 (0.07) | 0.675 (0.0375) | 0.6575 (0.0575) |
| k6 | 0.065 (0.305) | 0.12 (0.285) | 0.2025 (0.2325) | 0.2925 (0.1975) | 0.36 (0.1725) | 0.445 (0.1175) |
| k7 | 0.0075 (0.38) | 0.045 (0.325) | 0.0475 (0.325) | 0.0625 (0.3225) | 0.0675 (0.305) | 0.0925 (0.2825) |

**exp27 Monte-Carlo critic of the frozen policy (no RL), E = -(mean - beta*std) logit. FINAL.** Critic: 4,000 base
episodes of m1 (73,828 chunks; modes 5-8 .22/.37/0/0, collisions .41); m1 g5 critic val AUC .877 (BCE .289 vs constant
.499). Grid jobs 2.1-3.0 h each (m1_g5 66933429).

Summary row (notes): best MC beta0 +.743 (k3, N8); best MC beta1 +.743; best DSRL critic (exp26) +.720; k0 gain
N2 -> peak -> N64 (beta0) .58 -> .74 -> .03; best k at N2 / N64: 0 / 4; k0@N64 beta0 / beta1 / DSRL-k0 critic
+.03 / +.33 / +.51. `summary.txt`: collisions at best 0.000; checks P1 True, P2 True, P3 True, P4 True.

Full grid beta = 0 (`figures/exp27/exp27.csv`; gain (collision)):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.575 (0.1425) | 0.735 (0.0075) | 0.695 (0.0475) | 0.6025 (0.14) | 0.3425 (0.4) | 0.03 (0.7125) |
| k1 | 0.5125 (0.195) | 0.735 (0.0075) | 0.7375 (0.005) | 0.7325 (0.01) | 0.7125 (0.03) | 0.6275 (0.115) |
| k2 | 0.47 (0.225) | 0.7225 (0.02) | 0.74 (0.0025) | 0.735 (0.0075) | 0.715 (0.0275) | 0.64 (0.1025) |
| k3 | 0.41 (0.255) | 0.7075 (0.035) | 0.7425 (0.0) | 0.74 (0.0025) | 0.715 (0.0275) | 0.675 (0.0675) |
| k4 | 0.345 (0.2875) | 0.665 (0.0725) | 0.74 (0.0025) | 0.7375 (0.005) | 0.73 (0.0125) | 0.7175 (0.025) |
| k5 | 0.2475 (0.3525) | 0.525 (0.1825) | 0.6925 (0.05) | 0.72 (0.0225) | 0.725 (0.0175) | 0.7075 (0.035) |
| k6 | 0.1475 (0.3425) | 0.3175 (0.31) | 0.4525 (0.26) | 0.5975 (0.1325) | 0.64 (0.1) | 0.685 (0.0575) |
| k7 | 0.0375 (0.385) | 0.085 (0.3675) | 0.13 (0.3575) | 0.1625 (0.3625) | 0.205 (0.3475) | 0.2375 (0.3525) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.5775 (0.14) | 0.7325 (0.01) | 0.72 (0.0225) | 0.6775 (0.065) | 0.575 (0.1675) | 0.3325 (0.41) |
| k1 | 0.5125 (0.195) | 0.735 (0.0075) | 0.7375 (0.005) | 0.735 (0.0075) | 0.73 (0.0125) | 0.72 (0.0225) |
| k2 | 0.465 (0.235) | 0.7275 (0.015) | 0.7425 (0.0) | 0.7375 (0.005) | 0.735 (0.0075) | 0.715 (0.0275) |
| k3 | 0.41 (0.26) | 0.7 (0.0425) | 0.7425 (0.0) | 0.74 (0.0025) | 0.735 (0.0075) | 0.7225 (0.02) |
| k4 | 0.3475 (0.2875) | 0.655 (0.0775) | 0.735 (0.0075) | 0.74 (0.0025) | 0.735 (0.0075) | 0.725 (0.0175) |
| k5 | 0.2525 (0.3375) | 0.53 (0.17) | 0.6775 (0.065) | 0.72 (0.0225) | 0.7325 (0.01) | 0.72 (0.0225) |
| k6 | 0.15 (0.335) | 0.2925 (0.3375) | 0.4375 (0.2725) | 0.6 (0.1325) | 0.6425 (0.095) | 0.6825 (0.06) |
| k7 | 0.0475 (0.37) | 0.0775 (0.3775) | 0.125 (0.36) | 0.155 (0.3725) | 0.2025 (0.355) | 0.24 (0.35) |

**exp27b probe rule on the MC critic (`figures/exp27/probe_rule_n16.txt`, `_n32.txt`). FINAL.** m1 g5: probe says
exploitable -> push-cal. Best k (held-out episodes 50-399) vs probe pick: N2 best k0 probe k0; N4 best k0 probe k2;
N8 best k2 probe k4; N16 best k3 probe k5; N32 (extension) best k4 probe k5.

**exp28 "Partial read at 18:00" (PRELIMINARY, superseded by exp27 final grid):** "m1 g5 b3:8 1.000 (base .258)";
"k0 already falls with N (m1 g5: .993 at N4 -> .600 at N32)" (success rates).

### Gradient guidance
- exp24 regime table: best gradient +.28 (k3, collisions .44) (attractor energy, exp21 data).
- exp26 gradient with E = -Q (all 6 runs done 05:20), best gain over the 3 disp targets .002/.004/.008:
  - critic DSRL k0: best single step k7 +.29 (.18); k7 +.29; all +.19.
  - critic DSRL k6: best single step k7 +.20; k7 +.20; all +.33 (.22).

### Hybrid (select then k7 gradient; exp24 job 66626083, 50 min). FINAL.
- k7 step alone crashes at every lambda (collisions .93-1.00; gain -.19 to -.26).
- Hybrid: every cell -.21 to -.26 with collisions .95-1.00.
- 8-cell table row: select alone +.69 (winner); k7 gradient alone "crashes (-.19 to -.26)"; hybrid "crashes".

### RL on the noise (DSRL, exp25; env avoiding-m5 with policy m1)
- exp15 reference (quoted in exp25): k2-k4 reached 1.0 at 12k env steps, k0 at 28k, k6 capped at .8-.9 (GPU, 3 seeds
  for k0 / k3 / k6).
- exp25 gate 66801315 (27 min, 4 runs x 6k env steps): det success after 6k: k0 1.0, k3 1.0, k6 .4.
- Prediction table (written before runs): base target rate .26; window rule k* 3; aligned select best k (N=16,
  margin .04) 3; attractor select best k 5.
- Result (stochastic success at 8k env steps, mean of 2 seeds, 100-episode stochastic evals): k0 1.00, k2 .94, k4 .82,
  k6 .34. Window rule k3; aligned select k3. FINAL (with measurement caveats in section 11).
- Stability: m1 g5 k0 seed 1 collapsed at the 12k eval and "stays at 0 at 15k".

### Diagnostics / estimators
- exp23b: Avoid calibration r* = 0.656 taken "from m1 gap 5 N=4"; r* from m1 g5 N8 = .54 gives can regret .022.
- exp25 reward-swap was not run on m1 g5.

## 1.2 m1, gap 6 (base .355; "support" .355)

### Best-of-N select

**exp24 "Iterated select, Avoid m1 gap 6" (job 66587750, 1 h 13 min). FINAL.**

| compute | best one-step b | best two-stage s | three-stage |
|---|---|---|---|
| 4 | +.465 (N=4, k2) | +.435 (s1-2:2) | - |
| 8 | +.492 (N=8, k4) | +.485 (s3-5:4) | - |
| 12 | +.453 (N=12) | - | s1-3-6:4 +.335 (coll .31), s2-4-6:4 +.410 (.23) |
| 16 | +.422 (N=16, k4) | +.468 (s4-7:8) | - |

- Two stages at 16 passes (+.468) stay below the best one-step select at half the cost (N=8, +.492).

**exp24 aligned-energy test, m1 g6 (job 66635163, 1 h 52 min). FINAL.** Prediction written before: best k at N=16
moves earlier than k4. Notes' table (best per N, gain / collisions):

| energy | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|
| attractor only | k1 +.37 | k2 +.46 | k4 +.49 / .14 | k4 +.42 / .22 | k5 +.38 |
| + obstacle, margin .04 | k1 +.28 | k1 +.48 | k2 +.56 / .07 | k2 +.59 / .05 | - |
| + obstacle, margin .06 | k2 +.11 | k1 +.12 | k1 +.22 | k1 +.26 / .28 | - |

Verdict: prediction holds (N=16 optimum k4 -> k2). Margin .06 "too wide on m1 g6: it closes the corridor of gap 6".

Full grids (`figures/exp24/aligned_nk.csv`, gain only; base 0.355). Attractor only:

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.3 | 0.1325 | -0.115 | 0.0625 |
| k1 | 0.37 | 0.4525 | 0.2975 | -0.055 |
| k2 | 0.3425 | 0.465 | 0.385 | 0.155 |
| k3 | 0.2825 | 0.4375 | 0.46 | 0.285 |
| k4 | 0.21 | 0.365 | 0.4925 | 0.4225 |
| k5 | 0.13 | 0.2525 | 0.355 | 0.4025 |
| k6 | 0.065 | 0.1475 | 0.1775 | 0.24 |
| k7 | 0.04 | 0.06 | 0.0725 | 0.09 |

Collision-aware (obstacle w 100, margin .04):

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.25 | 0.3975 | 0.365 | 0.415 |
| k1 | 0.2825 | 0.4825 | 0.5475 | 0.5025 |
| k2 | 0.25 | 0.415 | 0.56 | 0.5875 |
| k3 | 0.19 | 0.345 | 0.5 | 0.5825 |
| k4 | 0.1025 | 0.24 | 0.415 | 0.51 |
| k5 | 0.0625 | 0.1375 | 0.2525 | 0.3175 |
| k6 | 0.045 | 0.06 | 0.11 | 0.14 |
| k7 | 0.0225 | 0.0275 | 0.045 | 0.0475 |

**exp24 margin sweep at N=16 (`margin_sweep.csv`). FINAL.**

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 | 4 | 0.4225 | 0.2225 | 0.0625 | 0.5825 |
| .02 | 4 | 0.6225 | 0.0225 | 0.2575 | 0.3875 |
| .04 | 2 | 0.5875 | 0.0525 | 0.415 | 0.225 |
| .06 | 1 | 0.2575 | 0.285 | 0.1025 | 0.2575 |

Notes: best k k4 -> k2; best gain +.42 -> +.59; k0 gain +.06 -> +.42; k0 collisions .58 -> .23 (m = 0 -> .04);
"m = .06 over-penalises on m1 g6 (best +.26, collisions .29)".

**exp24 margin .02 truth (prospective).** N=8 best k3 +.62/.02; N=16 best k4 +.62/.02; N=16 k0 +.26.

**exp24 seed-1 replicate (jobs 66670511 / 66670525 / 66670565). FINAL.**
- attractor: best k at N = 2/4/8/16 (seed 1) k0 / k2 / k3 / k5; N=16 best gain +.37 (seed 1) vs +.42 (seed 0).
- aligned (margin .04): k1 / k1 / k2 / k3; +.57/.04 vs +.59/.05.

**exp24 large N (largeN jobs 66800128 / 66800142 / 66800175). FINAL.** Gain (collisions) at the best k:
- aligned: N=16 k2 +.59; N=32 k3 +.59 (.05); N=64 k4 +.61 (.04); k0 at N=16 -> 32 -> 64: +.42 -> +.54 -> +.59.
- attractor: N=16 k4 +.42; N=32 k5 +.38 (.27); N=64 k6 +.32 (.32).
- Prediction ("aligned gain saturates at k0-k1") reported FAILED overall (driven by m2 g5 / m3 g5; on m1 g6 k0 keeps
  rising to N=64 but the best step moves k2 -> k4).

**exp26 learned value -Q, second gap (seed-1 critics; e26-m1g6 66872979, resumed after 09:32 outage, done 13:14-13:47).
FINAL.** k0 gain at N = 2/4/8/16/32/64 (collisions at N=64):
- DSRL k0 critic: .30 .53 .57 .52 .39 .26 (.38)
- DSRL k6 critic: .38 .44 .40 .34 .20 .05 (.59)
- best (k0 / k6 critic): +.63 / +.60; collision-aware best +.59-.61.
- Partial read during outage (PRELIMINARY): "m1 g6 and m3 g8 follow predictions 1 and 3".

Full grid, DSRL-k0 critic (`figures/exp26/value_nk_second.csv`; gain (collision)):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.305 (0.145) | 0.525 (0.045) | 0.5675 (0.0625) | 0.52 (0.1225) | 0.3875 (0.255) | 0.2625 (0.3825) |
| k1 | 0.34 (0.1175) | 0.5225 (0.05) | 0.6175 (0.0225) | 0.6275 (0.0175) | 0.585 (0.06) | 0.5925 (0.0525) |
| k2 | 0.29 (0.1575) | 0.5 (0.035) | 0.61 (0.025) | 0.62 (0.0175) | 0.61 (0.035) | 0.6025 (0.0425) |
| k3 | 0.2425 (0.1875) | 0.455 (0.0875) | 0.5725 (0.02) | 0.6125 (0.0175) | 0.6225 (0.0225) | 0.6175 (0.0275) |
| k4 | 0.16 (0.2275) | 0.3675 (0.095) | 0.5075 (0.0375) | 0.5575 (0.03) | 0.61 (0.015) | 0.6025 (0.0325) |
| k5 | 0.075 (0.29) | 0.2025 (0.1775) | 0.3075 (0.115) | 0.4225 (0.0775) | 0.47 (0.0625) | 0.5175 (0.06) |
| k6 | 0.045 (0.3025) | 0.105 (0.24) | 0.1275 (0.225) | 0.19 (0.15) | 0.2025 (0.1675) | 0.25 (0.1475) |
| k7 | 0.0125 (0.385) | 0.0275 (0.3575) | 0.035 (0.335) | 0.045 (0.3275) | 0.035 (0.3325) | 0.0525 (0.3325) |

Full grid, DSRL-k6 critic:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.3775 (0.1675) | 0.4375 (0.185) | 0.4025 (0.2425) | 0.34 (0.305) | 0.195 (0.45) | 0.05 (0.595) |
| k1 | 0.35 (0.16) | 0.535 (0.0875) | 0.5725 (0.0725) | 0.585 (0.06) | 0.58 (0.065) | 0.5325 (0.1125) |
| k2 | 0.35 (0.1825) | 0.53 (0.08) | 0.595 (0.05) | 0.5975 (0.0475) | 0.595 (0.05) | 0.57 (0.075) |
| k3 | 0.3025 (0.2025) | 0.49 (0.1075) | 0.5925 (0.0425) | 0.605 (0.0375) | 0.6025 (0.0425) | 0.605 (0.04) |
| k4 | 0.2325 (0.2325) | 0.44 (0.11) | 0.55 (0.0725) | 0.595 (0.03) | 0.605 (0.0375) | 0.6 (0.045) |
| k5 | 0.1175 (0.2975) | 0.26 (0.2325) | 0.39 (0.14) | 0.485 (0.0725) | 0.545 (0.0575) | 0.57 (0.0525) |
| k6 | 0.0525 (0.3375) | 0.1275 (0.3025) | 0.21 (0.2475) | 0.27 (0.215) | 0.3275 (0.18) | 0.385 (0.1275) |
| k7 | 0.0225 (0.3725) | 0.045 (0.3625) | 0.0475 (0.3675) | 0.07 (0.3425) | 0.105 (0.2975) | 0.11 (0.305) |

**exp27 MC critic (m1 g6 critic val AUC .867, BCE .398 vs constant .682; job 66933481). FINAL.** Summary row: best MC
beta0 +.642 (k5, N32); best beta1 +.637; best DSRL critic +.627 (`summary.txt`: DSRL best k1 N16); k0 gain N2 -> peak
-> N64 .49 -> .58 -> .19; best k at N2 / N64: 1 / 5; k0@N64 beta0 / beta1 / DSRL-k0 critic +.19 / +.47 / +.26
(`summary.txt`: +0.190 / +0.465 / +0.263); collisions at best 0.003; checks P1-P4 all True.
exp27b probe: "exploitable -> push-cal"; N2 best k1 probe k0; N4 best k2 probe k2; N8 best k3 probe k4; N16 best k3
probe k5; N32 best k5 probe k5.

Full grid beta = 0 (`exp27.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.49 (0.14) | 0.58 (0.0675) | 0.555 (0.09) | 0.525 (0.125) | 0.42 (0.26) | 0.19 (0.5325) |
| k1 | 0.5225 (0.1125) | 0.61 (0.035) | 0.62 (0.025) | 0.6225 (0.0225) | 0.605 (0.05) | 0.555 (0.14) |
| k2 | 0.49 (0.1275) | 0.615 (0.03) | 0.6275 (0.0175) | 0.6075 (0.0375) | 0.615 (0.0375) | 0.59 (0.0675) |
| k3 | 0.4625 (0.1475) | 0.62 (0.025) | 0.6375 (0.01) | 0.6325 (0.0175) | 0.625 (0.0225) | 0.6225 (0.0325) |
| k4 | 0.3925 (0.2) | 0.595 (0.05) | 0.6325 (0.0125) | 0.6375 (0.01) | 0.6275 (0.02) | 0.6375 (0.015) |
| k5 | 0.2825 (0.28) | 0.5025 (0.125) | 0.585 (0.0625) | 0.625 (0.02) | 0.6425 (0.0025) | 0.64 (0.0125) |
| k6 | 0.1625 (0.3525) | 0.3225 (0.25) | 0.43 (0.19) | 0.4725 (0.1625) | 0.5325 (0.1125) | 0.5775 (0.07) |
| k7 | 0.055 (0.3775) | 0.1075 (0.3675) | 0.15 (0.3575) | 0.1975 (0.3225) | 0.2275 (0.3075) | 0.2525 (0.3025) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.5125 (0.1175) | 0.5725 (0.075) | 0.555 (0.09) | 0.5575 (0.0925) | 0.5425 (0.14) | 0.465 (0.2675) |
| k1 | 0.5225 (0.105) | 0.615 (0.03) | 0.62 (0.025) | 0.6225 (0.025) | 0.6275 (0.035) | 0.62 (0.0675) |
| k2 | 0.495 (0.12) | 0.62 (0.025) | 0.6275 (0.02) | 0.63 (0.015) | 0.6225 (0.025) | 0.625 (0.04) |
| k3 | 0.4575 (0.1525) | 0.62 (0.025) | 0.6275 (0.0175) | 0.63 (0.0175) | 0.6225 (0.0225) | 0.61 (0.0475) |
| k4 | 0.385 (0.21) | 0.595 (0.05) | 0.6325 (0.0125) | 0.63 (0.015) | 0.625 (0.025) | 0.6275 (0.02) |
| k5 | 0.2825 (0.2725) | 0.51 (0.125) | 0.595 (0.05) | 0.6325 (0.015) | 0.635 (0.01) | 0.6375 (0.01) |
| k6 | 0.16 (0.365) | 0.3175 (0.2525) | 0.4275 (0.1975) | 0.4725 (0.17) | 0.535 (0.1075) | 0.5675 (0.0775) |
| k7 | 0.0675 (0.37) | 0.1075 (0.37) | 0.1475 (0.3675) | 0.185 (0.3325) | 0.2175 (0.315) | 0.24 (0.315) |

### Gradient guidance
- exp24 regime table: best gradient +.50 (k7, collisions .15); select +.49; verdict "tie"; rule prediction "select ~".
  (The 8-cell hybrid table lists the k7 step as "+.49 / .15"; `cost_gain.csv` has k7:5960 gain 0.495, coll 0.15.)
- exp24 gradient under the aligned energy (grad_aligned_1, done 2026-12-07 01:30): best +.42 (all), "k7 lower"; vs
  attractor +.50 (k7). "The collision term never helps the gradient family (m1 g6 is worse: +.42 vs +.50)."

### Hybrid
- exp24 (job 66626083): h1x8@k7 at the middle lambda +.59 / .06 (beats both parts). At the large lambda every (k, n)
  gives +.51 to +.57 with collisions .07-.13. Parts at the middle lambda: select b1:8 +.30, k7 alone +.01 / .63.
- 8-cell table: select alone +.49; k7 gradient alone +.49 / .15; hybrid best +.59 / .06.
- Hybrid under the aligned energy (hybrid_aligned): +.61 (h0x16), equal to aligned select +.61 (b4:64).

### Cost vs gain (exp24 `figures/exp24/cost_gain.csv`, panel "m1 gap 6, attractor energy"; NFE counting "ideal",
PENDING: a branch at k adds 8-k evaluations, a backward pass counts as 2)
- Notes: the k7 gradient step reaches +.49 at 10 NFE; select and iterated select reach +.48-.49 only at 32-33 NFE;
  the hybrid reaches +.57 at 20 NFE.
- Best row per family (derived: max gain over CSV rows): gradient k7:5960, NFE 10, 0.495 (coll 0.15); iterated select
  s3-5:4, NFE 32, 0.485 (0.165), wall x base 3.1347; select b4:8, NFE 36, 0.4925 (0.145), wall x base 2.4558;
  select + k7 gradient h1x8@k7:3000, NFE 60, 0.59 (0.055).

### RL on the noise (DSRL, exp25; avoiding-m6 with m1)
- exp25 gate: after 6k env steps, m1 g6 k3 det success 1.0.
- Prediction table: base .36; window rule k3; aligned select N=16 best k2 (seed 1: 3); attractor k4 (seed 1: 5).
- Result (stochastic success at 8k, mean of 2 seeds): k0 1.00, k2 .98, k4 .90, k6 .56.
- Part 2 reward swap (seed 1 only; stochastic success at 8k / 12k / 15k):

| reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | .35 / 0 / 0 | .01 / .57 / .73 | .23 / .80 / 1.00 | .45 / .40 / .56 |
| collision-aware | .35 / 0 / 0 | 0 / .67 / .54 | .30 / .79 / .90 | .43 / .53 / .42 |

  Prediction ("attractor reward -> later best step; collision-aware -> early") "supported only on m1 g6" (k4 best with
  the energy reward), but "the collision-aware reward does not fix the early steps on m1 g6, contrary to the
  prediction". One seed: "suggestive at most".

### Diagnostics
- exp23b: Avoid cell m1 g6 N4 r* = .67 gives can regret .008.

## 1.3 m1, gap 7 (support 0)
- exp24 regime table (exp21 data): best select 0; best gradient +.83 (k7, collisions .18); winner gradient; rule
  gradient (correct).
- exp24 hybrid (job 66626103, 46 min): hybrid best +.91 / .09 (h1x8) vs k7 alone +.83 / .18; select alone 0.

## 1.4 m1, gap 8 (support 0)
- exp24 regime table: best select 0; best gradient 0; winner none; rule "-". Notes: "m1 g8, where nothing worked at the
  same targets" (disp .002 / .004 / .008).

---

# 2. D3IL Avoid, policy m2 (avoid_d57)

## 2.0 m2 commitment curve (exp22 data, `figures/exp24/commitment.csv`; 400 eps per k)

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| p_differs | 0.6475 | 0.615 | 0.62 | 0.5925 | 0.515 | 0.4475 | 0.285 | 0.135 |
| se | 0.0239 | 0.0243 | 0.0243 | 0.0246 | 0.025 | 0.0249 | 0.0226 | 0.0171 |

exp24 text: "m2: .65 -> .14". Per-policy D* (exp22 calibration, used by push-cal): m2 2.658e-3.

## 2.1 m2, gap 5 (base .21; aligned_nk.csv base 0.2125; exp25 lists ".18-.21")

### Best-of-N select

**exp24 aligned-energy test, m2 g5 (job 66635159, 1 h 41 min): "prediction CONFIRMED". FINAL.** Best per N
(gain / collisions):

| energy | N=2 | N=4 | N=8 | N=16 | N=16 at k0 |
|---|---|---|---|---|---|
| attractor only (exp21) | k0 +.27 | k0 +.47 | k3 +.62 / .14 | k4 +.61 / .16 | +.09 |
| + obstacle, margin .04 | k0 +.24 | k0 +.43 | k0 +.62 / .08 | k1 +.70 / .04 (k0 +.68) | +.68 |
| + obstacle, margin .06 | k0 +.24 | k0 +.39 | k1 +.47 | k1 +.65 / .05 | +.47 |

Full grids (`aligned_nk.csv`, gain only). Attractor only:

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.27 | 0.475 | 0.3875 | 0.09 |
| k1 | 0.2175 | 0.44 | 0.5625 | 0.4075 |
| k2 | 0.2025 | 0.4375 | 0.6075 | 0.5475 |
| k3 | 0.145 | 0.3725 | 0.62 | 0.5975 |
| k4 | 0.1225 | 0.2925 | 0.545 | 0.615 |
| k5 | 0.06 | 0.1725 | 0.33 | 0.5125 |
| k6 | 0.02 | 0.0675 | 0.1225 | 0.21 |
| k7 | 0.005 | -0.0075 | 0.0 | 0.01 |

Collision-aware (margin .04):

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.2375 | 0.43 | 0.62 | 0.68 |
| k1 | 0.1525 | 0.315 | 0.4925 | 0.705 |
| k2 | 0.1525 | 0.2525 | 0.4375 | 0.655 |
| k3 | 0.0925 | 0.2125 | 0.42 | 0.65 |
| k4 | 0.07 | 0.165 | 0.27 | 0.515 |
| k5 | 0.0375 | 0.0725 | 0.125 | 0.2625 |
| k6 | 0.01 | 0.035 | 0.07 | 0.1175 |
| k7 | -0.0025 | -0.0275 | -0.0125 | -0.0125 |

**exp24 margin sweep at N=16 (`margin_sweep.csv`). FINAL.**

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 | 4 | 0.615 | 0.16 | 0.09 | 0.6975 |
| .02 | 2 | 0.755 | 0.0325 | 0.5875 | 0.1925 |
| .04 | 1 | 0.705 | 0.035 | 0.68 | 0.09 |
| .06 | 1 | 0.6525 | 0.0525 | 0.475 | 0.2475 |

Notes: k4 -> k1; +.62 -> +.71; k0 +.09 -> +.68; k0 collisions .70 -> .09; ".06 over-penalises ... slightly on m2 g5
(+.65)".

**exp24 margin .02 truth.** N=8 best k0 +.65/.11; N=16 best k2 +.76/.03; N=16 k0 +.59.

**exp24 seed-1 replicate. FINAL.** attractor: best k k0 / k0 / k2 / k4 (N 2/4/8/16), N=16 best +.63 (seed 1) vs +.61
(seed 0); aligned: k0 / k0 / k0 / k1, +.72/.04 vs +.70/.04.

**exp24 large N. FINAL.**
- aligned: N=16 k1 +.71; N=32 k2 +.77 (.01); N=64 k3 +.78 (.00); k0 at N 16 -> 32 -> 64: +.68 -> +.48 -> +.24
  (collisions .09 -> .31 -> .55).
- attractor: N=16 k4 +.62; N=32 k5 +.55 (.21); N=64 k5 +.51 (.28); k0 -.08 -> -.18 at N=32 / 64.

**exp26 cross-energy summary (`figures/exp26/energy_law.csv`, m2 g5; seed 0, same 400 eps). FINAL.**

| energy | N | best k | best gain | k0 gain | k0 collision |
|---|---|---|---|---|---|
| attractor | 2 | 0 | 0.27 | 0.27 | 0.2525 |
| attractor | 4 | 0 | 0.475 | 0.475 | 0.26 |
| attractor | 8 | 3 | 0.62 | 0.3875 | 0.3875 |
| attractor | 16 | 4 | 0.615 | 0.09 | 0.6975 |
| attractor | 32 | 5 | 0.55 | -0.0825 | 0.87 |
| attractor | 64 | 5 | 0.5125 | -0.18 | 0.9675 |
| collision-aware | 2 | 0 | 0.2375 | 0.2375 | 0.205 |
| collision-aware | 4 | 0 | 0.43 | 0.43 | 0.1575 |
| collision-aware | 8 | 0 | 0.62 | 0.62 | 0.0775 |
| collision-aware | 16 | 1 | 0.705 | 0.68 | 0.09 |
| collision-aware | 32 | 2 | 0.7675 | 0.4775 | 0.31 |
| collision-aware | 64 | 3 | 0.78 | 0.2375 | 0.55 |
| -Q (DSRL k0) | 2 | 1 | 0.3275 | 0.305 | 0.2325 |
| -Q (DSRL k0) | 4 | 0 | 0.575 | 0.575 | 0.1375 |
| -Q (DSRL k0) | 8 | 2 | 0.6075 | 0.56 | 0.1875 |
| -Q (DSRL k0) | 16 | 2 | 0.54 | 0.535 | 0.2425 |
| -Q (DSRL k0) | 32 | 1 | 0.405 | 0.3525 | 0.43 |
| -Q (DSRL k0) | 64 | 1 | 0.275 | 0.27 | 0.5175 |
| -Q (DSRL k6) | 2 | 1 | 0.3375 | 0.3225 | 0.1425 |
| -Q (DSRL k6) | 4 | 1 | 0.6675 | 0.66 | 0.0625 |
| -Q (DSRL k6) | 8 | 1 | 0.7625 | 0.6975 | 0.0825 |
| -Q (DSRL k6) | 16 | 1 | 0.76 | 0.6775 | 0.1075 |
| -Q (DSRL k6) | 32 | 3 | 0.755 | 0.6375 | 0.1475 |
| -Q (DSRL k6) | 64 | 2 | 0.7675 | 0.5375 | 0.25 |

Notes: k0's gain peaks then falls in all 8 (energy, cell) curves (m2 g5 + m3 g5); peak N orders the energies:
attractor N = 2-4, learned -Q N = 4-8, collision-aware N = 16 (+.68 on m2), then .24 at N=64.

**exp26 learned value -Q (seed-1 critics; e26-m1q0/m2q6 etc.). FINAL.** Summary row:

| critic | k0 at its peak | k0 at N=64 | best at N=4 | best at N=64 | best overall |
|---|---|---|---|---|---|
| DSRL-k0 | +.57 (N=4) | +.27 (.52) | k0-k1 +.57 | k1 +.28 (.51) | k2 +.61 (N=8) |
| DSRL-k6 | +.70 (N=8) | +.54 (.25) | k1 +.67 | k2 +.77 (.02) | k2 +.77 |

- Prediction 2 (narrow k6 critic exploited sooner) REVERSED on m2 (.57 -> .27 for k0 critic vs .70 -> .54 for k6).
- Critic-seed replicate (e26-m2s2), k0 gain at N = 2/4/8/16/32/64 (collisions at N=64); best step N=2 -> N=64; best:
  - DSRL k0, seed 1: .30 .57 .56 .54 .35 .27 (.52); k1 -> k1; +.61
  - DSRL k0, seed 2: .33 .63 .64 .52 .32 .18 (.60); k1 -> k3; +.76
  - DSRL k6, seed 1: .32 .66 .70 .68 .64 .54 (.25); k1 -> k2; +.77
  - DSRL k6, seed 2: .28 .49 .61 .60 .44 .24 (.54); k0 -> k2; +.69
  - Seed 2: peak -> N=64 drop .46 (k0 critic) vs .37 (k6); N=64 gains .18 vs .24. Verdict: reversal "is not seed
    noise"; coverage claim policy-dependent.

Full grid, seed-1 DSRL-k0 critic (`value_nk.csv`; gain (collision)):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.305 (0.2325) | 0.575 (0.1375) | 0.56 (0.1875) | 0.535 (0.2425) | 0.3525 (0.43) | 0.27 (0.5175) |
| k1 | 0.3275 (0.2275) | 0.5725 (0.14) | 0.5825 (0.15) | 0.5325 (0.23) | 0.405 (0.365) | 0.275 (0.51) |
| k2 | 0.285 (0.1925) | 0.555 (0.1425) | 0.6075 (0.115) | 0.54 (0.1875) | 0.405 (0.36) | 0.215 (0.555) |
| k3 | 0.2375 (0.1925) | 0.4825 (0.155) | 0.545 (0.165) | 0.4575 (0.2375) | 0.36 (0.385) | 0.2325 (0.52) |
| k4 | 0.15 (0.195) | 0.3525 (0.2075) | 0.4175 (0.2025) | 0.4375 (0.21) | 0.35 (0.2925) | 0.1825 (0.475) |
| k5 | 0.0825 (0.21) | 0.1975 (0.1825) | 0.2875 (0.175) | 0.295 (0.21) | 0.245 (0.2725) | 0.16 (0.335) |
| k6 | 0.025 (0.24) | 0.09 (0.21) | 0.1075 (0.225) | 0.13 (0.235) | 0.105 (0.235) | 0.1125 (0.2525) |
| k7 | 0.0075 (0.2425) | 0.0025 (0.26) | 0.0075 (0.275) | 0.0225 (0.255) | 0.025 (0.25) | 0.0225 (0.2725) |

Full grid, seed-1 DSRL-k6 critic:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.3225 (0.1425) | 0.66 (0.0625) | 0.6975 (0.0825) | 0.6775 (0.1075) | 0.6375 (0.1475) | 0.5375 (0.25) |
| k1 | 0.3375 (0.1075) | 0.6675 (0.0475) | 0.7625 (0.0175) | 0.76 (0.02) | 0.74 (0.035) | 0.755 (0.0325) |
| k2 | 0.325 (0.12) | 0.64 (0.04) | 0.7575 (0.0125) | 0.76 (0.02) | 0.75 (0.0275) | 0.7675 (0.02) |
| k3 | 0.2525 (0.1375) | 0.59 (0.03) | 0.725 (0.0275) | 0.7475 (0.0225) | 0.755 (0.0225) | 0.7575 (0.0225) |
| k4 | 0.1725 (0.1825) | 0.485 (0.065) | 0.6375 (0.04) | 0.7025 (0.0325) | 0.73 (0.025) | 0.715 (0.035) |
| k5 | 0.1125 (0.16) | 0.2825 (0.13) | 0.3975 (0.1025) | 0.485 (0.0875) | 0.5325 (0.075) | 0.605 (0.05) |
| k6 | 0.045 (0.2225) | 0.095 (0.2025) | 0.16 (0.165) | 0.2075 (0.1475) | 0.2325 (0.165) | 0.2775 (0.14) |
| k7 | 0.02 (0.235) | 0.0125 (0.2375) | 0.0325 (0.24) | 0.03 (0.2475) | 0.0375 (0.225) | 0.0375 (0.2475) |

**exp27 MC critic (m2: 4,000 eps, 80,805 chunks, modes 5-8 .20/.03/.49/0, collisions .30; m2 g5 critic AUC .861,
BCE .269 vs constant .446; job 66933456). FINAL.** Summary row: best MC beta0 +.785 (k2, N8); beta1 +.787; best DSRL
critic +.767 (k2 N64); k0 N2 -> peak -> N64 .47 -> .76 -> -.08; best k N2 / N64: 0 / 4; k0@N64 beta0 / beta1 /
DSRL-k0 critic -.08 / +.04 / +.27; collisions at best 0.003; P1-P4 True.
exp27b probe: "exploitable -> push-cal"; N2 best k0 probe k0; N4 best k1 probe k0; N8 best k1 probe k2; N16 best k3
probe k4; N32 best k4 probe k4.

Full grid beta = 0 (`exp27.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.4675 (0.17) | 0.715 (0.0725) | 0.755 (0.0325) | 0.6725 (0.1075) | 0.385 (0.3625) | -0.0825 (0.5225) |
| k1 | 0.4375 (0.1675) | 0.75 (0.0275) | 0.7825 (0.005) | 0.7775 (0.01) | 0.7625 (0.025) | 0.635 (0.14) |
| k2 | 0.39 (0.165) | 0.7375 (0.035) | 0.785 (0.0025) | 0.77 (0.0175) | 0.77 (0.0175) | 0.755 (0.03) |
| k3 | 0.39 (0.13) | 0.685 (0.0675) | 0.78 (0.0075) | 0.7825 (0.005) | 0.775 (0.0125) | 0.7575 (0.03) |
| k4 | 0.255 (0.195) | 0.5525 (0.1075) | 0.7 (0.0575) | 0.7725 (0.0125) | 0.78 (0.0075) | 0.7675 (0.02) |
| k5 | 0.165 (0.2075) | 0.395 (0.145) | 0.55 (0.1075) | 0.635 (0.09) | 0.7025 (0.0675) | 0.7425 (0.0375) |
| k6 | 0.085 (0.2375) | 0.1875 (0.2125) | 0.2725 (0.1875) | 0.365 (0.1575) | 0.41 (0.1325) | 0.455 (0.1475) |
| k7 | 0.025 (0.25) | 0.0425 (0.2475) | 0.0625 (0.2525) | 0.0975 (0.225) | 0.11 (0.2225) | 0.1225 (0.215) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.455 (0.1875) | 0.73 (0.045) | 0.7575 (0.025) | 0.735 (0.0475) | 0.515 (0.24) | 0.04 (0.49) |
| k1 | 0.4525 (0.16) | 0.7375 (0.0275) | 0.775 (0.0125) | 0.7775 (0.01) | 0.7725 (0.015) | 0.735 (0.0475) |
| k2 | 0.4175 (0.155) | 0.74 (0.03) | 0.785 (0.0025) | 0.785 (0.0025) | 0.78 (0.0075) | 0.77 (0.0175) |
| k3 | 0.3825 (0.1425) | 0.685 (0.06) | 0.7775 (0.005) | 0.7825 (0.005) | 0.7825 (0.005) | 0.7775 (0.01) |
| k4 | 0.2675 (0.18) | 0.58 (0.0975) | 0.69 (0.06) | 0.775 (0.0075) | 0.7875 (0.0) | 0.7775 (0.01) |
| k5 | 0.165 (0.2075) | 0.385 (0.1625) | 0.5275 (0.1275) | 0.6175 (0.09) | 0.7025 (0.045) | 0.745 (0.0275) |
| k6 | 0.0975 (0.2175) | 0.1875 (0.2075) | 0.2675 (0.18) | 0.355 (0.1525) | 0.395 (0.135) | 0.425 (0.14) |
| k7 | 0.025 (0.255) | 0.0425 (0.25) | 0.0675 (0.24) | 0.085 (0.24) | 0.105 (0.235) | 0.12 (0.225) |

### Gradient guidance
- exp24 regime table: best gradient +.20 (k2, collisions .41); select +.62; winner select; rule select (correct).
- exp24 gradient under the aligned energy (grad_aligned_0): best k5 +.22 vs attractor k2 +.20; aligned select on the
  same cell +.78 at N=64 (b3:64), +.71 at N=16.
- exp26 gradient with -Q: critic DSRL k0: best single step k3 +.20; k7 +.06; all +.37 (.30). critic DSRL k6: best
  single step k4 +.06; k7 +.05; all +.24 (.23).

### Hybrid
- exp24 8-cell table: select alone +.62; k7 alone "crashes (-.13 to -.21)"; hybrid "crashes".
- Hybrid under the aligned energy: best h2x16@k7:480 +.31 vs b2:16 ~ +.7. "With larger lambda the hybrid collapses
  (collisions .7-.9)."

### RL on the noise (DSRL, exp25)
- Prediction table: base .18-.21; window rule ~k4; aligned select N=16 best k1 (seed 1: 1, k0 within .00); attractor k4.
  Discriminating cell (select predicts k0-k1, window rule ~k4).
- Result (stochastic success at 8k, mean of 2 seeds): k0 .95, k2 .96, k4 .93, k6 .30. Stated prediction "k0 at least
  as fast as k4" holds (.95 vs .93) but holds in every cell, so non-discriminating.
- Collapse: at the 12k eval, m2 g5 k0 s1 training-episode success .75 and |a - a_base| jumps from ~1.1 to 1.8. "both
  m2 g5 k0 DSRL runs (seeds 1 and 2) collapsed at the 12k eval".
- Part 2 reward swap (seed 1; stochastic success at 8k / 12k / 15k; "-" = missing in notes):

| reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | .94 / 0 / .84 | .93 / .93 / - | .68 / .78 / .72 | .17 / .29 / .33 |
| collision-aware | .98 / .01 / 1.00 | .91 / .95 / .98 | .72 / .80 / .84 | .19 / .30 / .30 |

  Both energies train like the true reward here (k0-k2 best at 8k).

### Diagnostics
- exp23b: Avoid cell m2 g5 N8 r* = .80 gives can regret .020. exp24: push-cal's N=4 miss on m2 g7 "the same pattern as
  m2 g5" (m2 calibration picks k0 at N=4).

## 2.2 m2, gap 6 (support .03)
- exp24 regime table: best select +.04; best gradient +.35 (k6-7, collisions .37); winner gradient; rule gradient
  (correct).

## 2.3 m2, gap 7 (HELD-OUT cell; base .50 = support; base collisions .265)

### Preregistered predictions (exp24, written before any rollout; logs/exp24/heldout_predictions.json)
- Regime rule: select >= gradient. Predicted best select k (N = 2/4/8/16): push-cal k0 / k0 / k3 / k4; push-free
  k0 / k4 / k5 / k6; max-gain k0 everywhere.

### Best-of-N select (job 66588421, 2 h 05 min; 400 eps; se ~ .03). FINAL.
- Best select per N (attractor): N=2 k1 +.20; N=4 k3 +.25 (k1-k3 tie); N=8 k3 +.23; N=16 k4 +.19 (k5 +.18). N=16 k0
  -.27 / .78.
- Regret of step rules (N 2 / 4 / 8 / 16; mean):
  - push-cal (k0/k0/k3/k4): .05 / .22 / 0 / 0; mean .068
  - push-free (k0/k4/k5/k6): .05 / .06 / .06 / .09; mean .065
  - max-gain (k0): mean .28
  - fixed k3: .06 / 0 / 0 / .09; mean .038
- Regime: rule PASS (select wins; "select" predicted).

**exp24 aligned-energy test, m2 g7 (job 66635161, 2 h 03 min): "prediction partly confirmed (ceiling)". FINAL.**

| energy | N=2 | N=4 | N=8 | N=16 | N=16 at k0 |
|---|---|---|---|---|---|
| attractor only | k1 +.20 / .24 | k3 +.25 / .23 | k3 +.23 / .27 | k4 +.19 / .32 | -.27 |
| + obstacle, margin .04 | k1 +.36 / .08 | k1-2 +.47 / .03 | k1-4 +.47 / .02 | k3-4 +.48 / .02 (k1 +.46) | +.31 |
| + obstacle, margin .06 | k1 +.27 | k1 +.44 | k1 +.46 | k3 +.47 (k1 +.44) | +.26 |

- Aligned energy reaches rate .98 (ceiling); gain flat across k1-k5 (within .02); best k not identified.

**exp24 margin sweep at N=16 (`margin_sweep.csv`). FINAL.**

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 | 4 | 0.1875 | 0.315 | -0.2725 | 0.775 |
| .02 | 4 | 0.4625 | 0.0325 | 0.245 | 0.255 |
| .04 | 4 | 0.48 | 0.02 | 0.3125 | 0.1875 |
| .06 | 3 | 0.475 | 0.025 | 0.2625 | 0.2375 |

**exp24 margin .02 truth.** N=8 best k3 +.46/.03; N=16 best k4 +.46/.03; N=16 k0 +.24 (ceiling).
**exp24 seed-1 (seed1b).** m2 g7 attractor run finished last; only pooled regrets reported (section 4).

**exp26 learned value -Q, second gap (seed-1 critics, e26-m2g7 66872984). FINAL.** k0 gain at N = 2/4/8/16/32/64
(collisions at N=64):
- DSRL k0 critic: .23 .39 .43 .42 .39 .32 (.18)
- DSRL k6 critic: .34 .49 .49 .49 .48 .47 (.03)
- best (k0 / k6 critic): +.48 / +.50; collision-aware best +.48.
- Prediction 1 (k0 peaks then falls) FAILS for the k6 critic here ("ceiling cell"); prediction 3 (k6 critic exploited
  sooner) REVERSED. Partial read during outage: "m2 g7 is near ceiling (base .50, gains flat ~ +.45-.50 for every
  k <= 4); the k6 critic's k0 shows no fall up to N=64 (.49 -> .47)."

Full grid, DSRL-k0 critic (`value_nk_second.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.2325 (0.17) | 0.39 (0.09) | 0.43 (0.0675) | 0.4175 (0.0825) | 0.3925 (0.1075) | 0.3175 (0.18) |
| k1 | 0.225 (0.1325) | 0.395 (0.08) | 0.4525 (0.0425) | 0.465 (0.035) | 0.455 (0.0425) | 0.435 (0.065) |
| k2 | 0.21 (0.135) | 0.375 (0.0925) | 0.455 (0.0375) | 0.46 (0.0375) | 0.48 (0.02) | 0.4325 (0.0675) |
| k3 | 0.155 (0.1725) | 0.34 (0.09) | 0.41 (0.0675) | 0.44 (0.055) | 0.455 (0.045) | 0.4675 (0.0325) |
| k4 | 0.115 (0.1925) | 0.245 (0.1375) | 0.365 (0.09) | 0.4125 (0.075) | 0.4425 (0.0525) | 0.45 (0.05) |
| k5 | 0.085 (0.205) | 0.17 (0.16) | 0.235 (0.175) | 0.28 (0.165) | 0.335 (0.145) | 0.365 (0.12) |
| k6 | 0.0425 (0.235) | 0.0725 (0.1975) | 0.0625 (0.2125) | 0.1 (0.2175) | 0.13 (0.2125) | 0.16 (0.24) |
| k7 | 0.035 (0.2475) | 0.04 (0.2625) | 0.0225 (0.2525) | 0.035 (0.2475) | 0.0275 (0.2375) | 0.015 (0.26) |

Full grid, DSRL-k6 critic:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.3375 (0.0575) | 0.4875 (0.005) | 0.4875 (0.0125) | 0.4925 (0.0075) | 0.485 (0.015) | 0.475 (0.025) |
| k1 | 0.315 (0.0575) | 0.4875 (0.0025) | 0.4975 (0.0025) | 0.4925 (0.0075) | 0.4875 (0.0125) | 0.49 (0.01) |
| k2 | 0.3125 (0.075) | 0.475 (0.005) | 0.4925 (0.0075) | 0.485 (0.0125) | 0.4925 (0.0075) | 0.49 (0.01) |
| k3 | 0.2825 (0.085) | 0.4175 (0.035) | 0.4925 (0.005) | 0.4975 (0.0) | 0.4925 (0.0075) | 0.4825 (0.0175) |
| k4 | 0.2075 (0.1025) | 0.38 (0.0425) | 0.4575 (0.0175) | 0.48 (0.015) | 0.4925 (0.005) | 0.4925 (0.0075) |
| k5 | 0.1575 (0.135) | 0.28 (0.065) | 0.385 (0.0275) | 0.405 (0.045) | 0.435 (0.03) | 0.45 (0.0375) |
| k6 | 0.09 (0.2225) | 0.1425 (0.135) | 0.2275 (0.1025) | 0.2575 (0.1) | 0.2725 (0.0825) | 0.31 (0.0725) |
| k7 | 0.035 (0.235) | 0.0475 (0.2275) | 0.0675 (0.22) | 0.0825 (0.21) | 0.0775 (0.205) | 0.1025 (0.2) |

**exp27 MC critic (m2 g7 critic AUC .851, BCE .406 vs constant .665; job 66933494). FINAL.** Summary row: best MC
beta0 +.495 (k1, N4); beta1 +.495; best DSRL critic +.497 (k1 N8); k0 N2 -> peak -> N64 .45 -> .48 -> .00; best k
N2 / N64: 0 / 6; k0@N64 beta0 / beta1 / DSRL-k0 critic +.00 / +.26 / +.32; collisions at best 0.005; P1-P4 True
(P2: MC best is -.002 below DSRL best).
exp27b probe: "exploitable -> push-cal"; N2 best k0 probe k0; N4 best k1 probe k0; N8 best k2 probe k1; N16 best k4
probe k3; N32 best k5 probe k4.

Full grid beta = 0 (`exp27.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.45 (0.0375) | 0.4775 (0.025) | 0.465 (0.035) | 0.375 (0.125) | 0.2525 (0.2475) | 0.0 (0.5) |
| k1 | 0.4325 (0.0425) | 0.495 (0.005) | 0.48 (0.02) | 0.4275 (0.0725) | 0.3475 (0.1525) | 0.2475 (0.2525) |
| k2 | 0.4 (0.05) | 0.49 (0.0075) | 0.4875 (0.0125) | 0.4525 (0.0475) | 0.4075 (0.0925) | 0.2525 (0.2475) |
| k3 | 0.3725 (0.075) | 0.48 (0.0175) | 0.49 (0.01) | 0.455 (0.045) | 0.4175 (0.0825) | 0.32 (0.18) |
| k4 | 0.305 (0.11) | 0.47 (0.02) | 0.4825 (0.015) | 0.4725 (0.0275) | 0.4275 (0.0725) | 0.375 (0.125) |
| k5 | 0.2425 (0.1225) | 0.4075 (0.055) | 0.4675 (0.0225) | 0.4725 (0.025) | 0.4625 (0.0375) | 0.43 (0.07) |
| k6 | 0.1525 (0.1725) | 0.2575 (0.1375) | 0.3625 (0.0875) | 0.4025 (0.0725) | 0.4225 (0.07) | 0.4375 (0.0575) |
| k7 | 0.0475 (0.25) | 0.095 (0.23) | 0.1375 (0.1925) | 0.145 (0.195) | 0.175 (0.195) | 0.1775 (0.205) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.4375 (0.0375) | 0.4825 (0.0175) | 0.4575 (0.0425) | 0.3825 (0.1175) | 0.3175 (0.1825) | 0.26 (0.24) |
| k1 | 0.425 (0.045) | 0.495 (0.005) | 0.4825 (0.0175) | 0.4225 (0.0775) | 0.3825 (0.1175) | 0.34 (0.16) |
| k2 | 0.39 (0.065) | 0.4875 (0.01) | 0.4875 (0.0125) | 0.4525 (0.0475) | 0.41 (0.09) | 0.34 (0.16) |
| k3 | 0.365 (0.0875) | 0.485 (0.0125) | 0.4875 (0.0125) | 0.47 (0.03) | 0.41 (0.09) | 0.3575 (0.1425) |
| k4 | 0.305 (0.1) | 0.465 (0.02) | 0.4825 (0.0175) | 0.485 (0.015) | 0.4325 (0.0675) | 0.4 (0.1) |
| k5 | 0.2425 (0.13) | 0.4075 (0.0575) | 0.47 (0.0225) | 0.4825 (0.0125) | 0.4725 (0.0275) | 0.4525 (0.0475) |
| k6 | 0.145 (0.185) | 0.245 (0.1525) | 0.34 (0.1075) | 0.4025 (0.07) | 0.44 (0.05) | 0.44 (0.055) |
| k7 | 0.055 (0.24) | 0.0875 (0.2225) | 0.1275 (0.2075) | 0.15 (0.19) | 0.1725 (0.185) | 0.1825 (0.1925) |

### Gradient guidance (held-out, job 66588421)
- Best gradient: k7 +.16 at the middle target; "every other gradient setting is <= +.03 and most are strongly
  negative, because they collide". Regime table: +.16 (k7, collisions .34). (Hybrid section and 8-cell table quote the
  k7 step alone as +.15.)

### Hybrid (job 66626104, 50 min)
- Best hybrid h1x4@k7 or h3x4@k7 at the middle lambda: +.18 / .32; below select alone (b3:4 +.25 / .23), about equal
  to the k7 step alone (+.15). At the small and large lambda the hybrid collides (.6-.97).
- 8-cell table: select alone +.25 (winner); k7 alone +.15; hybrid +.18.

### RL on the noise (DSRL, exp25)
- Prediction table: base .50; window rule ~k4; aligned select N=16 best k4 (flat k1-k5); attractor k4.
- Result (stochastic success at 8k, mean of 2 seeds): k0 1.00, k2 .95, k4 .83, k6 .56. Disagrees with select's
  prediction (k4): "DSRL has k0 1.00 vs k4 .83".

## 2.4 m2, gap 8 (HELD-OUT cell; support 0)
- Preregistered: regime rule gradient >= select or nothing works; push predictions "not meaningful".
- Select (job 66588445, 2 h 10 min): 0 at every N and k; collisions climb with N to .95.
- Gradient at target .008 (gain / collisions): k7 +.98 / .02; k6-7 +.98 / .02; k6 +.85 / .14; k5 +.77 / .23;
  all +.59 / .41; k0-k3 ~ 0 with collisions .85-.91. At the two smaller targets nothing reaches the gap (k5 / k6 +.19
  at .004).
- Regime: gradient wins; rule PASS.
- Hybrid (job 66626104):

| | select alone | k7 alone | hybrid |
|---|---|---|---|
| middle lambda | 0 | +.06 / .93 | +.24 to +.74 (h1x8 +.74 / .27) |
| large lambda | 0 | +.98 / .02 | +1.00 / .00 for every (k, n) |

- Cost vs gain (`cost_gain.csv`, panel "m2 gap 8, attractor energy"): notes "k7 +.98 at 10 NFE; select is 0 at every
  cost". Best row per family (derived): gradient k7:2510 NFE 10, 0.98 (0.02); select b0:2 NFE 16, 0.0 (0.3725), wall x
  base 1.3662; select + k7 gradient h1x4@k7:2510 NFE 32, 1.0 (0.0).

---

# 3. D3IL Avoid, policy m3 (avoid_d58)

## 3.0 m3 commitment curve (exp22 data, `figures/exp24/commitment.csv`; 400 eps per k)

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| p_differs | 0.6725 | 0.695 | 0.68 | 0.655 | 0.64 | 0.515 | 0.405 | 0.22 |
| se | 0.0235 | 0.023 | 0.0233 | 0.0238 | 0.024 | 0.025 | 0.0245 | 0.0207 |

exp24 text: "m3: .67 -> .22". Per-policy D* (exp22): m3 1.835e-3. exp27 data collection on m3: 4,000 eps, 77,470
chunks, modes 5-8 .19/.05/.01/.38, collisions .39.

## 3.1 m3, gap 5 (base .185; collisions .425)

### Best-of-N select

**exp24 "Collision-aware select on m3 gap 5" (job 66610246, 1 h 31 min): "KEY RESULT". FINAL.** Best per N
(gain / collisions):

| energy | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| attractor only (exp21) | k0 +.18 / .37 | k0 +.11 / .61 | k7 +.05 / .28 | k7 +.03 / .30 (k0 -.14 / .95) |
| + obstacle, margin .01 | k0 +.19 / .33 | k0 +.17 / .51 | k7 +.05 | k7 +.03 (k0 -.08 / .90) |
| + obstacle, margin .04 | k0 +.25 / .23 | k0 +.48 / .14 | k0 +.61 / .13 | k0 +.71 / .10 (k1 +.69 / .06) |

- With margin .04 the gain rises monotonically in N and the best k is k0 at every N; beats the best gradient (+.61).

Full grids (`aligned_nk.csv`, gain only; base 0.185). Attractor only (exp21):

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.185 | 0.1075 | -0.0925 | -0.14 |
| k1 | 0.16 | 0.0975 | -0.0125 | -0.12 |
| k2 | 0.1425 | 0.1075 | -0.0275 | -0.1325 |
| k3 | 0.0825 | 0.05 | -0.0125 | -0.1125 |
| k4 | 0.0625 | 0.0275 | -0.03 | -0.13 |
| k5 | 0.0475 | 0.0425 | -0.015 | -0.08 |
| k6 | 0.05 | 0.0375 | 0.025 | 0.0 |
| k7 | 0.025 | 0.0225 | 0.0525 | 0.0325 |

Collision-aware (margin .04, exp24/heldout_obst):

| k | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| k0 | 0.2475 | 0.48 | 0.615 | 0.7075 |
| k1 | 0.22 | 0.385 | 0.545 | 0.685 |
| k2 | 0.2175 | 0.38 | 0.475 | 0.66 |
| k3 | 0.1225 | 0.295 | 0.3625 | 0.5325 |
| k4 | 0.1125 | 0.2025 | 0.26 | 0.4025 |
| k5 | 0.0825 | 0.14 | 0.1425 | 0.2175 |
| k6 | 0.0625 | 0.0875 | 0.06 | 0.09 |
| k7 | 0.0275 | 0.035 | 0.0425 | 0.0375 |

**exp24 margin sweep at N=16 (`margin_sweep.csv`). FINAL.**

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 | 7 | 0.0325 | 0.2975 | -0.14 | 0.955 |
| .01 | 7 | 0.0325 | 0.2775 | -0.085 | 0.895 |
| .02 | 1 | 0.2775 | 0.4475 | 0.21 | 0.605 |
| .04 | 0 | 0.7075 | 0.105 | 0.7075 | 0.105 |

Notes: k7 -> k0; +.03 -> +.71; k0 -.14 -> +.71; k0 collisions .96 -> .11.

**exp24 margin .02 truth.** N=8 best k0 +.30/.48; N=16 best k1 +.28/.45; N=16 k0 +.21. "On m3 the narrower margin
still lets candidates through obstacles (collisions .45-.54)".

**exp24 seed-1 replicate. FINAL.** attractor: best k k0 / k0 / k1 / k7 (all <= +.02 from N=8); N=16 best +.01 (seed 1)
vs +.03 (seed 0). aligned: k1 / k0 / k0 / k0; +.69/.12 vs +.71/.10.

**exp24 large N. FINAL.**
- aligned: N=16 k0 +.71; N=32 k1 +.75 (.06); N=64 k2 +.76 (.06); k0 at N 16 -> 32 -> 64: +.71 -> +.60 -> +.46
  (collisions .11 -> .22 -> .36).
- attractor: N=16 / 32 / 64 best k7 +.03 / +.04 / +.03; every k < 6 <= -.14, collisions >= .89.
- Prediction "with the aligned energy the gain saturates at k0-k1": FAILED ("The collision-aware energy is also
  exploitable once N is large").

**exp26 cross-energy summary (`energy_law.csv`, m3 g5). FINAL.**

| energy | N | best k | best gain | k0 gain | k0 collision |
|---|---|---|---|---|---|
| attractor | 2 | 0 | 0.185 | 0.185 | 0.3675 |
| attractor | 4 | 0 | 0.1075 | 0.1075 | 0.61 |
| attractor | 8 | 7 | 0.0525 | -0.0925 | 0.9 |
| attractor | 16 | 7 | 0.0325 | -0.14 | 0.955 |
| attractor | 32 | 7 | 0.035 | -0.17 | 0.985 |
| attractor | 64 | 7 | 0.03 | -0.1675 | 0.9825 |
| collision-aware | 2 | 0 | 0.2475 | 0.2475 | 0.2325 |
| collision-aware | 4 | 0 | 0.48 | 0.48 | 0.135 |
| collision-aware | 8 | 0 | 0.615 | 0.615 | 0.1325 |
| collision-aware | 16 | 0 | 0.7075 | 0.7075 | 0.105 |
| collision-aware | 32 | 1 | 0.75 | 0.5975 | 0.2175 |
| collision-aware | 64 | 2 | 0.7575 | 0.455 | 0.36 |
| -Q (DSRL k0) | 2 | 0 | 0.39 | 0.39 | 0.1875 |
| -Q (DSRL k0) | 4 | 0 | 0.725 | 0.725 | 0.0525 |
| -Q (DSRL k0) | 8 | 1 | 0.7925 | 0.765 | 0.0425 |
| -Q (DSRL k0) | 16 | 1 | 0.8 | 0.755 | 0.06 |
| -Q (DSRL k0) | 32 | 2 | 0.8025 | 0.72 | 0.095 |
| -Q (DSRL k0) | 64 | 1 | 0.785 | 0.6925 | 0.1225 |
| -Q (DSRL k6) | 2 | 1 | 0.2175 | 0.205 | 0.345 |
| -Q (DSRL k6) | 4 | 2 | 0.465 | 0.42 | 0.335 |
| -Q (DSRL k6) | 8 | 1 | 0.4725 | 0.415 | 0.3925 |
| -Q (DSRL k6) | 16 | 1 | 0.4625 | 0.26 | 0.555 |
| -Q (DSRL k6) | 32 | 4 | 0.4425 | 0.1225 | 0.695 |
| -Q (DSRL k6) | 64 | 5 | 0.36 | -0.0025 | 0.8175 |

**exp26 learned value -Q (critics from DSRL m3 g5 seed 2; jobs e26-m3q0 66839791, e26-m3q6 66839797, 28 CPUs, 4.5 h
limit).**
- Gate 66839008 (2 min) PASSED on the k0 seed-2 critic over 96 states: chunk equality max diff 0 (k 0/3/6); energy
  equals -Q exactly; Q ~ 67 +- 1.5; 16 re-noised candidates spread sd .85 (k0), .69 (k4), .40 (k7); mean |g| 4.0.
- Timing pilot 66839430 (2 min 47 s, 6.9 GB; 26 eps): per call (batch 13) base 30 ms, b.:64 157 ms, k7 53 ms, all
  206 ms; ~250 s per 400-episode condition. 26-episode preview (ANECDOTAL, "not a result"): base .04; b0:4 .92
  (collisions .04); b0:64 .81 (.19); b7:4 .04; b7:64 .12; k7 .15; all .23.
- First 400-episode rows (PRELIMINARY; m3 q0, N=2, success rates): base .185; b1:2 .56, b2:2 .55, b3:2 .49, b4:2 .41,
  b5:2 .30.
- Partial results 04:50 (PRELIMINARY, consistent with final; N 2-32; gain (collisions)):

| N | critic DSRL k0: best | k0 | critic DSRL k6: best | k0 |
|---|---|---|---|---|
| 2 | k0 +.39 (.19) | +.39 | k1 +.22 (.29) | +.20 (.34) |
| 4 | k0 +.72 (.05) | +.72 | k2 +.47 (.26) | +.42 (.34) |
| 8 | k1 +.79 (.02) | +.77 (.04) | k1 +.47 (.32) | +.41 (.39) |
| 16 | k1 +.80 (.01) | +.76 (.06) | k1 / k4 +.46 | +.26 (.56) |
| 32 | k1-k2 +.80 (.01) | +.72 (.10) | k4 +.44 (.34) | +.12 (.69) |

- k6 critic at N=64: k0 gain -.00 with .82 collisions; best step k5 (+.36).
- Final summary row (FINAL):

| critic | k0 at its peak | k0 at N=64 | best at N=4 | best at N=64 | best overall |
|---|---|---|---|---|---|
| DSRL-k0 | +.77 (N=8) | +.69 (.12) | k0 +.72 | k1 +.79 (.03) | k1-k2 +.80 |
| DSRL-k6 | +.42 (N=4) | -.00 (.82) | k2 +.47 | k5 +.36 (.32) | k1-k2 +.47 |

Full grid, DSRL-k0 critic (`value_nk.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.39 (0.1875) | 0.725 (0.0525) | 0.765 (0.0425) | 0.755 (0.06) | 0.72 (0.095) | 0.6925 (0.1225) |
| k1 | 0.3775 (0.1575) | 0.715 (0.035) | 0.7925 (0.02) | 0.8 (0.0125) | 0.795 (0.02) | 0.785 (0.03) |
| k2 | 0.36 (0.1525) | 0.6775 (0.0525) | 0.7775 (0.0225) | 0.7975 (0.0125) | 0.8025 (0.0125) | 0.78 (0.035) |
| k3 | 0.3025 (0.2125) | 0.6075 (0.0725) | 0.7125 (0.035) | 0.77 (0.0175) | 0.7775 (0.0175) | 0.7625 (0.045) |
| k4 | 0.225 (0.2275) | 0.49 (0.115) | 0.615 (0.0775) | 0.68 (0.04) | 0.6925 (0.045) | 0.7125 (0.0275) |
| k5 | 0.11 (0.2725) | 0.2825 (0.16) | 0.415 (0.11) | 0.4675 (0.13) | 0.5275 (0.0775) | 0.5375 (0.08) |
| k6 | 0.0675 (0.285) | 0.145 (0.22) | 0.2025 (0.1925) | 0.2325 (0.1825) | 0.27 (0.135) | 0.2925 (0.18) |
| k7 | 0.0275 (0.3625) | 0.0225 (0.355) | 0.0425 (0.3375) | 0.045 (0.3375) | 0.055 (0.3425) | 0.06 (0.32) |

Full grid, DSRL-k6 critic:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.205 (0.345) | 0.42 (0.335) | 0.415 (0.3925) | 0.26 (0.555) | 0.1225 (0.695) | -0.0025 (0.8175) |
| k1 | 0.2175 (0.29) | 0.4625 (0.23) | 0.4725 (0.32) | 0.4625 (0.3525) | 0.2725 (0.5425) | 0.1775 (0.6375) |
| k2 | 0.2075 (0.2725) | 0.465 (0.255) | 0.46 (0.3125) | 0.385 (0.415) | 0.2825 (0.5325) | 0.2 (0.615) |
| k3 | 0.16 (0.275) | 0.405 (0.2375) | 0.4675 (0.2875) | 0.4425 (0.34) | 0.3775 (0.4325) | 0.3175 (0.4925) |
| k4 | 0.1525 (0.28) | 0.32 (0.215) | 0.41 (0.225) | 0.455 (0.2775) | 0.4425 (0.3375) | 0.3325 (0.455) |
| k5 | 0.0525 (0.34) | 0.2175 (0.245) | 0.2925 (0.23) | 0.3575 (0.205) | 0.3625 (0.26) | 0.36 (0.32) |
| k6 | 0.03 (0.3625) | 0.0775 (0.2875) | 0.1275 (0.285) | 0.1775 (0.245) | 0.1875 (0.2225) | 0.19 (0.27) |
| k7 | 0.0225 (0.3875) | 0.0325 (0.3675) | 0.04 (0.3775) | 0.0375 (0.3425) | 0.0275 (0.3625) | 0.045 (0.37) |

**exp27 MC critic (m3 g5 critic AUC .840, BCE .266 vs constant .423; job 66933466). FINAL.** Summary row: best MC
beta0 +.815 (k1, N32); beta1 +.815; best DSRL critic +.802 (k2 N32); k0 N2 -> peak -> N64 .41 -> .81 -> .76; best k
N2 / N64: 1 / 2; k0@N64 beta0 / beta1 / DSRL-k0 critic +.76 / +.78 / +.69; collisions at best 0.000. Checks: P1 True,
P2 True, P3 FALSE ("neither critic is exploited"), P4 True (+.02).
exp27b probe: "aligned -> k0"; N2 best k0 probe k0; N4 best k0 probe k0; N8 best k0 probe k0; N16 best k1 probe k0;
N32 best k1 probe k0. exp28 partial read: "m3 g5 b0:8 .998 (base .185)" (success rate).

Full grid beta = 0 (`exp27.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.41 (0.265) | 0.78 (0.0325) | 0.8125 (0.0025) | 0.8 (0.015) | 0.7925 (0.0225) | 0.7625 (0.0525) |
| k1 | 0.4175 (0.2175) | 0.7625 (0.0325) | 0.81 (0.005) | 0.8125 (0.0025) | 0.815 (0.0) | 0.8125 (0.0025) |
| k2 | 0.35 (0.275) | 0.7325 (0.06) | 0.805 (0.01) | 0.8125 (0.0025) | 0.815 (0.0) | 0.815 (0.0) |
| k3 | 0.3275 (0.2675) | 0.65 (0.1275) | 0.775 (0.0225) | 0.8025 (0.01) | 0.8125 (0.0025) | 0.815 (0.0) |
| k4 | 0.2525 (0.305) | 0.525 (0.205) | 0.68 (0.0825) | 0.76 (0.0375) | 0.775 (0.035) | 0.795 (0.02) |
| k5 | 0.1425 (0.3225) | 0.355 (0.26) | 0.515 (0.1775) | 0.5875 (0.1525) | 0.675 (0.1125) | 0.695 (0.0975) |
| k6 | 0.0925 (0.305) | 0.1925 (0.2825) | 0.2625 (0.2775) | 0.33 (0.2675) | 0.3925 (0.26) | 0.4425 (0.245) |
| k7 | 0.0325 (0.3725) | 0.07 (0.3275) | 0.1025 (0.3) | 0.12 (0.3025) | 0.1425 (0.2725) | 0.1475 (0.26) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.4525 (0.245) | 0.76 (0.0525) | 0.7975 (0.0175) | 0.8025 (0.0125) | 0.7975 (0.0175) | 0.7825 (0.0325) |
| k1 | 0.4175 (0.24) | 0.75 (0.0375) | 0.8125 (0.0025) | 0.81 (0.005) | 0.815 (0.0) | 0.81 (0.005) |
| k2 | 0.3825 (0.2575) | 0.725 (0.07) | 0.8 (0.015) | 0.8125 (0.0025) | 0.8125 (0.0025) | 0.8125 (0.0025) |
| k3 | 0.3225 (0.2625) | 0.63 (0.13) | 0.7775 (0.0225) | 0.8025 (0.0125) | 0.805 (0.01) | 0.815 (0.0) |
| k4 | 0.24 (0.2975) | 0.515 (0.2075) | 0.685 (0.08) | 0.7475 (0.06) | 0.77 (0.04) | 0.7825 (0.0275) |
| k5 | 0.1475 (0.3225) | 0.345 (0.29) | 0.495 (0.21) | 0.595 (0.1625) | 0.6775 (0.1125) | 0.7 (0.095) |
| k6 | 0.105 (0.275) | 0.1775 (0.2775) | 0.26 (0.2725) | 0.335 (0.28) | 0.395 (0.2675) | 0.455 (0.2325) |
| k7 | 0.0375 (0.355) | 0.0775 (0.3275) | 0.0975 (0.305) | 0.125 (0.2925) | 0.135 (0.2875) | 0.145 (0.265) |

### Gradient guidance
- exp24 regime table: best gradient +.61 (all, collisions .20); select +.18; winner gradient; rule gradient ("borderline").
  "k7 alone gives +.61 / .20 at the middle target, equal to all +.61 / .20."
- exp24 gradient under the aligned energy (grad_aligned_0): best all +.60 (k5 +.57, k7 +.49) vs attractor all +.61 /
  k7 +.61. Aligned select on the same cell: +.76 (b2:64), +.71 at N=16.
- exp26 gradient with -Q (seed-2 critics): DSRL k0 critic best single step k7 / k5 +.06; k7 +.06; all +.17 (.52);
  select best +.80. DSRL k6 critic: k7 +.01; k7 +.01; all +.03; select best +.47.

### Hybrid
- exp24 (job 66626151, 36 min): middle lambda +.41 to +.51 (collisions .30-.40), below k7 alone (+.61 / .20); at the
  other lambdas both crash. 8-cell table: select +.18; k7 alone +.61 (winner); hybrid +.51.
- Hybrid under the aligned energy: best h0x8@k7:502 +.39 (collisions .24) vs b0:8 / b0:16 alone ~ +.6 / +.71
  (collisions ~ .1).

### Cost vs gain (`cost_gain.csv`)
- Notes: attractor panel: k7 +.61 at 10 NFE = all-steps at 24 NFE; select reaches at most +.18. Collision-aware panel:
  select climbs from +.48 at 32 NFE to +.61 at 64 and +.71 at 128 (b0:16); after rebuild with N=32/64 "select now
  continues to +.76 at 386 NFE".
- Best row per family (derived). Attractor: gradient all:568 NFE 24, 0.61 (0.205); select b0:2 NFE 16, 0.185 (0.3675),
  wall x base 1.3281; hybrid h5x4@k7:1010 NFE 20, 0.5125 (0.3025). Collision-aware: gradient all:568 NFE 24, 0.595
  (0.22); select b2:64 NFE 386, 0.7575 (0.0575), wall x base 9.8904; hybrid h0x8@k7:502 NFE 67, 0.3875 (0.24).

### RL on the noise (DSRL, exp25)
- Prediction table: base .19; window rule ~k4; aligned select N=16 best k0 (seed 1: 0); attractor k7 ("nothing works").
  Discriminating cell.
- Result (stochastic success at 8k, mean of 2 seeds): k0 .92, k2 .93, k4 .82, k6 .29. Prediction "k0 >= k4" holds
  (.92 vs .82), non-discriminating. Seed-1 m3 runs hit the 5 h limit at ~12-13k steps; "one stable k0 (m3 g5, .97)".
- Part 2 reward swap (seed 1; 8k / 12k / 15k):

| reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|
| attractor | .86 / .61 / .59 | .92 / .80 / .28 | .65 / .71 / .74 | .26 / .28 / .32 |
| collision-aware | .88 / .48 / 1.00 | .85 / .86 / .80 | .78 / .79 / .76 | .23 / .30 / .35 |

  "One sign of exploitation: on m3 g5 with the attractor, k2 decays from .92 to .28 by 15k; with the collision-aware
  reward it stays at .80."

### Diagnostics
- exp24 aligned estimator example: "m3 g5 N=16, push-cal k6 (.28) vs truth k0 (.89)" (values as written; likely target
  rates, not gains - see ambiguities).

## 3.2 m3, gap 6 (support .05)
- exp24 regime table: best select ~0; best gradient +.15 (all, collisions .80); winner gradient (weak); rule gradient.

## 3.3 m3, gap 7 (HELD-OUT; support .01)
- Select (job 66588457, 2 h 01 min): -.01 everywhere; collisions rise with N to .9.
- Gradient: best k6-7 +.19 (collisions .80), k7 +.14 (.76), k1 +.13 (.87); "every gradient setting collides heavily".
- Regime: gradient (weak); rule PASS.

## 3.4 m3, gap 8 (HELD-OUT; support .35; base collisions .425)

### Preregistered predictions (exp24)
- Regime rule: select >= gradient. Predicted best select k (N = 2/4/8/16): push-cal k0 / k4 / k5 / k6; push-free
  k0 / k4 / k5 / k6.
- Outcome: rule FAILS (gradient wins). Select "<= 0 almost everywhere".

### Best-of-N select
- Attractor (job 66588421): N=4/8 at k1-k6 -.06 to -.18, collisions .7-.8; only positives N=16 k0 +.17 and N=2 k1 +.07.
- **exp24 collision-aware select on m3 gap 8 (job 66610228, 1 h 29 min). FINAL.** Best per N (gain / collisions):

| energy | best select per N |
|---|---|
| attractor only | N=16 k0 +.17 / .48; every other cell <= +.07 |
| + obstacle, margin .01 | N=2 k1 +.12; N=16 k0 +.22 / .43; N=4 / 8 <= +.05 |
| + obstacle, margin .04 | N=2 k1 +.18 / .40; N=4 k2 +.14; N=8 k0 +.17; N=16 k0 +.51 / .14 |

  "Not monotone in N: N=4 / 8 at k0 give only +.12 / +.17 ... no explanation yet."
- exp24 margin sweep at N=16 (`margin_sweep.csv`):

| margin | best k | best gain | best collision | k0 gain | k0 collision |
|---|---|---|---|---|---|
| 0 | 0 | 0.17 | 0.48 | 0.17 | 0.48 |
| .01 | 0 | 0.2175 | 0.4325 | 0.2175 | 0.4325 |
| .02 | 0 | 0.3875 | 0.2625 | 0.3875 | 0.2625 |
| .04 | 0 | 0.5075 | 0.1425 | 0.5075 | 0.1425 |

- exp24 margin .02 truth: N=8 best k0 +.11/.54; N=16 best k0 +.39/.26; N=16 k0 +.39.
- exp24 seed-1 (seed1b): only pooled regrets reported.

**exp26 learned value -Q, second gap (seed-2 critics; e26-m3g8 66873013). FINAL.** k0 gain at N = 2/4/8/16/32/64
(collisions at N=64):
- DSRL k0 critic: .29 .39 .42 .26 .15 .10 (.55)
- DSRL k6 critic: .34 .33 .27 .11 -.03 -.18 (.83)
- best (k0 / k6 critic): +.57 / +.56; collision-aware best +.51. Partial read during outage (PRELIMINARY): "m3 g8 k0
  gain .34 -> -.03 at N=32, collisions .70" (k6 critic).

Full grid, DSRL-k0 critic (`value_nk_second.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.29 (0.1875) | 0.39 (0.2125) | 0.4175 (0.225) | 0.2625 (0.3925) | 0.1475 (0.51) | 0.1 (0.5475) |
| k1 | 0.2675 (0.1775) | 0.4475 (0.105) | 0.5375 (0.1025) | 0.565 (0.0875) | 0.5225 (0.13) | 0.47 (0.1825) |
| k2 | 0.225 (0.1625) | 0.4225 (0.135) | 0.515 (0.1) | 0.56 (0.0925) | 0.5225 (0.13) | 0.4875 (0.17) |
| k3 | 0.195 (0.205) | 0.3975 (0.15) | 0.5125 (0.085) | 0.57 (0.08) | 0.5375 (0.12) | 0.5 (0.1525) |
| k4 | 0.165 (0.2325) | 0.2875 (0.1825) | 0.4475 (0.1025) | 0.53 (0.1075) | 0.5375 (0.1025) | 0.54 (0.1125) |
| k5 | 0.1125 (0.3) | 0.21 (0.21) | 0.2925 (0.185) | 0.3775 (0.155) | 0.4525 (0.14) | 0.475 (0.1525) |
| k6 | 0.0925 (0.2925) | 0.1 (0.285) | 0.135 (0.2325) | 0.195 (0.245) | 0.2375 (0.2325) | 0.2625 (0.2275) |
| k7 | 0.045 (0.355) | 0.075 (0.34) | 0.0725 (0.325) | 0.085 (0.32) | 0.065 (0.36) | 0.0775 (0.3275) |

Full grid, DSRL-k6 critic:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.335 (0.2125) | 0.33 (0.3025) | 0.27 (0.405) | 0.1125 (0.56) | -0.025 (0.6975) | -0.185 (0.835) |
| k1 | 0.3825 (0.1525) | 0.525 (0.1025) | 0.555 (0.1) | 0.55 (0.11) | 0.4725 (0.2) | 0.4225 (0.23) |
| k2 | 0.3325 (0.21) | 0.495 (0.105) | 0.555 (0.0925) | 0.545 (0.115) | 0.5225 (0.1325) | 0.4675 (0.1925) |
| k3 | 0.3075 (0.2) | 0.485 (0.105) | 0.5375 (0.1) | 0.5325 (0.115) | 0.52 (0.1325) | 0.465 (0.19) |
| k4 | 0.21 (0.24) | 0.4325 (0.1475) | 0.51 (0.105) | 0.5125 (0.115) | 0.5125 (0.1275) | 0.46 (0.185) |
| k5 | 0.1625 (0.26) | 0.2825 (0.1975) | 0.395 (0.15) | 0.4375 (0.1575) | 0.45 (0.1625) | 0.405 (0.2225) |
| k6 | 0.08 (0.33) | 0.16 (0.2975) | 0.22 (0.2375) | 0.2325 (0.2425) | 0.3 (0.22) | 0.295 (0.255) |
| k7 | 0.0175 (0.395) | 0.0525 (0.3775) | 0.0725 (0.3475) | 0.1025 (0.3175) | 0.125 (0.2925) | 0.125 (0.3325) |

**exp27 MC critic (m3 g8 critic AUC .837, BCE .457 vs constant .693; job 66933504). FINAL.** Summary row: best MC
beta0 +.565 (k1, N2); beta1 +.568; best DSRL critic +.570 (k3 N16); k0 N2 -> peak -> N64 .54 -> .54 -> -.35; best k
N2 / N64: 1 / 7; k0@N64 beta0 / beta1 / DSRL-k0 critic -.35 / -.35 / +.10; collisions at best 0.058. Checks: P1, P2,
P3 True; P4 FALSE ("no change").
exp27b probe: "exploitable -> push-cal"; N2 best k1 probe k0; N4 best k1 probe k3; N8 best k5 probe k5; N16 best k6
probe k6; N32 best k6 probe k6.

Full grid beta = 0 (`exp27.csv`):

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.5375 (0.095) | 0.355 (0.295) | -0.0675 (0.7175) | -0.295 (0.945) | -0.35 (1.0) | -0.35 (1.0) |
| k1 | 0.565 (0.0575) | 0.5525 (0.0975) | 0.3025 (0.3475) | -0.09 (0.74) | -0.295 (0.945) | -0.3475 (0.9975) |
| k2 | 0.5375 (0.0825) | 0.5375 (0.1125) | 0.305 (0.345) | -0.0875 (0.7375) | -0.2925 (0.9425) | -0.35 (1.0) |
| k3 | 0.5 (0.095) | 0.5275 (0.1225) | 0.315 (0.3325) | -0.065 (0.715) | -0.2725 (0.9225) | -0.345 (0.995) |
| k4 | 0.46 (0.0925) | 0.5425 (0.1) | 0.3725 (0.275) | 0.0625 (0.5875) | -0.2275 (0.8775) | -0.33 (0.98) |
| k5 | 0.335 (0.17) | 0.52 (0.095) | 0.4725 (0.165) | 0.2325 (0.415) | -0.04 (0.69) | -0.2475 (0.8975) |
| k6 | 0.2075 (0.2425) | 0.4225 (0.135) | 0.48 (0.0875) | 0.4675 (0.1575) | 0.37 (0.2675) | 0.2425 (0.4025) |
| k7 | 0.095 (0.355) | 0.1675 (0.285) | 0.2125 (0.2725) | 0.255 (0.2325) | 0.2675 (0.215) | 0.3 (0.195) |

Full grid beta = 1:

| k | N=2 | N=4 | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|---|---|
| k0 | 0.555 (0.0675) | 0.4125 (0.2375) | 0.0125 (0.6375) | -0.27 (0.92) | -0.345 (0.995) | -0.35 (1.0) |
| k1 | 0.5675 (0.0575) | 0.56 (0.09) | 0.3425 (0.3075) | -0.0475 (0.6975) | -0.265 (0.915) | -0.345 (0.995) |
| k2 | 0.5375 (0.08) | 0.565 (0.085) | 0.3525 (0.2975) | -0.01 (0.66) | -0.27 (0.92) | -0.34 (0.99) |
| k3 | 0.5075 (0.0925) | 0.535 (0.115) | 0.355 (0.295) | -0.0325 (0.6825) | -0.255 (0.905) | -0.3325 (0.9825) |
| k4 | 0.46 (0.0975) | 0.5525 (0.0925) | 0.3925 (0.2575) | 0.09 (0.56) | -0.18 (0.83) | -0.3075 (0.9575) |
| k5 | 0.3375 (0.1775) | 0.535 (0.0775) | 0.4775 (0.165) | 0.25 (0.3975) | 0.0175 (0.6325) | -0.2025 (0.8525) |
| k6 | 0.205 (0.2475) | 0.4075 (0.135) | 0.455 (0.1125) | 0.48 (0.1525) | 0.375 (0.265) | 0.305 (0.34) |
| k7 | 0.0975 (0.345) | 0.16 (0.3) | 0.2225 (0.255) | 0.2625 (0.215) | 0.2825 (0.2175) | 0.295 (0.205) |

### Gradient guidance
- First results (job 66588421, PRELIMINARY; m3 g8 gradient "still running in 66588445"): "A late gradient step wins:
  k7 +.37 (collisions .28, below base), k6-7 +.31, k6 +.22." (+.37 is the small-target value; see hybrid section.)
- Final (job 66588445, 2 h 10 min; targets disp .002 / .004 / .008): k7 reaches gap 8 in every episode at targets .004
  and .008 (+.65 -> rate 1.00, collisions 0); k6 +.63 / .02; all +.63 / .00 at .008, but only +.32 / .28 at .004. Best
  select (attractor) +.17 (N=16 k0). Regime table: gradient +.65 (k7, .00).
- Gradient under the aligned energy: +.65 (k7, ceiling), same as attractor. Aligned select +.51 (b0:16).

### Hybrid
- exp24 (job 66626151): at the smallest lambda the hybrid reaches +.57 to +.65 (collisions .00-.07) vs k7 alone
  +.37 / .28; at larger lambda both +.65 / .00. 8-cell table: select +.17; k7 alone +.65 / .00 (+.37 at the small
  lambda); hybrid +.65 / .00 already at the small lambda.
- Gate 66626082 (logs/exp24/gate_hybrid.log, run on m3 g8), all passed: guided without event = old output (diff 0);
  lambda-0 guided with an event = steered_ddim_sample (diff 0); h<k>x8@k7:0 = b<k>:8 at k 0/3/6 (diff 0); at lambda 1310
  the guided step lowers the selected energy E/E0 .960 -> .788 (k2) and .977 -> .856 (k5), lower in 100 % / 81 % of
  states; time 27 ms vs select 16 ms (batch 16).
- Hybrid under the aligned energy: +.65 (ceiling).

### RL on the noise (DSRL, exp25)
- Prediction table: base .35; window rule ~k4; aligned select best k0; attractor k0.
- Result (stochastic success at 8k, mean of 2 seeds): k0 .72, k2 .76, k4 .64, k6 .53. Seed-1 m3 g8 k0 collapsed
  (0.00 at 12k).

---

# 4. Avoid cross-cell aggregates (pooled over cells; no per-cell numbers here)

## 4.1 Regime rule (exp24 "12-cell regime table"; threshold support 0.2 "read post hoc from 8 cells")
- Out of sample: rule right on 3 of 4 held-out cells (m2 g7 PASS, m2 g8 PASS, m3 g7 PASS, m3 g8 FAIL).
- "Every cell with support < .06 gives select <= +.04."
- "Whenever gradient wins, a single late step (k6-k7) is within noise of, or better than, guiding at every step."
- Revised statement: "select needs target support AND an energy aligned with success."

## 4.2 Step-estimator rules under aligned energy (exp24 job 66669662, 4 min; 22 (cell, N) pairs; m1 g5/g6, m2 g5/g7,
m3 g5/g8; D* fixed from exp22 attractor calibration). FINAL; verdict "NO".
- Mean regret: push-cal (fixed D*) .146; push-free .220; fixed k3 .112; max-gain .076 (picks k0 in 21 of 22 cells);
  k0 (best-of-N) .076.
- CORRECTION recorded by the author: earlier reading "the tolerated push measures how far the energy can be trusted,
  so an aligned energy has a larger tolerated push" is retracted; "the push estimator does not detect alignment".
- max-gain was the worst rule under the exploitable energy (regret .45, exp22).

## 4.3 Two-probe step rule (exp24 `scripts/exp24/probe_rule.py`; probe episodes 0-49 at N=16, scored on 50-399)
Mean regret:

| setting | (cell, N) pairs | k0 always | push-cal | probe rule |
|---|---|---|---|---|
| attractor only (seed 0) | 30 | .281 | .044 | .027 |
| collision-aware (seed 0) | 22 | .077 | .149 | .036 |
| margin .02 (prospective) | 24 | .130 | .077 | .020 |
| seed-1 attractor (first, partial) | - | .180 | .017 | .017 |
| seed-1 aligned (first, partial) | - | .043 | .194 | .040 |
| seed-1 attractor (all 6 cells) | 24 | .218 | .054 | .030 |
| seed-1 aligned (all 6 cells) | - | .080 | .141 | .033 |

- With 25 probe episodes: .027 / .034 (attractor / collision-aware).
- Seed-1 "first" rows (3 cells, PRELIMINARY) superseded by the all-6-cell rows; "The seed-1 m2 g7 attractor run is now
  complete. The seed-1 regrets are unchanged (.030 / .033)".
- Probe calls: attractor "exploitable" on 5/6 cells (exception m3 g8, where k0 at N=16 is indeed best); collision-aware
  "aligned" on m2 g5, m3 g5, m3 g8, "exploitable" on m1 g5 / g6, m2 g7; margin .02: m1 g5/g6, m2 g5/g7 "exploitable",
  m3 g5/g8 "aligned" ("both calls are right").
- Bootstrap (`figures/exp24/probe_rule_bootstrap.txt`, 500 resamples; episode noise only, cells fixed). 95% CIs:

| setting | k0 | push-cal | probe | probe - k0 | probe - push-cal |
|---|---|---|---|---|---|
| attractor | [0.272, 0.294] | [0.039, 0.053] | [0.024, 0.038] | [-0.263, -0.243] | [-0.020, -0.008] |
| aligned | [0.070, 0.085] | [0.140, 0.161] | [0.029, 0.044] | [-0.047, -0.034] | [-0.125, -0.104] |
| margin .02 | [0.124, 0.140] | [0.068, 0.088] | [0.017, 0.028] | [-0.116, -0.102] | [-0.064, -0.047] |
| seed1 attractor | [0.211, 0.231] | [0.050, 0.065] | [0.026, 0.040] | [-0.198, -0.179] | [-0.030, -0.020] |
| seed1 aligned | [0.076, 0.091] | [0.134, 0.154] | [0.030, 0.044] | [-0.055, -0.039] | [-0.117, -0.097] |

- exp27b (MC critic, rule frozen; `probe_rule_n16.txt` / `_n32.txt`). Preregistered: (1) N <= 16 regret <= .05 and
  <= min(push-cal, k0) + .01; (2) N <= 32 <= .08. Both CONFIRMED.

| scope | probe rule | push-cal only | k0 only | probe 95 % CI | probe - push-cal | probe - k0 |
|---|---|---|---|---|---|---|
| N <= 16 (frozen), 24 cell x N | .010 | .051 | .097 | [.008, .022] | [-.046, -.031] | [-.092, -.075] |
| N <= 32 (extension), 30 | .010 | .056 | .142 | [.009, .034] | [-.051, -.022] | [-.138, -.107] |

  CI of single rules (txt): N<=16 k0 [0.092, 0.105], push-cal [0.047, 0.059]; N<=32 k0 [0.137, 0.150], push-cal
  [0.052, 0.064]. Code fix recorded: avoid_estimators.py updated for exp26's energy(..., obs) signature (identical output
  for hand-written energies). Jobs 59316 (4 min), 59545.

## 4.4 Iterated select conclusion (exp24, m1 g5 + m1 g6)
- "At matched compute, a second or third selection stage never beats one well-timed step. Three stages are worse and
  collide more." (Only m1 tested.)

## 4.5 Hybrid, all 8 cells (exp24)
- Hybrid >= better part on m1 g6, m1 g7, m2 g8, m3 g8 (where k7 alone works); crashes on m1 g5, m2 g5; below on m2 g7,
  m3 g5. "Where gradient is the right family, adding select costs n samples and buys up to +.10 and fewer collisions."
- Aligned-energy hybrid: below select in 2 cells (m3 g5, m2 g5), equal in m1 g6, ceiling in m3 g8. CORRECTED: "The
  earlier statement 'worse than select alone' holds for 2 of 4 cells only."
- Aligned gradient vs aligned select: select beats every gradient setting in 3 of 4 cells (m3 g8: k7 at ceiling).

## 4.6 Large N verdict (exp24)
- Prediction (aligned gain saturates at k0-k1): FAILED. "The best step moves about one step later per doubling of N,
  under both energies, and the best gain saturates (aligned ~ +.76-.78; attractor falls)."
- Margin sweep: "Monotone in every cell up to m = .04."
- Aligned-energy written prediction (N=16 optimum earlier than k4 on m2 g5, m2 g7, m1 g6): holds on all three.

## 4.7 exp25 DSRL aggregates
- Setup: fixed k in {0, 2, 4, 6} x 6 cells x 2 seeds (1, 2) = 48 runs, 15k env steps each (CPU, exp15
  hyperparameters, layer 2048 x 3, utd 20); deterministic eval (50 eps) every 1k env steps, stochastic (100 eps) +
  deterministic every 4k. Metric: stochastic success at 8k (mean of 2 seeds). Part 2: 24 runs (3 cells x 2 energies x
  4 k, seed 1). Energy-reward gate 66805095 (2.5 min): over 89 active chunks, max relative error 1.5e-15 vs the select
  energy.
- Cleanup 2026-12-07 04:40: 50 latest.pt files (28.7 GB) deleted (duplicates of final.pt); exp25 = 35 GB afterwards.
- Hypothesis "DSRL's best step = aligned select's best step, per task": NOT SUPPORTED. Ranking k0 ~ k2 > k4 >> k6 in
  every cell; 2 cells disagree with select (m2 g7, m1 g5). Window rule (k3 / ~k4) also not DSRL's best (k4 slower than
  k0-k2 in 6/6).
- Stability at the 12k stochastic eval (12 runs per step): success < .2 for k0 in 10 of 12 runs; k2 5 of 12; k4 0 of
  12; k6 0 of 12. "Most recover by 15k." Cause "unexplained".
- Reward swap prediction supported only on m1 g6 (1 of 3 cells), one seed.
- Verdict: "training-free select is not a proxy for choosing DSRL's step" (negative result).

## 4.8 exp26 aggregates (learned value -Q)
- Predictions (gap 5): P1 N x k law 6/6 panels (k0 peaks at N=4-8 then falls); best step moves later in 5/6 (m2 k0
  critic stays k1); P2 coverage effect 2/3 policies (reversed on m2); P3 gradient: "A late gradient step is not the best
  use of a learned value"; gradient <= +.37; select beats it by +.24 to +.63 (CORRECTED 2026-12-07 from "+.4-.6", which
  "held on m3 only").
- Seed replicate: P1 holds for all 4 new critics; m2 reversal "not seed noise".
- Second gap: P1 5 of 6 (fails m2 g7 k6 critic, ceiling); P2 (best gain >= collision-aware best - .10) holds 3/3;
  P3 (k6 critic exploited sooner) 2 of 3.
- Overall: "The N x k law holds for a learned energy in 15 of 16 critic runs (6 gap-5 + 4 seed-2 + 6 second-gap;
  corrected 2026-12-07 from '17 of 18')". Coverage story: holds on m1 / m3 (all 5 critic pairs), reverses on m2 (all 3).
- Falsification criterion stated in advance ("-Q select monotone in N at k0 up to N=64 with no rise in collisions, and
  best k stays k0 for both critics"): not met (law held).

## 4.9 exp27 aggregates (MC critic)
- Prediction tally (`summary.txt`): P1 6/6, P2 6/6, P3 5/6, P4 5/6. All four CONFIRMED against preregistered thresholds
  (P1 >= 5/6 and >= 4/6; P2 >= 5/6; P3 >= 4/6; P4 >= 4/6 with best gain within .05 of beta 0 in 6/6).
- Pessimism gain at k0@N64 (beta1 - beta0): m1 +.30, m2 +.12, m1 g6 +.28, m2 g7 +.26, m3 g5 +.02, m3 g8 no change.
- MC best >= DSRL best in 4/6 (m2 g7 -.002, m3 g8 -.005). Collisions at the best cells <= .06.
- Smoke 66932183 (3.5 min): 100 m2 eps (86 s on 8 workers); 2-epoch smoke critics g5 val AUC .70, g7 .76 (1,747 chunks;
  not used).

---
# 5. robomimic can (DPPO diffusion MLP, K = 8; checkpoint can_pre_diffusion_mlp_ta4_td20 state_5000)

Base success .395 (200 eps; reset seed 1000 + e, x_T seed (0, e, c)). se ~ .04-.05 per cell.

## 5.1 Best-of-N select, attractor energy (exp23; jobs 66320296, N=32: 66586221). FINAL.
- Notes: best k per N: N2 k0 +.335, N4 k1 +.36, N8 k2 +.35, N16 k3 +.35 (k0 at N16 -.22); N=32 k5 +.30 (exp23b table;
  "N32's k5 +.30 vs k3 +.29 is a tie within noise"). Sampler cost 1.24x / 1.47x / 1.92x / 2.77x (N 2/4/8/16).
- "Select beats gradient ~2.5x and shows the same law as Avoid: best k moves later as N grows."
- Gate (`scripts/exp23/gate_select.py`): candidate 0 = exp20 unsteered chunk (max |diff| = 0); selected energy never
  exceeds candidate 0's; 4-episode smoke reproduces exp20 base episode by episode.
- Full grid (exp23 data, as printed in `figures/exp28/summary.txt`, gain vs base +- se):

```text
attractor  (gain vs base ± se)
 k              N2            N4            N8           N16           N32
k0   +0.335±0.044  +0.300±0.049  +0.090±0.047  -0.220±0.044  -0.340±0.036
k1   +0.320±0.043  +0.360±0.045  +0.345±0.046  +0.295±0.050  +0.140±0.050
k2   +0.280±0.043  +0.355±0.044  +0.350±0.045  +0.320±0.048  +0.300±0.049
k3   +0.175±0.042  +0.280±0.047  +0.270±0.045  +0.350±0.045  +0.295±0.046
k4   +0.185±0.044  +0.265±0.043  +0.230±0.046  +0.265±0.046  +0.280±0.044
k5   +0.235±0.042  +0.255±0.045  +0.205±0.048  +0.215±0.049  +0.305±0.045
k6   +0.160±0.042  +0.280±0.043  +0.225±0.045  +0.215±0.045  +0.240±0.048
k7   +0.085±0.037  +0.160±0.042  +0.215±0.042  +0.230±0.043  +0.255±0.046
best k1 N4 +0.360; k<7 cells >= 0: 33/35; best k per N: N2 k0, N4 k1, N8 k2, N16 k3, N32 k5
```

## 5.2 Gradient guidance (exp20 numbers quoted in exp23; not re-run here)
- exp20 gradient best: single step +.14 (k7 @ .15), all steps +.16 (@ .4).

## 5.3 Best-of-N select, MC success critic of the frozen policy (exp28; job 66934536, 0.9 h; N=32/64 exp28d 67022044 /
67022070). FINAL.
- Critic data (job 66933216, 62 min): 4,000 base eps, reset seeds 100000 + e, success .449, 252,933 chunks; val AUC
  .897 (BCE .442 vs constant .629).
- Smoke/partial: "can beta0: b2:8 .865 (+.47; attractor best +.36)"; "can .850 at N4 -> .735 at N16" (k0, success
  rates) (PRELIMINARY, matches final).
- exp28 base rerun agrees per episode 1.000 with exp23 base.
- Full grids (`figures/exp28/summary.txt`):

```text
critic b0  (gain vs base ± se)
 k              N2            N4            N8           N16           N32           N64
k0   +0.375±0.042  +0.455±0.040  +0.420±0.043  +0.340±0.044  +0.245±0.051  +0.155±0.051
k1   +0.430±0.039  +0.460±0.039  +0.445±0.044  +0.445±0.042  +0.355±0.042  +0.295±0.045
k2   +0.390±0.040  +0.465±0.039  +0.470±0.042  +0.450±0.042  +0.380±0.045  +0.350±0.045
k3   +0.305±0.040  +0.410±0.040  +0.420±0.041  +0.420±0.043  +0.430±0.044  +0.395±0.042
k4   +0.245±0.040  +0.295±0.044  +0.360±0.042  +0.375±0.043  +0.295±0.046  +0.320±0.046
k5   +0.195±0.036  +0.240±0.043  +0.310±0.044  +0.300±0.046  +0.200±0.047  +0.270±0.045
k6   +0.170±0.038  +0.240±0.041  +0.270±0.043  +0.225±0.041  +0.230±0.042  +0.205±0.045
k7   +0.060±0.029  +0.130±0.035  +0.180±0.040  +0.160±0.038  +0.220±0.036  +0.145±0.043
best k2 N8 +0.470; k<7 cells >= 0: 42/42; best k per N: N2 k1, N4 k2, N8 k2, N16 k2, N32 k3, N64 k3

critic b1  (gain vs base ± se)
 k              N2            N4            N8           N16           N32           N64
k0   +0.320±0.039  +0.460±0.040  +0.355±0.042  +0.350±0.041  +0.275±0.046  +0.125±0.049
k1   +0.365±0.040  +0.455±0.041  +0.445±0.041  +0.425±0.042  +0.370±0.045  +0.365±0.045
k2   +0.360±0.038  +0.420±0.040  +0.490±0.039  +0.465±0.043  +0.435±0.044  +0.375±0.046
k3   +0.260±0.041  +0.395±0.042  +0.415±0.043  +0.420±0.044  +0.400±0.044  +0.400±0.046
k4   +0.210±0.042  +0.270±0.045  +0.295±0.042  +0.325±0.045  +0.280±0.043  +0.355±0.043
k5   +0.180±0.039  +0.195±0.045  +0.245±0.042  +0.250±0.046  +0.275±0.045  +0.290±0.045
k6   +0.130±0.037  +0.155±0.045  +0.225±0.041  +0.225±0.044  +0.205±0.043  +0.240±0.043
k7   +0.040±0.032  +0.085±0.038  +0.095±0.040  +0.100±0.039  +0.140±0.041  +0.135±0.039
best k2 N8 +0.490; k<7 cells >= 0: 42/42; best k per N: N2 k1, N4 k0, N8 k2, N16 k2, N32 k2, N64 k3
```

- exp28d (large N) row: beta0 k0 gain N2 -> peak -> N64 .375 -> .455 (N4) -> .155; best k by N (2..64) 1, 2, 2, 2, 3,
  3; best cell +.470 (k2, N8); beta1 k0@N64 .125 (beta0 .155).
- Preregistered checks: P3 (critic within .10 of attractor) CONFIRMED (+.47 vs +.36); P4 N x k law CONFIRMED (best k
  N16 2 >= N2 1; k0 N16 .340 < peak .455); P5 beta1 raises k0@N16 +.010 "within noise. Not informative"; exp28d (1)
  k0 >= .10 below peak at N64: -.30 CONFIRMED; (2) best k N64 3 >= N16 2 CONFIRMED; (3) beta1 keeps k0@N64 higher:
  -.03 FALSIFIED.

### 5.3a Data scaling (exp28c, job 66961990, 48 min; refit on first M episodes; k {0,2,4} x N {4,16}). FINAL.
- Scaling critic val AUC: can M100 .75 / M300 .92 / M1000 .93 ("val BCE above the constant predictor at M <= 300:
  overfit").

| M episodes | can best | can k0 N4 / N16 |
|---|---|---|
| 100 | +.130 | +.055 / -.245 |
| 300 | +.175 | +.055 / -.150 |
| 1,000 | +.295 | +.255 / +.165 |
| 4,000 | +.465 | +.455 / +.340 |

```text
critic M100  (gain vs base ± se)
 k              N4           N16
k0   +0.055±0.047  -0.245±0.040
k2   +0.130±0.047  -0.035±0.045
k4   -0.015±0.043  -0.145±0.044
best k2 N4 +0.130; k<4 cells >= 0: 2/4; best k per N: N4 k2, N16 k2

critic M300  (gain vs base ± se)
 k              N4           N16
k0   +0.055±0.047  -0.150±0.044
k2   +0.175±0.046  -0.025±0.048
k4   -0.020±0.043  -0.100±0.043
best k2 N4 +0.175; k<4 cells >= 0: 2/4; best k per N: N4 k2, N16 k2

critic M1000  (gain vs base ± se)
 k              N4           N16
k0   +0.255±0.046  +0.165±0.047
k2   +0.295±0.044  +0.290±0.046
k4   +0.150±0.043  +0.130±0.048
best k2 N4 +0.295; k<4 cells >= 0: 4/4; best k per N: N4 k2, N16 k2
```

- Predictions: "M = 1,000 within .05 of M = 4,000" FALSIFIED (-.17 on can); "M = 100 keeps >= half the gain at N = 4"
  FALSIFIED (.13 / .465); "weaker critic loses more at N = 16" PARTLY: can k0 N4 -> N16 change -.30 (M100), -.205
  (M300), -.09 (M1000), -.115 (M4000). Best step does not move with M (can k2 throughout).

### 5.3b Fresh-seed replicate (exp28e, job 12284; reset 5000 + e, x_T seed 7, 400 eps, beta 0; se ~ .03). FINAL.
- Replicate base .522 (original 200-ep base .395).

| cell | original -> replicate |
|---|---|
| k0 N4 | +.455 -> +.393 |
| k2 N4 | +.465 -> +.375 |
| k3 N4 | +.410 -> +.296 |
| k0 N64 | +.155 -> +.030 |
| k2 N64 | +.350 -> +.243 |
| k3 N64 | +.395 -> +.260 |

- Check (1) (all 12 square+can cells within ~.10): 6/12, FALSIFIED - "every cell is lower (by .05-.16)"; causes given:
  winner's curse on a 48-cell grid at se .04, higher replicate base. Check (3) k0@N64 < k0@N4: CONFIRMED (+.39 -> +.03).
  "Numbers to quote: ... can ~ +.38 at their best steps (replicate)."

## 5.4 Diagnostic / control: re-noise only (exp29; job 280269, 1 h). FINAL.
- r<k> = always execute candidate 1 of b<k>:N (no energy). Base rerun = exp28 base on 200/200 episodes.
- Re-noise-only success: r0 / r1 / r2 / r3 / r4 / r7 = .450 / .650 / .650 / .565 / .500 / .470.
- Decomposition (`figures/exp29/summary.txt`; selection gain = b<k>:N - r_k):

```text
## can: base 0.395 (200 eps); exp28 base 0.395, per-episode agreement 1.000
 k   re-noise gain             sel N2          sel N4          sel N8         sel N16         sel N32         sel N64   (selection gain = b - r_k)
k0   +0.055±0.048      +0.320±0.041    +0.400±0.041    +0.365±0.043    +0.285±0.045    +0.190±0.050    +0.100±0.048
k1   +0.255±0.045      +0.175±0.039    +0.205±0.040    +0.190±0.043    +0.190±0.041    +0.100±0.047    +0.040±0.045
k2   +0.255±0.042      +0.135±0.039    +0.210±0.039    +0.215±0.042    +0.195±0.040    +0.125±0.045    +0.095±0.046
k3   +0.170±0.043      +0.135±0.042    +0.240±0.044    +0.250±0.044    +0.250±0.042    +0.260±0.043    +0.225±0.045
k4   +0.105±0.043      +0.140±0.041    +0.190±0.047    +0.255±0.043    +0.270±0.046    +0.190±0.046    +0.215±0.047
k5   +0.090±0.040      +0.105±0.042    +0.150±0.042    +0.220±0.046    +0.210±0.042    +0.110±0.050    +0.180±0.046
k6   +0.060±0.038      +0.110±0.041    +0.180±0.040    +0.210±0.046    +0.165±0.043    +0.170±0.043    +0.145±0.045
k7   +0.075±0.035      -0.015±0.035    +0.055±0.036    +0.105±0.039    +0.085±0.041    +0.145±0.040    +0.070±0.045
best select cell k2 N8: total +0.470 = re-noise +0.255 + selection +0.215
```

- Best select cell k2 N8 +.470 = re-noise +.255 + selection +.215.
- Selection gain k0 at N 4 / 16 / 64: +.400 / +.285 / +.100; best k >= 1: k3 +.240 / k4 +.270 / k3 +.225; N32: k0
  +.190 vs k3 +.260.
- Checks: 0 PASS (r0 - base +.055); 1 CONFIRMED (re-noise +.255 at k1 and k2; "replicates Charles's norl_per_k ... his
  Gaussian-w k1 +.24"); 2 CONFIRMED (+.215 >= +.15); 3 FAILS on can (k4 +.270 vs k0 +.285 at N=16, within noise).
- Reading: "On can, about half of the best select gain is re-noising alone (+.255 of +.470)".

## 5.5 Diagnostic: step estimator transfer (exp23b; job 66588156, 17 min for can + square, 20 CPUs). FINAL.
- 9,981 attractor-active states on can; parity check (argmin of first N candidates = Guide.select) exact on 64 states.
- Calibration on can N=4 (D* = 0.432 env units). Avoid r* = 0.656 (m1 g5 N=4).

| can N | true best k (gain) | push-cal | avoid-D* | push-free | fixed-cal k1 | k0 | max-gain |
|---|---|---|---|---|---|---|---|
| 2 | k0 +.34 | k0 +.34 | k0 +.34 | k0 +.34 | k1 +.32 | k0 +.34 | k1 +.32 |
| 4 | k1 +.36 | (cal) | k1 +.36 | k2 +.35 | (cal) | k0 +.30 | k1 +.36 |
| 8 | k2 +.35 | k2 +.35 | k2 +.35 | k3 +.27 | k1 +.34 | k0 +.09 | k0 +.09 |
| 16 | k3 +.35 | k3 +.35 | k3 +.35 | k4 +.27 | k1 +.29 | k0 -.22 | k0 -.22 |
| 32 | k5 +.30 | k3 +.29 | k3 +.29 | k4 +.28 | k1 +.14 | k0 -.34 | k0 -.34 |

- Mean regret on can: push-cal .003 (4 cells; calibrated on N=8 also .003; on N=2 .049); avoid-D* .002 (5 cells);
  push-free .039; fixed-cal .06 (.024 with N=8, .38 with N=2); k0 .31; max-gain .30.
- avoid-D* with r* from other Avoid cells: m1 g6 N4 r* .67 -> regret .008; m2 g5 N8 .80 -> .020; m3 g5 N2 .53 -> .022;
  m1 g5 N8 .54 -> .022.
- Caveat: "near the optimum, the can gain curve is flat. For N 4-16, k1-k3 lie within ~.02 (se ~.045)". Tolerated push
  ~0.5-0.8 x spread(k0) in both settings.

# 6. robomimic square (DPPO diffusion MLP, K = 8)

Base success .465 (200 eps). se ~ .04.

## 6.1 Best-of-N select, attractor energy (exp23; N=32 at k6/k7 from job 66586221). FINAL (negative).
- Notes: "select hurts at k0-k6, more with N (N16 k1 -.30); only k7 is >= 0 (+.03..+.075, n.s.)". "The attractor
  energy is wrong for square's insertion phase."
- Full grid (`figures/exp28/summary.txt`):

```text
attractor  (gain vs base ± se)
 k              N2            N4            N8           N16           N32
k0   -0.025±0.047  -0.155±0.044  -0.235±0.043  -0.280±0.044              
k1   -0.030±0.045  -0.135±0.045  -0.220±0.046  -0.300±0.041              
k2   -0.015±0.043  -0.080±0.047  -0.190±0.042  -0.255±0.044              
k3   +0.005±0.044  -0.070±0.047  -0.195±0.043  -0.245±0.045              
k4   -0.005±0.045  -0.030±0.045  -0.195±0.042  -0.210±0.046              
k5   -0.020±0.044  -0.025±0.046  -0.155±0.046  -0.235±0.046              
k6   -0.045±0.042  -0.105±0.043  -0.110±0.041  -0.165±0.045  -0.210±0.042
k7   +0.075±0.037  +0.030±0.037  +0.050±0.039  +0.045±0.042  +0.020±0.041
best k7 N2 +0.075; k<7 cells >= 0: 1/29; best k per N: N2 k7, N4 k7, N8 k7, N16 k7, N32 k7
```

## 6.2 Gradient guidance (exp20, quoted in exp23)
- exp20 gradient also hurts: all -.12 / -.31.

## 6.3 Best-of-N select, MC success critic (exp28; job 66934518, 1.5 h; N=32/64 exp28d 67022005 / 67022037). FINAL.
- Critic data: 4,000 base eps, success .491, 322,910 chunks; val AUC .900 (BCE .624 vs constant .671); "Square's
  per-chunk BCE gain is small despite the AUC: success is decided late (insertion)".
- Smoke (inside 66933216; plumbing check only, "not evidence"): 30-episode critic, 14-episode select: base .43, b0:4
  .29, b7:4 .64. Sampler 15.8 ms (base) / 28 ms (N=4) per batch-7 call.
- Partial read 18:00 (PRELIMINARY): "square beta0: base .465 -> b3:4 / b4:4 .855 (+.39)".
- Full grids:

```text
critic b0  (gain vs base ± se)
 k              N2            N4            N8           N16           N32           N64
k0   +0.195±0.044  +0.320±0.041  +0.265±0.043  +0.285±0.045  +0.200±0.049  +0.195±0.048
k1   +0.280±0.041  +0.355±0.041  +0.340±0.043  +0.295±0.042  +0.300±0.043  +0.260±0.047
k2   +0.290±0.041  +0.370±0.040  +0.390±0.042  +0.325±0.042  +0.260±0.043  +0.275±0.044
k3   +0.245±0.042  +0.390±0.041  +0.370±0.041  +0.395±0.040  +0.360±0.044  +0.340±0.040
k4   +0.245±0.042  +0.390±0.041  +0.375±0.042  +0.360±0.041  +0.360±0.043  +0.405±0.040
k5   +0.210±0.040  +0.310±0.043  +0.325±0.042  +0.385±0.043  +0.370±0.042  +0.325±0.042
k6   +0.205±0.042  +0.300±0.039  +0.285±0.042  +0.350±0.039  +0.325±0.041  +0.395±0.042
k7   +0.085±0.037  +0.130±0.037  +0.140±0.041  +0.210±0.044  +0.180±0.041  +0.180±0.043
best k4 N64 +0.405; k<7 cells >= 0: 42/42; best k per N: N2 k2, N4 k3, N8 k2, N16 k3, N32 k5, N64 k4

critic b1  (gain vs base ± se)
 k              N2            N4            N8           N16           N32           N64
k0   +0.240±0.040  +0.345±0.040  +0.310±0.042  +0.300±0.043  +0.220±0.044  +0.185±0.049
k1   +0.260±0.042  +0.300±0.041  +0.310±0.041  +0.310±0.043  +0.340±0.045  +0.275±0.047
k2   +0.250±0.041  +0.320±0.044  +0.340±0.045  +0.345±0.043  +0.330±0.043  +0.270±0.045
k3   +0.270±0.042  +0.305±0.042  +0.315±0.040  +0.375±0.043  +0.355±0.042  +0.345±0.045
k4   +0.275±0.041  +0.315±0.042  +0.355±0.042  +0.370±0.042  +0.365±0.044  +0.325±0.044
k5   +0.225±0.038  +0.340±0.040  +0.355±0.042  +0.340±0.041  +0.345±0.042  +0.330±0.041
k6   +0.155±0.038  +0.270±0.039  +0.305±0.040  +0.360±0.043  +0.335±0.040  +0.330±0.040
k7   +0.050±0.039  +0.095±0.041  +0.115±0.039  +0.195±0.042  +0.210±0.043  +0.200±0.043
best k3 N16 +0.375; k<7 cells >= 0: 42/42; best k per N: N2 k4, N4 k0, N8 k4, N16 k3, N32 k4, N64 k3
```

- exp28d row: beta0 k0 gain N2 -> peak -> N64 .195 -> .320 (N4) -> .195; best k by N (2..64) 2, 3, 2, 3, 5, 4; best
  cell +.405 (k4, N64); beta1 k0@N64 .185 (beta0 .195).
- Preregistered checks: P1 best >= +.10: +.395 CONFIRMED (at N <= 16; +.405 with N64); P2 >= 50 % of k<7 cells >= 0:
  28/28 CONFIRMED (42/42 incl. N32/64, both beta); P4 N x k law CONFIRMED (best k N16 3 >= N2 2; k0 N16 .285 < peak
  .320); P5 beta1 raises k0@N16 +.015 (within noise); exp28d (1) k0 at N64 -.125 below peak CONFIRMED; (2) best k N64 4
  >= N16 3 CONFIRMED; (3) beta1 keeps k0@N64 higher -.01 FALSIFIED.
- Summary-table row: attractor best +.075 (k7, N2), attractor k<last cells >= 0 1/29; critic beta0 best +.395 (k3,
  N16; k3/k4 N4 +.39); critic k<last cells >= 0 28/28; critic beta1 best +.375.

### 6.3a Data scaling (exp28c). FINAL.
- Scaling critic val AUC: square M100 .79 / M300 .86 / M1000 .89.

| M episodes | square best | square k0 N4 / N16 |
|---|---|---|
| 100 | +.075 | -.02 / -.105 |
| 300 | +.170 | +.11 / +.05 |
| 1,000 | +.260 | +.22 / +.115 |
| 4,000 | +.390 | +.32 / +.285 |

```text
critic M100  (gain vs base ± se)
 k              N4           N16
k0   -0.020±0.046  -0.105±0.047
k2   +0.075±0.048  -0.010±0.046
k4   +0.030±0.048  +0.025±0.048
best k2 N4 +0.075; k<4 cells >= 0: 1/4; best k per N: N4 k2, N16 k4

critic M300  (gain vs base ± se)
 k              N4           N16
k0   +0.110±0.049  +0.050±0.047
k2   +0.115±0.047  +0.075±0.044
k4   +0.170±0.047  +0.140±0.048
best k4 N4 +0.170; k<4 cells >= 0: 4/4; best k per N: N4 k4, N16 k4

critic M1000  (gain vs base ± se)
 k              N4           N16
k0   +0.220±0.044  +0.115±0.046
k2   +0.215±0.048  +0.220±0.042
k4   +0.255±0.047  +0.260±0.044
best k4 N16 +0.260; k<4 cells >= 0: 4/4; best k per N: N4 k4, N16 k4
```

- "M = 1,000 within .05 of M = 4,000" FALSIFIED (-.13); "M = 100 keeps >= half" FALSIFIED (.075 / .39); weaker-critic
  N16 loss: square -.085 / -.06 / -.105 / -.035, "no clear order". Best step square k4 at M300 / M1000, k3-k4 at M4000.

### 6.3b Fresh-seed replicate (exp28e, job 12284; 400 eps). FINAL.
- Replicate base .517 (original .465).

| cell | original -> replicate |
|---|---|
| k0 N4 | +.320 -> +.268 |
| k3 N4 | +.390 -> +.308 |
| k4 N4 | +.390 -> +.303 |
| k0 N64 | +.195 -> +.033 |
| k3 N64 | +.340 -> +.255 |
| k4 N64 | +.405 -> +.278 |

- Check (2) square best replicated >= +.30: +.308 CONFIRMED. Check (3) k0@N64 < k0@N4: CONFIRMED (+.27 -> +.03).
  "Numbers to quote: square ~ +.30".

## 6.4 Diagnostic / control: re-noise only (exp29). FINAL.
- Re-noise-only success: r0 / r1 / r2 / r3 / r4 / r7 = .510 / .555 / .560 / .565 / .515 / .480.

```text
## square: base 0.465 (200 eps); exp28 base 0.465, per-episode agreement 1.000
 k   re-noise gain             sel N2          sel N4          sel N8         sel N16         sel N32         sel N64   (selection gain = b - r_k)
k0   +0.045±0.046      +0.150±0.044    +0.275±0.042    +0.220±0.045    +0.240±0.041    +0.155±0.047    +0.150±0.047
k1   +0.090±0.043      +0.190±0.042    +0.265±0.040    +0.250±0.044    +0.205±0.043    +0.210±0.045    +0.170±0.048
k2   +0.095±0.045      +0.195±0.039    +0.275±0.039    +0.295±0.042    +0.230±0.043    +0.165±0.045    +0.180±0.045
k3   +0.100±0.044      +0.145±0.042    +0.290±0.040    +0.270±0.042    +0.295±0.039    +0.260±0.041    +0.240±0.042
k4   +0.050±0.046      +0.195±0.042    +0.340±0.044    +0.325±0.041    +0.310±0.040    +0.310±0.043    +0.355±0.042
k5   +0.115±0.044      +0.095±0.042    +0.195±0.042    +0.210±0.043    +0.270±0.041    +0.255±0.042    +0.210±0.042
k6   +0.040±0.044      +0.165±0.042    +0.260±0.043    +0.245±0.042    +0.310±0.040    +0.285±0.041    +0.355±0.044
k7   +0.015±0.038      +0.070±0.040    +0.115±0.040    +0.125±0.043    +0.195±0.042    +0.165±0.040    +0.165±0.040
best select cell k4 N64: total +0.405 = re-noise +0.050 + selection +0.355
```

- Best cell k4 N64 +.405 = re-noise +.050 + selection +.355. Selection gain k0 at N 4/16/64: +.275 / +.240 / +.150;
  best k >= 1: k4 +.340 / k4 +.310 / k4 +.355 (k6 N64 also +0.355 in the grid).
- Checks: 0 PASS (r0 - base +.045); 2 CONFIRMED (+.355); 3 PASS on square (k4 +.310 vs k0 +.240 at N=16).
- "Square's gain is almost all selection (re-noise <= +.115 at every k)."

## 6.5 Diagnostic: step estimator (exp23b)
- 10,898 attractor-active states. "On square, every rule fails (regret .16-.22)" because the attractor is misaligned.

---

# 7. robomimic transport (DPPO diffusion MLP, K = 20; k grid {0, 3, 5, 8, 11, 14, 16, 19})

Base success .155 (exp23, 200 eps). exp28 base rerun .145, per-episode agreement .850 (not bit-reproducible); exp29
base .145, agreement .880.

## 7.1 Best-of-N select, attractor energy (exp23; jobs 66320300 / 66320303). FINAL (weak).
- Notes: "small gains, +.10 at best (k16, N 2/8/16; se .04)". Classified "energy not aligned / no effect".
- Full grid (`figures/exp28/summary.txt`):

```text
attractor  (gain vs base ± se)
 k              N2            N4            N8           N16
k0   +0.075±0.037  +0.050±0.038  +0.040±0.036  -0.040±0.033
k3   +0.100±0.039  +0.080±0.038  +0.030±0.036  -0.020±0.035
k5   +0.040±0.037  +0.095±0.040  +0.020±0.037  +0.035±0.036
k8   +0.075±0.037  +0.080±0.038  +0.085±0.037  +0.020±0.037
k11   +0.075±0.037  +0.085±0.038  +0.065±0.039  -0.015±0.034
k14   +0.050±0.036  +0.085±0.037  +0.050±0.039  +0.090±0.036
k16   +0.105±0.038  +0.070±0.037  +0.105±0.039  +0.105±0.040
k19   +0.020±0.030  +0.030±0.032  +0.055±0.032  +0.090±0.032
best k16 N16 +0.105; k<19 cells >= 0: 25/28; best k per N: N2 k16, N4 k5, N8 k16, N16 k16
```

## 7.2 Gradient guidance (exp20, quoted in exp23)
- exp20 gradient best single +.095 (k2 @ .4), all +.05.

## 7.3 Best-of-N select, MC success critic (exp28b; collection 66962011, 2.4 h; grid 66962030 / 66962053, transport_b
~4.5 h; N=32 exp28e job 12303, 2.3 h). FINAL.
- Critic: 3,000 eps (26 workers), 286,633 chunks, success .182; val AUC .897, val BCE .659 vs constant .495
  ("miscalibrated but ranks well").
- Preregistered: best >= +.15: CONFIRMED (+.26); k0 at N=16 below peak: CONFIRMED (.130 < .225). Gains paired with
  exp23 base .155.
- "transport (partial)" row in the first results table (best +.260 (k5 N4, k8 N16), 22/22 k<19 cells >= 0) is
  PARTIAL, superseded by the full grid below (33/33).
- Full grid incl. N32:

```text
critic b0  (gain vs base ± se)
 k              N2            N4            N8           N16           N32
k0   +0.180±0.041  +0.225±0.039  +0.140±0.038  +0.130±0.043  +0.010±0.037
k3   +0.170±0.041  +0.215±0.044  +0.185±0.041  +0.160±0.041              
k5   +0.195±0.041  +0.260±0.043  +0.235±0.042  +0.140±0.043  +0.075±0.039
k8   +0.175±0.036  +0.235±0.041  +0.215±0.039  +0.260±0.044  +0.145±0.039
k11   +0.135±0.040  +0.220±0.040  +0.155±0.043  +0.200±0.042  +0.185±0.039
k14   +0.155±0.038  +0.115±0.039  +0.150±0.039  +0.190±0.042              
k16   +0.110±0.039  +0.160±0.038  +0.175±0.042  +0.180±0.037  +0.170±0.040
k19   +0.030±0.031  +0.050±0.033  +0.040±0.031  +0.040±0.032              
best k8 N16 +0.260; k<19 cells >= 0: 33/33; best k per N: N2 k5, N4 k5, N8 k5, N16 k8, N32 k11
```

- exp28e N=32 (job 12303; summary job 58478): k0 +.010, k5 +.075, k8 +.145, k11 +.185, k16 +.170 (se ~ .04). Best k by
  N: 5, 5, 5, 8, 11 (N = 2..32); k0 .225 (N4) -> .010 (N32). Checks: k0 at N32 <= N16 value (+.13): +.01 CONFIRMED;
  best k at N32 >= 8: k11 CONFIRMED. "the best step moves 5 -> 8 -> 11 as N doubles from 8 to 32."

## 7.4 Diagnostic / control: re-noise only (exp29; job 280286, 2.5 h). FINAL.
- Re-noise-only success: r0 / r3 / r5 / r8 / r11 / r14 / r16 / r19 = .185 / .220 / .255 / .235 / .240 / .190 / .195 /
  .230 (gains +.040 to +.110). Gains vs base .145 (so differ slightly from exp28's .155-based numbers).

```text
## transport: base 0.145 (200 eps); exp28 base 0.145, per-episode agreement 0.880
 k   re-noise gain             sel N2          sel N4          sel N8         sel N16         sel N32   (selection gain = b - r_k)
k0   +0.040±0.037      +0.150±0.042    +0.195±0.044    +0.110±0.042    +0.100±0.044    -0.020±0.039
k3   +0.075±0.039      +0.105±0.044    +0.150±0.043    +0.120±0.043    +0.095±0.045               -
k5   +0.110±0.039      +0.095±0.042    +0.160±0.045    +0.135±0.045    +0.040±0.044    -0.025±0.044
k8   +0.090±0.040      +0.095±0.041    +0.155±0.045    +0.135±0.046    +0.180±0.047    +0.065±0.045
k11  +0.095±0.037      +0.050±0.042    +0.135±0.044    +0.070±0.043    +0.115±0.046    +0.100±0.045
k14  +0.045±0.036      +0.120±0.039    +0.080±0.040    +0.115±0.040    +0.155±0.044               -
k16  +0.050±0.035      +0.070±0.041    +0.120±0.036    +0.135±0.041    +0.140±0.043    +0.130±0.043
k19  +0.085±0.032      -0.045±0.034    -0.025±0.036    -0.035±0.039    -0.035±0.038               -
best select cell k5 N4: total +0.270 = re-noise +0.110 + selection +0.160
```

- Best cell k5 N4 +.270 = re-noise +.110 + selection +.160 (k8 N16 +.270 = +.090 + .180).
- Selection gain k0 at N 4/16/32: +.195 / +.100 / -.020; best k >= 1: k5 +.160 / k8 +.180 / k16 +.130.
- Checks: 0 PASS (agreement within .05, amended prereg); 2 CONFIRMED (+.160 >= +.08); 3 PASS (k8 +.180 vs k0 +.100).

---

# 8. robomimic "td20" (second transport checkpoint `transport_pre_diffusion_mlp_ta8_td20@8000`, per
scripts/exp21/slurm/restore_assets.sbatch)

## 8.1 Best-of-N select, attractor energy (exp23, job 66586242, 2 h 08 min). FINAL (null).
- Base success .13; 200 eps per cell; N 2/4/8/16 x k 0, 3, 5, 8, 11, 14, 16, 19.
- Every cell in [-.035, +.10], se ~ .035. Best per N: +.04 / +.065 / +.10 / +.085 at k14 / k5 / k3 / k19 ("no
  structure"; max over 32 cells inflated by selection).
- Gradient guidance (exp20) "also ~ 0". Classified "null task for this energy".
- No full grid in the notes or figure files.

---

# 9. robomimic cross-task aggregates

- exp23: can = select works (+.35, law holds); square = select hurts (attractor misaligned); transport and td20 = null.
- exp28 prediction checks: P1 CONFIRMED, P2 CONFIRMED, P3 CONFIRMED, P4 CONFIRMED on 3 tasks ("milder than on Avoid":
  k0 stays strongly positive at N16), P5 not informative; exp28d (1) CONFIRMED, (2) CONFIRMED, (3) FALSIFIED ("on
  robomimic the ensemble spread does not track the exploited error"; possible reason untested).
- exp28e replicate: check (1) 6/12 FALSIFIED; (2) CONFIRMED; (3) CONFIRMED.
- exp29: checks 0, 1, 2 pass on all tasks; check 3 PASS 2 of 3 ("Each margin is within ~2 se; only the pattern across N
  is clear"). k0 selection gain falls with N: can +.400 -> +.100 (N4 -> N64), square +.275 -> +.150, transport +.195
  -> -.020. "The sampler-temperature confound is real and large only on can". exp29 does not test RL vs DSRL ("still
  needs the temperature-matched DSRL control").
- exp23b: push-cal / avoid-D* transfer from Avoid to can (regret .002-.003); fails on square (.16-.22).

---
# 10. pi0.5 on LIBERO (flow policy, K = 10, k0-k9; exp24 side study)

## 10.1 Diagnostic: commitment curve (job 66587235, kempner_requeue 4 GPUs, 56 min). FINAL.
Fraction of episodes whose first-lifted object differs from base after energy-free re-noise r<k> (paired, 200 eps per
k, generic prompts, inits 0-19). se ~ .02.

libero_object (base success .67), `commitment.csv`:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| p_differs | .075 | .095 | .080 | .100 | .070 | .070 | .085 | .090 | .070 | .055 |
| se | 0.0186 | 0.0207 | 0.0192 | 0.0212 | 0.018 | 0.018 | 0.0197 | 0.0202 | 0.018 | 0.0161 |

libero_spatial (base success .83):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| p_differs | .125 | .130 | .085 | .120 | .095 | .045 | .125 | .100 | .090 | .120 |
| se | 0.0234 | 0.0238 | 0.0197 | 0.023 | 0.0207 | 0.0147 | 0.0234 | 0.0212 | 0.0202 | 0.023 |

- Success-flip rate about equal to first-lifted flip rate. Executed-chunk change (disp) falls from .083 (k0) to .034
  (k9) on object.
- Quoted exp21 context: select never redirects (0/1200) and adds at most +.07 on generic prompts; gradient guidance
  redirect k9 +.48.

## 10.2 Diagnostic: flip-rate probe on new suites (job 66651191, 31 min). PARTIAL (libero_goal FAILED).
- libero_goal: not run; the target is a region (`wooden_cabinet_1_middle_region`), no object position; no fallback.
- libero_10 (200 eps per condition):

| prompt | base success | P(first lifted differs) r0 | r5 | P(success flips) r0 |
|---|---|---|---|---|
| "pick up an object" | .74 | .045 | .045 | .13 |
| "complete the task" | .74 | .055 | .025 | .16 |

- Flips concentrated in tasks 0-2. Phase 2 (select-redirect) dropped (prediction ~ 0).

## 10.3 Redirect on libero_10, inits 0-9 (job 66670591, 30 min; 100 eps; base lifted-target .24; lambda calibrated to
disp .3 / .6). FINAL.

| condition | gain (se) | instr. success | sampler time |
|---|---|---|---|
| k9 | +.15 (.048) / +.30 (.070) | .19 / .04 | 0.95x / 0.92x |
| k8 | +.14 / +.31 (.058) | .30 / .08 | 0.97x / 0.90x |
| k5 | +.18 / +.30 (.058) | .50 / .21 | 0.92x / 0.91x |
| k8-9 | +.05 / +.27 | .30 / .09 | 1.00x / 0.94x |
| all | +.05 / +.28 (.065) | .32 / .12 | 1.19x / 1.15x |
| k0 (lambda 4.7e5 / 6.5e5) | -.01 / +.06 | .49 / .29 | 0.98x / 0.92x |
| select b0 / b4 / b8, N=8 | -.01 / .00 / -.01 | .69-.70 | 5.0x |
| r0 | .00 | .70 | 1.34x |

## 10.4 Replicate on held-out inits (job 66800325) and k2 replicate (e24-redirk2 66817476, 12 min). FINAL.
Large-lambda lift gain (se), instruction success left:

| condition | inits 0-9 (pooled dirs) | inits 10-19 | inits 20-29 |
|---|---|---|---|
| k9 (large lambda) | +.30 (.07), instr .04 | +.33 (.06), instr .00 | +.38 (.07), instr .02 |
| all (large lambda) | +.28 (.07), instr .12 | +.24 (.07), instr .06 | +.23 (.06), instr .08 |
| k5 (large lambda) | +.30 (.06), instr .21 | +.26 (.06), instr .23 | |
| k2 (large lambda) | +.36 (.05), instr .38 | | |
| select b0/b4/b8:8 | <= .01 | | |

- Pooled inits 0-9, matched lift ~ +.30: instruction success left k2 .38, k5 .21, k7 .18, k8 .08, k9 .04 (base .70).
- k2 replicate (lift gain / instruction success; small lambda, large lambda; base instruction .70):

| step | inits 0-9 | inits 10-19 | inits 20-29 |
|---|---|---|---|
| k2 | +.25 / .49, +.36 / .38 | +.20 / .47, +.22 / .37 | +.21 / .53, +.26 / .38 |
| k5 | +.18 / .50, +.30 / .21 | +.26 / .47, +.26 / .23 | +.21 / .50, +.26 / .25 |
| k7 | +.14 / .48, +.31 / .18 | +.22 / .45, +.24 / .16 | |
| k9 | +.15 / .19, +.30 / .04 | +.09 / .13, +.33 / .00 | +.12 / .18, +.38 / .02 |
| all | +.05 / .32, +.28 / .12 | +.09 / .27, +.24 / .06 | +.11 / .29, +.23 / .08 |

- Preregistered: part 1 (k2 lift within +-.08 of k9 at large target) FAILED on inits 10-29 (k2 +.22 / +.26 vs k9 +.33 /
  +.38); part 2 (k2 keeps >= .25 instruction, k9 <= .05) HELD (.37 / .38 vs .00 / .02).
- Full trade-off data (`figures/exp24/libero_tradeoff.csv`; condition = step:lambda):

| init set | condition | lambda rank | n | lift gain | instr lift |
|---|---|---|---|---|---|
| inits 0-9 | k2:111000 | small | 100 | 0.25 | 0.49 |
| inits 0-9 | k2:162000 | large | 100 | 0.36 | 0.38 |
| inits 0-9 | k5:13000 | small | 100 | 0.18 | 0.5 |
| inits 0-9 | k5:29600 | large | 100 | 0.3 | 0.21 |
| inits 0-9 | k7:3060 | small | 100 | 0.14 | 0.48 |
| inits 0-9 | k7:6950 | large | 100 | 0.31 | 0.18 |
| inits 0-9 | k8:1350 | small | 100 | 0.14 | 0.3 |
| inits 0-9 | k8:2700 | large | 100 | 0.31 | 0.08 |
| inits 0-9 | k9:463 | small | 100 | 0.15 | 0.19 |
| inits 0-9 | k9:926 | large | 100 | 0.3 | 0.04 |
| inits 0-9 | all:263 | small | 100 | 0.05 | 0.32 |
| inits 0-9 | all:494 | large | 100 | 0.28 | 0.12 |
| inits 10-19 | k2:111000 | small | 100 | 0.2 | 0.47 |
| inits 10-19 | k2:162000 | large | 100 | 0.22 | 0.37 |
| inits 10-19 | k5:13000 | small | 100 | 0.26 | 0.47 |
| inits 10-19 | k5:29600 | large | 100 | 0.26 | 0.23 |
| inits 10-19 | k7:3060 | small | 100 | 0.22 | 0.45 |
| inits 10-19 | k7:6950 | large | 100 | 0.24 | 0.16 |
| inits 10-19 | k8:1350 | small | 100 | 0.11 | 0.28 |
| inits 10-19 | k8:2700 | large | 100 | 0.21 | 0.06 |
| inits 10-19 | k9:463 | small | 100 | 0.09 | 0.13 |
| inits 10-19 | k9:926 | large | 100 | 0.33 | 0.0 |
| inits 10-19 | all:263 | small | 100 | 0.09 | 0.27 |
| inits 10-19 | all:494 | large | 100 | 0.24 | 0.06 |
| inits 20-29 | k2:111000 | small | 100 | 0.21 | 0.53 |
| inits 20-29 | k2:162000 | large | 100 | 0.26 | 0.38 |
| inits 20-29 | k5:13000 | small | 100 | 0.21 | 0.5 |
| inits 20-29 | k5:29600 | large | 100 | 0.26 | 0.25 |
| inits 20-29 | k9:463 | small | 100 | 0.12 | 0.18 |
| inits 20-29 | k9:926 | large | 100 | 0.38 | 0.02 |
| inits 20-29 | all:263 | small | 100 | 0.11 | 0.29 |
| inits 20-29 | all:494 | large | 100 | 0.23 | 0.08 |

---

# 11. Compute / cost, invalidating bugs, measurement problems

## 11.1 Compute and rollout cost (as stated)
- exp23: 3 shared jobs, 32 CPUs each (4 packed runs x (7 sim workers + 1 main)); 200 eps per condition. exp23b
  estimator job 17 min (20 CPUs; ran on `shared` because kempner_cpu's 32-CPU per-user cap was taken). td20 2 h 08 min.
  Select sampler cost on can 1.24x / 1.47x / 1.92x / 2.77x (N 2/4/8/16).
- exp24: iterated select gap 5 1 h 48 min, gap 6 1 h 13 min; held-out jobs 2 h 01 - 2 h 10 min; collision-aware m3
  1 h 29 / 1 h 31 min; m1 g5 N-scan 36 min; aligned tests 1 h 41 / 2 h 03 / 1 h 52 min; hybrid 36-50 min; margin .02
  0.8-1.8 h; seed-1 1.0-1.75 h; estimator 4 min; pi0.5 jobs 12-56 min on 4 requeue GPUs. Wall per call (batch 16):
  b2:4 13.0 ms, b2:8 17.8 ms, s2-6:4 27.5 ms, s1-3-6:4 41.1 ms; hybrid 27 ms vs select 16 ms.
- exp25: gate ~3.5 cores, 8 GB, ~4.6 env steps/s per run; in production 8 runs per 28-CPU job (100 GB, 5 h) ran at
  ~0.7-1.2 env steps/s; most runs reached 15k in 3.8-4.5 h. final.pt 548 MB per run; after cleanup exp25 = 35 GB.
  Recommendation: 6 runs per job or a 7 h limit.
- exp26: per call (batch 13) base 30 ms, b.:64 157 ms, k7 53 ms, all 206 ms; ~250 s per 400-episode condition; jobs 28
  CPUs, 4.5 h limit.
- exp27: collection 39 min (27 CPUs, 3 x 4,000 eps); grid jobs 2.1-3.0 h (28 CPUs).
- exp28: collection 62 min (30 CPUs); grids 1.5 h / 0.9 h; scaling 48 min; transport collection 2.4 h; transport grids
  up to ~4.5 h; large N 1.1-1.2 h; transport N32 2.3 h. Square smoke: sampler 15.8 ms (base) / 28 ms (N=4) per batch-7
  call.
- exp29: 1 h (can + square), 2.5 h (transport), 28 CPUs.
- exp24 cost_gain NFE accounting (PENDING choice): branch at k adds 8-k evaluations; backward pass counts 2.

## 11.2 Invalidating bugs and measurement problems
- exp25 INVALID metric 1: "Missing early evals. No evaluations ran between 1k and 4k env steps" (initial rollouts
  bypass the eval callback), so learning curves start at 5k / 8k.
- exp25 INVALID metric 2: "Degenerate k0 det evals" (deterministic actor + deterministic reset -> 50 identical
  episodes); "the first summary's 'AUC 0.800' rows for k0 were exactly this" (RETRACTED). Arms compared on stochastic
  evals at 8k instead.
- exp25: ~7 runs (several k2 / k4 arms and the seed-1 m3 job) hit the 5 h limit at ~11-13k steps without final.pt;
  comparison uses the last env step every run reached (`summary.py --last`).
- `figures/exp25_stoch_table.txt` (referenced by exp25 as the stochastic table) contains only the error line
  "/bin/bash: /.venv-pi05/bin/python: No such file or directory"; the table exists only in the notes.
- exp24: first margin .02 submission failed ("the command files repeated the script path"); resubmitted.
- exp24 flip probe: libero_goal lines failed (region target).
- exp26 second-gap jobs: suspended by a cluster outage at 09:32 (controller unreachable ~09:50-10:05) at ~70-85 %;
  resumed and completed 13:14-13:47; runs skip finished conditions.
- exp27b: avoid_estimators.py had not been updated for exp26's energy(..., obs) signature; fixed (identical output for
  hand-written energies). D* applied only on attractor-active states while the critic is active on every chunk
  (recorded choice).
- Transport rollouts are not bit-reproducible (base agreement .850 in exp28, .880 in exp29); pairing weaker.
- exp28 scaling critics at M <= 300 overfit (val BCE above constant).
- exp28e winner's curse: replicated cells all .05-.16 lower than originals.

## 11.3 Author corrections (CORRECTED / RETRACTED readings)
- exp24: "tolerated push measures trust" reading corrected (push estimator does not detect alignment).
- exp24: aligned hybrid "worse than select alone" -> "holds for 2 of 4 cells only".
- exp26: select-over-gradient margin "+.4-.6" corrected to "+.24 to +.63".
- exp26: "17 of 18" corrected to "15 of 16".
- exp25: k0 "AUC 0.800" rows retracted (degenerate eval).

---

# 12. Ambiguities and inconsistencies noticed (not resolved; numbers above copied as written)
- "td20": exp23 never defines it; scripts map it to `transport_pre_diffusion_mlp_ta8_td20@8000`, a second transport
  checkpoint. Treated here as its own model.
- exp24 aligned-estimator example "m3 g5 N=16, push-cal k6 (.28) vs truth k0 (.89)": .89 does not match any gain for
  this cell (+.71 at k0 N16); it is probably a target rate (.185 + .7075 = .8925, derived), so (.28) is probably k6's
  rate too.
- Small disagreements between tables of the same quantity: m1 g6 k7 gradient +.50 (regime table) vs +.49 (hybrid
  table) vs 0.495 (cost_gain.csv); m2 g7 k7 gradient +.16 (regime) vs +.15 (hybrid section); m1 g6 base support .355
  (exp24) vs .36 (exp25); can attractor N32 k5 "+.30" (exp23b) vs 0.305 (summary.txt).
- exp27 results table leaves base blank for the second gaps ("base rates for the second gaps are in exp26"), but exp26
  gives only m2 g7 base .50 explicitly.
- exp28 P1 quotes square best +.395 (k3, N16) at N <= 16; the final grid best is +.405 (k4, N64).
- exp24 m3 g8 gradient: first-results "k7 +.37" vs final "+.65" (different disp targets; the +.37 is the small-target
  value).
- exp25 m2 g5 reward-swap k2 15k value is "-" in the notes (missing).
- m3 critics in exp26 gap-5 runs are seed-2 (seed-1 m3 DSRL runs timed out); m3 g8 second-gap critics also seed-2.
- exp26 value_nk.csv grids correspond to the seed-1 (m1, m2) / seed-2 (m3) critics; seed-2 replicate critics for m1/m2
  have only the k0-gain rows in the notes, no grids.
- Policy id mapping m1/m2/m3 = avoid_d56/d57/d58 confirmed in scripts/exp15/tasks.py.
