# exp24: iterated branch-and-select vs one-step select, and the pi0.5 commitment curve (2026-12-06)

## Question
Selecting once at the best step k is the single-step method. How much does selecting at two or three steps buy at
matched compute? This is the select-side counterpart of "one gradient step vs OmniGuide at every step" (exp19 / exp21).

## Design (plan)
- `s<k1>-<k2>-...:<n>` (`Steer.iselect` in scripts/exp21/avoid_guidance.py). Stage 1 draws n candidates exactly as
  `b<k1>:<n>` does (same noise stream rng(seed, e, c, 99)), so a one-stage s reproduces b. Each later stage re-noises
  the current selection's denoising path again at k_s with n-1 fresh noises (rng(seed, e, c, 99 - s)); candidate 0 is
  the current selection, so the selected energy never rises. Sampling uses `adsrl/sampler.multi_steered_ddim_sample`
  (several re-noise events per sample; one event reproduces `steered_ddim_sample`).
- Compute: an S-stage select at n costs S·n denoising passes (candidate 0 recomputed; it could be cached).
  It is compared with one-step `b<k>:<N>` at N = S·n, using the exp21 results on the same episode noise stream
  (pairs by episode id with base).
- Grid: Avoid m1, gaps 5 and 6, every pair k1 < k2 in 0..7, at n = 2, 4, 8. Three-stage s1-3-6:4 and s2-4-6:4.
  400 episodes per condition. Outputs go to `exp21/avoid/m{5,6}/iselect_n{2,4,8}`.
- Gate (scripts/exp24/gate_iselect.py, job 66587673) checks:
  - one-event parity;
  - s<k>:8 == b<k>:8;
  - monotone energy across stages;
  - timing.
- Production jobs 66587748 (gap 5, shared) and 66587750 (gap 6, kempner_cpu) run afterok on the gate.

## pi0.5 commitment curve (plan)
- Energy-free re-noise `r<k>` (pi05_guidance.py `parse_select`, force = candidate 1 always executed) at k = 0..9,
  plus base.
- Generic prompts on libero_object and libero_spatial (the exp21 generic prompts), inits 0-19, 200 episodes per
  condition.
- Readout: P(first lifted object differs from base) per k, the analogue of the Avoid commitment curve.
- Job 66587235 (kempner_requeue, 4 GPUs). Outputs in `pi05/exp21/commit/{object,spatial}/{a,b}`.

## Held-out test of the regime rule and the step estimator (plan, predictions written before any rollout)
- New cells, never steered before. Base level-3 support (from exp21 base rollouts):
  - m2 gap 7: .50
  - m3 gap 8: .35
  - m2 gap 8: 0
  - m3 gap 7: .01
- Regime rule (exp22, threshold 0.2 read post hoc from 8 cells):
  - m2 g7 and m3 g8: best select ≥ best gradient.
  - m2 g8 and m3 g7: best gradient ≥ best select, or nothing works.
- push-cal uses the per-policy D* from the exp22 calibration cells (m2 2.658e-3, m3 1.835e-3) and the exp22
  open-loop estimates (exp22/est). Predicted best select k:

  | cell | N=2 | N=4 | N=8 | N=16 |
  |---|---|---|---|---|
  | m2 g7, push-cal | k0 | k0 | k3 | k4 |
  | m2 g7, push-free | k0 | k4 | k5 | k6 |
  | m3 g8, push-cal | k0 | k4 | k5 | k6 |
  | m3 g8, push-free | k0 | k4 | k5 | k6 |

  max-gain predicts k0 everywhere. The predictions for the zero-support cells are not meaningful.
  Saved: logs/exp24/heldout_predictions.json.
- Truth runs: select N 2/4/8/16 × k0..7 plus base, and gradient over 11 settings × 3 targets; 400 episodes each.
  Jobs 66588421 / 66588445 / 66588457 (shared). Outputs: exp24/heldout/{m2,m3}/m{7,8}/{select,gradient}.

## Unstated choices (PENDING user approval)
- Later stages use fresh noise streams 99 - s and re-noise the selected path (not the final chunk).
- Candidate 0 is recomputed rather than cached; this costs one extra pass per stage and changes no output.
- Matched compute is counted as total denoising passes (S·n vs N).
- The pi0.5 commitment readout uses the first-lifted object; LIBERO has no level-3-mode analogue.

## Results
Gate 66587673 (avoid_m1, gap 5, batch 16, logs/exp24/gate_iselect.log), all passed:
- One-event multi_steered vs steered_ddim_sample: max |diff| 0 at every k.
- s<k>:8 vs b<k>:8: identical selected chunks (diff 0) at k = 0, 4, 7.
- Later stages never raise the energy. First-chunk E/E0 is 0.976 for s1-5:4 vs 0.978 after its first stage.
- Wall time per call (batch 16): b2:4 13.0 ms, b2:8 17.8 ms, s2-6:4 27.5 ms, s1-3-6:4 41.1 ms. The stages run
  sequentially, so wall time exceeds one-step select at the same number of denoising passes.

### pi0.5 commitment curve (job 66587235, completed in 56 min)
Fraction of episodes whose first-lifted object differs from base (paired, same x_T stream, 200 episodes per k;
generic prompts):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| object (base success .67) | .075 | .095 | .080 | .100 | .070 | .070 | .085 | .090 | .070 | .055 |
| spatial (base success .83) | .125 | .130 | .085 | .120 | .095 | .045 | .125 | .100 | .090 | .120 |

se ≈ .02. The success-flip rate is about the same as the first-lifted flip rate. Executed-chunk change (disp) falls
smoothly with k: object .083 at k0 to .034 at k9.

Avoid curves for comparison (exp22, P(level-3 gap differs)):
- m1: .66 → .12 at k7.
- m2: .65 → .14.
- m3: .67 → .22.

Figure: figures/exp24/commitment.png, built by scripts/exp24/commit_figure.py.

Reading:
- pi0.5's object choice is nearly independent of the flow noise. Even a completely fresh sample (k0) changes it in only
  7.5 % (object) / 12.5 % (spatial) of episodes. The curve is flat in k, so this floor is closed-loop divergence from
  small action differences, not a noise-driven decision. Avoid instead keeps its decision open until the last steps.
- This explains the exp21 pi0.5 results: select never redirects (0/1200) and adds at most +.07 on generic prompts,
  while gradient guidance, which leaves the policy's noise-induced distribution, works (redirect k9 +.48).
- Proposed cheap pre-deployment check: the energy-free k0 flip rate bounds what any select can achieve, whatever
  k is used. Here it is the same quantity as the "support" of exp22, measured with one condition and no energy.

### Iterated select, Avoid m1 gap 5 (job 66587748, completed in 1 h 48 min)
Base .258; 400 episodes per cell. Gains are paired vs base (se ≈ .025). Compute counts total denoising passes.

| compute | best one-step b | best two-stage s | three-stage |
|---|---|---|---|
| 4 | +.690 (N=4, k2) | +.657 (s2-3:2) | – |
| 8 | +.690 (N=4) / +.685 (N=8, k5) | +.688 (s4-5:4) | – |
| 12 | +.675 (N=12) | – | s1-3-6:4 +.520 (coll .22), s2-4-6:4 +.590 (coll .15) |
| 16 | +.660 (N=16, k5) | +.660 (s5-7:8) | – |

- At matched compute, a second or third selection stage never beats one well-timed step. Three stages are worse and
  collide more.
- The best first step of the two-stage select moves later with n (k2 / k4 / k5 for n = 2 / 4 / 8), which is the
  one-step law again.
- Caveat: gap 5 is near its ceiling (about .95 target rate reachable), so gap 6 (job 66587750) is the sharper test.
- Figure: figures/exp24/iselect_m1g5.png (k1 × k2 heatmaps per n).

### Held-out cells, first results (job 66588421, 2 h 05 min; m3 g8 gradient still running in 66588445)
Gains are paired vs base; 400 episodes per cell; se ≈ .03. Cell values are gain / collision rate.

**m2 gap 7 (support .50, base collisions .265): select wins, as the regime rule predicted.**
- Best select per N:
  - N=2: k1 +.20
  - N=4: k3 +.25 (k1-k3 tie)
  - N=8: k3 +.23
  - N=16: k4 +.19 (k5 +.18)
- The best k moves later with N, which holds the law on a new cell. Early k at large N collides: N=16 k0 is
  -.27 / .78.
- Best gradient: k7 +.16 at the middle target. Every other gradient setting is ≤ +.03 and most are strongly
  negative, because they collide.
- Regret of the step rules (N 2 / 4 / 8 / 16):

  | rule | regret per N | mean |
  |---|---|---|
  | push-cal (k0/k0/k3/k4) | .05 / .22 / 0 / 0 | .068 |
  | push-free (k0/k4/k5/k6) | .05 / .06 / .06 / .09 | .065 |
  | max-gain (k0) | – | .28 |
  | fixed k3 | .06 / 0 / 0 / .09 | .038 |

  push-cal's N=4 miss comes from the m2 calibration (k0 at N=4), the same pattern as m2 g5.

**m3 gap 8 (support .35, base collisions .425): the regime rule FAILS here.**
- Select is ≤ 0 almost everywhere: N=4/8 at k1-k6 are -.06 to -.18, and collisions rise to .7-.8. The only positive
  cells are N=16 k0 +.17 and N=2 k1 +.07.
- A late gradient step wins: k7 +.37 (collisions .28, below base), k6-7 +.31, k6 +.22.
- So support ≥ 0.2 is not sufficient. On the high-collision policy m3, the lateral energy's argmin picks
  candidates that crash. The energy is misaligned with success, as on robomimic square.
- Follow-up: select with the collision-aware energy (obstacle w 100, margins .01 / .04) on m3 gaps 8 and 5. Jobs
  66610228 / 66610246 (shared). Outputs: exp24/heldout_obst/m3/m{8,5}_margin*.

### Collision-aware select N-scan, Avoid m1 gap 5 (exp22 job 66586319, 36 min)
Obstacle term w 100; base .258; 400 episodes; cells are gain / collision rate.

| energy | N=2 best | N=16 best | N=32 best |
|---|---|---|---|
| attractor only (exp21) | k0 +.52 | k5 +.66 | k6 +.63 |
| + obstacle, margin .01 | k0 +.53 / .19 | k5 +.68 / .06 | k6 +.63 / .11 |
| + obstacle, margin .04 | k0 +.38 / .28 | k3-4 +.72 / .02-.03 | k4 +.71 / .03 |

- With the safer energy (margin .04), the large-N optimum moves about two steps earlier, and the gain rises while
  collisions nearly vanish.
- The cost is at small N: the wide margin also penalises the gap-5 corridor.
- Under every energy, the best k still moves later with N.
- Reading: the late shift at large N is mostly a risk effect. With many candidates and early branching, select
  exploits a misaligned energy into crashes. An energy closer to success lets select branch earlier. The same
  mechanism is the candidate explanation for m3 g8 (above); jobs 66610228 / 66610246 test it.

### Held-out: m3 g8 gradient and m2 g8 (job 66588445, 2 h 10 min)
Gradient targets are disp .002 / .004 / .008; cells are gain / collision rate.

**m3 gap 8 (support .35).**
- One gradient step at k7 reaches gap 8 in EVERY episode at targets .004 and .008 (+.65 → rate 1.00, collisions 0;
  base .35 / .425).
- k6 +.63 / .02. all +.63 / .00 at .008, but only +.32 / .28 at .004.
- Best select is +.17 (N=16 k0).
- The late gradient step dominates, despite support .35.

**m2 gap 8 (support 0).**
- Select is 0 at every N and k, and collisions climb with N to .95.
- Gradient at target .008:
  - k7 +.98 / .02
  - k6-7 +.98 / .02
  - k6 +.85 / .14
  - k5 +.77 / .23
  - all +.59 / .41
  - k0-k3 ≈ 0 with collisions .85-.91
- At the two smaller targets, nothing reaches the gap (k5 / k6 +.19 at .004).
- Contrast m1 g8, where nothing worked at the same targets: m2's level-3 geometry leaves room for a late push.

**Regime summary over the held-out cells.**
- Low support (m2 g8): gradient, as predicted.
- High support:
  - m2 g7: select, as predicted.
  - m3 g8: gradient. The rule fails; select on m3 is misaligned and crashes.
- In every gradient cell, a single late step (k7, or k6-7) matches or beats guidance at every step. It costs one
  gradient step instead of 8.

## Select-then-guide hybrid (plan + gate, 2026-12-06)
- Question: can one recipe cover both regimes? The recipe is branch-and-select at step k for the mode, then one late
  gradient step (k7) on the selected candidate to push.
- Condition `h<k>x<n>@<setting>:<lam>` (`Steer.hybrid`):
  - select draws b<k>:<n>;
  - the selected candidate's path is re-run with gradient guidance at <setting>;
  - lambda is the calibrated lambda of <setting> alone, at the same disp targets .002 / .004 / .008;
  - implementation: `guided_ddim_sample` gained an optional re-noise event (renoise_k / renoise_w; default
    unchanged).
- Cells and conditions:
  - Avoid m1 g5 / g6 / g7, m2 g5 / g7 / g8, m3 g5 / g8 (8 cells).
  - h{1,3,5}x{4,8}@k7 × 3 targets, 400 episodes each.
  - Outputs go to `<cell root>/hybrid`, which pair with that cell's base, select and gradient runs.
  - Jobs 66626083 / 66626103 (shared), 66626104 / 66626151 (kempner_cpu), afterok on gate 66626082.
- Gate (logs/exp24/gate_hybrid.log, m3 g8), all passed:
  - guided with no event equals the old guided output: diff 0.
  - λ-0 guided with an event at every k equals steered_ddim_sample: diff 0.
  - h<k>x8@k7:0 equals b<k>:8 at k 0 / 3 / 6: diff 0.
  - At λ 1310, the guided step lowers the selected energy: E/E0 .960 → .788 (k2) and .977 → .856 (k5); lower in
    100 % / 81 % of states.
  - Time 27 ms vs select 16 ms (batch 16).
- PENDING choices:
  - Reuse the gradient-only lambda.
  - The guidance step is k7 only.
  - Select's candidates are chosen by their unguided energy (not the guided one).

### Held-out m3 gap 7 (job 66588457, 2 h 01 min) and the 12-cell regime table
m3 g7 (support .01):
- Select is -.01 everywhere, and collisions rise with N to .9.
- Gradient: best k6-7 +.19 (collisions .80), k7 +.14 (.76), k1 +.13 (.87). Every gradient setting collides heavily.

| policy, gap | base support | best select | best gradient (setting, coll.) | winner | rule prediction |
|---|---|---|---|---|---|
| m1 g5 | .26 | +.69 | +.28 (k3, .44) | select | select ✓ |
| m1 g6 | .355 | +.49 | +.50 (k7, .15) | tie | select ~ |
| m2 g5 | .21 | +.62 | +.20 (k2, .41) | select | select ✓ |
| m3 g5 | .185 | +.18 | +.61 (all, .20) | gradient | gradient ✓ (borderline) |
| m2 g6 | .03 | +.04 | +.35 (k6-7, .37) | gradient | gradient ✓ |
| m3 g6 | .05 | ~0 | +.15 (all, .80) | gradient (weak) | gradient ✓ |
| m1 g7 | 0 | 0 | +.83 (k7, .18) | gradient | gradient ✓ |
| m1 g8 | 0 | 0 | 0 | none | – |
| **held out:** | | | | | |
| m2 g7 | .50 | +.25 | +.16 (k7, .34) | select | select ✓ |
| m3 g8 | .35 | +.17 | +.65 (k7, .00) | gradient | select ✗ |
| m2 g8 | 0 | 0 | +.98 (k7, .02) | gradient | gradient ✓ |
| m3 g7 | .01 | 0 | +.19 (k6-7, .80) | gradient (weak) | gradient ✓ |

- Out of sample, the rule is right on 3 of 4 cells. The miss is m3 g8: m3 is the policy where select is unreliable
  (its g5 is also gradient-won).
- Two sharper statements survive every cell:
  1. Select can only help when the target has base support. Every cell with support < .06 gives select ≤ +.04.
  2. Whenever gradient wins, a single late step (k6-k7) is within noise of, or better than, guiding at every step.
     This includes m3 g5: k7 alone gives +.61 / .20 at the middle target, equal to all +.61 / .20.
- The open question is what predicts select's failure at high support on m3: energy misalignment (collisions)? The
  m3 collision-aware select runs (66610228 / 66610246) test this.

### Iterated select, Avoid m1 gap 6 (job 66587750, 1 h 13 min; base .355, not near ceiling)
| compute | best one-step b | best two-stage s | three-stage |
|---|---|---|---|
| 4 | +.465 (N=4, k2) | +.435 (s1-2:2) | – |
| 8 | +.492 (N=8, k4) | +.485 (s3-5:4) | – |
| 12 | +.453 (N=12) | – | s1-3-6:4 +.335 (coll .31), s2-4-6:4 +.410 (.23) |
| 16 | +.422 (N=16, k4) | +.468 (s4-7:8) | – |

- Same as gap 5: at matched compute, iterated select ties or loses.
- The one exception is 16 passes, where one-step select is already past its peak (N=16 is below N=8). Even there,
  two stages (+.468) stay below the best one-step select at half the cost (N=8, +.492).
- Conclusion for exp24 part 1: extra compute in more candidates or more stages does not pay. The best use of it is
  one select step at a moderate N, at the step that N calls for.
- Figure: figures/exp24/iselect_m1g6.png.

### Collision-aware select on m3 gap 8 (job 66610228, 1 h 29 min)
Obstacle term w 100; base .35 / collisions .425; 400 episodes per cell.

| energy | best select per N (gain / collisions) |
|---|---|
| attractor only | N=16 k0 +.17 / .48; every other cell ≤ +.07 |
| + obstacle, margin .01 | N=2 k1 +.12; N=16 k0 +.22 / .43; N=4 / 8 ≤ +.05 |
| + obstacle, margin .04 | N=2 k1 +.18 / .40; N=4 k2 +.14; N=8 k0 +.17; **N=16 k0 +.51 / .14** |

- The safer energy turns select from useless into a large gain: best +.17 → +.51, collisions .48 → .14.
- Misalignment of the lateral energy with success is therefore a large part of why the support rule failed on m3 g8.
  The late gradient step still wins (k7 +.65 / .00).
- With the safe energy, the large-N optimum moves to k0, the maximum-diversity end. This agrees with the m1 g5
  obstacle N-scan: the late shift of the best k with N is driven by risk.
- Not monotone in N: N=4 / 8 at k0 give only +.12 / +.17. This is an observation; I have no explanation yet.
- Revised regime statement: select needs target support AND an energy aligned with success. Base support is
  measurable before deployment; alignment so far is not (the open-loop estimates did not flag square or m3).

### Collision-aware select on m3 gap 5 (job 66610246, 1 h 31 min): KEY RESULT
Base .185 / collisions .425; 400 episodes per cell. Best per N (gain / collisions):

| energy | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|
| attractor only (exp21) | k0 +.18 / .37 | k0 +.11 / .61 | k7 +.05 / .28 | k7 +.03 / .30 (k0 -.14 / .95) |
| + obstacle, margin .01 | k0 +.19 / .33 | k0 +.17 / .51 | k7 +.05 | k7 +.03 (k0 -.08 / .90) |
| + obstacle, margin .04 | k0 +.25 / .23 | k0 +.48 / .14 | k0 +.61 / .13 | **k0 +.71 / .10** (k1 +.69 / .06) |

- With an energy aligned with success, select on m3 g5 goes from useless to +.71, beating the best gradient setting
  (+.61, all or k7). The gain rises monotonically in N, and the best k is k0 at EVERY N.
- Reading, which revises the exp21/22 law: "the best k moves later as N grows" is not intrinsic to the policy. It
  appears when the energy can be exploited. With many candidates and early branching, select finds the candidates that
  lower the attractor energy by cutting through obstacles, and they crash. Branching later limits diversity to safe
  samples.
- Once the energy penalises the failure mode, the most diverse branching (k0, best-of-N) wins and more N keeps
  helping. Consistent evidence:
  - m1 g5 margin .04: the large-N optimum moves from k5-6 to k3-4.
  - m3 g8 margin .04: the N=16 optimum moves to k0.
- Implication for the paper's question ("when to steer once"): the right step is set by how much the energy can be
  trusted far from the policy's own samples. The push-matched estimator works because the tolerated push measures
  that trust. An aligned energy has a larger tolerated push and so an earlier step.
- Still to check (PENDING): margin .04 also penalises the gap-5 corridor on m1 (small-N cost). Whether a
  "perfectly aligned" energy (e.g. one that penalises predicted collisions exactly) always gives k0 is not tested.
- Test of the revised claim (queued): select N 2/4/8/16 × k0..7 with obstacle w 100 at margins .04 and .06 on
  m2 g5, m2 g7 and m1 g6. Jobs 66635159 / 66635161 (shared), 66635163 (kempner_cpu). Outputs:
  exp24/aligned/<policy>/m<gap>_margin<m>.
  - Prediction written before the runs: the best k at N=16 moves earlier than with the attractor-only energy
    (m2 g5: k4; m2 g7: k4; m1 g6: k4), toward k0, and the gain rises with N.
  - Margin .06 is PENDING as an unstated choice: a wider robot-radius proxy.

### Hybrid results, m2 g7 / g8 (job 66626104, 50 min; scripts/exp24/hybrid_summary.py)
Cells are gain / collisions.

**m2 g7 (support .50).** Best hybrid h1x4@k7 or h3x4@k7 at the middle λ: +.18 / .32. This is below select alone
(b3:4 +.25 / .23) and about equal to the k7 step alone (+.15). At the small and large λ the hybrid collides
(.6-.97). Adding the gradient-alone λ on top of select over-pushes.

**m2 g8 (support 0).**

| | select alone | k7 alone | hybrid |
|---|---|---|---|
| middle λ | 0 | +.06 / .93 | +.24 to +.74 (h1x8 +.74 / .27) |
| large λ | 0 | +.98 / .02 | +1.00 / .00 for every (k, n) |

- The parts are complementary here. Select alone has nothing to choose from, and the late step alone mostly crashes
  at the middle λ. Together they reach the gap three-quarters of the time.
- Tentative reading: the hybrid helps where support is missing and hurts where select already works. A λ calibrated
  for the hybrid itself (smaller) is a possible fix (PENDING).

### Hybrid results, m1 g5 / g6 (job 66626083, 50 min)
Cells are gain / collisions.

**m1 g6 (tie cell: select +.49, gradient k7 +.49).**
- The hybrid beats both: h1x8@k7 at the middle λ gives +.59 / .06.
- At the large λ, every (k, n) gives +.51 to +.57 with collisions .07-.13.
- Its parts at the middle λ: select b1:8 +.30, k7 alone +.01 / .63.

**m1 g5 (select cell, +.69).**
- The k7 step alone crashes at every λ (collisions .93-1.00; gain -.19 to -.26).
- The hybrid inherits it: every cell is -.21 to -.26 with collisions .95-1.00.

**Reading so far (4 of 8 cells):**
- The hybrid beats both parts where the late gradient step is itself reasonable (m1 g6, m2 g8).
- It is worse than select where the gradient step is bad: m1 g5 is catastrophic, m2 g7 is mildly worse.
- So it is not a universal recipe. The guidance part needs its own check, as in the regime rule.

### Hybrid results, m3 g5 / g8 (job 66626151, 36 min)
Cells are gain / collisions.

**m3 g5.**
- The hybrid at the middle λ gives +.41 to +.51 (collisions .30-.40), below the k7 step alone (+.61 / .20).
- At the other λ values, both the hybrid and k7 alone crash. The k7 step on m3 g5 works only in a narrow λ window.

**m3 g8.**
- At the smallest λ, the hybrid already reaches the ceiling: +.57 to +.65 with collisions .00-.07, vs k7 alone
  +.37 / .28.
- At larger λ, both are at +.65 / .00.
- The hybrid needs less push for the same result.

**6 of 8 cells.** The hybrid ≥ the better part on m1 g6 (+.10), m2 g8 (at the middle λ) and m3 g8 (at the small
λ). It is < the better part on m1 g5 (catastrophic), m2 g7 and m3 g5.

### Hybrid, all 8 cells (job 66626103 added m1 g7 and m2 g5, 46 min)
Cells are the best gain / collisions; k7-alone and hybrid at their best λ.

| cell (support) | select alone | k7 gradient alone | hybrid (best) |
|---|---|---|---|
| m1 g6 (.36) | +.49 | +.49 / .15 | **+.59 / .06** |
| m1 g7 (0) | 0 | +.83 / .18 | **+.91 / .09** (h1x8) |
| m2 g8 (0) | 0 | +.98 / .02 | **+1.00 / .00**; +.74 where k7 alone gives +.06 |
| m3 g8 (.35) | +.17 | +.65 / .00 (+.37 at the small λ) | **+.65 / .00 already at the small λ** |
| m1 g5 (.26) | **+.69** | crashes (-.19 to -.26) | crashes |
| m2 g5 (.21) | **+.62** | crashes (-.13 to -.21) | crashes |
| m2 g7 (.50) | **+.25** | +.15 | +.18 |
| m3 g5 (.19) | +.18 | **+.61** | +.51 |

- The hybrid beats both parts exactly where the k7 step alone works (m1 g6, m1 g7, m2 g8, m3 g8). There, selecting
  first makes the late push safer and stronger, or lets it work at a smaller λ.
- Where the k7 step alone crashes (m1 g5, m2 g5), the hybrid crashes too. Selecting a candidate cannot rescue a bad
  push.
- Conclusion: the hybrid is an improved gradient step, not a recipe that removes the regime decision. In the paper's
  terms: "steer once" stays the recommendation; which family to use is decided by support and energy alignment.
  Where gradient is the right family, adding select costs n samples and buys up to +.10 and fewer collisions.

## pi0.5 flip-rate probe on new suites (plan)
- Claim under test: the energy-free k0 flip rate (how often a fresh sample changes the first lifted object) bounds
  what select can do. libero_object / spatial flip only 7-13 %, and select never redirected there.
- Phase 1: base + r0 + r5 on libero_goal and libero_10, under the generic prompts "pick up an object" and "complete
  the task". inits 0-19, 200 episodes per condition. Job 66651191 (requeue, 4 GPUs). Outputs: pi05/exp24/flip_probe.
- Phase 2, conditional on phase 1: on the suite / prompt with the highest flip rate, run redirect select
  (b{0,4,8}:8) vs gradient k9. The prediction is that select redirects there in proportion to the flip rate.
- PENDING choices: the two prompts; the suites; first_lifted as the decision readout.

### Flip-rate probe results (job 66651191, 31 min; FAILED on the libero_goal lines)
**libero_goal.** Not run. The task "interest" target there is a region (`wooden_cabinet_1_middle_region`), not an
object, so the reach energy has no object position. Building it would need a substitute target (a design choice),
so the suite is left out. No fallback was added.

**libero_10.** 200 episodes per condition.

| prompt | base success | P(first lifted differs) r0 | r5 | P(success flips) r0 |
|---|---|---|---|---|
| "pick up an object" | .74 | .045 | .045 | .13 |
| "complete the task" | .74 | .055 | .025 | .16 |

- Even with a content-free prompt, pi0.5 reaches the base success of the original tasks (.74). It infers the task from
  the scene.
- A completely fresh noise sample changes its first lifted object in only 2.5-5.5 % of episodes. The flips are
  concentrated in tasks 0-2.

Across libero_object, libero_spatial and libero_10, pi0.5's object decision is fixed by the observation: k0 flip
rate .045-.125. So no tested suite gives select room to redirect, and phase 2 (select-redirect) is dropped: the
prediction would be ≈ 0, as on libero_object. Conclusion for pi0.5: steering has to change the action distribution
itself, i.e. use gradient guidance, and one late step (k9) is as good as all steps (exp19 / exp21).

### Aligned-energy test, m2 g5 (job 66635159, 1 h 41 min; scripts/exp24/nk_table.py): prediction CONFIRMED
Cells are gain / collisions.

| energy | N=2 | N=4 | N=8 | N=16 | N=16 at k0 |
|---|---|---|---|---|---|
| attractor only (exp21) | k0 +.27 | k0 +.47 | k3 +.62 / .14 | k4 +.61 / .16 | +.09 |
| + obstacle, margin .04 | k0 +.24 | k0 +.43 | **k0** +.62 / .08 | **k1** +.70 / .04 (k0 +.68) | +.68 |
| + obstacle, margin .06 | k0 +.24 | k0 +.39 | k1 +.47 | k1 +.65 / .05 | +.47 |

- With the aligned energy, the large-N optimum goes back to k0-k1 (from k3-k4), the gain keeps rising with N, and
  collisions fall to .04.
- With the attractor-only energy, early branching at large N collapses: N=16 k0 gives +.09.
- Margin .06 over-penalises: lower gains at N=4-8, k0 at N=16 drops to +.47.

### Aligned-energy test, m2 g7 (job 66635161, 2 h 03 min): prediction partly confirmed (ceiling)
Cells are gain / collisions; base .50.

| energy | N=2 | N=4 | N=8 | N=16 | N=16 at k0 |
|---|---|---|---|---|---|
| attractor only | k1 +.20 / .24 | k3 +.25 / .23 | k3 +.23 / .27 | k4 +.19 / .32 | -.27 |
| + obstacle, margin .04 | k1 +.36 / .08 | k1-2 +.47 / .03 | k1-4 +.47 / .02 | k3-4 +.48 / .02 (k1 +.46) | +.31 |
| + obstacle, margin .06 | k1 +.27 | k1 +.44 | k1 +.46 | k3 +.47 (k1 +.44) | +.26 |

- The aligned energy roughly doubles the gain (to rate .98, the ceiling) and removes collisions. The early-k collapse
  at large N is mostly gone: N=16 k0 goes from -.27 to +.31.
- The gain is flat across k1-k5 (within .02), so the argmax cannot move further. At the ceiling, the "best k" is not
  identified. This cell confirms the rescue but not the shift to k0 (k0 itself is still lower than k1).

### Aligned-energy test, m1 g6 (job 66635163, 1 h 52 min)
Cells are gain / collisions; base .355.

| energy | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|
| attractor only | k1 +.37 | k2 +.46 | k4 +.49 / .14 | k4 +.42 / .22 | k5 +.38 |
| + obstacle, margin .04 | k1 +.28 | k1 +.48 | **k2 +.56 / .07** | **k2 +.59 / .05** | – |
| + obstacle, margin .06 | k2 +.11 | k1 +.12 | k1 +.22 | k1 +.26 / .28 | – |

- Margin .04: the large-N optimum moves 2 steps earlier (k4 → k2). The gain keeps rising with N instead of peaking at
  N=8, and collisions fall to .05.
- Margin .06 is too wide on m1 g6: it closes the corridor of gap 6 (as margin .04 did on m1 g5 at small N).

### Verdict on the written prediction (3 test cells)
- Holds on all three: the N=16 optimum moves earlier than k4 (m2 g5 → k1, m1 g6 → k2, m2 g7 → k1-k4 flat at the
  ceiling), and the gain rises with N.
- Reaching k0 needs a well-aligned energy. Margin .04 does this on m2 / m3 but only partly on m1.
- The aligned-energy cells now are m1 g5, m1 g6, m2 g5, m2 g7, m3 g5 and m3 g8. In every one, the collision term moves
  the optimum earlier and improves the best gain or reduces collisions at large N.

### Does the step estimator follow the aligned energy? (job 66669662, 4 min; scripts/exp24/aligned_estimator.py): NO
- Estimates come from exp22/avoid_estimators.py with the same obstacle term (w 100, margin .04), new option
  `--obstacle_weight`; its default reproduces exp22.
- Truth is the aligned runs on m1 g5 / g6, m2 g5 / g7 and m3 g5 / g8: 22 (cell, N) pairs.
- D* is fixed from the exp22 attractor-only calibration.

| rule | mean regret |
|---|---|
| push-cal (fixed D*) | .146 |
| push-free | .220 |
| fixed k3 | .112 |
| max-gain | .076 (picks k0 in 21 of 22 cells) |
| k0 (best-of-N) | .076 |

- The selected candidate's push at a given (N, k) is nearly the same under the two energies. The fixed D* therefore
  still points to k3-k6 while the aligned optimum is k0-k2. Example: m3 g5 N=16, push-cal k6 (.28) vs truth k0 (.89).
- CORRECTION of my reading above ("the tolerated push measures how far the energy can be trusted, so an aligned energy
  has a larger tolerated push"): the push estimator does not detect alignment. D* is energy-specific and would have to
  be recalibrated with steered rollouts.
- The naive max-gain rule flips: it was the worst rule under the exploitable energy (regret .45, exp22) and is the best
  here. Open-loop energy gain is a good guide exactly when the energy cannot be exploited.
- Open question: how to detect exploitability before deployment. A candidate is the open-loop risk of the selected
  candidates (exp22 "risk" column: their paths entering obstacles). It needs knowledge of the failure mode, so it is
  not a general test.

### Two-probe step rule (CSV analysis; scripts/exp24/probe_rule.py)
**Rule.**
- On a few probe episodes, run select at N=16 at k0 and at push-cal's step.
- If k0 is at least as good, treat the energy as non-exploitable and use k0 at every N. Otherwise use push-cal.
- Probe episodes 0-49 (2 × 50 steered episodes). Scored on episodes 50-399 of the same runs, 12 cells (6 attractor-only
  incl. held-out m2 g7 / m3 g8, 6 aligned).

| energy | (cell, N) pairs | k0 always | push-cal | probe rule |
|---|---|---|---|---|
| attractor only | 30 | .281 | .044 | **.027** |
| collision-aware | 22 | .077 | .149 | **.036** |

- With 25 probe episodes the result is the same (.027 / .034).
- The probe's calls:
  - "exploitable" on 5 / 6 attractor cells. The exception is m3 g8, where k0 at N=16 is indeed the best.
  - "aligned" on m2 g5, m3 g5 and m3 g8 with the collision energy. "Exploitable" on m1 g5 / g6 and m2 g7 with it; there
    push-cal is close to the optimum, or the gain is flat at the ceiling.
- Result: a rule with one calibrated constant (D*) plus a 100-episode probe picks a near-optimal select step whether
  or not the energy can be exploited. Each single rule fails on one of the two energies.
- PENDING: probe N=16 and the probe size; the D* values are the exp22 per-policy calibration (on one cell each).
- **Prospective test (queued)** on a third energy the rule has not seen: obstacle margin .02, on the same 6 cells.
  - Truth: select N 2/4/8/16 × k0-7, 400 episodes. The first submission failed (the command files repeated the script
    path); resubmitted as 66670336 / 66670348 (shared) and 66670351 (kempner_cpu).
  - Estimates: job 66670201.
  - The rule decides from probe episodes 0-49 only and is scored on 50-399. The probe rule's file lists must be
    extended to these runs; no other change.
  - Outputs: exp24/margin02, exp24/est_margin02.

## Queued 2026-12-06 evening
- **Seed-1 replicate** (new x_T stream, --seed 1). Select N 2/4/8/16 × k0-7 + base, attractor-only vs collision-aware
  (margin .04), on m1 g6, m2 g5 and m3 g5.
  - Purpose: replicate the N-k law and the aligned-energy shift, and give fresh episodes for a held-out test of the
    probe rule.
  - Jobs 66670511 / 66670525 / 66670565 (kempner_cpu, sequential under the 32-CPU per-user cap).
  - Outputs: exp24/seed1.
- **pi0.5 redirect replicate on libero_10**: gradient k0 / k5 / k8 / k9 / k8-9 / all at .3 / .6, select b0 / b4 / b8:8,
  r0, base; 100 episodes. Job 66670591 (requeue, 4 GPUs). Outputs: pi05/exp24/redirect_libero10.

## Results, 2026-12-06 night

### Prospective probe-rule test: obstacle margin .02 (jobs 66670336 / 66670348 / 66670351, 0.8-1.8 h)
Truth tables (select gain vs base / collision rate at the best k; nk_table.py):

| cell | N=8 best | N=16 best | N=16 k0 |
|---|---|---|---|
| m1 g5 | k3 +.72/.02 | k4 +.72/.03 | -.13 |
| m1 g6 | k3 +.62/.02 | k4 +.62/.02 | +.26 |
| m2 g5 | k0 +.65/.11 | k2 +.76/.03 | +.59 |
| m2 g7 | k3 +.46/.03 | k4 +.46/.03 | +.24 (ceiling) |
| m3 g5 | k0 +.30/.48 | k1 +.28/.45 | +.21 |
| m3 g8 | k0 +.11/.54 | k0 +.39/.26 | +.39 |

- Margin .02 is a partly aligned energy.
  - On m1 / m2 it removes most crashes, and the best step is intermediate (k2-k4), between the attractor energy (k4-k7)
    and margin .04 (k0-k3).
  - On m3 the narrower margin still lets candidates through obstacles (collisions .45-.54), and gains are small.
- **Alignment is graded, and the best step follows it.**
- Probe rule (decision from episodes 0-49 only, scored on 50-399, rule unchanged; the CELLS list was extended):

  | energy | (cell, N) pairs | k0 always | push-cal | probe rule |
  |---|---|---|---|---|
  | margin .02 (prospective) | 24 | .130 | .077 | **.020** |

  The probe called m1 g5 / g6 and m2 g5 / g7 "exploitable", and m3 g5 / g8 "aligned"; both calls are right per the
  truth tables above.

### Seed-1 replicate (jobs 66670511 / 66670525 / 66670565, 1.0-1.75 h)
Same cells and conditions as seed 0, on a new x_T / candidate noise stream.

| cell | energy | best k at N = 2 / 4 / 8 / 16 (seed 1) | N=16 best gain (seed 1 vs seed 0) |
|---|---|---|---|
| m1 g6 | attractor | k0 / k2 / k3 / k5 | +.37 vs +.42 |
| m1 g6 | aligned | k1 / k1 / k2 / k3 | +.57/.04 vs +.59/.05 |
| m2 g5 | attractor | k0 / k0 / k2 / k4 | +.63 vs +.61 |
| m2 g5 | aligned | k0 / k0 / k0 / k1 | +.72/.04 vs +.70/.04 |
| m3 g5 | attractor | k0 / k0 / k1 / k7 (all ≤ +.02 from N=8) | +.01 vs +.03 |
| m3 g5 | aligned | k1 / k0 / k0 / k0 | +.69/.12 vs +.71/.10 |

- **Both laws replicate.** With the attractor energy, the best step moves later as N grows. With the aligned energy, it
  stays at k0-k1, and gains match seed 0 within .03.
- Probe rule on the seed-1 episodes, decision from episodes 0-49 (estimates are the seed-0 open-loop ones):

  | energy | probe | push-cal | k0 |
  |---|---|---|---|
  | attractor | **.017** | .017 | .180 |
  | aligned | **.040** | .194 | .043 |

### pi0.5 redirect on libero_10 (job 66670591, 30 min; 100 episodes, inits 0-9)
Base lifted-target .24; λ calibrated to disp .3 / .6.

| condition | gain (se) | instr. success | sampler time |
|---|---|---|---|
| k9 | +.15 (.048) / **+.30** (.070) | .19 / .04 | 0.95× / 0.92× |
| k8 | +.14 / **+.31** (.058) | .30 / .08 | 0.97× / 0.90× |
| k5 | +.18 / +.30 (.058) | .50 / .21 | 0.92× / 0.91× |
| k8-9 | +.05 / +.27 | .30 / .09 | 1.00× / 0.94× |
| all | +.05 / +.28 (.065) | .32 / .12 | 1.19× / 1.15× |
| k0 (λ 4.7e5 / 6.5e5) | -.01 / +.06 | .49 / .29 | 0.98× / 0.92× |
| select b0 / b4 / b8, N=8 | -.01 / .00 / -.01 | .69-.70 | 5.0× |
| r0 | .00 | .70 | 1.34× |

- **Replicates the libero_object / spatial result on a third suite.**
  - One late gradient step (k8 / k9) equals all steps at lower cost.
  - k0 does nothing even at enormous λ.
  - Select cannot redirect pi0.5 (re-noising at k0 changes nothing: r0 = base).
- New: k5 at the smaller target gives the largest gain (+.18) and keeps the most instruction success (.50). This is a
  single-run observation; more steps are queued below.

## Queued 2026-12-06 night (overnight batch)
- **Large N (largeN_0-2: 66800128 kempner_cpu, 66800142 / 66800175 shared).** Select N=32 / 64 × k0-7, attractor vs
  margin .04, on m2 g5, m3 g5 and m1 g6. Seed 0, 400 episodes. Outputs: exp24/largeN.
  - Prediction: with the aligned energy, the gain keeps rising or saturates at k0-k1. With the attractor energy, the best
    k moves later still, and early-k gains fall further (more crashes).
- **Seed-1 replicate, remaining cells (seed1b_0-2: 66800201 / 66800210 / 66800214, shared).** m1 g5, m2 g7 and m3 g8,
  both energies, as in the seed-1 jobs above.
- **Gradient under the aligned energy (grad_aligned_0-1: 66800230 / 66800259, kempner_cpu).** k0-k7 and all, disp
  targets .002 / .004 / .008, obstacle weight 100, margin .04, on m3 g5, m2 g5, m1 g6 and m3 g8. Outputs:
  exp24/grad_aligned.
  - Question: does the collision term help the gradient family too, or only select? This gives a matched
    select-vs-gradient comparison under the same aligned energy.
- **pi0.5 libero_10 replicate (66800325, requeue 4 GPUs).**
  - k9 / all on held-out inits 10-19 and 20-29 (with base).
  - k5 / k8 on inits 10-19.
  - k2 / k7 on inits 0-9.
  - Outputs: pi05/exp24/redirect_libero10{_i10,_i20,/e}.
- PENDING (new unstated choices):
  - The margin .02 energy as the prospective test energy.
  - N=32 / 64 as the large-N points.
  - The gradient-under-aligned disp targets reuse the attractor defaults (.002 / .004 / .008).
  - λ is recalibrated on the aligned energy by the same bisection.

### Paper figures (CSV analysis, 2026-12-06 night)

**figures/exp24/margin_sweep.png** (scripts/exp24/margin_figure.py; data in margin_sweep.csv). Select at N=16 over the
obstacle margin (0 = attractor only, then .01 / .02 / .04 / .06), on 6 cells:

| cell | best k: m = 0 → .04 | best gain: m = 0 → .04 | k0 gain: m = 0 → .04 | k0 collisions: m = 0 → .04 |
|---|---|---|---|---|
| m1 g5 | k5 → k3 | +.66 → +.72 | -.19 → -.04 | .93 → .78 |
| m1 g6 | k4 → k2 | +.42 → +.59 | +.06 → +.42 | .58 → .23 |
| m2 g5 | k4 → k1 | +.62 → +.71 | +.09 → +.68 | .70 → .09 |
| m2 g7 | k4 → k4 | +.19 → +.48 | -.27 → +.31 | .78 → .19 |
| m3 g5 | k7 → k0 | +.03 → +.71 | -.14 → +.71 | .96 → .11 |
| m3 g8 | k0 → k0 | +.17 → +.51 | +.17 → +.51 | .48 → .14 |

- Monotone in every cell up to m = .04: k0's gain rises and its collisions fall, and the best step moves earlier or
  stays.
- m = .06 over-penalises on m1 g6 (best +.26, collisions .29) and slightly on m2 g5 (+.65); on m2 g7 it is flat.

**figures/exp24/cost_gain.png** (scripts/exp24/cost_gain_figure.py; data in cost_gain.csv). Gain vs network evaluations
per chunk (NFE), each family's Pareto frontier.
- Counting is ideal (stated in the script; PENDING): a branch at k adds 8-k evaluations, and a backward pass counts
  as 2.
- Attractor energy:
  - m1 g6: the k7 gradient step reaches +.49 at 10 NFE. Select and iterated select reach +.48-.49 only at 32-33 NFE.
    The hybrid reaches +.57 at 20 NFE.
  - m2 g8: k7 +.98 at 10 NFE; select is 0 at every cost.
  - m3 g5: k7 +.61 at 10 NFE = all-steps at 24 NFE; select reaches at most +.18.
- Collision-aware energy, m3 g5: select climbs steadily with compute, from +.48 at 32 NFE to +.61 at 64 and +.71 at 128
  (b0:16).
- **Reading:** one late gradient step is the cheapest gain. Select is worth its compute only with an aligned energy
  and a budget of ≥ 64 NFE.
- Open: the gradient family under the aligned energy (job 66800230) completes this panel tomorrow, together with the
  N=32 / 64 points (largeN).
- **Hybrid under the aligned energy (hybrid_aligned_0-1, shared).** h0x8 / h1x8 / h3x8 / h0x16 / h1x16 / h2x16 @k7,
  margin .04, on m3 g5, m2 g5, m1 g6 and m3 g8; λ is recalibrated on that energy.
  - Question: with an aligned energy, both select (k0-k1) and the k7 step work. Do they add?
  - Outputs: exp24/grad_aligned/<cell>/hybrid. Base comes from the sibling runs (same seed and episodes).

## Results, 2026-12-07 early morning (overnight batch)

**Large N (largeN_0-2, done).** Select at N=32 / 64, seed 0, 400 episodes. Gain (collision rate) at the best k, and at k0:

| cell | energy | N=16 best | N=32 best | N=64 best | k0 at N=16 → 32 → 64 |
|---|---|---|---|---|---|
| m1 g6 | aligned | k2 +.59 | k3 +.59 (.05) | k4 +.61 (.04) | +.42 → +.54 → +.59 |
| m2 g5 | aligned | k1 +.71 | k2 +.77 (.01) | k3 +.78 (.00) | +.68 → +.48 → +.24 (collisions .09 → .31 → .55) |
| m3 g5 | aligned | k0 +.71 | k1 +.75 (.06) | k2 +.76 (.06) | +.71 → +.60 → +.46 (collisions .11 → .22 → .36) |
| m1 g6 | attractor | k4 +.42 | k5 +.38 (.27) | k6 +.32 (.32) | |
| m2 g5 | attractor | k4 +.62 | k5 +.55 (.21) | k5 +.51 (.28) | -.08 → -.18 at N=32 / 64 |
| m3 g5 | attractor | k7 +.03 | k7 +.04 | k7 +.03 | every k < 6 ≤ -.14, collisions ≥ .89 |

- Prediction ("with the aligned energy the gain saturates at k0-k1") **failed**. The collision-aware energy is also
  exploitable once N is large: k0's gain falls and its collisions rise from N=16 to N=64 on m2 g5 and m3 g5.
- The best step moves about one step later per doubling of N, under both energies, and the best gain saturates
  (aligned ≈ +.76-.78; attractor falls). This is the same N×k law as before: with more candidates, the selection reaches
  further into the energy's tail, so a later (more local) branch is needed to keep the chosen chunk in support.
- "Aligned" is a matter of degree: a better energy moves the reversal point to larger N, it does not remove it.

**Seed-1 replicate, all 6 cells (seed1b, m2 g7 attractor still finishing in seed1b_1).** Probe-rule regret on held-out
episodes (probe on episodes 0-49): seed-1 attractor probe .030 vs push-cal .054 vs k0 .218 (24 (cell, N)); seed-1
aligned probe .033 vs k0 .080 vs push-cal .141. Same ordering as seed 0 (.027 / .044 / .281 and .036 / .077 / .149).

**Gradient under the aligned energy (grad_aligned_0 done: m3 g5, m2 g5; m1 g6 / m3 g8 running in grad_aligned_1).**
The collision term does not help the gradient family:
- m3 g5: best all +.60 (k5 +.57, k7 +.49) vs attractor all +.61 / k7 +.61.
- m2 g5: best k5 +.22 vs attractor k2 +.20.
- Aligned select on the same cells: +.76 / +.78 at N=64, +.71 at N=16.
- Reading: a relu barrier has zero gradient until the path is inside the margin, so it gives the gradient a signal only
  once the path is already about to collide. Select scores whole outcomes, so it uses the barrier fully.

**Hybrid under the aligned energy (hybrid_aligned, done for all 4 cells; table for m3 g5 / m2 g5).** Select then a k7
gradient step is worse than select alone: m3 g5 best hybrid h0x8@k7:502 +.39 (collisions .24) vs b0:8 / b0:16 alone
≈ +.6 / +.71 (collisions ≈ .1); m2 g5 best h2x16@k7:480 +.31 vs b2:16 ≈ +.7. With larger λ the hybrid collapses
(collisions .7-.9). The two families do not add under an aligned energy: the gradient step drags the selected
collision-free chunk back toward the attractor.

**π0.5 libero_10 replicate (66800325, done).** Lift rate of the redirect target, paired gain vs base (se), and the
instruction success that remains:

| condition | inits 0-9 (pooled dirs) | inits 10-19 | inits 20-29 |
|---|---|---|---|
| k9 (large λ) | +.30 (.07), instr .04 | +.33 (.06), instr .00 | +.38 (.07), instr .02 |
| all (large λ) | +.28 (.07), instr .12 | +.24 (.07), instr .06 | +.23 (.06), instr .08 |
| k5 (large λ) | +.30 (.06), instr .21 | +.26 (.06), instr .23 | |
| k2 (large λ) | +.36 (.05), instr .38 | | |
| select b0/b4/b8:8 | ≤ .01 | | |

- The single late step beats all-steps guidance on both held-out init sets (+.33 / +.38 vs +.24 / +.23). It replicates.
- New, from the pooled set: at matched lift (≈ +.30), the instruction success left falls with the step: k2 .38, k5 .21,
  k7 .18, k8 .08, k9 .04 (base .70). An early step redirects by choosing a different coherent motion. A late step
  distorts the motion that is already planned, so the original instruction fails.
- The best step therefore depends on the objective. For lift alone, late is cheapest. For lift without losing the
  instruction, early (k2) is better.
- k2 rests on one init set (0-9). Replicating it on inits 10-29 is the next π0.5 job.
- **Queued 2026-12-07 (e24-redirk2, requeue 4 GPUs):**
  - k2 on inits 10-19 and 20-29, plus k7 on 10-19 and k5 on 20-29;
  - same targets .3 / .6, base from the a dirs.
  - Prediction: at the large target, k2's lift is within ±.08 of k9's, and its remaining instruction success is
    ≥ .25, vs ≤ .05 for k9.

**Bootstrap intervals for the probe rule (2026-12-07; `probe_rule.py --boot 500`; output in
figures/exp24/probe_rule_bootstrap.txt).**
- Method: probe episodes (0-49) and held-out episodes (50-399) are resampled separately, with replacement. One
  resample is shared by every condition of a cell, so the comparisons stay paired.
- The 95% interval of (probe − best single rule) excludes 0 in all 5 settings:
  - attractor, vs push-cal: [−.020, −.008];
  - aligned, vs k0: [−.047, −.034];
  - margin .02, vs push-cal: [−.064, −.047];
  - seed-1 attractor, vs push-cal: [−.030, −.020];
  - seed-1 aligned, vs k0: [−.055, −.039].
- Caveat: these intervals cover episode noise only. The cells are fixed (6 per setting, 3 policies), so they do not
  measure generalization to new policies or tasks.
- The seed-1 m2 g7 attractor run is now complete. The seed-1 regrets are unchanged (.030 / .033).

**π0.5 k2 replicate (e24-redirk2 66817476, done, 12 min).** Lift gain / instruction success left (base instruction
.70):

| step: small λ, large λ | inits 0-9 | inits 10-19 | inits 20-29 |
|---|---|---|---|
| k2 | +.25 / .49, +.36 / .38 | +.20 / .47, +.22 / .37 | +.21 / .53, +.26 / .38 |
| k5 | +.18 / .50, +.30 / .21 | +.26 / .47, +.26 / .23 | +.21 / .50, +.26 / .25 |
| k7 | +.14 / .48, +.31 / .18 | +.22 / .45, +.24 / .16 | |
| k9 | +.15 / .19, +.30 / .04 | +.09 / .13, +.33 / .00 | +.12 / .18, +.38 / .02 |
| all | +.05 / .32, +.28 / .12 | +.09 / .27, +.24 / .06 | +.11 / .29, +.23 / .08 |

- Prediction, part 1 (k2's lift within ±.08 of k9's at the large target): **failed** on inits 10-29. k2 +.22 / +.26
  vs k9 +.33 / +.38. On inits 0-9 k2 was ahead (+.36 vs +.30).
- Prediction, part 2 (k2 keeps ≥ .25 instruction while k9 keeps ≤ .05): **held** on both sets (.37 / .38 vs .00 / .02).
- Replicated reading, all 3 init sets: early and mid steps at the small λ (k2, k5, k7) give +.20-.26 lift while keeping
  .45-.53 instruction success. At a similar lift, k9 / all keep ≤ .32 (all small λ, which lifts only +.05-.11) or
  ≤ .16.
  - Early / mid steps dominate the lift-vs-instruction trade-off.
  - The late step reaches the highest lift, but only by giving up the instruction.
- Figure candidate: lift gain vs instruction retained, one point per (step, λ, init set).
- Figure: figures/exp24/libero_tradeoff.png (scripts/exp24/libero_tradeoff_figure.py; data in libero_tradeoff.csv).
  "Small / large λ" are the λs calibrated to first-chunk action changes of .3 / .6.
  - k2 / k5 / k7 at the small λ cluster at +.18-.26 lift with .45-.53 instructed-object lift.
  - k8 / k9 / all fall below .32 at every lift.

**Gradient and hybrid under the aligned energy, all 4 cells (grad_aligned_1 done 2026-12-07 01:30).** Best gain
(collisions):

| cell | gradient, attractor | gradient, aligned | select, aligned (best N ≤ 64) | hybrid, aligned |
|---|---|---|---|---|
| m3 g5 | +.61 (k7) | +.60 (all), k7 +.49 | +.76 (b2:64) | +.39 |
| m2 g5 | +.20 (k2) | +.22 (k5) | +.78 (b3:64) | +.31 |
| m1 g6 | +.50 (k7) | +.42 (all), k7 lower | +.61 (b4:64) | +.61 (h0x16) |
| m3 g8 | +.65 (k7, ceiling) | +.65 (k7, ceiling) | +.51 (b0:16) | +.65 (ceiling) |

- The collision term never helps the gradient family (m1 g6 is worse: +.42 vs +.50).
- Select with the aligned energy beats every gradient setting in 3 of 4 cells. In the 4th (m3 g8), the k7 step alone
  reaches the ceiling.
- Hybrid under the aligned energy: below select in 2 cells (m3 g5, m2 g5), equal in m1 g6, at the ceiling in m3 g8.
  The earlier statement "worse than select alone" holds for 2 of 4 cells only.
- figures/exp24/cost_gain.png was rebuilt with the N=32 / 64 points. On the aligned panel, select now continues to
  +.76 at 386 NFE. The title's claim is unchanged.
