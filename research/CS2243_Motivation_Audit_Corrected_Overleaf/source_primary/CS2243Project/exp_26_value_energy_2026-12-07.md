# exp26: a learned-value energy, E = -Q(s, a) (2026-12-07)

## Why this energy (user request 2026-12-07: one more principled, general energy type)
The energies so far are hand-written for one task:
- the attractor (goal; misspecified, because it ignores collisions);
- the obstacle barrier (constraint);
- the π0.5 redirect target (also an attractor).

A learned action value is the general alternative. Its energy is E(s, a) = -Q(s, a), where Q(s, a) estimates the
task return of executing chunk a in state s, for any reward.
- Prior work: V-GPS (Nakamoto et al. 2024, "Steering Your Generalists") re-ranks N samples of a generalist policy with
  an offline Q, i.e. our select at k0.
- Prior work: DSRL's noise-aliased agent trains exactly such an action critic Q(s, a) (adsrl/best_of_n.py already
  scores candidates with it).
- Q is differentiable in a, so both steering families apply: select (argmin over candidates) and gradient guidance.

## Hypothesis (the paper's axis)
A learned Q is aligned with the task by construction: no misspecification. It is still exploitable, through
approximation error off the data it was trained on. This is the classic overestimation of offline RL.
- Prediction 1: select with -Q shows the same N×k law as the hand-written energies.
  - At small N, the best step is early (k0-k2).
  - The k0 gain falls as N grows (N=64 below N=16), and the best k moves later.
  - Reason: larger N reaches further into regions where Q overestimates.
- Prediction 2: a critic trained on a narrower action distribution (from DSRL at a late step, k6) is exploited sooner,
  so its best select step is later than that of a critic trained on k0 data.
- Prediction 3 (gradient): a late step (k5-k7) beats early steps, as for the attractor, because an early gradient
  moves the chunk off the critic's data.
- Falsified if: -Q select is monotone in N at k0 up to N=64 with no rise in collisions, and the best k stays k0 for
  both critics.

## Setup (planned; needs the exp25 final.pt checkpoints)
- Critics: the action critic (min over the 2 critics, as in DSRL's backup) of the exp25 runs, seed 1:
  - m1 g5 (avoiding-m5) at k0 and k6;
  - m2 g5 (k0, k6, seed 1) and m3 g5 (k0, k6, seed 2, because the seed-1 m3 job will not finish).
  - Each critic is trained with the true task reward of its cell (exp25 links the cells).
- Energy in scripts/exp21/avoid_guidance.py: new option --value_ckpt PATH, giving E = -Q(obs, a_model flattened).
  - Active on every chunk, because Q covers the whole task, unlike the attractor's level-3 window.
  - The default (no --value_ckpt) is unchanged.
- Conditions: select b<k>:<N>, k 0-7, N 2 / 4 / 8 / 16 / 32 / 64; gradient k0-k7 and all at the disp targets
  .002 / .004 / .008; 400 episodes, seed 0.
- Metric: the cell's target-gap rate (= task success of avoiding-m<g>) and collisions, paired with base.

## Gate (before launch)
1. The action convention: the agent's own steered sample for (s, k, w) equals avoid_guidance's candidate for the same
   (k, w, x_T), so Q sees the chunk exactly as in DSRL training.
2. With --value_ckpt, b<k>:1 = base, and the energy reported equals -Q from the agent's critic on the same input.
3. Timing per chunk for N=64 (critic width 2048 × 3, on CPU).

## Unstated choices (APPROVED by the user 2026-12-07 ~14:30: "I approve.")
- The energy type (learned value) and the critic source (exp25 DSRL action critics rather than a separately fitted
  Q on base rollouts).
- Seed-1 critics; k0 and k6 as the two data distributions.
- Always active (no level-3 window).
- Min over the 2 critics.

## Progress log
- 2026-12-07 02:50: gate 66839008 (2 min) PASSED on the m3 g5 k0 seed-2 critic, over 96 states along unsteered
  rollouts:
  - avoid_guidance's chunk for (state, x_T, k, w) equals DSRL's steered sampler's chunk exactly (k 0 / 3 / 6, max
    difference 0);
  - the energy equals −Q of DSRL's critic combination exactly;
  - Q ≈ 67 ± 1.5;
  - within one state, 16 re-noised candidates spread by sd .85 (k0), .69 (k4) and .40 (k7). So select has something
    to choose from, and less of it at late steps;
  - the gradient is finite (mean |g| 4.0).
- 2026-12-07 02:55: timing pilot 66839430: b0 / b7 at N 4 / 64, k7 / all, 26 episodes.
  - Result: 2 min 47 s, 6.9 GB.
  - Per call (batch 13): base 30 ms, b·:64 157 ms, k7 53 ms, all 206 ms. So ~250 s per 400-episode condition.
  - 26-episode preview, m3 g5, q from k0 (anecdotal, not a result):
    - base .04; b0:4 .92 (collisions .04); b0:64 .81 (collisions .19); b7:4 .04; b7:64 .12; k7 .15; all .23.
- 2026-12-07 03:00: submitted e26-m3q0 (66839791) and e26-m3q6 (66839797), shared, 28 CPUs, 4.5 h.
  - Per critic: select k0-7 × N 2 / 4 / 8 / 16 / 32 / 64, and gradient k0-k7 / all at the 3 disp targets.
  - 400 episodes, seed 0. Outputs: exp26/m3/q{0,6}/{select,gradient}.
  - m1 g5 / m2 g5 follow when their DSRL runs write final.pt.
- 2026-12-07 03:20: submitted e26-m1q0 (66842868), e26-m1q6 (66842870) and e26-m2q6 (66842882); same layout, seed-1
  critics. m2 q0 follows when m2_g5_k0_s1 writes final.pt.
  - The first 400-episode rows (m3 q0, N=2) already show a large effect: base .185; b1:2 .56, b2:2 .55, b3:2 .49,
    b4:2 .41, b5:2 .30.

## Partial results 2026-12-07 04:50 (m3 g5 select, N 2-32; 400 episodes; gain vs base .185, collisions)

| N | critic from DSRL k0: best | k0 | critic from DSRL k6: best | k0 |
|---|---|---|---|---|
| 2 | k0 +.39 (.19) | +.39 | k1 +.22 (.29) | +.20 (.34) |
| 4 | k0 +.72 (.05) | +.72 | k2 +.47 (.26) | +.42 (.34) |
| 8 | k1 +.79 (.02) | +.77 (.04) | k1 +.47 (.32) | +.41 (.39) |
| 16 | k1 +.80 (.01) | +.76 (.06) | k1 / k4 +.46 | +.26 (.56) |
| 32 | k1-k2 +.80 (.01) | +.72 (.10) | k4 +.44 (.34) | +.12 (.69) |

- **Prediction 1 holds on m3 g5.**
  - The -Q energy shows the N×k law: k0's gain peaks (k0 critic at N=8; k6 critic at N=4), then falls as N grows,
    with collisions rising.
  - The best step moves later: k0 critic k0 → k1-k2; k6 critic k1 → k4.
- **Prediction 2 holds.**
  - The critic trained on the narrower k6 data is exploited sooner and harder: k0 falls +.42 → +.12 by N=32, with
    collisions .34 → .69. The k0 critic's k0 only falls +.77 → +.72.
  - The k6 critic's best k reaches k4 at N=32.
  - The k6 critic is also a weaker energy overall: best +.47 vs +.80.
- So a learned value behaves like the hand-written energies. How exploitable it is depends on how much of the
  candidate distribution its training data covered.
- Pending: N=64, m1 g5 and m2 g5, and the gradient runs.

## Gradient with -Q (all 6 runs done 05:20) and m3 q6 at N=64
Best gain over the 3 disp targets (collisions), per step:

| run | best single step | k7 | all | select best (so far) |
|---|---|---|---|---|
| m1 g5, q k0 | k7 +.29 (.18) | +.29 | +.19 | pending |
| m1 g5, q k6 | k7 +.20 | +.20 | +.33 (.22) | pending |
| m2 g5, q k0 | k3 +.20 | +.06 | +.37 (.30) | pending |
| m2 g5, q k6 | k4 +.06 | +.05 | +.24 (.23) | pending |
| m3 g5, q k0 | k7 / k5 +.06 | +.06 | +.17 (.52) | +.80 (k1-k2, N 16-32) |
| m3 g5, q k6 | k7 +.01 | +.01 | +.03 | +.47 (k1-k2, N 4-8) |

- Prediction 3 ("a late gradient step beats early ones") holds only weakly. Gradient guidance on a learned critic is
  weak overall: no single step exceeds +.29, and all-steps guidance is the best gradient setting in 4 of 6 runs.
  - This is unlike the hand-written attractor, where one late step matched all steps.
  - On m3 g5, select beats every gradient setting by +.6 (k0 critic) and +.4 (k6 critic).
  - Reading: the critic's action gradient is not a reliable direction off its data (the familiar problem with
    critic-gradient policy improvement). Ranking candidates only needs Q's values on samples that are in support.
- **m3 g5, k6 critic, N=64:** k0 gain −.00 with .82 collisions (N=4 had +.42); the best step moves to k5 (+.36).
  Exploitation keeps growing with N, as predicted.

## Final results (all 6 jobs done 06:20; figure figures/exp26/value_nk.png, data value_nk.csv)
Select with E = −Q, gap 5, 400 episodes, seed 0. Gain vs base (collisions):

| policy, critic | k0 at its peak | k0 at N=64 | best at N=4 | best at N=64 | best overall |
|---|---|---|---|---|---|
| m1, DSRL-k0 | +.54 (N=4) | +.51 (.19) | k0 +.54 | k3 +.72 (.01) | k3 +.72 |
| m1, DSRL-k6 | +.56 (N=4) | +.23 (.51) | k1 +.61 | k4 +.66 (.08) | k1 / k4 +.70 |
| m2, DSRL-k0 | +.57 (N=4) | +.27 (.52) | k0-k1 +.57 | k1 +.28 (.51) | k2 +.61 (N=8) |
| m2, DSRL-k6 | +.70 (N=8) | +.54 (.25) | k1 +.67 | k2 +.77 (.02) | k2 +.77 |
| m3, DSRL-k0 | +.77 (N=8) | +.69 (.12) | k0 +.72 | k1 +.79 (.03) | k1-k2 +.80 |
| m3, DSRL-k6 | +.42 (N=4) | −.00 (.82) | k2 +.47 | k5 +.36 (.32) | k1-k2 +.47 |

**Verdict on the written predictions**
1. **The N×k law holds for the learned energy.**
   - In 6 of 6 panels, k0's gain peaks at N=4-8 and then falls, and its collisions rise.
   - In 5 of 6, the best step moves later as N grows: m1 k0 → k3, m1 (k6 critic) k1 → k4, m2 (k6 critic) k1 → k2,
     m3 k0 → k1, m3 (k6 critic) k2 → k5.
   - In the 6th (m2, k0 critic), every step degrades at large N (best +.61 at N=8 → +.28 at N=64) and the best step
     stays k1. That critic is exploitable at every step.
   - One irregularity: m1 with the k0 critic has a dip at N=16 for k0 (+.30, se .03) and recovers to +.51 at N=64.
2. **The narrow-data critic is exploited sooner: 2 of 3 policies.**
   - m1: the k0 gain falls .56 → .23 with the k6 critic, vs .54 → .51 with the k0 critic.
   - m3: .42 → .00 vs .77 → .69.
   - Reversed on m2: the k0 critic is the more exploitable one (.57 → .27 vs .70 → .54). Its DSRL run is one that
     collapsed at the 12k eval (exp25), so its critic may be less reliable. That is an observation, not a tested
     cause.
3. **A late gradient step is not the best use of a learned value.** Gradient guidance on −Q is weak (≤ +.37, mostly
   from all-steps guidance). Select beats it by +.24 to +.63 across the 6 runs (corrected 2026-12-07; +.4-.6 held on m3 only). Critic values rank in-support samples well; critic gradients
   point off the data.

**Place in the paper**
- The learned value is a general energy: any task with a reward, no hand-written geometry.
- Its exploitation comes from approximation error, not misspecification, and it still produces the same N×k law.
- The rule therefore covers misspecified, partly aligned and learned energies:
  - branch early when N is small or the energy is trustworthy;
  - move the branch later as N grows, or as the energy's support narrows;
  - for learned energies, select rather than follow gradients.
- Caveats:
  - One seed per critic, and one cell (gap 5) per policy.
  - The critics come from short DSRL runs (15k env steps).
  - The m2 reversal is unexplained.

## Follow-up queued 2026-12-07 06:30: critic-seed replicate (is the m2 reversal critic-specific?)
- Same select grid (k0-7 × N 2-64, 400 episodes, seed 0 rollouts), with the seed-2 DSRL critics for m1 g5 and m2 g5
  (k0 and k6). Jobs e26-m1s2, e26-m2s2 (shared, 2 runs each).
- Prediction: the N×k law (k0 peaks then falls; best step moves later) holds for all 4 new critics. For the
  data-coverage effect:
  - if the m2 reversal came from the seed-1 k0 critic, the seed-2 critics on m2 show the k6 critic exploited sooner,
    as on m1 / m3;
  - if they reverse again, the effect is policy-specific and the coverage claim stays at 2 of 3 policies.

## Cross-energy summary figure (2026-12-07 07:20; analysis only, no new runs)
- figures/exp26/energy_law.{png,csv} (`scripts/exp26/energy_law_figure.py`): m2 g5 and m3 g5, the two cells every energy
  was run on. Seed 0, the same 400 episodes, base paired. Attractor and collision-aware N 2-16 come from exp21 / exp24
  (aligned m2: exp24/aligned margin .04; aligned m3: exp24/heldout_obst margin .04), N 32 / 64 from exp24/largeN.
- k0's gain peaks, then falls, in all 8 (energy, cell) curves. The N at the peak orders the energies by how
  exploitable they are:
  - attractor: N = 2-4 (m3 never above +.19);
  - learned −Q: N = 4-8 (k6 critic on m3 falls to .00 at N=64; k0 critic on m3 only .77 → .69);
  - collision-aware: N = 16 on both cells (+.68 / +.71), then .24 / .45 at N=64.
- The best-step row (argmax over k) is noisy where several k are within ~.03, so the learned-energy lines move less
  cleanly than the hand-written ones (m2 k0 critic stays at k1-k2). The k0-gain row is the cleaner read of the law.

## Follow-up queued 2026-12-07 07:30: second gap per policy (caveat "one cell per policy")
- Same select grid (k0-7 × N 2-64, 400 episodes, seed 0 rollouts) on the other DSRL cell of each policy, with that
  cell's own DSRL critics (k0 and k6): m1 g6 (seed-1 critics), m2 g7 (seed-1), m3 g8 (seed-2; seed-1 m3 runs timed out
  without final.pt). Jobs e26-m1g6 66872979 (kempner_cpu), e26-m2g7 66872984, e26-m3g8 66873013 (shared), 2 runs each. Gradient arm not rerun (its verdict was clear).
- Predictions, written before launch:
  1. k0's gain peaks and then falls by N=64 for all 6 new critics (N×k law; the energy is learned, hence exploitable).
  2. Best select gain ≥ the collision-aware energy's best on the same cell minus .10 (exp24 aligned: m1 g6 +.59-.61,
     m2 g7 and m3 g8 from exp24/aligned and heldout_obst).
  3. Coverage effect (k6 critic exploited sooner than k0 critic) holds on at least 2 of 3 cells; weaker claim if not.

## Result 2026-12-07 09:10: critic-seed replicate (e26-m1s2, e26-m2s2, done)
k0 gain at N = 2 / 4 / 8 / 16 / 32 / 64 (collisions at N=64), best step at N=2 → N=64, best gain:

| cell, critic | seed 1 | seed 2 |
|---|---|---|
| m1, DSRL k0 | .29 .54 .47 .30 .42 .51 (.19); k0 → k3; +.72 | .17 .28 .45 .60 .55 .52 (.23); k0 → k1; +.60 |
| m1, DSRL k6 | .34 .56 .40 .14 .15 .23 (.51); k0 → k4; +.70 | .33 .61 .61 .46 .24 −.01 (.75); k0 → k4; +.71 |
| m2, DSRL k0 | .30 .57 .56 .54 .35 .27 (.52); k1 → k1; +.61 | .33 .63 .64 .52 .32 .18 (.60); k1 → k3; +.76 |
| m2, DSRL k6 | .32 .66 .70 .68 .64 .54 (.25); k1 → k2; +.77 | .28 .49 .61 .60 .44 .24 (.54); k0 → k2; +.69 |

- Prediction part 1 (N×k law for all 4 new critics): **holds.** k0's gain peaks (N = 4-16) and falls by N=64 in all 4.
  The best step moves later in all 4, weakly for the m1 seed-2 k0 critic (k0 → k1, its k0 drop is only .60 → .52).
- Prediction part 2 (is the m2 reversal critic-specific?): **the second branch holds: it is not seed noise.**
  - On m1 the coverage effect replicates: the k6 critic's k0 gain falls to −.01 (collisions .75), the k0 critic's to
    .52.
  - On m2 with seed-2 critics both are exploited about equally, the k0 critic slightly more: peak → N=64 drop .46
    (k0) vs .37 (k6); N=64 gains .18 vs .24. Seed 1 had .30 vs .16.
  - So on m2 the narrow-data (k6) critic is not the more exploitable one, for two critic seeds. The coverage claim
    stays at 2 of 3 policies (m1 two seeds, m3 one seed) and is reported as policy-dependent.
- Side observation, not a tested cause: both m2 g5 k0 DSRL runs (seeds 1 and 2) collapsed at the 12k eval (exp25).
  But m1 g5 k0 seed 1 also collapsed (and stayed at 0 at 15k) and its critic is the least exploited of the m1
  critics, so "collapsed runs give worse critics" does not explain the pattern.
- Critic quality varies by seed: m1 best gain +.72 (seed 1) vs +.60 (seed 2) for the k0 critic. The law is stable
  across seeds; the level of the gain is not.

## Status 2026-12-07 10:10: second-gap jobs suspended by a cluster outage
- At 09:32 Slurm suspended every running job (all partitions shown "down"; the controller was unreachable ~09:50-10:05).
  e26-m1g6 / m2g7 / m3g8 were ~70-85 % done (N up to 32-64). Nothing cancelled or resubmitted; the runs skip finished
  conditions if they are ever restarted.
- Partial read (N ≤ 32): m1 g6 and m3 g8 follow predictions 1 and 3 (k0 peaks then falls; the k6 critic is exploited
  sooner: m3 g8 k0 gain .34 → −.03 at N=32, collisions .70). m2 g7 is near ceiling (base .50, gains flat ≈ +.45-.50
  for every k ≤ 4); the k6 critic's k0 shows no fall up to N=64 (.49 → .47). Final verdict after the runs end.

## Result 2026-12-07 14:25: second gap per policy (e26-m1g6 / m2g7 / m3g8 resumed after the outage and completed 13:14-13:47)
k0 gain at N = 2 / 4 / 8 / 16 / 32 / 64 (collisions at N=64); best gain over (k, N); collision-aware best on the same
cell (exp24, margin .04, N ≤ 16, or N=64 for m1 g6):

| cell | critic DSRL k0 | critic DSRL k6 | best (k0 / k6 critic) | collision-aware best |
|---|---|---|---|---|
| m1 g6 | .30 .53 .57 .52 .39 .26 (.38) | .38 .44 .40 .34 .20 .05 (.59) | +.63 / +.60 | +.59-.61 |
| m2 g7 | .23 .39 .43 .42 .39 .32 (.18) | .34 .49 .49 .49 .48 .47 (.03) | +.48 / +.50 | +.48 |
| m3 g8 | .29 .39 .42 .26 .15 .10 (.55) | .34 .33 .27 .11 −.03 −.18 (.83) | +.57 / +.56 | +.51 |

- **Prediction 1 (k0 peaks then falls by N=64, all 6 critics): 5 of 6.** It fails on m2 g7 with the k6 critic: k0 is
  flat at .47-.49 from N=4 to 64 with ≤ .03 collisions. m2 g7 is a ceiling cell (base .50, every method tops out at
  ≈ +.48-.50, as with the collision-aware energy in exp24), so there is no room to see a fall. With the k0 critic the
  fall on m2 g7 is small (.43 → .32).
- **Prediction 2 (best gain ≥ collision-aware best − .10): holds on all 3 cells**, and the learned value is at least
  as good on each (+.60-.63 vs +.59-.61, +.48-.50 vs +.48, +.56-.57 vs +.51). No hand-written geometry needed.
- **Prediction 3 (narrow-data k6 critic exploited sooner on ≥ 2 of 3 cells): holds on 2 of 3** (m1 g6: .05 vs .26 at
  N=64; m3 g8: −.18 vs .10, collisions .83 vs .55). Reversed again on m2 g7: the k6 critic is the safer one, as on
  m2 g5 with both critic seeds. So the coverage effect is policy-dependent: it holds on m1 and m3 (all 5 critic pairs
  there) and reverses on m2 (all 3 pairs there).
- Best step moves later with N in all 6 (from k0-k1 at N ≤ 4 to k2-k4 at N=64).

**exp26 overall (12 critic pairs × 3 policies × 2 cells + seed replicate):**
- The N×k law holds for a learned energy in 15 of 16 critic runs (6 gap-5 + 4 seed-2 + 6 second-gap; corrected 2026-12-07 from "17 of 18"); the one exception is a ceiling cell.
- Select with −Q matches or beats the hand-written collision-aware energy on every cell tested, with no task geometry.
- The data-coverage story is policy-specific (m1 / m3 yes, m2 no); report it as an observation, not a rule.
- APPROVED by the user 2026-12-07: critic choice (min over 2 critics; DSRL k0 / k6 sources), value energy active on every chunk.
- Figure: figures/exp26/value_nk_second.png (`value_nk_figure.py OUT second`).
