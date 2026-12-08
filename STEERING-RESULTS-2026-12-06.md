# When to steer once: consolidated results (exp19-exp24, as of 2026-12-06 night)

Question: if we steer a frozen diffusion / flow policy at ONE denoising step, which step should it be, and can we tell
before deployment? We use two steering families:
- **gradient**: OmniGuide-style guidance at step k, with λ matched to the first-chunk action change;
- **select**: branch-and-select at step k with N candidates (candidate 0 = unsteered).

Policies:
- pi0.5 on LIBERO (flow, 10 steps);
- DPPO D3IL Avoid m1 / m2 / m3 (DDIM, 8 steps);
- robomimic DPPO can / square / transport / td20.

Details, jobs and PENDING choices are in the per-experiment notes, `exp_19` … `exp_24`.

## 1. Gradient: one late step is enough
- **pi0.5.** One gradient step at k9 matches or beats guiding at every step: redirect +.48 vs all +.38 (paired
  +.10, se .046). It costs +3 % sampler time vs +26 % for all steps. Early steps do almost nothing (k0 .15) even at
  huge λ.
  - Replicates on held-out inits (exp21). On generic prompts, the late steps k8-k9 are best (+.25 object, +.13
    spatial).
  - Third suite, libero_10 (exp24): k9 +.30 / k8 +.31 vs all +.28, at 0.90-0.92x vs 1.15x sampler time; k0 +.06 even at
    λ 6.5e5.
- **Avoid, every cell gradient wins** (exp21-24). A single k6-k7 step is within noise of, or better than, all steps:
  - m1 g7: k7 +.83 vs all +.51.
  - m2 g8: k7 +.98 vs all +.59.
  - m3 g8: k7 +.65 = all +.63.
  - m3 g5: k7 +.61 = all +.61.
- **robomimic.**
  - can: single step +.14 vs all +.16.
  - transport / td20: null for every setting.

## 2. Select: the best step depends on N and on how far the energy can be trusted
- **With an energy that can be exploited** (attractor only), the best select step moves LATER as N grows:
  - m1 g5: N 2 / 4 / 8 / 32 → k0 / k2 / k5 / k6.
  - Same on m1 g6, m2 g5, m2 g7 (held out), and robomimic can: N 2 / 4 / 8 / 16 → k0 / k1 / k2 / k3,
    ≈ +.35, about 2.5× gradient's best.
  - At large N and early k, select finds candidates that lower the energy by crashing (m2 g7: N=16 k0 -.27,
    collisions .78).
- **With an energy aligned with success** (collision term), early branching is rescued and the best step moves back
  toward k0, with the gain rising in N:

  | cell | N=16, attractor only | N=16, aligned |
  |---|---|---|
  | m3 g5 | k7 +.03 (k0 -.14) | **k0 +.71**, collisions .10 |
  | m2 g5 | k4 +.61 (k0 +.09) | **k1 +.70**, collisions .04 |
  | m3 g8 | +.17 | **k0 +.51** |
  | m2 g7 | +.19 | +.48 (ceiling; flat over k1-k5) |
  | m1 g5 | k5-6 | k3-4 +.72 |
  | m1 g6 | k4 +.42 | k2 +.59, collisions .05 |

- **Reading:** "later with N" is a symptom of energy exploitation, not a property of the policy. With an
  exploitable energy, branching late limits select to safe samples. With an aligned energy, the most diverse branching
  wins (figures/exp24/aligned_nk.png).
- **Pre-deployment estimate (push-cal):** pick the k whose open-loop push of the selected candidate matches a
  per-policy calibrated push D*.

  | setting | push-cal mean regret | comparison |
  |---|---|---|
  | Avoid, 29 cells | .022 | max-gain .45 (always k0), push-free .079 |
  | robomimic can | .003 | Avoid's D* with no robomimic rollouts: .002, after normalising by the policy's
    k0 spread |
  | held-out m2 g7 | .068 | fixed k3 .038, push-free .065 |

  It fails where the energy is misaligned, and it does not follow a change of energy:
  - robomimic square: regret .16-.22.
  - With the aligned Avoid energy and D* fixed from the attractor calibration, push-cal regret is .146 over 22
    cells, while max-gain / k0 give .076. The selected candidate's push barely changes with the energy, so D* is
    energy-specific and needs recalibration.
  - Max-gain is the worst rule with the exploitable energy (.45) and the best with the aligned one.
  - **Fix: a two-probe rule.** Run select at N=16 at k0 and at push-cal's step on 50 episodes. If k0 is at least as
    good, use k0 at every N; otherwise use push-cal. Held-out regret is .027 (attractor energy, 30 cell × N) and .036
    (aligned energy, 22), vs push-cal .044 / .149 and k0 .281 / .077 (scripts/exp24/probe_rule.py).

    | energy | probe rule | push-cal | k0 |
    |---|---|---|---|
    | attractor (30 cell × N) | **.027** | .044 | .281 |
    | aligned, margin .04 (22) | **.036** | .149 | .077 |
    | **prospective: margin .02 (24), rule frozen** | **.020** | .077 | .130 |
    | seed-1 replicate, attractor (24, all 6 cells) | **.030** | .054 | .218 |
    | seed-1 replicate, aligned (24, all 6 cells) | **.033** | .141 | .080 |

    Regret is in target-rate units, on episodes 50-399; the probe uses episodes 0-49.
- **Alignment is graded, and so is the best step.** At margin .02, m1 / m2 crash rarely and the best step is
  intermediate (k2-k4, +.62 to +.76). On m3 that margin still lets candidates through obstacles (collisions ~.5) and
  the best step stays early with small gains.
- **Replication:** a new noise seed reproduces both laws on m1 g6, m2 g5 and m3 g5. With the attractor energy the step
  moves later with N; with the aligned energy it stays at k0-k1. N=16 gains are within .03 of seed 0.

## 3. Which family? Support and alignment
- **Select can only help if the target has support under the policy's own noise.**
  - Every Avoid cell with base support < .06 gives select ≤ +.04 (m2 g6, m3 g6, m3 g7, m1 g7, m1 g8, m2 g8).
  - pi0.5's object choice barely depends on the noise: a fresh sample changes the first lifted object in only
    4.5-12.5 % of episodes, on libero_object / spatial / 10 under generic prompts. The commitment curve is flat in k
    (figures/exp24/commitment.png).
  - Accordingly, select never redirects pi0.5 (0/1200) and adds ≤ +.07, while gradient k9 redirects (+.48).
  - Avoid instead keeps its decision open until the last steps: P(gap differs) .66 → .12 from k0 to k7.
- **Support is necessary, not sufficient.**
  - The 0.2-support rule (from 8 cells) was right on 3 of 4 held-out cells. It missed m3 g8 (support .35), where
    the attractor energy is misaligned.
  - With the aligned energy, select there rises to +.51, still below k7 gradient +.65.
  - robomimic square is the same failure, with no aligned energy tried.
- **Practical rule:**
  - support high and energy aligned → select at the push-matched step;
  - support low → one late gradient step;
  - if unsure, measure the energy-free k0 flip rate (one condition, no energy).

## 3b. Paper figures (exp24)
- figures/exp24/margin_sweep.png: select at N=16 as the energy's obstacle margin grows (0 → .04), on 6 cells.
  - k0's gain rises in every cell (e.g. m3 g5 -.14 → +.71, m2 g7 -.27 → +.31), and the best step moves earlier
    (m3 g5 k7 → k0, m2 g5 k4 → k1, m1 g5 k5 → k3).
  - Margin .06 over-penalises (m1 g6 +.26).
- figures/exp24/cost_gain.png: gain vs network evaluations per chunk (ideal count).
  - Under the attractor energy, one k7 gradient step (+2 evaluations) reaches +.49 / +.98 / +.61 (m1 g6 / m2 g8 /
    m3 g5). Select at 3× the cost reaches .49 / 0 / .18.
  - With the collision-aware energy, select keeps rising with compute: +.61 at 64 evaluations, +.71 at 128.
- figures/exp24/aligned_nk.png (N × k heatmaps) and figures/exp24/commitment.png (pi0.5 vs Avoid flip rates) as
  before.

## 4. More steering is not better at matched compute (exp24)
- **Iterated select** (select at 2-3 steps, n each) vs one-step select with the same number of denoising passes, on
  m1 g5 and g6, all k1 < k2, n 2 / 4 / 8:
  - It never beats the best one-step select at ≤ its cost (g6: two-stage at 16 passes +.468 < one-step N=8 +.492).
  - Three stages are worse and crash more.
- **Select-then-guide hybrid** (select at k, then one k7 gradient step), 8 cells:
  - It beats both parts exactly where the k7 step alone works: m1 g6 +.59 vs .49 / .49; m1 g7 +.91 vs .83; m2 g8
    +1.00; m3 g8 reaches the ceiling at a smaller λ.
  - It crashes where k7 alone crashes (m1 g5, m2 g5).
  - So it is an improved gradient step, not a way around the regime decision.

## 5. Null / negative results to report
- robomimic transport and td20: neither family moves success (|gain| ≤ .10, se .035, no k structure).
- robomimic square: select hurts at every k < 7 (misaligned energy).
- m1 g8: nothing reaches it.
- libero_goal could not be run: its task targets are regions, so the reach energy has no object.

## 6. Open / pending
- An aligned energy for robomimic square (not attempted; design choice).
- All unstated choices are listed as PENDING in the exp notes and need your approval: margins / weights, D*
  calibration cells, support threshold, generic prompts, iterated-select noise streams, hybrid λ reuse.
- Running overnight (exp24 note, "Queued 2026-12-06 night"):
  - large-N select (N=32 / 64) under both energies;
  - seed-1 on m1 g5, m2 g7 and m3 g8;
  - gradient steering under the aligned energy (matched select-vs-gradient comparison);
  - pi0.5 libero_10 held-out-init replicate.
- **exp25 (DSRL meets select, running):** does training-free select predict DSRL's best steering step per task?
  - The Avoid gym envs avoiding-m{g} use the true, collision-aware reward of our select cells.
  - The exp15 window rule gives one k per policy (m1: 3, m2 / m3: ≈4). Aligned select predicts k0-k1 on m3 g5,
    m3 g8 and m2 g5.
  - Matrix: 48 CPU DSRL runs (6 cells × k 0 / 2 / 4 / 6 × 2 seeds). Predictions are in exp_25_dsrl_vs_select_2026-12-06.md.

## 7. Status 2026-12-07 ~00:30 (autonomous loop)
**Solid (replicated):**
- One late gradient step ≈ all-steps guidance at ~1/8 of the extra compute.
  - Avoid: 3 policies.
  - π0.5 libero_10: on held-out inits 10-29, k9 +.33 / +.38 vs all +.24 / +.23.
- Select's best step moves later as N grows, about one step per doubling of N (N=2 → 64), under both energies. It
  replicates on seed 1 in all 6 cells.
- The two-probe rule picks the select step with regret .027-.036 vs .044-.28 for either single rule, on 5 settings:
  seed 0 attractor / aligned, the prospective margin .02, and seed 1 attractor / aligned.

**New tonight:**
- The collision-aware energy is also exploitable at large N.
  - k0 gain on m2 g5: +.68 → +.48 → +.24 at N=16 → 32 → 64; collisions .09 → .55.
  - "Aligned" is graded: a better energy moves the reversal to larger N, it does not remove it.
- Under the aligned energy, select (+.76-.78 at N=64) beats every gradient setting (best +.60 / +.22). The barrier
  gives a gradient only once the path is already inside the margin.
- Select followed by a k7 gradient step under the aligned energy is worse than select alone in 2 of 4 cells (+.39 vs
  ≈ +.7 on m3 g5), equal in 1, at the ceiling in 1. The collision term never helps the gradient family (4 cells).
- π0.5 libero_10 (replicated on 3 init sets, figures/exp24/libero_tradeoff.png): early / mid steps (k2-k7, small λ)
  redirect +.18-.26 while keeping .45-.53 instructed-object lift (base .70); k8 / k9 / all keep ≤ .32 at every lift.
  k9 alone reaches the highest lift (+.30-.38) but drops the instruction (≤ .04). The best step depends on what has
  to be preserved.

**Weak:**
- Bootstrap CIs (episode-level) on the probe-rule regret now exclude 0 in all 5 settings; cells are fixed (6), so
  generalization over tasks rests on 6 cells × 3 policies.
- Select is null outside Avoid / can.
- π0.5 trade-off: 3 init sets × 10 tasks, one seed.

**Running:**
- exp26 value-energy steering, 6 jobs (m1 / m2 / m3 g5 × critics from DSRL k0 / k6), ~3.5 h each.
- seed1b_1 (m2 g7) and grad_aligned_1 (m1 g6, m3 g8).

**Next:**
- exp26: a learned-value energy -Q(s, a) from the exp25 DSRL critics (user request for a more general energy; note
  exp_26_value_energy_2026-12-07.md; code in avoid_guidance --value_ckpt; gate written).
- Bootstrap CIs.

## 8. DSRL vs select (exp25, analysed 2026-12-07 04:30; details exp_25_dsrl_vs_select_2026-12-06.md)
- **Negative result.** Training-free select does not predict DSRL's best step.
  - Over 6 cells, 3 policies, 2 seeds, k0 / 2 / 4 / 6: DSRL ranks the steps the same everywhere, k0 ≈ k2 > k4 >> k6
    at 8k env steps (stochastic evals).
  - Aligned select's best step changes with the task (k0-k4).
  - The window rule's k3 / k4 is also slower than k0-k2.
- Early steps learn fastest but are unstable. At the 12k eval, 10/12 k0 and 5/12 k2 runs drop below .2 success,
  against 0/12 for k4 and k6; most recover by 15k. The cause is unexplained (flagged).
- Reward swap (one seed): training DSRL on the selection energy makes early steps fail only on m1 g6. That is
  suggestive, not a result.
- Measurement caveat: no evals between 1k and 4k env steps (the initial rollouts), and the deterministic eval at k0 is
  degenerate. Arms are compared on 100-episode stochastic evals.

## 9. A learned-value energy E = −Q(s, a) (exp26, done 2026-12-07 06:20; exp_26_value_energy_2026-12-07.md)
- Critics: the DSRL action critics from exp25 (m1 / m2 / m3, gap 5; trained at k0 = broad action data, at k6 =
  narrow). Gate: exact match to DSRL's own scoring. Figure: figures/exp26/value_nk.png.
- **The same N×k law holds.**
  - k0's gain peaks at N=4-8 and then falls, with collisions rising, in 6 of 6 (policy, critic) panels.
  - The best step moves later with N in 5 of 6 (up to k5, for m3 with the k6 critic, where k0 reaches −.00 with .82
    collisions at N=64).
- Best gains: +.66-.80, comparable to the hand-written collision-aware energy (+.71-.78).
- The narrower-data critic is exploited sooner on m1 and m3, but not on m2.
- Gradient guidance on −Q is weak (≤ +.37); select beats it by +.24 to +.63 across the 6 runs (corrected 2026-12-07).
- Reading: a learned value is the general energy. It is exploited through approximation error instead of
  misspecification, and the same rule picks the step.

- Cross-energy summary (figures/exp26/energy_law.png, m2 / m3 gap 5, same 400 episodes): k0's gain peaks then falls
  under all four energies; the peak N orders them by exploitability: attractor 2-4, learned −Q 4-8, collision-aware 16.
  Candidate main-text figure for the "when to branch" rule.
- Critic-seed replicate (m1 / m2, seed-2 critics, 09:10): the N×k law holds for all 4 new critics. The coverage
  effect (narrow-data k6 critic exploited sooner) replicates on m1 and fails again on m2 (both critics exploited about
  equally, k0 slightly more), so it is policy-dependent: 2 of 3 policies. Pending: the other gap per policy
  (m1 g6, m2 g7, m3 g8; ~10:30).
- Second gap per policy (m1 g6, m2 g7, m3 g8; done 13:47 after the 09:32-~13:00 cluster outage): k0 peaks then falls
  in 5 of 6 critic runs (exception: m2 g7, a ceiling cell, flat at +.47-.49). Best −Q select gain matches or beats the
  collision-aware energy on all 3 cells (+.60-.63 / +.48-.50 / +.56-.57 vs +.59-.61 / +.48 / +.51). The narrow-data
  critic is exploited sooner on m1 g6 and m3 g8, reversed on m2 g7 (as on m2 g5): policy-dependent.
  exp26 is complete; the learned value is the third energy type for the paper.

## 2026-12-07 evening: base-policy critic, no RL (exp27 Avoid, exp28 robomimic)
- Critic Q^π(s, a) fitted on 4,000 rollouts of the frozen policy (3,000 on transport), outcome labels, 5-MLP bootstrap
  ensemble; select energy −(mean − β·std). Details and pre-registered checks: exp_27_base_critic_2026-12-07.md,
  exp_28_robomimic_value_2026-12-07.md.
- Avoid (6 cells, 400 eps): best gains +.50 to +.82; ≥ the best DSRL critic on 4/6, within .005 on 2/6. N×k law 6/6.
  β = 1 raises k0 at N=64 in 5/6 (up to +.30) with peak within .05.
- robomimic (200 eps): square .465 → +.405 (42/42 k<7 cells positive; attractor: 1/29), can +.47 (attractor +.36),
  transport +.26 (attractor +.105). Law holds on all 3 (N to 64 on square / can: k0 −.13 / −.30 from peak; best k 2→4 / 1→3); β = 1 does not help on robomimic.
- Data scaling (square / can): 100 → +.075 / +.13, 300 → +.17 / +.175, 1,000 → +.26 / +.295, 4,000 → +.39 / +.465.
- Fresh-seed replicate (400 eps, base .52): square +.31, can +.39 at the best steps (all 12 cells lower than the
  grid maxima, winner's curse + higher base); k0 at N=64 → +.03 on both. Transport N=32: best step 5 → 8 → 11 as
  N = 8 → 16 → 32, k0 +.225 → +.01.
- Frozen two-probe rule on the MC critic (prospective, Avoid 6 cells): regret .010 (CI [.008, .022]) vs push-cal .051,
  k0 .097 (N ≤ 16); .010 vs .056 / .142 at N ≤ 32.
