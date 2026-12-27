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

## Where we are, 2026-12-16 03:00 (autonomous loop; agenda RESEARCH-AGENDA-2026-12-16.md)
- **Solid** (paper draft icml2027_draft_2026-12-16): the claims of sections 2-7 above; nothing new is solid yet tonight.
- **New, weak (2 items each, smoke grids):** on pixel-space ADM, DPS inverse problems respond strongly to guidance
  (base ~9 dB -> 19-21 dB with a 4-step window at k4 or all-step guidance, ~15 dB with one step at k10); on DiT the
  same relative push moves them only to 10-11 dB. Mixed steering (best-of-8 at k1, then one guidance step at k2) beat
  matched best-of-9 and single-step guidance on DiT sr4 in both smoke items.
- **Running / queued (exp32, exp_32_image_benchmarks_2026-12-16.md):** e32-dit-inv (DiT inverse, 100 images) and
  e32-adm-inv (pixel ADM inverse + mixed steering), both pending on kempner; e17-ad-s0 (LIBERO-PRO adaptive k, 2
  A100s) still pending on kempner_requeue since 2026-12-15. Steering GPUs committed: 4 (none running yet).
- **Code added tonight:** pixel ADM adapters (cond / uncond, guided-diffusion @ 22e0df8), `--mix` mixed steering,
  dependency fixes (ensure_deps.sh, ImageReward import without its training code).
- **Next:** DiT t2i, SD3.5 t2i (~47 GPU-h), admu inverse, adm / admu t2i as slots free; `--mix` pass over dit_inverse;
  then agenda items 3-6.

## Where we are, 2026-12-16 13:35
- **GPUs (4/4):**
  - e32-adm-inv 2805579 is at item 44/100 after 7.0 h. It is the ADM inverse run with the mixed (best-of-N + gradient) arm. ETA ~23:30.
  - e32-dit-t2i 2903884 is at item 11/100 after 1.1 h. It is DiT reward alignment with the mixed arm. ETA ~23:45.
  - e17-ad-s0 2774022 (2 GPUs) is still pending on requeue.
- **exp33 (GR00T N1.5 on RoboCasa365):** the environment build (e33-env 2918501, 3rd attempt) is past pip and is downloading the kitchen assets.
  - Earlier failures: pip temp dirs on NFS; lerobot's rerun-sdk pin; opencv 4.8 under numpy 2. All fixed in the sbatch.
  - Next: GPU smoke (`scripts/exp33/slurm/smoke_gr00t.sbatch`, OpenDrawer, 10 episodes), then the per-task base screen. Both wait for a GPU slot.
- **exp32 interim (ADM, 10 items):** the steering step that gives the best result moves later as the guidance strength rises; mix k0→k8 is no better than guide1 alone so far. Final numbers will come from summarize.py when the suites finish.

## Where we are, 2026-12-16 23:25
- pi0.5 adaptive k (exp17), seed 0, finished:
  - det t2 .86 (k0 .80-.86), t9 .76 (k0 .88); adaptive is about equal to k0;
  - the learned k marginal is near uniform, so A2/A3 fail;
  - seed 1 is queued (3045713).
- exp34 condition vs noise:
  - DiT, pi0.5 actions and pi0.5 rollouts are done (see exp_34);
  - SD3.5 homonyms: 5/16 words done. In all five, the ambiguous prompt always gives the same sense, so the noise never
    picks the meaning so far. On "bat", the sense is decided by step ~7-9 of 20;
  - e34-images 3062139 queued: ADM class groups, then the remaining SD3.5 words.
- exp32 DiT t2i finished: best-of-N is best at k0 and decays; guidance is best at k18, the late steps, for all 3 rewards;
  the k0 selection + k16 gradient mix beats both, with better held-out metrics.
  - B1 is inverted: aesthetic hacking happens late, not early.
  - R1 holds 5/6.
- GPUs: adm-inv 1 (ends ~01:00), e17-ad-s1 2 (pending), e34-images 1 (pending) = 4. GR00T screen waits for adm-inv.

## Where we are, 2026-12-17 07:40
- exp34 condition vs noise, image side done (DiT, ADM, SD3.5):
  - class-conditional models fix the class mid-trajectory (ADM k ~9, DiT k ~11 of 20); the noise resolves after it;
  - near vs random class groups do not differ, so C1-C4 are falsified;
  - SD3.5 homonyms: the text encoder resolves 14/16; where the noise does choose the meaning (bass, pitcher) it commits
    by k2-4.
- exp32: DiT t2i and ADM inverse are finished.
  - Selection works best at k0; gradients work best at or after tau_var, and later with strength.
  - Mixing helps for preference rewards and does not help for aligned inverse energies.
- exp17 adaptive k:
  - seed 0 done; seed 1 t2 done (.82);
  - running: seed 1 t9 (resumed after 2 preemptions), seed 2 t2, seed 2 t9 (queued).
- exp33: the GR00T base screen is running on kempner (3131732), moved there after a requeue preemption.
- GPUs: screen (kempner) plus 3 x e17 on requeue = 4.

## Where we are (2026-12-17 15:10)
- **pi0.5 adaptive k (e17, LIBERO-PRO x0.3, tasks 2 and 9), 3 seeds, done.**
  - Adaptive det success: t2 .85 (k0 .83); t9 .78 (k0 .88).
  - The learned k distribution stays near uniform: 42-54% of the mass on k<=3, and k8-9 are often the least chosen.
  - Consistent with pi0.5's null window on LIBERO-PRO: choosing k buys nothing, and on t9 it costs ~.10.
- **GR00T N1.5 prompt swap (exp34 robotics, RoboCasa OpenDrawer, 50 episodes per cell, 4 flow steps).**
  - Opposite-verb prompt for flow steps j < k, by k: k0 .44, k1 .50, k2 .14, k3 .06, k4 0.
  - Vague prompt ("Do the task.") by k: k1 .44, k2 .46, k3 .20, k4 0.
  - GR00T commits to the instruction at flow step 1-2 of 4, i.e. mid-trajectory. pi0.5 commits in the last 2 of 10.
  - A wrong verb early is decisive by step 2. A content-free prompt early costs nothing through step 2.
  - P2 (late commitment) fails on this task. Three more tasks are running (e33-swap, e33-swap-b).
- **SD3.5 t2i (exp32 I4):** both shards pending (requeue and kempner).
- **GPU use:** e33-swap running (kempner); e33-swap-b, e32-sd35-t2i-0 (requeue) and e32-sd35-t2i-1 (kempner)
  pending. 4 GPUs requested.

## Where we are (2026-12-18 09:55)
- **SD3.5-M t2i (exp32 I4) done** (100 DrawBench prompts, aesthetic / PickScore / HPS):
  - best-of-8 is best at k0 and decays monotonically (PickScore .68 at k0 to .03 at k19);
  - single-step guidance is best at k18 for all 3 rewards, and HURTS at k <= 8;
  - a late guidance window (w16) is the best single method;
  - k0 selection + a k16 gradient step beats both components on all 3 rewards;
  - tau_var is k4-6, earlier than DiT's k10-12. R1 holds on all checks.
  - Same picture as DiT t2i: select early, guide late.
- **GR00T N1.5 DSRL (exp35, RoboCasa) works after a fix.**
  - With the pi0.5 bound b = 2.5, the SAC actor saturated (more than half of z at the bound, ~2.2 sigma low-frequency
    noise) and success collapsed to ~0 by 50k. The runs ended at 300k below base (.42 / .32 vs .60 / .68).
  - With b = 1.0 there is no collapse. OpenDrawer stochastic success:
    - k0: .72 / .74 / .88 / .80 / .78 at 50-250k (base .60-.70);
    - k2: .82 / .82 / .80 / .38 / .22 (a late single-seed instability, not saturation);
    - k1 .84 and k3 .82 at 50k (bases .52 / .62).
  - CoffeeSetupMug at 150k (base .34-.40): k2 .52, k0 .38.
  - Running now: the k1 + k3 sweep on both tasks. Prediction: a flat k-curve.
- **pi0.5 LIBERO-PRO L10-swap t1:** neither adaptive (.20) nor k0 (.14-.22) learns. This task gives no signal for
  comparing k.
- GPUs: e35-od-b1 (pending after preemption), e35-od-b1-k13, e35-cm-b1, e35-cm-b1-k13 = 4, all on requeue.

## Where we are (2026-12-18 23:50)
- **GR00T DSRL critic divergence: the TD-target clip is KEPT** (user rule 2026-12-18: modifications only if they
  improve performance).
  - Unmodified recipe: 6 of 8 runs diverged (Q > 0, up to 1e7) at every k, between 115k and 275k env steps. All 6
    ended at or below base (.04-.26 stochastic at 300k).
  - Clip (TD targets to [-1/(1-gamma), 0], all k alike), on matched replicates: Q stayed negative in all 8 runs.
    It beat the unclipped run in 10 of 10 post-divergence comparisons (+.08 to +.68). Before divergence it is within
    replicate noise.
  - Both recipes are reported. Details: exp_35_gr00t_dsrl_2026-12-17.md.
- **The k-curve is flat for GR00T DSRL so far.**
  - OpenDrawer, clipped, 300k deterministic: k0-k3 = .80 / .84 / .82 / .84 (bases .52-.70).
  - CoffeeSetupMug: k0 vs k2 equal over two replicates (.48 / .48). The earlier k2 > k0 was replicate noise.
  - Replicate spread is ~.2 at 50 episodes, so a k effect needs more than that.
- **PickPlaceDrawerToCounter** (hard, base .16): no learning by 150k at k0 / k2 (.06 / .24).
- Running:
  - CoffeeSetupMug k1 / k3 clipped (finals);
  - PickPlaceDrawerToCounter k0 / k2;
  - new TurnOnMicrowave at all 4 k (third task, prediction M1: flat).
  - 4 GPUs, all on requeue.

## Where we are (2026-12-19 07:20)
- **GR00T N1.5 DSRL on RoboCasa, clipped recipe (TD-target clip kept), seed 0, 300k env steps. The k-curve is flat
  on all three tasks that learn.** Deterministic success, k0 / k1 / k2 / k3:

  | Task | k0 | k1 | k2 | k3 | Bases |
  |---|---|---|---|---|---|
  | OpenDrawer | .80 | .84 | .82 | .84 | .52-.70 |
  | CoffeeSetupMug | .52 | .54 | .50 | .42 | .34-.40 |
  | TurnOnMicrowave | .74 | .74 | .76 | .66 | .38-.46 |

  - Every k beats its base: +.08 to +.38.
  - PickPlaceDrawerToCounter (base .16) does not learn at k0 or k2 (.24 / .12).
- **Why the curve is flat:** GR00T's 4-step flow leaves about half of the action variance to the noise injected at
  the last step. The noise does not resolve as (1 - t)^2. DSRL's low-frequency coefficients keep 35-64 % of their
  k0 authority even at k3 (scripts/exp35/diag/authority.py). The agent can steer about equally well from any step.
- **Unmodified DSRL is unstable on GR00T:** 6 of 8 runs had their critic diverge and ended at or below base. The
  TD-target clip fixes this at every k, winning 12 of 12 post-divergence comparisons. Both recipes are reported.
- Running: OpenDrawer seed 1 (all 4 k) and TurnOnMicrowave seed 1 (all 4 k) for seed error bars. 4 GPUs on requeue.

## Where we are (2026-12-19 16:00)
- **GR00T N1.5 DSRL on RoboCasa, clipped recipe, deterministic success at 300k.** The seed-1 replicates confirm the
  flat k-curve.

  | Task | Seed | k0 | k1 | k2 | k3 |
  |---|---|---|---|---|---|
  | OpenDrawer | 0 | .80 | .84 | .82 | .84 |
  | OpenDrawer | 1 | .84 | .76 | .82 | .88 |
  | TurnOnMicrowave | 0 | .74 | .74 | .76 | .66 |
  | TurnOnMicrowave | 1 | .74 | .68 | .78 | .60 |
  | CoffeeSetupMug | 0 | .52 | .54 | .50 | .42 |
  | CoffeeSetupMug | 1 | .48 | pending | pending | .42 |

  - Solid: k0, k1 and k2 are interchangeable on every task (spread <= .10 within a seed); every k beats base.
  - Weak, task-dependent: k3 is lowest on TurnOnMicrowave (both seeds) and on CoffeeSetupMug (both seeds), but
    highest on OpenDrawer (both seeds). It is never more than .14 below k0.
  - Predictions: S1, S2, S3, S5 hold; S4 fails narrowly (TurnOnMicrowave seed-1 spread .18 > .15).
- Running (4 GPUs, requeue):
  - CoffeeSetupMug seed 1 k1/k2;
  - TurnOffStove seed 0, all 4 k (4th task; learning slowly, at base by 150k);
  - OpenCabinet seed 0, k0/k3 (5th task, just submitted).

## Where we are (2026-12-20 02:55)
- **Fixed-k DSRL (GR00T N1.5, RoboCasa, clipped recipe, deterministic success at 300k): flat in k on all 4 learning
  tasks.**

  | Task | Seed | k0 | k1 | k2 | k3 |
  |---|---|---|---|---|---|
  | OpenDrawer | 0 | .80 | .84 | .82 | .84 |
  | OpenDrawer | 1 | .84 | .76 | .82 | .88 |
  | TurnOnMicrowave | 0 | .74 | .74 | .76 | .66 |
  | TurnOnMicrowave | 1 | .74 | .68 | .78 | .60 |
  | CoffeeSetupMug | 0 | .52 | .54 | .50 | .42 |
  | CoffeeSetupMug | 1 | .48 | .50 | .40 | .42 |
  | OpenCabinet | 0 | .74 | .72 | .72 | .72 |

  - Base: OpenCabinet .38 pooled.
  - TurnOffStove (base .32, all k .34-.36) and PickPlaceDrawerToCounter do not learn. They say nothing about k.
  - A k3 penalty shows only on TurnOnMicrowave and CoffeeSetupMug, at most about .14. TurnOnMicrowave seed 2 (k0 vs
    k3) is running to test it (prediction S7).
- **Value-guided selection** (rerank N z with the run's own critic, no actor) beats base at every k.
  - The gain is flat in k (OpenDrawer, CoffeeSetupMug) or declines late (TurnOnMicrowave two-seed .64 / .64 / .51 / .56).
  - N=32 is no better than N=8.
  - Actor + rerank does not beat the actor alone, so it was dropped.
  - OpenCabinet (sel4): k0 .50, k2 .50 vs base .38; k1 and k3 running.
- **Adaptive k (hybrid SAC over k and w)** matches fixed-k success so far:
  - OpenDrawer 200k: .78;
  - TurnOnMicrowave 250k: .72 (fixed mean .725).
  - Its pi(k) wanders without a stable preference. On TurnOnMicrowave it avoids k2, not k3. This is consistent with
    the flat fixed-k curve: the critic has no k to prefer.
- Infrastructure: EGL render aborts kill jobs on random nodes. Jobs now self-requeue (at most 3 times) and resume.
- Next: finish A3 (adaptive to 300k), S7 and V4. Then decide between the variance-profile prescription and the
  SmolVLA / LIBERO-Plus setup, each with a written prediction first.

## Where we are (2026-12-20 07:50)
- **GR00T N1.5 / RoboCasa (exp35) is complete.** Every steering method is flat in the flow step k on all 4 learning
  tasks:
  - Fixed-k DSRL.
  - Value-guided selection: the critic reranks N noises. It beats base and is below DSRL.
  - Adaptive k (hybrid SAC): within ±.08 of fixed k on all 4 tasks; its pi(k) has no stable preference.
  - One replicated exception: k3 (the last step) is .08-.14 below k0 on TurnOnMicrowave over 3 seeds. It is task
    dependent (CoffeeSetupMug -.06 / -.10; OpenDrawer +.04).
  - Mechanism: the noise keeps the same authority over the action chunk at k0-k3 (authority diagnostic), so the k-curve
    is flat.
- **LIBERO-Plus (exp36), new benchmark:**
  - Setup: clone + 9 GB assets; env adapter adsrl_pi0/env_plus.py. Two fixes were needed:
    - set_init_state erased the robot-init perturbation;
    - the BDDL prompt differs from LIBERO's file-name prompt.
  - pi0.5 is far more robust than pi0's leaderboard numbers: one-trial success is above .50 on both camera and robot
    cells in all 4 suites. P1 failed.
  - Success falls with difficulty level, and level 5 is about .3. Over 50 init states, though, individual level-5
    variants are mostly all-or-nothing: 2 of 15 are in [.10, .50] (P2 failed).
- Running (4 GPUs, requeue): pi0.5 DSRL on obj_r324 (libero_object robot-init, base .14) at k0, k3, k6 and k9,
  seed 0, exp17 recipe. Prediction P3: k0 at least as good as any k, k9 worst.
  - goal_c296 (libero_goal camera, base .16) follows when GPUs free.
- Infrastructure: EGL render aborts on random nodes. Jobs now self-requeue (at most 3 times) and resume; deterministic
  failures stop at once.

## Where we are (2026-12-20 15:00)
- **LIBERO-Plus (exp36): pi0.5 DSRL under real distribution shift reproduces the LIBERO k-curve on both tasks** (seed
  0, exp17 recipe, 400k env steps; deterministic success over 50 init states):

  | Task (shift, base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | obj_r324 (robot init, .14) | .90 | .96 | .94 | .44 |
  | goal_c296 (camera, .16) | 1.00 | .98 | 1.00 | .34 |

  - Prediction P3 holds on both: k0 beats base by +.76 / +.84; no later k beats k0 by more than .10; k9 is lowest.
  - Solid: the last step (k9) fails under shift, as on LIBERO / LIBERO-PRO. k0-k6 are interchangeable at 400k (k6
    learns more slowly on goal_c296).
  - GR00T N1.5 (exp35) instead is flat through its last step. Its noise keeps authority at k3.
- Running (4 x 1 GPU, kempner, since kempner_requeue has 461 pending): pi0.5 critical windows (agenda item 6) on the
  two LIBERO-Plus tasks and their unperturbed twins. Prediction W1: the window does not move under the shift, and
  the open fraction at k9 is at most .2.
- Next: SmolVLA setup (agenda item 3, second new VLA). It is a CPU install job first, with a written prediction before
  any GPU run.

## Where we are (2026-12-20 20:40)
- **pi0.5 under LIBERO-Plus shift (exp36), item-6 points.**
  - The critical window (action midpoint) is earlier under shift: 7.1 vs 8.4 (camera), 7.6 vs 8.5 (robot init).
  - The Gaussian null moves with it, because the shifted policy's action spread grows 3-16x.
  - O_action at k9 is .16 / .32 under shift; DSRL at k9 fails on both tasks (.34 / .44 vs k0 .90-1.00).
- **Value-guided selection on pi0.5** (critic rerank of 8 base noises; 50 init states):

  | Task (base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | goal_c296 (.16) | .32 | .38 | .22 | .20 |
  | obj_r324 (.14) | .26 | .32 | .28 | .24 |

  - It beats base by .10-.22 at its best step (k3) and is far below DSRL.
  - Its k-curve is shallower than DSRL's.
- **SmolVLA (second new VLA) is set up and validated:**
  - Steered sampler parity is exact.
  - Plain twins .82 / .88.
  - It is far less robust than pi0.5: mean .07 vs .355 on the 15 level-5 variants.
- **SmolVLA resolves its actions ~3 flow steps earlier than pi0.5** on the same states: midpoint 4.1-4.3 vs 7.1-7.6.
  O_action(6) is .28 vs .71-.76.
- **Prediction P4** (SmolVLA DSRL, goal_c59, base .32): k0 at least base + .20; k9 at most base + .10; k6 at least
  .15 below k0. That would be a k6 deficit that pi0.5 does not show, a cross-model test of "steer before the
  window".
- Running (4 GPUs, kempner): SmolVLA DSRL goal_c59 k0 / k3 / k6 / k9, 400k env steps (~6.5 h). obj_r412 (robot
  init, base .20) follows.
- Fixed: adsrl_pi0.setup_env defaulted the JAX compilation cache to a collaborator's directory. It now uses our own
  scratch.

## Where we are (2026-12-21 06:50)
- **SmolVLA DSRL on LIBERO-Plus (exp36, P4 HOLDS).** Pooled 350k + 400k success, 200 episodes per cell:

  | Task (base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | goal_c59, camera (.32) | .615 | .785 | .585 | .41 |
  | obj_r412, robot init (.20) | .945 | .895 | .74 | .15 |

  - Early steps (k0, k3) work.
  - k6 is slower everywhere and on obj it stays .2 below k0.
  - k9 stays at base on both tasks.
  - pi0.5 on the same benchmark: k0 ~ k3 ~ k6 >> k9.
  - The difference matches the two models' windows: SmolVLA's action midpoint is 4.1-4.3, pi0.5's 7.1-7.6.
  - Steering at a step after the model's window fails on both VLAs. Steering inside the window is slower on SmolVLA.
  - Critics stayed stable (unmodified recipe, no TD clip needed).
- **Value-guided selection on SmolVLA (V36s, partial).**
  - goal: .42 / .50 / .32 / .22 at k0 / k3 / k6 / k9 (base .32). It helps early, only, as predicted; k9 is .10 below
    base, within noise.
  - obj: .16 at k0 and .18 at k6 (base .20), no gain.
  - Distance from base of the selected chunk follows the window: .23 / .21 / .11 / .03.
- **Running:**
  - exp34 on SmolVLA (agenda item 4, VLA determinism: prompt vs noise variance, noise resolution by flow step,
    vague vs instructed rollouts; no swaps). Interim: prompt share .48 (pi0.5 .83); noise resolved (rho .5) at
    k ~6 of 10 on the executed chunk (pi0.5 k ~8.5).
  - obj k3 / k9 selection.

## Where we are (2026-12-21 11:45)
- **Agenda item 5, image DSRL (exp37), negative.**
  - Setup: an amortized CNN noise policy at step k on DiT-XL/2, PickScore reward, trained on 900 classes and tested on
    100 held-out classes.
  - Results (PickScore vs plain re-noising):
    - REINFORCE: never better (k0 -.53 ... k16 -.01).
    - Reward gradient at lr 3e-4: destroys images at k <= 8 (class prob -.67).
    - Reward gradient at lr 3e-5: +.08 at k16 only (6 se), negative earlier.
  - Per-sample selection (+1.14 at k0) and per-sample optimization (+2.39 at k16) remain far stronger.
  - Details: exp_37_image_dsrl_actor_2026-12-21.md.
- **Running (4 GPUs, kempner): cell I6, unconditional pixel ADM (DPS's ImageNet prior)** on the inverse suite and t2i,
  matched to adm / DiT. Predictions PX1-PX4: noise authority larger and later without class conditioning; the
  inverse-problem window unchanged.
- **Robotics track:** SmolVLA (P4, V36s, exp34) is complete. R3 (pi0.5 on RoboCasa365) still needs setup, so the
  images track uses all 4 GPUs until a robotics cell is ready.

## Where we are (2026-12-21 21:10)
- **Cell I6 complete: unconditional pixel ADM (`admu`) on both suites.** Details in exp_32 (20:13, 21:05).
  - **Inverse problems:** the class label changes nothing.
    - admu's best guidance step equals adm's in 9 of 9 (task, strength) cells, and peak PSNR agrees within 0.1 dB.
    - tau_var = 2 for both.
    - PX4 holds: the measurement pins the window.
  - **t2i** (prompt only through the reward):
    - PX2's late-authority clause holds narrowly: bon-8 at k8 keeps 54 % of the k0 gain.
    - Against latent DiT, admu resolves its variance EARLIER (tau_var 8 vs 10) and keeps less late selection
      authority (54 % vs 88 %). So "no class conditioning, more late noise authority" is not supported; pixel vs
      latent is a confound.
    - Strong early gradient guidance (lam .45, k0) works on admu and hurts DiT.
- **R3 robotics, exp38: pi0.5 on RoboCasa365 is set up and training.**
  - Base screen: mean .423 (leaderboard 39.6). Six tasks are in the 10-50 % band; two of them are shared with GR00T.
  - The DSRL port is the same trainer and agent as GR00T exp35. The agent now runs on CUDA torch (7x faster than CPU).
  - Runs: exp35's final b1q recipe at time-matched k0 / k3 / k5 / k8 (pi0.5 has 10 flow steps, GR00T 4).
    - CoffeeSetupMug (matched to GR00T's 2-seed curve). P1: DSRL helps at >= 3 of 4 k, and the k spread <= .15.
    - TurnOffStove (where GR00T DSRL did not learn). P2: pi0.5 does not learn there either.
  - Base evals: .22 / .24 on both tasks.
  - 4 GPUs on kempner_requeue, two runs per GPU, ~15-20 h per run. Preemptions are frequent; runs resume from
    their checkpoints.
- **Next:**
  - Read the 50k evals of exp38 (~3-4 h in).
  - Optional adm t2i (separates class conditioning from pixel space) when a GPU is free.

## Where we are (2026-12-22 07:35)
- **exp38, pi0.5 DSRL on RoboCasa365: a sharp timing window on CoffeeSetupMug.** Details in exp_38 (02:50 .. 07:31).

  | CoffeeSetupMug (base .20-.28) | k0 | k3 | k5 | k8 |
  |---|---|---|---|---|
  | 200k stoch | .56 | .46 | .16 | .22 |
  | 300k final, stoch / det | .44 / .52 | .44 / .32 | .16 / pending | pending |

  - k0 and k3 gain +.20-.30 (more than GR00T's +.06-.12); k5 and k8 never clear base.
  - P1 (≥ 3 of 4 k gain, spread ≤ .15) will fail: the gain is confined to t ≥ .7.
  - **TurnOffStove:** no learning at k0 / k3 (det .24 / .24 vs base .22 / .24); P2 holds so far.
- **Why: the RoboCasa pi0.5 checkpoint commits its actions early** (`scripts/exp38/control_authority.py`, 30 states).
  - Lowfreq-z exec authority O(k) = 1 / .66 / .33 / .04 at k0 / 3 / 5 / 8. P5 partly holds: O(3) ≥ .5 yes; O(5) ≤ .3
    narrowly no (.33).
  - With full noise (the LIBERO measure), whole-chunk O(6) = .14 vs .71-.76 for pi0.5 on LIBERO. The midpoint is
    k ≈ 3 vs 8.4. P7 holds. Caveat: chunk lengths differ (50 vs 10 steps); exec O(6) = .28.
  - Post hoc, one threshold fits RoboCasa pi0.5, LIBERO pi0.5 and SmolVLA: DSRL learns where the exec open fraction is
    ≳ .5. Not yet tested by an a-priori k.
- **Running:**
  - Seed-1 replication of the k3 / k5 boundary (P6; e38-cm-k35s1, ~10 h).
  - The CoffeeSetupMug k5 / k8 finals.
  - TurnOffStove k5 / k8 (preempted, pending).
  - Steering at 3 GPUs plus 1 pending.
- **Next:**
  - Judge P1 / P2 when the finals land.
  - Design an a-priori threshold test: pick k at the predicted O = .5 crossing on a task or model not yet seen, before
    training.
  - Optional adm t2i.

## Where we are (2026-12-22 21:15)

pi0.5 RoboCasa (exp38; DSRL at flow step k, seed 0 unless noted, 300k finals, gain vs pooled unsteered base):

| task | k0 | k3 | k4 | k5 | k6 | k8 |
|---|---|---|---|---|---|---|
| CoffeeSetupMug | +.27 | +.17 (s1 +.07) | – | +.01 (s1 0) | – | −.00 |
| PickPlaceToasterToCounter | +.45 | – | +.38 | (P12) | +.05 | – |
| OpenStandMixerHead | +.30 | (P9) | +.21 | (P12) | – | – |
| TurnOffStove | none at any k | | | | | |

- **Window:** control authority (exec O lowfreq) falls with k much earlier than on LIBERO (midpoint k ≈ 2.6–4.0
  against 8.4).
- **P8 FALSIFIED:** the O ≈ .5 threshold read off CoffeeSetupMug fails; mixer k4 (O .39) keeps 70% of k0's gain.
  - Gains collapse between O ≈ .39 and O ≈ .33: a post-hoc O* ≈ .35.
  - P12 tests it out of sample: toaster k5 (O .44) should gain, mixer k5 (O .24) should not.
- **P11** tests whether late k is only slower: CoffeeSetupMug k5 / k8 trained to 600k.
- **P10:** TurnOnElectricKettle k0 / k5 (O .39) adds a fifth task.
- **P2 held:** TurnOffStove does not learn on pi0.5, as on GR00T, so that failure belongs to the task.
- **P6 held weakly:** seed 1 reproduces the CoffeeSetupMug k3 > k5 ordering with smaller gains.

## Where we are (2026-12-23 06:20)

Paper context: the ICML 2027 draft "Intervention Timing in Diffusion and Flow Models" (plan:
PAPER-UPGRADE-PLAN-2026-12-23.md). Our robotics part uses pi0.5 on RoboCasa365 (10 flow steps, 50-step chunks, 5
executed). Two method families are compared on the same model, tasks and scenes:
- DSRL: an SAC agent picks the noise injected at flow step k.
- Gradient guidance: OmniGuide-style, at chosen flow steps, gradient backpropagated through the network. Training-free.

**Gradient guidance (Q5).** Reach energy = an attractor from the end effector to the object to pick. 50 paired
scenes, one guidance step at k with lambda 2560, or every step with lambda 256. Columns: base success, then the change
vs base; disp = change of the executed actions at k0 and k9.

| task (base) | k0 | k3 | k5 / k6 | k9 | all steps | disp k0 / k9 |
|---|---|---|---|---|---|---|
| PickPlaceToasterToCounter (.48) | −.02 | +.18 | k6 +.02 | **+.24 (p .017)** | +.18 | .0014 / .053 |
| CoffeeSetupMug (.28) | 0 | – | k5 0 | **−.20 (p .006)** | −.08 | .0013 / .032 |
| PickPlaceCounterToStove (.72) | 0 | – | (running) | 0 | −.02 | .0023 / .066 |

- **One guidance step at the first flow step has no leverage** on any task (disp ≈ .001–.002; ≤ 6 discordant
  scenes).
  - With backprop, the gradient itself is ≈ 0 at k0: pi0.5's clean estimate does not depend on x_T.
- **The last step has the most leverage. Its sign follows the energy's alignment with the task:** toaster +.24,
  coffee −.20, stove 0 (but 27 % faster to lift).
- **Opposite timing to DSRL on the same model and task**: toaster DSRL is best at k0 (+.45) and gone by k6.
  - The gate shows why. The same clipped push on x_t moves the executed action 5× more at k9 than at k0: the
    remaining flow absorbs early pushes.
  - DSRL's noise channel loses authority by k ≈ 5. The noise channel controls the start of the flow, the state
    channel its end.

**Explanatory factors (inference-only probes, toaster, 30 states).** Window = the t (noise level) where control
authority falls to half.

| factor | variants | window t(O = .5), executed | verdict |
|---|---|---|---|
| noise schedule | K = 5 / 10 / 20 flow steps | .49 / .55 / .56 | F1 HOLDS: fixed noise level, not fixed step (in steps: 2.5 / 4.5 / 8.8) |
| conditioning | task prompt / empty prompt | toaster .55 / .52 (.3 step later); mixer .64 / .72 (.8 step earlier) | window moves < 1 step, direction task-dependent; spread does not grow (0.67× / 1.03×; F2's spread part FALSIFIED) |

- Mixer F1: .57 / .64 / .70 for K = 5 / 10 / 20 (borderline: K20 − K5 = .13; drift later with more steps on both tasks).
- Place energy on the stove: k9 −.22 (p .019), k0 −.08 (n.s.).

**DSRL (running, all on kempner now):**
- P10 / P13: kettle k0 / k3 / k5 / k6.
  - At ~150k, k0 is the worst (.10 vs pooled base .225). If it holds, this is the first pi0.5 task where k0 is not
    the best.
- P11: CoffeeSetupMug k5 / k8 to 600k.
- P12: toaster k5 / mixer k5, the out-of-sample threshold test.
- P14: adaptive k on toaster / mixer.
- P15: toaster seed 1.

**Next:**
- Stove k5 guidance; place-energy guidance (toaster, stove); identity-Jacobian toaster.
- Mixer F1 / F2.
- Uniform O(k) protocol across VLAs (P-C).
- The vla_window.tex paper snippet.

## Where we are (2026-12-23 21:00)

**Project:** the ICML 2027 paper "Intervention Timing in Diffusion and Flow Models". The question: at which denoising
step does steering act? Steering comes in two families:
- **noise-space RL (DSRL):** a SAC policy picks the noise that is injected at flow step k;
- **gradient guidance:** an energy gradient is added to x_t, with backprop through the network.

Model: pi0.5 (RoboCasa365 checkpoint, 10 flow steps; k0 = pure noise, k9 = the last step). Also SmolVLA and GR00T
(LIBERO / RoboCasa) and image models (DiT, SD3.5, ADM).

**Settled since 06:20:**

| Question | Result |
|---|---|
| Guidance timing, toaster (n = 150 scenes, base .34) | Single last step k9 .65 ≈ all-step guidance .63 (p .56); k9 > k6 (p .004) > k3 > k0 (null). Late steps carry the guidance effect. |
| Dose (total λ ×½ / ×1 / ×2) | k9 .56 / .62 / .53, all .54 / .61 / .62. All-step is more dose-robust, but it moves the executed action less (.069 vs ≈ .08): it spends budget on early steps that have no leverage. |
| Images: same question, existing benchmark data | Text-to-image (reward guidance): late window k16–19 beats all-step (DiT PickScore +2.17 vs +1.64; SD3.5 +2.18 vs +1.48) with 4–8× less latent displacement. Inverse problems (sr4 / deblur, ADM): more than one step is needed (all-step +10–11 dB vs +7–8 dB for the best single step). **Corrected 21:55 by G8:** a middle window of steps 4–11 matches all-step (+11.3–11.5 dB). |
| Rule so far (**updated 21:55**) | Reward or preference guidance needs only the late steps. Measurement guidance (sr4 / deblur) needs the early-to-middle steps (4–11 of 20), not every step. The window sits where the frequencies the energy measures are being decided. |
| Uniform authority O(k) across VLAs (same protocol) | Half-authority step: pi0.5 LIBERO 6.5–8.1, pi0.5 RoboCasa 2.6–4.0, SmolVLA 4.4–4.8. GR00T O(k3) = .24–.53. |
| U1: does O predict where DSRL works? | Spearman .80 over 21 (model, task, k) points. No single threshold separates them: SmolVLA and GR00T learn at O ≈ .25, while pi0.5 needs ≳ .45. |
| Mode commitment (states with two real alternatives) | The choice between modes is made at k ≈ 3.4 on 4 of 5 tasks: before or with the variance, never after (except the stove). The ≥ .5-step lead holds on only 2 of 5. |
| Kettle seed 1 | DSRL k0 .40 vs k3 .26. Seed 0's k0 failure was the seed; DSRL timing on the kettle is not an exception. |
| DSRL k5 threshold tests (P12) | Toaster .56, mixer .76: near base; both missed but not falsified. |

**Running:**

| Job | What |
|---|---|
| G8 | Image window rerun: DiT t2i windows, then ADM half-schedule windows |
| G9 (pending) | Best-of-8 noise selection at k0 / 3 / 6 / 9 on the toaster, same energy, same scenes as the guidance runs. Completes the method-family triad: selection, DSRL and guidance on one task. |
| P14 | Adaptive k |
| P11 | CoffeeSetupMug k5 / k8 |
| P15 | Toaster seed 1 |

**Next:**
- Paper text: G6 / G7, uniform authority, the image rule.
- Continuations for P14 / P11 when they hit their walltime (~02:00–03:00).

## Where we are (2026-12-24 07:40)

**Project:** the ICML 2027 paper "Intervention Timing in Diffusion and Flow Models". The question is at which
denoising or flow step to steer. Methods:
- DSRL: RL picks the injected noise;
- best-of-N selection;
- gradient guidance: an energy gradient on x_t, with backprop through the network.

Robots: pi0.5 on RoboCasa, 10 flow steps, k0 = noise. Images: DiT, SD3.5, ADM.

**Settled overnight (robots):**

| Question | Result |
|---|---|
| Same task (toaster) and energy, three method families | DSRL on the task reward is best at k0. Gradient guidance is best at k9. Best-of-8 selection on the proxy energy **hurts** at k0 / k3 (.11 / .17 vs .34; random-pick control .36 = base) and is neutral late. Selection hacks the proxy: the arm reaches the target without grasping. |
| Why the gradient is best late (toaster, aligned energy) | Leverage only. Over 15 conditions (k0–k9, windows, all-step, three doses), success is one inverted-U function of the executed-action displacement (R² .93). k0 with λ × 39 matches k9 at the same displacement (.54 vs .56). |
| Misaligned energy (coffee, stove place) | **Updated 09:05 with n = 100:** at similar displacement, an early push does less than half the damage of a late one (coffee −.09 at k0 vs −.21 at k9, p .01; stove −.07 at k0 vs −.18 at k9 / −.28 at k5). The remaining flow absorbs much of the conflicting part of an early push; a last-step push is executed raw. Not "harmless", and not monotone in k. |
| Rule | Trusted energy: guide late (most effect per unit strength). Proxy or untrusted energy: guide early, or not at all. |
| Adaptive-k DSRL (P14, final) | Mixer .91 (≈ fixed k0 .92), 77 % of choices at k ≤ 4. Toaster .79 (fixed k0 .87–.93); 38 % of choices at k ≥ 7, where the noise has no authority (an abstain option). |
| Second seeds | Kettle k0 .40 vs k3 .26 (the earlier k0 failure was the seed). Toaster seed 1: k0 +.39, k6 +.12–.22. |

**Settled overnight (images, "is every-step guidance necessary?"):**

| Objective | Result |
|---|---|
| Reward (PickScore / aesthetic) | No. A late window beats all-step on DiT and SD3.5 (SD3.5 at .45: +2.81 vs +1.47). The window widens with strength; pixel ADM needs the last 12 of 20 steps, latent models the last 4–8. |
| Inverse problems (sr / deblur) | No. The early-to-middle steps (4–11) match all-step on ADM and DiT. The late half gives 28–46 %. The window does not track the measurement's frequency (G10 falsified that). |
| Conditioning | Class-conditional vs unconditional ADM: the inverse window is identical; the reward window shifts slightly. Pixel vs latent matters more. |

**Paper snippets:** report/paper/snippets/vla_window.tex and image_window.tex.

**Running:** P11 (CoffeeSetupMug DSRL k5 / k8 to 600k).

## Where we are (2026-12-24 23:00)

**Project:** the ICML 2027 paper "Intervention Timing in Diffusion and Flow Models" (at which denoising / flow step to
steer). Our parts: robot policies (VLAs) and images. Robotics experiments are now complete; no steering jobs are running.

**Settled today:**

| Question | Result |
|---|---|
| Past the DSRL window, is learning slower or capped? (P11: pi0.5 RoboCasa, CoffeeSetupMug, 600k env steps = 2× budget) | Slower while authority remains. k5 (noise authority O .33; no gain at 300k) reaches .33 over three 600k evals (n = 150; unsteered .21), ~40 % of k0's 300k gain; the pre-registered final pair is .36 (prediction ≥ .35 holds on the line). k8 (O .04) stays at base (.19). One task, one seed. |
| How late can noise-space steering start, per robot model? (tau_noise = step fraction where DSRL keeps half its k0 gain) | pi0.5 RoboCasa .46 (.34–.48), SmolVLA LIBERO-Plus .74, pi0.5 LIBERO-Plus .82, GR00T > .75. Not a modality constant; training-free authority O(k) orders it (Spearman .80, 21 points). |
| Is image DSRL's mid-chain subject preservation just re-noising? | No. Re-noising alone keeps warmth at base (.24–.26) and class at 64–68 % at every step (n = 64); DSRL destroys the class at t ≤ 4 (learned noise) and gains real warmth at t12 (.66 vs .24). A shared noise policy with a realistic reward (PickScore, held-out classes) never beats re-noising (exp37). |

**Paper snippets (report/paper/snippets/):** vla_window.tex (+ P11 sentence, figure 23), vla_setups.tex (appendix
table + TD-clip report), image_window.tex (every-step guidance), variance_summary_robot.tex (per-VLA rows for Fig.
variance_summary c), images_dsrl_control.tex (re-noise control + amortized-actor limitation).

**Open for the user:** merging the snippets into the draft; keep or drop the old pi0 robot row; the §6.1 SD3.5 strip
labels (bottom row is noise optimization, not DSRL); the A4 reconciliation (pi0 OmniGuide peak at t = 7 vs our k9);
logged PENDING choices in the exp notes.

## Where we are (2026-12-25 04:45)

**Scope, firm (user 2026-12-25):** robotics and images only. No biology — no DNA, no proteins, no human motion,
and we do not edit those sections. Matthias's figures (`Figures/matthias_figures/`) are absent from our tree, so
the draft does not compile here; that is his to supply.

**Settled since 12-24.**
- **A7** (`snippets/variance_share_robot.tex`): noise share of action variance with the scene fixed and only the
  named object varying — pi0.5 .17, SmolVLA .53; vague-prompt noise widening 1.44x vs 1.04x. Image cross-check:
  DiT .69-.76 (CFG 1) falling to .22-.29 (CFG 4), ADM .71-.74. Corrects an exp34 reading that attributed
  SmolVLA's within-prompt half to the image and state, which were held fixed.
- **A10** (`snippets/image_stepcount.tex`), new experiment, **both clauses hold**: the image steering window is a
  chain FRACTION, not a step index. Re-ran DiT+PickScore and ADM+sr4 at K = 10 and 50 against K = 20. Best-of-8
  half-gain .611/.675/.727 (DiT) and .302/.284/.357 (ADM); best guidance step .80/.90/.90 and .40/.40/.50. A fixed
  absolute step would put the K=50 half-gain at .27 and .11. The whole guidance curve is fraction-invariant, not
  just its peak. Limit: the timing transfers, the GAIN does not (ADM bon8 at k0 is +1.04 at K=10 vs +1.58 at K=20).
  This closes the most obvious reviewer attack on the paper's t/T framing.

**Running.**
- **P17**, the replication of P11 on a second task and a second seed at the 600k budget: e38-p17toa2 (toaster k6
  seed 0, base .420) and e38-p17cof (coffee k5 seed 1, base .200). Both ~32-35k env steps/h, so ~17-19 h to 600k;
  coffee may need one continuation. Thresholds: toaster >= .60 (<= .50 falsifies), coffee >= .30 (<= .25 falsifies).
- Scheduler note: the first P17 job lost its toaster run to an EGL offscreen-framebuffer crash and then ran 3x slow
  on holygpu8a19101 (update_s 1024 vs 318). Split into two 1-GPU jobs and moved off that node; both now at full speed.

**Open for the user.**
- Merging all snippets into the draft: vla_window, vla_setups, variance_summary_robot, variance_share_robot,
  images_dsrl_control, image_methods_timing, image_stepcount.
- Main text vs appendix for image_methods_timing and image_stepcount.
- Keep or drop the old pi0 robot row in Fig. variance_summary(c); SD3.5 strip labels in 6.1 (bottom row is noise
  optimization, not DSRL); the draft's 1.3 % / 6.6 % noise shares (conditioning set unrecorded here); A4, the pi0
  OmniGuide peak at t = 7 vs our k9 (needs the figure-17 source).
- Matthias's three figure files.

**Next candidate, not started:** dimensionality (ADM 64 px vs 256 px, same family and schedule) — the other axis
the user named alongside conditioning, schedule, task and modality.

## Where we are (2026-12-25 09:00)

Scope is firm: **robotics (pi0.5, SmolVLA, GR00T) and images (DiT, SD3.5, ADM) only**. No DNA, no proteins, no
human motion, and no editing of those sections of the draft (user, 12-25). Human motion is in any case already
complete in the draft.

### Settled since the last entry

**A10 — steering time is a chain fraction, not a step index (images).** DiT+PickScore and ADM+sr4 re-run at
K = 10 and 50 against K = 20, with the k grid at matched chain fractions. Best-of-8 half-gain at .61 / .68 / .73
(DiT) and .30 / .28 / .36 (ADM); best single guidance step at .80 / .90 / .90 and .40 / .40 / .50. A fixed step
index would put the K = 50 half-gain at .27 and .11. Excluded by far more than the sampling error.
*Qualified 12-25:* item-bootstrap intervals are now attached, and on DiT the half-gain drifts slightly LATER with
K (+.06 per 2.5x), at the edge of resolution. The snippet says "nearly invariant, with a small drift".
Limit that stands: the timing transfers, the gain magnitude does not (ADM bon8 at k0 +1.04 at K=10 vs +1.58 at 20).

**A11 — guidance timing is also invariant to state DIMENSION; selection timing is not resolved.** SD3.5-M at
512 / 768 / 1024 px (65k / 147k / 262k latent dims), one checkpoint, one schedule, one reward.
- Guidance: best step 18 of 20 at all three, whole curve unchanged. Settled.
- Selection magnitude: .68 / .87 / .81 at t = 0, i.e. flat in dimension. The predicted decline is simply absent.
- Selection timing: points .431 / .363 / .273, ordered by dimension, but the 1024 bootstrap interval is
  [.181, .452] -- wider than the +-.10 bar the prediction set, and it contains the 512 value. **The prediction was
  underpowered, not falsified.** A11b (n = 200 per cell, all three cells on a matched grid) is running to settle it.

**Two contradictions found inside the draft, both in our sections.**
1. l.510, Best-of-N with the OmniGuide attractor on LIBERO-Object: "harder to hack than the jerk proxy", no
   collapse at t = 0. Our G9 (12-24) on the RoboCasa toaster, same energy family: best-of-8 at k0 takes success
   from .34 to **.11**, k3 to .17, neutral at k6 / k9; random pick among the same 8 candidates sits at base (.36),
   so it is the energy-based choice. Reconciled by ALIGNMENT, not by the energy's form: where reaching is the
   binding failure the proxy and the task agree; where the grasp is, they do not. Snippet
   `selection_proxy_timing.tex`. Prescription: not "select early" but "select early only with an energy you would
   be willing to optimize".
2. l.766, "We observe the same pattern for pi0 and on LIBERO-Pro" (learned Adaptive-t mass concentrated early).
   Our exp17 (12-16/17, six completed runs): mass on k <= 3 is 40 / 45 / 54 / 43 / 50 / 42 % against the 40 % a
   uniform policy gives, and adaptive never beats k0 (t2 .85 vs .83, t9 .78 vs .88). Snippet
   `vla_adaptive_liberopro.tex`. Prescription: a learned timing preference appears only where a fixed-step sweep
   already shows one, so **adaptive timing is a diagnostic for a window, not a way to find one**.

**Draft hygiene.** The .tex refers to 7 figures it does not contain (no label, no includegraphics): 6 in our
sections, 1 in the protein/gait appendix. Our snippets' one dangling cross-reference is fixed, and a new table of
the 12 LIBERO-Plus per-step gain ratios is added. This tree also lacks `icml2027.sty`, `references.bib` and 14 of
15 figure files -- it is a partial copy, so "does not compile here" is about the copy, not the paper.

### Running (5 of 6 allowed steering jobs, 5 GPUs)
- `e38-p17toa2` 5085191, toaster k6 seed 0: base .420; evals .020 (50k), .220 (104k) of 600k. ~32k steps/h.
- `e38-p17cof` 5079152, coffee k5 seed 1: base .200; evals .000, .000, .140 (150k) of 600k. The two zeros were
  real (p ~ 2e-10 under the base rate) but the run is recovering; P17(b) is read at 600k, not before.
- `e32-a11b-512 / -768 / -1024` 5129801 / 5129807 / 5129812: A11 at n = 200.

### Weak or open
- A11(a): unresolved until A11b.
- The mechanism for A11(a) (reward variance resolving earlier at higher resolution) fits 1024 and is contradicted
  at 768. Not written into the paper.
- P17 (does "slower, not capped" replicate on a second task and a second seed) is 20-25 % through.
- For the user: merging 9 snippets; the 7 missing figures; Matthias's 3 figure files; the draft's 1.3 % / 6.6 %
  noise shares; the pi0 OmniGuide peak at t = 7 vs our k9.

## Where we are (2026-12-25 15:30)

Two corrections and one relaunch; both corrections make the paper better off than the belief they replace.

**1. The P17 robot replication was launched with the wrong recipe, and I caught it from the data.** The two runs
started last night carry `b1q` in their directory names but their saved configs say `q_bound 0`,
`action_magnitude 2.5` -- the trainer defaults, not the recipe the runs they replicate used. So neither half
tests what it was meant to, and the 12:35 reading ("real but unreliable across seeds") is withdrawn.
- The coffee run's 0 % was **not a seed failure**: its critic left the feasible value range between 146k and 196k
  environment steps (mean Q from -43 to +3.9e3, loss to 1e17) and never returned. The correctly configured
  seed-1 run already exists at 300k and is fine (.20 / .22 against seed 0's .16 / .28).
- The accident produced the control the rules ask for. These two runs ARE the unmodified recipe, so:
  toaster k6 .64 unclipped vs .42 / .60 clipped; coffee k5 .00 unclipped vs .16 / .20 clipped. **The critic clip
  is a stability fix, not a gain** -- it does not beat the unmodified recipe where that recipe is stable, and it
  is the difference between a usable run and a diverged one where it is not. Now in `vla_setups.tex`.
- An audit of all 60 run directories across the two robot experiments found exactly these two mismatches. No
  published number is affected; both runs post-date every table.
- Relaunched as **P19** with the correct flags and a prediction written first: toaster k6 at 600k holds if it
  reaches >= .60 (falsified at <= .50) -- the direct test of "past the authority edge, steering is slower rather
  than capped"; coffee k5 seed 1 holds if it lands within .12 of seed 0. Both verified at start to have
  `q_bound 1, magnitude 1`. The unclipped pair keeps running as its own arm.

**2. The six "missing" figures were never missing.** `report/latex_figures_final/` holds 25 finished PNGs with a
manifest, including a file for every dangling `\cref` in our sections. The draft even names five of them in its
trailing plain-text "Figures: ..." paragraphs; they were simply never turned into `figure` environments.
`report/paper/snippets/missing_figures.tex` now supplies the six environments, with captions written from the
rendered images. **With it merged, the only dangling reference left in the whole paper is `fig:guidance_strength`,
which is not ours.** Yesterday's "14 of 15 figure files are missing" was me checking one directory and stopping;
two of the three I listed as ours are in `latex_figures_final/`.

Reading the figures also settled three open items:
- LIBERO-Object best-of-N, which I had recorded as unreadable here: base 62 %, N = 8 gives 71 / 71 / 67 % at
  t = 0 / 5 / 9, N = 16 gives 81.1 / 80.0 / 80.0 / 76.2 / 68.8 % at t = 0 / 2 / 5 / 7 / 9. Against our toaster
  result, first-step best-of-8 is **1.15x** base on LIBERO-Object and **0.32x** on the toaster, and more search
  moves them in opposite directions. The energy form is not what separates them; alignment is.
- The adaptive-step distribution is genuinely early-leaning on LIBERO-90 (50 / 62 / 66 % on t <= 3) and
  LIBERO-10 for pi0 (51 / 59 / 63 %), against 40 % uniform. Our LIBERO-Pro runs (40-54 %) are the single place
  the claim does not carry, so the needed amendment is narrower than I wrote this morning.
- The SD3.5 strip's per-panel labels are reward change and the held-out classifier's subject-preservation rate.

### Running (5 of 6 allowed steering jobs, 5 GPUs)
- `e38-p19toa` 5195557 / `e38-p19cof` 5195568: the matched 600k replication, started 14:55, ~34k steps/h, so
  ~20.5 h including evaluations. One dependent continuation each will be queued when a slot frees.
- `e38-p17toa2` 5085191 / `e38-p17cof` 5079152: the unclipped pair, now their own arm.
- `e32-a11b-1024h` 5146178: 172 of 200 items, finishing ~16:20. Scores A11(a), the dimensionality prediction.

### Weak or open
- A11(a) unresolved until that job lands; (b) holds and (c) is contradicted (selection gain at t = 0 is flat
  across 4x latent dimension -- the reward responds to a low-dimensional property, so the latent is not the
  effective search space).
- P19 is the third attempt at the "slower, not capped" replication; nothing from it before tomorrow morning.
- For the user: merging 11 snippets (`missing_figures` is new and is the one that unblocks the build); the
  amendment at l.446 (LIBERO-Pro half of "same pattern"); copying `report/latex_figures_final/*.png` into
  `Figures/michael_figures/`; `icml2027.sty`, `references.bib` and `rl_sweep_libero.pdf` still absent here.

## Where we are (2026-12-25 21:50)

**Project.** "Intervention Timing in Diffusion and Flow Models" (ICML 2027 draft). The question is
*when* along a diffusion/flow chain an intervention should be applied, measured the same way in two
modalities: image diffusion (DiT-XL/2, SD3.5-M, ADM) and VLA robot policies (pi0.5 on RoboCasa).
The core statistic in both is the **half-gain fraction**: the fraction of the chain at which half the
gain from intervening at the very first step has been lost. Early half-gain = the window closes early.

**Today's work was one question: what sets where the window is?** Five pre-registered axes, scored
against predictions written before each launch. Four are now closed.

| Axis | Experiment | Verdict |
|---|---|---|
| Dimensionality | A11: SD3.5 at 512 / 768 / 1024 px, n=200 each | **Falsified.** Half-gain .427 / .427 / .368; every paired difference contains 0. Window does not move with 4x the dimensions. |
| Conditioning present / absent | A12: ADM class-conditional vs unconditional, same tasks | **Falsified.** Shifts all inside +-0.03. (A weak test: the label is worth only ~0.07 dB on these tasks.) |
| Model vs task | A14: 18 cells, 4 models x 6 tasks | **Falsified as a contest, replaced by a better result.** Both matter and they ADD: f = 0.424 + model offset + task effect fits 18 cells with rms residual .022 over a .537 spread, and predicts a held-out cell to .036 (vs .123 for a grand mean). Task is the larger term (spread .305 vs .224). |
| Conditioning STRENGTH | A13: SD3.5 512 px, PickScore, CFG 1.0 / 4.5 / 9.0, n=200 each | **HOLDS.** Half-gain .456 / .427 / .218; CFG 1 - CFG 9 = +0.238 [+0.166, +0.402], bar was 0.08. The one knob that clearly moves the window. |
| tau_var as the mechanism | A15: Spearman(half-gain, conditional variance timing) over 15 cells | **Falsified** on the written criterion (rho = 0.925 but the within-model ordering fails in 2 of 4 models; DiT genuinely fails). Second tau_var failure; it stays out of the paper. |

**What this adds up to for the paper.** The window is not a property of the problem's size or of
whether conditioning exists; it is a property of the model and the task, which combine additively, and
it moves earlier when the conditioning is pulled harder. The A13 result is the one causal handle:
strong guidance pins the sample down early, so the useful intervention window closes early. Honest
limit, logged: the shift is carried by the high end (CFG 1 -> 4.5 is flat, 4.5 -> 9 is sharp), and A13
does NOT explain A14's model offsets -- unguided ADM would then have the latest window and it has one
of the earliest.

**Robot side: the cross-modality sentence is still not written.** Half-gain by RoboCasa task, clipped
recipe, 300k steps: CoffeeSetupMug 0.28, OpenStandMixerHead 0.38, PickPlaceToasterToCounter 0.50
(TurnOffStove and TurnOnElectricKettle have no gain to halve). The ordering looks like the image task
effect, but every pairwise difference contains 0 at 50 evaluation episodes. The fix is evaluation
only, no retraining: 200 episodes per evaluation halves every interval, 18 runs, ~15 GPU-hours. The
parity check that gates it (`e38-evalparity` 5274817) is queued; the sweep runs only if the re-run
loop reproduces the recorded outcomes exactly.

**Correction standing from 14:45 today.** Two pi0.5 runs named `*_b1q600` were launched WITHOUT the
TD-clip recipe their names claim (`run_info.json` shows q_bound 0, action_magnitude 2.5). An audit of
all 60 run directories found exactly these two. No published table was affected; they have been
relabelled as the unclipped control arm, which is what the rulebook wanted anyway, and they now
support a sharper claim in `vla_setups.tex`: the clip is a stability fix, not a gain (one unclipped run
diverged to 0.00 success, the other reached 0.64 against its clipped twin's 0.42).

**Queue:** 5 steering jobs -- 2 clipped pi0.5 runs training (P19 toaster k6, coffee k5), 2 unclipped
controls past 500k, 1 queued continuation, plus the parity job. One slot free.

## Where we are (2026-12-26 08:25)

**Project.** "Intervention Timing in Diffusion and Flow Models" (ICML 2027). When along a diffusion or
flow sampling chain is it worth intervening? Measured the same way in two modalities: image diffusion
(DiT-XL/2, SD3.5-Medium, ADM) and a VLA robot policy (pi0.5 on RoboCasa, steered with DSRL over the
flow noise). The statistic is the **half-gain point**: where half the advantage of intervening at the
very first step has been lost.

### The overnight result: the window is at a NOISE LEVEL, not at a chain fraction

Every number in the draft is quoted as a fraction of the chain. A16 tested whether that is the right
unit by changing SD3.5's timestep shift, which breaks the map from chain fraction to noise level. The
predictions were registered before launch:

| timestep shift | if the window is at a fixed FRACTION | if at a fixed NOISE LEVEL | **measured** |
|---|---|---|---|
| 1.0 | 0.427 | 0.204 | **0.263** |
| 3.0 (released) | 0.427 | 0.427 | 0.427 |
| 6.0 | 0.427 | 0.589 | **0.588** |

Errors against the noise-level prediction: 0.059 and **0.001**. All paired differences exclude zero.
Read as noise levels the window closes at sigma 0.723 / 0.786 / 0.787 -- the fraction moves by 0.33
across the three schedules, the noise level by 0.06.

**Consequence for the paper:** timing should be reported in noise, not in chain position. The
prescription transfers to samplers we never ran; "intervene in the first 40 % of the chain" does not.

**And a limit on it, from A17 (no GPU).** Re-expressing all 18 model x task cells in log-SNR does NOT
collapse the per-model differences (model/task ratio 0.73 -> 0.70). DiT and both ADM checkpoints use an
identical schedule, so two of the three offsets could never have been a schedule artefact -- a fact I
should have checked before calling the schedule a "candidate cause" the tick before. So: **within** a
model, sigma is the invariant across schedules; **across** models, the sigma itself differs (on
PickScore, DiT's window closes at log-SNR -0.17, unguided ADM's at -2.69). The prescription is
per-model: measure a model's window once, in noise, and it then transfers across schedules and step
counts.

### The five axes, now closed

| axis | result |
|---|---|
| Step count (A10) | no effect on the fraction |
| State dimension (A11) | no effect, 4x span, falsified |
| Conditioning present/absent (A12) | no effect, falsified |
| Model vs task (A14) | both matter and ADD; task is the larger term |
| Conditioning STRENGTH (A13) | **moves it**: CFG 1 -> 9 pulls the half-gain from 0.456 to 0.218, paired +0.238 [+0.166, +0.402] |
| Noise schedule (A16) | **moves the fraction, not the noise level** -- the unit result above |

A13 and A16 do not merge: A13's cells share one schedule, so guidance changes WHICH sigma matters while
the schedule changes WHERE that sigma falls. A13 also does not extend across models -- DiT is guided,
ADM is not, same schedule, and DiT's window is the latest of the four.

### Robot side: the task spread is real

200-episode re-evaluation of 28 finished pi0.5 checkpoints (the 50-episode evaluations could not
separate any pair). Four of five tasks done:

| task | 50-ep | **200-ep** | 95% CI |
|---|---|---|---|
| CoffeeSetupMug | 0.28 [0.14, 0.55] | **0.19** | [0.12, 0.30] |
| OpenStandMixerHead | 0.38 [0.27, 0.48] | **0.44** | [0.33, 0.49] |
| PickPlaceToasterToCounter | 0.50 [0.35, 0.59] | **0.46** | [0.38, 0.54] |
| TurnOffStove | gain +0.02 [-0.14, +0.18] | gain **-0.05** [-0.11, +0.02] | no window |

coffee - mixer -0.234 and coffee - toaster -0.268 both exclude zero; mixer - toaster does not. The
honest shape is **two groups, not an ordering of three**: within one policy, task moves the window by
about a quarter of the chain. TurnOffStove's result is also now a claim rather than an absence -- the
benefit of steering it is at most +0.02, where the old interval allowed +0.18.

TurnOnElectricKettle is the last task (1 evaluation outstanding).

### Also settled overnight

- The unmodified DSRL recipe (no TD clip) ran to completion on both control tasks: it diverged to 0.00
  on CoffeeSetupMug and reached 0.78 at 600k on PickPlaceToasterToCounter, above its clipped twin's
  0.42 at the matched 300k. **The clip buys stability, not performance** -- which is what the project
  rule requires before keeping any modification.
- A12 + A13 are written up as `report/paper/snippets/image_conditioning.tex`; `MERGE.md` updated.
- Any number quoted from the old 50-episode robot evaluations needs re-checking against the sweep: the
  mixer's first-step gain fell from +0.34 to +0.24.

## Where we are (2026-12-26 16:30)

**Today's result, in one sentence: a steering window is a noise level, and the level belongs to the
policy.** Both halves are now measured on the robot side, by the test that could have refuted them.

### W1 — the window is a noise level, not a chain position (five tasks, pi0.5 RoboCasa365)

Every earlier test we had varied the number of sampler steps, which cannot settle this: on a uniform
flow grid the noise level and the chain fraction are the same number read two ways. The discriminating
test re-shapes the schedule (shift 3, the grid SD3.5 ships by default) so a given step index sits at a
different noise level, holding checkpoint, states and noise parameterization fixed.

| task | own grid | shifted | shift's effect | a chain-fraction window needs |
|---|---|---|---|---|
| PickPlaceToasterToCounter | .546 | .587 | **+.041** [+.013, +.070] | +.237 |
| CoffeeSetupMug | .633 | .666 | **+.034** [+.008, +.075] | +.205 |
| OpenStandMixerHead | .643 | .714 | **+.071** [+.048, +.098] | +.201 |
| TurnOnElectricKettle | .561 | .636 | **+.075** [+.029, +.114] | +.232 |
| PickPlaceCounterToStove | .604 | .629 | **+.024** [+.005, +.054] | +.217 |
| **pooled** | | | **+.049 [+.021, +.082]** | **+.218** |

Five of five exclude the chain-fraction reading. The window moved ~2 of 10 steps in index while the
noise level barely moved. The residual +.05 is real (every interval excludes zero) and systematic, the
same step-density effect that shows up when the step count is changed; the paper states the result as
"a noise level up to a schedule drift of about .05", not as an exact invariance. Figure:
`report/paper/Figures/michael_figures/24_w1_noise_schedule.pdf`. Snippet: `vla_noise_schedule.tex`.

### Which level — per policy, not universal

| policy / checkpoint | tasks | t* range | mean |
|---|---|---|---|
| pi0.5 RoboCasa365 | 5 | .546-.643 | **.597** |
| pi0.5 LIBERO / LIBERO-Plus | 6 | .186-.353 | **.249** |
| SmolVLA LIBERO-Plus | 4 | .519-.563 | **.539** |

The same architecture disagrees with itself across checkpoints by .35; two architectures on the SAME
benchmark and the same two tasks differ by ~.3; tasks within a checkpoint move it .04-.17. GR00T is the
limiting case (half its authority still present at its last of four steps). Snippet:
`vla_model_window.tex`. The prescription is "measure your policy's own curve" -- which costs no training
and no reward -- "then it transfers across samplers".

### Cross-modality, in one unit

With both modalities having passed the same unit-identifying test, every window we have measured goes on
one log-SNR scale (`cross_modality_window.tex`): they span ~6 nats, they are ordered by OBJECTIVE more
than by model or modality (inverse problems latest at -4.5, aesthetic earliest at +1.6, learned
preference rewards and robot task success between), and the robot points land INSIDE the image range.
No constant falls out: one checkpoint and one reward family still spread 2.5 nats across three tasks.

### Running, and what would overturn what

Five DSRL training runs under the shifted grid (toaster k0/k6/k8, mixer k0/k6; 300k steps each, finish
overnight) test whether the *learnable* window moves with the authority window. Predictions and decision
rules are written in exp_38 before launch: at k6 the two hypotheses predict normalized gains of ~.72 vs
.29 (toaster) and ~.74 vs .08 (mixer). A result on the fraction side would mean authority and
learnability come apart, which would be a bigger finding than the one we expect.

**Known gap, deliberate:** the unit claim is established for noise-space steering (DSRL) and is untested
for gradient guidance, whose window on these tasks sits at the end of the chain where every schedule
converges and no shift can discriminate. Stated in the paper rather than papered over.

**Also today:** the clipped 600k runs finished, so the clip-vs-unmodified comparison is matched at 600k
(toaster 0.58 clipped vs 0.78 unmodified; coffee 0.36 vs 0.00 diverged) -- the clip buys stability, not
performance.
