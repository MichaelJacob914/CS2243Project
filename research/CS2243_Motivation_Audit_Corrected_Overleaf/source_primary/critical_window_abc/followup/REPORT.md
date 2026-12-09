# Why reachable intermediate actions go unused

## 1. Executive summary

**The step-6 learner often knew a good action when it saw one, but its one-shot actor rarely chose it.** Each original learner collected successful hard-target actions, and its terminal critics could select a successful command on every grid-solvable test case. Simply directing more experience toward the successful corner did not measurably improve the trained actor. The clearest discriminator was the terminal actor objective: at fixed learned critics, setting the entropy coefficient to zero raised hard-target success from 0.71% to 19.63%, close to the 20.49% oracle ceiling. This was an actor-only continuation without new reward labels, not a demonstration about disabling exploration during online learning.

Changing the observed coordinates from initial noise to the step-6 prefix had no supported learning benefit. And changing the endpoint targets alone reproduced the step-0 generalization failure, despite unchanged aggregate reachability. All three conclusions concern this frozen toy, not a causal explanation of robot outcomes.

## 2. Remaining questions from A/B/C

In the [original study](../REPORT.md), changing the action time from step 0 to 6 increased attainable reward from 50.00% to 59.81% but lowered final learned reward. The easy/hard distinction is essential: at step 6, the hard-target ceiling is **20.49%**; the learned actor achieved about **0.60%**. Step 2 had nearly the same ceiling as step 0 but its latent coordinates barely differed from the initial noise. The original test is not being redefined. The [follow-up freeze](DESIGN.md) specifies new, exploratory contrasts with the same nominal task, networks and training budgets.

## 3. D: Why step 6 fails to exploit reachable success

| Original step-6 diagnostic | Easy targets | Hard targets |
|---|---:|---:|
| Population oracle success | 99.12% | 20.49% |
| Uniform-command success | 6.44% | 0.40% |
| Final actor, original untouched bank | 95.74% | 0.60% |
| Positive fraction of collected replay, including warm-up | 70.24% | 1.21% |
| Action critic / noise critic correct on forced success–failure pairs | 99.99% / 99.93% | 99.98% / 99.88% |
| Local critic-gradient cosine toward feasible box on actor misses | +.234 | +.018 |
| Actor command coordinates with magnitude >.99 on probes | 0% | 0% |

The sampled and deterministic actors are different policies: replay success is not final deterministic performance. The case-control ranking uses only feasible prefixes, not the natural class prevalence. [Fixed-probe measurements](d/probes.csv).

**Scarce does not mean absent.** A uniformly chosen command succeeds on 0.4021% of hard tasks (population integral; the earlier 0.476% was a finite-bank estimate). Conditional on there being *any* successful command, a uniform draw succeeds just 1.96% of the time. The five archived learners nevertheless collected 160–202 successful hard commands each from their own online behavior. When their final deterministic actors were returned to the *exact same* contexts, they succeeded on only 98 of those 930 transitions combined. On novel feasible hard contexts their mean success was 2.89%. The historical positives are a selected subset, not independent replications; this check rules out both literal absence of positive labels and universal retention of successful behavior. [Seen-context re-execution](recall_baseline.csv).

**Controlled interventions.** At k6, a 2×2 experiment crosses directed data collection with outcome-stratified replay for the executed-action critic only. In the collection treatment, one quarter of hard-task commands are sampled from the task-signed [.75,1] corner. This uses knowledge of which command axis and sign correspond to the instruction, but no seed-specific feasibility, reward search or oracle. In the replay treatment the critic sees approximately equal hard positives and negatives within the same signed tasks once both exist; actor and distillation state sampling are unchanged. Every arm has exactly one executed reward query per chunk and one update per post-warm chunk. Extra unexecuted proposals and repeated draws are counted separately.

The directed proposal hits 9.6981% of hard tasks, **24.1 times** the uniform-command rate, while its support can solve 20.4829% versus 20.4925% for the full box. It therefore changes the density of useful experiences, not the physical intervention. This 9.70% is the success of the *directed proposal itself*, not the mixture behavior or the trained policy. [Proposal integral and independent Monte Carlo check](proposal_law.csv).

The next table and paired D2 intervals use the fresh follow-up bank (seed 2243400); baseline hard success is 0.58% there, versus 0.60% on the original untouched bank above.

| Step-6 training arm | Successful hard online experiences per seed | Positive share of hard action-critic replay draws | Final hard / easy / overall success (%) |
|---|---:|---:|---:|
| Original collector and replay | 186.0 | 0.96% | 0.58 / 95.93 / 48.25 |
| Directed collection only | 542.2 | 3.06% | 0.56 / 96.03 / 48.29 |
| Positive replay only | 303.4 | 49.06% | 2.66 / 95.59 / 49.13 |
| Both | 620.2 | 49.19% | 2.35 / 95.76 / 49.06 |

**More positive labels alone did not solve it.** Directed collection nearly tripled the count of distinct online hard successes, but changed final hard success by −0.02 pp (95% paired interval −0.20 to +0.16). Reweighting the action critic raised final hard success by **+2.08 pp** (+1.65 to +2.52) without the directed collector and by +1.80 pp (+0.91 to +2.68) with it. At the nearly matched 49% replay-positive share, adding the directed collector changed hard success by −0.31 pp (−1.10 to +0.49); the interaction was unresolved. Replay exposure mattered, but even the best of these means was only 2.66% against a 20.49% ceiling. Online feedback changes which future transitions are collected, so this is not an estimate of mediation with a literally identical buffer. [All paired contrasts](d/factorial_contrasts.csv) · [collection sources](d/collection.csv) · [actual replay draws](d/replay_draws.csv) · [query and compute budgets](d/budgets.csv).

**Recognizing a useful action versus producing it.** On a separate fixed probe bank, the archived noise critics ranked a known successful hard command above an unsuccessful one from the *same prefix* in 99.88% of comparisons. Good ranking did not imply useful local gradients: on feasible hard prefixes missed by the actor, the mean cosine between the critic gradient and the shortest direction to a successful command was only +.018 (easy: +.234). These are local geometric diagnostics, not gradients of the binary reward.

We also removed the need for the actor to find the peak. On 4,096 fresh contexts, we offered each archived critic a fixed 17×17 command grid plus its own actor command. Maximizing either twin-critic minimum, without access to labels, attained **20.61% hard success**, identical to hindsight-best on this grid for every seed; the one-shot actor achieved **0.52%** on the same bank. Both critics could identify a useful candidate when one was supplied. This argues against a global inability to rank successful actions and points instead toward the difficulty of learning a policy that selects them without search. It costs 290 candidates per decision: an offline diagnosis, not a matched-compute policy improvement. [Fixed-grid search results](critic_search.csv).

**Can a one-shot actor recover without new successes?** Starting from the same five terminal actors, we froze the learned critics and took 2,048 additional mean-command actor updates on fresh, unlabeled contexts, with no entropy bonus. This raised hard-target success on a common bank from **0.58% to 19.68%** (paired gain +19.11 pp; 95% interval +18.75 to +19.46). It reached 59.39% overall. Replacing the critic objective by a privileged smooth geometry objective under the same update budget reached 20.02% hard and 59.59% overall. The supervised imitation witness independently confirms actor capacity, but it is *not* a reward-only learner. In this comparison, the terminal critic already contained enough information to train a much better single-command policy; no new successful reward labels were necessary. [Matched actor-only counterfactuals](d/actor_probe.csv) · [privileged witness](d/witness.csv).

**Which part of that rescue mattered?** The first comparison changed several things at once. After seeing it, we [registered two post-hoc controls](d/POSTHOC.md). Both used stochastic reparameterized commands, the same Gaussian draws and minibatches, the same frozen critics and the same number of updates. Only the entropy coefficient differed. Keeping the archived terminal coefficient (mean .193) gave **0.71% hard success**; zeroing it gave **19.63%**. The paired difference was **+18.91 pp** (95% interval +18.32 to +19.51; all five positive, two-sided sign-flip p=.0625). Overall success was 48.30% versus 59.37%. Once entropy was removed, deterministic minus stochastic training was +0.06 pp on hard tasks (interval −0.08 to +0.20). The zero-bonus policies became much more concentrated. In a small successful command region, the incentive to keep actions dispersed can conflict with accurate deterministic selection.

![Matched stochastic actor updates with and without terminal entropy](d/posthoc_entropy.png)

This isolates the entropy coefficient **during continuation on an already learned critic**. It does not establish what would happen without exploration entropy while that critic is being learned. [Post-hoc per-seed results](d/posthoc.csv).

## 4. E: Does intermediate representation improve learnability?

A reward-blind rule selected step 6 from steps 4, 5 and 6: it had the largest latent change before the critical window while retaining at least 95% safe reversal authority. The RMS coordinate change from the seed was .00606 at step 2 and .01843 at step 6, on a unit-variance scale. Step 6 is three times farther but still close to the seed. Posterior sign agreement rose from .518 to .600; that model diagnostic does not establish that the actor can exploit the difference.

Cross **action time** (0 or 6) with **two observed coordinates** (the original seed or its fixed step-6 prefix), keeping task features and input dimension identical. The prefix is a deterministic transformation available at either time, not new information. An easy-only evaluation stratum, fixed before the new curves, has ceilings 100% and 99.12%, much better matched than the full population. All actors still train on both difficulty levels. The frozen common success thresholds are 28.99% overall and 57.53% on easy tasks. [Representation measurements at all steps](e/representation.csv) · [thresholds and witnesses](e/thresholds.json).

| Action time | Overall final: seed / prefix features | Easy final: seed / prefix features | Mean labels to overall threshold: seed / prefix |
|---|---:|---:|---:|
| Step 0 | 50.000% / 50.000% | 100.000% / 100.000% | 6,963 / 6,554 |
| Step 6 | 48.169% / 48.176% | 95.740% / 95.723% | 6,554 / 6,554 |

At fixed step 6 the feature change gave **+0.007 pp** in final success (paired 95% interval −0.124 to +0.139) and **+0.012 pp** in mean success-area through 16,384 labels (−0.037 to +0.062). At step 0 the early-area effect was +0.341 pp (−0.121 to +0.804); the action-time-by-feature interaction was likewise unresolved. All seeds crossed both scope-specific thresholds. Equal reward and update budgets did not reveal a prefix benefit. Differences in measured time are secondary because archived and new fits experienced different workstation loads.

On easy targets, raw-feature step 6 underperformed step 0 by **4.26 pp** (−4.91 to −3.61), more than the 0.88 pp ceiling difference. The oracle-normalized easy shortfall was approximately 3.4% of the ceiling at step 6, versus zero at step 0. It did not improve with prefix features. The original step-2 test was indeed a weak coordinate change, but using this more developed prefix did not reverse its conclusion. This is not an equivalence trial or a negative result for arbitrary representations.

![Crossed learning curves and matched-ceiling evaluation](e/learnability.png)

[Per-seed performance, normalized gaps and compute](e/per_seed.csv) · [all paired contrasts](e/contrasts.csv).

## 5. F: What causes held-out generalization failure?

We evaluated the original 20 actors on all 24 combinations of obstacle width, obstacle height, target set and aperture tolerance, without retraining. Each signed task has 4,096 fresh paths shared across comparisons. Entries below are **learned / attainable joint success (%)**, at nominal tolerance .05. The changed target magnitudes are .20 and .35, versus training values .10 and .30.

| Change | Step 0 | Step 6 | Step 11 |
|---|---:|---:|---:|
| None | 50.0 / 50.0 | 48.3 / 59.8 | 28.5 / 28.7 |
| Obstacle width and height only | 50.0 / 50.0 | 33.2 / 50.9 | 19.2 / 23.1 |
| Targets only | 0.0 / 50.0 | 7.1 / 44.7 | 18.5 / 18.6 |
| Obstacle and targets | 0.0 / 50.0 | 3.6 / 38.1 | 12.6 / 15.0 |

At step 0, obstacle changes alone did not cost joint reward. Changing the goals alone made the actor miss every landing even though the .20 target remained attainable on **every** path. Conversely, .35 is unreachable at step 0, so its zero success is not evidence of a transfer failure. At step 6, changing only the targets cost 41.23 pp (five-seed paired 95% interval 39.16–43.30 pp loss); changing both obstacle dimensions alone cost 15.11 pp (14.18–16.05 pp loss). Width alone cost 3.49 pp, height alone 1.19 pp. Under the changed targets alone, learned endpoint success fell to 7.34% and route success to 26.51%: the actor's route command is not independent of its goal input even though the underlying geometry separates.

At step 11, target-only transfer came much closer to its *lower* attainable ceiling. Under all changes its absolute reward exceeded step 6 despite having a lower ceiling. Widening the landing tolerance from .035 to .075 lifted combined-shift step-6 success from 2.33% to 5.80%, versus ceilings of 34.24% to 43.93%. Thus neither an easier aperture nor adequate oracle reach suffices for transfer.

![Factorial learned success, ceiling and shortfall](f/factorial.png)

[All cells](f/cells.csv) · [per-seed signed-task route, endpoint and joint outcomes](f/by_seed_and_task.csv) · [paired one-factor changes and interactions](f/paired_effects.csv). Oracle rates are population probabilities, not ceilings on a particular finite-bank frequency. Repeated geometries and evaluation paths are not independent training replications.

## 6. Synthesis and implications for robotic steering

| Interpretation | Assessment |
|---|---|
| Hard-target successes were scarce, and how they were replayed mattered. | **Supported.** Reweighting helped modestly at fixed budgets. |
| Insufficient access to successful commands fully explains the step-6 deficit. | **Contradicted for the tested collector.** Far more positive encounters did not improve the one-shot actor. |
| The archived critics or actor class could not support a high-success policy. | **Contradicted.** Candidate selection and frozen-critic actor optimization both recovered most attainable hard success. |
| Entropy suppressed precise hard actions. | **Supported for the fixed-terminal-critic continuation.** Whether changing the entire online temperature schedule improves learning is **inconclusive**. |
| A more developed prefix makes reward-only learning easier. | **Not supported** in this equal-width, paired comparison. |
| Held-out failure was caused solely by tighter obstacle constraints. | **Contradicted.** New endpoint instructions alone broke initial-action transfer on reachable targets. |

A robot analogue would log *distinct successful attempts* by task and initial condition, then separately measure whether the learned critic ranks a successful candidate above failures and whether the one-shot actor can find that candidate. If a robot critic reliably selects successful grasp or landing adjustments from a candidate bank but the actor misses them, a specific next test is to freeze that critic and compare matched actor-only updates with and without the terminal entropy bonus. This is different from turning exploration off during data collection. For transfer, change obstacle geometry and target location separately before explaining a combined failure. This toy does not establish the cause of any robot timing result.

## 7. Limitations and negative results

The directional collector uses a known relationship between instructions and action coordinates; it is not a generic exploration algorithm. Replay reweighting can change the learned critic and the actor's future data distribution. Equalizing label proportions does not equalize which states and commands produced those labels. Five paired training seeds limit the resolution of inference; reported intervals for exploratory contrasts are unadjusted. Even the selected intermediate coordinates are close to initial noise. This is not a test of every representation, task, actor architecture or denoising schedule.

## 8. Independent review

The [design review](review/design_review.md) preceded new training; the two extra entropy contrasts were separately recorded as post-hoc before fitting. The [diagnostic audit](review/diagnostic_review.md) independently reproduced all 655,360 D learning labels (reused baseline plus three new arms), all final E signed-task scores, and all 15,728,640 F actor/path evaluations. It also checked the support calculation, actual replay sampling, critic-guided search, actor-only controls and seed-level uncertainty. Twenty-five new reward-only fits used 819,200 fresh training labels; no original controller was retrained as a baseline. The [final review](review/final_review.md) assesses the conclusions and limits of the resulting claims.













