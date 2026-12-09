# Experiment C — what reward-only learning actually achieved

**The nominal experiment does not support faster reward-only learning at step 2.** The pair met the predeclared matched-ceiling criterion (50.000% vs 50.260%). All five seed pairs finished at exactly 50.000% on the untouched evaluation bank. Step 2 crossed the prespecified target one checkpoint earlier in two pairs, tied in two, and crossed one checkpoint later in one. A small sample-efficiency effect in either direction is not ruled out. This is not an equivalence test for the learning curves.

## Prespecified nominal comparison

Five independently fitted models per step; one binary reward per training chunk; deterministic one-command evaluation on 4,096 new paths for each of eight equally weighted tasks. The evaluation bank is paired, and the **five training seeds** are the replicates. Values below are per-seed means; ceilings are population calculations.

| k | Exact ceiling | Untouched success | Shortfall | Easy target success | Hard target success | Positive replay |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.000% | 50.000% | 0.000 pp | 100.00% | 0.00% | 37.34% |
| 2 | 50.260% | 50.000% | 0.260 pp | 100.00% | 0.00% | 37.43% |
| 6 | 59.805% | 48.169% | 11.636 pp | 95.74% | 0.60% | 35.76% |
| 11 | 28.671% | 28.343% | 0.328 pp | 43.06% | 13.62% | 22.35% |

The common unsteered final-bank success was 3.906%. The near-tie at 0/2 occurs because both actors solved the easy magnitude and neither scored a hard-target success on this bank. A measured zero seed spread at this endpoint is not a zero uncertainty statement about all future seeds/tasks.

The magnitude-specific ceilings at k6 were 99.118% (easy) and 20.493% (hard), versus the 95.74% and 0.60% achieved. Of its aggregate 11.636 pp shortfall, about 9.95 pp came from missing hard-target reach and 1.69 pp from the easy stratum after equal weighting.

The frozen pair threshold was 29.0878%. All five seeds per arm reached it: restricted mean 6,963.2 labels (0) vs 6,758.4 (2). The paired difference (2−0) was **−204.8 labels** (95% t interval **−1,268.6 to +859.0**). Normalized learning-curve area through 16,384 labels differed by **+0.243 pp** (−0.444 to +0.929); the analogous equal-active-CPU-time difference was +0.053 pp (−0.920 to +1.025). Exact two-sided paired sign-flip p-values for labels, sample AUC and time AUC were 1.000, .438 and .875. Checkpoint spacing was 1,024 labels. Crossing required two consecutive observations above the target. Under the separate 18.4232% all-step target, restricted mean labels were 6,349 / 6,349 / 6,144 / 8,192; late training was not uniformly slow by every possible lower target.

At k6, learned reward was **1.831 pp lower** than initial (paired t interval −2.082 to −1.580), despite an oracle **9.805 pp higher**. The identity is −1.831 = +9.805 − 11.636 pp: a larger shortfall more than consumed the new reachable reward. At k11 it is −21.657 = −21.329 − 0.328 pp: most of the final deficit here reflects reduced reach. The decomposition does not say *why* the learner missed available reward. Five seeds limit exact paired tests to p≥.0625; secondary contrasts are descriptive, not simultaneous discoveries.

As an independent achievable lower bound, [B's privileged CEM weight search](../experiment_b/cem/summary.csv) achieved 31.03%, 32.91%, 35.09% and 21.92% at the same four steps. Its ordering need not match DSRL's. CEM uses a smaller actor, 65,536 outcome queries per fit, a geometric-violation tie-break and a different final test bank. This is **not** a matched comparison of reward-only algorithms and CEM's lower bound cannot replace the interval oracle.

![Individual curves and paired means](learning_curves.png)

![Paired learning budgets and ceilings](paired_seed_outcomes.png)

[Success against updates, logical suffix work and measured CPU time](compute_curves.png) distinguishes query efficiency from compute. Do not equate cached logical denoising levels with measured network calls.

## Generalization and mechanisms

Changing obstacle geometry, aperture and goal magnitudes without refitting gives a strong negative transfer test:

| k | Tight geometry learned / oracle | Loose geometry learned / oracle |
|---:|---:|---:|
| 0 | 0.00 / 50.00% | 0.00 / 50.00% |
| 2 | 0.00 / 50.00% | 0.00 / 50.00% |
| 6 | 2.38 / 34.24% | 5.76 / 43.93% |
| 11 | 8.45 / 13.40% | 15.18 / 17.70% |

These are disjoint geometry/test samples, not a basis for choosing a different primary action time. In particular nothing in the initial actor's 50% nominal success guaranteed transfer. Obstacle dimensions and goal magnitudes shift together here; the failure cannot identify which unseen input caused it. The later actors retain more of the unconditional path; that observation alone is not a demonstrated representation effect.

Independent population uniform-command hits were 3.236%, 3.256%, 3.419%, 3.663% at the four steps ([review calculation](../review/uniform_hits.csv)). The primary random-action difference was about **0.021 pp**, not the difference between the post-training replay-positive fractions. On matched probes at the terminal checkpoint, the mean within-prefix noise-critic ranking error was .0058%, .0085%, .0052% and .0468%, respectively. Such comparisons omit prefixes lacking both a success and a failure among the 32 actions: good ranking **conditional on a hittable sampled region** is not success on every hard target. Ranking is also not a local gradient test. Mean noise-critic-gradient cosine with the nearest violated margin was −.094, −.081, −.062 and +.011, respectively. Reward-objective gradient SNR was .98, .93, 1.01, .43. These probes do not show a coherent actor-gradient or representation advantage at 2. Endpoint slacks have opposing signs; an ascent for one can worsen its (already satisfied) opposite. No binary reward gradient was used.

![Replay and frozen critic diagnostics](critic_diagnostics.png)

The fixed diagnostic bank clarifies the selection effect: for the hard target, the mean analytically good fraction of the command box was 0%, .0014%, .476% and 1.611% at k0,2,6,11. At k2 **none** of the 256 hard-target prefixes had a positive sampled probe among 32 commands. At k6 only 8.6% had informative pairs. This makes sparse hard-target exploration a plausible contributor to the k6 ceiling gap, not proof that exploration alone caused it.

Using the saved moment buffers and temperatures, the terminal **reward marginal in the actual Adam step** had SNR 1.31, 1.24, 1.03 and .46. The entropy marginal had SNR 3.61, 3.62, 2.65 and 1.67. These are conditional on each trained optimizer state, not measurements of the binary reward gradient. The calculated full parameter step matched a direct PyTorch Adam step to 5.9×10⁻¹¹ maximum coordinate error. At matched 50% success, neither the objective-gradient nor the optimizer-step diagnostic favors k2 over k0.

Native actors produced mean RMS vertex displacements .5170, .5041, .4198 and .1761 from their paired base paths. Measured coordinate saturation (absolute mean command >.99, checked per coordinate/trajectory) was 0%, 0%, 0% and 2.92%. Thus equal absolute command bounds never established equal realized path changes. For the primary pair, positive-replay difference was +.089 pp (paired interval −.002 to +.179); threshold active-time difference was −1.04 s (−8.20 to +6.13). Mean active CPU time for a nominal fit was about 231 s in the four-worker cohort.

On the 1,939 initially wrong-sign but endpoint-precise paths in the untouched nominal task mixture, achieved joint rescue was 68.02%, 68.02%, 62.16% and 18.28%. Endpoint retention alone was 68.02%, 68.02%, 64.90% and 46.03%. This is a **learned**, pooled-target stratum, not B's optimized hard-target ablation.

Since the primary speed advantage was not reproducible by either registered criterion, the conditional crossed-feature training and optional differentiable-loss training were **not run**. For context only, after identical warm-data normalization the k2 prefix differs from a duplicate of the original seed by merely .000100–.000108 RMS on the route coordinate and below 0.0000001 on the linear endpoint ([fixed probes](feature_distance.json)). This is not a causal representation ablation.

The capped native RMS-matching sensitivity was infeasible at k2: the k0 target was .53353, while k2 varied from .40222 to .52016 for allowed scale 0–1. The attainable intervals overlap on [.42836, .52016] but the **prespecified target** does not. No enlarged-box or improvised comparison was substituted. Common physical-box tests and stronger training are separate comparisons.

## More optimization versus more data

All ten stronger fits received 129,024 updates of each learner component over 65,536 labeled chunks. **Every seed in both arms reached T at 4,096 labels**, and both k0 and k2 remained at 50.000% at the original-horizon checkpoint (32,768) and on the untouched final bank (65,536). The stronger 2−0 normalized early AUC was −.0073 pp (paired 95% interval −.0419 to +.0272); equal-active-time AUC was −.0031 pp (−.0194 to +.0131). Within the original early 16,384 labels, extra updates improved AUC relative to nominal by +7.912 pp at 0 and +7.662 pp at 2. Thus extra learning effort bought earlier success at **both** times, not a higher final reward or a reproducible advantage for acting at step 2. Mean active times were 917–918 CPU seconds per stronger fit in the local scheduling regime.

Fewer labels did not buy earlier success by wall clock: mean active CPU time to the target was 42.94/41.90 s at nominal k0/k2 and 44.92/44.93 s under doubled updates. The stronger hits used exactly 6,144 post-warm optimizer iterations, versus 5,939/5,734 on average at the nominal hits. Cross-cohort seconds are descriptive because CPU contention varied.

## Equal physical input boxes

All 20 normalization fits used a common additive displacement box about the unsteered input at **both** action times. This changes the task-facing reachable set, especially at step 0, so do not compare these rewards to native ones as a pure optimizer intervention. The native 29.09% threshold exceeds *all four* physical ceilings; it was not applied.

| Input radius H | U₀ / U₂ | J₀ / J₂ | J₂−J₀, pp (paired 95% interval) | Early AUC difference, pp |
|---:|---:|---:|---:|---:|
| .25 | 10.999 / 11.049% | 10.814 / 10.850% | +.0360 (+.0319 to +.0402) | +.0257 |
| .50 | 20.385 / 20.511% | 20.252 / 20.342% | +.0897 (+.0707 to +.1088) | +.0782 |

All five signed final-reward differences were positive at both radii (exact two-sided sign-flip p=.0625). However both contrasts are very small, and **each is smaller than its own ceiling shift** (+.0500 or +.1265 pp). The k2 shortfall was .0140/.0367 pp larger, not smaller. Realized RMS path motion at k0/k2 was .04948/.04952 for H=.25, and .10075/.09668 for H=.50; coordinate saturation was about 3%. Matching input displacement does not guarantee identical path motion or establish faster learning. The two radius comparisons are secondary.

![Normalization and stronger-training curves](sensitivity_curves.png)

## Repository-native omission of the seed at step 0

Removing the two unused seed coordinates from the initial actor and noise critics left untouched final success at 50.000% in all five runs. Relative to the parity-preserving k0 learner, normalized early AUC improved **1.441 pp** (paired 95% t interval +.527 to +2.354; five positive differences, two-sided sign-flip p=.0625). Positive replay rose .314 pp (+.044 to +.585). This exploratory sensitivity is consistent with irrelevant inputs costing a small network sample efficiency: at step 0 absolute replacement discards the seed. It also changes input dimension and initialization, and is not a causal isolation of representation. The matched-information baseline remains the registered comparison.

## Completion and verification

55 distinct fits: 20 nominal, 10 double-horizon/double-update, 20 physical-box and five seed-omission. Across them, 2,129,920 labeled training chunks and 2,718,720 minibatch updates **per** learner component; 150,732,800 separate base/actor evaluation reward calls. Neither held-out labels nor the unbounded distillation proposals generated a training chunk. Summed active training time was 19,731 elapsed worker-seconds (~5.48 worker-hours), not additive workstation calendar time. The warm starts matched bitwise within each seed; all 2,129,920 saved training labels matched an independent eight-segment geometric rescore. Reloading each of the 55 final actors exactly reproduced its stored untouched-bank success. The cap-infeasible RMS pair and the untriggered optional representation/differentiable-loss fits are not counted.

## Evidence

[Five-seed measurements](per_seed.csv) · [paired effects](paired_contrasts.csv) · [group summaries](group_summaries.csv) · [critic probes](mechanism_diagnostics.csv) · [actual actor commands, displacements, errors and clearances](realized_commands.csv) · [learned outcomes by pre-intervention route/landing stratum](learned_strata.csv) · [replay audit](replay_audit.csv) · [work and timing](compute_accounting.csv) · [raw checkpoints](runs/) · [method and exact commands](README.md).

Vector figures: [learning](learning_curves.pdf), [compute](compute_curves.pdf), [seed pairs](paired_seed_outcomes.pdf), [diagnostics](critic_diagnostics.pdf), [sensitivities](sensitivity_curves.pdf).
