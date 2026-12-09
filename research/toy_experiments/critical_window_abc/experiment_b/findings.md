# B: exact attainable success and its mechanisms

**Result.** In the nominal 20-step finite sampler, bounded absolute replacement has a material interior advantage; an equally sized kick about the uncontrolled prefix does not. The mixture advantage depends on how the actuator moves the reachable endpoint interval. It is neither an intrinsic best noise level nor proof that a learner can attain the oracle. [Main report and learned comparison](../REPORT.md).

## Nominal population and exact ceiling

Each of eight signed tasks has equal weight (requested side ±1 and landing goal ±.10/±.30); other magnitudes are diagnostics, not additional population weight. Independent route and endpoint seed coordinates imply that the probability of a jointly feasible native box is the product of the two scalar feasibility probabilities **within a task**. The route boundary is open and landing aperture closed. For free pass the joint event is instead a union of the native feasible rectangle and the baseline-success rectangle; integrate their intersection before adding their probabilities.

| Absolute goal | Initial joint | k6 route | k6 endpoint | k6 joint | Last joint |
|---:|---:|---:|---:|---:|---:|
| .10 | 100% | 99.25% | 99.87% | 99.12% | 6.20% |
| .25 | 100% | 99.25% | 55.52% | 55.10% | 3.89% |
| .29 | 0% | 99.25% | 26.53% | 26.33% | 3.22% |
| .30 | 0% | 99.25% | 20.65% | 20.49% | 3.05% |
| .31 | 0% | 99.25% | 15.62% | 15.50% | 2.89% |
| .35 | 0% | 99.25% | 3.78% | 3.76% | 2.29% |

The exact nominal k0/k6/k19 mixture is 50.00/59.81/4.63%. On 4,096 fresh paths per signed task the validation-selected k6 beats k0 by 9.86 pp (paired 95% CI 9.54–10.18) and k19 by 55.36 pp (55.01–55.71), versus gains of 0.93 pp over k5 and 3.59 pp over k7. Unsteered success was 3.86%. [All integrated and paired curves](curves.csv), [signed cells and gains](signed_cells.csv), [selection contrasts](contrasts.csv), [execution checks](execution_checks.csv), and [figure](oracle.pdf). Initial/validation/final distinctions and seeds are recorded in [oracle.py](oracle.py); “best” is not selected on final paths. No binomial uncertainty is needed for a root-integrated probability.

## What was retained?

At k6, zeroing the endpoint center yields 49.63% nominal paired success, permutation 59.84%, unchanged center 59.86%. Task-wise permutation preserves the endpoint marginal and hence the exact unconditional ceiling. But the identity of the path matters: among the 658 |g|=.30 paths whose baseline sign opposed the goal and whose baseline endpoint was good, original/permuted rescue is 98.18/19.60%, and mean absolute landing shift .024/.090. If wrong route instead includes any failure of the requested safe route (including collisions), the 840-path figures are 98.57/19.88%. Conversely 2,149 of 3,364 hard-goal successes (63.9%) acquired precision they did not initially have. This is a population gain from **expanded reach**, with strong individual preservation in the prequalified stratum. Goal-centering the frozen endpoint prior gives 100% initial success; free pass increases the initial paired mixture ceiling to 51.18% but does not eliminate the interior gain. [Baseline strata](strata.csv) use requested-safe-route correctness, [conditional witness diagnostics](optimized.csv) use opposite sign, and [paired arm contrasts](paired_arms.csv) distinguish both from the all-path estimand. The latter intervals use within-task, path-level normal approximations and are descriptive for the shuffled arm (a permutation couples rows).

## Strength and physical outcomes

Physical radii H=.25/.50 give exact best-minus-initial gains of just .14/.33 pp. Kicks have no interior advantage on the nominal grid. Intersecting rather than equating boxes gives k6 nominal paired success 8.70/16.75% for native plus H=.25/.50 versus 11.09/20.62% for the physical boxes alone; native intersections are empty on 26.95/14.74% of seeds. Forced replacements cannot always emulate the uncontrolled prefix.

[Optimized witnesses](optimized.py) minimize separable constraint violations in the reachable box, then choose the feasible input nearest the original prefix coordinatewise; allow a 1e-9 route-input interior nudge and up to 1e-10 endpoint-input nudge. Achieved and exact binary rates agree in every reported cell. The optimized nominal native k6 vertex RMS, peak route shift and landing shift are .4834, .6283 and .1965; its mean signed obstacle clearance and absolute goal error are .0835 and .0708. Mean absolute-command, kick-equivalent and input-displacement infinity norms are .8363, 1.2927 and 1.1154 respectively (different coordinates, not comparable budgets). Landing-segment RMS averages squared displacement at vertices at s=.75,.875,1. Command norms for center ablations are reported relative to the original native sampler coordinate. For intersections, probabilities include empty boxes as failures; continuous diagnostics exclude empty boxes. See [all witness metrics](optimized.csv). A's [independent RMS calibration](../experiment_a/results/calibrated_authority.csv) and B's [native calibration](rms.csv) both meet the step-0 target only at native k0, so later matched-RMS optimized success is **not comparable** without changing the cap.

## Refinement, distribution and saturation

Native mixture success (%) at the closest available log-SNR to the frozen nominal k6, not a new optimum:

| Grid | K8 | K20 | K40 | K96 |
|---|---:|---:|---:|---:|
| Fixed-first/last cosine-derived | 51.52 | 59.80 | 62.17 | 62.81 |
| Fixed-first/last log-SNR | 50.00 | 55.88 | 59.38 | 62.28 |

The separately tested repository-native 8/20 grids give 53.70/59.80%. All finite step-0 rates are 50% in this nominal mixture. Full [sensitivity curves](sensitivity.csv) include four actuators and all six target magnitudes; actual-normal and forward initialization on both schedules agree to the shown precision. Midpoint integration used 8,192 normal quantiles per axis; maximum joint-probability discrepancy with independently root-integrated nominal results was 0.0084 pp. These are deterministic integration calculations, not a second 4,096-path execution on every refinement.

Exact rank transport to clean time gives **100% initial vs 63.45% near k6**, for both initial laws. The closed aperture for |g|=.30 touches the exact-flow step-0 ceiling at one command; any finite Gaussian contraction keeps that point just outside. Thus a finite gain repeated at K96 is not necessarily a clean-limit gain. The [independent pilot fixed-tail and exact-flow comparison](../../trajectory_pilot/report.md) shows .29 becomes reachable initially in the clean limit, whereas .31 and .35 remain strictly outside and retain interior advantages. A mixture in the endpoint instead of route gives 100% initially; Gaussian route and stronger route mixture give 53.04% and 60.25% near k6, respectively, versus 50% initially. A Gaussian can itself show an interior gain.

At K20 the clipped/recomputed-epsilon native model gives 50.00% initially and 60.32% at k6. We propagated interval extrema through the saturated suffix rather than using the unclipped multiplier. In [clipped repository checks](clipped_checks.csv), 20.19% of k6 upper endpoints saturated at physical .25 and 20.83% of lower endpoints at −.25; zero endpoint-indicator discrepancies on 4,096 seeds per k across all six magnitudes. Saturation is not the same as success; equality at the closed aperture counts. [Base clamp incidence by step](../experiment_a/results/execution_checks.csv).

## Does A predict B's sustained 5 pp loss?

The safe bracket is [8,11], accepting k7–12; the readout is the first step after the validation reference below which reward stays at least 5 pp lower. On nominal mix the all-path loss is k8 and opposite-sign/good-end loss k7. Across six magnitudes plus their prespecified nominal mixture and two strata, safe reversal hits 12/14, Gaussian 10/14, sign and posterior 3/14 each. No nominal false alarms. Safe misses all-path .25 at k4 (signed log-SNR distance −1.469 from the undilated bracket) and .35 at k18 (+3.953).

Transferring the nominal-mixture reference k6 to both held-out tolerances gives safe 9/12 hits, two false alarms (no sustained loss for |g|=.35, tol=.035 in either stratum), one missed/mistimed actual loss (|g|=.35, tol=.075, all paths, k19; error +6.824). Gaussian also hits 9/12, sign/posterior 0/12. **The reference matters:** separately selecting the reference by geometry, goal group and stratum on independent validation data gives only 2/12 held-out safe hits, one false alarm and nine mistimed losses; Gaussian gets 5/12. These overlapping target/mixture/stratum cells are descriptive, not independent trials. [Frozen-reference predictions and errors](predictions.csv), [alternative reference predictions](local_deadline_sensitivity.csv), [raw deadlines](deadlines.csv). A diagnoses loss of route authority; it is neither an all-purpose reward deadline nor an optimum selector.

Reproduction: run [oracle.py](oracle.py), [verify.py](verify.py), [summarize.py](summarize.py) after generating A, then [sensitivity.py](sensitivity.py), [check_clipped.py](check_clipped.py), [optimized.py](optimized.py), [paired_arms.py](paired_arms.py) and [local_deadlines.py](local_deadlines.py). B reused no learner rewards for oracle selection; learned-versus-oracle evidence belongs to C.

## Secondary achievable lower bound: matched direct parameter search

This is **not reward-only DSRL**. The diagonal cross-entropy method (CEM) ranked actors first by binary successes and broke ties with mean normalized route-clearance and aperture violation. It observed the same task and seed at every k: side, goal, obstacle width/height, tolerance, and two initial coefficients; scales were fixed before fitting. Each actor had 96 parameters: a linear skip, eight tanh hidden units, two tanh outputs and biases. No oracle command, margin gradient or fitted critic was supplied. Search started at zero parameter mean and unit standard deviation, retained eight of 32 proposals, smoothed mean/SD by 50% with SD floor .05, and returned the final mean actor without selection on evaluation rewards. Each round used a fresh, shared batch of 64 contexts for all proposals; matched arms had identical context and proposal RNG streams.

| Nominal native k | Achieved J (five-seed mean) | Same-path oracle U | Shortfall U−J |
|---:|---:|---:|---:|
| 0 | 31.03% | 50.00% | 18.97 pp |
| 2 | 32.91% | 50.24% | 17.33 pp |
| 6 | 35.09% | 59.86% | 24.77 pp |
| 11 | 21.92% | 28.68% | 6.76 pp |
| 19 | 4.22% | 4.50% | 0.28 pp |

The frozen k6 actor averaged **+4.06 pp over k0**, but its paired five-training-seed 95% t interval was **−11.73 to +19.85 pp**. The k2−k0 estimate was +1.88 pp (−17.75 to +21.51). Thus the oracle’s clear interior advantage did **not** establish one for finite-budget direct parameter search. Shrinking late regret is partly an artifact of little remaining attainable success. The five seeds do not resolve a small optimization effect; path counts are not fit replicates.

All 20 native k were fit on the nominal grid. K20 kick and H=.25/.50 had k6−k0 differences −4.27/−.26/+.54 pp, all intervals spanning zero. On matched fixed-first/last K8/20/40/96 cosine-derived and log-SNR grids, native controllers were fit at the noise levels nearest nominal k0/2/6/11/19; the native K96 frozen-k6 gain was +4.82 pp (cosine) and −2.87 pp (log-SNR), also unresolved. Held-out geometries received the same final actors without refitting: nominal-grid k6−k0 +8.26 and +10.75 pp for tolerances .035 and .075 respectively, again with intervals spanning zero.

**Accounting and reproduction.** 32 rounds × 32 proposals × 64 labeled contexts = 65,536 queries per fit. The 100 nominal native fits used 6,553,600 training chunks; all 350 fits used 22,937,600, charged 734,003,200 full-grid denoiser calls (cached prefixes never received a compute discount in that count). Single CPU thread; no GPU, robot interaction, or changes to Experiment C budgets. Exact finite-DDIM formulas, **no suffix interpolation**. The mean actor was also evaluated at eight checkpoints on an independent 4,096-context curve bank (32,768 monitoring labels per fit), and once per instance on 4,096 paths per signed task on each of three final banks (98,304 final labels per fit). Those labels never updated or selected parameters. Extra repository-sampler executions on inputs closest to route/aperture boundaries agreed to <6.0e−15 in coefficient space. Fit wall times exclude monitoring/final evaluation, and are machine/load specific.

Run [cem.py](cem.py) and [cem_summary.py](cem_summary.py) after producing the paired B banks. [Training-query and CPU-time frontiers, final oracle gaps](cem/learning.pdf); [checkpoint outcomes and costs](cem/curves.csv); [all signed cells for each seed](cem/final.csv); [five-seed summaries and paired intervals](cem/summary.csv); [every fitted actor](cem/weights.npz). CEM is a secondary achievable lower bound under privileged feedback, not evidence about DSRL sample efficiency.
