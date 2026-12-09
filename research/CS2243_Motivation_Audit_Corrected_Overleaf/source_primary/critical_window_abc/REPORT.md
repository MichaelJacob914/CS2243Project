# When does steering a frozen diffusion policy help?
 
## 1. Executive summary

A late bounded edit can lose the power to reverse a route without identifying the best time to intervene. On the nominal 20-step grid, step 6 can solve 59.81% of tasks versus 50.00% at step 0. The reason is specific: some requested landings are outside the initial command box. Permuting retained landing information across paths leaves the population ceiling unchanged; matching physical input displacement reduces the best gain to at most 0.34 percentage points. We found no evidence of faster reward-only learning at step 2: paired speed measures were inconclusive, and steps 0 and 2 both finished at 50% on every seed. Step 6, despite the higher ceiling, finished below step 0.

## 2. Research questions and hypotheses

Does a safe reversal become unavailable (A)? Is attainable joint reward higher in the interior, and must the controller preserve the same good trajectory (B)? Does reward-only training reach comparable ceilings faster at step 2 than at step 0 (C)? No timing search over C's learned curves is permitted.

## 3. Toy environment and diffusion model

The frozen prior generates an eight-move planar path with an independent bimodal route coefficient R (component-mean variance share ρ=.75, total variance one) and Gaussian landing coefficient E (variance one). It does not know the requested side D or target g. Passing the closed obstacle without touching it requires DR > 7/12. Landing requires |.25E−g| ≤ .05. Both side requests and four signed targets (magnitudes .10 and .30) are equally weighted. The tent and landing bases separate these requirements; independence is what makes the oracle factorization possible. We also check an explicit segment-intersection implementation.

The epsilon predictor is the exact negative score times the noise standard deviation. At route input y and cumulative alpha a, put v=1−.75a and m=√(.75a); the score is [m tanh(my/v)−y]/v. The endpoint score is −y. DDIM starts from an actual standard-normal seed, not a forward marginal. The discrete Gaussian update multiplier is √(ab)+√((1−a)(1−b)); its suffix product is J. Each route suffix is monotone in the unclipped nominal model.

## 4. Intervention and evaluation

Absolute replacement discards the seed at k=0. At k>0 it retains √a times the *previous* clean prediction and replaces the noise term by √(1−a)w. The two coordinates of w lie in [−1,1]. Zero command is not generally a pass. An additive kick, in contrast, retains the whole current input. The common physical box caps the change from that input in standardized coefficient units; it is not an output-path RMS constraint. Output-RMS calibration is reported separately.

The [execution freeze](shared/SPEC.md) separates diagnostic paths, validation selection and final evaluation. We independently regenerated all four pilot CSVs (6,408 timing rows) without changing pilot files. The separate reviewer used a different language and no project sampler imports. Counts of repeated path/configuration comparisons are not numbers of independent replications.

## 5. Experiment A — critical window

At k=0,8,11,14 optimal safe-reversal probabilities are 100%, 66.32%, 17.82% and 0%. Uniform commands succeed only 8.09% and 1.30% of the time at steps 8 and 11. The median required command grows from .883 to 1.557, although the physical displacement needed to reach the boundary stays about .636 RMS. The .75/.25 sustained crossings are k8/k11 (sampled log-SNR width .944, outer bracket 1.269 versus tested span 12.915). Prefix-level uncertainty does not move either crossing on this grid.

The covariance-matched Gaussian and endpoint-only mixture have a *narrower* window, k7–9. Stronger native commands delay the crossings; under H=.25 the physical intervention cannot safely reverse even at the beginning. A localized decline is a property of a decision, an actuator and a budget, not evidence that a multimodal policy has made a semantic choice. See the [full controls and validation](experiment_a/findings.md).

## 6. Experiment B — attainable reward and mechanism

| Step | Nominal oracle success | Interpretation |
|---:|---:|---|
| 0 | 50.00% | All easy targets and no hard targets are reachable. |
| 2 | 50.26% | Within the prespecified ±2 pp ceiling-equivalence margin. |
| 6 | 59.81% | Requested route feasible on 99.25%; .30 landing feasible on 20.65%. |
| 11 | 28.67% | Nominal end crossing; not strictly after it. |
| 19 | 4.63% | Little routing authority remains. |

Independent validation selected step 6. On final paths, its advantage was +9.86 pp versus step 0 (paired 95% interval +9.54 to +10.18) and +55.36 pp versus the last step (+55.01 to +55.71). Gains versus the immediate neighbors were +0.93 and +3.59 pp; the scientific decision rule requires beating both *endpoints*, not a sharply isolated interior peak. Unsteered success on this bank was 3.86%. The identical input-displacement box across k gave exact best-minus-first gains of only +0.14 pp (H=.25) and +0.33 pp (H=.50).

At k6, zeroing the retained endpoint removes the gain; permutation leaves the nominal paired estimate at 59.84% versus 59.86% with the original center. On the 840 hard-target paths that started with a good landing but failed the requested safe route, conditional rescue drops from 98.57% to 19.88% after permutation. **Identity helps these individual paths; it is not required for the population gain.** Most hard-target rescues are newly precise landings: in the original k6 arm approximately 2,149 successes came from 15,157 initially imprecise paths versus 1,215 from 1,227 initially precise paths. Centering the frozen endpoint prior at the requested goal makes initial success 100%; this is a diagnostic, not the primary task-blind policy.

![Exact finite-grid ceiling, strength controls and path-identity counterfactual](experiment_b/oracle.png)

The first five-point sustained nominal loss occurs at k8. With nominal validation's best step transferred unaltered to four held-out target/tolerance cells, the safe-window rule times two losses within one grid step, predicts a loss where none occurs in one cell, and misses the timing of the fourth (actual k19). The Gaussian-window predictor gets the same two cells right. These four designed falsification cases are not an estimate of accuracy over arbitrary tasks. In the broader comparison across both response strata, two tolerances, two individual magnitudes and the mixture, changing from the transferred reference to geometry/stratum-specific validation references reduces well-timed predictions from 9/12 to 2/12. These overlapping cells are descriptive. [Full B analysis and controls](experiment_b/findings.md). [All deadlines, including conditional paths](experiment_b/predictions.csv).

As a separate achievable lower bound, 350 cross-entropy weight-search fits used geometric-violation tie-breaking. At k6 versus k0, mean success was 35.09% versus 31.03%; the paired five-seed difference was +4.06 pp (95% interval −11.73 to +19.85). An exact ceiling gain therefore need not translate into an observable advantage for a fitted actor. [Search curves and gaps](experiment_b/cem/learning.pdf). This is not reward-only DSRL.

## 7. Experiment C — reward-only learnability

We compare independent terminal DSRL-NA learners with a squashed Gaussian actor, twin executed-action critics, twin distilled noise critics, replay and automatic entropy tuning. The actor and noise critic receive the same task and initial-noise information at every step. The action critic sees task and executed coefficients. Only binary reward enters the learning targets; a supervised actor-class witness is isolated from training. The prespecified primary pair, k0/k2, passed the independent feasibility check at the frozen threshold 29.09%; the all-step threshold is separately 18.42%. A full nominal run has 32,768 labels, including 1,024 common-distribution warm chunks, and 31,744 updates per optimizer. Five training seeds, not evaluation trajectories, are the replications.

CPU beat the RTX 5090 for this small learner: the 1,024-update smoke segment took 5.63 s of training on CPU versus 12.40 s on synchronized CUDA (total 5.70 versus 26.85 s). Full runs use the same FP32 CPU backend.

| Step | Exact ceiling | Untouched learned success (five-seed mean) | Own shortfall | Mean success-area through 16,384 labels |
|---:|---:|---:|---:|---:|
| 0 | 50.00% | 50.00% | 0.00 pp | 31.37% |
| 2 | 50.26% | 50.00% | 0.26 pp | 31.61% |
| 6 | 59.81% | 48.17% | 11.64 pp | 30.59% |
| 11 | 28.67% | 28.34% | 0.33 pp | 17.25% |

All five seeds at both primary steps crossed the 29.09% threshold. The mean first confirmed crossing was 6,963 labels at k0 versus 6,758 at k2, a paired difference of −205 labels (95% t interval −1,269 to +859). Normalized early learning-curve area differed by +0.24 pp (−0.44 to +0.93; exact paired sign-flip p=.4375). Both primary arms finished at 50% on every untouched evaluation; both selected the easy half of the task population. Equal-active-time early area was likewise unresolved (+0.05 pp, −0.92 to +1.03). These are five independent training pairs evaluated on common banks, not thousands of independent runs. The t intervals assume approximately normal seed differences; an exact two-sided paired sign-flip test with five nonzero pairs cannot attain p<.0625. Secondary contrasts are descriptive, not multiplicity-adjusted discoveries. They do not establish equivalence of all possible learning rates.

![Held-out success versus labels and active time, gain over base, and oracle gap](experiment_c/learning_curves.png)

At step 6, the +9.81 pp attainable-reward advantage was more than offset by an 11.64 pp larger controller shortfall: learned success was **1.83 pp lower** than k0 (paired 95% interval −2.08 to −1.58). At step 11, by contrast, almost the whole learned deficit is accounted for by lower attainable reward. On the untouched hard targets the step-6 controller succeeded just 0.60% of the time, versus 95.74% on the easy targets. The measure of successful random commands for hard targets is small even where a full-information oracle can find one; this is consistent with an exploration problem, not proof of its cause. On the tighter/looser held-out geometries, mean success was 0%/0% at steps 0 and 2, 2.38%/5.76% at step 6, and 8.45%/15.18% at step 11. The nominal ranking did not transfer. [C findings](experiment_c/findings.md) · [Per-seed measurements](experiment_c/per_seed.csv) · [Paired contrasts](experiment_c/paired_contrasts.csv).

**Longer-horizon confirmation.** With two updates per new post-warm label and 65,536 labels, all five seeds at both k0 and k2 first crossed the primary threshold at exactly 4,096 labels. Both were at 50% at 32,768 and 65,536 labels. The early-area difference was −0.007 pp (95% interval −0.042 to +0.027). Extra updates sped learning in both arms, not preferentially at the intermediate step.

**Matched physical displacement.** At H=.25 the untouched success rates were 10.814% and 10.850% (k0/k2); at H=.50 they were 20.252% and 20.342%. Both small differences favor k2, but the ceiling itself increased by slightly more (+0.050 and +0.127 pp). Neither case reduces the learned shortfall. The five paired estimates have consistent signs (exact two-sided sign-flip p=.0625 at either radius); this is not a practically material speed advantage. The native success threshold exceeds these physical ceilings, so no physical time-to-threshold claim is made.

**Step-0 observation control.** Removing the irrelevant seed from the initial actor and noise critic kept final success at 50% but raised normalized early area by 1.44 pp (paired 95% interval +0.53 to +2.35; exact sign-flip p=.0625). This secondary comparison changes the input dimension and initialization; it does not isolate a representation mechanism. No crossed-feature training was triggered: the primary speed advantage did not replicate, and the registered raw inputs were identical across steps.

Across 55 full C jobs, training consumed 2,129,920 fresh binary labels and 2,718,720 updates per learner component. Another 150,732,800 evaluation/base labels were logged separately. Active training summed to 19,731 worker-seconds (5.48 worker-hours), not elapsed time on the four-worker workstation. [Compute and call accounting](experiment_c/compute_accounting.csv). No output-RMS-matched job was possible under the capped command box.

## 8. Joint interpretation

For a learned success difference Jk−J0, subtract the separately known ceiling difference Uk−U0 to obtain the difference in controller shortfalls. For k6 that first term alone is +9.81 pp; for k2 it is only +0.26 pp. The remainder may reflect exploration, critic error, function approximation or optimization. It is not an isolated measure of optimization ease.

## 9. Connections to robotic experiments

The useful transfer is a *measurement*, not a recommended robot timestep. On matched robot initializations, measure whether an edit can reverse the requested route while keeping grasp/landing precision. Report both initially correct and initially incorrect precisions and test the physical strength of the actuator. The faster Avoid runs and the modest transport gains in [Experiment 15](../../../exp_15_window_rule_2026-11-24.md) motivate such a test; the early/window result did not consistently transfer to π0.5. [Experiment 14](../../../exp_14_critical_windows_2026-11-10.md) measured regeneration/open fractions, distinct from an optimal safe reversal. A critic that resolves its predictions late need not resolve task success then.

[Experiments 19–24](../../../STEERING-RESULTS-2026-12-06.md) use guidance or candidate selection, not a bounded absolute replacement. Their late successes and energy-dependent timing are counterexamples to a controller-independent deadline. [Experiment 25](../../../exp_25_dsrl_vs_select_2026-12-06.md) found that a selection ranking did not reliably predict DSRL timing; the fresh-seed effects in [Experiment 28](../../../exp_28_robomimic_value_2026-12-07.md) also depend on search budget and critic quality. The toy has no closed-loop contacts, learned denoiser, multi-chunk credit assignment or dynamics mismatch. It does not identify the cause of any robot result.

## 10. Limitations and negative results

The nominal hard landing is a boundary artifact under one refinement: at .30 a closed command box just touches the aperture under exact clean-time transport, but not when the final discrete hop is retained. A strictly tanh-squashed controller does not attain an isolated boundary command. At .29 initial feasibility changes by K=40. In contrast, .31 and .35 remain strictly out of range even under exact flow: there the native intermediate gain survives. Initially reachable .10 and .25 cannot improve on 100%. The nominal conclusion is neither a universal timing law nor a consequence of multimodality. Capped random commands cannot match the native initial output RMS at the later levels; no learner comparison at a nonexistent matched bound is reported.

## 11. Conclusions

| Hypothesis | Assessment |
|---|---|
| A: bounded safe reversal has a localized window | Supported for nominal replacement; not unique to route multimodality. |
| B: a native interior step improves attainable reward | Supported for the finite nominal grid and out-of-range targets. Identity-specific preservation is not needed for the population gain. No material gain under common physical displacement. |
| C: pre-window steering learns faster at similar ceilings | Not supported by the nominal reward-only comparison. Neither primary speed criterion resolved a difference; final success tied. |

## 12. Independent review

The reviewer participated before execution. [Design](review/design_review.md), [independent oracle audit](review/oracle_review.md), and [learner and hardware audit](review/learner_review.md). Corrections included using the translated baseline for the goal-centered counterfactual and labeling k11 as the end crossing. The independent reference reproduced the pilot and checked 1,568 A entries and 1,046 B entries; running constructed commands through the repository sampler added 2,621,440 B comparisons without a predicate mismatch. These are numerical validations, not 2.6 million independent scientific replicates. The [statistical review](review/statistical_review.md) independently verified all seed-level comparisons and all 55 saved actors on three final banks: 5,406,720 path evaluations, with exact agreement in every signed-task success fraction. The [final scientific review](review/final_review.md) records claim-level judgments and remaining limitations. No universal timing, representation benefit or causal robot explanation follows from this study.











