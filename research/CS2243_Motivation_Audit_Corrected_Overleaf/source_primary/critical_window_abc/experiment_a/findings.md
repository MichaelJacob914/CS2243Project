# A — When does a bounded route edit cease to work?

**Result.** At 20 DDIM steps, native absolute replacement with command bound one can reverse the base route *and* clear the obstacle on every path at step 0, 66.31% at step 8, 17.82% at step 11, and none at step 14. The decline survives sampler refinement. It is not specific to multimodal decisions: the Gaussian has an **earlier, narrower** window. This is an intervention-specific measure of lost corrective authority, not a reward optimum or evidence that a controller learned a semantic decision.

![Safe-reversal probabilities, actuator controls, required radii and refinement](results/critical-window.png)

## Reward-blind protocol

The two clean coefficients have identity covariance. Their decoder gives a clean physical *increment* covariance trace of 0.35125 in every control ([full covariance](results/increment_covariance.csv)); the x increments are deterministic. At each input level, reverse the sign of the unsteered final route, optionally requiring clearance, and ignore endpoint reward. Strict clearance requires opposite signed coefficient greater than 7/12. The monotone suffix has a scalar preimage t of 7/12, found by backwards inversion; sign reversal uses t=0. For signed-aligned input center v and scale s, the required command radius is the infimum (t+|v|)/s. Equality is **not** a successful switch. Absolute replacement discards the whole input at step 0 and retains the previous clean estimate at later steps. Kicks add to the actual input; the physical box limits input displacement in standardized coefficients, not path units.

All modules are CPU-only; BLAS and PyTorch use one thread. Integration uses 4,096 deterministic midpoints of the half-normal rank: feasible seeds form an interval starting at zero, so absolute integration error is at most 0.0001221. On the nominal curve, the maximum difference to the pilot's exact normal-CDF inversion was 0.0001186. An independent diagnostic bank uses seed 2243001, 4,096 normal base trajectories, and 32 common uniform redraws per prefix. DKW bands apply simultaneously over thresholds because the feasible intervals are nested in seed magnitude. [Prefix bootstrap](results/paired_bootstrap.csv) resamples entire base paths with their 20 steps and all redraws, not 131,072 artificially independent observations. Probability-flow comparators transport CDF ranks, with the instantaneous retained clean estimate at positive k, and separately preserve the actual normal vs. forward-marginal initial law. No task rewards or C training runs entered A.

## Main measurement

| Step | Optimal safe reversal | Uniform safe reversal | Uniform sign stability | Minimum safe command radius p10 / p50 / p90 | Median paired path RMS at infimal safe radius |
|---:|---:|---:|---:|---:|---:|
| 0 | 100.00% | 30.50% | 49.98% | .390 / .390 / .390 | .640 |
| 8 | 66.31% | 8.09% | 69.83% | .579 / .883 / 1.248 | .636 |
| 11 | 17.82% | 1.30% | 86.16% | .872 / 1.557 / 2.164 | .636 |
| 14 | 0.00% | 0.00% | 94.76% | 1.645 / 3.002 / 4.037 | .636 |

Physical RMS measures displacement of the nine decoded vertices relative to the same base. At the infimal radius the route just touches the boundary (limit from the successful side), and the endpoint input is chosen as close to the original endpoint input as that box permits. These RMS values are **not** constrained to radius one, nor an independent minimum over all paths. The required *command* grows dramatically even where the required *output motion* barely changes. At step zero the infimal sign-reversal command is zero, yet switching still displaces the base path.

The nominal safe .75 and .25 sustained crossings are k8 and k11. Each is unchanged across the 95% simultaneous DKW crossing bounds. True crossing log-SNRs are bracketed by (-.72581,-.40135] and (.22522,.54302]; sampled-level width .94437, bracketed width [.62657,1.26883], versus total span 12.91492. This is localized by the one-third-span rule. There is no subsequent recovery above either threshold. Sign-only crossings are later (k11 and k14). Independent exact clean-posterior pair agreement crosses the chance-to-one midpoint .75 at k11 on the actual prefixes (.732 at k10; .769 at k11). [Both input laws](results/posterior.csv) are reported; conditioning on DDIM prefixes is a model diagnostic, not a random DDIM suffix.

## Controls and scope

| Native safe-reversal model or setting | Onset / end | Sampled log-SNR width |
|---|---|---:|
| Covariance-matched Gaussian | 7 / 9 | .639 |
| Multimodality only in endpoint | 7 / 9 | .639 |
| Route separation .75 | 8 / 11 | .944 |
| Route separation .90 | 9 / 12 | .962 |
| Native W=.5 / W=2 | 4 / 6, 12 / 14 | .801, .751 |
| Fixed-endpoint cosine K=8 / 40 / 96 | 3 / 4, 16 / 22, 37 / 51 | .817, .944, .882 |
| Equal log-SNR K=8 / 20 / 40 / 96 | 3 / 4, 8 / 9, 16 / 18, 37 / 43 | 1.845, .680, .662, .816 |
| Native-stride K=8 (changes start) | 3 / 4 | .769 |
| Rank-flow reference at 96 levels | 37 / 51 | .882 |
| Repository clamp/recomputed epsilon, K=20 | 8 / 11 | .944 |

Both initial laws give the same sampled crossings at K=96 for finite and flow maps. Clamp incidence on the baseline route reaches 36.5% for the clean estimate and 4.4% for recomputed epsilon across levels; the clipped test evaluates a clipped suffix, not an unclipped product. Endpoint-only multimodality has exactly the Gaussian route law by separability; it is a negative control for route commitment, not for landing precision. Standardized physical H=.25 and .5 are already below the .25 authority threshold at the first level (left-censored); W=1 kicks start below .75 and cross .25 at k10. The free-pass sensitivity cannot rescue an opposite-side route by definition. The physical box is equivalent under kick and absolute command reparameterization only *without* their respective native caps; with caps, intersections are reported in the timing table. No universal crossing independent of actuator or coordinate convention is supported.

The [coupled-output calibration](results/calibrated_authority.csv) uses 4,096 separate common path/direction pairs (seed 2243081), RMS over all nine vertices, and 41 scales per level. The native step-0 W=1 target is .53705. Only step-0 native attains it under the allowed caps (W≤1, H≤.5). Across native steps the largest minimum RMS is .43283, whereas the smallest maximum is .00686: even the across-step feasible range is empty. Absolute replacement at zero command is not generally a no-op. Do not compare purportedly equal-output controllers where no matching scale exists.

## Reproduction and files

From this directory, using Python with NumPy, SciPy, Matplotlib and PyTorch:

~~~text
python run.py
python validate.py
python test_a.py
~~~

[Curves](results/curves.csv) include all levels, command quantiles, intersections, Monte Carlo and integrated authority, and random-command rates (sign stability = one minus sign reversal rate). [Full radius-response table](results/radius_cdf.csv); [window summary](results/windows.csv); [calibration grid](results/calibration_curves.csv). Blank timing fields correspond to diagnostics not computed for that sensitivity. Window rows state censoring and whether discretization makes classification ambiguous. All execution and identity checks are separate from quadrature: [paired checks](results/execution_checks.csv) compare both nominal and clipped DDIM at all 20 steps against the repository executor and segment predicates, with 4,096 paired base trajectories per arm/level. Across 491,520 executions, zero sign or safe-reversal disagreements; maximum absolute coefficient discrepancy 4.0e-15.
