# When can a denoising kick change the final sign?

**The intermediate optimum survives finite DDIM under a fixed physical displacement, but not under a fixed noise kick.** For the primary mixture and physical radius 0.02, optimizing the forward law gains only **0.0455 percentage points** over the noisiest endpoint. In 20-step DDIM the advantage is **0.0732 points**; choosing the better adjacent step instead of the optimum costs just **0.00138 points**. The analytical forward marginal is still unimodal at the alpha of either optimum; this is not a mode count for DDIM prefixes. The quantity that predicts rescue here is probability mass within the actuator's reach of zero—not a special instant at which a route is chosen.

![Physical and noise budgets: forward reference, finite prediction and paired observations](figures/budgets.png)

## What is established analytically?

Let the latent route be an equiprobable sign B, the executed command be X=mB+τZ, and the observation be Y=√a X+√(1−a) ε, with independent standard normals. The reward is **1 for a positive final command, 0 otherwise**, not agreement with B. Clean route labels can remain uncertain even when the command sign is known.

Write u=√a m and v=1−a+aτ². The two conditional densities are N(±u,v); their average is the noisy density. The posterior probability of B=+1 is logistic(2uy/v). The score is (u tanh(uy/v)−y)/v, the noise estimate is minus √(1−a) times the score, and the clean estimate is the posterior mean. Conditional on B and y the clean posterior has mean √a τ²y/v + Bm(1−a)/v and variance τ²(1−a)/v. Averaging its positive-tail probabilities over B gives the executable sign probability. [Exact law and quadrature](src/law.py) evaluate these quantities directly.

For any odd sign-preserving suffix, a positive input displacement h changes the reward **exactly on −h<Y<0** (continuous boundary; zero has probability zero). Unconditional improvement is F(0)−F(−h); conditional rescue among negative baselines is twice that. For small h the leading term is h times the boundary density. With c=1−τ², the log-density derivative at zero with respect to a is (cv−m²)/(2v²). For m²=.45, τ²=.25 the **density** peaks at a=8/15; it is not the exact optimum for every finite h.

| Physical h | Exact finite-radius best a | Improvement at best (pp) | Best minus a=0 (pp) | Best minus a=1 (pp) |
|---:|---:|---:|---:|---:|
| .02 | .533404 | .84329 | .04546 | .19436 |
| .10 | .535120 | 4.20971 | .22693 | .94865 |

At 8/15 the squared separation u²/v is 0.4; two modes require **u²/v>1**, or a>5/6. Under a continuous fixed noise kick w the radius is √(1−a)w. Both finite-radius curves now favor a=0. The exact CDF, not a simulated maximum, determines these contrasts. [Continuous optima including the controls](results/continuous.csv).

## Finite-sampler prediction versus execution

The adapter supplies the exact epsilon to the **unchanged** [repository DDIM sampler](../../../adsrl/sampler.py). The [schedule adapter and independent inverse calculation](src/kernel.py) use the pinned [DPPO schedule](https://github.com/ajwagen/dppo-dsrl/blob/86ce51834055c02f9013e60dd4c4275606d82df7/model/diffusion/sampling.py) and [grid/defaults](https://github.com/ajwagen/dppo-dsrl/blob/86ce51834055c02f9013e60dd4c4275606d82df7/model/diffusion/diffusion.py): 100 cosine betas, offset .008, beta cap .999, float32 cumulative alphas. We evaluate the oracle and trajectories in double precision. Step k counts from the noisiest input: t=95−5k for K=20 and 84−12k for K=8. The latter changes the first input alpha as well as discretization. The last transition targets alpha 1. Initial noise is N(0,1), **not** a sample from the forward law at the first alpha.

At k=0 additive steering changes the initial noise by w; later it adds w to the preceding implied epsilon, changing the step input by h=√(1−a)w. Absolute replacement instead discards the implied epsilon (or the entire initial noise at k=0). Zero **kick** reproduces the baseline bit for bit; zero replacement does not. This is input steering, not the post-update gradient in [guidance](../../../adsrl/guidance.py).

**Which displacements are feasible?** A fixed physical displacement adds the same h to the input at every step, without imposing a noise cap. A fixed noise kick holds w constant instead. Under the calibration bound 0≤w≤1, the largest attainable h is 1 at k=0 and √(1−a) thereafter. Both fixed noise kicks (.02 and .10) fit at every step. Physical h=.02 also fits on both grids, including the last input (w=.796). Physical h=.10 fits **except at k=19 of 20 and k=7 of 8**: each requires w=3.980, whereas w=1 moves the input only .0251. This feasibility check depends on the schedule, not on the mixture or clipping. Last-step .10 physical gains and regrets retain the requested displacement; they are not outcomes of a bounded noise actuator. On the continuous forward reference the condition is h≤√(1−a); at a=1 no nonzero physical displacement is attainable via a finite noise kick.

For an unclipped step from a to b, DDIM takes a positive multiple of y plus a nonnegative multiple of the increasing posterior clean mean. Thus its sign boundary stays at zero. Invert the independently implemented NumPy prefix map Tₖ at −h: the finite prediction is ½−Φ(Tₖ⁻¹(−h)). Clamps can flatten the tails, so we also test monotonicity and sign preservation with clamps, and check classification on individual trajectories. An exact denoiser need not transport forward marginals exactly.

**Unclipped primary results.** Gain and regret below are exact finite-map probabilities expressed in percentage points. Regret is the difference from the best step on that same grid; “neighbor” is the better adjacent step.

| Steps | Budget | Best k | Gain (pp) | Regret: k=0 / last / neighbor (pp) |
|---:|---|---:|---:|---:|
| 20 | physical .02 | 11 | .8710 | .0732 / .1753 / .00138 |
| 20 | physical .10 | 11 | 4.3480 | .3652 / .8541 / .00739 |
| 20 | noise .02 | 0 | .7978 | 0 / .7804 / .00428 |
| 20 | noise .10 | 0 | 3.9828 | 0 / 3.8954 / .02128 |
| 8 | physical .02 | 4 | .9029 | .1051 / .1465 / .01377 |
| 8 | physical .10 | 4 | 4.5068 | .5240 / .7113 / .06549 |

On the 20-step forward grid the physical optimum is k=10; using actual DDIM prefixes shifts it to k=11 (a=.6325). The 8-step noise optimum remains k=0. Under the **preselected held-out separation** (m²=.20, τ²=.50, same total variance .70), the physical optimum moves to the clean endpoint in the forward law and to the last DDIM input on both grids. At h=.02 its 20-step gain is .9795 pp. The variance-matched Gaussian likewise favors the last step physically and the first in noise units. No parameters were adjusted to recover an interior peak.

**Empirical check.** The 32,768 IID initial normals are shared by baseline, all timings, budgets and arms. Every sampled sign change matched its independently predicted initial-noise interval, including the clamped controls. At K=20, k=11, empirical physical gains are .8575 pp (SE .0513) and 4.2755 pp (SE .1127) for .02 and .10. These level uncertainties are not the uncertainty of a difference: since the rescue intervals are nested, the paired SE for a contrast of size d in probability units is √[d(1−d)/N]. For .02, best minus k=0 has paired SE .0149 pp; the better-neighbor gap corresponds to **less than one expected differing trajectory**. The inverse result is numerically distinct, not a practically sharp window. In the budget figure each bar is ±1.96 times the pointwise Monte Carlo SE of a gain versus its paired unsteered baseline, calculated from the finite-map switch probability. It is neither a paired interval for two timings nor a simultaneous band. Do not use overlap of these bars to assess best-versus-first or neighbor differences.

**Clipping and matched controls.** We separate no clamps, the [Exp 14 toy](../../../scripts/exp14/toy.py) clean clamp ±1 (epsilon recomputed), and the [sampler test](../../../tests/test_sampler.py) stress configuration with additional epsilon ±2 and final action ±1. Fixed physical/noise optima and gains are unchanged to displayed precision; these intervals are local to zero. This does not make clipping irrelevant: at the .05 matched-RMS setting, about 23% of early-steered actions sit at the clean/action limit. No input Gaussian is truncated.

With 4,096 independent calibration draws, solve for w giving RMS(final steered − final baseline)=.05, constrained to 0≤w≤1. Do not match rewards. In the unclipped primary arm, evaluation RMS is .04995, .04996 and .05000 at k=0,11,18, yet predicted gains are 2.446, 2.379 and 1.812 pp. Required w increases from .0614 to .0902 to .4816. Step 19 cannot attain the target: even w=1 gives RMS .0251 (.0222 with clean clipping). Early calibrated scores are nearly tied; the estimated calibration strengths are not population constants. [Per-step data](results/steering.csv) include feasible radii, achieved global and near-boundary RMS (|base action|<.1), saturation frequency, predictions, measurements and SEs. Failed targets remain NaN.

## Formation, commitment and effectiveness are different measurements

![Posterior, stochastic resolution and deterministic openness](figures/diagnostics.png)

**Formation.** Posterior entropy is the integral of binary entropy (nats). Exact resolved fraction for a balanced ±1 feature is E[E(feature|Y)²]. In the Gaussian null, two independent posterior redraws have correlation r=aL/(1−a+aL), L=.70. The sign resolution is **2 arcsin(r)/π**, not r (linear resolution), nor sign agreement probability. We use the known population moments rather than estimating a null from evaluation data; there is no Gaussian route label.

**Finite diagnostic.** Both mixture and null use the same sign, the same grid and the same [Exp 14 regeneration and estimators](../../../scripts/exp14/measure.py). Generate clean points with the unclamped ancestral DDPM; forward-noise each with common noise across levels; regenerate 24 stochastic completions per point, using Exp 14's fixed reverse variance rather than exact conditional redraws. The between-point variance of sign means is corrected by subtracting within-point variance divided by 24. For deterministic openness, either forward-noise a fixed DDIM final action (“plan”), or replace noise at its actual prefix (“steer”). Divide mean within-base sign variance by the known unconditional ±1 variance, **one**. These are not complements of DDPM resolution. Use 1,024 bases; resample bases jointly over levels for 200 bootstrap replicates of resolution. Open-fraction SEs are across bases.

Use [Exp 14's envelope average and interpolation](../../../scripts/exp14/windows.py) for 10/50/90 crossings in **log-SNR**; width is 90 minus 10. For falling open fractions use 1−open. [Raw curves](results/diagnostics.csv) and [crossings, censoring and bootstrap intervals](results/windows.csv) are retained without filling missing values.

| 20-step feature | Midpoint (log-SNR) | 10–90 width |
|---|---:|---:|
| Primary generating B, forward posterior | 1.280 | missing 90% |
| Primary executable sign, forward posterior | .900 | 5.594 |
| Gaussian executable sign, forward posterior | 1.238 | 6.266 |
| Primary sign, finite DDPM | .853 | 5.374 |
| Gaussian sign, finite DDPM | 1.164 | 5.855 |
| Independent repeat, Gaussian sign, finite DDPM | 1.251 | 5.947 |
| Primary DDIM openness: re-noised plan / actual prefix | .938 / 1.333 | 5.387 / 4.191 |

The 95% percentile interval for the primary DDPM width, recomputed across whole bootstrap curves, is [5.11,5.67], versus [5.63,6.26] for the null: **not separated** under Exp 14's strict non-overlap criterion. The Gaussian shows a window without any generating-route decision. For the held-out mixture even the forward posterior's 50% generating-component crossing is missing. At the alpha of the primary physical DDIM optimum (k=11), the **forward posterior** gives sign resolution .423, B resolution .371 and B entropy .479 nats. The forward sign resolution first exceeds 50% at k=13; the forward marginal first has two modes at k=14. These are not measurements on deterministic DDIM trajectories: a given prefix fixes its unperturbed final sign. No transition in the number of DDIM prefix modes was estimated.

**Prediction comparison.** Round the stochastic DDPM resolved midpoint to the nearest measured log-SNR: k=12. It costs only .00393 pp at physical .02, but .3275 pp at noise .02; at .10 these regrets are .0187 and 1.632 pp. The steer-open midpoint chooses k=13, costing 1.948 pp at noise .10. The same formation statistic cannot follow a change of actuator units. On the 8-step grid the resolved midpoint *does* select the physical optimum; on the held-out 20-step grid it selects k=13 instead of 19. In the primary 20-step arm the simple local predictor h times prefix density picks the exact winner for all four fixed budgets. Maximum observed RMS response per unit noise kick picks k=0, right for noise and wrong for physical budgets. The exact reachable interval gives the reward curve itself, not an independent learned predictor. [All rule regrets and endpoint comparisons](results/comparisons.csv).

**Commitment.** For these positive kicks the optimal rescue at a given allowable radius uses its full radius. Define commitment as the first step after which conditional rescue stays below 10% (including that step). For both fixed radii and units it is already k=0 in the primary arm: even the peak .10 physical gain rescues only 8.70% of negative bases. This is low reach throughout, not evidence of an abrupt lock-in. [Full radius-response curves](results/radius_response.csv) give the physical and noise radii required for 0–95% rescue at each 20-step input, by inverting conditional normal quantiles rather than fitting a threshold.

## Visual explanations

![Evolution of densities and posterior sign resolution](videos/formation.gif)

Forward component contributions sum to the mixture. The Gaussian is the matched forward null. The dotted curve is a density estimate from transported systematic normal quantiles, not an independent forward draw. Only the dotted density represents actual DDIM prefixes. The sign-resolution and mode annotations describe the forward law; neither is inferred from the dotted curve. These are distributions, not individual paths.

![Paired actual DDIM trajectories for three initial conditions](videos/trajectories.gif)

All four curves in a panel share one initial noise. The three fixed illustrative inputs (−.12, −.095, −.05) bracket the .10 displacement scale to show failure, timing-dependent rescue and easy rescue. They are **not a random sample or evidence of a success rate**. The k=19 example is a physical intervention requiring w=3.980, outside the calibration bound. Dots show the input just after the kick; these paths use the repository step operator, checked against full steered execution.

![Different feasible displacements under equal versus noise-scaled radii](videos/budgets.gif)

The cursor synchronizes the two budget definitions on the same input grid. Nothing about the denoiser or the baseline changes. Use the tables and inverse calculation, not the animation, to judge small differences.

## Reproduction

From this directory, with Python 3.12 and the repository sources in their original relative locations:

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
python src/study.py
python src/compare.py
python src/visualize.py
```

[Configuration](config.json) fixes both separations, grids, actuator budgets, seeds, and sample sizes. All computations are CPU-only. The study stops on any disagreement in individual sign switches or on a five-SE aggregate discrepancy. The tests also integrate the joint density, independently check posterior/score identities, simulate forward sign switches, compare prefix maps, exercise zero replacement versus zero kick and test clipped monotonicity. No training, robot checkpoints, or DPPO submodule installation is required.

## Interpretation and limits

This toy supports a **sufficient mechanism** for an intermediate timing preference: narrowing can initially raise density near zero before component separation lowers it. It weakens the claim that a critical-window midpoint generally prescribes effective steering. It does not establish that a midpoint is never useful, nor that multimodality is required, nor that transport robot results are caused by this mechanism. Here an odd scalar decoder preserves sign, so suffix amplification cancels from the crossing calculation for a fixed physical kick. Long-horizon robot success depends on multidimensional actions, constraints, later observations and future control; those need not reduce to crossing one known boundary. A different reward or intervention site breaks the identity. Only the Gaussian-mixture experiment and its matched null are included.

