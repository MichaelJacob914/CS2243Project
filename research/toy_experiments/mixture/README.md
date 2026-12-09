# When can a denoising kick change the final sign?

**The intermediate optimum survives finite DDIM under a fixed physical displacement, but not under a fixed noise kick.** For the primary mixture and physical radius 0.02, optimizing the forward law gains only **0.0455 percentage points** over the noisiest endpoint. In 20-step DDIM the advantage is **0.0732 points**; choosing the better adjacent step instead of the optimum costs just **0.00138 points**. The analytical forward marginal is still unimodal at the alpha of either optimum; this is not a mode count for DDIM prefixes. The quantity that predicts rescue here is probability mass within the actuator's reach of zero—not a special instant at which a route is chosen.

![Physical and noise budgets: forward reference, finite prediction and paired observations](figures/budgets.png)

## Reading the denoising timeline: sampling step, training index, and alpha

**These are diffusion-time coordinates, not physical elapsed time.** Steering is performed at sampling input **`k`**, increasing from noisiest `k=0` to the last input `k=K-1`. Each `k` corresponds to a training diffusion index `t`, an actual cumulative signal coefficient `a = alpha_bar[t]`, and the log signal-to-noise ratio `logSNR = log(a/(1-a))`. More positive log-SNR means a cleaner input. The numbers are from the 100-level cosine schedule actually used in `src/kernel.py`, not a linear interpolation of step number.

For **20 DDIM inputs**, `t = 95 - 5*k`. Key landmarks:

| Sampling input `k` | Training index `t` | `a = alpha_bar[t]` | log-SNR | Meaning |
|---:|---:|---:|---:|---|
| 0 | 95 | 0.003881 | -5.548 | Noisiest sampled input; initial kick acts directly |
| 9 | 50 | 0.478265 | -0.087 | Earlier than analytic forward optimum |
| 10 | 45 | 0.556069 | 0.225 | Nearest scheduled level to forward-law infinitesimal optimum |
| **11** | **40** | **0.632516** | **0.543** | **Best finite-DDIM physical steering input** |
| 12 | 35 | 0.705753 | 0.875 | Stochastic DDPM midpoint heuristic |
| 13 | 30 | 0.774006 | 1.231 | Forward-law sign resolution first >50% on the discrete grid |
| 14 | 25 | 0.835621 | 1.626 | Forward-law mixture becomes bimodal on the discrete grid |
| 19 | 0 | 0.999369 | 7.367 | Last denoising input; there is still a final update to the action |

For **8 inputs**, `t = 84 - 12*k`, and the best physical input is `k=4`, `t=36`, `a=0.691449`. The full step-to-noise-level mapping for **both** grids is saved in [`results/schedule.csv`](results/schedule.csv) and is included as extra columns in the updated [`results/minimum_control.csv`](results/minimum_control.csv). The top axes of the step-based figures show training index `t` while the bottom axes show `k`.

**Analytical versus sampler optimum:** the infinitesimal optimum `a*=8/15=0.533333` is a continuously variable forward **marginal** noise level. It falls between the discrete `k=9` and `k=10` alpha values, closest to `k=10`. The observed finite-DDIM optimum at `k=11` has `a=0.632516`, **not** `a=0.533333`. This difference is not only a grid-rounding effect: the deterministic sampler's actual prefix distribution is not the exact forward marginal at that alpha. Therefore we compare the forward-law prediction and the independently inverted finite-DDIM prediction separately.

**Control units:** at `k=0`, a noise kick `w` is a physical input displacement `h=w`; for `k>0` a noise kick of size `w` moves the input by `h=sqrt(1-a_k) w`. As a result, “fixed physical h” and “fixed noise w” agree at `k=0` and diverge later.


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


## Minimum control required to switch the executable route

This analysis asks a different question from fixed-budget steering: **for a negative baseline final action, what is the smallest intervention that changes its executed sign to positive?** In this toy, this is a route switch in the observable command, *not* a reassignment of the latent generating label $B$. The minimum is an infimum (an arbitrarily small extra push makes the output strictly positive).

### Idealized forward law: a closed-form mean

At noise level $a$, the forward observation is a symmetric Gaussian mixture $Y_a\sim\tfrac12\mathcal N(-\mu_a,v_a)+\tfrac12\mathcal N(\mu_a,v_a)$, with $\mu_a=\sqrt a\,m$ and $v_a=1-a+a\tau^2$. For an odd, sign-preserving deterministic suffix, a negative input $y$ requires a directed physical displacement $h_{\min}(y)=-y$. Symmetry gives

$$
\begin{aligned}
\bar h_{\mathrm{forward}}(a)
&=\mathbb E[h_{\min}(Y_a)\mid Y_a<0]
=\mathbb E|Y_a|\\
&=\sqrt{\frac{2v_a}{\pi}}\exp\left(-\frac{\mu_a^2}{2v_a}\right)
+\mu_a\left[2\Phi\left(\frac{\mu_a}{\sqrt{v_a}}\right)-1\right].
\end{aligned}
$$

This uses the *forward marginal*, not the actual finite-DDIM prefix distribution.

### Actual finite-step DDIM: a one-dimensional exact integral

Let $Z_0\sim\mathcal N(0,1)$ and $T_k(Z_0)$ be the input to intervention step $k$ under the **unsteered** deterministic DDIM sampler. For the unclipped primary toy, $T_k$ is odd, increasing, and sign-preserving. Consequently,

$$
\bar h_k=\mathbb E[-T_k(Z_0)\mid Z_0<0]
=2\int_0^\infty T_k(z)\phi(z)\,dz.
$$

This integral is evaluated numerically by deterministic quadrature, not by a Monte Carlo mean. For the repository's additive noise kick, the physical input displacement is $h=c_kw$, where $c_0=1$ and $c_k=\sqrt{1-\alpha_k}$ for $k>0$. Therefore $\bar w_k=\bar h_k/c_k$. The clean/noise/action clamps do not change this analytical formula **provided the suffix remains sign-preserving**; the plotted reference is for the unclipped sampler.

### Radius needed to rescue a specified fraction

For $q\in(0,1)$, define $h_k(q)$ as the minimum *single fixed physical radius* that switches a fraction $q$ of **baseline-negative** samples, assuming a directed positive kick. As the intervention map is increasing,

$$
\Pr(h_{\min}\le h_k(q)\mid Z_0<0)=q,\qquad
h_k(q)=-T_k\left(\Phi^{-1}\left(\frac{1-q}{2}\right)\right),\quad
w_k(q)=\frac{h_k(q)}{c_k}.
$$

This is a conditional fraction of initially negative actions, **not** an unconditional reward gain: the corresponding population gain is $q/2$ for a balanced baseline. The quantiles are minimum fixed radii to cover each fraction, not the average control expended by an adaptive controller. The existing `results/radius_response.csv` encodes $h_k(q)$ and $w_k(q)$ on a 0–95% grid; `results/minimum_control.csv` adds the mean and 10/50/90% summaries for each timestep (20-step and 8-step grids).

![Mean minimum physical and noise-space control](figures/minimum_control_mean.png)

![Physical/noise radius needed to rescue 10%, 50%, and 90% of negative actions](figures/minimum_control_fraction.png)

| 20-step $k$ | Mean $h$ | Mean $w$ | $h_k(10\%)$ | $h_k(50\%)$ | $h_k(90\%)$ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.7979 | 0.7979 | 0.1257 | 0.6745 | 1.6449 |
| 11 | 0.7079 | 1.1677 | 0.1151 | 0.6113 | 1.4383 |
| 19 | 0.6774 | 26.9615 | 0.1424 | 0.6430 | 1.2486 |

**Interpretation.** The *mean* required physical control falls as denoising proceeds, but the radius needed to rescue the *easiest 10%* reaches a minimum near step 11 and then rises. The 90% rescue radius continues to decrease toward late steps. Thus, the preferred intervention time depends on **which portion of the population is reachable at the allowed budget**; the mean alone does not characterize the reward gain at a small fixed radius. In noise units, the cost rises sharply near the clean end because $c_k\to0$. Under the separate cap $w\le1$, a kick at step 19 can rescue only about **1.75%** of baseline-negative samples, compared with **68.27%** at step 0. These numbers concern minimum sign-switching control under the toy's one-shot intervention, not long-horizon robot success.

To recompute the mean and quantile summaries and figures within the original repository, run `python src/control_costs.py` from the `mixture/` folder. The script reuses the existing model, sampler predictor, and configuration without refitting any parameters.

## When does adaptive timing help?

All results below use the **unclipped 20-step DDIM maps**, the existing mixture parameters, one positive intervention, and reward 1 for a positive final sign. Timings are compared on the **same** initial normal Z; there is no resampling, secondary objective or penalty for selecting a step. Success gains are unconditional percentage points (pp) over the unsteered 50% baseline. Control costs instead condition on an initially negative action.

### One context, one budget: different quantile optima, no extra rescues

Write Tₖ(z) for the unsteered input at step k. The scalar maps are odd and strictly increasing: each unclipped DDIM update is a positive linear term plus a nonnegative multiple of the increasing posterior clean mean. The suffix preserves sign. A positive physical displacement hₖ thus rescues exactly the interval **Tₖ⁻¹(−hₖ) < Z < 0**. For fixed physical radius r, hₖ=r; for fixed noise radius r, hₖ=cₖr, where c₀=1 and cₖ=√(1−aₖ) otherwise. The positive direction and binary reward make using the full budget optimal. The intervals can change order with r, but **at any one budget** they have the same right endpoint. Their union is the largest interval. Thus even choosing k after seeing Z has exactly the best fixed success; different quantiles preferring different timings does not refute nesting at a single radius.

| Primary budget | Best fixed k | Best fixed gain (pp) | Z-aware gain (pp) | Adaptive headroom (pp) |
|---|---:|---:|---:|---:|
| Physical .02 | 11 | .8710 | .8710 | 0 |
| Physical .10 | 11 | 4.3480 | 4.3480 | 0 |
| Noise .02 | 0 | .7978 | .7978 | 0 |
| Noise .10 | 0 | 3.9828 | 3.9828 | 0 |

![Fixed-step gains and initial-noise oracle levels](figures/adaptive_binary.png)

### One context, individualized radius: saving effort without increasing coverage

Let x=−Z conditional on Z<0 (half-normal). The physical cost infimum at step k is Hₖ(x)=Tₖ(x); in noise units it is Hₖ(x)/cₖ. Exactly this much lands at zero; an arbitrarily small extra displacement achieves strict success. Here radii are **not capped**: the question is how much control would be required, not whether a bounded actuator can supply it. The fixed comparator minimizes **E[costₖ]**; the adaptive oracle observes x and pays **E[minₖ costₖ]**. The latter can improve when the cheapest step varies across actions, even if no extra actions are reachable at any one radius.

| Units | Fixed k | Fixed mean | Adaptive mean | Absolute saving | Relative saving |
|---|---:|---:|---:|---:|---:|
| Physical | 19 | .677413 | .655389 | .0220235 | 3.2511% |
| Noise | 0 | .797885 | .797885 | 0 | 0% |

Relative to always using k=19, the **0–10, 10–50, 50–90 and 90–100 percentile bands** contribute .001408, .018284, .002331 and zero to the overall mean physical saving (already weighted by bin mass). The middle-easy 10–50% band supplies **83.0%** of the saving; the hardest decile already prefers the best fixed step. The pointwise optimum moves from k=11 for the easiest actions to k=19 above about the 64th percentile. In noise units, the DDIM update from a to b increases the positive quantity y/√(1−a) by [√(b/(1−b))−√(a/(1−a))] times the positive clean estimate. This applies between input levels; the initial cost is x, even smaller than x/√(1−a₀). Consequently step 0 is cheapest for *every* negative base, and its mean cost is √(2/π).

![Individual physical and noise costs and the minimizing step by difficulty](figures/adaptive_cost.png)

### Two contexts: what is the information worth?

The context C selects the primary or held-out mixture with probability ½ each. At fixed **physical h=.10**, let g(C,k) be its unconditional finite-map reward gain. Before drawing Z, the selector sees either nothing, C, or a binary cue O. The cue reports C correctly with probability q in **each** context and is independent of Z conditional on C. Select one k, then generate the trajectory with the actual context's denoiser. The context oracle sees **no outcome or initial noise**. A common accuracy alone would not determine these values with arbitrary priors or asymmetric errors.

The no-information value is F=maxₖ E[g(C,k)]; independent randomization cannot improve it. The true-context value is S=E[maxₖ g(C,k)]. The cue value O(q) is the average of the two maxima over **all 20 steps** of q·g(reported,k)+(1−q)·g(other,k). Thus F≤O(q)≤S. The first inequality follows by ignoring the cue; for the second, even the best cue policy cannot beat each context's maximum. These are uplifts, not hindsight maxima across independent draws.

| Information before sampling | Steps for primary / held-out cue | Gain (pp) | Above fixed (pp) | Regret to true context (pp) |
|---|---|---:|---:|---:|
| None, or q=.50 | 13 / 13 | 4.46046 | 0 | .15700 |
| q=.75 | 12 / 15 | 4.48572 | .02526 | .13174 |
| q=.90 | 11 / 19 | 4.55616 | .09570 | .06130 |
| True context | 11 / 19 | 4.61746 | .15700 | 0 |

For either cue the expected step payoffs are straight lines in q. Intersecting every challenger with the best fixed step on both cue branches gives the first tie at **q=.5465653**. Only *above* that accuracy is there strictly positive value, assuming free observation and selection. Any nonzero selection cost must also be less than the accessible gain: even perfect information buys only about 1.57 extra successes per 1,000 draws. Identical contexts give zero headroom at every accuracy. The physical comparison does not cap noise kicks: k=19 requires w=3.980. Restricting to steps that can deliver the **same** h with w≤1 excludes k=19; the oracle then selects 11 / 18 and gains .14496 pp over fixed, with the same onset threshold. This is a feasibility restriction, not a smaller kick at the last step.

![Context-information value relative to the best global fixed step](figures/adaptive_context.png)

**Verification and reproduction.** Run `python src/adaptive.py`, `python src/plot_adaptive.py`, and `python -m pytest -q tests` from this directory. [Success intervals and regret](results/adaptive_binary.csv), [mean costs by step](results/adaptive_cost.csv), [quantile contributions](results/adaptive_cost_bins.csv), and [cue values and decisions](results/adaptive_context.csv) use no Monte Carlo. The half-normal integral is split at quantile boundaries and numerical changes of minimizing step, integrated with 48-point Gauss–Legendre rules out to ten standard deviations. [Validation](tests/test_adaptive.py) independently integrates actual repository trajectories with a 2,048-node rule, exercises the full steered sampler between every adjacent success threshold, and checks cue values against enumeration of all 400 policies. No GIF is needed: the three figures compare levels, costs and values, not temporal motion.

**Transfer to adaptive DSRL.** A useful selector needs both differing context payoffs and an observation good enough to change a decision at acceptable cost. Ranking steps differently for different quantiles, or merely predicting the context above chance, is not enough. These oracle values are specific to one intervention, known maps, an observable cue model and one sign reward. Multidimensional actions need not have nested rescue sets; partial observations, policy learning, future robot states and control costs change the comparison.

### Hidden context, observed initial noise: the cue becomes redundant here

Now draw the same initial Z used by the DDIM sampler **before** committing to a timestep. Z is independent of the equiprobable context C; it tells the selector nothing about which denoiser is active. It does, however, tell it which interventions can still succeed. Each information setting permits a single positive physical displacement h=.10, with no later observations or retries. A symmetric context cue has accuracy q in each context and is independent of Z given C. The selector knows the two maps, not the realized hidden context.

For Z<0 write x=−Z and rₛₖ=−Tₛₖ⁻¹(−h). Step k rescues context s iff 0<x<rₛₖ. Let Hₛₖ(x) denote this indicator and let **I** integrate over positive x with standard normal density (mass ½, **not** a normalized half-normal). Let **A** average contexts equally, and **Aₒ** average with posterior weights q and 1−q given cue o. Each cue has marginal probability ½. The following are exact **reward gains**; add ½ to obtain expected binary reward. Maxima use the allowed steps only.

| Selector observes | Exact gain | All steps, q=.75 (pp) | Unit cap, q=.75 (pp) |
|---|---|---:|---:|
| Neither | maxₖ A I Hₛₖ | 4.46046 | 4.46046 |
| Z only | I maxₖ A Hₛₖ(x) | 4.61746 | 4.60542 |
| Cue only | ½ Σₒ maxₖ Aₒ I Hₛₖ | 4.48572 | 4.48572 |
| Z and cue | ½ Σₒ I maxₖ Aₒ Hₛₖ(x) | 4.61746 | 4.60542 |

**Why one noise-only rule suffices.** In the primary context the largest endpoint is r(P,11)=.10920527827087646. The **same step** also rescues held-out bases up to .11341939, beyond that entire primary interval. Below the primary cutoff choose 11: both contexts succeed. Above it no step rescues the primary context, so choose the held-out winner, k=19 (endpoint .12280452), or k=18 under the unit cap (endpoint .12219644). Beyond the held-out endpoint neither can succeed. Positive bases already succeed. At the exact endpoints strict positivity matters for individual paths, but not for expected reward.

Thus one policy attains each context's best possible binary outcome **on the same draw**, without learning the context. Any switch threshold between the primary maximum and the held-out step-11 endpoint is equally good in expectation. The proposed .109205 is slightly *below* that range: interpreted literally, it loses ½[Φ(.10920527827087646)−Φ(.109205)] = **.00000552 pp** after conversion to percentage points. It reproduces 4.61746 pp to the stated precision, not as an exact identity. Using the inverse-map threshold removes that loss; e.g., .110 also lies safely inside the optimal range.

The unit-cap restriction keeps h unchanged and removes k=19, which requires w=3.980; it does **not** clip w or reduce the displacement. Z's value over neither input is **.15700 pp** unrestricted and **.14496 pp** under the cap. The cue's incremental value *after* Z is **zero for every q** in both cases. The earlier 54.66% threshold still applies to a selector that cannot see Z; it is not a threshold for the joint selector.

![Noise rescue endpoints and four information settings](figures/noise_information.png)

**Counterexample.** Nesting *within* each context is insufficient. On a two-step synthetic payoff table, keep the primary endpoints for steps 11 and 19 (.10920528 and .08769132) in one context and swap them in the other. This is not another DDIM fit. For magnitudes between the endpoints the contexts require opposite steps. Knowing Z reveals the conflict but cannot resolve it: the cue adds (q−½)[Φ(.10920528)−Φ(.08769132)] in probability, or **.21353 pp at q=.75**. What matters is whether the contexts have a common best action at each magnitude, not whether Z predicts the context.

**Reproduce:** run `python src/noise_information.py` before `python src/plot_adaptive.py`, then `python -m pytest -q tests`. [Endpoint and feasibility table](results/noise_information_radii.csv) and [four-setting gain curves](results/noise_information.csv) use exact normal masses between consecutive inverse-map thresholds, including the swapped control. The [trajectory tests](tests/test_noise_information.py) execute every allowed step in both contexts inside every distinct interval, including the narrow rounding discrepancy; they integrate the observed sign switches and compare against the analytical values. These are oracle values under known maps, not evidence that an adaptive DSRL controller learns this rule or that robot rescue sets share this geometry.

## Can a critical window predict the best steering time?

**A window location is not a sufficient statistic.** The full *exact Bayesian route-label* curve, measured at known noise levels, is sufficient to reconstruct the **forward** finite-radius gain in this specified mixture family. It is not a measurement of the **DDIM prefix** distribution. On both grids the simplest useful small-radius measurement was the empirical density of actual prefixes at zero. Neither density nor its analytical Jacobian equivalent remained sufficient at large physical radius.

![Exact route and sign resolution, empirical DDPM sign resolution, and steering-gain predictions](figures/timing_curves.png)

**Verification.** Write μ=√a m, v=1−a+aτ², c=1−τ², and A±=(h±μ)/√v. Integrating the forward mixture over (−h,0) gives (Φ(A−)+Φ(A+)−1)/2. For fixed h, differentiating gives the sum over ± of [c(h±μ)±vμ/a]φ(A±)/(4v³ᐟ²); compare interior zeros with both endpoints. A variable physical reach adds pₐ(h)h′(a). Symmetry gives gain = h pₐ(0)+h³ pₐ″(0)/6+O(h⁵), with pₐ″(0)/pₐ(0)=μ²/v²−1/v. The nondegenerate interior optimum shifts by O(h²) from (c−m²)/c²: **8/15**, .533404 and .535120 in the primary infinitesimal, .02 and .10 cases. The [tests](tests/test_timing_predictors.py) compare derivatives against finite differences of independent density integrals, including the noise-budget chain rule.

For exact route resolution R, put ρ=a m²/v. Given B=+1, the posterior mean is tanh(ρ+√ρ Z); its squared expectation G(ρ) also holds unconditionally by symmetry. G strictly increases: a lower-SNR binary Gaussian observation is obtained by adding independent noise to a higher-SNR observation after rescaling. Conditional expectation then strictly loses explained variance for a nonconstant posterior. Invert G **pointwise**, not at one window crossing. The finite gain needs h/√v=(h/m)√(ρ/a). Without a physical reference, rescaling signal *and* noise preserves R but changes the gain at fixed h. **In these known unit-noise coordinates m need not be supplied separately:** a/ρ=(1−a)/m²+aτ²/m². Two distinct positive levels suffice to identify the intercept 1/m² and slope; here all levels give an overdetermined check that recovers both mixture parameters. This is model identification from noiseless population moments—not a robust inverse of empirical DDPM sign fractions. The null has no route B. Its executable-sign resolution is not a substitute.

For the sampler let Jₖ=Tₖ′(0), J₀=1. A DDIM update has form Ay+C E[X|y], with A=√((1−b)/(1−a)), C=√b−A√a. The derivative of the clean estimate at zero is √a[τ²/v+(1−a)m²/v²]; multiplying step derivatives gives Jₖ. Change of variables gives prefix density φ(0)/Jₖ and the local score hₖφ(0)/Jₖ. This is exact only as a slope. The exact finite reward uses the entire interval: Φ(Tₖ⁻¹(hₖ))−½. For physical units hₖ=r; for noise units hₖ=r at k=0 and r√(1−aₖ) later. All claims here concern unclipped monotone sign-preserving maps and a directed kick at a known zero boundary.

**Frozen comparison.** All three models, both grids, both budget types, both original radii, plus one prespecified stress radius (1.0, one initial-noise SD in physical units). No margins were fit. The DDPM sign midpoint uses the existing nearest-log-SNR rule. The width-based timing proxy uses the **lower 10% endpoint** of Exp 14’s 10–90 window, not midpoint minus half-width (the window can be asymmetric). Exp 14’s actual width test compares bootstrap intervals, **not** timesteps: only primary K=8 passes; K=8 null has no independent null repeat. The onset proxy is not an Exp 14 controller. Exp 15’s frozen floor(plan midpoint in k)−1 is transferred to the common executable sign feature, not to an invented Gaussian mode label. Capped rules rank only feasible steps; for window targets choose the nearest feasible coordinate. Undefined targets stay missing.

The Gaussian-kernel density estimate uses just 4,096 unsteered calibration trajectories (seed 7221), shared across levels, bandwidth 1.06 × prefix SD × N⁻¹ᐟ⁵, and no reward data. The local predictor uses the analytic derivative instead. Full-curve reconstruction uses forward-model structure but no prefix samples. Inverse DDIM has the complete map and is a **reference oracle**, not an equally informed competitor. Frozen Exp 14 diagnostic samples are separate from the 32,768 held-out evaluation draws (seed 4123). Reward and regret in the table are deterministic; paired execution independently checked every rescue against its predicted initial-noise interval.

| Predictor | Exact winners / applicable small-budget cases | Mean regret (pp) | Worst regret (pp) |
|---|---:|---:|---:|
| DDPM sign midpoint | 2/24 | .558 | 1.772 |
| DDPM window onset | 0/24 | .305 | 1.271 |
| Exp 15 plan midpoint minus margin | 2/24 | .458 | 1.471 |
| Exact route curve → forward law | 12/16 | .0076 | .0940 |
| Empirical prefix density (original calibration seed 7221) | 24/24 | 0 | 0 |
| DDIM Jacobian | 24/24 | 0 | 0 |
| Finite-DDIM inverse (reference) | 24/24 | 0 | 0 |

Each case has equal weight here; cap off, radii .02/.10. The route method is inapplicable to the Gaussian null. Exact winner count can mislead: at primary K=20, physical .02, the midpoint picks k=12 and loses just **.00393 pp**; reconstruction picks k=10 and loses **.00138 pp**. The inverse optimum k=11 (t=40, a=.632516, log-SNR=.5430) gains .87101 pp. On that grid the Exp 15 margin selects k=11 for *both* .10 budgets: optimal physically, but **1.3442 pp** worse than k=0 in noise units. The budget changes the reachable mass, not the feature’s window.

![Per-case absolute regret for every predictor, model, grid and budget](figures/timing_regret.png)

**Where the local rule breaks.** At primary physical h=1, K=20, the local and KDE winners stay at 11 (gain 36.8726 pp); the inverse optimum moves to 19 (38.7462 pp): **1.8736 pp regret**, or **2.6661 pp** on K=8. Here the finite forward reconstruction selects the correct last step, showing what a nonlinear finite-radius model adds beyond a local density. It does not establish a general transfer guarantee. At h=1 the last step requires w≈39.8; with the optional unit noise cap only k=0 can deliver this h, so all defined rules tie by feasibility, not predictive skill. At physical .10 only the final input is excluded; fixed noise radii up to 1 are feasible throughout. The KDE result is for one calibration sample in a smooth scalar model, not a precision claim for a learned high-dimensional boundary.

[Every prediction](results/timing_predictors.csv) includes both cap settings, selected k/t/alpha/log-SNR, actual finite-map reward gain, cap eligibility, oracle and regret, empirical check and paired regret SE (probability units). [Per-step curves](results/timing_curves.csv) retain predicted gain magnitudes, Jacobian, empirical density, and feasibility. Run `python src/timing_predictors.py`, `python src/plot_timing_predictors.py`, and `python -m pytest -q tests`; no earlier output is overwritten. The exact curve is useful here because of a known generative family and known actuator; the comparison does not show that a measured robot critical window contains the same information.

### Sensitivity to density calibration

We repeated **only calibration**, using independent seeds 31000–31019. Within each seed the four sizes use nested initial draws, shared across steps and models; cases are paired, not independent replications. The bandwidth rule, held-out cases and stored inverse-DDIM rewards were unchanged. The table averages the same 24 equally weighted, uncapped small-budget cases per seed. SD is **between seeds**, not a standard error on reward. Regret is the exact loss in success probability, in percentage points.

| Calibration size | Exact step, mean ± SD (%) | Mean regret ± SD (pp) | Worst individual regret (pp) | Mean absolute relative density error (%) |
|---:|---:|---:|---:|---:|
| 256 | 87.08 ± 6.33 | .003114 ± .001794 | .06549 | 7.64 |
| 512 | 91.25 ± 6.88 | .001816 ± .001870 | .06549 | 5.09 |
| 1,024 | 97.92 ± 4.58 | .000354 ± .000979 | .06549 | 4.47 |
| 4,096 | 100 ± 0 | 0 ± 0 | 0 | 1.96 |

Density error compares KDE with the exact prefix density φ(0)/T′ₖ(0), averaging over eligible steps within each case. The exact-density rule wins all 24 cases. Every small-budget KDE miss picked **one step late**, only for primary physical control: 12 instead of 11 on the 20-step grid (loss .00393/.01871 pp at .02/.10), or 5 instead of 4 on the 8-step grid (.01377/.06549 pp). No seed missed a small-budget held-out, null, or noise-space optimum. The unit cap gave the same small-budget accuracy and regrets against its own oracle. Thus estimation error can reverse a shallow ranking; even the worst miss costs less than one expected success per thousand trials. At 4,096 the original perfect result replicated on all 20 seeds, not a guarantee for other calibration samples or boundaries.

In contrast, at **uncapped physical radius 1**, every seed missed both primary optima. At 4,096 all matched the analytical local rule, losing 1.874/2.666 pp (20/8 steps). More accurate boundary density does not recover finite-interval mass. With the cap only one physical step is feasible at radius 1.

![Small-budget exact-step accuracy and exact regret by calibration size; shading spans seed means](figures/density_robustness.png)

From this directory run `python src/density_robustness.py` using the saved [timing curves](results/timing_curves.csv). [Per-seed decisions](results/density_robustness.csv) include the analytical local choice, its finite-budget regret and density errors; [aggregate summaries](results/density_robustness_summary.csv) separate small/stress budgets and cap menus. CSV regrets are probability differences, not pp.

## Interpretation and limits

This toy supports a **sufficient mechanism** for an intermediate timing preference: narrowing can initially raise density near zero before component separation lowers it. It weakens the claim that a critical-window midpoint generally prescribes effective steering. It does not establish that a midpoint is never useful, nor that multimodality is required, nor that transport robot results are caused by this mechanism. Here an odd scalar decoder preserves sign, so suffix amplification cancels from the crossing calculation for a fixed physical kick. Long-horizon robot success depends on multidimensional actions, constraints, later observations and future control; those need not reduce to crossing one known boundary. A different reward or intervention site breaks the identity. Only the Gaussian-mixture experiment and its matched null are included.

