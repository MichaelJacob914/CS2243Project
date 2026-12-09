# Oracle pilot: when can an intermediate step actually help?

**Decision: proceed with A and a narrowly scoped C; do not launch the full B sweep on the nominal task as evidence for a generic intermediate advantage.** A bounded replacement really does lose safe route-reversal authority. At 20 DDIM steps the nominal hard landing, however, is *impossible* at initial replacement even with perfect control. Two initially reachable tasks score 100% at step 0. Harder, strictly out-of-range tasks retain an intermediate advantage under exact transport, but that establishes a different mechanism: the retained prefix shifts the reachable set. It does not establish better learnability or preferential preservation of task-relevant structure.

## Design and endpoint check

One frozen policy, no learned models: the [approved two-coefficient decoder and geometry](../../toy_experiments_critical_window_redesign.md), \(\rho=.75\), independent route/landing coordinates of unit variance, eight piecewise-linear planar moves. Success requires commanded side \(D R > r_* = .35/(.8\cdot .75)=7/12\) and \(|.25E-g|\le .05\). Touching the obstacle fails; touching the aperture edge succeeds. We checked the decoded segments against the *entire closed rectangle*, independently of these two coefficient inequalities. No free pass, repeated intervention, learned controller or selection over samples.

Before computing curves we fixed \(|g|=.10,.25,.29,.30,.31,.35\), both signs and route requests; the nominal task weights .10 and .30 equally. Native absolute replacement uses the **closed** command box \(W=1\); physical comparisons cap displacement from the actual input at \(H=.25,.5\) per coefficient at **all** steps. Physical units here are coefficient-latent units, not meters. These are matched across time, not calibrated to equal output RMS or identical to the native feasible set. The grids use the original cosine cumulative alphas at rounded equally spaced DDPM indices from 95 to 0, inclusive, followed by the clean transition. The 20-step grid is native transport; the 8-step comparison deliberately does **not** change the starting level to 84.

**Analytical check first.** For \(E\sim N(0,1)\), clean and noise estimates at input \(y\) are \(\sqrt a\,y\) and \(\sqrt{1-a}\,y\). A DDIM update from \(a\) to \(b\) multiplies by \(\sqrt{ab}+\sqrt{(1-a)(1-b)}=\cos(\theta_a-\theta_b)<1\), where \(\theta_a=\arccos\sqrt a\). Write \(J_k\) for the product through the suffix. Step 0 replaces the whole input; its maximal absolute landing height is \(.25J_0W\). Hence a target is reachable iff \(|g|\le .05+.25J_0W\), provided the route command can clear the obstacle (it can on every tested grid). This is an all-seeds-or-no-seeds ceiling, not a small reduction in exploration probability.

| K | Maximum initial landing height | Largest initially reachable target center |
|---:|---:|---:|
| 8 | .213269 | .263269 |
| 20 | .235847 | .285847 |
| 40 | .242686 | .292686 |
| 96 | .247043 | .297043 |

The product and a saturated command through the **actual sampler** agreed within \(10^{-12}\) coefficient units on each grid. At K=20 the aperture for +.30 starts at +.25, leaving a .014153 gap beyond maximum reach. The negative target is symmetric.

## Oracle and execution checks

At step \(k>0\) the native reachable input is the box centered at \(c_k=\sqrt{a_k}\hat X_{0,k-1}\) with half-width \(h=\sqrt{1-a_k}W\); at 0 use center zero and width W. Physical boxes instead center at the unsteered prefix with width H. Convert their chosen input back to absolute replacement for execution. The exact route epsilon uses the posterior responsibilities of the symmetric two-Gaussian mixture; the endpoint uses Gaussian epsilon. Let \(t_k=F_{k,R}^{-1}(r_*)\), where \(F_{k,R}\) is the increasing odd finite-DDIM suffix. For a positive request, safe route success is feasible iff the route center \(C_R(z_R)>t_k-h\). Invert its monotone seed map and integrate the normal tail to obtain \(P_R\) (handle the constant step-0 center directly). By symmetry safe **reversal** of the base sign has probability \(Q_k=\max(0,2P_R-1)\): if the cutoff is negative, the eligible wrong-side seeds lie between it and zero; if positive, none reverse. Q is an authority ceiling, **not** the chance a random intervention switches routes.

The endpoint center is linear in its independent seed, \(C_E=\beta_k z_E\). For native \(k>0\), \(\beta_k=\sqrt{a_k a_{k-1}}\prod_{j<k-1}J_{j:j+1}\); physically it is the entire prefix product. Feasibility is the event
\[
(g-.05)/(.25J_k)-h\ \le C_E\le\ (g+.05)/(.25J_k)+h .
\]
Normal CDF subtraction gives \(P_E\); joint ceiling \(U_k=P_R P_E\) **per task**, then average over tasks. The constructive controller maximizes signed route margin and chooses a landing from the aperture/box intersection if possible. No fitting, privileged future noise, or stochastic search is needed.

[Implementation and reproduction script](./pilot.py) uses the existing [schedule adapter](../mixture/src/kernel.py) and calls the unchanged [repository sampler](../../../adsrl/sampler.py). Independent NumPy prefix/suffix calculations versus float64 PyTorch execution: **133,632** paired path/condition comparisons (256 shared seeds, balanced in expectation by random signs, six targets, three arms, every k at K=20 and first/middle/last at the other K). Zero route or aperture predicate mismatches; largest coefficient error \(5.33\times10^{-15}\). Counts are comparisons, not independent trajectories. Population values below are from scalar inverse maps and CDFs, not estimated from those checks. Separately, 32,768 paired seed/task-sign draws check best-minus-endpoint contrasts; [optima and paired lower 95% bounds](./optima.csv), [all per-level factors and Q](./curves.csv), [execution errors](./checks.csv). The optimum was calculated independently of those sampled contrasts. Tables use the first maximizer in a tie; only noise levels, not k indices, compare across grids.

## Results

**Native replacement, K=20.** Values are percentages; gains are percentage points. Q and the route and endpoint factors are evaluated at the winning k. A gain of zero against initial means no intermediate advantage.

| abs(g) | best k | Q | route | endpoint | initial U | best U | last U | gain/initial | gain/last |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 6.20 | 0.00 | 93.80 |
| 0.25 | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 3.89 | 0.00 | 96.11 |
| 0.29 | 6 | 98.49 | 99.25 | 26.53 | 0.00 | 26.33 | 3.22 | 26.33 | 23.11 |
| 0.3 | 7 | 86.64 | 93.32 | 22.22 | 0.00 | 20.73 | 3.05 | 20.73 | 17.68 |
| 0.31 | 7 | 86.64 | 93.32 | 18.10 | 0.00 | 16.89 | 2.89 | 16.89 | 14.00 |
| 0.35 | 10 | 30.15 | 65.07 | 12.90 | 0.00 | 8.39 | 2.29 | 8.39 | 6.11 |

The nominal population rises from 50.00% to **59.81% at k=6**, then falls to 4.63%. At .30, k=7, 93.32% can take the requested safe route but only 22.22% can land correctly. At k=10 landing feasibility actually rises to 23.53%, yet route feasibility drops to 65.07%. Thus the late decline here is not a declining landing probability alone. Conversely, an initially reachable aperture leaves no possible improvement over 100%.

**Physical displacement matched across steps, K=20.** Cells give best k; best success (%); gain over initial / last (pp). The same canonical physical box can be expressed as either a kick or replacement after recentering. It need not fit the original noise cap.

| abs(g) | H=.25 | H=.50 |
|---:|---:|---:|
| 0.1 | 7; 14.73; +0.18 / +0.34 | 7; 26.81; +0.40 / +2.49 |
| 0.25 | 8; 9.50; +0.12 / +0.21 | 7; 18.03; +0.31 / +1.61 |
| 0.29 | 8; 7.93; +0.11 / +0.17 | 7; 15.30; +0.27 / +1.35 |
| 0.3 | 8; 7.55; +0.10 / +0.16 | 7; 14.63; +0.26 / +1.28 |
| 0.31 | 8; 7.17; +0.10 / +0.15 | 7; 13.97; +0.26 / +1.22 |
| 0.35 | 8; 5.75; +0.08 / +0.12 | 7; 11.43; +0.22 / +0.98 |

The nominal 20-step gains over initial shrink to **.14 and .33 pp**, below the proposal's 2 pp materiality threshold. This is a different actuator comparison; it does not prove a universal strength-normalized optimum. For example .30 at H=.50 has \(P_R=.5452,\ P_E=.2684,\ Q=.0903\) at its best step. Wrong-side safe reversal and ordinary requested-side feasibility are very different.

![Authority, task ceilings, refinement and the route/landing decomposition](./pilot.png)

**A: an operational window, not a reward deadline.** Use the proposal's first sustained .75 and .25 downward crossings. Native K=8/20/40/96 gives onset/end k=3/4, 8/11, 16/22, 37/51. At K=20 the crossings are bracketed in log-SNR by [−.73,−.40] and [.23,.54]; even the conservative outer span 1.27 is below one third of the 12.91 measured span. Q falls from 1 initially to .663 at k=8, .178 at 11 and zero by 14. The refined grid and exact-flow reference give similar crossings. But a [covariance-matched unimodal route](./gaussian_control.csv) **also** has a localized window (K=20: 7/9). The existence of a window alone therefore cannot diagnose a discrete semantic decision. Physical H=.25 has Q=0 throughout; H=.50 never exceeds .093 on the primary grid. These are low authority **from the outset**, not windows centered at k=0.

Using the independent 5 pp sustained reward-loss rule on the exact native K=20 ceilings, first loss occurs at k=7, 4, 9, 10, 12, 18 in increasing target order; k=8 on the nominal mix. The same A window can anticipate the middle cases but not all targets. At .35 the entire reward peak is only 8.39%, so an absolute loss of 5 pp requires a particularly large relative decline. This is a within-toy oracle check, not validation on held-out robot tasks.

**Refinement: best-minus-initial native gain (pp).** Two analytic controls matter. “Fixed-tail” transports marginal quantile ranks exactly *between noisy levels*, starts with the same normal seed at the same first alpha, then keeps the last discrete DDIM update. “Flow” also transports exactly to clean time. For the route, pull the target CDF rank back to the chosen level; for replacement at positive levels use the limiting \(\sqrt a\,E[X_0\mid y]\) center. Both references search the same 96 intervention levels, not a continuum of candidate times.

| Grid/reference | .29 | .30 | .31 | .35 | nominal .10/.30 |
|---|---:|---:|---:|---:|---:|
| 8 | 13.81 | 10.84 | 9.16 | 4.97 | 1.52 |
| 20 | 26.33 | 20.73 | 16.89 | 8.39 | 9.81 |
| 40 | 0.00 | 25.17 | 20.24 | 9.84 | 12.17 |
| 96 | 0.00 | 27.73 | 22.37 | 10.77 | 13.82 |
| fixed-tail | 0.00 | 30.41 | 23.95 | 11.48 | 15.20 |
| flow | 0.00 | 0.00 | 23.99 | 11.50 | 0.00 |

- **.10 and .25:** initial wins on every grid. **.29:** changes from unreachable to fully reachable between 20 and 40 steps. Its coarse advantage does not survive refinement.
- **.30 is a singular boundary case.** Even with infinitesimal interior steps, retaining the final DDIM hop leaves \(J_0=\sqrt{a_{\rm last}}<1\); the target stays just out of reach. Exact clean-time flow instead gives \(J_0=1\): the command \(w_E=1\) touches the *closed* aperture and makes initial success 100%. Increasing K alone need not gradually erase a binary-ceiling artifact. An open actuator box (e.g., a strictly tanh-squashed actor), strict landing tolerance or tiny task-coordinate error changes this equality case. Do not use it as evidence of robustness or assume an actor can realize a boundary-only oracle.
- **.31 and .35:** even exact clean transport cannot hit them initially. A nonzero retained landing center makes some paths feasible while safe route edits remain possible. Their intermediate gains exceed 2 pp over **both** endpoints on every grid and under exact flow, with positive paired lower bounds. These are genuine *native bounded-replacement* advantages for strictly out-of-range goals; not advantages over initial steering when it already has adequate reach. No native initially fully reachable task showed an intermediate advantage, and no material gain on the primary grid survived the matched physical controls. The original nominal mix even misses the 2 pp best-over-initial criterion at K=8.

## Go/no-go and scope

**Go for A** as an actuator- and radius-specific diagnostic, with the Gaussian null displayed beside the mixture. **Restrict B** to the reachability decomposition and inside/boundary/outside contrasts; the observed ceiling gains do not justify a broad sweep to claim preservation of good baseline structure. We did not perform the retained-endpoint ablations, output-RMS calibration, actor fitting or closed-loop experiments. **C remains scientifically justified as a separate question**, not as a conclusion. The A-only pre-window rule selects k=2 at K=20. On the nominal tasks \(U_0=.5000,\ U_2=.5026\): a useful near-equal-ceiling pair for testing speed. Verify an attainable common target below both, with margin above the untrained baseline and a feasible actor witness, before interpreting training speed. The [updated C plan](../../toy_experiments_critical_window_redesign.md) makes this pair primary and all-step thresholding secondary. No controller was trained and C was not started.

To reproduce: run the [pilot script](./pilot.py) with the [mixture dependencies](../mixture/requirements.txt); it regenerates the numerical CSVs and four-panel figure beside it.
