# CS2243 toy studies — 2. Results

**Companion documents:** [1. Experimental setups](01_EXPERIMENTAL_SETUPS.md) · [3. Interpretation](03_INTERPRETATION.md)

**How to read the numbers.** Percentages are success probabilities; **pp** means *percentage points* (60% minus 50% = +10 pp). `k` is the **sampling-input step** counted from noise (`k=0`), not a training diffusion index. “Exact” means analytical integration or deterministic inverse-map calculation **for the specified finite sampler and actuator**, not an oracle for arbitrary actions. “Paired-bank” means comparing matched finite noise draws; it is not an independent population probability. “Learned” means final performance of reward-trained actors, averaged over **training seeds**, not over independent robotic policies. Statements about forward-law marginals are not automatically statements about DDIM-generated prefixes.

## At-a-glance outcomes

| Family | Most important result | How to qualify it |
|---|---|---|
| Original scalar Gaussian mixture | Fixed physical sign-switching kick has a shallow finite-DDIM interior optimum, but noise-space kicks favor the start. | Physical and noise budgets are different actuators; original prior is not standardized. |
| Standardized and DDIM-refinement controls | Standardized **forward-law** infinitesimal physical benefit favors the noisiest level; finite DDIM may favor intermediate/late steps, even for a single Gaussian. | Timing effects shrink with sampler refinement; sampled and true forward marginals differ. |
| Quantile / adaptive studies | Easiest and hardest action switches prefer different physical-cost timesteps; binary success can show **zero** per-sample adaptive headroom. | Minimum *cost*, fixed-radius *success* and learned adaptive timing are different objectives. |
| Timing predictor tests | Actual local DDIM sensitivity predicts **small** kick winners much better than generic formation-window midpoints. | Locally accurate rules fail for sufficiently large changes and are not robot timing predictors. |
| Multiway simplex mixtures | Timing ranking changes with mode count and separation, but not according to a universal mode-count law. | One aligned direction, exact scores, nearest-center reward; extra dimensions were irrelevant by construction. |
| Simplest native-replacement Gaussian | Safe reversal 100%→22.23%→0% at k0/9/14; target g=.31 reach 0→15.62% by k6, while g=.25 falls 100→55.52%. | Critical window and reachability gain need no modes; these are **existence probabilities**. |
| A/B/C nominal trajectory toy | k0→k6 oracle **50.00%→59.81%**, learned **50.00%→48.17%**. | Results are task- and actuator-dependent, not a general intermediate advantage. |
| D/E/F follow-ups | Candidate search and post-hoc actor updates exploit attainable commands the original one-shot actor often misses; feature changes and shifted tasks do not ensure transfer. | Search has **2,048 hard** of 4,096 total contexts and 290 candidates/context; entropy is post-hoc; H1b changes actor *and* command critic. |
| Precursor/pilot | Earlier learned Exp14 Stage 0 tested a stochastic width diagnostic; the trajectory pilot falsified some finite-sampler boundary assumptions. | Neither is a fresh validation of a reward-optimal timestep. |

---

## 0. Earlier learned-diffusion control and trajectory pilot

**Exp14 Stage 0 (distinct learned model).** A noisy two-route demonstration toy trained a small conditional diffusion policy and tested a **stochastic-DDPM regeneration-width** diagnostic against a Gaussian null using matched sampler procedures. In the revised higher-power measurement gate, **8 of 9 measurement seeds passed the primary width criterion** (one failed; the other eight passed). This counts **measurement seeds, not eight independently trained policies**. Earlier low-power and apparent two-rise false positives prompted estimator/sampler corrections. The gate says a width **can be measurable** in that control, not where reward-optimal steering occurs. Source: `scripts/exp14/toy.py`, `exp_14_critical_windows_2026-11-10.md`, `results/exp14/stage0_*`.

**Trajectory pilot (before A/B/C).** For the nominal endpoint actuator, the maximum **initially reachable landing height** was **.21327/.23585/.24269/.24704** as DDIM input count `K` increased through **8/20/40/96**, holding end levels fixed. Thus a target near **.29** changes its initial feasibility under refinement; the nominal `.30` target is a **boundary-only** case in the clean exact-flow reference, whereas `.31/.35` supply strict non-boundary examples of intermediate reach. Keeping the discrete final hop (“fixed-tail rank transport”) is **not the same** as exact clean flow. This pilot challenged the original timing story before the A/B/C freeze. Source: `research/toy_experiments/trajectory_pilot/{report.md,optima.csv,checks.csv}`.

---

## I. Scalar mixture, normalization, timing and adaptivity

### G1. Original nonstandardized Gaussian-mixture sign-switching

In the original mixture `m²=.45, τ²=.25` (total variance `.70`), the exact small-physical-kick **forward-marginal** boundary-density optimum is at signal coefficient **`a*=8/15≈.53333`**. The sampler's scheduled levels are not evenly spaced in signal-to-noise, and its finite-prefix distribution is not the exact forward marginal.

Under the **20-step DDIM map** and physical input displacement `h=.02`, the best sampling input is **`k=11`** (`t=40, a≈.632516`), giving an unconditional positive-sign reward gain of **0.87101 pp**. The gain over using the earliest input is **0.0732 pp**. Choosing the adjacent better neighbor costs only **0.00138 pp**, so the peak is **very shallow**. For `h=.10` the best 20-step physical gain is approximately **4.3480 pp** at `k=11`; the corresponding first-step gain is about **3.9828 pp**. With a fixed *noise-space* kick, `k=0` is instead best.

The analytical forward optimum is not a DDIM optimum: `a*=.53333` falls between scheduled `k=9` and `10`, whereas the finite-DDIM physical winner is `k=11`. At the finite optimum, the *forward* mixture can still be unimodal. Thus a maximum does not identify an observable two-mode “commitment event.”

**Matched realized-output RMS control:** Calibrating a common **.05 final-action RMS** change (rather than setting the same input or noise radius), the primary 20-step scalar study obtained sign-gain estimates of approximately **2.446 / 2.379 / 1.812 pp** at **k0 / k11 / k18**. Under the stated command cap, **k19 cannot attain the RMS target**, so it must be reported as *infeasible*, not as zero reward. This control further weakens the interpretation of a universal interior physical-control advantage. Clipping and large-radius tests were also performed under their own actuator restrictions.

The held-out mixture `(m²,τ²)=(.20,.50)` changes the best step and supplies a two-context adaptive study; a matched one-Gaussian null `(0,.70)` checks whether changes require modes. **Do not** compare these unnormalized, finite-DDIM gains directly with the unit-variance sweep below.

![Original physical versus noise-space steering results](assets/figures/g01_scalar_budget.png)

### G2. Standardized Gaussian-mixture sweep and sampler refinement

Standardization changes the mathematical answer. For `m²+τ²=1` the exact forward-law density at zero has derivative

\[
\frac{\partial}{\partial a}\log p_a(0)
=-\frac{a m^4}{2(1-am^2)^2}\le0.
\]

Therefore an **infinitesimal physical kick** on the exact forward law is maximally effective at the noisiest level for all nonzero separations; for the single-Gaussian null all forward levels tie. In the tested family finite forward physical radii up to one also favored the noisiest level, but that finite-radius observation is not a general theorem.

**20-input exact finite-DDIM optimum, physical radius `h=.02`:**

| Clean center variance `m²` | Within-mode `τ²` | Best DDIM `k` | DDIM gain over k0 (pp) |
|---:|---:|---:|---:|
| 0.00 | 1.00 | 19 | +0.04760 |
| 0.20 | 0.80 | 19 | +0.03640 |
| 0.30 | 0.70 | 11 | +0.01866 |
| 0.40 | 0.60 | 8 | +0.01437 |
| 0.60 | 0.40 | 6 | +0.01038 |
| 0.80 | 0.20 | 5 | +0.00826 |
| 0.95 | 0.05 | 4 | +0.00737 |

For example, at `m²=.30` the **forward distribution is unimodal at every level**, yet finite DDIM has an interior winner at `k=11`. With fixed noise-kick radii `w=.02/.10/.30/1`, **`k=0` was selected in all 19 mixtures and on both tested step grids**. More separate components in the primary standardized family tended to move the finite-DDIM physical winner earlier, but this does not establish a universal law.

**Fixed-first/last-level refinement:** best **physical** advantage over first-step steering (`h=.02`, pp):

| `m²` | K=8 | K=20 | K=48 | K=96 |
|---:|---:|---:|---:|---:|
| 0 (Gaussian null) | .13709 | .04760 | .01899 | .00929 |
| .30 | .10475 | .01866 | .00481 | .00177 |
| .40 | .06898 | .01437 | .00376 | .00138 |
| .80 | .03868 | .00826 | .00209 | .00073 |

This controlled decrease demonstrates strong **finite-discretization sensitivity**; it is not a mathematical convergence theorem for arbitrary DDIM schedules.

![Sampler-refinement control holding initial and final noise levels fixed](assets/figures/g02_standardized_refinement.png)

The exact local finite-DDIM Jacobian selected all **38** physical-control winners at `h=.02` and at `h=.10` across the standardized mixtures and two grids, but missed **3/38** at `h=.30` and **20/38** at `h=1`. Sampling with five independent sets of 131,072 initial draws agreed with the exact finite winner in **113/114** combinations in a separate smaller-budget comparison; the lone step mismatch had only **0.00015 pp** exact regret. Small differences in a sampled winner should not be overinterpreted.

### G3. Minimum controls, rescue quantiles, and sample difficulty

For the **original nonstandardized primary mixture** under 20-step DDIM, the physical timing preference depends on the population being rescued. Two distinct definitions must remain separate:

| Easiest fraction of initially negative draws `q` | Step minimizing **one common radius** to rescue `q` | Required common physical `h` | Step minimizing **mean individual minimum cost** | Mean minimum physical cost |
|---:|---:|---:|---:|---:|
| 10% | 11 | .1151 | 11 | .0575 |
| 25% | 11 | .2911 | 11 | .1445 |
| 50% | 12 | .6099 | 11 | .2958 |
| 75% | 19 | .9618 | 12 | .4640 |
| 90% | 19 | 1.2486 | 14 | .5817 |
| 100% | **No finite common radius** | — | 19 | .6774 |

For the original primary mixture the mean of the **individualized** physical minimum is minimized at `k=19`, about **.677413**. If each sample may choose its *own time*, the mean minimum drops to **.655389**—an effort saving of **.0220235 (3.2511%)**, not an increase in fixed-budget binary reward. Most savings come from the 10–50% difficulty band. The minimum mean **noise-space** command favors `k=0` instead. All quantile values are deterministic evaluations of the original scalar prefix map; no selector was trained.

![Best step changes with cumulative minimum-cost quantile](assets/figures/g03_quantile_mean.png)

![Best step changes with the fraction rescued by one common radius](assets/figures/g04_quantile_radius.png)

For the **standardized** sweep, individualized physical-cost adaptive savings were **0%** at `m²=0` or `.20`, about **3.35%** at `.60`, **6.82%** at `.80`, and **12.85%** at `.95` (20 steps). These numbers describe cost optimization, not RL accuracy or final reward gain.

### G4. Adaptive timing and the value of contextual information

For the one-context scalar sign reward at any **one fixed physical radius**, every step rescues a nested interval of negative initial seeds. The union of those intervals equals the largest interval, so **even a seed-aware optimal step selector has zero extra binary-success headroom over the best fixed step**. This is compatible with nonzero *effort* savings above.

With two equiprobable mixture contexts and a physical input kick `h=.10`, timing can depend on an *imperfect context cue*. The outcome below is the **positive-sign reward gain above the 50% baseline**, in pp:

| Available context information (before seed) | Chosen steps for the two cue values | Expected gain (pp) | Gain over global best fixed (pp) |
|---|---|---:|---:|
| None / chance cue | 13 / 13 | 4.46046 | 0 |
| 75% accurate cue | 12 / 15 | 4.48572 | +.02526 |
| 90% accurate cue | 11 / 19 | 4.55616 | +.09570 |
| Correct context | 11 / 19 | 4.61746 | +.15700 |

The first change from the global fixed choice requires cue accuracy greater than approximately **54.66%**. Perfect-context information is worth only **0.157 pp** before any switching or computation overhead. Excluding the infeasible last step under a unit noise cap reduces the attainable gain.

If the selector additionally **sees the initial noise**, the study found that the cue adds **no further gain** in its specific two-context family: a single seed-dependent rule happens to cover both contexts' useful intervals. A constructed synthetic counterexample makes the cue valuable again, so the zero cue value is **not** general for all latent tasks.

![Adaptive context cue: improvement over the best fixed step](assets/figures/g05_adaptive_context.png)

### G5. Testing critical-window and local-response step predictors

In **24 small-budget scalar cases**, compare each predictor's selected step against the **exact finite-DDIM** best step for the actual intervention:

| Timing rule | Exact winning steps / applicable cases | Mean regret (pp) | Worst regret (pp) |
|---|---:|---:|---:|
| Finite-DDPM sign-regeneration midpoint | 2/24 | .558 | 1.772 |
| DDPM window onset | 0/24 | .305 | 1.271 |
| Transferred midpoint-minus-margin heuristic | 2/24 | .458 | 1.471 |
| Exact route-curve → forward reference | 12/16 | .0076 | .0940 |
| Empirical DDIM prefix density (4,096 calibrations) | 24/24 | 0 | 0 |
| Exact local DDIM Jacobian | 24/24 | 0 | 0 |
| Inverse-DDIM finite reference | 24/24 | 0 | 0 |

**Important:** these “wins” refer to the **small kick** benchmark and the *same scalar model family*. The route-curve method cannot be applied to a Gaussian null with no component label. The midpoint can miss the exact best step with minimal practical regret; e.g. for `K=20, h=.02` it chooses `k=12` rather than `11`, losing only **.00393 pp**.

At **large physical `h=1`**, the local Jacobian and calibrated density select `k=11` but the true finite best is **`k=19`**. Gains are **36.8726 pp vs 38.7462 pp**, or **1.8736 pp** regret (`2.6661 pp` in the 8-step grid). With an additional strict `|w|≤1` cap, **only `k=0` can implement that physical radius**, making the apparent comparison trivially infeasible at other steps.

To test density estimation rather than model structure, 20 independent calibration seeds were used. At 256, 512, 1,024 and 4,096 unsteered calibration paths, small-budget exact-step rates averaged **87.08%, 91.25%, 97.92%, 100%** respectively over the 24 cases. The maximum individual small-budget regret was only **.06549 pp**; the large-budget local-linearization failure persisted at 4,096 samples.

![Per-case regret of formation windows and response-based predictors](assets/figures/g06_predictor_regret.png)

### G6. Multimodal simplex: separating mode count from separation

The table reports **discovery-bank** finite-DDIM maxima for physical `h=.5` target-center success in simplex models. “Gain over k0” is measured in pp. Five additional scrambled-Sobol runs evaluate **six selected preselected steps**; their SD is **between scrambled quadrature banks**, not across trained models. Do not treat unreplicated discovery maxima as validation-bank averages.

| Model family | Modes `M` | Active dimensions | Separation share `ρ` | Sampled best step | Gain vs k0 (pp) |
|---|---:|---:|---:|---:|---:|
| Fixed `ρ=.6` | 2 | 1 | .600 | 6 | +.2380 |
| Fixed `ρ=.6` | 4 | 3 | .600 | 3 | +.1205 |
| Fixed `ρ=.6` | 8 | 7 | .600 | 2 | +.0656 |
| Fixed `ρ=.6` | 16 | 15 | .600 | 1 | +.0275 |
| Fixed squared center distance 3 | 2 | 1 | .750 | 5 | +.2014 |
| Fixed squared center distance 3 | 4 | 3 | .375 | 5 | +.1801 |
| Fixed squared center distance 3 | 8 | 7 | .1875 | 5 | +.1648 |
| Fixed squared center distance 3 | 16 | 15 | .09375 | 6 | +.1450 |

**Held-out scramble check, `h=.5` and fixed `ρ=.6`** (five scrambles; `mean ± sample SD` of selected-step gain over k0, in pp): **M=2: .23804±.00108; M=4: .11261±.01687; M=8: .05920±.00409; M=16: .02380±.00557**. Under fixed squared-center distance, the available M=8/16 checks were **.15656±.01409** and **.13214±.00688 pp**. A separate four-mode low-versus-high separation comparison moved the selected physical-step winner from **k7 to k3** at `h=.5`; simply adding modes does not isolate the cause.

For **both tested physical radii**, the analytical forward-law best step was the noisiest available level in all **12 prespecified configurations**, while finite DDIM selected a later step in each. With both tested noise-space kick radii the selected step was **`k=0` throughout**. A 32D embedding of the 8-mode case left decision and steering outcomes invariant **because the extra 25 dimensions were deliberately irrelevant**. These observations demonstrate confounds involving separation and numerical transport; they do not show that robots with more modes prefer earlier edits.

![Exact forward vs finite DDIM for several simplex mixtures](assets/figures/g07_multimodal.png)

---

## II. One-Gaussian native-replacement experiments: a simpler explanation

### G7. Operational safe-reversal window without modes

Here the source is **one standard Gaussian**, the actuator is **bounded absolute noise replacement** and the objective is to change the baseline sign with **at least `7/12` extra clearance**. The same scalar model generates the following *population existence probabilities*:

| DDIM input `k` | 0 | 7 | 9 | 14 |
|---:|---:|---:|---:|---:|
| Any command allows safe reversal | **100%** | **55.31%** | **22.23%** | **0%** |

The Gaussian's sustained 75%→25% bracket is **`k=7…9`**; the nominal **bimodal route** bracket in A is `k=8…11`. **The window exists without modes**, so it is about feasible control under a threshold, not necessarily about semantic mode commitment. Changing the threshold, budget, score or schedule can change the bracket.

![Scalar Gaussian safe-reversal window and reachable-interval examples](assets/figures/g08_gaussian_window.png)

### G8. Waiting can create distant-target reachability but destroy near-target reachability

The same Gaussian output `E` determines a landing coordinate `E/4`; the target is `g±.05`. Each number below is the probability that **there exists a command** within the native box that reaches the band.

| Positive target `g` | Finite DDIM k0 | Finite DDIM k6 | Exact-flow initial | Exact-flow at matched k6 noise level |
|---:|---:|---:|---:|---:|
| .25 | **100%** | 55.52% | **100%** | 59.72% |
| .30 | 0% | 20.65% | **100%** *(boundary-only touch at k0)* | 29.57% |
| .31 | 0% | **15.62%** | 0% | **24.40%** |
| .35 | 0% | 3.78% | 0% | 9.35% |

At step 0, every seed has the same reachable interval because native replacement removes the seed. At step 6 the reachable interval is **narrower but shifted by each retained prefix**. For a near target it can be an unnecessary restriction; for a far target that initial replacement misses, some shifted intervals now hit the target. At `.30`, the exact-flow initial 100% comes from **a closed-boundary equality**, not a robust interior of feasible commands, and a strictly tanh-squashed actor cannot exactly produce the boundary command. Therefore `.31` and `.35` are cleaner examples of a strict intermediate native-replacement advantage that survives the exact-flow reference.

**Budget stress for `g=.31`:** at k6, native command bounds `W=.8/1/1.2` yield **3.56/15.62/41.43%** attainable reach; at `W=1.2` the first-step actuator also reaches the target for all seeds. With **native replacement plus** a common `±.10` final landing displacement cap, the `.31` comparison is **0 vs 10.90%**. With a **freely chosen** equal `±.10` final displacement centered at the same unedited output, timing differences vanish entirely. The latter two controls are not identical.

![Why a narrower, shifted reachable interval can help a distant target](assets/figures/g09_gaussian_target.png)

---

## III. Trajectory oracle and learned-controller A/B/C

### A. Safe route-reversal authority

With the nominal **bimodal route** coefficient, bounded native replacement and **landing ignored**, the chance that a safe opposite route is still reachable is:

| k | 0 | 8 | 11 | 14 |
|---:|---:|---:|---:|---:|
| **Exists** safe reversal | **100%** | **66.32%** | **17.82%** | **0%** |

A random *uniformly sampled* command succeeds on only **8.09%** at k8 and **1.30%** at k11. The median necessary noise command rose from about **.883** to **1.557**, while the physical displacement to a safe route boundary stayed around **.636 RMS**; thus later command failure is strongly linked to the actuator's decreasing physical leverage. The sustained **75%→25% window** is `k=8…11` (sampled log-SNR width approximately `.944`), and Gaussian/endpoint-only nulls have a **narrower `k=7…9`** window.

**Actuator, threshold and strength controls:** With a **centered input box** `H=.25`, safe reversal is below the chosen authority threshold even at the earliest step. Native replacement with smaller/larger command boxes **W=.5/2** moves the 75%→25% bracket to **k4…6 / k12…14**; a sign-only event (without clearance) has a later bracket **k11…14**. Clipping, schedule, initial-law and null controls also change the profile. Placing the mixture in the **irrelevant endpoint coordinate** produces a Gaussian-like route window rather than a new semantic route window. A critical window exists only after fixing its event and budget.

**Failed output-RMS matching:** The initial native decoded-path RMS target was **.537051**. Under tested command caps it is **attainable only at k0**; later/native, additive and centered input arms cannot reach that calibration target. An impossible calibration is **not evidence of zero reward under a matched budget**, and no later-stage equal-output-RMS learned-controller comparison was completed. Because **native `w=0` can already change the output**, strength is not generally zero at zero command.

![Experiment A's operational safe route-reversal authority](assets/figures/a01_route_authority.png)

### B. Exact attainable **joint** task success

Both the requested safe side **and** target landing must be reachable by a command in `[-1,1]²`:

| Intervention step `k` | 0 | 2 | 6 | 11 | 19 |
|---:|---:|---:|---:|---:|---:|
| **Exact nominal population oracle** | **50.00%** | 50.26% | **59.81%** | 28.67% | 4.63% |

At k0 the bounded initial replacement solves all **easy `.10`** targets and no **hard `.30`** targets, yielding the 50% population average. At k6, the exact route-feasibility rate is **99.25%**, endpoint feasibility for hard targets **20.65%**, joint hard success **20.49%**, and joint easy success **99.12%**. Thus the equally weighted overall rate is **59.81%**. The frozen, unsteered baseline succeeds on **3.86%** of the independent final evaluation bank.

The step was chosen on validation, then evaluated on **4,096 paths per signed task**: the paired k6−k0 difference was **+9.86 pp** (95% interval **+9.54 to +10.18 pp**), while the *separate exact-population* difference is **+9.805 pp**. The two estimators should not be conflated or rounded into a fictitious common sample.

![Experiment B: attainable reward, timing and control comparisons](assets/figures/b01_oracle.png)

**Why the native oracle gain occurs:** The endpoint dimension retains a sample-dependent center, so some harder target intervals become reachable. The story is not simply “preserve every already-correct landing.”

- Under **native k6** on the paired bank, leaving the retained endpoint center intact gives **59.86%**, while **permuting** the centers between paths gives **59.84%** (essentially the same *population* rate). **Zeroing** that center lowers the result to **49.63%**.
- For **840 particular hard-target paths** with initially accurate landings but **failed requested safe-route clearance**, the conditional rescue rate falls **98.57%→19.88%** after permutation. Only **658** of these had the wrong route **sign**; the others failed safe clearance. Identity matters strongly for *these particular paths*.
- In the original k6 hard-target feasible successes, about **2,149** successes were newly acquired precise landings versus **1,215** that were initially precise. Therefore individual identity preservation is **not necessary** for the *population* increase.
- A goal-centered frozen endpoint prior makes initial success **100%** in a diagnostic counterfactual; that policy is **task-conditioned**, unlike the primary frozen model.

**Strength, refinement, actuator and geometry checks:**

- Replacing the native command with a matched **input-displacement** box gives exact best-over-first oracle improvements of only **+0.14 pp** at `H=.25` and **+0.33 pp** at `H=.50` (some reports round the latter `.34 pp`). Kicks have no nominal interior advantage.
- Native **plus** a centered-input cap (intersection of feasible sets) can be *worse* than the centered-input actuator alone because the intersection may be empty. **`w=0` is not a free pass**; adding the unedited action as an explicit option changes the feasible set (e.g. nominal initial paired-bank feasibility **50.00%→51.18%** when free pass is permitted). Do not conflate coefficient-input H, decoded-path RMS and landing-output displacement.
- The nominal hard `.30` threshold is affected by exact-flow **closed-boundary equality** and finite-DDIM contraction. The `.31`/`.35` Gaussian targets retain a strict intermediate native advantage in the exact-flow control.
- Increased DDIM resolution does not automatically prove the nominal `.30` finite-grid gain is an intrinsic diffusion-time optimum. Under a separate exact rank-transport reference, the initial boundary becomes feasible.

**Nominal-to-held-out sign reversal (same selected k6 versus k0, paired-bank estimates):**

| Task configuration | Difference k6−k0 in attainable joint success |
|---|---:|
| Nominal: obstacle half-width `.25`, half-height `.35`, landing tolerance `.05`, nominal target mix | **+9.86 pp** |
| Held-out: half-width `.375`, half-height `.40`, tolerance `.035`, changed target mix `.20/.35` | **−15.93 pp** |

The held-out cell changed **multiple** factors; it demonstrates the absence of a universal intermediate advantage but does **not** identify one unique cause. A separate exact-factorial comparison gave approximately **−15.76 pp**; this is *not* the paired-bank number in the figure.

**Task-frequency reweighting without changing the model:** Let `p` be the probability of the *hard* `.30` landing goal, with the nominal side distribution otherwise unchanged. Reweighting the **existing exact B per-task factors** gives the k6-minus-k0 attainable-success contrast

`Δ(p) ≈ −0.008817 (1−p) + 0.204925 p` (success-rate units).

The sign changes at **p≈4.13%**; at equal easy/hard weights (`p=.5`) the gain is **≈+9.805 pp**, whereas an almost exclusively easy-target population can prefer k0. This is **a reweighting of archived exact outcomes, not newly trained or retested diffusion policies**.

![Reweighting the task mixture changes which intervention step is preferable](assets/figures/g13_task_mix_reweighting.png)

![Nominal advantage and held-out sign reversal, using comparable paired-bank contrasts](assets/figures/g12_heldout_reversal.png)

**Does A's window predict the best step or reward loss?** Not reliably. The first nominal sustained joint-reward loss is near **k8**, but the route-reversal window does not consistently time loss across changed targets, aperture widths and evaluation strata. On four prespecified held-out falsification cases it correctly timed two, signaled loss where none occurred in one, and missed a late loss in another. In a wider set, changing the comparison's validated reference can reduce apparent timing accuracy from **9/12 to 2/12**. These cells overlap and are not independent trials. The Gaussian-only window often predicts similarly.

**A different optimizer (CEM):** The completed **350-fit** grid includes many steps, schedules, actuators and landing tolerances; the following is just the **20-step cosine/native, tolerance .05** slice. Each fit uses a 96-parameter actor and **65,536 reward queries**, with five seeds per listed cell. Achieved means at **k0/k2/k6** were **31.03% / 32.91% / 35.09%**, against native oracles **50.00% / 50.24% / 59.81%** in that slice; the selected **k6−k0** achieved difference was **+4.06 pp**, paired 95% interval **−11.73 to +19.85 pp**. The broad search of actor parameters uses **geometric-violation tie-breaking**; it is **not** reward-only DSRL and has a larger query budget. Its interval does not establish a general intermediate advantage. Other CEM cells are indexed in `experiment_b/cem/summary.csv`.

![CEM: direct parameter-search learning curves and oracle shortfalls](assets/figures/b02_cem_learning.png)

### C. Reward-only RL: does an actor use the extra reachability?

**Prespecified primary comparison: k0 versus k2**; **secondary: k6 and k11**. Five training seeds per step, **32,768 binary reward labels per full run**. Final **one-command actor** outcomes:

#### **Overall success: attainable vs. learned**

| \\(k\\) | Exact native oracle | Final learned mean ± SE | Oracle minus learned ± SE | Mean reward through first 16,384 labels ± SE |
| ------- | ------------------- | ----------------------- | ------------------------- | -------------------------------------------- |
| 0       | **50.00%**          | **50.00 ± 0.00%**       | 0.00 ± 0.00 pp            | 31.37 ± 0.33%                                |
| 2       | 50.26%              | **50.00 ± 0.00%**       | 0.26 ± 0.00 pp            | 31.61 ± 0.33%                                |
| **6**   | **59.81%**          | **48.17 ± 0.09%**       | **11.64 ± 0.09 pp**       | 30.59 ± 0.19%                                |
| 11      | 28.67%              | 28.34 ± 0.01%           | 0.33 ± 0.01 pp            | 17.25 ± 0.08%                                |


#### **Hard-target success: attainable vs. learned**

| \\(k\\) | Exact native oracle | Learned actor success ± SE | Unexploited gap ± SE |
| ------- | ------------------- | -------------------------- | -------------------- |
| 0       | 0.00%               | 0.00 ± 0.00%               | 0.00 ± 0.00 pp       |
| 2       | 0.52%               | 0.00 ± 0.00%               | 0.52 ± 0.00 pp       |
| **6**   | **20.49%**          | **0.60 ± 0.14%**           | **19.89 ± 0.14 pp**  |
| 11      | 13.73%              | 13.62 ± 0.01%              | 0.11 ± 0.01 pp       |

**Learning speed:** k2 crossed the preregistered 29.09% threshold **205 labels earlier** on average than k0 (6,758 vs 6,963), with paired 95% interval for k2−k0 **−1,269 to +859 labels**. Early learning-area difference was **+0.24 pp** (95% interval **−.44 to +.93 pp**; exact paired sign-flip p=.4375). All five seeds in both arms finished at **50%** and learned the easy half of the tasks. Neither metric establishes a faster pre-window learner; the small set of seeds also does not prove universal equivalence.

At k6, the nominal oracle is **+9.81 pp** over k0, yet the final learned actor is **−1.83 pp** versus k0 (paired interval approximately **−2.08 to −1.58 pp**). On the untouched task mix the k6 actor succeeds on **95.74%** of easy targets but just **0.60%** of hard targets, whose exact oracle ceiling is **20.49%**. At k11 the lower learned rate tracks a much lower oracle ceiling more closely.

**Additional C controls:** Stronger **65,536-label training** with two updates per new post-warm label still gave **50% final** at k0 and k2. Its **early-area difference through 16,384 labels, normalized by 16,384** was **−.007 pp** (95% interval **−.042 to +.027**); do not call this a full-65,536-label area. With a **centered coefficient-input displacement box alone**—`u_k + H v`, **not** native replacement plus a physical cap—final means at k0/k2 were **10.814/10.850%** for `H=.25` and **20.252/20.342%** for `H=.50`. The tiny differences do not demonstrate a speed benefit, nor do they isolate a *strength-matched native* learning effect. No equal-output-RMS matched learning runs were completed (the archived queue has zero jobs). Removing the seed from both the k0 actor and command critic left final reward at 50%, with a secondary early-area increase of **+1.44 pp**; it changes the input representation/dimension and is not an isolated actor-only comparison.

![Reward-only learned curves and ceiling shortfalls](assets/figures/c01_learning_curves.png)

---

## IV. Follow-ups: why might the actor leave attainable success unused?

### D1. Exploratory success scarcity, replay and critic signals

For **k6 hard targets**:

| Measurement | Value |
|---|---:|
| Population existence / exact oracle | **20.49%** |
| Population success under one uniform random command | **0.4021%** |
| Original learned actor on untouched bank | **0.60%** |
| Successful hard-target online experiences **per learner** across five original training seeds | **160–202 across seeds** (range, **not** an average) |
| Final command critic correct on forced success–failure ranking pairs | **99.88%** |
| Local critic-gradient cosine toward closest successful command on actor misses | **+.018** |

The critic's high forced-pair accuracy is a **case-control ranking statistic on feasible prefixes**, not naturally calibrated success probability or evidence that its gradient is useful everywhere. On the separate probe bank, **stochastic actor samples** succeeded on about **1.870%** of hard tasks versus **.615%** for deterministic mean commands; neither actor execution mode changes the **deterministic diffusion sampler**. A privileged supervised actor-class witness achieved about **15.03%** hard success on the new bank, showing representational capacity in this setup, not reward-only learned success. A useful positive/negative pair ranking does not imply a useful local gradient; gradient diagnostics found weak average alignment. The actor re-executed successfully on only **98 of 930** historical success contexts when those five learners were revisited, so positive experiences existed without universal retention of successful decisions.

In the **2×2 directed-collection × critic-replay** experiment, on the *new follow-up evaluation bank*:

| Data collection × executed-action-critic replay | Mean successful hard online examples/seed | Fraction of hard action-critic replay draws positive | Final **hard** success | Final **overall** success |
|---|---:|---:|---:|---:|
| Ordinary × ordinary | 186.0 | .96% | **.58%** | 48.25% |
| Directed × ordinary | 542.2 | 3.06% | .56% | 48.29% |
| Ordinary × positive-stratified | 303.4 | 49.06% | **2.66%** | 49.13% |
| Directed × positive-stratified | 620.2 | 49.19% | 2.35% | 49.06% |

The directed proposal **itself**, not the trained actor, succeeds on **9.6981%** of hard tasks, versus a uniform proposal's **0.4021%**. It generates many more positive labels but **not** improved final hard actor success. Positive-stratified critic replay improves success by about **+2.08 pp** without directed collection, but still uses only a small portion of the **20.49%** oracle. This does not prove that exploration is irrelevant: the actor, critic and data collection interact during online learning.

![Changing exploration and executed-action-critic replay](assets/figures/d02_directed_replay.png)

### D2. Can a trained critic select good commands when offered candidates?

A **17×17 fixed command grid plus the actor command** yields **290 total candidates per context**. The common bank has **4,096 contexts total: 512 per each of eight signed tasks, including 2,048 hard-target contexts**, reused across five trained model seeds. The following table reports **hard-task success over the 2,048 hard contexts per seed** (e.g. **422/2,048 = 20.61%** for each critic and the bank-best). It is **not** a 4,096-hard-context evaluation. Commands are proposed before reading their true rewards. Selection is performed by two separately learned critics and compared with *hindsight best on the same bank*:

| Selector | Hard-task success on common bank | Required search |
|---|---:|---|
| Original deterministic one-shot actor | **0.52%** | One command |
| Learned **command-space critic** `Q_W` | **20.61%** (422/2,048) | Score 290 commands; **in principle** no suffix decodes needed merely to rank with QW |
| Learned **clean-action critic** `Q_A` | **20.61%** (422/2,048) | Decode and score 290 final actions |
| Offline bank-best outcome | **20.61%** (422/2,048) | True outcomes within this bank, privileged/offline—not a continuous-box oracle |

Even though the two critics attain identical *average* hard success, they select identical candidate indices only about **20.4%** of the time. Equal success is **not** equal selected commands or compute cost. The **offline analysis actually suffix-decoded all candidates** for `Q_A` and outcome measurements, even though a separate deployable `Q_W` ranker would not need to do so *for ranking alone*. The 290 candidates are **a fixed grid plus one actor command**, not 290 independent random proposals. This is an **offline selection diagnostic**, not a compute-matched performance comparison or an oracle over all possible commands. The five model seeds reuse the same evaluation contexts; they are not 5×2,048 independent hard contexts.

### D3. Frozen-critic actor continuation and post-hoc entropy

Starting from terminal actors and critics, freeze the critics and take extra **actor-only** optimization steps on fresh *unlabeled* contexts: mean-command actor continuation with no entropy coefficient raises hard success on a common bank from **.58% to 19.68%** after **2,048** updates. A privileged geometry witness reaches **20.02%** but is not reward-only training.

A later **matched post-hoc** control keeps the *same stochastic reparameterized update procedure* and changes only whether the saved terminal entropy bonus remains active:

| Frozen-critic post-hoc objective | Final hard-target success | Final overall success |
|---|---:|---:|
| Retain terminal entropy coefficient (mean ≈ .193) | **.71%** | 48.30% |
| Set entropy coefficient to zero | **19.63%** | 59.37% |

The paired hard-success gain is **+18.91 pp** (95% interval **+18.32 to +19.51 pp**; five positive seed pairs, two-sided sign-flip p=.0625). **No new training reward labels** are used in this continuation (**evaluation still computes true outcome labels**). The result isolates a terminal actor-objective effect **with fixed critics**; it does **not** test disabling entropy during original online RL. There is no contradiction with the importance of exploration for learning critics.

![Frozen-critic stochastic actor updates, terminal entropy retained or removed](assets/figures/d01_entropy.png)

### E. Seed versus intermediate-prefix representations (joint actor–critic intervention)

A reward-blind rule chose k6 among k4–k6: its prefix is farther from the seed than k2's, but still close (RMS change **.01843** at k6 versus **.00606** at k2, in unit-variance coordinates). At each **action time** k0/k6, actors were trained with either initial-seed inputs or a deterministic k6 prefix, keeping input widths and budgets matched.

| Action time | Final with seed features | Final with k6-prefix features | Mean labels to overall threshold (seed / prefix) |
|---:|---:|---:|---:|
| k0 | **50.000%** | 50.000% | 6,963 / 6,554 |
| k6 | **48.169%** | **48.176%** | 6,554 / 6,554 |

At k6, the feature contrast is only **+0.007 pp** in final success (paired interval **−.124 to +.139 pp**); **early-area** change through 16,384 labels was about **+.012 pp** (interval **−.037 to +.062 pp**). But the **full-curve normalized area** showed a **small positive +.0102 pp** (unadjusted paired t interval **+.0019 to +.0185 pp**; all five positive differences; two-sided exact sign-flip p=.0625). These are distinct area definitions and should not be collapsed into “every outcome is null.” There is **no demonstrated practically meaningful learning improvement**; the full-curve effect is tiny and exploratory. E's *overall* threshold was **28.99%**, distinct from C's primary **29.09%** threshold. However, the audit established that **both the actor and `Q_W` command critic inputs changed**, so this is not a controlled test of actor features alone. No feature comparison in this toy demonstrates emergent semantic structure.

![Action time × feature-map learning comparison](assets/figures/e01_representation.png)

### F. Generalization to new targets and obstacle dimensions

The original nominal actors are **not retrained**. The factorial includes both **re-scoring the same decoded actions under modified success constraints** (fixed inputs) and **running the saved actors under changed task inputs**. These are different transfer questions: lower rescored reward is not automatically evidence that the actor failed to adapt to new features. At fixed landing tolerance `.05`, the reported results below are **learned / exact attainable joint success**, as percentages:

| Test setting | k0 | k6 | k11 |
|---|---:|---:|---:|
| Nominal task | 50.0 / 50.0 | **48.3 / 59.8** | 28.5 / 28.7 |
| Obstacle width+height changed only | 50.0 / 50.0 | 33.2 / 50.9 | 19.2 / 23.1 |
| Targets changed only (`.20/.35`) | **0.0 / 50.0** | **7.1 / 44.7** | 18.5 / 18.6 |
| Obstacle and targets changed | 0.0 / 50.0 | **3.6 / 38.1** | 12.6 / 15.0 |

For k0, target `.20` remains **attainable on every initial-noise draw** but target `.35` is **unattainable** under native replacement. The **50% oracle** on the changed-target task therefore comes from the `.20` half; **0% learned transfer** is an actor-selection/generalization failure on feasible `.20`, while `.35` failures are partly an unavoidable reachability limit. Changing targets **alone** breaks k0 actor transfer completely even though `.20` is feasible for every initial-noise instance. It is therefore not accurate to explain k0's zero transfer reward solely by inability to reach any new target. At k6, changed-target-only mean reward decreases by about **41.23 pp** (paired 95% interval for loss 39.16–43.30 pp), compared with roughly **15.11 pp** for both obstacle dimensions alone. A change in learned route behavior can occur even with a mathematically separated route/endpoint decoder, since the actor receives both task instructions.

Under combined target/obstacle shifts the nominal timing ranking need not persist. For held-out width+height `.375/.40`, tolerance `.035`, changed targets `.20/.35`, the **oracle** comparison specifically reverses **+9.86 pp nominal → −15.93 pp held-out** for k6 vs k0; see B and the Gaussian motivation figure. These are separate feasibility checks from F's learned-controller entries above.

![Exact oracle vs learned success on task-factorial held-out tests](assets/figures/f01_factorial.png)

### H1a. Local reward-margin geometry and normalization

The archived H1a statistic is **the median pointwise condition number** `κ(J)=σ_max(J)/σ_min(J)` of a **3×2 smooth task-margin Jacobian** (one route, two opposite-sign endpoint margins, differentiated with respect to two commands). It is **not** a directional sensitivity ratio or a binary-reward gradient. It changes when margin units change. The two landing rows give the endpoint column an extra `√2` multiplicity. Results are from **uniform-command probes at nonsingular points**:

| Margin convention / calculation | k0 median κ | k6 median κ | Smaller numerical κ |
|---|---:|---:|---|
| Archived normalized-margin diagnostic | **2.176** | **2.026** | k6 |
| Independent **smooth**, normalized-margin calculation | **2.178** | **2.044** | k6 |
| Independent **smooth**, equal-physical-unit calculation | **1.601** | **1.712** | k0 |

**Both absolute sensitivities decrease** from k0 to k6. The ordering of relative condition numbers **reverses with units** (compare the **two smooth rows using the same calculation**) and the route/end axes are built in. The result is not evidence that intermediate diffusion naturally discovers more semantic or intrinsically reward-aligned directions.

---

## V. Explanatory visualizations (not additional training experiments)

The supplied GIF bundle **reports using** an archived k6 actor checkpoint to visualize matched frozen and steered samples. The reviewer could verify the illustrations' displayed tasks and geometry visually, **but could not independently locate/verify the original GIF generator, checkpoint hash or seed manifest** in the inspected tree. Thus the following **displayed percentages have illustration-level, not independently replayed numerical, provenance**. The following percentages are for **illustrated fixed right-side tasks**, with **11,000 matched noise samples**, **not** the balanced A/B/C task mixture:

| Illustrated task | Frozen sampler | Learned k6 steering | Privileged oracle k6 steering |
|---|---:|---:|---:|
| Easy fixed target | 5.32% | 96.55% | 99.1% |
| Hard fixed target | 2.50% | .79% | 20.04% |

![Contact sheet from fixed-task distribution GIFs](assets/figures/viz_distribution_sheet.png)

**Animated hard-target comparison (fixed task; not the aggregate training population):**

![Frozen Gaussian-to-trajectory samples compared with learned k6 steering](assets/gifs/02_hard_frozen_vs_learned.gif)

- [Frozen versus learned, easy target](assets/gifs/01_easy_frozen_vs_learned.gif)
- [Frozen versus learned, hard target](assets/gifs/02_hard_frozen_vs_learned.gif)
- [Frozen versus task-oracle, hard target](assets/gifs/03_hard_frozen_vs_oracle.gif)
- [Eight-segment path formation with **outcome-selected** (not random) examples](assets/gifs/04_example_trajectories_8_segments.gif)

Animations are intended to clarify *where samples go*, not to replace paired-seed inference, exact population integration, or new validation runs.

---

## Precision and provenance notes

- **Exact vs finite-bank:** Example: +**9.805 pp** is the nominal exact-population B ceiling gain, +**9.86 pp** is its independent paired-bank estimate, and **−15.93 pp** is the selected held-out paired-bank reversal; keep them separate.
- **Five seeds:** C, D and E intervals compare paired training seeds. Tens of thousands of evaluation trajectories do not create tens of thousands of independent training replicates. Sign-flip tests with five nonzero paired differences have limited significance resolution.
- **“CEM success” and “DSRL success” are not interchangeable:** CEM's reward-guided direct parameter search includes geometric tie-breakers; C learns from terminal binary reward through critics. C's centered physical-input training arm is **not** B's native-plus-cap intersection arm.
- **“Positive replay share” describes critic minibatches**, not the fraction of all generated commands that are successful.
- **“Critical window” denotes the specific measured safe-reversal or diagnostic event**; it is not necessarily the best intervention step, and stochastic-DDPM diagnostics have a different interpretation from deterministic-DDIM authority.
- **“Held-out configuration” may change several factors simultaneously.** Do not claim a single isolated cause from the −15.93 pp reversal.
- **Provenance:** Relevant repository paths include `research/toy_experiments/mixture/`, `research/notes/{analysis_scripts,data}/`, `research/toy_experiments/trajectory_pilot/`, `research/toy_experiments/critical_window_abc/` and `research/gaussian_motivation/`; the independent review is in `toy_research_review.zip`. These code/data sources **are not bundled in the three-document ZIP**. Manuscript plots or report agreement alone do not prove code-level reproduction.
