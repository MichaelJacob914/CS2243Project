# CS2243 toy studies — 1. Experimental setups

**Companion documents:** [2. Results](02_RESULTS.md) · [3. Interpretation](03_INTERPRETATION.md)  
**Scope:** all substantive toy experiment families in the current archives: the original scalar Gaussian-mixture study; standardized, quantile, adaptive, critical-window-predictor and multimodal extensions; the simpler Gaussian motivation study; the trajectory A/B/C study; and its D/E/F, critic-search, post-hoc-actor, geometry, and robustness follow-ups. **No new experiments were run to make these documents.**

## 0. A common question, and four quantities we must not confuse

A **frozen diffusion policy** transforms an initial random noise sample into an action over a sequence of denoising steps. *Frozen* means we do not change the denoiser's weights. Instead we intervene **once**, at step `k`, and let the same denoiser complete the sample. `k=0` is the earliest/noisiest sampling input; larger `k` is later/cleaner. **A step is a denoising index, not elapsed robot time.** The main trajectory sampler uses 20 deterministic DDIM inputs, `k=0,…,19`.

The studies distinguish:

1. **Control authority:** Can some allowed intervention change a particular decision (such as route side), possibly without satisfying the rest of the task?
2. **Task reachability / attainable success:** For this initial noise and requested task, does **any** command in the specified feasible set produce a fully successful final action? Averaging this yes/no event gives an *oracle ceiling* for that actuator and information pattern.
3. **Learned command selection:** Does a controller trained from reward actually choose a successful command? This may be much lower than its ceiling.
4. **Realized performance:** What happens when that selected command is executed through the frozen sampler, with the actual task-success predicate?

“Oracle” **never** means unconstrained robotic optimality. In these toys it means existence within a *specific bounded two-coordinate command set*. A high oracle rate does not imply that success is easy to discover, that a random command succeeds, or that an actor's critic is accurate.

### Intervention definitions used across studies

| Intervention | Operational meaning | Why it matters |
|---|---|---|
| **Additive physical/input kick** | Shift the current denoising input by a fixed displacement `h` in its coordinate units. | The same `h` is the same input-space distance at each step, but can require very different *noise-space commands*. |
| **Additive noise-space kick** | Perturb the sampler's noise coordinate by `w`; at an interior step the corresponding input displacement is typically `h=√(1−a_k)w`. | Equal `w` is **not** equal physical effect at different noise levels. |
| **Bounded absolute noise replacement** (**native A/B/C**) | Discard the chosen noise estimate and substitute command `w`; retain the previous clean estimate where applicable. | At `k=0` it replaces the initial seed; at later steps it keeps a *partial proposal*. **`w=0` is generally not a no-op.** |
| **Centered input/physical-displacement box** | Allow a bounded change *around* the current unedited input, rather than replacement. | An actuator-matched control: it can remove most of the nominal intermediate advantage. |
| **Equal final-output displacement** | Allow the same freely chosen output displacement around the *same unedited final output*. | In the scalar Gaussian reference it removes timing differences by construction; it is not native noise replacement. |
| **Gradient guidance / critic search** | Alternative steering mechanisms mentioned in robotics and follow-up comparisons. | Their budgets and feasible sets are not interchangeable with absolute replacement. |

All main Gaussian and trajectory toy samplers are **deterministic**, even where an RL *actor* samples exploratory commands during training. Stochastic actor commands should not be confused with stochastic diffusion/DDPM regeneration diagnostics.

---

## Part I — Original one-dimensional Gaussian-mixture research

### G1. Sign-switching in a scalar Gaussian mixture

**Research question:** Is an intermediate diffusion step best for changing a binary choice? Does that timing depend on how strong intervention is defined?

**Distribution.** Draw

\[
X=mB+\tau Z,\qquad B\in\{-1,+1\}\text{ equiprobably},\quad Z\sim\mathcal N(0,1).
\]

The original primary choice had `m²=0.45`, `τ²=0.25`, hence `Var(X)=0.70`. A held-out mixture used `(0.20,0.50)`, and a variance-matched Gaussian null used `(0,0.70)`. The prior is known, so its score and clean posterior mean can be evaluated exactly; no score network is trained.

At signal coefficient `a`, the *forward-law* observation is

\[
Y_a=\sqrt a\,X+\sqrt{1-a}\,\epsilon,\quad \epsilon\sim\mathcal N(0,1).
\]

The **decision** is the sign of the final scalar, not the unobservable component label `B`. Reward is an improvement in positive-sign probability (baseline approximately 50%) after one **directed positive edit**. For each noise seed, the same seed is reused at every tested step to make paired comparisons. Initial noise, true forward marginals, deterministic DDIM prefixes, and stochastic DDPM-based diagnostic paths are **different distributions/procedures**.

**Sampler and intervention.** The original study uses a 100-training-level cosine noise schedule and 8- or 20-input deterministic DDIM samplers; principal radii are `0.02` and `0.10`. For the 20-step sampler the selected training indices are `t=95,90,…,0`, so `k=11` corresponds to training index `t=40`, signal coefficient `a≈0.632516`. Compare (a) fixed physical input displacement and (b) fixed noise kick; cap feasibility separately (`|w|≤1` in some controls). Some supplementary studies analyze clipping, RMS calibration, and larger radii.

**Measurements.** For each step: exact probability gain from a directed kick, empirical paired DDIM sign switches, density near the sign boundary, minimum input/noise displacement to flip a negative sample, and information/commitment proxy measurements. The analytical *forward-law* reference is calculated separately from the actual finite-DDIM map; reported winners must say which one they concern.

![Original scalar-mixture budget comparison](assets/figures/g01_scalar_budget.png)

### G2. Unit-variance normalization and DDIM discretization

**Research question:** Was the original interior optimum a meaningful property of denoising, or an artifact of nonstandardized variances and finite sampling steps?

Rerun the family with `m²+τ²=1` over **19 separations** from a single Gaussian (`m=0`) to strongly separated mixtures. This holds the clean/forward marginal variance at one. The same exact-score cosine DDIM setup is evaluated at **8 and 20 steps**, with physical and noise-space radii `0.02, 0.10, 0.30, 1.00`. The primary sweep has **304 model/grid/budget configurations**.

Two distinct calculations are made:

- **Exact forward-law gain**, using the true distribution of `Y_a` and Gaussian CDFs.
- **Finite-DDIM gain**, using the *actual deterministic prefix map* from a standard-normal starting seed, including sampler-induced contraction. Prefixes need not follow the exact forward marginals even with a perfect score.

A controlled refinement holds the first and last training noise levels fixed while increasing the number of DDIM updates from `K=8` through `K=96`. This is different from naively comparing the default 8-step and 20-step grids, which begin at different noise levels.

The local sign-boundary density is

\[
p_a(0)=\frac{\exp\{-am^2/[2(1-am^2)]\}}{\sqrt{2\pi(1-am^2)}}.
\]

We check whether a **small fixed physical** kick should favor early or intermediate forward levels, then compare this with the finite numerical sampler.

### G3. Which actions are easiest to steer? Quantile and minimum-control analyses

**Research question:** Can the best step differ between an easily switchable sample near the decision boundary and a difficult sample far from it?

For an initially negative scalar sample, find the infimum physical displacement `H_k(z)` needed to move its deterministic prefix over zero; repeat in equivalent noise units. Because the scalar prefix maps are odd and increasing, individual minimum interventions and population quantiles can be calculated by inverse maps and deterministic quadrature.

Two separate objectives are evaluated across fractions `q` of initially negative samples:

- **Fixed rescue fraction / quantile threshold:** `h_k(q)` is the **single common radius** sufficient to rescue the easiest `q` fraction.
- **Mean of individualized minimum costs:** `\bar h_k(q)` averages the *separately optimized minimum required displacement* among the easiest `q` fraction. **Not** the cost of one fixed command applied to everyone.

Also examine noncumulative difficulty bands (0–10%, 10–50%, 50–90%, and 90–100%) and the associated best timestep. A uniform radius that reaches 100% of a Gaussian's unbounded tail is impossible; finite reported thresholds stop short of that.

![Which step minimizes the conditional mean minimum physical control?](assets/figures/g03_quantile_mean.png)

### G4. Does adaptive intervention time help?

**Research question:** If the controller can choose `k` separately for each sample or context, does it outperform the best single fixed step?

Three distinct hypothetical selectors are compared, with *no RL fitting*:

1. **Same-context, same fixed-radius, seed-aware oracle:** Sees the initial Gaussian seed and chooses a step for a binary sign rescue. Success sets are nested in this one-dimensional monotone setting, so adaptive selection may have **zero** additional success even when optimal *costs* differ.
2. **Individualized-minimum-cost oracle:** Chooses the cheapest step for each sample instead of using one step for all samples. This tests **effort savings**, not final binary reward at a fixed radius.
3. **Two-context cue:** Primary and held-out mixtures are equiprobable; the selector receives an imperfect label of which context is active, with accuracy `q`, possibly also seeing the initial seed. The selector chooses a step using a fixed physical radius `0.10`. The context cue arrives before sample generation in one analysis, and the observed seed is also available in the other.

This tests the *value of information* and the overhead of adapting, not whether a neural policy can learn an adaptive rule. A unit noise-command cap is separately applied when evaluating feasibility.

### G5. Can critical-window diagnostics predict reward-optimal timing?

**Research question:** Could a “decision-formation window” locate the best steering step without evaluating reward at every step?

Compare **different estimators of different phenomena**: analytical posterior component identification, finite stochastic-DDPM sign/regeneration statistics, deterministic-DDIM openness, and locally measured deterministic-DDIM sensitivity. Construct fixed timing heuristics using a DDPM sign-regeneration midpoint, a DDPM window-onset proxy, and a robotics-inspired midpoint-minus-margin rule. Compare with a forward-law reconstruction, an empirically estimated DDIM prefix density near the decision boundary, the exact local DDIM Jacobian, and a finite-radius inverse-DDIM reference.

- Main comparison: **24 equally weighted small-budget cases** across primary, held-out and Gaussian-null distributions, 8/20-step grids and two intervention budgets, **uncapped** where specified.
- Empirical density: **4,096** unsteered calibration paths; then a robustness study with **20 independent calibration seeds** and nested sample sizes 256/512/1,024/4,096.
- Large-radius stress: physical input displacement `h=1`, evaluated separately because a derivative at a boundary need not predict a finite step.

These predictors were tested as scalar timing rules. They are not methods proven to predict robot reward or “semantic commitment.”

![Step-selection regret of several critical-window proxies](assets/figures/g06_predictor_regret.png)

### G6. More than two modes and higher dimensions

**Research question:** Does increasing the number or separability of modes lead to a more general timing pattern?

Use equally weighted mixtures with **2, 3, 4, 8, or 16 modes** at the vertices of a regular simplex in `M−1` task-relevant dimensions. Component noise is isotropic Gaussian. Choose center covariance so the overall covariance is exactly the identity, then compare two controls:

- **Fixed between-component variance share** `ρ=0.6` (changes pairwise separation as `M` changes).
- **Matched clean center separation** `||c_i−c_j||²=3`, achieved by `ρ=3/(2M)` (does not match noisy separation at every level).

An intervention is one fixed shift **toward a requested component center**, either in physical input units `h=0.2/0.5` or noise units `w=0.2/0.5`. The task reward asks whether the final sample's **nearest center** is the requested center, not whether its hidden generating label was guessed correctly. Use exact mixture scores, 20-step DDIM, **65,536** paired scrambled-Sobol initial draws per main configuration, and five additional scrambles for selected comparisons. The analytical *forward-law Bayes label identification accuracy* is a separate separability diagnostic, not the success reward.

For an ambient-dimensionality control, embed the 8-mode 7D simplex into 32 dimensions by adding 25 irrelevant Gaussian coordinates, then rotate coordinates; by design this adds no new decision information. This is **not** an experiment with a learned high-dimensional robot policy.

![Multimodal forward-law versus finite-DDIM steering](assets/figures/g07_multimodal.png)

---

## Part II — Simpler Gaussian motivation examples, using the native replacement actuator

### G7. A single Gaussian can have a critical window

**Research question:** Do we need multiple modes for steering authority to disappear late in denoising?

Generate a **single scalar standard Gaussian**, no choice modes. Run the exact-score **20-step deterministic DDIM** sampler with *bounded absolute noise replacement* `|w|≤1`. The unsteered seed is `z∼N(0,1)`. At an intervention step `k`, the Gaussian suffix is affine:

\[
X_k'(z,w)=M_k z+B_k w,\qquad |w|\le W,
\]

where `M_k` is how much of the earlier proposal remains and `B_k` is the effect of the replacement command. The reachable outputs are exactly the interval `[M_k z−B_k W, M_k z+B_k W]`. At `k=0`, replacement discards the seed so `M_0=0`; later the center is sample-dependent and the interval usually narrows.

Define a **safe decision reversal** relative to the baseline sign: change positive to negative or negative to positive, and cross at least `7/12` beyond zero on the new side. For each seed, calculate whether *any* bounded command succeeds; integrate over the standard Gaussian seed distribution. This deliberately uses a *threshold criterion without a multimodal density*.

![One-Gaussian operational critical window](assets/figures/g08_gaussian_window.png)

### G8. A single Gaussian can make waiting help or hurt target reachability

**Research question:** Could a partially retained sample create reachable landing outcomes that an early complete replacement cannot reach?

Use the *same scalar Gaussian and same native replacement*. Define the physical landing position `y=E/4`, and success as landing within `±0.05` of a requested target `g`. Test `g=0.25,0.30,0.31,0.35` with the same command bound and also command-bound `W=0.8/1.0/1.2` controls.

Compute whether the *reachable interval* intersects the target band, then integrate the existence event over seeds. Contrast:

- The actual finite 20-step DDIM sampler.
- An **exact clean probability-flow reference** matched by signal/noise level (not by blindly preserving integer `k`).
- A **native replacement plus physical-output displacement cap**, which intersects two constraints rather than replacing the actuator.
- A **freely chosen equal final-output displacement** around the same unedited final sample, under which the timing difference disappears by definition.

These are **oracle reachability** calculations. They are **not** evidence of successful reward-only RL or beneficial latent representations.

![Target bands and sample-dependent reachable intervals](assets/figures/g09_gaussian_target.png)

---

## Part III — Two-coordinate trajectory toy, A/B/C

### Shared geometry, frozen model, tasks and sampling

The path is **nine points joined by eight straight segments** in a 2D plane. It starts at `(-1,0)`, crosses a rectangular obstacle near the middle, and ends at `(1,E/4)`. The nine horizontal coordinates are fixed and equally spaced; a route-shaped basis makes the path arch above/below the obstacle, and a landing-shaped basis sets the endpoint. The entire path is determined by **two numbers**:

- **Route `R`:** drawn from a standardized symmetric Gaussian mixture with center-variance share `0.75` and within-component variance `0.25`.
- **Endpoint `E`:** independent standard Gaussian.

The frozen exact-score diffusion model generates `(R,E)` **without knowing the task**. Each task specifies requested obstacle side `D∈{−1,+1}` and target landing height `g∈{−0.30,−0.10,+0.10,+0.30}`. The side and goal combinations are equally weighted. In the **nominal geometry**, success is **exactly equivalent** to

\[
\underbrace{DR>\frac7{12}}_{\text{safe route on the requested side}}
\quad\text{AND}\quad
\underbrace{|E/4-g|\le0.05}_{\text{accurate landing}}.
\]

This is an *equivalence for the constructed path and task predicate*, not an analogy: the obstacle slab only depends on `R`, and the final point only on `E`. No robot contacts, dynamics, partial observations, or closed-loop replanning are simulated. The 2D coefficient view is often simpler than the eight-segment path drawing.

![The 2D choice-and-precision Gaussian-mixture task](assets/figures/g10_2d_choice_precision.png)

**Intervention:** 20-input exact-score deterministic DDIM, with **one absolute two-coordinate noise replacement** `w=(w_R,w_E)∈[−1,1]²` at selected `k`. `k=0` discards the original noise; at `k>0` the previous clean estimate is retained and the noise component replaced. A zero replacement is not automatically a free pass. For this separable model, the suffix image of the command box is a product of two one-dimensional reachable intervals. Evaluation uses *paired initial noise* across steps when comparing them.

### A. Safe route-reversal authority

**Research question:** Can an intervention still reverse the baseline route safely? When does that ability rapidly decline?

For a prefix, calculate whether any allowable command flips the requested-safe route outcome with a **safe, opposite-side route**. The landing target is deliberately ignored. Use 4,096 independent prefixes, 32 diagnostic commands per prefix in the specified execution freeze, analytic interval checks, and Gaussian/mode controls. Define the operational “critical window” from sustained **75% and 25%** authority crossings, and express its location in both step index and log-SNR. Cross-check required command magnitude, physical displacement and uniform-command switching probability.

**Crucial distinction:** the denominator is prefixes/initial noise draws, not the number of training runs or random commands. A's oracle-style *existence* rate differs sharply from choosing a uniform command.

### B. Full-task attainable success (oracle)

**Research question:** Which intervention step permits the largest fraction of tasks to satisfy **both** clearance and landing, before a learner enters the picture? Does preserving the same partial trajectory explain any intermediate gain?

Calculate exact population feasibility for native replacement at each `k` by finding reachable interval endpoints for `R` and `E`, intersecting them with the two success conditions, and integrating over the initial normal seeds. Use **independent validation** to select a step and **independent final evaluation** with **4,096 paths per signed task**. The selection criterion was fixed before final evaluation; the key outcome must beat both noisiest and latest endpoints by at least 2 percentage points.

Controls include: random commands; additive kicks; common input-displacement boxes `H=0.25,0.50`; RMS controls; matching a frozen endpoint prior to the goal (a diagnostic); clipping and step-grid refinement; zeroing the retained endpoint center; *permuting* centers between task-matched paths; permitting free pass as a separate arm; varying goal magnitude/tolerance/obstacle geometry; and predicting sustained reward loss from A's critical-window bracket. Do **not** mix the separate **exact population** oracle with a paired **finite evaluation bank** estimate.

**Optional fitted-actor baseline:** A separate cross-entropy-method (CEM) search fits a small 96-parameter actor, with 32 optimization rounds × 32 proposals × 64 rewarded contexts = **65,536 reward queries per fit**, five seeds. It uses binary success *and geometric-violation tie-breaking*, so it is **not** reward-only DSRL and does not have C's training objective.

### C. Reward-only DSRL learnability

**Research question:** Does an earlier/pre-window step learn faster when attainable success is comparable? Can a step with higher attainable success also deliver higher learned success?

Freeze four intervention steps **`k∈{0,2,6,11}`**. Train independent terminal-reward controllers with the **same initial noise and task features available to the actor and noise-space critic at every step**, using a bounded squashed-Gaussian actor, executed-action critics, distilled command/noise critics, replay, and automatic entropy tuning. The executed-action critic sees final action coefficients and task; the actor chooses **one command** per context for evaluation.

Every full run has **32,768 fresh terminal binary reward labels** (including a 1,024-label warm-up) and **31,744 updates per optimizer**. Each step uses **five independent training seeds**; final evaluation and initial noises are paired across steps. The *prespecified primary learning-speed comparison* is `k=0` versus `k=2`; `k=6/11` are secondary mechanistic comparisons. Record final reward, reward versus label count, first **two-checkpoint-confirmed** threshold crossing, area under the early learning curve, oracle shortfall, and physical-budget controls. Additional controls use two gradient updates per new label over 65,536 labels and remove irrelevant seed observation at k0.

**Training evidence is distinct from B's oracle.** The actor receives observed **binary rewards**, not B's optimal commands or analytic feasibility labels. Evaluation trajectories are not independent training replications.

![Reward-only learning curves across intervention times](assets/figures/c01_learning_curves.png)

---

## Part IV — Follow-ups D/E/F and H1 diagnostics

### D. Why do reachable successful hard-target commands go unused?

**Research question:** Is step-6 failure caused by failure to *encounter* rewards, to *evaluate* successful commands, or to *select* them with a one-shot actor?

1. **Baseline diagnostics:** Count successful online hard-target labels; re-run actors on previously successful contexts; test whether learned action and command critics rank known success/failure pairs; inspect command magnitudes and gradients toward the feasible command region.
2. **2×2 data-collection/replay experiment:** Cross ordinary vs **task-signed directed exploration** (one quarter of hard proposals sampled from a known favorable command corner) with ordinary vs hard-outcome-stratified replay **for the executed-action critic only**. Keep one executed reward query and one update per post-warm chunk; record extra *unexecuted* proposals separately. Five seeds per arm.
3. **Critic selection diagnostic:** On a common **4,096-context** evaluation bank, offer each critic the **same 17×17 command grid plus its own one-shot actor command** (290 candidates). Select using either the *learned command-space critic* `Q_W` (no candidate denoising at ranking time) or the *learned clean-action critic* `Q_A` (requires deterministic suffix decoding for every candidate). Compare with hindsight best **within that candidate bank**, offline using true success. This is deliberately **not** a compute-matched actor benchmark.
4. **Actor-only continuation:** Freeze terminal critics, do **2,048 extra actor updates with no new reward labels**, and inspect whether an actor can learn to choose commands its critic already values. Compare with a privileged smooth-geometry witness, identified as non-reward-only.
5. **Matched post-hoc entropy comparison:** Starting from the saved terminal critics, use the **same stochastic reparameterized actor-update procedure and minibatch/random-innovation streams**, varying only retention versus removal of the terminal entropy coefficient. This isolates a *post-hoc objective difference*, **not** whether turning off entropy during online exploration helps.

### E. Are intermediate features better observations for learning?

**Research question:** Does observing a more denoised representation improve reward-only steering learning when action time is held fixed?

Cross **action time** (`k=0` or `k=6`) with **feature map** (the initial seed or the deterministic k6 prefix) using equal-width inputs, matched budgets, five seeds and both easy/hard tasks. All actors are trained across the full task mixture; an easy-only evaluation subset has more closely matched oracle ceilings. Record final reward, early-area, threshold crossing and oracle-normalized shortfall.

**Audit qualification:** switching features also changed **both the actor and learned command critic `Q_W` inputs** and potentially subsequent replay/training behavior; the executed-action critic `Q_A` inputs were unchanged. This is a **joint actor–command-critic representation comparison**, **not** an isolated actor-feature ablation.

### F. Task-generalization factorial

**Research question:** Why does performance degrade on altered task geometry and targets—insufficient reachability or a controller that does not transfer its learned command rule?

Evaluate the **original, unretrained actors** across all **24 factorial combinations** of obstacle width, obstacle height, endpoint target set and landing tolerance. Compare each changed factor alone and in combination. Evaluate **4,096 fresh paths per signed task** using common seeds; report both exact attainable success and observed learned reward. Changed target magnitudes include `.20/.35` versus nominal `.10/.30`; changed tolerances include `.035/.075` versus nominal `.05`. Because multiple factors change together in some comparisons, a combined-shift failure cannot be uniquely attributed to one component.

### H1a. Reward-margin geometry and local Jacobians

**Research question:** Do intermediate latents have more favorably aligned sensitivities for route clearance and endpoint precision?

Evaluate derivatives of smooth route and landing margins with respect to the bounded two-coordinate replacement command, using archived local Jacobians and independent audit calculations. Compare an originally normalized margin convention (`.35/.10`) against **equal physical margin units**. The geometry is separable: route and endpoint coordinate directions are *built in*; this is **not** a test of learned semantic disentanglement. Report absolute sensitivities and dimensionless ratios separately.

### G9. Gaussian-to-trajectory equivalence and illustration set

The newer Gaussian-motivation study reduces A/B/C to a **scalar Gaussian threshold**, a **scalar Gaussian landing band**, and **two independent coefficients** for joint choice-and-precision. For the nominal reward, this reduction is **exact**—not a new independently trained diffusion model. Figures and GIFs of the same frozen and steered noise samples can help explain what the equations mean; the animation sample proportions are **task-specific illustrations**, not the aggregate C study.

![Overview of frozen, learned and oracle toy distributions](assets/figures/viz_distribution_sheet.png)

**Animated example — actual eight-segment path geometry:**

![Eight connected path segments: frozen, learned and oracle-steered examples](assets/gifs/04_example_trajectories_8_segments.gif)

- [Easy target: frozen versus learned GIF](assets/gifs/01_easy_frozen_vs_learned.gif)
- [Hard target: frozen versus learned GIF](assets/gifs/02_hard_frozen_vs_learned.gif)
- [Hard target: frozen versus within-command-oracle GIF](assets/gifs/03_hard_frozen_vs_oracle.gif)
- [Eight-segment path examples GIF](assets/gifs/04_example_trajectories_8_segments.gif)

---

## Provenance and reproducibility guide

These descriptions were checked against the archived **original study reports and code**, not inferred solely from the final paper:

- Original scalar study: `toy_experiments/mixture/{README.md,config.json,src/*.py,results/*.csv}` (the `toy_experiments(5).zip` archive).
- Standardized and quantile extensions: `standardized_mixture_sweep/{README.md,*.csv}` and `CS2243_Separation_Multimodal_Overleaf/{main_detailed.tex,sections/multimodal_separability.tex,data/,analysis_scripts/}`.
- Simple Gaussian study: `gaussian_motivation/{REPORT.md,DERIVATIONS.md,REVIEW_NOTES.md,FIGURES/,scripts/}`.
- Trajectory: `critical_window_abc/{shared/SPEC.md,REPORT.md,experiment_a/,experiment_b/,experiment_c/}`.
- Follow-ups: `critical_window_abc/followup/{REPORT.md,d/,e/,f/,critic_search.csv,review/}`.
- Independent cross-checks: `research_audit/{INDEPENDENT_AUDIT.md,CLAIM_VERIFICATION.md,FINAL_VERDICT.md}`, plus the **audit-corrected** Motivation archive's `CLAIM_AUDIT.md`.
- Explanatory GIFs: archived `CS2243_Toy_Distribution_GIFs` plotting code/checkpoint; **not** additional training replicates.

The three Markdown files are self-contained explanations with locally included figures and GIFs. They do not bundle the full experimental repository, trained actor archives or 160-MB A/B/C source archive; path references above identify where to go for exact reproduction and raw seeds.
