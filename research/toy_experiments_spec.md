# Task: Develop Theory-Motivated Toy Experiments for Our CS2243 Project

Inspect the current `CS2243Project` repository **selectively**, focusing on the code, experiments, notes, and reports relevant to intervention timing and critical windows. Use existing summaries to locate the important evidence; do not exhaustively read unrelated files.

We are reconsidering the narrative of our CS2243 research project. Although our empirical results are interesting, they do not establish a consistently compelling advantage for adaptive timestep selection. However, we believe the underlying research question is well-motivated and deserves a more systematic investigation.

**Our goal is to develop a stronger, theory-motivated narrative supported by carefully designed toy experiments that explain when, why, and how the timing of interventions in diffusion policies matters.**

For now, focus on research analysis and experimental design. **Do not implement experiments, modify existing code, or launch training/sampling jobs.**

## Research Priorities and Scope Constraints

We are approaching the final stage of the class project. We want a **focused, falsifiable mechanistic story**, not a new open-ended research program.

- **Propose exactly 3 primary toy experiments**, each developed in depth, and **at most 2 optional extensions** described briefly. The categories in Section 2 are a menu of possible directions, **not six required experiments**.
- **Prioritize depth over breadth.** Prefer a small set of low-dimensional, CPU-feasible models with exact scores, known posteriors, or otherwise analytically characterized denoising dynamics. Introduce learned models only when required to isolate a phenomenon.
- **Isolate competing explanations.** A toy that merely exhibits an intermediate best timestep is insufficient; specify what makes the effect occur, what would falsify that mechanism, and which baseline or counterexample distinguishes it from alternatives.
- **Make negative results part of the question.** Explain when critical windows fail to predict effective intervention times, when timing barely matters, and when a good fixed timestep leaves little or no headroom for adaptivity.
- **Connect to observed results.** Each primary experiment should address at least one documented phenomenon, such as intermediate-timestep advantages, control-strength confounding, limited adaptive headroom, or guidance-versus-branching differences. Cite supporting repository paths and avoid treating a conjecture as an established finding.
- **Control token and compute costs.** Rely primarily on the repository and selective source inspection. Avoid broad literature searches unless a specific missing result makes them essential.

### Concepts to Keep Separate

Define and analyze these quantities independently rather than assuming they coincide:

1. **Decision formation:** When information about a discrete action/strategy becomes detectable in a denoising trajectory or posterior.
2. **Decision commitment:** When the final decision becomes hard to reverse **under a specified intervention family and budget**.
3. **Intervention effectiveness:** When intervening produces the largest downstream task improvement, potentially depending on the objective, sampler, and controller.

Differentiate intrinsic properties of the data distribution from features introduced by the noise schedule, finite-step sampler, intervention parameterization, or diagnostic method. A critical-window statistic is not automatically an optimal-timestep rule.

### Comparison and Validation Standards

- Compare **equal latent/noise-space perturbation budgets** and **equal downstream-effect budgets** as *separate* analyses. State which is being held fixed; avoid using strength normalization as an automatic substitute for physical/latent intervention constraints.
- Distinguish the optimal **global fixed** timestep from a **state-conditioned oracle** with privileged information and from a **realizable adaptive selector** restricted to information available at deployment. Quantify the achievable headroom and the value of accessible information.
- Control search budget, sampler choice, noise coupling, and metric/feature scaling. Include Gaussian/null or otherwise appropriate counterexamples and negative controls.
- Use paired sampling where applicable, replicate key comparisons, and validate any selected timestep rule on held-out toy instances or seeds; do not tune the diagnostic and evaluate it on exactly the same evidence without disclosure.

### Expected Output Size

Target **2,500–4,000 words** for the main proposal, excluding essential equations, compact tables, and repository references. Give detailed treatment only to the 3 primary experiments; summarize optional extensions concisely. If depth and coverage conflict, prioritize the three primary experiments.

## 1. Understand the Current Project

Start from the highest-value existing summaries and experiments, then open implementation files only as needed to verify assumptions and proposed reuse:

- `notes/plan_adaptive_dsrl.md`: Original motivation and formulation.
- `exp_13_kick_headroom_dip_2026-11-10.md`: Control authority, normalization, and adaptive-timestep headroom.
- `exp_14_critical_windows_2026-11-10.md` and `scripts/exp14/`: Critical-window measurements and the existing two-route obstacle toy.
- `exp_15_window_rule_2026-11-24.md`: Critical windows as predictors of effective steering timesteps.
- Relevant experiments from `exp_19`–`exp_28`: Single-step guidance, branch-and-select, commitment, support, energy alignment, and learned critics. Use summaries to choose the relevant subset rather than reading every artifact in full.
- `STEERING-RESULTS-2026-12-06.md` and the reports under `report/`.

Inspect the relevant sampling implementations and diagnostics selectively to verify the actual intervention, timing-index convention, and evaluation protocol. Point to specific repository paths in your assessment; if a claim cannot be verified efficiently, mark it as uncertain.

Identify:

1. What hypotheses motivated the original project?
2. Which hypotheses have empirical support?
3. Which are unsupported, contradicted, or confounded?
4. What mechanistic explanations have emerged?
5. Which questions remain unanswered?

Pay particular attention to the distinction between **when a decision forms, when it becomes difficult to change, and when an intervention is most effective**. These are related but not necessarily equivalent.

Do not assume that the original adaptive-DSRL framing must remain our main contribution.

## 2. Develop a Toy-Experiment Framework

Choose **3 complementary primary toys** that isolate distinct mechanisms governing steering effectiveness across denoising timesteps. Present up to **2 optional extensions** only if they address an important question not already covered.

Prioritize mathematically tractable examples with known ground-truth structure. Ideally, begin with an analytically solvable or numerically exact diffusion model before introducing learned denoisers or reinforcement learning.

Treat the following six directions as **candidate ideas rather than required deliverables**. Combine, simplify, or reject them if a smaller suite isolates the science more cleanly. Do not write six full proposals.

### A. Gaussian Mixture Models and Mode Commitment

Investigate conditional Gaussian mixtures in which the diffusion policy must resolve discrete choices.

For example, a two-component mixture can represent choosing between two strategies or trajectories.

Study:

- How posterior mode probabilities evolve through denoising.
- Whether an identifiable critical window emerges.
- How mode separation, component covariance, mixture imbalance, dimensionality, and noise schedule affect its location and width.
- How interventions at different timesteps change the probability of switching modes.
- How intervention effectiveness relates to the critical window.
- Whether the effect persists when perturbation strength is normalized.

Compare against unimodal Gaussian controls and the existing Gaussian-null methodology.

Where possible, derive predictions analytically from the exact posterior, score function, or denoising dynamics.

### B. Hierarchical Decisions and Multiple Critical Windows

Construct toy action distributions with several qualitatively different decisions.

For example:

- An early strategic choice between two routes.
- A later continuous adjustment of the destination.
- A discrete gripper or contact decision.
- A final precision adjustment.

Investigate whether these different features have distinct commitment windows and whether steering effectiveness depends on the feature targeted by the objective.

Determine whether the policy exhibits genuinely separate decision windows or whether apparent differences arise from feature scales, covariance structure, or the diffusion schedule.

This is particularly relevant to our original hypothesis that early steering helps strategy selection while late steering helps precision.

### C. State-Dependent Windows and Adaptive-Timestep Headroom

Construct controlled settings in which the optimal steering timestep either:

1. Is approximately constant across states.
2. Differs meaningfully across states.
3. Differs across states but cannot be predicted reliably from the policy's observations.

Compare a globally optimal fixed timestep against a state-dependent oracle, a learned timestep selector, and simple window-based rules.

Quantify the maximum achievable advantage of adaptive selection and distinguish genuine state-dependent headroom from selection noise or privileged oracle information.

This should help explain why our real-world experiments often find little benefit from adaptive timesteps despite measurable critical windows.

### D. Control Authority Versus Decision Timing

Separate the effects of a critical decision window from the changing ability of an intervention to influence the final action.

Study timestep-dependent sensitivities of the deterministic denoising map, including the Jacobian of the final action with respect to the intervened latent.

Compare at least two control budgets:

- Equal perturbation magnitude in latent/noise space.
- Equal empirical effect on the final action, using a suitable RMS sensitivity or coupled-output-distance normalization.

Investigate whether the apparent optimal timestep changes under strength matching.

Consider anisotropic or feature-specific control authority, not merely total action displacement.

Connect these experiments to the equal-strength and headroom results from Exp 13.

### E. Support, Energy Alignment, and Search Budget

Build toy settings where the desired action is:

- Well supported by the frozen policy.
- Rare but achievable.
- Essentially absent from its output distribution.

Compare single-step gradient guidance, branch-and-select, and, where informative, learned residual steering.

For branch-and-select, vary the number of candidates \(N\) and compare different energy functions:

- Ground-truth task objective.
- Misaligned or incomplete surrogate.
- Learned value function with controlled approximation error.
- Uncertainty-aware or conservative value estimate.

Investigate why increasing \(N\) can make early branching worse under an exploitable energy, and why improving energy alignment can move the optimal timestep earlier.

Separate the effects of candidate diversity, available support, optimization over an imperfect energy, and timestep-dependent controllability.

These experiments should directly connect to the findings in Exp 21–28.

### F. Geometric Obstacle-Avoidance Toy

Examine whether the existing two-route obstacle toy in `scripts/exp14/toy.py` can be extended rather than replaced.

Potential extensions include:

- Different obstacle configurations and route separations.
- Explicit task rewards for successful navigation.
- States before and after a route choice.
- Separate route-selection and precision objectives.
- Single-intervention versus repeated-intervention experiments.
- Closed-loop rollouts to distinguish action-level effects from long-horizon success.

A geometric toy may provide a more intuitive visualization than a Gaussian mixture alone, but it should preserve a clear connection to the underlying mathematical mechanisms.

## 3. Theoretical Analysis

For each **selected primary** toy, identify what can be established mathematically and what must be tested empirically. Aim for at least one analytically tractable anchor example; do **not** force exact derivations for mechanisms dominated by learned critics or other model error.

Where feasible, derive or characterize:

- The posterior distribution over discrete decisions at noise level \(t\).
- Expected decision uncertainty and its evolution.
- Operational definitions of decision commitment and critical-window width.
- The relationship between commitment and intervention-induced mode switching.
- Timestep-dependent control sensitivity.
- Conditions under which earlier or later steering should be preferable.
- Conditions under which adaptive timestep selection can outperform the best fixed timestep.
- The limitations imposed by support and imperfect steering objectives.

Use the actual discrete sampler conventions implemented in our project. Distinguish mathematical statements about idealized continuous-time diffusion from observations that depend on finite-step DDIM, Euler flow, clipping, or a specific intervention parameterization.

A particularly useful result would be an analytically transparent model that predicts when a distinct decision/commitment window emerges—and when a matched Gaussian or other null can produce similar diagnostics. Avoid assuming that multimodality alone guarantees a special window.

However, do not assume that such a result must hold. Identify counterexamples and limitations.

## 4. Experimental Design and Diagnostics

For each **selected primary** toy, propose:

- The exact data-generating distribution or environment.
- The diffusion/flow model and sampler.
- The intervention mechanism.
- The specific hypothesis being tested.
- Independent variables and relevant ablations.
- Evaluation metrics and visualization ideas.
- Expected qualitative behavior and the mathematical reasoning behind it.
- Alternative outcomes and their interpretations.
- Necessary control experiments.
- Estimated implementation difficulty and compute cost.

Prioritize interpretable measurements, such as:

- Posterior mode entropy and mode-switch probability.
- Resolved and open fractions from Exp 14.
- Critical-window midpoint and width.
- Final-action sensitivity to interventions.
- Task reward, mode-selection accuracy, and within-mode precision.
- Success or reward versus steering timestep.
- Adaptive-versus-fixed regret.
- Steering improvement versus candidate count and computational cost.

Use paired random seeds/noise where possible, confidence intervals, and held-out validation for rules chosen from experiments.

Ensure that comparisons across timesteps do not inadvertently conflate control strength, search budget, or sampler differences.

## 5. Connect the Toys to the Existing Results

Map the three selected primary toys to the empirical phenomena below. The suite need **not** reproduce every phenomenon; identify which observations remain unexplained, and explain the limits of each claimed connection.

In particular:

1. Intermediate steering sometimes outperforms initial-noise steering.
2. Steering too late can lose effectiveness because task-relevant decisions have already formed or control authority has diminished.
3. Critical-window locations can be similar across task phases.
4. Adaptive timestep selection often fails to outperform a good fixed timestep.
5. Gradient guidance and branch-and-select can favor different intervention times.
6. Branch-and-select depends on the support of the desired behavior.
7. Imperfect energies or critics can change the preferred timestep as candidate count grows.
8. Some apparent critical-window effects can be explained by Gaussian statistics or the noise schedule.

Distinguish mechanisms already supported by experiments from speculative explanations.

The toy examples should clarify the real-world findings, including the negative results, rather than being designed solely to produce favorable outcomes.

## 6. Recommend a Stronger Paper Narrative

After developing the three primary experiments, suggest **two concise candidate narratives** for our final project (not full paper drafts).

For example, one possibility is:

**"When Does Steering Matter? Decision Commitment, Control Authority, and Intervention Timing in Diffusion Policies."**

This would shift the focus from proposing an adaptive-timestep algorithm to understanding the underlying structure of intervention timing.

Other possible narratives might emphasize critical windows, intervention-specific timing, or the limitations of adaptive timestep selection.

For each narrative, explain:

- The central scientific question.
- The main hypothesis or claim.
- Which toy experiments would establish the mechanism.
- Which existing robot experiments would provide external validation.
- What evidence is still missing.
- Which claims would be too strong given the current results.

Be critical. We want a defensible, insightful project, not a narrative that artificially exaggerates our results.

## 7. Deliverables

Write a focused research proposal containing:

1. **Current project assessment (concise):** Supported findings, negative results, unresolved confounders, and relevant repository paths.
2. **Exactly 3 primary toy experiments:** For each, give the mathematical model, isolated mechanism, hypothesis and competing explanation, analytically testable prediction (where feasible), concrete protocol and metrics, controls/counterexamples, possible outcomes, relation to project evidence, and rough CPU/GPU cost.
3. **Priority and minimal-suite rationale:** Explain why these 3 complement each other, their scientific value, and which one to run first. Include no more than 2 briefly described optional extensions.
4. **Theory roadmap:** Focus on derivations worth attempting and counterexamples likely to be decisive; label conjectures clearly.
5. **Narrative options:** Two candidate paper narratives with claims supported now versus claims that would require new evidence, plus a concise order for toy motivation and robot validation.
6. **Implementation roadmap (planning only):** Specific existing files to reuse, minimal new components, dependencies, and feasible compute estimates.

Keep the main proposal to approximately **2,500–4,000 words** (excluding equations/tables/references). Avoid repeating the same description in multiple sections. Suggested output location: `research/toy_experiments_proposal.md` (create the directory if needed).

Prefer a few deeply informative, carefully controlled experiments over many superficial demonstrations.

**Do not implement or train anything in this pass. Deliver the critical assessment and proposal first so we can decide what is worth pursuing.**

The final goal is not necessarily to demonstrate that adaptive timestep selection is superior. It is to provide a principled understanding of **when diffusion policies make decisions, which decisions remain steerable, and how these properties determine the effectiveness of different interventions.**
