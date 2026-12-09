# CS2243 — Minimal Gaussian Toy Models for Motivating Diffusion Steering

## Objective

We want to develop a **simpler, mathematically transparent motivation for studying intervention timing in frozen diffusion policies**.

Our existing Gaussian-mixture and critical-window A/B/C experiments contain useful results, but the eight-segment trajectory construction makes some of the underlying mechanisms unnecessarily difficult to understand.

Instead of introducing a trajectory environment immediately, investigate whether the important mechanisms can be demonstrated using one-dimensional Gaussian distributions and simple two-dimensional Gaussian mixtures.

The intended narrative is:

1. Why can late steering lose effectiveness?
2. Why might intermediate steering sometimes outperform initial steering?
3. Why does greater attainable success not necessarily imply better learned performance?
4. How do these observations motivate studying steering timing in robotic diffusion policies?

**The simpler examples should motivate the robotics question, not be presented as explanations derived from the robotic results.**

This is primarily a mathematical simplification and visualization task.

## 1. Review Existing Implementations

Start by inspecting the original Gaussian-mixture experiments and trajectory Experiments A/B/C in `research/`.

Verify:

- The exact score models and diffusion schedule.
- Deterministic DDIM sampling.
- Native bounded noise-replacement interventions.
- The effect of intervention timestep on reachable final outputs.
- The relationship between the trajectory toy's route and landing variables.
- Existing analytical and numerical controls.

Do not assume that results from additive perturbations transfer to noise replacement.

Determine which previous results can be recovered exactly using lower-dimensional models.

Reuse existing implementations and results wherever possible.

## 2. Toy 1 — One-Dimensional Gaussian: Loss of Steering Authority

Consider a frozen diffusion model generating a scalar Gaussian variable.

Define a simple threshold task, such as requiring the final output to exceed a specified value.

Under the existing bounded noise-replacement intervention, characterize the set of final outputs reachable from a fixed initial noise sample at each intervention timestep.

Where the mapping is affine, derive an expression of the form

\[
x_{\mathrm{final}}=m_k(z)+b_k w,\qquad |w|\le 1.
\]

Derive or compute:

- The reachable interval.
- Whether the intervention can cross the task threshold.
- The probability that a bounded intervention can change the task outcome.
- How that probability varies across denoising steps.

Use exact calculations where possible and verify them numerically.

**Main question:** Can a critical-window-like decline in steering authority appear without multimodality or semantic mode selection?

Compare with the existing Gaussian-null results from Experiment A.

Clearly distinguish genuine properties of the model from effects of the intervention parameterization and diffusion schedule.

Do not claim that critical windows are universal.

## 3. Toy 2 — One-Dimensional Gaussian: Intermediate Reachability

Keep a scalar Gaussian diffusion model, but change the objective.

Success now requires the generated scalar to land inside a narrow target interval rather than merely crossing a threshold.

Study whether intermediate bounded noise replacement can make successful outputs reachable that were not reachable through initial replacement.

Analyze:

- Reachable intervals across timesteps.
- Probability that the target interval intersects the reachable set.
- Initial versus intermediate attainable success.
- The role of retaining a partially denoised sample.
- Dependence on target location and intervention magnitude.

Use the Gaussian endpoint coordinate of the existing trajectory toy as a starting point.

Choose illustrative parameter settings that yield a clear and reproducible result.

Importantly, check whether the result survives:

1. Sampler refinement or the exact-flow reference.
2. Reasonable nearby target settings.
3. Comparison under matched physical-output displacement budgets.

If an intermediate advantage exists only under native replacement or a narrow parameter configuration, say so explicitly.

**Main question:** Can waiting until an intermediate timestep create additional reachable successful outcomes?

Do not assume the answer must be yes.

## 4. Toy 3 — Two-Dimensional Gaussian Mixture: Choice and Precision

Next consider a two-dimensional generated output

\[
X=(R,E),
\]

where:

- \(R\) is drawn from a bimodal Gaussian mixture and represents a binary choice.
- \(E\) is drawn from a Gaussian distribution and represents continuous target precision.

Define success using two simple conditions:

1. The generated choice must be correct.
2. The generated continuous coordinate must lie sufficiently close to a target.

Verify whether this formulation is mathematically equivalent to the route-and-landing success conditions of our existing A/B/C toy.

If the equivalence is exact, reuse the original model, intervention, and numerical results directly.

Visualize the problem as:

- A two-dimensional output distribution.
- A success region defined by the task constraints.
- Reachable output regions under bounded steering.
- How those regions change with intervention timestep.

Make clear which quantities are sample-dependent and which are population averages.

Connect this representation to:

- Experiment A: Loss of decision-reversal authority.
- Experiment B: Attainable joint success.
- Experiment C: Learned-controller performance.

Use the existing nominal step-0 versus step-6 comparison, subject to verification:

| Measurement | Step 0 | Step 6 |
|---|---:|---:|
| Attainable success | 50.00% | 59.81% |
| Learned success | 50.00% | 48.17% |

Explain why the attainable-versus-learned gap matters without asserting that it is caused by a single mechanism.

Include the existing held-out configuration where the intermediate attainable advantage reverses.

## 5. Learnability: What Can We Actually Demonstrate?

Determine whether the existing RL results can be explained directly using the simplified two-dimensional representation.

In particular:

- Describe the geometry of successful steering commands.
- Explain why a successful command can be attainable but difficult for an RL controller to find or select.
- Relate this to existing hard-target and critic-search experiments.
- Distinguish command availability, critic ranking, and actor selection.

**Do not run new RL training.**

Use existing training results as evidence.

Be precise: an analytical reachable-set calculation cannot, by itself, establish faster or slower learning.

Also preserve the previous audit's findings:

- H1a conditioning claims depend on margin normalization.
- H1b changed both actor and command-critic representations.
- The nominal intermediate advantage does not generalize to every task configuration.
- Critic-search comparisons use substantially more candidate evaluations than one-shot actor execution.

## 6. Required Visualizations

Create a small set of clear, publication-quality explanatory figures.

### Figure 1 — Gaussian Critical Window

Show reachable output intervals at early, intermediate, and late timesteps, alongside the measured probability that steering can change a threshold decision.

### Figure 2 — Intermediate Target Reachability

Show a narrow target interval and how its intersection with the reachable output interval changes with timestep.

Highlight the role of retained partial samples.

### Figure 3 — Two-Dimensional Choice and Precision

Show the Gaussian-mixture distribution, task-success region, and feasible steering regions for representative initial noise samples.

This figure should make the original trajectory toy understandable without showing an obstacle.

### Figure 4 — Attainable Versus Learned Success

Compare the existing step-0 and step-6 oracle and learned-controller results.

### Figure 5 — Limits of Intermediate Steering

Show the nominal intermediate advantage and the held-out reversal, with consistent metrics and clearly identified task configurations.

Reuse verified numerical results. Clearly label conceptual illustrations versus actual experimental outputs.

Export figures as PDF, SVG, and PNG, with reproducible plotting scripts.

## 7. Scientific Questions to Resolve

Answer the following explicitly:

1. Which critical-window findings require multimodality, and which occur in a simple Gaussian?
2. Which intermediate-reachability findings follow from native noise replacement rather than the probability distribution itself?
3. How much of the two-dimensional trajectory toy can be represented exactly without the trajectory decoder?
4. Which conclusions survive intervention-budget normalization and sampler refinement?
5. Which results demonstrate differences in attainable success, and which actually demonstrate learning differences?
6. Which original motivations remain hypotheses rather than experimentally established properties?

For each result, distinguish analytical derivation, existing empirical evidence, and new lightweight verification.

A useful negative result is preferable to an artificially selected positive example.

## 8. Constraints

- No robotic simulations or inference.
- No diffusion-model training.
- No new RL training.
- No GPU-intensive computation.
- No broad parameter searches.
- Lightweight CPU numerical verification is allowed.
- Preserve all original experiments and reports.
- Do not modify the existing Overleaf manuscript yet.

Avoid repeating the full A/B/C experimental suite. The purpose is simplification, not another comprehensive study.

## 9. Deliverables

Create a separate directory, such as:

`research/gaussian_motivation/`

Produce:

- `REPORT.md` — A concise, self-contained explanation of the three toys, their motivation, derivations, results, and implications.
- `DERIVATIONS.md` — Mathematical details and assumptions.
- `FIGURES/` — Explanatory visualizations in vector and preview formats.
- `scripts/` — Reproducible lightweight analytical and plotting code.
- `SOURCE_MAP.md` — Mapping between new results and existing A/B/C evidence.
- `INTEGRATION_NOTES.md` — Recommendations for using these examples in the Motivation section.
- `REVIEW_NOTES.md` — Scientific limitations and questions requiring independent verification.

The report should be understandable to someone familiar with basic probability and diffusion models but unfamiliar with our robotic or trajectory experiments.

## 10. Independent Review

After completing the work, prepare the output for review by the existing independent audit session.

The reviewer should verify:

- Mathematical derivations.
- Equivalence to the original toy when claimed.
- Correct intervention semantics.
- Analytical versus numerical conclusions.
- Sampler and budget dependencies.
- Whether the simplified examples genuinely support the proposed motivations.

Do not treat previous reviews as proof that the new explanations are correct.

## Final Goal

Determine whether a progression from a **1D Gaussian threshold task**, to a **1D Gaussian target task**, to a **2D Gaussian mixture with joint success constraints** provides a simpler and scientifically defensible motivation for studying intervention timing in frozen diffusion robot policies.

Keep the results clear, compact, and honest.

**Do not rewrite the main paper yet.** We will decide how to incorporate these examples after reviewing the new report and figures.