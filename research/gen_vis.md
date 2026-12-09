# CS2243 — Explanatory Visualizations for Toy Experiments

## Objective

Create a small collection of **publication-quality explanatory figures** that make our completed toy experiments understandable to readers who have not seen the implementations.

The target audience is our CS2243 project group and, eventually, readers of our research report.

Our existing plots document experimental results, but some experiments remain difficult to understand intuitively, especially the eight-move planar trajectory, intervention semantics, critical windows, and the distinction between attainable and learned success.

**Prioritize intuitive understanding, scientific accuracy, and visual clarity over adding more analytical detail.**

This is a visualization task, not a new experimental project.

## 1. Source Materials

Use the original code, configurations, and results in:

- `research/`

Use the latest audit-corrected manuscript as the reference for our current interpretation:

- `researchCS2243_Motivation_Audit_Corrected_Overleaf/`

Also consult the independent research audit and existing toy experiment summary if available.

Resolve actual paths before proceeding.

**Important:** Inspect the original toy implementation before drawing the trajectory or describing the intervention. Do not infer the geometric setup from the manuscript alone.

Use original code and raw numerical results as the primary sources. If the manuscript and code disagree, investigate the discrepancy.

Reuse existing visualizations where appropriate rather than recreating them unnecessarily.

## 2. Required Figures

### Figure 1 — Understanding the Trajectory Toy

**Highest priority.**

Create an intuitive illustration of the eight-move, two-dimensional trajectory task.

Show:

- Starting position.
- Obstacle geometry.
- Possible route choices.
- Target position and acceptable landing region.
- A successful trajectory.
- Representative unsuccessful trajectories, such as an obstacle violation or incorrect landing.
- How the route latent \(R\) and endpoint latent \(E\) influence the trajectory.

Use the actual geometric construction from the code.

If useful, make this a two-panel figure:

**Panel A:** The task geometry and examples of successful/unsuccessful paths.

**Panel B:** How changes in the two latent coordinates affect route and landing.

Clearly distinguish illustrative trajectories from trajectories reconstructed from actual experiment outputs.

Do not invent robot dynamics, collision rules, or geometric constraints.

The reader should understand the task without reading the implementation.

### Figure 2 — What Is a Critical Window?

Explain why a bounded intervention can lose the ability to reverse a route decision as denoising proceeds.

Combine:

1. An intuitive depiction of steering the same type of trajectory at early, intermediate, and late timesteps.
2. The existing experimental curve of safe route-reversal authority versus intervention timestep.

Use the verified Experiment A results.

For the nominal setting, relevant reference values include approximately:

- Step 0: 100% safe route-reversal authority.
- Step 8: 66.32%.
- Step 11: 17.82%.
- Step 14: 0%.

Verify the precise configuration and values before plotting.

Clarify that this is an **operational critical window under a particular intervention budget and mechanism**, not proof that semantic decisions universally become fixed at those timesteps.

The Gaussian-null control may be added if it improves understanding without overcomplicating the figure.

Do not suggest that the critical window necessarily identifies the reward-optimal steering step.

### Figure 3 — Attainable Success Versus Learned Success

Create a clean comparison of intervention steps 0 and 6.

Use the verified nominal trajectory-toy results:

| Measurement | Step 0 | Step 6 |
|---|---:|---:|
| Attainable success | 50.00% | 59.81% |
| Learned actor success | 50.00% | 48.17% |

The figure should make the following distinction immediately clear:

**The intervention at step 6 can achieve better outcomes, but the learned controller does not exploit that additional opportunity.**

Use a grouped bar chart, paired comparison, or another clear visual format.

Annotate the approximately 11.64-percentage-point attainable-versus-learned gap at step 6.

Clearly identify attainable results as oracle calculations over the feasible intervention set, and learned results as final reward-only controller performance.

Do not imply that the two measurements use identical optimization procedures.

This should be one of the central figures in the report.

### Figure 4 — How Experiments A/B/C and the Follow-ups Fit Together

Create a conceptual framework:

**Bounded control authority → Task reachability → Learned intervention selection → Realized task success**

Explain which experiments investigate which part:

- **Experiment A:** Whether bounded interventions retain authority to reverse a task-relevant decision.
- **Experiment B:** Whether the reachable action set contains successful outcomes.
- **Experiment C:** Whether reward-only learning exploits those opportunities.
- **Follow-up experiments:** Exploration, critic ranking, actor selection, entropy, and representation-related mechanisms.

Make clear that these are distinct diagnostic layers.

Do not imply that the arrows establish causal relationships or that the corresponding probabilities multiply.

Use concise labels and minimal text.

The figure should be suitable near the beginning of the toy-experiment section as a conceptual roadmap.

### Figure 5 — Why Intermediate Steering Is Not Universally Better

Visualize the contrast between the nominal task and the held-out altered configuration.

The nominal experiment shows a positive attainable-success advantage for step 6, whereas the held-out configuration reverses the comparison.

Relevant reported contrasts:

- Nominal: approximately +9.8 percentage points for step 6 over step 0.
- Altered configuration: approximately −15.93 percentage points.

**Recompute or verify the exact values and comparison populations before plotting.** The nominal comparison appears in slightly different estimates across reports; do not silently combine incompatible estimators or sample populations.

Show the results in a way that makes the reversal visually obvious.

Explain that the held-out configuration changed multiple task properties, including obstacle geometry, aperture, and targets. It does not isolate which change caused the reversal.

The visual conclusion should be:

**An intermediate steering advantage can depend strongly on task configuration.**

Do not use the nominal improvement as evidence of a general optimal intervention timestep.

## 3. Optional Figures

Only create these if they provide substantial explanatory value beyond the five required figures.

### Optional A — Critic Search Versus One-Shot Actor

Illustrate:

- A learned actor selecting one steering command.
- A fixed bank of 290 candidate commands.
- Ranking using the learned command-space critic.
- Ranking after deterministic denoising using the learned clean-action critic.
- Offline oracle selection from the same candidate bank.

Use the verified hard-task success values, including approximately 0.52% for the one-shot actor and 20.61% for the critic-selected candidate-bank comparisons.

Make the **290-candidate versus one-command compute difference** explicit.

Do not imply that the learned critics are equivalent in computational cost, even if their success rates match.

This visual should explain why candidate coverage and learned actor selection are different questions.

### Optional B — Why Reward Geometry Depends on Units

A small visualization showing that the apparent relative-conditioning advantage at step 6 reverses when the route and landing margins are expressed in equal physical units.

Use the existing H1a analysis and the independent audit.

This is primarily a methodological illustration. It should not imply that the toy demonstrates the emergence of semantic reward directions.

## 4. Visual Design

Use a consistent visual language across the figure collection.

Requirements:

- Publication-quality typography and labels.
- Consistent colors for initial, intermediate, and late intervention.
- Consistent trajectory and obstacle conventions.
- Clear legends and units.
- Readable at typical research-paper column widths.
- Suitable for both PDF reports and slides.
- Avoid decorative elements that do not communicate scientific information.

Prefer Matplotlib, SVG, or another reproducible vector-based workflow.

Deliver each figure in:

- **PDF** for LaTeX/Overleaf.
- **SVG** where feasible, for editing.
- **PNG** for quick preview.

Create editable plotting source files.

Do not generate an AI illustration when accurate geometric plotting is possible.

## 5. Scientific Accuracy Requirements

Before finalizing each figure:

1. Identify the code or result files supporting it.
2. Verify numerical values and experiment configurations.
3. Confirm the definitions of route success, safe trajectory, endpoint success, and joint success where relevant.
4. Distinguish actual experiment results from illustrative examples.
5. Keep native noise replacement distinct from additive perturbations.
6. Avoid presenting actuator-dependent findings as universal denoising behavior.
7. Preserve the independent audit's corrections and limitations.

In particular:

- H1a's reported conditioning advantage is normalization-dependent.
- The H1b feature experiment changed both actor and command-critic inputs.
- The nominal intermediate oracle advantage reverses in an altered task configuration.
- Critic search uses many candidates and is not compute-matched to the one-shot actor.
- Post-hoc entropy removal is not evidence about modifying online RL training.

Do not introduce unsupported interpretations through captions, visual design, or annotations.

## 6. Resource Constraints

No new robotic experiments, model inference, or training.

No new RL training or diffusion-model training.

No expensive toy sweeps.

Lightweight CPU computation is allowed for:

- Reconstructing the exact toy geometry.
- Plotting existing archived trajectories.
- Recomputing statistics from saved results.
- Regenerating existing analytical curves.
- Checking figure labels and values.

If a requested illustration requires unavailable archived data, create a clearly labeled schematic from the verified equations instead of fabricating a trajectory.

## 7. Deliverables

Create a separate directory:

`research/toy_visualizations/`

Organize it approximately as follows:

```text
toy_visualizations/
├── figures/
│   ├── 01_trajectory_toy.pdf
│   ├── 01_trajectory_toy.svg
│   ├── 01_trajectory_toy.png
│   ├── 02_critical_window.*
│   ├── 03_attainable_vs_learned.*
│   ├── 04_mechanism_framework.*
│   └── 05_timing_counterexample.*
├── scripts/
│   └── ...
├── README.md
├── FIGURE_CAPTIONS.md
├── SOURCE_MAP.md
└── INTEGRATION_SUGGESTIONS.md
```

Additional optional figures can follow the same naming convention.

### `README.md`

Explain what each figure illustrates and how to regenerate it.

### `FIGURE_CAPTIONS.md`

Provide publication-ready captions with important experimental definitions and qualifications.

### `SOURCE_MAP.md`

For each figure, identify the source code, configuration, and data files used.

### `INTEGRATION_SUGGESTIONS.md`

Recommend which figures should appear in:

1. The four-page toy experiment summary.
2. The comprehensive Motivation report.
3. A possible final research paper.
4. Group presentation slides.

Identify existing figures that these new visuals could replace to avoid redundancy.

## 8. Review

Use an independent reviewer at High reasoning effort to verify:

- Geometric fidelity to the trajectory implementation.
- Numerical accuracy.
- Correct intervention semantics.
- Consistency of labels, legends, and captions.
- Whether simplified visualizations remain scientifically faithful.
- Whether any diagram implies a stronger conclusion than the experiments support.

Resolve substantive issues before finalizing.

## 9. Final Output

Provide a compact contact sheet showing all completed figures.

Briefly explain the purpose and intended placement of each.

Report any scientific ambiguities or data limitations discovered during implementation.

**Do not modify the existing Overleaf manuscript or toy experiment summary yet.**

The goal is to produce a reusable, scientifically accurate visual explanation of the completed toy study, not additional experimental evidence.