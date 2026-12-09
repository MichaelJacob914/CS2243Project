# CS2243 — Unified Critical-Window Toy Study (Experiments A/B/C)

Study outputs: [unified report](toy_experiments/critical_window_abc/REPORT.md) · [reproduction instructions](toy_experiments/critical_window_abc/README.md) · [independent review records](toy_experiments/critical_window_abc/review/). The original specification follows.

## Role and Objective

Act as the **principal investigator, implementation lead, and final integrator** for a complete scientific investigation of intermediate-timestep steering in frozen diffusion policies.

You are explicitly encouraged to spawn and coordinate sub-agents.

**Your task is to implement, execute, independently review, and report Experiments A, B, and C. Do not stop after producing another research proposal.**

Our robotic experiments have shown modest and sometimes inconsistent advantages for intermediate steering. We want toy experiments that provide a principled explanation of when intermediate steering might be useful, without manufacturing favorable results.

The three central hypotheses are:

- **A — Critical Window:** A task-relevant decision becomes difficult to reverse after a particular denoising stage.
- **B — Steering Effectiveness:** Intermediate steering can improve task reward by preserving useful trajectory structure while retaining sufficient intervention authority.
- **C — Learnability:** Steering before the critical window may be easier to learn than initial-noise steering, even when their achievable rewards are approximately equal.

These are separate scientific questions. Do not infer one from another.

---

## 1. Review Existing Research and Pilot

Inspect the repository, including:

- `research/toy_experiments_critical_window_redesign.md`
- `research/toy_experiments/trajectory_pilot`
- `research/toy_experiments/mixture/`
- `notes/plan_adaptive_dsrl.md`
- Robotic Experiments 13–15 and 19–28
- `adsrl/agent.py`, `adsrl/sampler.py`, and associated configurations

The completed pilot reported:

| Measurement | Result |
|---|---|
| Maximum initial landing height | 0.23585 |
| Safe reversal authority, step 0 | 100% |
| Safe reversal authority, step 8 | 66.3% |
| Safe reversal authority, step 11 | 17.8% |
| Safe reversal authority, step 14 | 0% |
| Nominal oracle success, step 0 | 50.00% |
| Nominal oracle success, step 2 | 50.26% |
| Nominal oracle success, step 6 | 59.81% |
| Gain under fixed physical-displacement budgets | Approximately 0.14–0.33 percentage points |
| Paired execution checks | 133,632, with zero reported predicate mismatches |

Important qualifications:

1. A matched Gaussian also exhibited a critical window.
2. Initially reachable endpoint targets achieved 100% oracle success at step 0.
3. Some intermediate advantages disappeared under sampler refinement.
4. Persistent gains for difficult targets resulted from retained endpoint information expanding reachability.
5. Native noise replacement and physically matched interventions gave substantially different results.
6. No reward-only controllers have been trained.

Independently reproduce these results before relying on them.

Preserve the validated environment and experimental settings. Do not adjust the task to obtain more favorable outcomes.

---

## 2. Multi-Agent Organization

You are encouraged to spawn **four specialized sub-agents**, with clear responsibilities and non-overlapping file ownership.

### Model and reasoning-effort assignments (explicit)

Use the **GPT-6.2 Astra** model where it is available in the active Codex client; otherwise use the closest supported reasoning-capable model and disclose the substitution. Set the parent session's model and effort in the IDE before execution. **Request the following reasoning effort explicitly for every spawned sub-agent; do not merely rely on inheritance.**

| Role | Requested model | Reasoning effort | Rationale |
|---|---|---|---|
| **Main agent — Lead/integrator** | GPT-6.2 Astra | **High** | Shared scientific design, coordination, conflict resolution, cross-experiment synthesis |
| **Agent A — Critical window** | GPT-6.2 Astra | **Medium** | Analytical calculations, controlled sweeps, figures, and tests using validated infrastructure |
| **Agent B — Steering effectiveness** | GPT-6.2 Astra | **Medium** | Exact-oracle evaluation, ablations, and numerical comparisons; escalate difficult derivations to the lead/reviewer |
| **Agent C — DSRL learnability** | GPT-6.2 Astra | **High** | Faithful RL implementation, debugging actor/critic updates, training parity, and diagnostics |
| **Agent D — Independent reviewer** | GPT-6.2 Astra | **High** | Independent mathematical, methodological, and statistical scrutiny |

**Operational requirements:**

- Specify each sub-agent's model and **`model_reasoning_effort`** in the spawn request when supported. If a role is implemented using project-scoped custom-agent TOML in `.codex/agents/`, explicitly set `model_reasoning_effort = "medium"` for A/B and `model_reasoning_effort = "high"` for C/D (and the role's available model). Do not assume a textual request automatically changes an inherited setting.
- Before substantial work, check the effective model/effort reported by the Codex interface or configuration when possible. If per-agent effort cannot be enforced in this client, retain the role separation, disclose the effective/inherited setting, and continue without claiming that the requested setting was applied.
- Keep **Agent D at High** for all five review checkpoints. If saving compute is necessary, reduce or serialize implementation-worker concurrency before reducing reviewer rigor. Do not change experimental settings to compensate for model-effort differences.
- Sub-agent reasoning effort governs analysis, not the physical experiment budget; keep all experimental training, sampling, and reward-query budgets matched exactly as specified below.

### Local hardware and CPU/GPU ownership (explicit)

**Execution environment:** This repository runs on the user's local **Windows workstation with one NVIDIA GeForce RTX 5090 (32 GB VRAM)**. Verify the actually available CPU cores, system RAM, CUDA driver, PyTorch CUDA build, free VRAM, and supported precision at runtime. Do **not** assume a GPU is available to remote/sub-agent runtimes simply because the user's workstation has one. Record environment details in the reproducibility README.

**Default device assignment:**

| Workstream | Primary device | Reason and boundaries |
|---|---|---|
| **Shared exact-score kernel, sampler correctness, unit tests** | **CPU** | Small, low-dimensional, deterministic operations; prioritize transparent numerical comparison. Use a few targeted CUDA parity checks only if GPU code is introduced. |
| **Agent A — all analytical critical-window work** | **CPU** | Scalar inversions, bisection/quadrature, resampling, window detection, separability and sampler-grid sweeps. Vectorize and cache; do not reserve the GPU. |
| **Agent B — oracle steering and ablations** | **CPU** | Exact route/endpoint feasibility, quadrature, finite-DDIM inverse maps, paired validations, controls and figures. Use GPU only if a measured CPU bottleneck justifies it, without changing numerical definitions. |
| **Agent C — DSRL actor/critic training** | **GPU (RTX 5090)** | Batched PyTorch actor, twin critics, noise-critic distillation, replay minibatches, and training-time policy inference. CPU should still handle data preparation, lightweight geometry checks, I/O, and some independent evaluations. |
| **Agent D — independent scientific review** | **CPU** | Independent equations, oracle recomputations, statistical checks, plots, and code review. Short, explicitly coordinated GPU parity checks are permitted, but not competing training jobs. |
| **Lead agent — integration, statistics, report** | **CPU** | Test orchestration, aggregate analysis, reproducibility, TeX/figures and report. |

**Device selection and performance policy:** The coefficient-space toy is tiny; CUDA kernel-launch/transfer overhead can dominate. Agent C must benchmark a representative **CPU vs RTX 5090** training smoke test (including sampler, backpropagation, critic updates, and transfers). Use GPU for full C training **only if it offers a measured end-to-end throughput or memory advantage**. If CPU wins, document that and run C on CPU rather than forcing CUDA. The named GPU is the default allocation, not a scientific requirement.

**Single-GPU scheduling:** One GPU-training process/job at a time by default. Do not spawn one competing CUDA process per seed, and do not run A/B/reviewer sweeps on the GPU during C timings. Parallelize CPU A/B work cautiously: cap BLAS/PyTorch/OpenMP threads and worker counts to avoid oversubscribing CPU or starving C's data pipeline. Queue the 4 steps × 5 seeds (and any longer-horizon confirmations) as reproducible jobs; record job status, checkpoints, and elapsed time. GPU-resident replay or caching is optional and must be accounted for in memory use.

**GPU reproducibility and fairness:** Use identical device, dtype, backend settings, batching policy, and training/evaluation budgets for every C timestep. Start with FP32 for small MLPs; do not turn on BF16, TF32, `torch.compile`, or other per-step optimizations without validating numerical and learning equivalence and applying them to **all** steps. Record CUDA/PyTorch versions, GPU name, seed controls, deterministic-algorithm choices, peak VRAM, measured runtime, number of forward/backward/sampler calls, and throughput. CUDA timing must synchronize before reading wall-clock measurements. Ensure the selected PyTorch build actually supports the RTX 5090; report missing CUDA support rather than silently using different devices across steps.

**Explicit compute gates:** (1) A/B numerical results and reviewer acceptance on CPU; (2) C smoke test on both CPU and GPU; (3) Agent D approves reward-only learner and measurement parity; (4) full C runs on the faster validated device; (5) independent CPU-side aggregate and statistical verification. Never describe an unrun GPU job as completed.

### Agent A — Critical-Window Researcher

**Spawn with GPT-6.2 Astra, Medium reasoning effort (or documented available equivalent).**

Responsible for Experiment A:

- Route stability and reversal authority.
- Minimum required control.
- Critical-window detection.
- Alternative intervention budgets.
- Gaussian and multimodal controls.
- Sampler-refinement and normalization sensitivity.
- Figures, numerical results, and an experiment-specific findings report.

### Agent B — Steering-Effectiveness Researcher

**Spawn with GPT-6.2 Astra, Medium reasoning effort (or documented available equivalent).**

Responsible for Experiment B:

- Exact oracle task-success calculations.
- Route and endpoint feasibility.
- Intermediate versus initial-noise steering.
- Endpoint preservation and reachability ablations.
- Actuator normalization.
- Oracle versus learned-controller comparisons.
- Figures, numerical results, and an experiment-specific findings report.

### Agent C — Controller-Learning Researcher

**Spawn with GPT-6.2 Astra, High reasoning effort (or documented available equivalent).**

Responsible for Experiment C:

- Adapting the repository's reward-only DSRL learner.
- Actor, action-critic, and noise-critic implementations.
- Training and evaluation infrastructure.
- Multi-seed controller training.
- Learning curves and sample-efficiency analysis.
- Critic and exploration diagnostics.
- Figures, logs, and an experiment-specific findings report.

### Agent D — Independent Scientific Reviewer (Required)

**Spawn with GPT-6.2 Astra, High reasoning effort (or documented available equivalent).**

**Assign an independent reviewer from the beginning of the study, not only after implementation.**

The reviewer is responsible for challenging the experimental assumptions, identifying confounders, independently checking numerical and mathematical results, and verifying that reported conclusions follow from the evidence.

The reviewer must examine:

**Mathematical validity**
- Exact-score derivations.
- DDIM prefix/suffix calculations.
- Absolute-replacement intervention semantics.
- Oracle reachability and feasibility calculations.
- Critical-window definitions.
- Learnability decomposition.
- Whether proposed comparisons answer the stated hypotheses.

**Implementation correctness**
- Sampler consistency with the original repository.
- Identity/no-op behavior.
- Intervention limits and saturation.
- Route and endpoint predicates.
- Data leakage and seed independence.
- Off-by-one timestep or schedule errors.
- Oracle-to-execution agreement.

**Experimental fairness**
- Matched controller observations.
- Matched training and reward-query budgets.
- Control-strength normalization.
- Comparable architectures and optimization settings.
- Appropriate initial and intermediate baselines.
- Selection bias in timestep choice.
- Differences between achievable reward and learning efficiency.

**Statistical validity**
- Correct replication units.
- Paired comparisons where appropriate.
- Confidence intervals and uncertainty.
- Multiple-comparison and near-tie issues.
- Distinction between statistical and practical significance.
- Robustness to training seeds and evaluation samples.

**Scientific interpretation**
- Whether the critical window is distribution-specific or actuator-induced.
- Whether intermediate improvements are genuine or discretization artifacts.
- Whether higher learned reward reflects controllability or learnability.
- Whether the robot connections are supported or speculative.
- Whether negative results are fairly represented.

The reviewer should independently recompute selected key results, not simply inspect generated figures or trust the implementation agents' summaries.

Whenever feasible, construct small analytical counterexamples and independent reference calculations.

### Reviewer independence

The reviewer should:

- Have read access to the shared research specification, code, outputs, and reports.
- Avoid modifying the main experimental implementation directly.
- Maintain a separate review log.
- Raise actionable issues with severity levels: critical, major, minor.
- Require numerical evidence for resolving scientific concerns.
- Re-review fixes to critical or major issues.
- Explicitly identify unresolved disagreements.

If the reviewer disagrees with an implementation agent, the main agent must investigate and resolve the discrepancy using evidence.

Do not resolve disagreements merely by choosing the majority opinion.

If spawning four agents is unavailable, preserve these four roles using sequential or reduced-concurrency execution. **Independent review must not be omitted.**

---

## 3. Shared Scientific Specification

Before parallel implementation, freeze the common experimental definitions:

1. Trajectory distribution and task geometry.
2. Exact score and frozen diffusion policy.
3. DDIM sampler and timestep indexing.
4. Absolute replacement, additive kicks, and physical-displacement interventions.
5. Intervention bounds and normalization conventions.
6. Task distribution and evaluation metrics.
7. Data splits and random seeds.
8. Hypothesis tests and materiality criteria.
9. Shared implementation interfaces and result schemas.

Use the validated eight-step planar trajectory toy with two standardized coefficients:

- R: route selection and obstacle clearance.
- E: endpoint landing position.

Keep the policy independent of the requested task, as specified in the approved redesign.

Use **DSRL-style absolute noise replacement** as the primary intervention.

Preserve the distinction between absolute replacement, additive control, and matched physical displacement.

Equal numerical command bounds do not imply equal physical control authority.

All compared controllers must receive the same available task and initial-noise information.

### Reviewer checkpoint 1 — Design validation

Before major execution, Agent D must review the shared specification.

The main agent must resolve critical methodological issues before proceeding.

Record this review in `review/design_review.md`.

---

## 4. Experiment A — Critical Window

### Main question

Does the ability to reverse a task-relevant trajectory decision decrease sharply after a particular denoising stage?

Measure commitment independently of task reward and controller learning.

### Required experiments

At every timestep, measure:

1. Route stability under controlled perturbation or resampling.
2. Minimum control required for route-sign reversal.
3. Minimum control required for safe route reversal.
4. Maximum reversal probability under a bounded intervention.
5. Required-control quantiles.
6. Associated physical trajectory displacement.
7. Critical-window onset, end, and width.

Follow the prespecified critical-window thresholds in the research-design document.

Compare:

- Native DSRL-style replacement.
- Additive noise kicks.
- Fixed physical displacement.
- Different intervention budgets.
- Covariance-matched Gaussian controls.
- Reward-irrelevant multimodal controls.
- Alternative mixture separations.
- Different sampler schedules and step counts.

Distinguish random-command stability from optimal bounded reversibility.

A critical window that also appears under a Gaussian null must not be interpreted as evidence of semantic mode commitment.

### Experiment A deliverables

- Complete timing curves.
- Minimum-control quantile figures.
- Critical-window summary tables.
- Intervention-normalization comparisons.
- Sampler-refinement comparisons.
- A concise interpretation of what the window measures.

---

## 5. Experiment B — Steering Effectiveness

### Main question

Can intermediate steering improve achievable task success, and what causes the improvement?

### Oracle analysis

Across every denoising timestep, compute:

- Maximum achievable route success.
- Maximum achievable endpoint success.
- Maximum achievable joint task success.
- Improvement over the unsteered policy.
- Improvement over initial-noise steering.
- Differences between native and matched-physical interventions.

Use exact or independently verified numerical oracle calculations.

### Mechanism analysis

Investigate whether intermediate gains arise from:

1. Reversing an incorrect route.
2. Preserving an already-correct landing trajectory.
3. Correcting an initially incorrect endpoint.
4. Expanding the reachable endpoint set.
5. Finite-DDIM discretization.
6. Different effective intervention strengths.

Use the approved endpoint ablations:

- Remove retained endpoint information.
- Permute retained endpoint information across appropriate trajectories.
- Separate initially precise and imprecise paths.
- Include goal-recentered controls where specified.

Report initially reachable, boundary-adjacent, and initially unreachable targets separately.

Do not attribute gains to preservation if they arise primarily from expanded endpoint reachability.

### Learned-controller comparison

Reuse Experiment C's trained controllers for the selected timesteps.

Compare learned success with the exact oracle ceiling.

If a separate direct-policy-search baseline is used, distinguish it from reward-only DSRL.

### Relationship to Experiment A

Use A's independently measured critical window to predict late-stage loss of steering effectiveness.

Apply the prespecified 5 percentage-point materiality criterion.

Report false positives, missed losses, and prediction errors.

Do not assume that loss of route-switch authority necessarily implies loss of overall task reward.

### Experiment B deliverables

- Oracle success curves across timesteps.
- Route/endpoint feasibility decomposition.
- Preservation and reachability ablations.
- Actuator and discretization comparisons.
- Oracle-versus-learned performance.
- Critical-window prediction evaluation.

---

## 6. Experiment C — Learnability

### Main question

Can a controller learn more efficiently at an intermediate step before the critical window, even when its achievable reward is similar to initial-noise steering?

### Prespecified timesteps

Train independent controllers at:

| Step | Role |
|---|---|
| 0 | Initial-noise baseline |
| 2 | Nearly ceiling-matched intermediate comparison |
| 6 | Pre-window intervention with higher oracle ceiling |
| 11 | Late intervention with reduced reversal authority |

Do not select different steps after examining the training curves.

### Learning algorithm

Adapt the repository's actual reward-only DSRL learner to the one-chunk toy.

Preserve:

- Squashed Gaussian steering actor.
- Action critic.
- Noise critic and distillation mechanism.
- Replay-based learning.
- Twin critics and entropy tuning where applicable.

The primary learner must use binary task reward only.

Do not provide oracle actions, exact constraint-violation values, reward gradients, or privileged feasibility labels to the primary learner.

Use matched architectures, observations, hyperparameters, update ratios, and training budgets across steps.

### Training protocol

Follow the approved Experiment C design:

- Five independent training seeds per step.
- Nominal budget of 32,768 labeled training chunks per seed.
- Shared task/noise streams where feasible.
- Fixed evaluation checkpoints.
- Independent held-out evaluation trajectories.
- Longer-horizon confirmation of the main comparison.
- Actual runtime and compute accounting.
- Benchmark a representative training segment on both CPU and the local RTX 5090; use the faster validated device consistently across all C steps and seeds. Record VRAM use, throughput, and CUDA synchronization details for timed runs.

Benchmark training cost before launching full multi-seed runs.

### Main metrics

1. Held-out success versus training samples.
2. Success versus compute and wall-clock time.
3. Improvement over the unsteered policy.
4. Oracle gap.
5. Learning-curve area.
6. Samples to a feasible common reward threshold.
7. Positive-reward fraction in replay.
8. Actor/action-critic/noise-critic diagnostics.
9. Across-seed variability.

### Primary comparisons

**Step 0 versus step 2**

The oracle ceilings are approximately equal. This is the primary learnability comparison.

**Step 0 versus step 6**

Determine whether higher practical success comes from increased achievable reward, faster learning, or both.

**Step 11 versus earlier steps**

Evaluate learning after substantial loss of route-reversal authority.

### Mathematical decomposition

For exact oracle success U_k and learned reward J_k(n):

J_k(n) − J_0(n)
= (U_k − U_0)
+ [(U_0 − J_0(n)) − (U_k − J_k(n))].

The first term captures the attainable-reward difference.

The second captures the difference in learned-controller shortfall, which can involve exploration, representation, optimization, or critic estimation.

Do not equate this second term directly with easier optimization.

### Common success threshold

The primary threshold should be feasible for steps 0 and 2.

An all-step threshold is secondary.

Use the approved feasibility and actor-class checks, and treat runs that fail to reach the threshold as right-censored.

Do not change the threshold after observing results.

### Mechanism diagnostics

If a reproducible learning advantage appears, investigate:

- Random-command success frequency.
- Positive training labels.
- Reward-aligned directional Jacobians.
- Critic ranking and gradient alignment.
- Actor-gradient signal-to-noise.
- Observation/representation ablations.
- Command saturation and physical displacement.

A privileged differentiable-reward experiment may be included as a diagnostic, but must not be confused with reward-only DSRL.

### Experiment C deliverables

- Multi-seed learning curves.
- Success-versus-compute plots.
- Oracle-gap analysis.
- Sample-efficiency comparisons.
- Critic/exploration diagnostics.
- Statistical uncertainty and alternative explanations.

---

## 7. Reviewer Checkpoints and Acceptance Criteria

The reviewer must participate throughout execution.

### Checkpoint 1 — Scientific design

Before substantial experiments:

- Verify shared definitions.
- Check the intervention semantics.
- Assess confounders and baselines.
- Confirm prespecified metrics and thresholds.

Output: `review/design_review.md`.

### Checkpoint 2 — A/B numerical validation

After oracle calculations:

- Independently verify representative prefix/suffix mappings.
- Recompute oracle feasibility on selected configurations.
- Check exact predictions against direct sampler execution.
- Verify critical-window calculations.
- Check normalization and discretization controls.
- Review whether reported mechanisms are supported.

Output: `review/oracle_review.md`.

**Do not begin expensive Experiment C training until critical A/B numerical issues are resolved.**

### Checkpoint 3 — C learner validation

Before full multi-seed training:

- Verify reward-only learning.
- Inspect actor and critic updates.
- Ensure no privileged information leaks into training.
- Check step-0 observation parity.
- Verify matched training budgets.
- Inspect smoke-test behavior.
- Check the common success threshold and evaluation pipeline.
- Confirm training seeds and checkpoint logging.

Output: `review/learner_review.md`.

### Checkpoint 4 — Statistical analysis

After experiments:

- Independently recompute key aggregate metrics.
- Verify seed-level results and confidence intervals.
- Check paired comparisons and statistical replication units.
- Identify near ties and inconclusive findings.
- Distinguish ceiling differences from learning differences.
- Check the materiality criteria.

Output: `review/statistical_review.md`.

### Checkpoint 5 — Final scientific review

Before finalizing the research report:

- Read the report independently.
- Check every major claim against raw results.
- Identify unsupported interpretations.
- Confirm that negative findings are included.
- Verify all figures and tables match saved data.
- Verify reproducibility instructions.
- Examine whether the proposed robot connections are justified.

Output: `review/final_review.md`.

### Review severity and resolution

Record each issue as:

- **Critical:** Invalidates a central result or creates serious leakage, incorrect modeling, or unfair comparison.
- **Major:** Materially affects interpretation, reproducibility, or statistical validity.
- **Minor:** Presentation, documentation, or secondary robustness issue.

The main agent must respond to every critical and major issue with either:

1. A verified correction, reviewed again by Agent D.
2. A documented limitation that explicitly restricts the affected scientific claim.

Do not declare a result independently validated while a relevant critical issue remains unresolved.

The reviewer may conclude that a hypothesis is unsupported or that a result is inconclusive. Preserve that judgment in the final report.

---

## 8. Execution and Resource Management

Run the study through four stages.

### Hardware execution rule

Reserve the RTX 5090 primarily for **Experiment C training**. Run Experiments A and B, independent reviewer checks, mathematical validation, sweeps, statistics, and report generation **on CPU by default**. If a measured bottleneck calls for GPU acceleration elsewhere, the lead must schedule it outside C training and document CPU/GPU numerical parity. The primary comparison for C is **equal labeled chunks and equal updates**; compute- or wall-time comparisons are additional, and must be measured on the same hardware with synchronized CUDA timing when applicable.

### Stage 1 — Integration

- Inspect the pilot and repository.
- Establish shared interfaces.
- Reproduce pilot calculations.
- Execute integration tests.
- Obtain reviewer approval of the shared specification.

### Stage 2 — A/B Oracle Experiments

- Run A and B over all timesteps.
- Execute required controls and ablations.
- Produce numerical tables and figures.
- Obtain independent oracle review.
- Freeze window estimates and oracle ceilings.

### Stage 3 — C Training

- Implement and validate the reward-only learner.
- Complete smoke tests and compute benchmarks.
- Obtain learner review.
- Reserve the sole RTX 5090 for validated C training; schedule independent seeds sequentially by default and prevent A/B/reviewer GPU contention.
- Run five seeds at steps 0, 2, 6, and 11.
- Complete stronger-training and normalization comparisons.
- Preserve checkpoints and per-seed logs.

### Stage 4 — Final Analysis

- Aggregate all experiments.
- Complete the independent statistical review.
- Resolve discrepancies.
- Produce the unified research report.
- Obtain final scientific review.

Coordinate shared hardware. Avoid concurrent GPU-heavy processes that interfere with each other's measurements.

Do not claim experimental completion for runs that were not executed.

If resource constraints prevent some experiments, clearly distinguish completed results from pending ones and provide exact reproduction commands.

---

## 9. Required Deliverables

Create a dedicated research directory, for example:

`research/toy_experiments/critical_window_abc/`

Suggested organization:

```text
critical_window_abc/
├── shared/
├── experiment_a/
├── experiment_b/
├── experiment_c/
├── configs/
├── tests/
├── results/
│   ├── raw/
│   └── aggregate/
├── figures/
├── review/
│   ├── design_review.md
│   ├── oracle_review.md
│   ├── learner_review.md
│   ├── statistical_review.md
│   └── final_review.md
├── REPORT.md
└── README.md
```

Required outputs:

- Reproducible code and configurations.
- Automated tests and numerical validation.
- Raw experimental data.
- Per-seed training logs.
- Aggregate CSVs.
- Publication-quality figures.
- Independent review records.
- One coherent research report.
- A concise reproduction README.

### Final report structure

1. **Executive Summary**
2. **Research Questions and Hypotheses**
3. **Toy Environment and Diffusion Model**
4. **Intervention Definitions and Experimental Protocol**
5. **Experiment A — Critical Window**
6. **Experiment B — Steering Effectiveness**
7. **Experiment C — Learnability**
8. **Joint Interpretation**
9. **Connections to Robotic Experiments**
10. **Limitations and Negative Results**
11. **Conclusions**
12. **Independent Review Summary**

The report should be concise, logically organized, and supported by numerical evidence.

Do not concatenate the three agents' reports verbatim.

The main agent should synthesize them into one coherent scientific explanation.

Include a final hypothesis table identifying which claims are supported, contradicted, or inconclusive.

Include the independent reviewer's major findings, corrections, unresolved issues, and final assessment.

---

## 10. Scientific Standards

The following principles are mandatory:

- Do not tune experiments to manufacture an intermediate optimum.
- Do not conflate critical-window existence with improved task reward.
- Do not treat higher oracle reward as faster learning.
- Do not assume multimodality is necessary for commitment-like behavior.
- Do not ignore sampler discretization or control-strength confounds.
- Do not infer a representation advantage without appropriate tests.
- Do not discard negative results.
- Do not report statistical significance without practical effect sizes.
- Do not assume toy observations explain robot results causally.
- Do not weaken experimental controls because they remove favorable findings.

The most valuable possible results include:

1. Intermediate steering improves attainable task reward.
2. Intermediate steering learns faster despite similar attainable reward.
3. Critical windows predict late route-control failure but not total task performance.
4. Intermediate advantages disappear under physical-budget matching.
5. Initial-noise steering is equally effective or easier to learn.

All are valid outcomes.

## Final Instruction

**Implement and execute the complete A/B/C study, using four coordinated roles: A researcher, B researcher, C researcher, and an independent reviewer.**

The main agent owns the scientific specification, integration, numerical reconciliation, and final report.

The independent reviewer must participate at all five checkpoints and have the authority to flag scientific results as unsupported until issues are resolved.

Start by setting the lead to High reasoning effort, inspecting the repository and pilot, establishing the shared execution specification, and delegating the workstreams **with the explicit sub-agent efforts specified in Section 2**.

Proceed through implementation, numerical validation, experiments, independent review, and final reporting.

**Prioritize scientific correctness, reproducibility, and a coherent explanation over favorable outcomes or execution speed.**
