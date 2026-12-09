# CS2243 — Follow-Up Study: Why Intermediate Steering Fails to Exploit Its Advantages

Follow-up outputs: [unified report](toy_experiments/critical_window_abc/followup/REPORT.md) · [reproduction guide](toy_experiments/critical_window_abc/followup/README.md) · [independent review](toy_experiments/critical_window_abc/followup/review/).

Continue from the completed A/B/C critical-window toy study in the **same repository and research context**.

The original study is complete and independently reviewed. We now want a focused investigation of the remaining ambiguities, especially Experiment C.

**Do not repeat the entire A/B/C suite or redesign the toy to obtain favorable results. Reuse existing implementations, checkpoints, datasets, oracle calculations, and evaluation infrastructure wherever possible.**

## 1. Research Motivation

The completed study established:

**Experiment A — Critical Window**
- Safe route-reversal authority declined from 100% initially to 66.3% at step 8 and 17.8% at step 11.
- A covariance-matched Gaussian also exhibited a critical window.
- The window measures bounded intervention authority, not necessarily semantic mode commitment.

**Experiment B — Steering Effectiveness**
- Initial-noise steering had a nominal oracle ceiling of 50.00%.
- Step 2 had a nearly identical ceiling of 50.26%.
- Step 6 had a higher ceiling of 59.81%.
- The intermediate advantage largely reflected expanded endpoint reachability.
- Under matched physical-displacement budgets, the best improvement over initial steering was only approximately 0.33 percentage points.

**Experiment C — Learnability**
- No supported intermediate learning advantage was found.
- Steps 0 and 2 both reached 50% final success.
- The step-2 prefix was almost identical to initial noise, making it a weak test of improved representation.
- Step 6 failed to exploit much of its additional oracle headroom.

Especially important diagnostics:

- Step-6 hard-target oracle success: approximately 20.49%.
- Step-6 learned hard-target success: approximately 0.60%.
- Random-command success fraction: approximately 0.476%.
- Privileged supervised actor-class witness: approximately 56.77% overall success, compared with the 59.81% oracle ceiling.

These findings suggest that the actor class can represent a much better controller, but reward-only learning fails to discover or optimize it.

**Our main question is now: Why does reward-only DSRL fail to exploit the additional successful actions available at intermediate timesteps?**

A secondary question is whether the original step-0 versus step-2 comparison adequately tests the learnability hypothesis.

---

## 2. Multi-Agent Organization

Continue using the existing multi-agent architecture where supported.

Recommended roles and reasoning efforts:

| Role | Responsibility | Reasoning effort |
|---|---|---|
| Main agent | Research coordination, integration, final synthesis | High |
| Agent C | Exploration/learning diagnostics and controlled training | High |
| Agent B | Oracle reachability, matched-ceiling comparisons, analytical controls | Medium |
| Agent A | Critical-window and representation diagnostics, if needed | Medium |
| Agent D | Independent scientific reviewer | High |

The independent reviewer is required.

Agent D should remain separate from implementation, review the design before new training, and independently check the final conclusions.

Do not create unnecessary parallel sub-agents if the tasks are small.

### Hardware

The local machine has an NVIDIA RTX 5090 with 32 GB VRAM.

The original toy learner was faster on CPU in the completed benchmarks.

Therefore:

- Prefer CPU for exact-score calculations, oracle analysis, diagnostics, and lightweight training.
- Use GPU only if measured throughput justifies it.
- Avoid unnecessary CPU/GPU transfers and concurrent resource contention.
- Track training wall time, reward evaluations, and optimization updates.
- Do not change learning settings between timesteps merely to exploit hardware differences.

---

## 3. Experiment D — Diagnose the Step-6 Learning Failure

**Primary objective:** Distinguish an exploration bottleneck from critic-estimation and actor-optimization failures.

Use the existing step-6 intervention, exact oracle, task distribution, and reward-only DSRL implementation.

### D1. Baseline diagnostic

First inspect the existing training runs.

Quantify, separately for easy and hard targets:

1. Oracle-feasible fraction.
2. Fraction of successful commands under random exploration.
3. Fraction of successful commands produced by trained actors.
4. Positive-reward frequency in replay.
5. Critic ranking accuracy on a fixed command-probe dataset.
6. Actor-gradient quality and command saturation.
7. Final reward and oracle gap.

Where possible, separate failures caused by never encountering successful commands from failures to learn from successful experience.

Use the exact oracle to identify feasible commands for offline diagnostics, but do not expose privileged feasibility information to the baseline learner.

### D2. Controlled exploration intervention

Test whether increasing access to successful hard-target experiences improves learning.

Compare:

**Baseline:** The original reward-only DSRL implementation.

**Improved exploration:** A controlled exploration or data-collection strategy designed to increase encounters with successful commands without using privileged oracle labels.

**Success-enriched replay:** An explicitly labeled diagnostic in which successful experiences receive greater replay priority or representation. Record how the successful experiences were obtained.

**Privileged reference:** Oracle-generated successful commands or supervised actor training, used only as an upper-bound diagnostic.

Requirements:

- Preserve the same task distribution and frozen diffusion policy.
- Match actor/critic architectures.
- Match optimization budgets.
- Account for all environment reward evaluations and extra candidate generation.
- Compare equal reward-query budgets and equal optimization budgets separately.
- Clearly distinguish reward-only methods from privileged methods.
- Do not count oracle-provided successes as free reward-only experience.

If the positive-experience intervention improves learning, determine whether the gain comes from increased positive-label coverage or better optimization after controlling for replay composition.

If it does not improve learning, investigate critic ranking, gradient quality, and actor updates.

### D3. Critic-versus-actor diagnosis

Using a fixed diagnostic dataset containing successful and unsuccessful commands:

- Evaluate action-critic and noise-critic ranking accuracy.
- Compare predicted values with true binary outcomes.
- Inspect whether successful hard-target commands receive higher predicted values.
- Evaluate actor-gradient alignment with directions toward feasible successful regions.
- Check whether actor commands saturate near inappropriate boundaries.
- Compare frozen-critic actor optimization against direct privileged optimization as a diagnostic.

Do not treat diagnostic access to true reward geometry as part of the primary DSRL training.

### D4. Interpretation

The desired outcome is a defensible identification of whether the step-6 failure is mainly associated with:

- Insufficient exploration.
- Sparse positive rewards.
- Critic estimation or ranking error.
- Actor optimization failure.
- A combination of these mechanisms.

Do not force a single explanation if the evidence does not isolate one.

---

## 4. Experiment E — Refine the Learnability Comparison

**Secondary objective:** Determine whether the step-0 versus step-2 comparison was too weak to reveal a representation-dependent learning advantage.

The original comparison had almost equal oracle ceilings, but the step-2 prefix differed negligibly from the initial noise.

### E1. Characterize intermediate representations

For each existing timestep, measure:

- RMS difference between the partially denoised latent and initial noise, using a meaningful shared-coordinate comparison.
- Change in route/endpoint structure.
- Local Jacobian or finite-difference sensitivity.
- Random successful-command fraction.
- Exact oracle success.
- Route-reversal authority.

Identify whether steps 4, 5, or 6 contain meaningfully more developed trajectory structure while remaining before the major loss of route authority.

Do not automatically assume greater denoising progress means easier learning.

### E2. Compare meaningful intermediate timesteps

Retain step 0 versus step 2 as the original confirmatory comparison.

For an explicitly exploratory extension, consider one additional intermediate step, preferably selected using representation and critical-window diagnostics rather than learned rewards.

Evaluate learnability under two complementary conditions:

**Original task distribution:** Compare learning curves and oracle gaps directly, acknowledging that oracle ceilings differ.

**Comparable-controllability analysis:** Identify a prespecified task subset or intervention normalization where the early and selected intermediate steps have similar achievable success, without choosing that subset based on observed learning outcomes.

Prefer using existing task strata and analytical oracle calculations over inventing a new environment.

If comparable ceilings cannot be obtained without substantially changing the experiment, report that limitation rather than tuning parameters until the desired comparison appears.

### E3. Representation versus intervention authority

Where feasible, use a crossed comparison:

- Initial action time with initial representation.
- Initial action time with intermediate-prefix features.
- Intermediate action time with initial representation.
- Intermediate action time with intermediate-prefix features.

Keep feature dimensions and information availability matched.

The purpose is to distinguish:

1. Better representation of the existing state.
2. Different intervention authority.
3. Different successful-command volume.
4. Different optimization or exploration difficulty.

Only attribute an advantage to representation if these controls support that interpretation.

Use the same reward-only learner and matched budgets as the original study.

### E4. Statistical analysis

Report:

- Learning-curve area.
- Final success.
- Oracle-normalized learning shortfall.
- Samples and compute to a common feasible threshold.
- Per-seed variability.
- Paired contrasts and uncertainty.

Maintain independent evaluation data and do not reuse test results to select favorable conditions.

Clearly label this experiment exploratory.

---

## 5. Experiment F — Factorial Generalization Evaluation

The original held-out geometry tests changed multiple task properties simultaneously.

Use existing trained checkpoints to isolate the effects of:

1. Obstacle geometry changes alone.
2. Endpoint target changes alone.
3. Both changes together.

Where feasible, distinguish obstacle width, clearance, target extrapolation, and aperture tolerance.

Do not retrain controllers for this evaluation unless the existing checkpoint format prevents it.

Evaluate the same held-out task distribution across the compared timesteps.

Report:

- Overall success.
- Route success.
- Endpoint success.
- Joint success.
- Oracle feasibility under the changed geometry.
- Generalization gap relative to each configuration's attainable ceiling.

Separate inability to reach the new task from failure to generalize a learned controller.

If time or compute is limited, prioritize this existing-checkpoint evaluation over additional large training sweeps.

---

## 6. Validation and Independent Review

Agent D must review the study at three checkpoints.

### Checkpoint 1 — Before new training

Review the proposed diagnostics, comparisons, information leakage risks, and budget accounting.

Confirm that the study does not modify the original confirmatory experiments post hoc.

### Checkpoint 2 — After controlled diagnostics

Independently verify:

- Positive-experience accounting.
- Oracle and trained-performance calculations.
- Critic ranking measurements.
- Matched training budgets.
- Representation/controllability comparisons.
- Statistical methodology.

### Checkpoint 3 — Final report

Check all claims against numerical results, including negative and inconclusive outcomes.

Document issues as critical, major, or minor, and require the main agent to resolve or explicitly qualify critical and major issues.

Preserve the original independent review and original A/B/C results.

---

## 7. Execution Strategy

Implement the follow-up incrementally.

**Stage 1 — Reanalysis:** Reuse existing checkpoints and logs to establish which questions can already be answered without new training.

**Stage 2 — Exploration diagnostics:** Implement and validate the step-6 exploration/critic diagnostics.

**Stage 3 — Controlled training:** Run a small prespecified set of targeted training comparisons with multiple seeds. Avoid broad hyperparameter sweeps.

**Stage 4 — Learnability refinement:** Characterize intermediate representations and run the selected exploratory comparison.

**Stage 5 — Generalization:** Evaluate existing checkpoints on factorial held-out tasks.

**Stage 6 — Independent review and synthesis:** Reconcile results and write one concise follow-up report.

Prioritize D first, E second, and F third.

Do not start by retraining all original controllers.

Do not tune task geometry, intervention bounds, or learner settings to produce a positive intermediate advantage.

If the existing results already resolve a proposed diagnostic, document the answer rather than repeating the computation.

---

## 8. Deliverables

Create a separate follow-up directory under the existing critical-window study, without overwriting the original A/B/C work.

Include:

- Reproducible diagnostic and experiment scripts.
- Configurations and random seeds.
- Raw per-seed data and aggregate CSVs.
- Figures for exploration, learnability, and generalization.
- New training checkpoints where needed.
- Independent reviewer notes.
- A concise reproduction README.
- One unified follow-up report.

### Report structure

1. **Executive Summary**
2. **Remaining Questions from A/B/C**
3. **D: Why Step 6 Fails to Exploit Reachable Success**
4. **E: Does Intermediate Representation Improve Learnability?**
5. **F: What Causes Held-Out Generalization Failure?**
6. **Synthesis and Implications for Robotic Steering**
7. **Limitations and Negative Results**
8. **Independent Review Summary**

Explicitly identify which conclusions are supported, contradicted, or inconclusive.

Keep the report concise and focused on new evidence. Refer to the original A/B/C report for established methodology rather than repeating it.

---

## 9. Final Scientific Objective

We are no longer trying to prove that intermediate steering universally improves reward or learnability.

We want to determine:

**Why can an intermediate intervention create additional reachable successful actions without making those actions easier for reward-only reinforcement learning to discover?**

We also want to test whether the original negative learnability result was partly due to comparing initial noise with a nearly identical early latent representation.

These findings should clarify whether limited robotic improvements are consistent with constraints on reachability, exploration, critic learning, or intervention geometry.

Do not claim a direct causal explanation of the robotic results unless the evidence actually supports one.

**Execute the focused study, preserve negative results, obtain independent review, and integrate the new findings into one coherent scientific report.**
