# CS2243 toy studies — 3. Interpretation and scientific conclusions

**Companion documents:** [1. Experimental setups](01_EXPERIMENTAL_SETUPS.md) · [2. Results](02_RESULTS.md)

This document answers **what the experiments justify**, **what they do not justify**, and **how to use them as a transparent conceptual motivation for evaluating frozen diffusion robot-policy timing**. The Gaussian-first presentation is a **teaching order, not the historical order**: the simpler one-Gaussian examples were developed **after** A/B/C (which themselves followed robot observations and a trajectory pilot). They are valid illustrations/counterexamples, **not prospective predictions** of the robotic results. Negative findings and controls are essential parts of this explanation.

## 1. The most defensible unifying idea

**The effect of a single diffusion-time intervention is determined by the allowed command set, what the sampler has already retained, the task's success region, and how the command is selected.**

A useful operational sequence is:

```text
Frozen distribution + denoising schedule + intervention rule
                          │
                          ▼
        Which final actions can a bounded edit reach?
                          │
                          ▼
         Does that set intersect the task-success region?
                          │
                          ▼
       Can the trained actor discover/select those commands?
                          │
                          ▼
                    Realized success
```

The arrows convey a logical diagnostic progression, **not independent probabilities** that can be multiplied. In particular, route reversal is not the same event as joint task success, and a 290-candidate search is not a one-command policy.

**Headline observation in the nominal two-coordinate toy:**

| Quantity | Early replacement k0 | Intermediate replacement k6 |
|---|---:|---:|
| Exact attainable joint success | 50.00% | **59.81%** |
| Final learned one-command success | **50.00%** | 48.17% |
| Ceiling minus learned success | 0 pp | **11.64 pp** |

This shows that **a larger set of attainable successful outcomes need not lead to higher learned performance**. It does **not** identify one unique reason for the k6 shortfall, imply the actor would necessarily recover with additional training, or imply the same mechanism explains any robotic benchmark. Crucially, the main k0/k6 comparison uses **native absolute noise replacement**, while C's additional input-displacement learners used a **centered box alone**, not native replacement with a second cap. Those control families cannot be treated as the same actuator.

![Attainable success versus learned success](assets/figures/g11_attainable_learned.png)

---

## 2. Why the single Gaussian is a better *first* motivation

### 2.1 “Late steering loses control” needs no semantic modes

In the one-Gaussian threshold task, the exact final output under native replacement is

\[
X'_k(z,w)=M_k z+B_k w,\qquad |w|\le W.
\]

Its reachable outputs are the interval centered on `M_k z` with half-width `B_kW`. As denoising proceeds, that center can preserve more information from the initial noise while the commanded contribution shrinks. A safe sign reversal eventually becomes impossible for most samples: **100% at k0, 22.23% at k9, 0% at k14** in the tested setup.

**Supported:** An operational “critical window” can arise because the **bounded actuator loses threshold-crossing authority**.

**Not established:** Multiple semantic modes, learned high-level commitments, a physically universal deadline, or a reward-optimal timestep. The **null itself** has a window. In A, the bimodal route's 75%/25% bracket is k8/k11 rather than the Gaussian null's k7/k9; that difference is specific to the score and task threshold.

The reward-optimal time is also **not necessarily immediately before** the authority window. A only measures whether a safe opposite route *exists*. B measures whether a route **and** precise landing can be achieved. A route-only deadline can therefore be irrelevant or misleading for a landing-sensitive task.

### 2.2 “Waiting can help” is also geometry, not emerging meaning

The same one-Gaussian model, with **the same native actuator**, yields opposite answers depending on the landing target:

- Near target `g=.25`: the **initial** command reaches the band on every seed; waiting until k6 reduces reach to **55.52%**.
- Distant target `g=.31`: the **initial** command reaches the band on none of the seeds; a shifted retained center at k6 makes it reachable on **15.62%**.

The effect is a balance between **reachable-set width** and **reachable-set location**, **not evidence of a universal intermediate advantage**. If all intervention times allow the same final-output translation about the same unedited action, the Gaussian timing distinction disappears **by construction**. Early replacement has a common, wide interval that is independent of the original seed. Intermediate replacement has a narrower interval but a seed-dependent center. The target interval can intersect the latter and not the former.

**Supported:** A partially generated proposal can make some otherwise unreachable targets attainable under native replacement.

**Not established:** The intermediate denoising stage intrinsically has better reward geometry or provides a generally stronger steering actuator. At other targets the ranking reverses; at different command limits the ranking changes; a freely chosen **equal final-output edit around the same baseline** has no timing difference by construction.

The **earlier trajectory pilot already exposed a sampler-refinement boundary counterexample**: for a target around `.29`, increasing the DDIM steps can make initially unreachable landings reachable. The exact-flow check also matters: the apparently interesting `g=.30` case has a fragile equality at the initial command-box boundary. The `g=.31` and `.35` cases preserve a **strict** intermediate advantage under the corresponding exact-flow reference. This is a stronger example to show groupmates than a claim resting on a discretization boundary.

![The same Gaussian: opposite reachability effects for different target intervals](assets/figures/g09_gaussian_target.png)

### 2.3 The two-coordinate mixture is an exact bridge, not an extra semantic assumption

The trajectory toy has a bimodal route coefficient `R` and a Gaussian landing coefficient `E`. Its **nominal binary reward** is precisely

\[
\mathbf 1\{DR>7/12\}\;\mathbf 1\{|E/4-g|\le .05\}.
\]

A 2D plot can therefore illustrate the *entire reward calculation*: one acceptable half-region in the route coordinate and a thin band in the endpoint coordinate, with their intersection as the successful area. The eight-segment path is useful for intuition, but not mathematically necessary for the main A/B/C success event.

**Supported:** Under the separable sampler and independently bounded route/endpoint commands, joint success feasibility factorizes **within a fixed task** into route-feasibility and endpoint-feasibility probabilities. This factorization comes from the **independence and product feasible set imposed in the toy**, not from generic diffusion semantics. A joint task can lose route authority at one stage while simultaneously gaining endpoint reachability at another. Optimal timing must depend on the *full success requirement*, not only the presence of a mode boundary.

**Not established:** That realistic robot actions have independent route/endpoint factors, the same low-dimensional geometry, or separable/monotone control directions. A coupled command budget or nonseparable decoder would in general break the simple product rule. Those simplifications were built into the toy; they were not discovered by the model.

![Two coefficient dimensions: choice, target band, and reachable boxes](assets/figures/g10_2d_choice_precision.png)

---

## 3. A/B/C test related but noninterchangeable hypotheses

### Precursor and pilot — useful failures of overly simple timing stories

The earlier **Exp14 Stage 0** tested a *stochastic-regeneration width diagnostic* on a small **trained** diffusion model; eight of nine measurement seeds passed its revised positive-control gate, but this neither trained eight independent policies nor established the best reward step. The trajectory pilot subsequently showed that a boundary such as `.29` can change **initial feasibility with sampler refinement**. These controls demonstrate why a commitment/window diagnostic and finite-sampler reward peak must not be interpreted as an intrinsic timing law.

### Experiment A — operational route authority

A measures the **fraction of baselines for which an allowed command exists that safely changes sides**. It is an oracle feasibility measure for one *route-only* event. Its decline from 100% to 66.32% at k8, 17.82% at k11 and 0% at k14 establishes late loss of this actuator's authority in the nominal toy.

**What A cannot do:** Determine the best joint reward timestep, reveal a universal semantic “decision commitment” point, or guarantee that another intervention method (a kick, guidance, larger budget or search) has the same window. Indeed, the one-Gaussian control has a window without a route mixture.

### Experiment B — full task reachability

B uses the route **and** endpoint conditions. On the nominal task mix, k6's ceiling is 59.81%, versus k0's 50%, primarily because intermediate native replacement makes some hard landings accessible. This is a valid and important **conditional** existence result.

Several controls prevent stronger conclusions:

1. **Budget:** Under common **centered coefficient-input boxes (a different actuator from native replacement)** the best gain over k0 is **at most about .33 pp** in the specified checks, rather than the native +9.81 pp. Matching the original k0 native **decoded-path RMS** was **infeasible at later times under the tested caps**; this is not a measured zero-gain matched experiment. “Same-sized command” must be defined in input, noise, path-RMS or final-output units.
2. **Preservation:** Swapping retained landing centers between samples preserves the **population** oracle almost exactly; having the *same* partial trajectory is not the universal explanation. But identity does help the conditional subgroup of initially accurate landings that need route correction.
3. **Finite sampler:** For the nominal hard `.30` boundary, a finite/DDIM-versus-clean-flow detail affects initial reachability. Nearby strictly out-of-range targets `.31` and `.35` provide a cleaner persistent native example.
4. **Task shift:** A held-out changed obstacle/targets/tolerance produces **−15.93 pp** k6−k0 on the paired bank, reversing the nominal **+9.86 pp**. Changing several factors at once does not identify the responsible factor, but is a decisive counterexample to *general* intermediate superiority.
5. **Different optimization:** CEM's average +4.06 pp k6−k0 had a wide five-seed interval spanning zero, even though B's exact oracle advantage is clear. It uses geometric-violation tie-breakers, **65,536 reward queries per fitted actor**, and a different training protocol from C's reward-only learner. There is no contradiction: reachability and fitted control are different quantities.

**Even without changing the model or actuator, the task mixture changes the winner.** If the hard-target share is `p`, reweighting B's existing exact easy/hard feasibility values yields `U₆−U₀ ≈ −0.008817(1−p)+0.204925p`. It crosses zero at **p≈4.13%**. At 50/50 hard/easy, k6 gains about **+9.805 pp**; with sufficiently few hard goals, k0 is better. This is a **recalculation from archived task factors**, not a new experiment or a claim about real-world task frequencies.

**Most defensible claim:** Native intermediate replacement can improve *attainable* reward on a task-dependent population; neither its sign nor its magnitude is universal. One must specify the **task distribution** as well as the actuator and command budget.

![Nominal and held-out attainable-success reversal](assets/figures/g12_heldout_reversal.png)

![The exact task mix alone can reverse the preferred step](assets/figures/g13_task_mix_reweighting.png)

### Experiment C — reward-only learning under matched training labels

The primary question was whether **pre-window k2 learns faster than k0** at similar reachable ceilings. Both finished at 50% on every training seed; early-area and threshold-crossing differences did not resolve a benefit with five paired seeds. Specifically, the paired **+0.24 pp** early-area contrast integrates reward **through 16,384 labels and divides by 16,384**, not by the full 32,768- or 65,536-label budget. This is **lack of supported evidence**, not proof of equivalence across learners or tasks.

The secondary comparison reveals a different issue: k6's **+9.81 pp ceiling** did **not** result in a learned improvement. The actor favored easy targets and almost never solved hard ones, while k11's learned success largely tracked its much lower feasible ceiling. In the original five-seed sample,

\[
\underbrace{J_6-J_0}_{\text{learned change }\approx-1.83\mathrm{pp}}
=\underbrace{(U_6-U_0)}_{\text{ceiling change }\approx+9.81\mathrm{pp}}
-\underbrace{[(U_6-J_6)-(U_0-J_0)]}_{\text{additional unexploited gap }\approx11.64\mathrm{pp}}.
\]

This **accounting identity** is valuable because it disambiguates why a performance curve changes. But `U−J` combines exploration, critic errors, actor approximation, finite optimization and training dynamics. It is **not an isolated estimate of “optimization difficulty.”**

**Suggested language:** “The additional attainable headroom at k6 was not exploited by the trained reward-only actor under the tested learning budget.” Not “RL cannot learn intermediate steering” or “intermediate representations are harder.”

---

## 4. What D/E/F contribute beyond the oracle gap

### D: Separate successful-command availability, critic ranking and actor selection

The follow-up addresses three possible failure mechanisms:

- **Few successes encountered?** Successful hard commands were rare under uniform exploration, but each learner collected some. The directed collector sharply increased hard positives **without** improving the one-shot actor's final hard success.
- **Critic cannot recognize successes?** The archived critics ranked forced positive/failure pairs extremely well and selected successful commands from a 290-candidate grid when feasible. This weakens a claim of global critic-ranking incapacity. It does **not** establish perfect values, good gradients, or effective selection at one evaluation per decision.
- **Actor cannot or does not choose them?** Yes, for the tested terminal policy: the actor performed poorly despite candidate-bank ranking ability; actor-only optimization with **frozen critics** and no new reward labels recovered much of the hard-task ceiling. This is evidence of an *actor-selection/objective* limitation under the examined conditions, but does not uniquely identify why the original online training arrived there.

The most important distinction is **selection compute and denominator**. The bank has **4,096 total contexts (512 per each of eight signed tasks), including 2,048 hard contexts**; these contexts were reused across five critic/actor model seeds. Both critics obtained **422/2,048 = 20.61% hard success per seed** on the same hard-target bank, compared with about **.52%** for one-command actor selection. Both critics rank **290 candidates** (a fixed 17×17 grid plus one actor command), so their success is **not equal-cost** to one actor call. `Q_W` could rank candidate commands without decoding each, while `Q_A` must decode to clean actions; importantly, the **offline experiment did decode all candidates** to score the clean critic and outcomes. Identical success does not mean identical chosen commands. The privileged hindsight best is only the *best of that finite candidate bank*, not a universal oracle.

**Terminal entropy:** A post-hoc matched continuation with fixed critics and actor updates using the retained entropy coefficient yields **.71%** hard success, whereas removing that bonus yields **19.63%**. This isolates a **terminal frozen-critic actor-objective choice**; it says nothing decisive about switching off entropy during the original RL's *data collection and critic learning*. The correct future experiment for that causal claim would be a matched online RL rerun, which has **not** been performed.

![Matched frozen-critic entropy comparison](assets/figures/d01_entropy.png)

### E / H1b: “Better intermediate representation” was not demonstrated

A more developed k6 prefix changed learned outcome at fixed k6 by just **+.007 pp** final reward, with an interval crossing zero, and did not establish a practically meaningful improvement in reward-label efficiency. A separately reported **full-curve normalized-area** contrast was **positive but tiny (+.0102 pp; unadjusted paired t interval +.0019 to +.0185 pp; five same-sign differences, exact two-sided sign-flip p=.0625)**. This should not be described as *every* metric being exactly null. The early area and full-curve area use different denominators and windows. The audit found an important confound: the feature intervention changed **both the actor inputs and the learned command critic `Q_W` inputs**, not just the actor representation. Training and replay could then evolve differently.

Accordingly:

- **Supported:** Replacing the seed with the tested prefix as a **joint actor–command-critic feature map** produced no measured practical advantage in this experiment.
- **Not supported:** An isolated claim about how *actor-only* prefix features affect learning. Such a claim would require a factorial actor-features × command-critic-features comparison, ideally controlling replay and training histories.
- **Not disproved:** The broader hypothesis that appropriately learned intermediate features can improve learning in a different task or architecture.

The toy's prefixes at k6 remained numerically close to initial noise. A “no effect” there is informative for the tested representation, not for every hypothetical semantic late-layer representation.

### F: Reachability does not guarantee transfer

Holding actors fixed while changing obstacle geometry and targets shows that different parts of the task break generalization in different ways. **Changing target locations alone** made the k0 actor's learned success zero, while an oracle still attained **50%** overall because at least one changed target group remained reachable. Therefore the transfer failure is not entirely an uncontrollability result.

The changed targets illustrate both mechanisms: **g=.20 is reachable at k0 for every initial seed, but the k0 actor transfers with 0% success**, while **g=.35 is genuinely unreachable at k0**. The pooled 50% ceiling cannot by itself tell us how the actor would perform if only feasible tasks were requested. For k6, targets alone caused a larger learned drop than obstacle dimensions alone in the tested contrasts. Even though route and endpoint physics were deliberately separated, a *trained actor conditioned on goal* can alter its route command as the goal changes. Functional independence in the environment does **not** force independence in the learned policy.

A combined held-out reversal demonstrates task dependence; it does not isolate which modification produced that reversal. The factorial design is useful precisely because it also reports some one-factor controls.

### H1a: Unit dependence blocks an intrinsic geometry claim

The H1a statistic is the **median pointwise singular-value condition number** `κ(J)=σ_max(J)/σ_min(J)` of a **3×2 smooth-margin Jacobian** on a uniform-command probe, not a directional sensitivity ratio or a gradient of binary success. Its duplicated ± landing-margin rows weight the endpoint command column by `√2`. The archived normalized result is **2.176→2.026** (k0→k6); in a **matched smooth numerical calculation**, normalized units give **2.178→2.044**, but **equal physical margin units reverse the ordering: 1.601→1.712**. Moreover, both absolute response norms diminish and the axes are orthogonal **by construction**.

Thus the experiment **does not establish** that intermediate latents inherently have better-conditioned, more meaningful, or more reward-aligned directions. At most it describes **local sensitivities under specified units**. If included as a motivation, latent reward alignment should be framed as an open hypothesis that realistic robotic diffusion policies might test, not as a toy-verified conclusion.

---

## 5. How to interpret the older Gaussian-mixture studies

### 5.1 Physical versus noise-coordinate control is not a technical footnote

Many apparently conflicting timing results become compatible once we state the actuator:

- A **fixed physical/input kick** can favor an intermediate DDIM level for the original mixture.
- A **fixed noise-unit kick** makes the effective interior input displacement shrink with the noise schedule, often favoring the first step.
- **Absolute noise replacement** can increase success at an intermediate step because the retained center shifts the command's reachable set.
- A **bounded physical displacement around the same unedited action** need not retain the native gain; equal final-output displacement can make timing formally irrelevant.

There is **no actuator-independent meaning of “same steering strength”** in these experiments. A time ranking that changes under normalization is a result about the controllable system, not proof that one ranking is wrong. This directly motivates reporting both raw latent commands and their actual physical/action effects in robotics.

### 5.2 The true forward law and the numerical sampler can disagree

The original mixture was **nonstandardized** (`Var(X)=.70`) and has a genuine interior small-kick forward-boundary-density optimum. Under **unit variance**, the true forward-law infinitesimal optimum moves to the noisiest level. Nevertheless a **finite** deterministic DDIM prefix can contract the Gaussian-null distribution and create an intermediate or late physical-kick peak even though the theoretical forward marginal is constant.

The refinement study (e.g. `m²=.30`, advantage `.10475→.00177 pp` between 8 and 96 steps) makes this concern concrete. It is poor practice to interpret an intermediate optimum as a semantic commitment event without comparing the *actual sampler distribution* and a refinement/control baseline.

**However:** not all native-replacement advantages vanish in the exact-flow check. In the simple Gaussian landing-band task, `.31/.35` are strictly out of initial reach and partially attainable at matched intermediate noise level. Distinguish this mechanism from the small finite-DDIM physical-kick peak.

### 5.3 Sign resolution, mode separation and control authority answer different questions

The following are *not* equivalent:

- When two peaks become visibly distinguishable in a forward density.
- When the posterior can predict a hidden mixture label.
- When stochastic DDPM regenerations stop changing an observed sign.
- When deterministic DDIM prefixes preserve a particular decision.
- When a bounded intervention can still change that decision safely.
- When the task's **joint** reward stops being attainable.
- Which step maximizes expected reward for a chosen actuator.

The older window-predictor benchmark provides a counterexample to using a formation midpoint as an automatic reward-optimal step. Even if two proxy steps differ, their reward regret can be tiny—so report **effect size**, not only exact best-step counts. Conversely, locally excellent Jacobian predictors can fail when the edit is large enough to leave the linear regime.

### 5.4 “Adaptive” has several different definitions

The scalar studies distinguish three scenarios:

**Fixed-radius binary rescue:** All steps rescue nested intervals of one common seed; a sample-aware selector cannot rescue more samples than the best fixed step. Zero adaptive success benefit is a theorem **for that monotone one-dimensional setting**, not for arbitrary robotic action constraints.

**Instance-dependent minimum effort:** Different sample difficulties can prefer different timesteps, so knowing the sample can save *control cost*. The original physical-cost saving was **3.2511%**; standardized strongly separated models showed larger savings. This is not an increase in reward under one common radius.

**Context-dependent best step:** Two task distributions can have different best steps; an informative context cue can improve expected success, but in the tested two-context problem the perfect cue is worth only **+.157 pp**, before overhead. Knowing the initial noise already makes that cue redundant in that particular construction, but a synthetic counterexample shows that this is not universal.

It is therefore inaccurate to claim that “adaptive steering helps” or “adaptive steering cannot help” without specifying information, cost, outcome and whether the controller is trained.

### 5.5 More modes and larger dimension do not fix interpretation

The multiway simplex study is valuable as a **controlled robustness extension**, but its apparent mode-count trend changes when separation is matched. The 32D result adds irrelevant dimensions and is invariant by construction; it does not emulate 32 task-relevant robotics decisions. In the explored symmetric models the nearest-center decision is preserved by the deterministic suffix, making the problem unusually tractable.

The correct lesson is **to control for effective separation and task-relevant geometry before attributing behavior to the number of modes or ambient dimension**. The results do not establish a universal high-dimensional timing rule.

---

## 6. Evidence ledger: motivations versus verified findings

| Proposed research motivation / claim | Evidence status | What the toy results actually say | What would strengthen a more general claim? |
|---|---|---|---|
| **M1. Late bounded steering can lose a task-relevant decision** | **Supported operationally** | A and the one-Gaussian null lose safe reversal at late stages for the specified actuator. | Define a matched task-relevant event and compare multiple robot actuator budgets. |
| **M2. Waiting can make some successful outputs newly reachable** | **Supported conditionally** | Gaussian distant-target intervals and B's native k6 hard landings; strict `.31/.35` exact-flow cases. | Check other task settings, actual physical effects, and whether a similar retained-center mechanism occurs in robot outputs. |
| **M3. Intermediate steering is generally optimal** | **Contradicted as a universal statement** | Near/far Gaussian goals have opposite rankings; held-out B oracle reverses by −15.93 pp; kick/physical controls differ. | Reframe as a conditional mechanism rather than seeking one universal step. |
| **M4. A critical-window midpoint predicts best reward timing** | **Not generally supported** | A diagnoses safe reversal, not joint reward; scalar heuristic predictors have substantial regret in some budgets. | Use matched rewards/events and actuator-aware attainable sets; do not infer reward from a separate proxy. |
| **M5. Partial trajectories must be preserved identity-wise to improve population success** | **Not supported as a necessity** | Permuting retained endpoint centers preserves aggregate oracle, but hurts a prequalified subgroup. | State an explicitly per-trajectory rescue objective rather than equating it with population feasibility. |
| **M6. Higher attainable success improves RL final reward** | **Refuted as a necessary implication** | k6 oracle +9.81 pp, learned −1.83 pp versus k0. | Compare *feasible command coverage* and *learned selection* separately. |
| **M7. Pre-window steering learns faster at comparable ceilings** | **Not supported in tested RL setup** | k0/k2 final tie; paired speed metrics unresolved. | More training seeds or a principled new task; not needed for current Motivation. |
| **M8. The actor failed solely because successful experience was absent** | **Not supported** | Directed collector increased positives without improving actor; saved critics and post-hoc actor continued to recover success. | Matched controlled analyses of policy data, critic objective and actor objective. |
| **M9. Entropy suppresses selection of narrow successful commands** | **Supported in frozen-critic continuation only** | Matched post-hoc entropy coefficient change raises hard success .71→19.63%. | A *new* online RL experiment would be required to claim a full-training benefit. |
| **M10. Intermediate latent reward directions are intrinsically better** | **Not established** | H1a conditioning direction reverses with physical margin units; axes are engineered. | Unit-robust task-gradient metrics on nonseparable distributions/learned diffusion policies. |
| **M11. Intermediate prefix representations improve actor learning** | **Not supported by tested joint intervention; actor-only unresolved** | E has +.007 pp final, but changes actor **and** command critic. | Actor × critic input-factorial with controlled replay, if genuinely needed. |
| **M12. The toy identifies why Transport or LIBERO robot timing behaves as observed** | **Not established** | Robot data motivate timing questions but do not measure the same per-instance oracle/actor gap. | Matched candidate coverage and actor selection on real robot policies; beyond current compute constraints. |

“Not supported” is not “proved impossible.” A conditional positive result and a counterexample are simultaneously meaningful.

---

## 7. The independent audit's corrections that must remain visible

1. **H1b attribution:** Feature switch changed actor **and** command-critic inputs. Do not title the result “actor-only representation failure.”
2. **H1a normalization:** The condition-number ranking reverses in equal physical margin units. Do not claim intrinsic intermediate reward alignment.
3. **Nominal-versus-held-out oracle:** +**9.86 pp** nominal paired-bank k6 advantage becomes **−15.93 pp** on a changed task. This is not explained away by an exact-population +9.805 pp nominal value or a separate −15.76 pp factorial value; each has its own denominator.
4. **Endpoint permutation:** The intact and permuted rates are **59.86%** and **59.84%**, respectively, in the relevant paired bank; **840** initially good-landing paths failed safe route, but only **658** had the opposite sign.
5. **Zero command:** Absolute replacement with `w=0` does not necessarily preserve the unsteered trajectory. Do not use it as a no-op baseline.
6. **Actor entropy:** .71→19.63% belongs to **post-hoc** actor-only updates on frozen critics; it is not a new online entropy schedule.
7. **Critic candidate search:** **4,096 total contexts / 2,048 hard**, reused across five model seeds; **290 candidates per context** for both learned critics versus one actor command. `Q_A` requires candidate decoding; the archived *offline harness* decoded every candidate even though QW need not decode solely to rank. Identical success does not imply similar runtime or identical selected candidates.
8. **Timing predictor provenance:** The midpoint comparator is a *finite stochastic-DDPM sign-regeneration* metric; forward-law label resolution is distinct. Budget caps can make large physical-radius comparisons infeasible.
9. **Evaluation units:** Learned uncertainty comes primarily from **five training seeds**; thousands of shared test paths are not thousands of independent trained agents. Some exploratory intervals are unadjusted for many comparisons.
10. **Robot provenance:** Where robotic episode-level logs were unavailable, claims were traceable to archived summaries rather than independently replayed. These toy documents do not imply verified robotic causes.
11. **C physical-control identity:** Trained centered coefficient-input box `u_k+Hv` **alone**, not native-plus-physical intersection. The archived output-RMS-matched C queue had no completed fits.
12. **D exploration denominator:** The count **160–202 successful experiences** is a per-training-seed range, not an average; stochastic-versus-deterministic refers to *actor commands*, not the diffusion suffix.
13. **E full-area exception:** Joint actor/QW feature replacement yields tiny **positive full-curve** normalized area (+.0102 pp) even though final success and early learning do not support a practical benefit.
14. **H1a measured quantity:** The 3×2 smooth-margin **Jacobian condition number** is unit-dependent, includes duplicate signed landing constraints, and is not a binary reward-gradient measurement.
15. **GIF provenance:** Drawings are visually consistent but the exact generator, seed pairing and checkpoint were not independently recovered; GIF 04 uses **outcome-selected paths**.
16. **Chronology:** The one-Gaussian explanation was developed **after** the A/B/C program and should not be presented as a prespecified prediction of robotics.

The independent reviewer judged the headline native k0/k6 oracle-versus-actor comparison reliable **under these qualifiers**, but not an isolated learning-efficiency or robotic mechanism demonstration.

---

## 8. Suggested research narrative, from simple motivation to robotics

A clear logical order is:

1. **Begin with a 1D Gaussian and a threshold:** A bounded edit eventually loses the ability to change a requested outcome. *No modes or robot environment required.*
2. **Keep the same Gaussian but change the objective to hitting a target:** Waiting can help for a far target and hurt for a near target, because the reachable interval shifts and shrinks.
3. **Add one independent coordinate:** Success now requires a discrete-choice-like constraint **and** a precision constraint. The original eight-segment geometry reduces to these two inequalities.
4. **Ask whether RL can exploit attainable opportunities:** B's oracle and C's actual actor diverge; C's **primary learning-speed** test is k0 versus near-equal-ceiling k2, while k0 versus k6 is a **secondary final-return** comparison. D probes exploration, critic ranking and terminal actor selection; E/F test representation and generalization limits.
5. **Only then motivate robotics:** In real frozen diffusion policies, the task may involve route choice, grasp precision, contacts and later closed-loop dynamics. We therefore want to measure *which effects of a bounded intervention are available at each denoising step and how well a learned controller can use them*, not assume an intermediate optimum.

This is a **conceptual teaching order, not a preregistered sequence**. The trajectory experiments and their pilot preceded the simpler Gaussian motivation examples; earlier robot observations also informed the redesign. Post-hoc explanatory simplifications can *illustrate mechanisms or refute necessary claims*, but they do not validate an unseen-policy timing predictor.

### Two paragraphs suitable for a future Motivation (not a claim of robot causation)

A frozen diffusion policy produces actions through a sequence of progressively less noisy intermediate states. If we can modify one state with a bounded command, intervention timing changes the set of final actions the command can reach. A scalar Gaussian example already shows two competing effects: later replacement can lose the power to reverse a threshold decision, yet retaining part of an earlier sample can bring certain distant target intervals within reach. The direction of the advantage depends on the task and the definition of allowable control, rather than requiring a special moment when semantic modes appear.

A second coordinate makes success depend on both a choice and a precise landing. In this controlled setting, an intermediate intervention increases the fraction of tasks for which a successful command exists but does not improve reward learned by a one-command RL controller. Thus *attainability* and *learning to select an attainable action* are distinct questions. These mechanisms motivate a systematic study of intervention timing in frozen diffusion robot policies; their validity in actual robotic systems remains to be established empirically.

---

## 9. What to keep in a short paper, and what is appendix material

**Core main-text evidence (if space allows):**

| Location | Recommended evidence | Why |
|---|---|---|
| Motivation | [Gaussian safe window](assets/figures/g08_gaussian_window.png) and [target bands](assets/figures/g09_gaussian_target.png) | Isolates the two competing effects without a complex path. |
| Toy model | [2D choice/precision schematic](assets/figures/g10_2d_choice_precision.png) | Makes geometry and joint reward self-explanatory. |
| Main results | [Oracle versus learned](assets/figures/g11_attainable_learned.png) | Communicates the central distinction in one plot. |
| Robustness | [Nominal versus held-out reversal](assets/figures/g12_heldout_reversal.png) | Prevents a universal intermediate-timing claim. |
| Discussion | [Post-hoc entropy](assets/figures/d01_entropy.png), if explaining actor selection | Shows a candidate mechanism, with the frozen-critic restriction. |

**Appendix or supplement:** dense scalar threshold/quantile sweeps, mode-count comparisons, predictor regret tables, many physical-strength conversions, CEM parameter-search trajectories, and F's full factorial. They strengthen the science by ruling out simplifications but should not dominate an introductory motivation.

**Group presentation:** The [distribution contact sheet](assets/figures/viz_distribution_sheet.png) and [eight-segment path animation](assets/gifs/04_example_trajectories_8_segments.gif) help explain fixed tasks. **GIF 04 shows outcome-selected example paths**, not random paths, and the original checkpoint/seed/generator lineage was **not independently verified**. Do not treat the displayed GIF rates as additional experimental evidence.

---

## 10. Open questions and extra work, ordered by cost

The current results are sufficient for a **well-qualified toy motivation**. Additional work is warranted only if a specific stronger claim is essential.

| Potential follow-up | What it would resolve | Cost / status |
|---|---|---|
| Audit labels, units and source mapping in the final paper | Avoid accidental switch of percentages, oracle populations, actor vs critic interventions | **No new experiments**; editorial check |
| Visualize reachable intervals/rectangles and actual path examples | Clarify why partial samples can help or hurt | **Already available** in this archive |
| Report existing training-seed paired intervals, not episode-level pseudo-replication | Strengthen the precision of C/D/E claims | **Already present** in reports; no compute |
| Actor feature × command-critic feature factorial | Isolate H1b's actor-only representation effect | **New RL training**; optional |
| Match online entropy schedules while learning critics | Test whether post-hoc entropy rescue transfers to full online RL | **New RL training**; optional |
| Small 2D **nonseparable** mixture with unit-robust reward gradients | Test a more genuine latent reward-geometry hypothesis | Lightweight exact-score toy possible, **not yet performed** |
| Matched robotic candidate coverage, critic ranking and actor execution | Test whether the toy actor-selection bottleneck transfers to robotics | **Computationally demanding robot evaluation**; not necessary for current draft |

Avoid broad new sweeps without a concrete hypothesis and a budget matched to the claim.

## Final bottom line

**Supported in the actual toys:** bounded control authority can decline late; retaining a partial sample can expand or restrict which targets are reachable; actuator and task choices can reverse the preferred timestep; an attainable command can exist without being selected by a reward-trained actor; and frozen critics can sometimes guide better post-hoc selection with additional optimization/search.

**Not supported as general laws:** intermediate steering is intrinsically superior, semantic decisions necessarily crystallize at the measured window, reward-aligned latent directions necessarily improve over time, a prefix necessarily makes RL easier, or the toy's actor-selection mechanism explains specific robotic results.

The strongest experimental contribution is a **careful separation of controllability, task reachability and learnability**, supported by mathematical toy controls and explicit counterexamples—not a universal claim that one denoising step is best.
