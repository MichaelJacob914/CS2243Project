# Why can the timing of a bounded edit matter?

**One Gaussian suffices for two seemingly opposite observations.** Waiting can remove the ability to change a decision, yet make a distant target reachable on some draws. What changes is not the information in a Gaussian seed: it is the center and width of the interval the actuator can reach. A second coordinate lets us ask a different question: when a successful edit exists, does a trained controller choose it?

### 1 · A threshold without modes

Take a scalar normal output and ask to reverse its initial sign. To count as a *safe* reversal, also require distance greater than 7/12 beyond zero. With native replacement, the first command discards the seed. Later commands retain part of the sample and have less room to move around it. [Figure 1](FIGURES/01_gaussian_window.pdf) shows this for one positive seed and then integrates over **all** seeds. In the 20-step setting a safe reversal is possible for 100% at step 0, 55.31% at 7, 22.23% at 9, and none at 14. Merely changing sign is easier. This Gaussian reproduces A’s matched Gaussian-null safe window (75% and 25% crossings at 7 and 9); the bimodal route’s crossings are 8 and 11. Neither the existence nor the narrowness of a window proves semantic commitment. Its location depends on the score, schedule, clearance and permitted intervention.

### 2 · The same Gaussian, a different task

Now ask for a landing in g±.05, measured in physical position E/4. At step 0, every seed has the *same* reachable interval (about ±.236). At step 6 it is narrower but shifted according to the seed. For g=.31 the band begins at .26: initial replacement misses every time; some retained centers put the intermediate box inside reach. The result is about the existence of a command, not an increase in random-command success. [Figure 2](FIGURES/02_target_reachability.pdf) shows both an example and the population probabilities.

| Goal magnitude | Finite DDIM, k0 → k6 | Exact clean flow, initial → same intermediate noise level |
|---|---:|---:|
| .25 | 100 → 55.52% | 100 → 59.72% |
| .30 | 0 → 20.65% | 100 → 29.57% |
| .31 | 0 → 15.62% | 0 → 24.40% |
| .35 | 0 → 3.78% | 0 → 9.35% |

These are analytical intersections verified with a lightweight seed-quantile calculation for .31. At .30 exact-flow initial reach **just touches** the inclusive band with a boundary command; a strictly tanh-squashed actor cannot attain that equality. At .31 and .35 the native advantage survives the clean-flow comparison. At .25 the ordering is reversed. The precise optimum is not the finding.

**Which budget?** With command bounds .8 / 1 / 1.2, k6 reach at .31 is 3.56 / 15.62 / 41.43%; at 1.2 initial replacement already reaches the band for every seed. Under the unit native box **plus** an identical maximum landing displacement of .10 from each unedited outcome, the .31 comparison remains 0 vs 10.90% (32,768 deterministic normal quantiles). The cap limits actual motion but does not equalize reachable sets. **Replacing** the actuator by a freely chosen ±.10 displacement around the same final base landing removes all timing differences exactly. The two controls answer different questions; neither is the earlier matched *input*-displacement comparison.

### 3 · Choice and precision without a trajectory diagram

Draw a bimodal choice coordinate R and independent Gaussian precision coordinate E. A request specifies side D and target g. Success means **DR>7/12 and |E/4−g|≤.05**. These inequalities are exactly the two original path predicates, not an analogy. [Figure 3](FIGURES/03_choice_precision.pdf) fixes D=+1 and g=.30. Gray contours are the target density; gold is success (left boundary excluded). Outlines are exact finite-suffix images for two illustrative seeds: the k0 box is identical across panels; the shifted k6 box reaches gold for only one of these seeds. The panels are not estimates of population frequency.

**A asks whether the choice can be reversed, B whether both inequalities can be met, C whether the actor meets them.** On the nominal equal-weight signed tasks, k0→k6 raises population attainable success 50.00→59.81% but reduces mean learned success 50.00→48.17% at the final budget (five training seeds; [Figure 4](FIGURES/04_attainable_vs_learned.pdf)). No new RL fit is needed: we have changed the description, not the reward or controller. Under the held-out wider/taller obstacle, tighter tolerance and shifted targets, k6 loses. The comparable paired-bank differences are **+9.86 vs −15.93 percentage points** ([Figure 5](FIGURES/05_timing_counterexample.pdf)); do not substitute the population +9.805 for the first bar.

**Why isn’t an attainable command enough?** In command space the successful set is the bounded box intersected with a route half-interval and landing strip pulled back through the two suffixes. That rectangle can be nonempty but tiny. At k6 on hard tasks, the oracle succeeds on 20.49%, a uniform command on 0.40%, the original actor on 0.60%. These do not identify a single learning mechanism. On a separate common bank, a 290-candidate critic search scores 20.61% vs 0.52% for the one-shot actor. Ranking a supplied successful candidate is not the same operation or compute budget as proposing it. The clean-action critic additionally needs candidate decodes. More positive experiences alone did not rescue the actor; terminal entropy removal helped **during frozen-critic continuation**, not necessarily during online learning.

### What this motivates in robots

Measure the physical effect of a bounded edit, the availability of task-successful candidates, and the controller’s ability to choose one separately. The scalar examples establish actuator-dependent reach, not learning speed; the existing trained actors establish a performance difference only for their tested setup. Better reward directions, easier learning from intermediate features, identity-specific preservation as a general cause of higher reward, and a universal best robot timestep remain unestablished. In particular, the H1a conditioning comparison reverses under a change of margin units; the H1b feature intervention changed **both** actor and command-critic inputs. Neither provides a causal explanation for a robot result.

[Derivations](DERIVATIONS.md) · [Source map and regeneration](SOURCE_MAP.md) · [Integration](INTEGRATION_NOTES.md) · [Review notes](REVIEW_NOTES.md)
