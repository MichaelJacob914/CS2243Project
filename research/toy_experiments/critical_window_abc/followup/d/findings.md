# D — Where the step-6 reward-only learner loses reachable hard successes

## Baseline: rare experiences, not zero experiences

The original step-6 action box admits a hard-target success on **20.493%** of contexts (easy 99.118%). Under uniform commands the hard joint hit probability is **0.402%** in the population: the old 0.476% was a smaller diagnostic-bank estimate, not the exact population value. On our independent fixed probe bank it was 0.406% by interval integration. In the published five fits, deterministic final hard success was 0.598% vs 95.740% on easy targets; the more informative comparison is each target's *own* ceiling.

Replaying the original RNG calls without refitting shows that each fit saw **160–202 online stochastic hard positives**, plus **9–16** warm hard positives. Uniform action-critic replay presented **30,838–47,906** positive hard draws but only **166–214 distinct positive transitions**, out of ~4.0–4.1 million hard draws. Uniform replay therefore did not literally hide all positives. Observable scarcity concerns diverse, relevant examples and their relative weight: 40,000 repeat draws are not 40,000 new positive experiences.

On the new D3 bank, 846 of 4,096 hard prefixes were feasible, but only 8.42% of all 4,096 had both outcomes among 32 natural uniform probes. A deliberately privileged successful point versus an ordinary failing point on the **same feasible prefix** gave baseline QA/QW rank accuracies of **99.976% / 99.882%**. Mean QW scores were .789 on these constructed successes and −.007 on failures. These are unconstrained regression scores, not probabilities. This test measures coarse discrimination on supplied positives; it does not test whether gradient descent can locate the rare points.

At deterministic actor outputs that missed a feasible hard target, the mean cosine of the learned QW gradient with the closest feasible command direction was **+.018**; only 51.1% pointed into its half-space. Wrong-boundary saturation above .99 was zero for both route and endpoint. A terminal stochastic command hit the hard target 1.870% of the time on this bank, versus .615% for the deterministic actor. Separately, frozen reward-driven objective gradients on 64 replay minibatches had mean-vector norms 1.717 (easy) vs .120 (hard); actual Adam reward-marginal SNR was 1.505 vs .519. These observations distinguish ranking, local guidance, stochastic collection and the deployed policy. They do not establish that a poorly estimated critic is the unique cause of failure.

QA/QW hard-target Brier scores were .00048/.00068 on uniform commands versus .0361/.0509 on the constructed 50:50 case-control bank. The small natural-bank error partly reflects the predominance of failures. The mean distance from a failed feasible actor command to the closest successful-box boundary was .640 in command units (Euclidean distance); a high score for a successful candidate need not imply a useful gradient throughout that distance.

The [fixed design](DESIGN.md), [target-specific probes](probes.csv), [signed replay exposure](signed_replay.csv), [raw probe predictions](probe_predictions/) and [reproduction instructions](README.md) give the denominators, target strata, distinct- versus repeated-label accounting, and separation of diagnostic and learner information.

| Five-baseline diagnostic | Easy | Hard |
|---|---:|---:|
| Feasible on fixed D3 prefixes | 99.292% | 20.654% |
| Uniform-command success volume on those prefixes | 6.423% | 0.406% |
| Terminal mean-command / sampled actor success | 96.064% / 84.542% | 0.615% / 1.870% |
| Positive label among original QA replay draws | 46.793% | 0.964% |
| Within-prefix QA / QW case-control ranking accuracy | 99.990% / 99.931% | 99.976% / 99.882% |
| Mean QW-gradient cosine on missed feasible cases | +.234 | +.018 |
| Actor coordinates saturated beyond ±.99 | 0% | 0% |

The oracle, replay and query diagnostics have different denominators: the first three rows concern the held-out D3 prefix bank, the fourth concerns transitions actually sampled in training, and the last three concern the relevant diagnostic subsets. A ranking pair is not an independently trained policy.

## Controlled training: tripling positive exposure alone did not improve the deployed actor

Each row below is the mean over the same five training seeds. All four arms executed exactly 32,768 chunks and took 31,744 updates per learner component per seed. “Corner” replaces 25% of hard-target actor proposals with a signed near-boundary proposal based on the requested task. “Priority” gives observed positive hard transitions about half the hard action-critic replay slots, **not** half the actor or distillation slots. A combination tests directed collection while that critic replay mix is approximately fixed.

| Online training | Distinct hard positives collected per seed | Hard QA draws positive | Hard success | Easy success | Overall success |
|---|---:|---:|---:|---:|---:|
| Original | 198.2 | 0.964% | 0.579% | 95.927% | 48.253% |
| Directed corner | 554.4 | 3.059% | 0.558% | 96.029% | 48.293% |
| Positive replay priority | 315.6 | 49.064% | 2.661% | 95.592% | 49.127% |
| Directed + priority | 632.4 | 49.191% | 2.354% | 95.764% | 49.059% |

The three outcome columns are deterministic policies on the independent 2243400 bank. The four mean **hard** outcomes on the original untouched bank were 0.598%, 0.582%, 2.583%, 2.354%. Relative to the population hard ceiling of 20.493%, the best arm still left **17.831 pp** unused. On the new finite bank its directly matched gap was 17.389 pp (ceiling 20.050%). Positive collection counts include the same 12.2 warm hard positives per seed on average. Corner alone obtained 394.4 directed positives and 147.8 online actor positives; without injection the original actor collected 186.0. Both corner arms used the same 19,732 extra proposed commands over five seeds, generating the same 394.4 directed positives per seed (9.993% hit). Each replaced, rather than added, an executed command.

**Prespecified primary bank, untouched in the original experiment.** Hard-return contrasts versus the original procedure were −.016 pp for corner [−.225,+.193], **+1.985 pp for priority** [+1.567,+2.403], and +1.755 pp for both [+1.076,+2.434] (paired 95% t intervals). The interaction was −.214 pp [−1.149,+.721]. The separate bank in the table agrees; it does not replace the primary estimand.

**Independent-bank confirmation.** Corner minus original hard return was −.021 pp [−.202,+.160]. With priority already active, adding corner changed hard return −.308 pp [−1.105,+.489], despite doubling collection of distinct hard positives. In contrast, prioritizing observed successes improved hard return **+2.083 pp** [+1.646,+2.519] under the original collection rule and **+1.796 pp** [+.907,+2.684] under directed collection. All five paired priority effects had the same sign in both comparisons (minimum exact two-sided sign-flip p=.0625). The interaction was −.287 pp [−1.249,+.675]; no resolved synergy. Averaging across the other factor gave +1.939 pp [+1.431,+2.447] for priority and −.164 pp [−.484,+.156] for directed collection. Learning was initially slow in all arms: mean normalized hard-success AUC through 16,384 labels was 0.008%, 0.014%, 0.154%, 0.159% in table order.

The priority intervention changed **which observed labels trained QA**, without changing per-context actor/temperature or distillation state draw counts at all. Because this is online training, changing QA also changed future actors, which then collected more successful experiences (303.4 actor hard positives with priority alone). This is a causal contrast between *training procedures*, not a decomposition of every pathway or a fixed-replay mediation test. The interventions rule against “the baseline simply never saw a hard success” and show that reweighting observed positives helps appreciably more than collecting this particular extra set. They do not rule out a different coverage strategy. The task-signed corner is hand-designed, not geometry-neutral. Its [population proposal law](../proposal_law.csv) mainly raises hit density on reachable prefixes, not the fraction of prefixes that admit a success.

The fixed hard case-control probe had zero ranking errors for either critic in both priority arms; QW's mean constructed-positive score rose from .789 to .895 with priority alone. Yet uniform hard-command QW squared error worsened from .00068 to .00102 and the mean local gradient cosine remained +.020. Better relative ranking on supplied positives did not eliminate the much larger policy gap.

![How collected positives, replay exposure and deployed reward differ](exposure.png)

See the [per-seed budgets and results](per_seed.csv), [paired contrasts](factorial_contrasts.csv), [individual learning curves](learning.png), [update- and wall-time curves](learning_cost.png), and [training and evaluation ledger](budgets.csv). The 15 new D2 fits used 491,520 fresh training labels in total; the other five were archived, not refit.

## Frozen-critic test: the terminal critic contains actionable information

From each identical final DSRL actor, 2,048 additional deterministic mean-command actor updates against its **frozen noise critic**, without entropy or any new reward labels, raised new-bank hard success from **0.579% to 19.684%** (gain +19.105 pp; paired 95% t interval +18.751 to +19.460). Easy success reached 99.098%, overall 59.391%. Privileged smooth true-geometry optimization with the same actors, context/minibatch sequence and update count reached **20.024% hard, 99.149% easy, 59.587% overall**. Its hard advantage over frozen QW was only +.341 pp (+.258 to +.423; five positive signs, exact two-sided p=.0625). The published supervised oracle-command witness was reproduced exactly; on the new bank it attained 56.888% overall and 15.027% hard. It is a feasible model, not the numerical ceiling.

Thus the learned terminal QW is **not globally blind to hard successes**: the same actor class can exploit it almost to the privileged level in this setting. Weak single-step alignment at the archived outputs does not contradict effective multi-step shared-parameter optimization. This test changed several things together (fixed critic, further actor updates/fresh optimizer, deterministic training commands and no entropy); it cannot on its own identify entropy, online critic drift or extra optimization as *the* cause. Five frozen-Q fits consumed 2,621,440 model predictions, not binary training labels; the five privileged fits consumed 2,621,440 differentiable geometry score calls. Hard evaluation was identical, not the feedback channel.

![Five paired actor-only counterfactuals](actor_counterfactual.png)

### Explicitly post-hoc: fixed entropy under a frozen critic

After seeing the preceding rescue, the lead requested two additional controls. [Their separate design](POSTHOC.md) was reviewed **before** those fits. Holding the starting policy, terminal critic, sampled Gaussian noise, training states, number of updates and fresh Adam fixed, stochastic training with the archived positive alpha (mean .1929) reached only **0.712% hard**; setting alpha to zero reached **19.626% hard**. The paired difference was **+18.915 pp** [18.318, 19.511]. Easy success was 95.896% vs 99.110%, overall 48.304% vs 59.368%. Deterministic/no-entropy training minus stochastic/no-entropy training differed by just +.057 pp on hard targets [−.081,+.196]. Retaining alpha versus the starting policy changed hard return +.133 pp [−.101,+.367]. Archived temperatures are detached, per-seed scalars, not tuned or refitted.

The paired separation identifies a large effect of the **entropy term given the learned final critics and this offline continuation**. Zero-alpha optimization learned a much more concentrated policy: mean estimated conditional differential entropy changed from .022 nats initially to .036 with alpha retained and −10.06 with zero alpha (differential entropy can be negative). Outcomes measure deployment of the deterministic mean-command behavior consistently, **not** whether stochastic deployment is intrinsically worse. Nobody tested collecting the original online replay with zero entropy; doing so might remove indispensable exploration. These post-hoc diagnostics had 5,242,880 frozen-critic predictions, 20,480 additional actor updates and no fresh online binary labels.

![Post-hoc paired controls](posthoc_entropy.png)
