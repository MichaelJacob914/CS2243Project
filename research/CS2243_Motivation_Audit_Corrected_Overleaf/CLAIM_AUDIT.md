# Consolidated scientific claim audit — 15-page revision

This file is an **editorial integration** of the independent `research_audit.zip`; the unmodified independent findings are preserved in `audit_2026-12-08/`. The revised manuscript was compiled and re-rendered, but no original policies were rerun. Verify provenance in `EVIDENCE_MAP.md` and the original claim ledger before promoting a number to a final paper.

## Central result: supported under explicit conditions

- Nominal **exact-population** native-replacement joint oracle: k0 **50.00%**, k6 **59.81%** (+9.805 pp).
- Reward-only deterministic actor final success averaged over five training seeds: k0 **50.00%**, k6 **48.17%** (−1.831 pp).
- Hence k6 has **11.64 pp unattained headroom**, not an actor learning advantage. Neither the aggregate gap nor the toy critic-search result proves the same cause in robotics.

## Corrections required by the independent audit (incorporated)

| Finding | Earlier vulnerability | Corrected interpretation | Manuscript pages |
|---|---|---|---|
| **H1b identification (major)** | Presented prefix-versus-seed as actor-only input test | The common feature map changes **both the actor and Q_W**, including training/replay; Q_A input remains unchanged. Final +.007 pp with interval crossing zero; tiny exploratory full-curve AUC +.010 pp. No isolated actor effect or equivalence. | 1–2, 11, 13, 15 |
| **H1a units (moderate)** | Implied improved underlying reward geometry | Archived ratio 2.176→2.026 with .35/.10 units; independent smooth calculation at equal physical units reverses 1.601→1.712. Both absolute sensitivities decrease; landing margin counted twice. | 2, 13, 15 |
| **Reachability transfer (moderate)** | Nominal +9.81 pp may be read as stage-wide advantage | Same selected k6 changes sign to **−15.93 pp** on a held-out wider/taller obstacle + narrower tolerance + changed target magnitudes. Distinguish paired-bank estimate from separate exact factorial −15.76 pp. | 8–9, 13, 15 |
| **Candidate-bank compute** | Equal 20.61% critics could imply one-call equivalence | Both critics choose success when the *290-candidate* bank contains one; Q_W needs 290 scores, Q_A additionally 290 suffix decodes. 20.4% selected-index agreement; the actor's .52% is one command. | 11–13 |
| **Preservation identities** | Misnamed 840 paths as all wrong-sign; reversed intact/permuted counts in map | 840 are initially correct landing but **failed requested safe clearance**, only 658 wrong-sign. Intact **19,615** vs permuted **19,609** of 32,768 bank outcomes. | 8, evidence map |
| **Actor entropy** | Phrasing could imply online intervention / identical trajectories | Post-hoc actor-only continuation on frozen critics, matched mini-batches and random innovations (not identical commands), no *new training labels*. Five-seed sign-flip p=.0625. | 11–13 |
| **Timing origins** | Forward-sign midpoint substituted for archived predictor, omitted noise cap | Correct predictor was **finite DDPM sign-regeneration midpoint**; separate forward calculation happens also to be 2/24. Large-radius stress without unit noise cap; with tested cap those losses vanish. | 5–6 |
| **Robot provenance** | Pooled episodes and summary cells might be mistaken for new replication | Transport seed curve aggregates, Exp13 per-seed contrast, Exp14 censored clustered-state count, Exp28 N32 partial grid and paired SEs now explicit. Avoid/π0.5 only report-level without original episode logs. | 1, 14 |
| **Coverage and available records** | Suggested smaller-bank replay from NPZ and claimed complete transfer appendix | NPZ does **not** store all scores/labels, so subset replay needs fresh frozen-critic rescoring; optional transfer table is 12 selected rows, and full **96-cell CSV** is bundled. | 11–12, 15 |

## Remaining evidence boundaries

1. **Robot actor-selection bottleneck unresolved.** Existing robot timing curves do not estimate a reachable-set oracle and an actor on a matched conditional population. The toy illustrates one possible mechanism; it does not identify the cause of Transport's improvement.
2. **Actor-specific H1b unresolved.** To isolate this effect would require a factorial **actor features × Q_W features** fit (preferably with controlled replay). This is future training, not necessary to present the toy faithfully.
3. **H1a reward geometry unresolved.** Changes in normalized margin Jacobian condition number, especially orthogonal axes constructed into the toy, do not establish reward-aligned semantic directions or control generalization. The smooth-unit sensitivity has already been tested; don't list it as pending work.
4. **Small-bank search budget unresolved.** Full-bank success and chosen-index agreement can be recomputed; arbitrary smaller banks require re-scoring the archived candidate proposals because scores/labels for all candidates are not retained in NPZ.
5. **Online entropy mechanism unresolved.** Post-hoc frozen-critic optimization isolates a terminal objective difference only. New matched online RL would be required to make a collection-policy claim.
6. **Robotic episode-level provenance partly unavailable.** For a final robotics paper, recover original Exp15/25 logs and Exp28 paired episode records if possible; clarify uncertainty over independent training seeds separately from episodes.

## Low-cost action order

**Already completed, no additional simulation:** numerical spot checks of the B held-out contrast, full-feature H1b statistics, H1a unit-reversal, bounded 290-bank selection outcomes, updated manuscript language and figure/LaTeX compilation. **If the group wants a stronger paper claim:** prioritize recovering archival robot outcomes and specifying training-seed uncertainty. **Only with new compute:** actor-only feature crossing, online entropy study or robot bank-reachability experiment; none is necessary for this Motivation discussion draft.

**Scope verdict:** suitable for group discussion. The narrower, independently supported conclusion is that intervention timing changes task-dependent bounded reachability and that increased reachability need not lead to greater learned success; no general intermediate optimum or established robot transfer mechanism follows.
