# CS2243 — Intermediate Diffusion Steering: Audit-Corrected Discussion Draft

**15-page hypothesis-first Overleaf project (8 December 2026).** This is a comprehensive discussion version, **not** a claim that intermediate steering always helps. The independent read-only audit found no critical defect in the nominal attainable-versus-learned comparison, but identified limitations that materially change H1a/H1b and transfer interpretations.

## Overleaf instructions

1. Overleaf → **New Project** → **Upload Project** → choose this ZIP.
2. Set `main.tex` as main file, compile using **pdfLaTeX**. BibTeX and shell escape are unnecessary for the standalone report.
3. Each main topic is in `sections/*.tex`; `main.tex` places a `\clearpage` between topics. Figures are stored in `figures/`, selected archived data in `data/`, optional studies in `optional/`.
4. `main.pdf` is the preview of this exact snapshot. The ZIP should compile directly after extraction.

## Page guide

| Page | Editable source | Content |
|---|---|---|
| 1 | `01_problem_and_hypotheses.tex` | Original intuitions and robot motivation, H1a/H1b/H2/H3/H4 |
| 2 | `02_reward_structure_and_learning.tex` | H1a geometry vs H1b joint actor/critic feature switch, oracle gap |
| 3 | `03_preservation_and_commitment.tex` | Actuator semantics, preservation, operational critical window |
| 4 | `03b_conceptual_framework.tex` | Bounded authority → reachability → selection → realized performance |
| 5 | `04_scalar_gaussian.tex` | Scalar analytical and finite-DDIM controls |
| 6 | `05_standardized_controls.tex` | Standardization, quantiles, DDIM refinement, timing proxies |
| 7 | `06_experiment_a.tex` | Safe route reversal (landing unrestricted) |
| 8 | `07_experiment_b.tex` | Nominal exact oracle and preservation counterfactuals |
| 9 | `07b_robustness_and_transfer.tex` | **NEW:** held-out reversal and budget-dependent feasibility |
| 10 | `08_experiment_c.tex` | Reward-only learning and unattained oracle headroom |
| 11 | `09_actor_followup.tex` | Post-warm exposure, frozen-critic entropy, joint H1b features |
| 12 | `09b_critic_search.tex` | **NEW:** clean-action vs command critic, 290-command bank |
| 13 | `10_assessment_and_robotics.tex` | Revised hypothesis verdicts and H1a unit reversal |
| 14 | `11_robot_evidence.tex` | Robotics: explicitly graded observations and limitations |
| 15 | `12_claim_audit.tex` | What the evidence can support and next checks |

All section paths in this table are relative to `sections/`.

## Evidence and audit resources

- **`audit_2026-12-08/`** — Independent Codex review as supplied by the user: claim verification, methods, reproduction scripts and verdict. These scripts expect the full original research repository and are included for traceability, not standalone reproduction inside Overleaf.
- **`EVIDENCE_MAP.md`** — Page-by-page mapping to included original reports, code, CSVs and independent evidence status.
- **`CLAIM_AUDIT.md`** — Consolidated scientific scope and correction list; uncertainties and minimal future checks.
- **`REVISION_NOTES.md`** — Exactly what changed relative to the preceding 13-page draft.
- **`GROUP_DECISIONS.md`** — Suggested reading order and main paper vs appendix choices.
- **`source_primary/`** — Selected copies of primary research outputs. **Not the full research repo** (original saved policies, full episode banks and scripts are not all included).
- **`data/experiment_b_heldout_contrasts.csv`**, **`data/transfer_factorial_all.csv`**, **`data/experiment_b_rms.csv`** — Source-level data supporting the new transfer and budget page.
- **`source_primary/critical_window_abc/followup/critic_search.npz`** — Saved full-bank selection outcomes and indices; not the complete per-candidate critic-score array needed for smaller-bank replay.
- **`figures/oracle_sign_reversal.pdf`** and **`figures/critic_search_by_seed.pdf`** — New editable vector graphics (plus PNG previews).

## Non-negotiable distinctions

- The nominal *exact population* oracle is 50.00% at k0 and 59.81% at k6; trained one-command actors reach 50.00% and 48.17% on their specified evaluation bank. The learning gap does not explain its own cause.
- The *held-out paired bank* at an altered obstacle/aperture/goal gives **−15.93 percentage points** for k6−k0 (versus **+9.86 pp** in the nominal held-out bank). The separate altered analytical population summary is **−15.76 pp**; these numbers are not interchangeable.
- H1a's apparent improvement is **not invariant to physical margin scaling**; an independent smooth-population rescaling reverses the direction. H1b was a **joint actor and command-critic representation switch**, not actor-only.
- Both learned critics can select bank-available successes, but their **290-score** candidate search is not equal-cost to a one-shot actor; the clean critic additionally needs all candidate suffix decodes.
- The post-hoc entropy result freezes critics and collects **no new training reward labels**; it does not test an alternative online entropy schedule.
- Toy and robot evidence are different experimental units, and the same causal bottleneck has **not** been identified in robotic evaluations.

For a short group paper, prioritize pages **1–4, 7–10, 12–14**. Pages 5–6 provide controls against overclaiming; page 15 is an internal audit checklist.
