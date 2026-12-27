# Agenda notes 2026-12-23 (user, ~01:15)

- Goal restated by the user: very thorough experiments, to reach a conclusion or prescription about steering across
  modalities.
- New user idea: measure the conditional variance of pi0 / VLAs on intentionally ambiguous tasks, where multimodality
  is forced. Deterministic tasks showed the noise matters little; under real multimodality that may change.
  - Related, done: exp34 on pi0.5 and SmolVLA (vague prompt on LIBERO-Object) and on DiT / ADM / SD3.5 (near-class
    groups, homonyms).
  - Missing: pi0 (not pi0.5); naturally multimodal tasks with no prompt manipulation; GR00T; and the link to steering
    (does ambiguity make early, noise-based steering more valuable?).
- Adaptive k has been done only on pi0.5 LIBERO-PRO (exp17) and GR00T RoboCasa (exp35). Both have flat k-curves, so
  adaptive had nothing to find. pi0.5 RoboCasa (exp38) has a real window and is the informative test bed.
