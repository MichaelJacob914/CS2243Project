# Source map

All percentages are success probabilities ×100; differences are percentage points. The [corrected draft evidence map](../CS2243_Motivation_Audit_Corrected_Overleaf/EVIDENCE_MAP.md) and [audit](../CS2243_Motivation_Audit_Corrected_Overleaf/audit_2026-12-08/CLAIM_VERIFICATION.md) guide interpretation; the renderer reads original experiment tables.

| Figure | Primary source and extraction |
|---|---|
| 1 | [Trajectory decoder and segment predicates](../toy_experiments/trajectory_pilot/pilot.py). At s=i/8, x=2s−1 and y=.8R(1−abs(2s−1))+.25E max(0,4s−3). For requested sign D, route success needs DR>7/12; landing needs abs(.25E−g)≤.05. Both must hold. |
| 2 | [A curve](../toy_experiments/critical_window_abc/experiment_a/results/curves.csv): Q_integral, route75, K20 cosine, unclipped discrete chain, normal start, native/1/safe. The renderer uses the saved alphas and the [pilot’s clean, route and center equations](../toy_experiments/trajectory_pilot/pilot.py) to reconstruct the illustrative strongest edit. The stored integration yields 66.3086% at k8 vs 66.32% in the finer reference; both round to the plotted 66.3%. |
| 3 | [C per-seed data](../toy_experiments/critical_window_abc/experiment_c/per_seed.csv): native bound 1, raw features, 32,768 labels, ratio 1, five seeds. arm_U vs mean J_untouched, steps 0 and 6. |
| 4 | [A/B/C](../toy_experiments/critical_window_abc/REPORT.md), [D/E/F](../toy_experiments/critical_window_abc/followup/REPORT.md); adapts the [existing framework](../motivation_synthesis/CONCEPTUAL_FRAMEWORK.svg) into a question-first roadmap. No quantitative factorization or normalization-independent conditioning claim. |
| 5 | [B paired contrasts](../toy_experiments/critical_window_abc/experiment_b/contrasts.csv): native/mix, selected=6 against=0, nominal .05 and altered .035 tolerances, delta/lower/upper. Reuses estimates from the corrected draft’s sign-reversal plot. Neither bar is the separate analytic population contrast (+9.805 or −15.759 pp). |
