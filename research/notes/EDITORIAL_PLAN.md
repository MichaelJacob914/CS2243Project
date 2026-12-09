# Editorial plan — condensed CS2243 toy notes

**Goal:** Replace the 26-page rolling progress report with a focused, structured research brief while preserving the underlying data and detailed derivations.

1. **Lead with the claim and scope.** The report begins with the scalar sign-reward model and actual DDIM time coordinates, rather than a long project-status table.
2. **Group the mathematical machinery once.** Exact forward finite control and exact finite-DDIM inverse criteria are established before reporting any optima; local Jacobians are explicitly distinguished from finite controls.
3. **Put experimental results in a causal order.** Start with the original positive control; then unit-variance normalization and sampler refinement; then control-cost quantiles and adaptive information; finally test critical-window predictor quality.
4. **Reduce duplicate figures and tables.** Keep one primary budget figure, one standardized three-way comparison and refinement plot, quantile threshold/mean curves, predictor regret and calibration robustness. Retain only tables necessary to interpret headline numbers.
5. **Protect scientific qualifications.** Preserve physical versus noise-space feasibility, forward law versus DDIM prefix versus Monte Carlo, pointwise versus paired uncertainty, shallow near ties, and lack of robot-policy causal verification.
6. **Preserve details.** The original complete LaTeX document is `main_detailed.tex` and all source figures, CSVs, and GIFs are retained. `main.tex` is the new concise default compiled by Overleaf.
