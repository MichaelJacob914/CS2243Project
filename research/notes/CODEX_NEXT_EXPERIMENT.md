# Codex follow-up: When can critical-window measurements predict steering time?

Reuse the Gaussian-mixture implementation session. Work in the current CS2243Project checkout. **Read and verify**:

- `research/toy_experiments/mixture/README.md`, the code under `src/`, tests, and saved CSVs.
- `research/toy_experiments_proposal.md` and `research/toy_experiments_independent_review.md`.
- The updated Overleaf `notes/main.tex`, especially **"Finite-control steering-time predictions and critical windows"**. Treat its formulas as hypotheses to independently verify, not unquestioned ground truth.
- `adsrl/sampler.py` and `scripts/exp14/` for timestep, additive-kick, regeneration, and critical-window conventions.

## Objective

Test exactly **which information in a critical-window diagnostic is sufficient to predict an effective steering timestep**, and when additional information about the intervention budget, distribution, and actual sampler is necessary. Do not attempt to show that the critical-window midpoint must work. Make the study small, analytical, and falsifiable. Extend `research/toy_experiments/mixture/` rather than starting another independent benchmark.

## 1. Verify the mathematical predictions

Independently check these four statements before running comparisons:

1. Under the exact forward symmetric Gaussian-mixture law, the finite physical-radius gain is the normal-CDF interval mass, and its interior optimum solves the first-order condition in `notes/main.tex`; compare endpoints too. Verify the infinitesimal optimum and its `O(h^2)` shift for small finite `h`.
2. Under the actual unclipped, sign-preserving DDIM sampler, the exact finite-radius gain is `Phi(T_k^{-1}(h)) - 1/2`, and with an additive noise kick replace `h` by `c_k w`, with the special step-0 convention.
3. The local physical/noise criteria are respectively `argmin_k T_k'(0)` and `argmax_k c_k/T_k'(0)`; compute the derivatives by differentiating the DDIM updates, not by fitting reward data.
4. The full **exact Bayes route-label resolution** curve `R_B(a)` can be inverted to obtain mixture SNR `rho(a)` in this model. For finite control, predicting physical reward also requires the absolute scale `h/m`. This identification is about the **forward law**, not automatically the stochastic-DDPM window estimator or finite-DDIM prefixes.

Document any mathematical corrections rather than silently changing formulas.

## 2. Freeze prediction methods and information access

Compare at least the following, and state clearly what each is allowed to observe:

- **Window midpoint/width heuristics:** predeclare a small set from the existing Exp 14/15 definitions; do not tune margins or crossing thresholds on the evaluation cases.
- **Full-curve model-based predictor:** reconstruct forward-law gain from the exact Bayes route-resolution curve. Separately explore what happens when the scale `m` is unknown or estimated on calibration-only samples.
- **Empirical boundary-density proxy:** estimate near-zero prefix density using calibration trajectories only, optionally paired with the physically achievable input displacement. Evaluate its predictive power and sensitivity to bandwidth/sample size.
- **Finite-DDIM local Jacobian predictor:** use `T_k'(0)` (and `c_k`) without reward observations. This is a local/small-control predictor, not an arbitrary-finite-radius oracle.
- **Exact finite-DDIM inverse-map prediction:** an analytical **reference oracle**, using the full sampler and intervention. Do not present it as an equally information-limited or deployable competitor.

Keep generating component `B`, executable sign, and thresholded Gaussian-null sign as distinct features. Never substitute a stochastic DDPM resolved fraction for an exact Bayesian route-resolution curve without validating the relationship.

## 3. Minimal evaluation matrix

Use the **existing** primary mixture, prespecified held-out mixture, and moment-matched Gaussian null. Compare the 20-step and 8-step DDIM grids, physical and noise-space budgets, and prespecified magnitudes including `0.02` and `0.10`. A few additional magnitudes are acceptable to test finite-control breakdown, but choose them before looking at outcome plots. Respect the optional `w <= 1` feasibility cap and report unreachable cells rather than changing budgets.

For each method, report:

- Predicted timestep and corresponding training `t`, `alpha_bar`, and log-SNR.
- Exact best-fixed gain and **reward regret** at the predicted timestep, in percentage points.
- Whether the predicted optimum is meaningfully separated from neighboring steps (avoid treating a `0.001 pp` difference as a strong win).
- Failure modes: mismatched forward vs DDIM marginals, feature-definition mismatch, unknown scale, clipping, and wrong control units.

Use deterministic quadrature/monotone inversion where available; Monte Carlo only for estimator robustness or independent validation. Hold out evaluation trajectories/seeds from any calibration or rule fitting. Include a null where the window is measurable but has no semantic route label.

## 4. Deliverables and stop condition

Add a small, reproducible comparison module, tests, CSV tables, and **one or two main figures** under the existing `mixture/` directory. Ideal figures compare predicted and actual steering gains across diffusion levels, and summarize prediction regret across methods/budgets. GIFs are optional only if they teach something static figures cannot.

Update the experiment README with the precise assumptions and conclusions. After tests and results are verified, update only the relevant section/figures in the current Overleaf `notes/main.tex`, preserving the existing report. Compile LaTeX if available.

Do not start branch-and-select, train a denoiser/critic, or launch new robot experiments. **Finish this focused predictor comparison and stop for review.** A negative result for the midpoint heuristic or a model-based prediction that works only under strong assumptions is a valid scientific result.
