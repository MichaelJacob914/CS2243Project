# Optional local GPU experiment (only if the main project has time)

Read `MULTIMODAL_README.md` and `sections/multimodal_separability.tex` before starting.
The exact-score CPU experiments are complete and must remain unchanged.

**Objective:** Determine whether the finite-DDIM intervention-timing results found for exact-score standardized Gaussian mixtures persist with a learned denoiser, and which failures come from approximation rather than the decision geometry.

1. Start with 3 equally weighted modes in 2D, 4 modes in 3D, then (only if worthwhile) 8 modes in 7D, using the existing regular-simplex data generator with Cov(X)=I.
2. Train a small epsilon-prediction MLP with the same cosine schedule; keep the training set, model capacity, loss and held-out tests explicit, and run at least 3 independent model/data seeds per selected configuration.
3. Compare the learned score with the exact score (held-out denoising MSE, score-direction cosine) and the learned DDIM sampler with the exact-score sampler (target-mode distribution, paired prefix paths, final mode labels).
4. Reuse the same frozen physically aligned shifts and noise-space kicks, using identical initial latent noise and steering budgets per timestep. Measure true nearest-center target reward, finite-DDIM timing curves and reward regret; do not optimize timesteps on the evaluation set.
5. Only if the learned-model comparison changes the picture, consider unequal mode frequencies, anisotropic covariance or two separate task decisions; state why the added complexity is needed.
6. Save CSV results, per-seed uncertainty, a concise report and up to 2 explanatory GIFs. Leave the original `mixture/` results and Overleaf notes intact, and stop after reporting results.

Use CPU for analytic references and the smallest smoke tests. Use the local GPU for repeated learned-denoiser training, large latent/action dimensions or robot-policy rollouts. This is optional; **branch-and-select remains the more important next independent experiment** for the current paper narrative.
