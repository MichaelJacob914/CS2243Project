# CS2243 - standardized separability and multimodal DDIM pilot

This supplements the existing one-dimensional Gaussian-mixture report. **It is an exploratory exact-score CPU toy, not a trained high-dimensional model or a robot-policy result.**

## What was computed

- 2, 3, 4, 8, 16 equally probable modes arranged as a regular simplex in `M-1` active dimensions (up to 15D), all with exactly `Cov(X) = I`.
- Fixed separability parameter `rho=0.6` and a separate set matched for clean squared pairwise center distance `=3` (`rho=3/(2M)`). These do *not* match forward signal-to-noise at all noise levels.
- Two extra 4-mode controls, `rho=0.25` and `rho=0.85`.
- The 20-step project cosine DDIM schedule, with a frozen, exact Gaussian-mixture score and no clipping. One positive intervention of physical magnitude `h=0.2,0.5`, or additive noise-unit magnitude `w=0.2,0.5`, along the target-center direction.
- Forward-law Bayes label identification accuracy by 1D quadrature, and **exact forward-law target-mode steering gains** by a separate 1D quadrature formula.
- Direct deterministic DDIM sampling, paired across steps using **65,536 scrambled Sobol initial draws** per model. Five further independent scrambles (65,536 each) evaluate the preselected `h=0.5` step-vs-initial advantage for 6 representative models. A sampled optimal timestep is not a population-level theorem; nearby steps can be near tied.
- 8-/32D ambient check: added 25 independent Gaussian background dimensions to an 8-mode 7D simplex, and rotated both centers and steering directions. These controls leave the decision geometry unchanged by construction.

## Reproduction

Use a Python environment with NumPy, SciPy, Matplotlib, and PyTorch (PyTorch is used only for optional sampler cross-check):

```bash
# Run from this Overleaf project directory
OPENBLAS_NUM_THREADS=1 python analysis_scripts/multimodal_exact_score_sweep.py --samples 65536
OPENBLAS_NUM_THREADS=1 python analysis_scripts/multimodal_replication.py
OPENBLAS_NUM_THREADS=1 python analysis_scripts/multimodal_forward_replication.py
OPENBLAS_NUM_THREADS=1 python analysis_scripts/standardized_quantile_means.py
```

To verify the generalized NumPy DDIM step against the repository's exact `adsrl.sampler.ddim_step`, place `CS2243Project/` alongside the project or adjust the `REPO` path in `analysis_scripts/verify_multimodal_sampler.py`, then run:

```bash
python analysis_scripts/verify_multimodal_sampler.py
```

For the archived validation we checked 4 mode counts and 4 selected timesteps with 256 sampled initial draws each: 16 comparisons, **no class mismatches**, maximum action-coordinate discrepancy below `5e-14`.

## Key definitions and limitations

- `M` is the number of **mixture modes**, not the number of sensor modalities.
- Executed reward is **nearest-center target success**, not true latent generating-label correctness, and not robotic success.
- All tests use an exact score, symmetric geometry, and a fixed aligned intervention. The DDIM suffix preserves nearest-center class in this *particular* construction. There is no learned denoiser or policy.
- `rho` is the proportion of total clean covariance from mode centers in the active subspace; covariance is the identity. At fixed `rho`, clean pairwise center distance grows with `M`.
- Forward-law Bayes label accuracy is a *separability diagnostic*, **not** the Exp 14 DDPM stochastic-regeneration critical-window statistic.
- `M-1` dimensions are truly task-relevant for the regular simplex. The 32D control has 25 explicitly irrelevant dimensions; do not present it as evidence for 32-dimensional semantic decision complexity.
- Time-step rankings are descriptive, especially when gain differences are only a few hundredths of a percentage point. The 5-scramble SD values are not iid Monte Carlo confidence intervals. There was no multiple-hypothesis-corrected inference over all step and mixture choices.

## Files

- `data/multimodal_sweep.csv`: all per-step forward and DDIM gains, Bayes classification accuracy, schedule and budget variables.
- `data/multimodal_summary.csv`: selected steps and gain over initial intervention, one exploratory scramble.
- `data/multimodal_forward_replications.csv`: 5-scramble forward-vs-DDIM curves used in the main three-panel figure.
- `data/multimodal_replication.csv`: 5 independently scrambled holdout replications for 6 prespecified model configurations.
- `data/multimodal_ambient_control.json`: ambient dimension invariance check.
- `data/standardized_quantile_means.csv`: exact 1D conditional-mean minimum-control optima across 100 target fractions.
- `figures/multimodal_steering.png`: physical steering curves under fixed `rho` and matched clean distance.
- `figures/multimodal_forward_vs_ddim.png`: exact forward vs sampled DDIM target gain.
- `figures/multimodal_separability.png`: forward Bayes classification accuracy with sampled physical-optimum markers.
- `figures/multimodal_noise.png`: noise-kick comparisons.
- `figures/standardized_quantile_mean_optima.png`: standardized scalar quantile-conditioned mean-control best step versus fraction.

## What should be done locally next?

The current toy is cheap on CPU, including all exact Gaussian-mixture score evaluations. **Do not spend GPU time replicating these exact-score results.** If extending the science, prioritize:

1. **Moderate-scale learned-denoiser check:** Train a small MLP score on the same 2D 3-mode, 3D 4-mode, and 7D 8-mode standardized mixtures, then compare inferred/true score, switch gains and optimal step with matched perturbation budgets. CPU might work for the smallest model; use the local GPU if many seeds/ablations.
2. **Non-simplex or anisotropic geometry:** Compare unequal mode frequencies, mixed separations and more than one reward-relevant facet. This breaks the symmetry that keeps class identity fixed along DDIM. Start with CPU exact-score 2D/3D; evaluate how to define decision formation and commitment operationally.
3. **Robot relevance:** For a frozen 32D+ diffusion-policy action chunk, evaluate paired task-relevant boundary crossing with a small collection of control directions and consistent actuator bounds. Running actual checkpoints/simulation is best done locally with your GPU and project environment. Distinguish single-chunk switch metrics from complete rollout success.

Branch-and-select remains the next independent high-value toy, as discussed in the project research plan.
