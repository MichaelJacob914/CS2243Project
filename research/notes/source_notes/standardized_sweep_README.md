# Standardized Gaussian-mixture steering sweep

## Scope

We reran the existing CS2243 one-dimensional Gaussian-mixture toy under the **unit-variance constraint** `m²+τ²=1`. The clean distribution is `X=mB+τZ`, with `B` equally likely ±1 and `Z` standard normal; the forward observation is `Y_a=√a X+√(1-a)ε`. Therefore `Var(X)=Var(Y_a)=1` at every forward level.

The sweep uses **19 values of m²**, with `τ²=1-m²` (including the normalization of the original primary mixture `m²=.45/.7≈.642857`); the repository cosine alpha schedule; unclipped deterministic DDIM with **8 or 20 steps**; and fixed physical/input or noise-kick radii `0.02, 0.10, 0.30, 1.00`. This makes 304 per-configuration comparisons. Additional fixed-start convergence checks compare 8–96 steps for four mixtures. Formula and sampled-switch validations were done with the original repository sampler, not a newly fitted denoiser.

## Major result: exact forward law versus finite DDIM

For unit-variance mixtures, `v(a)=1-a*m²`, and the density at the sign boundary is

`p_a(0) = [2π(1-a*m²)]^{-1/2} exp{-a*m²/[2(1-a*m²)]}`.

Its derivative is

`∂_a log p_a(0) = -a*m⁴/[2(1-a*m²)²] ≤ 0`.

Thus **infinitesimal fixed physical displacement is maximally effective at the noisiest forward level** for any `m>0`. The `m=0` Gaussian null ties at all forward noise levels. Numerically, all tested finite physical radii ≤1 also preferred the noisiest forward level in this family. The latter is a sweep observation, not a general theorem for arbitrary finite radii.

Finite deterministic DDIM does *not* preserve these exact forward marginals. Its discrete prefix map can contract a standard Gaussian even when `m=0` and the true forward family is stationary. Intermediate physical-optimal steps therefore arise from a competition between **finite-DDIM prefix contraction** and **outward separation near the sign boundary**, not from a special semantic decision moment.

## Representative 20-step results (physical h=0.02)

| m² | τ² | Best k | Training t | alpha at k | Gain over k=0, percentage points |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 19 | 0 | 0.999369 | 0.047604 |
| 0.20 | 0.80 | 19 | 0 | 0.999369 | 0.036403 |
| 0.30 | 0.70 | 11 | 40 | 0.632516 | 0.018664 |
| 0.40 | 0.60 | 8 | 55 | 0.400989 | 0.014369 |
| 0.45 | 0.55 | 7 | 60 | 0.326115 | 0.013014 |
| 0.60 | 0.40 | 6 | 65 | 0.255457 | 0.010378 |
| 0.642857 | 0.357143 | 5 | 70 | 0.190727 | 0.009751 |
| 0.80 | 0.20 | 5 | 70 | 0.190727 | 0.008262 |
| 0.95 | 0.05 | 4 | 75 | 0.133495 | 0.007371 |

The standardized mixture with `m²=0.30` is *unimodal at every forward level*, yet has a finite-DDIM physical-control optimum at step 11. At `m²=.40`, the forward sign feature first reaches 50% Bayesian resolution at step 12, versus physical steering step 8. An empirical DDPM midpoint may differ from this exact forward sign-resolution crossing.

For **fixed noise-space kick** (radii 0.02, 0.10, 0.30, 1.0), **k=0** was optimal for all 19 mixtures on both DDIM grids. This depends on the repository's `k=0` kick convention and the later-step conversion `h_k = w√(1-alpha_k)`.

The exact local DDIM Jacobian criterion found the winning step in all 38 physical-control cases at radius 0.02 and likewise at radius 0.10. It can miss at larger radius: at `h=1` it missed 20/38 tested 8-/20-step combinations, showing why a finite reachable interval matters.

## Discretization control

`step_convergence_fixed_start.csv` holds the **first and last training levels fixed at t=95 and t=0**, varying only the number of DDIM updates. The best gain over step 0 with `h=.02` shrinks as the grid is refined:

| m² | K=8 | K=20 | K=48 | K=96 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.13709 pp | 0.04760 pp | 0.01899 pp | 0.00929 pp |
| 0.3 | 0.10475 pp | 0.01866 pp | 0.00481 pp | 0.00177 pp |
| 0.4 | 0.06898 pp | 0.01437 pp | 0.00376 pp | 0.00138 pp |
| 0.8 | 0.03868 pp | 0.00826 pp | 0.00209 pp | 0.00073 pp |

The coarse 8-step and ordinary 20-step schedules in the main sweep do **not** have identical first training timesteps: 8-step starts at `t=84`, 20-step at `t=95`. Use the fixed-start experiment for convergence claims. These results strongly suggest finite-step bias, but are not a formal convergence theorem.

## Action-difficulty and adaptivity checks

The prefix maps remain odd, strictly increasing, and sign-preserving in all tested cases. Therefore with one mixture, a fixed-sign positive intervention of a common fixed budget always rescues a nested interval of initial-noise magnitudes; noise-aware adaptive selection **cannot outperform the best fixed step in binary rescue probability**, by the same theorem as the original toy.

Optimal physical radii for different rescue quantiles *do* favor different steps when component separation is sufficiently strong. Adaptive individualized minimum-control cost falls relative to the best fixed step by `0%` for `m²=0` or `0.2`, `~3.35%` for `m²=0.6`, `~6.82%` for `m²=0.8`, and `~12.85%` for `m²=0.95` (20-step grid). The analogous noise-space cost has no improvement in these cases. These are deterministic quadratures of the monotone prefix maps, not trained selector results.

## Files

- `standardized_summary.png`: focused 20-step optimal-time and effect-size comparison
- `optimal_steps.png`, `advantage_over_early.png`, `steering_curves.png`: full budget/m² sweeps
- `formation_adaptive.png`: exact forward sign resolution vs steering time, and individualized-control savings
- `boundary_density.png`, `local_predictor_regret.png`: local density/Jacobian checks
- `step_convergence_fixed_start.png`: controlled discretization result
- `summary.csv`, `curves.csv`, `levels.csv`: 304 configuration-level results, per-step curves, and schedule/density values
- `formation_standardized.csv`, `quantile_standardized.csv`, `adaptive_standardized.csv`: feature resolution, rescue quantiles, and control-cost oracles
- `step_convergence_fixed_start.csv`: selected models on fixed-start schedules with 8–96 steps
- `run_sweep.py`, `add_diagnostics.py`, `step_convergence_fixed_start.py`, `make_summary.py`: reproducible analysis; these import the original toy's `src/law.py`, `src/kernel.py`, and `src/timing_predictors.py`.

Run from the CS2243Project root with your repository paths available on `PYTHONPATH` (repo root, `scripts/exp14`, `research/toy_experiments/mixture/src`). The archived experiments contain the **unclipped toy analysis only**; do not treat these as trained robot-policy results. Neither task-conditioned adaptation, branch-and-select, nor learned-policy quality were re-evaluated here.
