# exp15: critical windows as a recipe for choosing the steering step

Results and analysis: [`exp_15_window_rule_2026-11-24.md`](../../exp_15_window_rule_2026-11-24.md).
Run everything from the repository root. Cluster paths live in two places only, `paths.py` (Python) and
`slurm/env.sh` (shell); each is a default that an environment variable overrides (`EXP15_*`).

## Files

| File | What it does |
|---|---|
| `paths.py` | locations of DPPO checkpoints/datasets, the Diffusion Policy code and checkpoints, the π0.5 install; sets `sys.path` (repo, `scripts/exp14`, DPPO) |
| `tasks.py` | which frozen policies can be measured (robomimic, DPPO configs, the DPPO zoo, Diffusion Policy) and how each is loaded |
| `measure_windows.py` | the window measurement for one policy: open fraction O(k) per state and feature, policy and Gaussian null |
| `summarize_windows.py` | per-policy table: window midpoints (step and log-SNR), share of multimodal states, spread |
| `fast_windows.py` | cheap per-state window estimators (drift, branch-M, bisect-M, constant, ridge) scored against the full measurement |
| `dp_adapter.py` | Diffusion Policy (Chi et al.) checkpoints as DPPO models with deterministic DDIM-K |
| `dp_fetch.py` | downloads Diffusion Policy low-dim checkpoints and keeps only config + EMA weights |
| `dp_base_success.py` | base success of Diffusion Policy checkpoints in the RL env (hard-task screen) |
| `dp_sampler_check.py` | checks our DDIM wrapper against DP's own DDPM sampler (spread across noises) |
| `pi05_windows.py` | the window measurement for π0.5 on LIBERO (Charles's steered flow sampler); `--authority_only` saves samples for the spread |
| `pi05_summarize.py` | π0.5 per-task windows, the rule's step, spread λ1 and the exact Gaussian-null window |
| `download_dppo_assets.sh` | DPPO checkpoints and datasets for the extra tasks and the zoo (`zoo_urls.txt`) |
| `dppo_ft_denoising_offset.patch` | patch to official DPPO (irom-princeton/dppo @ cc7234a): fine-tune DDPM steps [offset, offset + ft_denoising_steps) |
| `slurm/*.sbatch` | one script per experiment (below) |

Training-side code (outside this folder): `adsrl/avoid_env.py` (D3IL Avoid as a chunked env),
`adsrl/dp_robomimic.py` (Diffusion Policy checkpoints as steerable base policies), `adsrl_pi0/env_multitask.py`
(one agent on several LIBERO tasks, `train_adsrl_pi0.py --task_ids`), `cfg/adsrl/{avoid_m1,dp_robomimic,transport_td20}.yaml`,
and `scripts/cem_noise.py --k / --dp_name`.

## Environments
- Torch scripts (windows, robomimic/Diffusion Policy DSRL, CEM, DPPO): a Python 3.9 venv with the repo's
  `requirements-lock.txt` plus scikit-learn and diptest (exp14), `av` and `diffusers==0.31.0` (Diffusion Policy
  imports), and the Diffusion Policy repo on disk (`EXP15_DP_CODE`). Avoid needs D3IL installed (`EXP15_PY_D3IL`).
- π0.5: `.venv-pi05` (`requirements-lock-pi05.txt`); LIBERO config at `$EXP15_PI05_ROOT/.libero`.
- DPPO runs: a checkout of irom-princeton/dppo at cc7234a with the patch applied (`EXP15_DPPO_REPO`):
  `git -C <dppo> apply $PWD/scripts/exp15/dppo_ft_denoising_offset.patch`.

## Reproducing each result (section numbers of the exp_15 log)
Submit from the repo root (`mkdir -p logs/slurm` first); add your partition/account. Simulator jobs: exclude MIG
nodes (LIBERO/robosuite EGL rendering fails there).

| Result | Command |
|---|---|
| windows, robomimic (§1) | `sbatch --export=ALL,SET=main,CONFIGS="lift 8;can 8;square 8;transport 20;lift 20;can 20;square 20" scripts/exp15/slurm/windows.sbatch` |
| windows, DPPO-config tasks | `sbatch --export=ALL,SET=extra,CONFIGS="avoid_m1 8;avoid_m1 20;kitchen_complete 20;one_leg 20;hopper 20" scripts/exp15/slurm/windows.sbatch` (any of `tasks.DPPO_CFG`) |
| windows, DPPO zoo | `sbatch --export=ALL,SET=zoo,CONFIGS=zoo scripts/exp15/slurm/windows.sbatch` |
| hard-task screen + DP windows (§1) | `sbatch scripts/exp15/slurm/dp_screen.sbatch` |
| fast estimators (§7) | `sbatch scripts/exp15/slurm/fast_windows.sbatch` |
| DSRL on Avoid (§1, §2) | `sbatch --cpus-per-task=16 scripts/exp15/slurm/dsrl_avoid.sbatch` |
| DSRL on DP / DPPO-transport policies (§1, §6) | `sbatch --export=ALL,POLICY=dp:tool_hang_ph_transformer,ARM=k2 scripts/exp15/slurm/dsrl_arm.sbatch` (ARM k0 / k2 / adaptive; `POLICY=td20`, ARM k0 / k8 / adaptive) |
| CEM k-sweep (§1) | `sbatch --export=ALL,DP=tool_hang_ph_transformer scripts/exp15/slurm/cem_k_sweep.sbatch` |
| DPPO block test (§6) | `sbatch --export=ALL,TASK=transport,TDF=10,OFF=0 scripts/exp15/slurm/dppo_block.sbatch` (OFF 0 / 5 / 10; TDF=20 = all steps) |
| IDQL / DQL (§6) | `sbatch --export=ALL,METHODS="idql dql",ITR=200 scripts/exp15/slurm/dppo_methods.sbatch` |
| π0.5 windows + spread (§3) | `sbatch --export=ALL,ARGS="--suite libero_90 --tasks 14 28 77 --out <dir>" scripts/exp15/slurm/pi05_windows.sbatch`, again with `--authority_only`; then `python scripts/exp15/pi05_summarize.py <dir>` |
| π0.5 DSRL by step (§4) | `sbatch --cpus-per-task=16 --export=ALL,TASKS=14,K=6 scripts/exp15/slurm/pi05_train.sbatch` |
| π0.5 multi-task (§5) | `sbatch --cpus-per-task=16 --export=ALL,TASKS="14 28 77",K=0,STEPS=1200000,EVERY=150000,MAXW=11 scripts/exp15/slurm/pi05_train.sbatch` (K=ad: adaptive) |

All jobs are resumable after preemption except DPPO (no resume in DPPO: use a non-preemptible partition).
Diffusion Policy checkpoints: `python scripts/exp15/dp_fetch.py`; DPPO assets: `bash scripts/exp15/download_dppo_assets.sh`.

## Verification (2026-11-29)
The consolidated scripts were rerun against the original study outputs: `measure_windows.py` reproduces the stored
states exactly and the open fractions to within 1e-5 (can K8, Avoid m1 K8) and 9e-3 (Diffusion Policy tool_hang K8,
different GPU); `summarize_windows.py` reproduces the robomimic summary byte for byte; `pi05_summarize.py` reproduces
the π0.5 window and Gaussian-null numbers; `slurm/pi05_train.sbatch` ran a short adaptive multi-task job end to end.
