# exp15 shell settings, sourced by every script in this folder. Submit from the repository root (ROOT = submit dir),
# or pass --chdir=<repo> / EXP15_ROOT=<repo>.
# Each path is a default that the same-named environment variable overrides (see also scripts/exp15/paths.py).
ROOT=${EXP15_ROOT:-$PWD}  # sbatch starts in the submit dir (or --chdir)
cd "$ROOT"
mkdir -p logs/slurm
SCRATCH=${EXP15_SCRATCH:-/n/netscratch/qianqian_lab/Lab/mgjacob}
PY=${EXP15_PY:-$SCRATCH/dsrl-robot/venv/bin/python}           # torch venv: robomimic, DPPO, Diffusion Policy
PY_D3IL=${EXP15_PY_D3IL:-/n/home12/mgjacob/venvs/venv-d3il/bin/python}  # torch venv + D3IL (Avoid)
PI05=${EXP15_PI05_ROOT:-$SCRATCH/pi05}                          # pi0.5 venv (.venv-pi05), openpi cache, LIBERO config
export EXP15_DPPO_LOG=${EXP15_DPPO_LOG:-$SCRATCH/dsrl-robot/log}  # DPPO checkpoints + datasets
export DPPO_LOG_DIR=$EXP15_DPPO_LOG DPPO_DATA_DIR=$EXP15_DPPO_LOG MUJOCO_GL=egl PYTHONUNBUFFERED=1
WINDOWS_OUT=${EXP15_WINDOWS_OUT:-$SCRATCH/exp15/windows}         # measure_windows.py result dirs
RUNS_OUT=${EXP15_RUNS_OUT:-$SCRATCH/dsrl-robot/adsrl_runs_window}  # robomimic / Avoid DSRL runs and CEM
DPPO_REPO=${EXP15_DPPO_REPO:-/n/home12/mgjacob/steering-timing-poc-20261021/third_party/dppo_offset}  # dppo@cc7234a + patch
DPPO_OUT=${EXP15_DPPO_OUT:-$SCRATCH/dsrl-robot/dppo_runs}
echo "host $(hostname) job ${SLURM_JOB_ID:-none} root $ROOT"
