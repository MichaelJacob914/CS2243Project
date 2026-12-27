# exp32 shell settings (sourced). Image models + reward models from scratch caches; extra packages (open_clip,
# lpips, image-reward, ftfy, fairscale, pyarrow) live in PYLIB, installed with --no-deps so the shared venv is untouched.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
mkdir -p logs/slurm
SCRATCH=/n/netscratch/qianqian_lab/Lab/mgjacob
E32=$SCRATCH/exp32_image_bench
export HF_HOME=$E32/cache/hf TORCH_HOME=$SCRATCH/exp30_image_steering/cache/torch PYTHONUNBUFFERED=1
export PYTHONPATH=$E32/pylib:$E32/src/guided-diffusion${PYTHONPATH:+:$PYTHONPATH}
PY=$SCRATCH/dsrl-robot/venv/bin/python
echo "host $(hostname) job ${SLURM_JOB_ID:-none} gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
