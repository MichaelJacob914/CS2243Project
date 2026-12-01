#!/bin/bash
#SBATCH --job-name=s2_prep
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Stage 2 preparation (obstacle avoidance): env tests, base-policy calibration of M1/M2/M3 (which gap, how centred,
# what gate tolerance gives ~30% base success), and two short training runs that exercise the whole pipeline and
# measure its speed. Submit from the project root: sbatch scripts/chain/s2_prep.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
TAG=s2prep_${SLURM_JOB_ID}; SCR=$RUNS_ROOT/chain/$TAG; OUT=logs/chain/$TAG; mkdir -p "$SCR" "$OUT"
RES=results/chain/s2_avoid/calib; mkdir -p $RES
echo "git: $(git rev-parse HEAD) host: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== [1/3] pytest (avoid env) =="
python -m pytest tests/test_avoid_env.py -q -x -p no:cacheprovider -W ignore 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "GATE_FAIL pytest"; exit 1; }

echo "== [2/3] calibration =="
t0=$(date +%s); PIDS=()
for m in m1 m2 m3; do
  OMP_NUM_THREADS=2 python scripts/chain/avoid_calibrate.py --set $m --n_episodes 300 --device cpu --out_dir $RES > "$OUT/calib_$m.log" 2>&1 & PIDS+=($!)
done

echo "== [3/3] training smoke (runs next to the calibration) =="
SM="wandb.mode=offline log_dir=$SCR train.total_timesteps=16000 eval_interval=250 num_evals=40 env.n_eval_envs=10 +stochastic_eval=false +log_train_stdout=true"
python train_adsrl.py --config-name=avoid_m1 steer.mode=fixed steer.k=0 env.task=route5 seed=1 name=smoke_k0_route $SM > "$OUT/smoke_k0_route.log" 2>&1 & S1=$!
python train_adsrl.py --config-name=avoid_m1 steer.mode=fixed steer.k=8 env.task=gate   seed=1 name=smoke_k8_gate  $SM > "$OUT/smoke_k8_gate.log"  2>&1 & S2=$!
rc=0
for p in "${PIDS[@]}"; do wait $p || rc=1; done
grep -h AVOID_CALIB "$OUT"/calib_*.log | cut -c1-1500
[ $rc -eq 0 ] || { echo "GATE_FAIL calibration crashed"; tail -20 "$OUT"/calib_*.log; exit 1; }
for s in $S1 $S2; do wait $s || rc=1; done
grep -h -E "^\[eval|^\[init|^\[train\]" "$OUT"/smoke_*.log | tail -24 | cut -c1-200
[ $rc -eq 0 ] || { echo "GATE_FAIL training smoke crashed"; tail -30 "$OUT"/smoke_*.log; exit 1; }
echo "STAGE2_PREP_OK in $(( $(date +%s) - t0 ))s"
