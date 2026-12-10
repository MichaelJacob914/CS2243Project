#!/bin/bash
#SBATCH --job-name=s5_check
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# Stage 5 gate, run once before the multi-task sweep (scripts/chain/s5_loto.sh waits for it to succeed):
#   1. the pi0.5 / agent / rollout tests in the new environment (steering maths against the real checkpoint),
#   2. a short multi-task run (train on LIBERO-90 tasks 14 and 28, hold out 77; step 3) that is killed right after
#      its first checkpoint and rerun with the same command, which must resume and finish.
# Ends with S5_CHECK_OK.   sbatch scripts/chain/s5_check.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env_pi05.sh
echo "git: $(git rev-parse HEAD) host: $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=logs/chain/s5_check_${SLURM_JOB_ID}; mkdir -p "$OUT"

# S5_SKIP_TESTS=1 skips part 1 (only for an early look on an A100: test_ckpt_k0_matches_policy_infer needs an H200/H100,
# see exp_11_pi05_port_2026-11-09.md; such a run ends with S5_SMOKE_ONLY_OK, never S5_CHECK_OK).
if [ "${S5_SKIP_TESTS:-0}" != 1 ]; then
# test_ckpt_k0_matches_policy_infer asks for a 1e-5 match with openpi's own sampler. It holds on H200 (Charles's job
# 59218135) and not on A100 (0.007 env units, the usual batch-size effect of bfloat16; job 65455139), so it runs on
# H200 only. The gate runs on H200 or A100 (--constraint), where the outcome of every other test is known.
DESEL=()
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
  *H200*) ;;
  *) DESEL=(--deselect tests/test_pi05_sampler.py::test_ckpt_k0_matches_policy_infer)
     echo "not an H200: leaving out test_ckpt_k0_matches_policy_infer (see the comment in this script)" ;;
esac
python -m pytest -q -p no:cacheprovider tests/test_pi0_multitask.py tests/test_pi0_exp9.py tests/test_pi0_train_fixes.py \
    tests/test_pi0_buffer.py tests/test_pi0_agent.py tests/test_pi05_sampler.py ${DESEL[@]+"${DESEL[@]}"} 2>&1 | tee "$OUT/pytest.log" | tail -40
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "S5_FAIL tests"; exit 1; }
fi

ROOT_DIR=$RUNS_ROOT/pi05/s5_smoke; NAME=smoke_mt14-28_ho77_k3_${SLURM_JOB_ID}; D=$ROOT_DIR/$NAME
mkdir -p "$ROOT_DIR"
MEMLOG=$OUT/mem.csv; echo "t,rss_gb_total,gpu_mem_mib" > "$MEMLOG"
( while true; do
    rss=$(ps -u "$USER" -o rss= --no-headers | awk '{s+=$1} END {printf "%.2f", s/1048576}')
    g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | head -1)
    echo "$(date +%s),$rss,$g" >> "$MEMLOG"; sleep 15; done ) &
SAMPLER=$!
CMD=(python train_adsrl_pi0.py --model pi05 --suite libero_90 --task_ids 14 28 --heldout_task_ids 77 --query_freq 10
    --steer.mode fixed --steer.k 3 --steer.xt_layout full --steer.w_layout lowfreq --steer.n_modes 3
    --steer.obs_extra abase --action_magnitude 2.5 --seed 0 --total_env_steps 8000 --n_envs 4 --envs_per_heldout 2
    --eval_every 4000 --eval_det 1 --eval_stoch 0 --logdir_root "$ROOT_DIR" --name "$NAME" --use_wandb 0)
LOG1=$OUT/smoke_run1.log; LOG2=$OUT/smoke_run2.log
setsid "${CMD[@]}" > "$LOG1" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  if grep -q "^checkpoint at" "$LOG1"; then echo "first checkpoint seen: killing run 1"; kill -9 -- -$PID; break; fi
  sleep 5
done
sleep 10; pkill -9 -f "train_adsrl_pi0.py.*$NAME" || true; sleep 5
echo "===== run 1 (tail)"; tail -n 25 "$LOG1" | cut -c1-400
"${CMD[@]}" > "$LOG2" 2>&1; rc=$?
kill $SAMPLER 2>/dev/null
echo "===== run 2 (tail), exit $rc"; tail -n 30 "$LOG2" | cut -c1-400
echo "===== eval_summary.csv"; cat "$D/eval_summary.csv"
echo "===== eval_tasks.csv"; cat "$D/eval_tasks.csv"
echo "===== train_log.csv"; cat "$D/train_log.csv"
awk -F, 'NR>1 {if ($2>r) r=$2; if ($3>g) g=$3} END {print "peak total RSS GB", r, "peak GPU MiB", g}' "$MEMLOG"
[ $rc -eq 0 ] || { echo "S5_FAIL smoke run 2 exit $rc"; exit 1; }
grep -q "^resumed at" "$LOG2" || { echo "S5_FAIL run 2 did not resume"; exit 1; }
[ -f "$D/DONE" ] || { echo "S5_FAIL no DONE file"; exit 1; }
python - "$D/eval_tasks.csv" <<'PY' || { echo "S5_FAIL eval_tasks.csv"; exit 1; }
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
evals = sorted({int(r["env_steps"]) for r in rows})
assert len(evals) == 2, evals
for s in evals:
    got = {int(r["task_id"]): r for r in rows if int(r["env_steps"]) == s}
    assert set(got) == {14, 28, 77}, got.keys()
    assert [int(got[t]["heldout"]) for t in (14, 28, 77)] == [0, 0, 1]
    assert all(int(r["n_episodes"]) == 50 and r["mode"] == "det" for r in got.values())
print("eval_tasks.csv: 2 evals x 3 tasks x 50 episodes, held-out flag correct")
PY
[ "${S5_SKIP_TESTS:-0}" = 1 ] && { echo S5_SMOKE_ONLY_OK; exit 0; }
echo S5_CHECK_OK
