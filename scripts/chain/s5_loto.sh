#!/bin/bash
# Stage 5: multi-task steering of pi0.5 on LIBERO-90 with held-out tasks (does steering at step 3 carry over to
# tasks the agent never trained on better than standard DSRL at step 0?).
#
# Eight tasks where plain pi0.5 succeeds 20-60% of the time (results/exp11/base_eval_libero90_*.csv):
#   12/13/14  put the black bowl at the back / at the front / the middle black bowl on the plate
#   77/79/82  pick up the book and place it in the back / left / left compartment of the caddy
#   28        close the top drawer of the cabinet        60  pick up the black bowl on the left, put it in the tray
# Four folds; each trains ONE agent on six tasks and holds out two, so every task is held out exactly once:
#   A holds out 12 77 | B holds out 13 79 | C holds out 14 82 | D holds out 28 60
# (A-C: each held-out task has two relatives in training; D: none.) The agent gets no task label: it sees the
# camera image, the robot state and pi0.5's own plan for the chunk (exp12 recipe, query_freq 10).
# Arms: k0 (standard DSRL) and k3 (steer at flow step 3 of 10). Runs = 4 folds x 2 arms x SEEDS.
# Each run: 1.5M env steps over 12 training envs (2 per task) + 2 eval-only envs per held-out task; deterministic
# eval of all 8 tasks (50 init states each) at the start and every 150k steps -> eval_tasks.csv.
#
#   bash scripts/chain/s5_loto.sh                      # write the sbatch files only
#   bash scripts/chain/s5_loto.sh --submit [jobid]     # submit; with a job id, wait for that job to succeed
#   SEEDS="1 2" bash scripts/chain/s5_loto.sh --submit # more seeds later
# A run that reaches its wall limit checkpoints and exits; the "b" job submitted behind it continues it (and exits
# at once when the run is already finished). Resubmitting a file by hand does the same.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/chain/env_pi05.sh none
SEEDS=(${SEEDS:-0})
STEPS=${S5_STEPS:-1500000}; EVAL_EVERY=${S5_EVAL_EVERY:-150000}
LOGDIR_ROOT=$RUNS_ROOT/pi05/s5_loto
OUTDIR=scripts/chain/generated/s5_loto
RECIPE="--steer.xt_layout full --steer.w_layout lowfreq --steer.n_modes 3 --steer.obs_extra abase --action_magnitude 2.5"
declare -A HELD=([A]="12 77" [B]="13 79" [C]="14 82" [D]="28 60")
ALL="12 13 14 28 60 77 79 82"
mkdir -p "$OUTDIR" logs/slurm "$LOGDIR_ROOT" results/chain/s5_loto
files=()
for fold in A B C D; do
  held=${HELD[$fold]}
  train=$(for t in $ALL; do [[ " $held " == *" $t "* ]] || printf '%s ' "$t"; done)
  for k in 0 3; do
    for s in "${SEEDS[@]}"; do
      name=loto_${fold}_k${k}_s${s}
      f=$OUTDIR/run_${name}.sbatch
      cat > "$f" <<EOS
#!/bin/bash
#SBATCH --job-name=s5_${fold}k${k}s${s}
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=112G
#SBATCH --time=20:00:00
#SBATCH --requeue
# fold $fold: train on $train| held out: $held | steer at step $k | seed $s   (written by scripts/chain/s5_loto.sh)
cd "\$SLURM_SUBMIT_DIR"; source scripts/chain/env_pi05.sh
[ -f "$LOGDIR_ROOT/$name/DONE" ] && { echo "$name already finished"; exit 0; }
echo "git: \$(git rev-parse HEAD) host: \$(hostname) job \$SLURM_JOB_ID restart \${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train_adsrl_pi0.py --model pi05 --suite libero_90 --task_ids $train--heldout_task_ids $held \\
    --query_freq 10 --steer.mode fixed --steer.k $k $RECIPE --seed $s \\
    --total_env_steps $STEPS --n_envs 12 --envs_per_heldout 2 \\
    --eval_every $EVAL_EVERY --eval_det 1 --eval_stoch 0 --eval_at_start 1 \\
    --max_wall_hours 19.3 --logdir_root $LOGDIR_ROOT --name $name --use_wandb 0
rc=\$?
mkdir -p results/chain/s5_loto/runs
cp "$LOGDIR_ROOT/$name/eval_tasks.csv" results/chain/s5_loto/runs/$name.csv 2>/dev/null
exit \$rc
EOS
      files+=("$f")
    done
  done
done
echo "wrote ${#files[@]} sbatch files to $OUTDIR"
if [[ "${1:-}" == "--submit" ]]; then
  dep=${2:+--dependency=afterok:$2}
  ids=()
  for f in "${files[@]}"; do
    a=$(sbatch --parsable $dep "$f")
    b=$(sbatch --parsable --dependency=afterany:$a "$f")
    echo "$(basename "$f" .sbatch) $a $b" | tee -a "$OUTDIR/submitted.txt"
    ids+=("$b")
  done
  all=$(IFS=:; echo "${ids[*]}")
  sid=$(sbatch --parsable --dependency=afterany:$all --job-name=s5_summary --account=hankyang_lab \
    --partition=shared,sapphire -c 2 --mem=4G -t 00:15:00 --output=logs/slurm/%x_%j.out \
    --wrap "cd $PWD && source scripts/chain/env.sh && env -u MUJOCO_GL -u PYOPENGL_PLATFORM python scripts/chain/summarize_loto.py")
  echo "summary $sid" | tee -a "$OUTDIR/submitted.txt"
fi
