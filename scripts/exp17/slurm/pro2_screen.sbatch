#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs/slurm/%x_%j.out
# exp17: plain pi0.5 base success on LIBERO-Pro2.0 instances, scored by the benchmark's own local server/scheduler.
# One job = one local server (simulator sessions in its own env) + RUNNERS pi0.5 adapter processes on this GPU.
# Env: SPLIT (train|test), GROUP (base|static|dynamic|all), SEEDS (e.g. "142 143 144 145 146"), RUNNERS (4),
#      QF (pi0.5 actions executed per query, 10 = our DSRL recipe), OUT (results dir), EXTRA_PLAN (e.g. "--suite libero_goal").
# Resume: rerun with RUN_ID=<run id> to claim only the unfinished episodes of that run.
source scripts/exp15/slurm/env.sh
BUNDLE=$PI05/libero-pro2-install/LIBERO-Pro-evaluation
SIMPY=$PI05/envs/libero-pro2/bin/python
PORT=$((20000 + ${SLURM_JOB_ID:-1} % 20000))
sed -i "s|^LIBERO_REMOTE_PORT=.*|LIBERO_REMOTE_PORT=$PORT|" $BUNDLE/server.env
sed -i "s|^LIBERO_REMOTE_URL=.*|LIBERO_REMOTE_URL=http://127.0.0.1:$PORT|" $BUNDLE/client.env
(cd $BUNDLE && bash stop.sh >/dev/null 2>&1; bash start.sh) || exit 1
for i in $(seq 1 60); do (cd $BUNDLE && bash healthcheck.sh >/dev/null 2>&1) && break; sleep 5; done
(cd $BUNDLE && bash healthcheck.sh) || { tail -40 $BUNDLE/logs/server.log; exit 1; }
set -a; source $BUNDLE/client.env; set +a
PY=$PI05/.venv-pi05/bin/python
export OPENPI_DATA_HOME=$PI05/openpi_cache XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 PYTHONPATH=$ROOT/scripts/exp17:$ROOT
OUT=${OUT:-$PI05/exp17/screen_${SPLIT}_${GROUP}}; mkdir -p $OUT
if [ -z "${RUN_ID:-}" ]; then
  $PY $BUNDLE/service-source/scripts/run_grouped_eval.py --base-url "$LIBERO_REMOTE_URL" submit --split $SPLIT --group $GROUP \
     --seeds $SEEDS --init-state-ids 0 --control-mode relative --output-dir $OUT $EXTRA_PLAN || exit 1
  RUN_ID=$($PY -c "import json;print(json.load(open('$OUT/submission.json'))['run_id'])")
fi
echo "run_id $RUN_ID"; echo "{\"query_freq\": ${QF:-10}}" > $OUT/adapter_kwargs.json
for r in $(seq 1 ${RUNNERS:-4}); do
  $PY $BUNDLE/service-source/scripts/run_policy.py --base-url "$LIBERO_REMOTE_URL" --run-id $RUN_ID \
     --adapter-factory pi05_pro2_adapter:create_adapter --adapter-kwargs $OUT/adapter_kwargs.json \
     --runner-id ${SLURM_JOB_ID}-r$r --output-dir $OUT > $OUT/runner_$r.log 2>&1 &
done
wait
$PY $BUNDLE/service-source/scripts/run_grouped_eval.py --base-url "$LIBERO_REMOTE_URL" export --run-id $RUN_ID --output-dir $OUT
(cd $BUNDLE && bash stop.sh)
