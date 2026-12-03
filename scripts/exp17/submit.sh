#!/bin/bash
# exp17 submitter: LIBERO-PRO windows, screen and packed DSRL runs (exp_17_libero_pro_2026-12-01.md), in priority
# order through submit_guard.py on kempner_requeue; when the job cap is full it waits 10 min and retries. A pack whose
# job name is already queued is skipped. Usage: bash scripts/exp17/submit.sh [job-name ...] (default: all; with names,
# only those are submitted).
R=/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
EX=holygpu7c2313,holygpu8a19102,holygpu8a19505,holygpu8a19506,holygpu8a19601,holygpu8a19602,holygpu8a19603,holygpu8a19604,holygpu8a19605,holygpu8a19606
X3=libero_object_temp_x0.3
GUARD=/n/home12/mgjacob/scheduler-coordination-20261027/submit_guard.py
ONLY="$*"

submit() {  # name script time cpus mem justify exports
  local N=$1 S=$2 T=$3 C=$4 M=$5 J=$6 E=$7
  if [ -n "$ONLY" ] && ! [[ " $ONLY " == *" $N "* ]]; then return; fi
  if squeue -u mgjacob -h -n $N | grep -q .; then echo "queued $N"; return; fi
  while true; do
    out=$(cd /n/home12/mgjacob/scheduler-coordination-20261027 && python3 $GUARD --owner claude --partition kempner_requeue \
      --name $N --script $S --justify "$J" --options-json "[\"--gres=gpu:4\",\"--cpus-per-task=$C\",\"--mem=$M\",\"--time=$T\",\"--exclude=$EX\",\"--account=kempner_qianqian_lab\",\"--chdir=$R\",\"--export=ALL,$E\"]" 2>&1)
    if echo "$out" | grep -q '"job"'; then echo "$(date +%m-%d_%H:%M) submitted $N $(echo "$out" | tail -1)"; return; fi
    echo "$(date +%m-%d_%H:%M) waiting ($N): $(echo "$out" | tail -1 | cut -c1-120)"; sleep 600
  done
}
pack() {  # name time "SUITE|TASKS|K|SEED;..." [extra exports] [MAXW] [job mem]
  submit $1 $R/scripts/exp17/slurm/pack_train.sbatch $2 32 ${6:-192G} \
    "exp17 LIBERO-PRO: 4 DSRL runs packed on 4 GPUs (8 CPUs/48 GB each, measured ~1.5 cores/27 GB); requeue-safe (checkpoint every eval)" \
    "RUNS=$3,MAXW=${5:-5.6}${4:+,$4}"
}

# windows on all 10 x0.3 tasks (~30 min per task), screen of the other shift levels
submit e17-win-x03 $R/scripts/exp17/slurm/windows_pro.sbatch 03:00:00 8 192G \
  "exp17 pi0.5 windows on LIBERO-PRO object x0.3, 4 task sets on 4 GPUs (~30 min/task measured)" \
  "SUITE=$X3,TASK_SETS=0 1 2;3 4 5;6 7;8 9"
# P1 seed 0: tasks 0 1 2 5 6 9 x k 0 3 6 9 (24 runs, 6 packs)
P1=""
for T in 0 1 2 5 6 9; do for K in 0 3 6 9; do P1="$P1 $T:$K"; done; done
set -- $P1; i=0
while [ $# -gt 0 ]; do
  runs=""; for j in 1 2 3 4; do IFS=: read T K <<< "$1"; runs="$runs${runs:+;}$X3|$T|$K|0"; shift; done
  pack e17-p1-s0-$i 06:00:00 "$runs"; i=$((i+1))
done
# P2 multi-task {0 1 2 5 6 9}, k0 / k6, seeds 0 1: 1.2M env steps (~12 h), eval every 150k
pack e17-p2-mt6 14:00:00 "$X3|0 1 2 5 6 9|0|0;$X3|0 1 2 5 6 9|6|0;$X3|0 1 2 5 6 9|0|1;$X3|0 1 2 5 6 9|6|1" \
  "STEPS=1200000,EVERY=150000,RUN_MEM=120G" 13.4 480G  # 6 simulators per worker (OOM at 48G)
# P1 seeds 1 2 for k0 / k6 (24 runs), then k3 / k9 (24 runs)
for KS in "0 6" "3 9"; do
  L=""; for S in 1 2; do for T in 0 1 2 5 6 9; do for K in $KS; do L="$L $T:$K:$S"; done; done; done
  set -- $L; i=0
  while [ $# -gt 0 ]; do
    runs=""; for j in 1 2 3 4; do IFS=: read T K S <<< "$1"; runs="$runs${runs:+;}$X3|$T|$K|$S"; shift; done
    pack e17-p1-k${KS// /}-$i 06:00:00 "$runs"; i=$((i+1))
  done
done
# window-step arms not in the k grid (measured 2026-12-01, floor(action midpoint) - 1): tasks 0/5/9 -> k5, 2 -> k7
for S in 0 1 2; do
  pack e17-p1-kw-s$S 06:00:00 "$X3|0|5|$S;$X3|5|5|$S;$X3|9|5|$S;$X3|2|7|$S"
done
echo ALL_SUBMITTED
