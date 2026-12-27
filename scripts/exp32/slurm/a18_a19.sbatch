#!/bin/bash
# A18 + A19: the two image results that rest on one model (SD3.5), each repeated on a second model. 2 GPUs.
#   GPU 0, A18 noise schedule on a DDPM model: ADM (class-cond., pixel) / sr4, K = 20, EDM/Karras rho = 7 spacing
#          (--spacing karras) instead of the 'leading' spacing of the released cell (runs/adm_inverse). n = 200.
#          A tiny gate first: models.karras_timesteps must reproduce the list computed independently (stdlib) when
#          the prediction was written.
#   GPU 1, A19 conditioning strength on a second model: DiT-XL/2 / PickScore, K = 20, CFG 1.0 and 4.0 against the
#          released 2.0 (runs/dit_t2i). n = 200 each.
# Everything else = the A10 / A16 reduced grid (best-of-8 at every k, lam 0.15, no windows, no noise optimization).
# Resume-safe: run_bench skips items already in results_shard0.csv.
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
EXPECT="999,971,940,908,872,833,790,743,689,627,556,472,373,265,164,88,41,16,4,0"
$PY -c "
from diffusers import DDIMScheduler
from models import karras_timesteps
s = DDIMScheduler(num_train_timesteps=1000, beta_schedule='linear', beta_start=1e-4, beta_end=0.02)
got = ','.join(map(str, karras_timesteps(s.alphas_cumprod, 20)))
print('karras timesteps', got)
assert got == '$EXPECT', 'karras spacing differs from the pre-registered list'
" || { echo "A18 gate FAILED"; exit 1; }
mkdir -p ../../logs/exp32
( n=a18_adm_sr4_karras
  CUDA_VISIBLE_DEVICES=0 $PY run_bench.py --model adm --suite inverse --tasks sr4 --K 20 --spacing karras \
    --n_items 200 --lam_rels 0.15 --no_windows --no_nopt --out "$E32/a18/$n" >> ../../logs/exp32/$n.log 2>&1
  rc=$?; tail -2 ../../logs/exp32/$n.log; exit $rc ) &
p0=$!
( rc=0
  for c in 1.0 4.0; do
    n=a19_dit_pickscore_cfg$c
    CUDA_VISIBLE_DEVICES=1 $PY run_bench.py --model dit --suite t2i --tasks pickscore --K 20 --cfg $c \
      --n_items 200 --lam_rels 0.15 --no_windows --no_nopt --out "$E32/a19/$n" >> ../../logs/exp32/$n.log 2>&1 || rc=1
    tail -2 ../../logs/exp32/$n.log
  done; exit $rc ) &
p1=$!
fail=0; wait $p0 || fail=1; wait $p1 || fail=1
exit $fail
