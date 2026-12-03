# Experiment: steering-step and multi-task steering on LIBERO-PRO (main benchmark from 2026-12-01)

## Goal
User 2026-12-01: switch the paper's main experiments to LIBERO-PRO (Zhou et al. 2025, arXiv 2510.03827, github
RLinf/LIBERO-PRO @ 0bcf736) and dedicate our GPUs to it. Same questions as the LIBERO-90 study (exp16 + paper E1):
does steering pi0.5 at the critical-window step train faster / more reliably than k = 0 on hard tasks, and does it
reduce interference when one agent steers several similar tasks? LIBERO-90 results stay as a second benchmark.

## Why LIBERO-PRO (base screen, pi0.5, qf10; $PI05/exp17/screen_merged.csv)
- Unperturbed libero_10 / goal / object through the same code: ~0.85-1.0 on every task (pipeline validated).
- `_swap` suites are bimodal: 6 of 30 tasks in 5-80 % (L10 1 .24, 5 .64; goal 1 .80, 8 .56; object 0 .54, 6 .54).
- Graded object position shifts (`libero_object_temp_{x,y}{0.1..0.5}`, 20 eps per task) are a difficulty dial on
  ten tasks that share one template ("pick up X and place it in the basket") in the same kind of scene:

  | object task | x0.1 | x0.3 | x0.5 | y0.1 | y0.3 |
  |---|---|---|---|---|---|
  | 0 | 1.0 | .40 | 0 | 1.0 | .75 |
  | 1 | 1.0 | .40 | .05 | 1.0 | .35 |
  | 2 | .90 | .05 | 0 | .90 | 0 |
  | 3 | .95 | .85 | 0 | 1.0 | 0 |
  | 4 | .55 | 0 | 0 | 1.0 | 0 |
  | 5 | 1.0 | .55 | 0 | 1.0 | 1.0 |
  | 6 | 1.0 | .60 | 0 | 1.0 | .50 |
  | 7 | .95 | 0 | 0 | 1.0 | 0 |
  | 8 | 1.0 | .80 | 0 | 1.0 | .15 |
  | 9 | 1.0 | .35 | 0 | .90 | 0 |

## Setup
- Base policy + recipe: pi0.5 (openpi pi05_libero) + DSRL, Charles's exp12 recipe unchanged (low-frequency noise,
  3 DCT modes, a_base obs, b 2.5, qf 10, 12 envs), 400k env steps per single task, evals every 50k (stoch 50 eps +
  det one episode per init state).
- Main suite: `libero_object_temp_x0.3`.
- Code: adsrl_pi0/env_pro.py (`make_vec_env`, `load_pro_task`; LIBERO-PRO suites load from LIBERO-PRO's own
  `liberopro` package), adsrl_pi0/env_multitask.py (same loader, so multi-task works on PRO suites),
  scripts/exp17/slurm/pack_train.sbatch (4 runs per 4-GPU job), scripts/exp17/slurm/windows_pro.sbatch.

### Arms
- W: critical windows (pi05_windows.py, exp15 settings) on all 10 x0.3 tasks; window step = floor(midpoint) - 1.
- P1 single task: x0.3 tasks with base 0.05-0.60: 0, 1, 2, 5, 6, 9; k in {0, 3, 6, 9}; seed 0 first, then seeds 1, 2.
- P2 multi-task (similar family): one agent on tasks {0, 1, 2, 5, 6, 9}, k0 vs k6, seeds 0 and 1.
- Screen x0.2 / x0.4 / y0.2 / y0.4 (and finish y0.5) for the difficulty-dial analysis.

### Unstated choices (PENDING user review; launched under "dedicate our GPU to LIBERO-PRO")
- Main suite x0.3 (most mid-range tasks); task selection rule base 0.05-0.60 (0.80/0.85 tasks 3, 8 too easy; 0.0 tasks
  4, 7 give DSRL no successes).
- k grid {0, 3, 6, 9} as in paper E1, before the windows are measured (pi0.5 windows equal the Gaussian null on LIBERO,
  window step ~5-7); if a measured window step is not in the grid, it is added as an arm.
- Multi-task budget 200k env steps per task (1.2M total for 6 tasks), half the single-task budget, to keep one run
  ~12 h; compared with single-task runs at equal per-task env steps.
- 8 CPUs / 48 GB per run (measured E1: ~27 GB RSS, ~1.5 cores average), instead of E1's 16 CPUs / 96 GB.

## Progress Log
- [2026-12-01] Trainer smoke on PRO (libero_object_temp_x0.3, single task 0 and 2-task {0, 1}, k6, 3k steps, srun
  --overlap in e17-pro-screen 65335183): pi0.5 loads, PRO workers start (2-task prompts and 50+50 init states
  correct), first eval reached; then CUDA OOM from sharing the GPU with the screen (not a code error). Stopped.
- [2026-12-01] Submitted via scripts/exp17/submit.sh (kempner_requeue, 4-GPU packs): e17-win-x03 65380528,
  P1 seed 0 e17-p1-s0-{0..5} 65380530..65380580; P2 and seeds 1-2 follow as the 40-job cap frees. LIBERO-90 E1 /
  ablation submitters stay paused (GPUs go to LIBERO-PRO); running LIBERO-90 jobs finish as they are.
  Screen of x0.2 / x0.4 / y0.2 / y0.4 / y0.5 (20 eps) runs as an overlap step in 65335183.
- [2026-12-01 22:20] Windows (65380528) done on all 10 x0.3 tasks: action midpoints 6.1-8.3, null 5.8-8.2 (pi0.5 again
  ~null); rule k: 0 -> 5, 1 -> 6, 2 -> 7, 3 -> 7, 4 -> 5, 5 -> 5, 6 -> 6, 7 -> 6, 8 -> 6, 9 -> 5. Added window arms
  not in the grid: k5 on 0/5/9, k7 on 2, seeds 0-2 (e17-p1-kw-s{0,1,2}).
- [2026-12-01 22:20] P2 multi-task pack 65380597 OOM-killed (6 simulators per worker, 48-50 GB at the 48G step
  limit); resubmitted with RUN_MEM=120G. pack_train.sbatch now exits non-zero if a run fails. The shift screen
  overlap step died with its host job (65335183 ended); only y0.5 finished.
- [2026-12-01 22:20] Interim (scripts/exp17/summarize_runs.py, det success): seed 0 done at 400k for 0/1/2/9.
  k0 learns as fast or faster than k3/k6/k9 (t0 k0 .96 at 50k vs k6 .58; t1 .96 vs .46); t2 k0/k3 end .82/.96,
  k6 .40, k9 .16; t5 flat ~0.5 for every k (no learning to 250k); t9 all k end .76-.88. No early window-step
  advantage so far, consistent with pi0.5 windows equal to the null.

## Re-plan (2026-12-01 late; user: "what would you suggest... get the results we need")
pi0.5 single-task LIBERO-PRO confirms the pi0.5 prediction (window = Gaussian null -> k0..k6 tie). The paper's
testable claim becomes cross-policy: the gain of steering at the window step over k0 should grow with the gap
(null midpoint - window midpoint, exp15 windows of 56 policies: -1 to +8 steps). Points: pi0.5 LIBERO-90/PRO (gap 0,
many seeds), Avoid (0.8), DP transport_mh transformer (2.9), robomimic transport (4.6, Charles 3 seeds: k3/k5
.90/.91 vs k0 .83), DPPO transport td20 (6.1, seed 1: rule k8 .26 vs k0 .04 at base .17).
Submitted (kempner_requeue, scripts/exp17/slurm/pack_dsrl.sbatch): e17-gap-td20 65430438 (td20 k0/k8 seeds 2-3),
e17-gap-dptm 65430444 (DP transport_mh k0/k2 seeds 2-3), Avoid k0/k3/k6 (+adaptive, built into dsrl_avoid.sbatch)
seeds 2, 3 (65430449, 65430473), seed 4 when the cap frees. Multi-task interference on pi0.5 (P2) stays the second
claim.
- [2026-12-02] P1 complete (det success per 50k; scripts/exp17/summarize_runs.py): k0 / k6 seeds 0-2 and window arms
  (k5 on 0/5/9, k7 on 2) seeds 0-2, k3 / k9 seed 0 (k3 / k9 seeds 1-2 cancelled by the user's re-plan). Every task is a
  tie across k within seed noise: t2 final k0 .83 (3 s) vs k6 .57 vs k7 .82; t5 flat ~.53 for all k (no learning);
  t6 k0 .96 vs k6 .98; t9 k0 .88 vs k5 .81 vs k6 .85. pi0.5 on LIBERO-PRO: window = null, no step advantage, as predicted.
- [2026-12-02] Gap study, det success (last eval; 3 seeds):
  | policy (gap) | k0 | window k | seeds where window > k0 |
  |---|---|---|---|
  | Avoid (0.8) | 1.0 / 1.0 / 1.0 | k3 1.0 / 1.0 / 1.0 (k6 .87-.91) | tie (saturated) |
  | DP transport_mh transformer (2.9) | .51 / .29 / .29 | k2 .57 / .39 / .37 | 3 of 3 (s2, s3 at 1.02M of 2M; still running) |
  | DPPO transport td20 (6.1), base stoch .14 | .04 / .00 / .04 | k8 .26 / .04 / .32 | 2 of 3 |
  s1 = earlier runs (exp15); s2 / s3 = e17-gap-*. td20 k0 falls below the base policy in every seed; k8 keeps it in 2.
- [2026-12-02 11:50] User: "save 4 on kempner but use the rest". Extra gap-study seeds: e17-gap-dptm45 65591263 (kempner,
  DP transport_mh k0/k2 seeds 4-5), e17-gap-td20-45 65591277 (kempner, 3 GPUs: td20 k0/k8 s4, k0 s5), e17-gap-td20-5k8
  65591279 (requeue, td20 k8 s5). kempner: 5 GPUs of other jobs + 7 here = 12 of 16 (4 left free).

## 2026-12-02 evening: is it the step or what the agent sees? (user: "find the configuration ... for an argument
## about intermediate steering"; consider multi-task)
Context: Matthias's Dec 2 report (Tool Hang 3 seeds, Charles's transport 3 seeds: k3 reaches high success ~27 % sooner
than k0) flags a confound: under steer.xT_inputs=auto the k0 actor sees the state only, every k>0 actor also sees
x_T. Our gap-study arms (td20 k0/k8, DP transport_mh k0/k2) have the same confound (run_info: xT_inputs=auto).
Matthias runs the Tool Hang controls (k0 actor_noise_critic, k0 kick); we run the same control on our two transport
policies, so the answer covers three tasks without duplicate runs. On pi0.5 LIBERO our arms are already matched (all
k see x_T and a_base) and k ties k0 (P1), which already points to the inputs, not the step, on that policy.
- Input-matched k0 arm: scripts/exp17/slurm/pack_dsrl_xt.sbatch (k0, steer.xT_inputs=actor_noise_critic, config as
  dsrl_arm.sbatch). Smoke (td20, seed 99, srun --overlap in 65591277): builds with x_T actor inputs, k0 evals run;
  stopped by the 10-min timeout before the first update. Submitted e17-xt-td20 65750923 (seeds 2-4, 3 GPUs, 8 h) and
  e17-xt-dptm 65750932 (seeds 1-3, 3 GPUs, 30 h), kempner_requeue. Compare against k0 (state only) and k8 / k2
  of the same seeds.
- Multi-task held-out / shift transfer (pi0.5, LIBERO-PRO): e17-xfer-mt 65751099 (P2 agents k0 s0/s1, k6 s0 on
  unseen x0.3 tasks 3, 8 and y0.3 tasks 0, 1, 6, 8; k6 s1 when its run finishes), e17-xfer-y03 65751107 (25
  single-task agents of tasks 0, 1, 6, all k, on their own task at y0.3), e17-screen-y03 65751109 (base y0.3, 50 eps
  per task; the 20-ep screen kept as screen_libero_object_temp_y0.3_20eps.csv).
- Ticket result already in hand (exp_18): a constant, task-blind noise at k0 hurts unseen tasks (-.10, all 3 ticket
  seeds), at k3/k6 it is neutral: the intermediate-step argument that survives so far is "a state-blind steer entered
  later keeps the base's task-specific decisions".
- [2026-12-03] Overnight results:
  - td20 input-matched k0 (actor sees x_T): s2 .06, s3 .02 (1.92M, job timed out; e17-xt-td20-s3 65867372 finishes
    it), s4 .08. Same collapse as state-only k0 (.04/.00/.04, s4 .08 at 1.54M, s5 .00 at 1.54M); k8 .26/.04/.32, s5 .20.
    On td20 the x_T input does not rescue k0: the step itself matters (k8 > k0 in 3 of 4 finished seed pairs).
  - DP transport_mh final 2M: k0 .46/.38/.68, k2 .64/.62/.62 (k2 ahead in s1, s2; s3 k0 ahead). Input-matched k0 at
    1.66M: .52/.44/.58 (still running).
  - P2 multi-task k6 s1 finished (job 65747774, 1.2M): .81 (t0 1.0, t1 .98, t2 .64, t5 .52, t6 1.0, t9 .72). P2 final:
    k0 .83/.89, k6 .92/.81: tie.
  - Shift / held-out transfer (det, 50 eps). Base y0.3 (50-ep screen): t0 .48, t1 .38, t6 .44, t8 .26; x0.3 t3 .80,
    t8 .78. Multi-task (P2) agents, k0 s0/s1 vs k6 s0:
    y0.3 t0 .06/.10 vs .84; t1 .46/.40 vs .38; t6 .30/.30 vs .62; t8 .16/.00 vs .44; x0.3 t3 .88/.78 vs .68;
    t8 .96/.98 vs 1.0. Under the y shift k0 multi-task agents fall below base on 3 of 4 tasks, the k6 agent is above
    base on 3 of 4: the first multi-task result that favours intermediate steering. One k6 seed: k6 s1 evals
    submitted (e17-xfer-mt-k6s1 65867423).
    Single-task agents on their own task at y0.3 (k0 x3 / k6 x3): t0 .14/.78/.00 vs .78/.40/.38; t1 .80/.36/.56 vs
    .28/.62/.44; t6 .18/.34 vs .20/.54 (k5 t0 .00 x3; k3/k9 one seed each). Noisy, no clear ordering.
  - [2026-12-03] Multi-task k6 s1 transfer (e17-xfer-mt-k6s1 65867423): y0.3 t0 .64, t1 .42, t6 .14, t8 .38; x0.3 t3
    .92, t8 1.0. Mean over the 4 y0.3 tasks (base .39): k6 s0 .57, k6 s1 .40, k0 s0 .25, k0 s1 .20. k6 at or above
    base in both seeds, k0 below in both; per task k6 s1 is below k0 on t6 (.14 vs .30). 2 seeds per arm.
- [2026-12-03 afternoon] Input-matched DP transport_mh k0 (e17-xt-dptm 65750932, actor sees x_T) final 2M det:
  s1 .68, s2 .64, s3 .52 (mean .61) vs state-only k0 .46/.38/.68 (.51) and k2 .64/.62/.62 (.63). Extra seeds at
  1.15M (e17-gap-dptm45 65591263, still running): k0 .54/.44, k2 .64/.64 (s4/s5). On DP transport_mh most of the
  k2 - k0 gap closes when k0 also sees x_T (k2 - k0: +.12 state-only, +.02 input-matched): here the input, not the
  step, carries the gain. On td20 it does not (input-matched k0 .06/.02/.08 collapses like state-only k0).
  td20 seeds 4/5 (e17-gap-td20-45 65591277) hit the 14 h limit at 1.79M: k0 s4 .04, k8 s4 .08, k0 s5 .02 (k8 s5
  done: .20). Resubmitted to finish from checkpoints: e17-gap-td20-45-fin 65906021 (requeue, 3 GPUs, 3 h).
- [2026-12-03 night] td20 gap study final (2M, det, 50 eps; e17-gap-td20-45-fin 65906021 completed):
  k0 (state only) s1-s5 .04/.00/.04/.00/.00 (mean .02); k8 .26/.04/.32/.14/.20 (mean .19); input-matched k0 (actor
  sees x_T) s2-s4 .06/.04/.08 (mean .06). k8 > state-only k0 in 5 of 5 seeds; k8 > input-matched k0 in 2 of 3
  matched seeds (s3 .32 vs .04, s4 .14 vs .08; s2 .04 vs .06).
