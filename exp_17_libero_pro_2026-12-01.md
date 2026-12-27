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

## 2026-12-16: adaptive k on LIBERO-PRO (user: "run some adaptive experiments on LiberoPro. Just do one or two tasks")
Arm: pi0.5 DSRL, exp12 adaptive (K=ad: --steer.mode adaptive --steer.rho 0.5 --hybrid.k_entropy_bias detach), same
recipe / budget as P1 (400k env steps, eval every 50k, det + stoch), suite libero_object_temp_x0.3.
Tasks 2 and 9: both have 3-seed fixed-k references (k0, k6, window k7 on t2 / k5 on t9); t2 is the one task where k
mattered (final det k0 .83, k6 .57, k7 .82), t9 is a tie (k0 .88, k5 .81, k6 .85). Seed 0 first (2 A100s), then
seeds 1-2 if seed 0 runs cleanly. Hardware: A100 40GB (user 2026-12-16: "roughly 3-4 A100s"); the P1 references ran on
H100, so wall time differs but env-step budgets and evals are identical.
Predictions (written before launch):
- A1: adaptive final det success is within the k0 seed range +-0.10 on both tasks (pi0.5 window = Gaussian null:
  no step is special, so choosing k cannot beat k0).
- A2: the learned k distribution (eval k_hist, last eval) puts >50 % of its mass on k <= 3, as on LIBERO-90 #14/28/77
  (paper Fig. adaptive-t).
- A3: on t2, adaptive puts < 25 % mass on k >= 6 (the steps that underperformed as fixed arms).
Falsified if adaptive beats the best fixed arm by > .10 on a task in 2+ seeds, or concentrates on late k.
- [2026-12-16 19:00] e17-ad-s0 2774022 started 17:37 on kempner_requeue (2 A100s, tasks 2 and 9 interleaved in one log).
  - At 1.3 h: ~130k of 400k env steps, so the run should finish ~22:00.
  - Interim evals at ~100k env steps: det .36 / .60, stoch .56 / .62. References are the final (400k) fixed-k values: t2 k0 .83, t9 k0 .88.
  - The k histogram is still close to uniform (k<=3 holds ~35-45% of the mass). A2 predicts >50% at the end.
- [2026-12-16 22:15] e17-ad-s0 2774022 COMPLETED at 400k (4.07 h on 2 A100s). Final evals (50 episodes each):

  | | det | stoch | k0 det, 3 seeds | best fixed k det, 3-seed mean |
  |---|---|---|---|---|
  | t2 | .86 | .94 | .82 / .86 / .80 | k0 .83, k7 .82 |
  | t9 | .76 | .78 | .88 / .88 (s0, s1) | k0 .88 |

  - Det curve: t2 .64 .36 .08 .78 .82 .92 .90 .86 at 50k-400k; t9 .60 .60 .72 .70 .86 .76 .80 .76.
  - The t2 dip at 150k is the same mid-training instability the fixed arms show.
  - Last-eval det k_hist, k0..k9:
    - t2: 93 88 105 26 152 75 71 99 49 13. Mass on k<=3 is 40%, on k>=6 30%.
    - t9: 98 107 59 112 87 95 112 64 65 65. Mass on k<=3 is 43%.
  - Uniform k would put 40% on k<=3 and 40% on k>=6.
  - Per-state policy k entropy is 1.44 (t2) / 1.25 (t9), against 2.30 for uniform. So the head picks k per state, yet the
    marginal over states stays close to uniform.
  - A1: holds on t2. On t9 it misses by .02 on the low side (.76 vs .78), about a third of one standard error (SE ~.06
    at n=50).
  - A2: FAILS. Neither task puts >50% on k<=3; the distribution stays near uniform. This differs from LIBERO-90, where
    mass moved early.
  - A3: FAILS narrowly. t2 puts 30% on k>=6, but k9 (the worst fixed arm, .16) is the least chosen step (1.7%).
  - Falsification criterion (adaptive beats the best fixed arm by >.10): not met.
  - Read: on LIBERO-PRO pi0.5, adaptive k = k0 performance with no learned timing preference, consistent with the
    Gaussian-null window (exp34: the pi0.5 prompt is decided only in the last 2 flow steps, and the noise until k7).
  - Seed 1 submitted: e17-ad-s1 3045713 (requeue, 2 A100s, 5 h). Seed 2 follows when GPUs allow.
- [2026-12-17 02:00] 3045713 sat pending for 4 h.
  - Cause: its gres was pinned to nvidia_a100-sxm4-40gb, and kempner_requeue has only ~18 A100-40GB nodes, nearly all
    allocated. Other requeue jobs asking for any GPU were starting.
  - The site submit plugin refuses an in-place gres change, so I cancelled the pending job (nothing had run) and
    resubmitted it as e17-ad-s1 3086134 with --gres=gpu:2 --constraint "cc9.0|cc8.0" (H100 / H200 / A100).
  - GPU type does not change the protocol: env-step budget and evals are identical, and the fixed-k references ran on
    H100.
- [2026-12-17 03:45] Seed 1 runs as two 1-GPU requeue jobs, e17-ad-s1-t2 3086452 and e17-ad-s1-t9 3086458, started
  01:47 / 01:51 on H100/H200. They run ~2x faster than seed 0 on A100: 400k env steps in ~2.2 h.
  - t9 was PREEMPTED at 03:26 at ~300k env steps and requeued. It resumes from its 300k checkpoint; Slurm estimates the
    restart at 08:40.
  - Det evals so far:
    - t2: .66 (200k), .88 (350k);
    - t9: .78 (100k), .90 (150k), .80 (300k).
- [2026-12-17 04:15] e17-ad-s1-t2 finished (400k, 2.3 h on H100).
  - Final det .82; k0 det over 3 seeds .80-.86.
  - Adaptive t2 is now s0 .86, s1 .82, against k0 mean .83: A1 holds on t2 in 2 seeds.
  - Last det k_hist: 80 80 97 123 109 91 94 100 40 38. Mass on k<=3 is 45% (A2 fails again); on k>=6 32% (A3 fails
    again). As in seed 0, k8-k9 are chosen least (9%).
  - t9 seed 1 resumed 04:06 from its checkpoint.
  - Seed 2 t2 submitted: e17-ad-s2-t2 3111289 (requeue, 1 GPU). t9 seed 2 waits for a free slot (cap 4).
- [2026-12-17 09:45] Requeue preemptions are frequent, and kempner_requeue has GraceTime=0, so no signal arrives before
  the kill.
  - Checkpoints were written only at evals (every 50k env steps), so seed-1 t9 lost its progress past 300k four times.
  - Added `--ckpt_every` to train_adsrl_pi0.py: extra checkpoints between evals, default 0 = unchanged behaviour. It does
    not change training, the RNG stream or the eval schedule.
  - Requeue e17 jobs now pass EXTRA=--ckpt_every=10000 (~3 min on H100, ~4 s per save).
  - Resubmitted pending e17-ad-s2-t9 as 3169022 with it. s1-t9 3086458 and s2-t2 3111289 had just restarted without
    it; they get it on resubmission if preempted again.
- [2026-12-17 12:10] Seed 1 t9 and seed 2 t2 finished.

  | task | adaptive det, by seed | k0 det, by seed |
  |---|---|---|
  | t2 | s0 .86, s1 .82, s2 .86 (mean .85) | .82 / .86 / .80 (mean .83) |
  | t9 | s0 .76, s1 .80, s2 running | .88 / .88 (mean .88) |

  Last det k_hist (k0..k9):
  - t2 s2: 134 115 109 81 105 47 97 40 40 49. Mass on k<=3 is 54% (A2 holds for this seed); on k>=6 28%.
  - t9 s1: 73 108 120 121 118 42 42 49 119 47. Mass on k<=3 is 50%.

  - A1 holds on t2 in all 3 seeds.
  - On t9, adaptive is .08-.12 below k0 in 2 seeds; A1 sits at its edge there.
  - The mass on early steps grows a little across seeds but stays near uniform.
- [2026-12-17 12:38] Requeue was backlogged: Slurm's start estimate for 1 GPU was 02:00 tomorrow, and s2-t9 was
  preempted again at 174k. So s2-t9 moved to kempner, per the user's rule ("occasional move to kempner when we are
  backlogged").
  - Slurm refused a partition update of the pending job ("must request a gpu" plugin), so the pending 3169022 was
    cancelled and resubmitted as 3207889 (kempner, A100, same RUNS / ckpt_every).
  - It started at once and resumed from the 164k checkpoint.
- [2026-12-17 15:05] Seed 2 t9 finished on kempner (3207889; final eval at 401k): det .78, stoch .74.
  - Final det k_hist: 96 56 86 128 180 28 132 37 45 74.
    - Mass on k<=3 is 42%, so A2 fails.
    - Mass on k>=6 is 33%, so A3 fails.
    - k5 is chosen least (3%). The mode is k4 (21%).
  - **Final, 3 seeds (deterministic success at 400k, n = 50 init states each):**

    | task | adaptive s0 / s1 / s2 | adaptive mean | k0 mean (seeds) | adaptive - k0 |
    |---|---|---|---|---|
    | t2 | .86 / .82 / .86 | .85 | .83 (3) | +.02 |
    | t9 | .76 / .80 / .78 | .78 | .88 (2) | -.10 |

  - A1 (within the k0 seed range +-.10):
    - holds on t2 in all seeds;
    - on t9, s2 sits exactly at the edge (.78), s1 is inside and s0 misses by .02.
    - Read: adaptive k never beats k0 on pi0.5 / LIBERO-PRO; on t9 it costs ~.10.
  - A2 (>50% of the k mass on k<=3) holds in 1 of 6 runs (t2 s2, 54%).
  - A3 fails in all 6 runs.
  - The learned k distribution stays near uniform. This matches the fixed-k null: no step is special for pi0.5 here,
    so the agent has no gradient toward any k.
  - e17 adaptive is complete. No more seeds are needed: the claim (adaptive = k0 within noise, k distribution near
    uniform under a null window) does not hinge on a gap near seed noise.
- [2026-12-17 16:25] User: "Have we been training any adaptive DSRL models on LiberoPro? This should also be something
  I want to do sooner than later".
  - Done so far: x0.3 tasks 2 and 9, 3 seeds (table above).
  - Extension to a harder, long-horizon cell with real headroom: libero_10_swap task 1 (pi0.5 base .24, screen at
    qf10). Adaptive k and its matched k0 reference, seed 0, 400k env steps.
    - Jobs: e17-ad-L10s1, e17-k0-L10s1; requeue, 1 GPU each, ckpt_every 10k.
  - Prediction (pi0.5 window = null, as on x0.3):
    - A1': adaptive final det success within +-.10 of k0.
    - A2': the k distribution stays near uniform (< 50 % of the mass on k <= 3).
    - It fails if adaptive beats k0 by more than .10, which would be the first sign of a step advantage for pi0.5 on
      a long-horizon task.
- [2026-12-17 22:30] L10-swap task 1, interim evals (both runs preempted and resumed several times on requeue):

  | env_steps | k0 stoch / det | adaptive stoch / det |
  |---|---|---|
  | 0 | .30 / .30 | .36 / .34 |
  | ~50k | .06 / .08 | .26 / .26 |
  | ~100k | .42 and .28 / .32 (evaluated twice across a resume) | .26 / .24 |
  | ~150k | .22 / .20 | .44 / .36 |
  | ~200k | .16 / - | .34 / .20 |
  | ~250k | - | .12 / .14 |

  - Neither run is learning yet. The curves are noisy around the base rate (~.3).
  - Adaptive k mass stays near uniform with a lean to early steps (k0-k1 ~ 35 %).
- [2026-12-17 23:35] L10-swap t1 interim:
  - Adaptive at 352k: stochastic .22, deterministic .28. k_hist still near uniform, with k0 the largest.
  - k0 at 305k: stochastic .22, deterministic .20.
  - Both are still at or below the starting rate (~.30). The runs continue to 400k.
- [2026-12-17 23:57] e17-ad-L10s1 COMPLETED at 404k: stochastic .20, deterministic .20.
  - The k_hist leans to k0 (det: 511 / 297 / 360 / 185 / 245 / 124 / 148 / 188 / 251 / 119) but is broad.
  - The k0 arm is still running (deterministic .20 at 305k).
  - Neither arm learns on L10-swap t1: both sit below the ~.30 start. This task gives no DSRL signal for comparing k.
- [2026-12-18 00:35] e17-k0-L10s1 COMPLETED at 404k: stochastic .22, deterministic .14.
  - L10-swap t1 final, seed 1: adaptive .20 / .20, k0 .22 / .14 (stochastic / deterministic). The start was ~.30.
  - A1' (adaptive within +-.10 of k0) holds trivially: neither arm learns.
  - A2' (k mass near uniform) holds, with a mild lean to k0.
  - No further seeds: the task gives no DSRL signal.

### 2026-12-25 07:55 — this section contradicts the draft; snippet written (reading revised 09:50, see below)
The ICML draft (`report/paper/icml2027_draft_2026-12-16.tex`) says at l.444 that the learned Adaptive-$t$ step
distribution shows "mass concentrated on early steps" on LIBERO-90, and at l.766-767 "We observe the same pattern
for pi0 and on LIBERO-Pro". The six completed runs above say the LIBERO-Pro half is wrong: mass on k <= 3 is
40 / 45 / 54 % (t2) and 43 / 50 / 42 % (t9) against the 40 % a uniform policy gives, i.e. at chance in five of six
runs, and adaptive never beats k0 (t2 .85 vs .83, t9 .78 vs .88).

Written up as `report/paper/snippets/vla_adaptive_liberopro.tex`: `tab:vla_adaptive_liberopro` (no `\multirow`,
which the draft does not load) plus proposed text. The proposed reading is stronger than a correction, because it
uses the disagreement: a learned timing preference appears where the fixed-step sweep already shows one and not
otherwise, so **adaptive timing is a diagnostic for a steering window, not a way to find one**. The per-state
entropy (1.44 / 1.25 nats against 2.30 for uniform) is what makes that argument work -- the head does choose per
state, it just has nothing to choose for.

This snippet is also the content the draft's missing `\cref{fig:vla_libero_pro}` was promising (see the 12-25
entry in exp_38 for the full list of seven figures the draft refers to but does not contain).

- **[2026-12-25 09:50] The reading added at 07:55 is retracted.** P18 (exp_38, same date) tested the other half of
  that rule on RoboCasa, where the fixed-k sweep is steep: the learned distribution puts 71.5 % of its mass on
  k <= 3 on OpenStandMixerHead and 24.9 % on PickPlaceToasterToCounter. The head does not track the sweep, so a
  near-uniform distribution here does not establish that the window is flat. The LIBERO-PRO measurement itself is
  unchanged; only the interpretation is weaker. The snippet now ends on the negative claim that the data support:
  adaptive k never beats k0 in any setting measured, and the fixed-step sweep, not the learned distribution, is
  what identifies a window.
