# exp20: test-time gradient guidance of robomimic DPPO policies at single denoising steps (2026-12-03)

Robomimic counterpart of exp19 (pi0.5 / LIBERO-PRO). Question (user 2026-12-03): if we guide at ONE step, which step
is best at matched strength, what is lost vs guiding every step (OmniGuide) or the last m steps, how must the strength
scale with the step, what does it cost, is CPU enough; and does the best guidance step relate to the policy's
decision window / best DSRL step (exp15: rule k* can 1, square 1, transport 4 (K=20); DSRL best can k1, square k1,
transport k5; td20 k8 > k0)?

## Code
- adsrl/guidance.py: guided deterministic DDIM (DPPO order, j = 0 noisiest). At guided steps
  x_{j+1} = mu_j - (lambda / K) clip_alpha(grad_{x_j} L(x0_tilde_j(x_j))), full Jacobian through the network (autograd),
  x0_tilde = the network's clean estimate BEFORE DPPO's x0 clamp. OmniGuide Eq. 3/5 with delta = 1/K, as in
  adsrl_pi0/guidance.py. Energy: per-arm end-effector attractor (OSC delta positions integrated from the current eef,
  actions unnormalized and clipped to [-1, 1]), L = 0.5 sum_arms active sum_t ||X_t - x*||^2.
- adsrl/guidance_env.py: robomimic workers (DPPO RobomimicLowdimWrapper as in the DSRL configs), seeded resets, chunk
  with early stop on success (reward > 0), simulator ground-truth positions (robosuite _get_observations).
  Tasks: can (DPPO td20 ta4, K=8), square (td100, K=8), transport (td100, K=20 as in DSRL), td20 (zoo
  transport_pre_diffusion_mlp_ta8_td20@8000, K=20, the gap-study policy). Policies via scripts/exp15/tasks.load_policy.
- scripts/exp19/robomimic_gate.py, scripts/exp19/robomimic_guidance.py (calibration -> calib.json, timing ->
  timing.json, rollouts -> episodes.csv, per-condition resume), scripts/exp19/slurm/robomimic_pack.sbatch.

## Gate (logs/exp20/gate.log, /n/netscratch/qianqian_lab/Lab/mgjacob/exp20/gate/gate_<task>.json; srun --overlap in 65591263)
- Simulator keys present for all four (Can_pos, SquareNut_pos, lid_handle_pos, trash_pos, robot0/1_eef_pos).
- Parity: guide mask all false reproduces steered_ddim_sample(k=0, w=x_T) exactly (max diff 0.0), every task.
- Energy at lambda 10 (4 states): last step E/E0 .986-.990, every step .941-.979, first step 1.000 (no leverage at the
  noisiest step, as for pi0.5).
- Kinematics (12 base chunks x 4 envs): realized / nominal (0.05 m per unit) = can .259, square .244, transport .249,
  td20 .248 (pi0.5 / LIBERO was .246); direction cosine .88-.93. pos_scale = 0.05 x ratio per task.
- Timing per sampler call (guided + unguided chunk), ms, none / last step / all steps:
  can   CPU b1 3.1/4.5/15.0, b64 9.1/12.8/38.1; GPU (A100) b1 8.0/14.1/51.9, b64 8.9/14.6/24.8
  square CPU b1 4.4/6.4/19.6, b64 18.4/25.4/70.0; GPU b1 8.6/13.8/50.3, b64 6.2/8.9/27.2
  transport CPU b1 18/22/82, b64 77/87/319; GPU b1 20/28/149, b64 23/30/72
  td20  CPU b1 11/13/51, b64 42/49/174; GPU b1 19/24/70, b64 22/29/149
  CPU is as fast as the GPU at the rollout batch sizes; simulation dominates. One guided step costs +20-45 % of an
  unguided call, all steps 3-5x. -> sweeps run on kempner_cpu (32-core max per job).
- Smoke (can, 12 eps, k7 / k5-7 / all at disp .15): rows, calibration and timing OK (base .42, k7 .67, n = 12).

## Sweep (submitted 2026-12-03 evening, kempner_cpu, 32 CPUs each = 2 runs x (14 workers + 2 threads))
- e20-rm-can_square 65935917 (3 h): can, square; settings k0..k7, k6-7, k5-7, k4-7 (last 2/3/4), k0-3 (early half),
  all; 300 eps per condition.
- e20-rm-transport 65935956, e20-rm-td20 65935987 (5 h each): K=20, settings every step k0..k19 (split over two runs),
  k18-19, k17-19, k15-19, k10-19 (last 2/3/5/10), k0-9 (early half), all; 200 eps per condition.
- Targets (first-chunk mean action change, env units): .15, .4, .05 (run in that order); base once per task.
  Outputs /n/netscratch/qianqian_lab/Lab/mgjacob/exp20/<task>[/a|/b]/, logs logs/exp20/e20-rm-<job>_<i>.log.
- UNSTATED CHOICES (PENDING): energy targets per task (can: Can, square: SquareNut, transport: robot0 -> lid handle,
  robot1 -> trash cube, each off once its object is lifted 3 cm); x0 estimate before DPPO's clamp for the gradient;
  delta = 1/K; alpha = 1; calibration on 32 seeded start states (reset seeds 968-999), 12 bisection steps on log10
  lambda in [-2, 7]; rollout reset seeds 1000+e, x_T seeded by (0, e, chunk); success = first reward > 0 (episode
  stops), max steps 300 / 400 / 800 as in the DSRL configs; deterministic DDIM (eta = 0) as the base.
- [2026-12-03 evening] kempner_cpu limits a user to 32 CPUs in total (QOS kempner_cpu, cpu=32 per user), and another
  agent's 4-CPU job runs there, so the three 32-CPU jobs pend (QOSMaxCpuPerUserLimit). Transport and td20 resubmitted
  on shared (account qianqian_lab): e20-rm-transport-sh 65936377, e20-rm-td20-sh 65936397 (cmds_<task>_shared.txt,
  outputs <task>/a, <task>/b). The pending kempner_cpu jobs 65935956 / 65935987 were not cancelled; their command
  files (read at start) now run replicate seeds instead (--seed 1 --seed0 5000, outputs <task>/{a,b}_rep1, same
  lambdas via --calib_from <task>/{a,b}), for pooled 400 eps per condition. They start after e20-rm-can_square
  (one 32-CPU job at a time on kempner_cpu).
- [2026-12-03 16:30] e20-rm-can_square 65935917 and the kempner_cpu transport/td20 jobs (65935956, 65935987) were
  cancelled from another session to free kempner_cpu CPUs for another user job (32-CPU QoS cap); transport was
  resubmitted at 20 CPUs (65938635). can_square had finished base + k0..k3 (can) and base + k0, k1 (square); resumed
  on shared as e20-rm-can_square-sh 65938815 (20 CPUs, 3 h; finished conditions are skipped).
- [2026-12-03 ~16:40] Another session also submitted and cancelled kempner_cpu e20 jobs (65938836 can_square,
  65938647 td20; "resized ... at user request" in the guard log). The resized transport replicate 65938635 FAILED
  at start: the second-seed runs (out .../transport/a, b) read lambda from the first run's calib.json, which does not
  exist until e20-rm-transport-sh has calibrated. Live: e20-rm-transport-sh 65936377, e20-rm-td20-sh 65936397,
  e20-rm-can_square-sh 65938815 (all shared, pending). This session leaves kempner_cpu to the other session;
  second-seed replicates to be resubmitted on shared once the first runs have calib.json.
- [2026-12-03 16:35] User: "dont use anymore than 20 cpus. I have another job which needs at least 12" (kempner_cpu
  QoS cap 32 CPUs / 128 GB per user). Cancelled own kempner_cpu jobs 65935917 (can_square, running; resumes per
  condition), 65935956, 65935987 (pending) and resubmitted at 20 CPUs / 40 GB with 8 workers x 1 thread per run.
  can_square now runs on shared (65938815). The seed-1 replicates read the seed-0 calib.json (--calib_from), so
  they now wait on it: e20-rm-transport 65938985 (afterok:65936377), e20-rm-td20 65939024 (afterok:65936397), both
  kempner_cpu at 20 CPUs (65938635 failed for exactly that reason: no calib.json yet). Worker count does not change
  outcomes (seeded per-episode resets).
