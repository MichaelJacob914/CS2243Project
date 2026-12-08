# Experiment: test-time gradient guidance at a single flow step (OmniGuide-style), pi0.5 on LIBERO-PRO

## Goal
User 2026-12-03 (after reading OmniGuide, Song et al., CoRL 2026, arXiv 2603.10052): "do inference time steering at a
single time step and see what works best and if we can find a generalized pattern", minding control strength.
No training: the same question as DSRL-at-step-k (when to steer), with a known-good steering signal instead of a
learned one, so the step effect is not confounded by RL optimization.

## Setup
- pi0.5 (openpi pi05_libero), LIBERO-PRO `libero_object_temp_x0.3` (objects shifted 0.3 in x; base fails mainly at
  reaching the moved object), qf 10, 10 flow steps.
- Guidance (adsrl_pi0/guidance.py): OmniGuide Eq. 5 in openpi's convention,
  x_{j+1} = x_j + dt v_j - |dt| lambda clip(grad_{x_j} L(a_hat_j)), a_hat_j = x_j - t_j v_j (Tweedie, Eq. 3), gradient
  through the velocity network (as in the paper); applied at ONE step k (k0..k9) or at every step ("all").
- Energy: end-effector attractor (Eq. 9 with sigma = 1, lambda absorbs it) to the simulator ground-truth position of
  the task's object to pick (first obj_of_interest of the BDDL), on the executed waypoints
  X_t = p_eef + 0.05 cumsum(clip(a[:3])) (robosuite OSC_POSE position scale); off once that object is 3 cm above its
  start height.
- Strength: for every chunk the unguided chunk from the same x_T is also sampled; per episode we record the mean
  executed-action change (disp), the applied guidance norm, and guided vs unguided energy. Steps are compared at equal
  disp, not only equal lambda.
- Protocol: sweep on init states 0-24 of tasks 0 1 2 5 6 9; confirm the best settings on held-out init states 25-49.
  x_T seeded by (task, init, chunk), shared by all conditions.
- Runner scripts/exp19/pi05_guidance.py; gate scripts/exp19/gate_guidance.py; launcher scripts/exp19/slurm/pi05_pack.sbatch.

### Unstated choices (PENDING user review)
- Energy target = object position (no grasp offset, no orientation term); attractor switched off after lift (no
  basket attractor); applied to all 10 executed waypoints.
- Kinematic model: integrated OSC deltas (ignores tracking error; checked against realized positions in the gate).
- clip = per-sample L2 norm of the gradient, alpha = 1; lambda grid set after the gate's displacement calibration.
- Initial-noise best-of-N (OmniGuide Eq. 7) not used: it would confound the single-step question.

## Progress Log
- [2026-12-03] Code written (guidance.py, env_multitask with_objects opt-in, runner, gate). Gate e19-gate 65867359
  submitted (kempner_requeue, 1 GPU).
- [2026-12-03] Gate (run with srun --overlap on an idle A100 of my e17-gap-dptm45 pack; logs/exp19/gate.log):
  - parity: lambda = 0 guided == unguided exactly (full Jacobian); unguided vs SteeredPi0.infer(k=0, w=x_T)
    3.3e-3 max (env units), identity path 1.8e-3: bf16 rounding between differently compiled programs (accepted).
  - energy falls with lambda for every condition. With the full Jacobian (paper), early-step guidance is nearly
    powerless: k0 lambda 4 moves the executed actions by 0.001, k9 lambda 16 by 0.05 (the clean estimate barely
    depends on x at high noise). Equal lambda is not equal strength: compare steps at equal action change.
  - kinematics: integrated nominal OSC deltas point the right way (cosine 0.99) but overestimate the realized chunk
    displacement ~4x (realized / predicted 0.246) -> guidance.POS_SCALE = 0.05 * 0.246 (calibrated, logged here).
- [2026-12-03] Runner smoke (task 0, 2 eps, 3 chunks, base + k9:64): rows written, guided energy < unguided.
- [2026-12-03] Sweep submitted: e19-sweep-kempner 65867713 (kempner, 4 GPUs), e19-sweep-requeue 65867717
  (kempner_requeue, 4 GPUs). 56 conditions (base; k0..k9 and all x lambda {4, 16, 64, 256, 1024}), full Jacobian,
  tasks 0 1 2 5 6 9 x init states 0-24, outputs $PI05/exp19/x03_sweep/g0..g7/episodes.csv. Held-out states 25-49 are
  reserved for confirming the best (k, lambda) settings.
- [2026-12-03 11:09] e19-sweep-requeue preempted after ~20 min (no condition finished); requeues itself and skips
  finished conditions. Priority partition full (lab), kempner half pending. Analysis: scripts/exp19/summarize.py
  SWEEP_DIR OUT.png (table + success vs action change per k, success vs lambda).
- [2026-12-03 12:15] requeue half preempted 3x (11:09, ~11:56 start -> 12:09); 4 conditions saved (k3/k4/k5/k6 at
  lambda 4: success .407/.407/.387/.433, disp 0.0006, energy unchanged: lambda 4 is a no-op, i.e. 4 extra base
  replicates). Dropped the remaining lambda-4 conditions and reordered both condition files (re-read at each start)
  to run base first, then lambda 1024 -> 256 -> 64 -> 16. 48 conditions left.
- [2026-12-03 13:15] requeue half preempted again before finishing a condition (~5 min startup + 7.4 min/condition vs
  ~10-20 min between preemptions). pi05_guidance.py now saves per (condition, task) (~1.2 min of work); smoke OK
  (smoke_runner2). Running copies pick it up at their next start. Same episodes and seeds as before, so rows from
  both versions are interchangeable.
- [2026-12-03 ~14:30] lambda=1024 results (150 eps each; success / mean episode disp / E/E0 on active chunks / lifted):
  k0 .393/.0010/1.000/.77, k1 .387/.0022/1.000/.77, k2 .427/.0078/.997/.77, k7 .433/.078/.961/.90,
  k8 .407/.184/.932/.93, k9 .380/.349/.910/.82, all .400/.441/.902/.73; k2:256 .420/.0020. lambda 4 rows = base
  replicates (.39-.43). Guidance at late steps raises the lift rate (.77 -> .90-.93 at k7/k8) without raising success.
  Gradient clip (alpha 1) never binds: |push| = applied / (|dt| lambda) is 5e-4 (k0) .. 2.5e-2 (k9).
- [2026-12-03 ~14:30] Strength calibration (scripts/exp19/calibrate.py, $PI05/exp19/x03_calib/calibration.json):
  first-chunk executed-action change at lambda 1024 on tasks 0 1 2 5 6 9 x init 0-1 (12 envs, one x_T):
  k0 .0013, k1 .0023, k2 .0043, k3 .0086, k4 .017, k5 .035, k6 .072, k7 .14, k8 .28, k9 .66, all 1.52 (doubles per
  step). E/E0 1.000 (k0-k2) .. .753 (k9), .538 (all).
  UNSTATED CHOICE (PENDING): equal strength = equal first-chunk executed-action change; lambda per step =
  1024 * target / disp, rounded to 2 significant figures, assuming disp linear in lambda (clip never binds; alternative:
  bisection per step). Targets 0.03, 0.1, 0.3, 1.0 (env units; 1.0 added because k9 at 0.66 still shows no gain).
  k8 at 0.3 reuses k8:1024 (calibrated 1085). The episode-mean disp of the result rows is what the figure plots, so a
  nonlinear response shows up there.
- [2026-12-03 ~14:30] Condition files rewritten (re-read at next start): base, then targets 0.3 -> 0.1 -> 1.0 -> 0.03
  for k0..k9 and all (43 + base), round-robin over g4..g7 (running requeue half first) then g0..g3. Uncalibrated
  lambda 256/64/16 entries dropped (all below action change 0.01 except late steps, covered by the calibrated grid).
- [2026-12-03 ~15:00] Old requeue half (65867717) finished its original list without another preemption, so it never
  re-read the calibrated file. Remaining old-grid rows, all near base: lambda 256 k3 .413 k4 .380 k5 .380, all:256
  .467 (disp .13); lambda 64 k0 .387 k5 .413 k6 .407 k7 .380 k8 .393; lambda 16 k0 .420 k1 .407 k2 .373 k3 .400
  k8 .373 k9 .413 all .380. disp floor ~.0006 = bf16 difference between guided and unguided passes (no guidance).
  Resubmitted the calibrated requeue half: e19-sweep-requeue 65899701 (4 GPUs, 1.5 h, guard). Kempner half 65867713
  still pending and will read the calibrated file when it starts.
- [2026-12-03 evening] Calibrated half running (65899701). Base (x_T seed 0) .393. Paired vs base (150 eps, same
  x_T, init states): k0:250000 +.007 (disp .70, E/E0 .99), k1:130000 +.100 (se .049, disp .46, E/E0 .96),
  k2:71000 +.080 (disp .88, E/E0 .95), all:256 +.073, k8:1024 +.013, k9:1024 -.013, all:1024 +.007.
  Calibration is not linear at large lambda: k2 target .3 gave episode disp .88, k0 target .3 gave .70.
  Every guided condition shows the same per-task sign pattern (tasks 1, 2 up by .16-.76; 0, 9 down), even k0 where
  the energy barely moves: a noise re-roll effect is the likely explanation, not the attractor.
  Control (no design change, a second base draw): base with x_T seed 1 (--seed 1), run via srun --overlap on the
  idle GPU headroom of e17-gap-dptm45 65591263 (A100, DSRL arms use 13 GB / 17 GB RAM each), output
  $PI05/exp19/x03_sweep_seed1/g8, log logs/exp19/e19-sweep-reroll_0.log.
- [2026-12-03 evening] Re-roll control: base with x_T seed 1 = .393 (same as seed 0; per-episode agreement .72;
  per task 0 .56 1 .36 2 .08 5 .48 6 .64 9 .24). So guidance-vs-base differences on tasks 1, 2 are not re-roll noise.
  Pooled by strength band (episode-mean disp; conditions of all steps pooled), success / lifted / success|lifted:
    task 2 (salad dressing): base .04/.20/.20 -> moderate (.03-.5) .30/.78/.38: base fails to REACH under the x0.3
      shift; the attractor fixes reaching (lift .20 -> .78).
    task 1 (cream cheese): lift 1.0 always; success|lifted .36 -> .60 (moderate) -> .73 (strong): pre-lift guidance
      changes where it grasps, which helps the place.
    task 9 (orange juice): lift 1.0 always; success|lifted .40 -> .21 (moderate): guided approach degrades the grasp.
    task 0 (alphabet soup): .52 -> .47 (moderate) -> .15 (strong); tasks 5, 6 neutral at moderate, hurt when strong.
  Overall success is flat (.40-.44) through moderate strength because gains on 1, 2 cancel losses on 0, 9; very
  strong (disp > 1.5) hurts (.27). Targets of all tasks checked: obj_of_interest[0] is the object to pick (bddl).
  Reading: an attractor to the object centre helps when the base fails to reach and hurts the grasp when it
  already reaches. Step comparison within the moderate band pending more conditions.
- [2026-12-03 evening] Kempner half 65867713 still pending (Resources). Submitted its conditions to requeue as
  e19-sweep-requeue2 65912171 (logs/exp19/sweep_requeue2.txt, same priority order, outputs g0r..g3r); the pending
  kempner file now lists the same conditions in REVERSED order (outputs g0..g3), so if both run they start from
  opposite ends. summarize.py counts each (condition, task, init) once (first file in sorted order).
  More results: all:670 .507 (disp .29, E/E0 .91; best so far, +.11 vs base), k0:25000 .447 (disp .018, E/E0 1.00:
  a step-0 push that does not lower the energy), k1:13000 .420, all:20 .400.
- [2026-12-03 night] Sweep complete (56 conditions x 150 eps on init 0-24; logs/exp19/sweep.png). Base .393 (seed-1
  re-roll also .393). No generalized step pattern: for every step, success is flat at base for disp < ~.1, rises a
  little at disp ~.15-.5 (k1:130000 .493, k4:18000 .493, k9:470 .487, k7:2200 .460, k5:8700 .447, k2:71000 .473,
  all:670 .507), and falls for disp > ~1 (.25-.33; k0:820000 changes actions by 5.4 with E/E0 1.00). The best
  points are +.10/+.11 paired vs base at ~2 se each, selected from 56 conditions. At matched disp ~.13 (target .1
  where calibration holds) k1..k4 are all .39-.41. Late steps (k7-k9, all) lower the energy more per unit of action
  change; step 0 barely lowers it at any strength. Gains come from tasks 1 and 2 (+.24..+.76), losses on 6 and 9.
- [2026-12-03 night] Held-out confirmation (init 25-49): base + k7:2200, all:670, k2:71000, k1:130000, k5:8700,
  k4:18000, k9:470. e19-heldout 65917828 (requeue, logs/exp19/heldout_requeue.txt, outputs x03_heldout/h*r); the
  pending kempner job 65867713 now holds the same in reverse order (outputs x03_heldout/h*), deduplicated in summary.
- [2026-12-03 night] Held-out confirmation (init 25-49, 150 eps each, x_T seed 0; base .407). Paired diff vs base
  (se), sweep init 0-24 -> held-out init 25-49 [episode disp]:
    all:670    +.113 (.057) -> +.107 (.053) [.29 / .32]   replicates
    k9:470     +.093 (.047) -> +.067 (.045) [.14 / .18]   replicates (weaker)
    k7:2200    +.067 -> +.000;  k5:8700 +.053 -> -.020;  k1:130000 +.100 -> .000;  k4:18000 +.100 -> -.007;
    k2:71000   +.080 -> -.033   (early / mid single steps: regress to base; their disp also grows on the new
               states, .46 -> .70 for k1, .50 -> .99 for k4: early-step responses are unstable).
  Pattern: gradient guidance helps when it acts where the clean estimate depends on x (the last step, or every
  step), at moderate strength (disp ~.15-.35); early / mid single-step guidance needs 10^4-10^5 x lambda, moves the
  actions mostly off the attractor direction (E/E0 ~.95 at disp ~.5 vs .91 for all/k9), and does not replicate.
  For test-time gradient guidance the answer to "when" is late (or always), not intermediate.
  Kempner job 65867713 (still pending) repointed to the finished held-out dirs (h*r): if it starts it skips all.

## Framing (user 2026-12-03): if we steer at ONE step, which step is best, and can we estimate it before deployment?
Not an argument that intermediate steering is better; exploratory.
- [2026-12-03 night] Pre-deployment estimator (scripts/exp19/estimate.py, no rollouts; $PI05/exp19/x03_estimate/
  estimate.json, logs/exp19/estimate.log; run via srun --overlap on 65591263, ~40 min): 24 start states (tasks
  0 1 2 5 6 9 x init 0-3), one chunk, one x_T; per step, bisect lambda until the first-chunk action change = .05 /
  .15 / .3, record E/E0; efficiency = (1 - E/E0) / disp. Stable across the three targets.
  efficiency at .15: k9 .48, all .45, k8 .36, k7 .32, k1 .32, k6 .31, k0 .31, k5 .30, k2 .30, k4 .30, k3 .29.
  Sweep success interpolated at episode disp .15: k9 .48, all .47, k8 .40, k7 .46, k1 .41, k6 .42, k0 .36, k5 .40,
  k2 .40, k4 .42, k3 .40. Spearman .57 (n = 11). The top two (k9, all) are the two settings that replicated on
  held-out states; the middle steps are flat in both. UNSTATED CHOICES (PENDING): efficiency as the estimator;
  first chunk of 24 start states; matched first-chunk disp .15.
  Caveat: one policy, one suite, one energy, and the best step is the last one, which a trivial "always late" prior
  also predicts. The estimator is only tested once it predicts a best step that differs across settings.

## Broad sweep (user 2026-12-03: "try all sorts of stuff ... efficiency vs steering all steps, what is lost, how long
## it takes, how much the strength must change per step, different energies and tasks; spam jobs; CPU if possible")
Code: scripts/exp19/pi05_pipeline.py (per (suite, energy): bisection calibration of lambda per step setting to a
first-chunk action change on 10 start states -> calib.json; sampler timing per setting -> timing.json; rollouts of
base + (setting, target) -> episodes.csv, task-major, per (condition, task) resume). pi05_guidance.py: --energy, step
ranges "k<a>-<b>", per-chunk sampler time column sample_s. guidance.py: per-axis energy weight.
env_multitask.py: opt-in cache_one (one simulator per worker; memory with 10 tasks).
Smoke (smoke_pipeline, swap / place / k9, k8-9; 2 tasks x 2 eps, 30 chunks): calibration, timing (batch 4: base
.33 s, k9 .36 s, k8-9 .38 s per call, guided + unguided chunk) and rows OK.
Grid: suites libero_object_temp_x0.3 / temp_y0.3 / swap / temp_x0.5 x energies reach / xy / gated / hover / place;
settings k0 k2 k4 k6 k7 k8 k9, k8-9 k7-9 k5-9 (last 2/3/5), k0-4 (early half), all; targets .15 and .3; all 10 tasks x
init 0-14 (150 eps per condition), x_T seed 0. One 4-GPU requeue job per (suite, energy), outputs
$PI05/exp19/grid/<suite>/<energy>/l0..l3 (base on l0 only).
UNSTATED CHOICES (PENDING): energies and constants (gated off within 6 cm of the object; hover target 8 cm above the
object, off within 3 cm horizontally; place: after the lift, attractor to 10 cm above the basket = obj_of_interest[1],
on until success); calibration on the first chunk of 10 start states (one per task, init 0), 9 bisection steps on
log10 lambda in [0, 7]; matched strength = first-chunk action change; sampler time = wall time of one call including
the unguided reference chunk (overhead vs base = cost of the guided steps).
- [2026-12-03 evening] CPU feasibility (e19-cpu-timing 65934035, kempner_cpu, 16 cores, JAX CPU backend; one real
  x0.3 observation; one call = guided chunk + unguided reference chunk, batch 1): base 13.4 s, k9 15.6 s (+17%),
  all 36.5 s (+173%); load 49 s, compile 15-35 s. GPU (A100, batch 4, smoke): base .33 s. A 150-episode condition
  (~4,000 chunk calls) would take ~15 CPU-hours vs ~5 GPU-minutes: CPU is not practical for pi0.5 rollouts. The cost
  ratio is informative: each guided step adds one backward through the action expert (~2.2 s on CPU, ~1x a forward
  pass), so guiding all 10 steps roughly triples the sampling cost of guiding one.
  Grid jobs: all 20 pending on requeue (Priority).
- [2026-12-03 evening] Robomimic counterpart (can, square, transport, td20; CPU): see exp_20_robomimic_guidance_2026-12-03.md.
- [2026-12-03 evening] Grid interim (logs/exp19/grid_out; ~29%): step 0 never lowers the energy (E/E0 >= 1);
  steps 2-9 give similar gains at matched first-chunk disp; the best late single step is within noise of all-steps
  at +3-7% vs +33-55% sampler time; lambda for matched disp falls ~1000x from k2 to k9. Energy dominates: gated /
  hover / reach give +.15..+.36 on swap and y0.3; "place" HURTS on y0.3 (base .31; reach all:180 .62; place all:180
  .31): both fix reaching (lift .44 -> .73) but the post-lift basket attractor drops success|lifted .70 -> .27-.42.
  Crashed GPU lines (robosuite EGL worker abort, exit -6; resume later with the retry-wrapped pi05_pack.sbatch):
  y03-gated l2, swap-place l2.
- [2026-12-03 22:40] Grid 99% (74,340 / 75,000; x0.5/xy resumed as 66001393 after an EGL worker abort; table and
  figures logs/exp19/grid_out/). Mean paired gain over the two targets (.15 / .3):
  k0 ~0 everywhere (-.14..+.10); the best single step is k9 in 11 of 20 (suite, energy) cells and k9 is within
  ~.02 of the best single step in most; k9 vs all-steps: equal within noise in every cell (e.g. swap/reach .22 vs
  .24, y0.3/gated .20 vs .21, x0.3/reach .09 vs .05), at +4% vs +52% median sampler time (k8-9 +9%, k5-9 +26%).
  Gains depend on suite and energy: swap +.10..+.24, y0.3 +.05..+.26, x0.3 -.11..+.11, x0.5 +.04..+.09 (base .01).
  CORRECTION: the interim "place hurts on y0.3" came from the first tasks only (task-major order); on all 10 tasks
  y0.3/place is +.05..+.07, and place hurts on x0.3 instead (all -.11, k5-9 -.10; k2 +.01).
- [2026-12-03 22:40] exp20 transport / td20 shared runs (65936377, 65936397) reach their 5 h limit with ~19-22 of 40
  conditions; continuations e20-rm-transport-sh2 66001408 / e20-rm-td20-sh2 66001456 (afterany, 7 h) resume them.
  The other session's afterok replicates (65938985, 65939024) will not start (afterok unmet); left untouched.
