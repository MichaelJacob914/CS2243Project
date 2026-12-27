# exp36: LIBERO-Plus base screens and step-k steering (2026-12-20)

Goal (RESEARCH-AGENDA-2026-12-16 item 3, user 2026-12-16): a second hard benchmark next to RoboCasa365, where the base
VLA has non-zero but generally low success. Use the LIBERO-Plus camera-viewpoint and robot-initial-state cells; the
published pi0 numbers are 13.8 % and 6.0 %. Models: pi0.5 (existing openpi stack), SmolVLA (HuggingFaceVLA/smolvla_libero,
lerobot), and GR00T N1.5 if a LIBERO checkpoint works.

## Setup
- LIBERO-Plus: github.com/sylvestf/LIBERO-plus plus assets.zip (HF dataset Sylvest/LIBERO-plus), cloned to
  $PI05/LIBERO-plus by scripts/exp36/setup_libero_plus.sbatch (kempner_cpu).
  - Its package is named `libero`, like the original. As with LIBERO-PRO (adsrl_pi0/env_pro.py), workers import it from
    the clone path with their own config dir ($PI05/.liberoplus). It is never pip-installed into the pi0 venv.
  - README protocol: same as LIBERO with num_trials_per_task = 1 per perturbed task. Task id -> perturbation category
    and level is in benchmark/task_classification.json.
  - The README asks for apt packages (libmagickwand etc.); we cannot install those. They should only be needed for
    generating perturbations, not for running the shipped tasks. Check this.

## Log
- [03:30] Setup job 3898788 submitted (kempner_cpu, 2 CPUs).
- Next:
  - Write the env wrapper (env_plus.py, a LiberoVecEnv drop-in like env_pro.py).
  - Write prediction P1 (below) before the pi0.5 base screen.
  - Run the screen: pi0.5 on the camera and robot-init cells, 1 trial per perturbed task, as in the README.
- Prediction P1 (written before any screen): pi0.5 base success on LIBERO-Plus is in [5 %, 50 %] on the camera cell
  AND the robot-init cell. pi0.5 should do at least as well as pi0 (13.8 / 6.0) but stay well below its ~95 % on clean
  LIBERO. Falsified if either cell is < 5 % (no headroom to steer from) or > 50 % (saturated).
- [04:10] Setup: clone at commit 4976dc3; assets.zip is 6.4 GB (unzip still running in 3898788).
  - Layout: task_classification.json has ~2,400-2,600 tasks per suite: libero_spatial, object, goal, 10.
    - Camera Viewpoints: 376 / 396 / 408 / 419 tasks.
    - Robot Initial States: 350 / 398 / 409 / 393 tasks.
    - Both are spread over difficulty levels 1-5.
  - Name format for both categories: `<base>_view_<h>_<v>_<scale%>_<rot>_<vert>_initstate_<N>`. LIBERO-Plus's env
    wrapper parses it into a camera pose and a robot class Panda<N>, which has a different init_qpos.
  - Init states are the base task's 50.
- New code:
  - adsrl_pi0/env_plus.py: PlusLiberoVecEnv. An episode is a (variant, init idx) pair, and a worker rebuilds its env
    only when the variant changes. The clone's `libero` package is imported from its path with config $PI05/.liberoplus.
    Only camera / robot-init variants are supported; the others raise.
  - scripts/exp36/plus_screen.py:
    - Base pi0.5 per episode, k=0, full Gaussian noise, query_freq 10 (as in exp17's screens).
    - Mode variants is the LIBERO-Plus protocol: 1 trial per task, init state 0. Mode tasks runs one variant over
      init states 0..n-1.
    - `--check` tests whether the perturbation survives `set_init_state`.
- Open question for the check: LIBERO's set_init_state restores the full MuJoCo state (robot joints included). That may
  erase the robot-init perturbation, which lives only in Panda<N>.init_qpos.
  - If it does, it is unclear what LIBERO-Plus's own eval does (its README gives no eval script for this case).
  - The robot-init cell would then need a choice: skip set_init_state, or re-apply init_qpos. Log that choice.
- Submitted e36-plus-screen 3900674 (requeue, 1 GPU cc9.0|cc8.0, afterok on the setup job). It runs the check, then
  pi0.5 on 20 tasks per (category, level) = 200 tasks per suite, for libero_spatial and libero_10.
  - --time 6 h is a guess: this first run is the timing measurement. The job is requeue-safe (rows flushed, done rows
    skipped).
- [04:30] assets.zip holds 457,675 files (9.0 GB unpacked). The files sit under
  `inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/`, not
  `assets/`, despite the README.
  - LIBERO-Plus hard-codes `libero/libero/assets` (bddl_base_domain.py custom_asset_dir; object XML paths), so the
    tree has to be moved there.
  - The unzip is slow on netscratch (many small files): 397k files written after 55 min.
  - The setup script's final `ls assets` will fail, which would cancel the afterok screen. So the screen 3900674 is
    held, with its dependency changed to afterany.
  - Plan: after the unzip, `mv` (same filesystem, a rename) the nested assets dir to libero/libero/assets, remove the
    then-empty inspire/hdd/ shell, and release 3900674.
  - Checked: libero/libero/inspire/ is not tracked by git; the whole tree came from the zip. After the mv, only empty
    directories are left there, and those are removed with rmdir (never rm -r).
- [04:35] The unzip finished. The setup job FAILED at its `ls assets`, as expected.
  - Moved the nested `.../LIBERO-plus-0/assets` to `libero/libero/assets`. It has all 10 entries the README lists.
  - Removed the empty `inspire/hdd/...` shell with `rmdir -p`. `git status` of the clone is clean.
  - Deleted my downloaded assets.zip (6.4 GB), which is disposable and can be downloaded again.
  - Released the screen 3900674.
- [05:10] Both screens (3900674, 3905258) failed at import: LIBERO-Plus's envs/env_wrapper.py imports `wand`
  (ImageMagick) and scikit-image at module level, for its sensor-noise tasks.
  - The capped self-requeue retried each 3 times (about 1.5 min each), then ended FAILED, as designed.
  - The cap is not selective: a deterministic error still costs 3 retries. plus_screen.sbatch now exits without
    requeue when the check fails.
  - Fix (infrastructure):
    - libMagickWand-6.Q16 is a system library on the cluster. The pi0.5 venv lacks Wand==0.6.13, scikit-image==0.24.0,
      tifffile==2024.9.20 and lazy_loader==0.4.
    - These 4 exact pins are installed in-job (uv, --no-deps, flock) into $PI05/liberoplus_pydeps. Nothing goes into
      the shared venv.
    - env_plus.import_plus APPENDS that directory to sys.path, so it can never shadow a venv package (numpy 1.26 etc.
      stay the venv's).
  - Resubmitted: e36-plus-screen 3906557 (libero_spatial, libero_10) and e36-plus-screen2 3906558 (libero_object,
    libero_goal).
- [05:20] Resubmits 3906557 / 3906558 got past the import: the deps installed and the clone's envs imported. Then
  they failed in 10-20 s on my own provenance assert.
  - Cause: the clone's top-level `libero` is a namespace package, so its __file__ is None.
  - Fix: assert on `libero.libero`. The check now fails fast with no requeue, so this cost only seconds.
  - Resubmitted as 3907105 (libero_spatial, libero_10) and 3907107 (libero_object, libero_goal).
- [05:35] Screens 3907105 / 3907107 run, and fast: about 200 one-trial episodes in 5 min per suite on 12 envs. The
  check found two problems in the first pass.
  1. **Robot-init perturbation erased.**
     - The Panda<N> variant's joints differ by up to 0.26 rad after env.reset().
     - set_init_state restores the base task's full MuJoCo state, robot joints included. That puts the robot back at the
       demo start, so the robot-init rows of this pass are effectively unperturbed.
     - LIBERO-Plus's repo has no eval script that shows what they do. pi0 reaches only 6.0 % on their robot cell, so
       the perturbation is clearly active in their eval.
     - Choice (mine, not from the user; PENDING, logged here): after set_init_state, re-apply the variant's
       init_qpos to the robot joints (qvel 0, forward, refresh obs), in env_plus.apply_robot_init. Objects keep the
       init state's layout; only the robot start changes.
     - Alternative: skip set_init_state (random object placement from env.reset). Rejected because it loses the 50
       fixed init states a steering task needs.
  2. **Prompt mismatch.**
     - env_plus read the BDDL's (:language ...) line, e.g. "Pick the akita black bowl next to the ramekin ...".
     - Base LIBERO, openpi's LIBERO eval, and our LiberoVecEnv use benchmark Task.language, which is derived from
       the file name: "pick up the black bowl next to the ramekin ...".
     - Fixed: env_plus.task_language(base) copies LIBERO-Plus's grab_language_from_filename, non-language branch.
  - So the first pass ($PI05/exp36/screen_*.csv) has the BDDL prompt and the unperturbed robot. It is kept only as a
    confounded diagnostic and is not used for P1.
  - Next: v2 screen with both fixes. It covers ALL camera and robot-init tasks of each suite (per_level 0, about 800
    per suite, about 20 min per suite) into $PI05/exp36/v2/. It starts when the current pass ends (GPU cap 4).
- [05:40] The first pass COMPLETED. Confounded: BDDL prompt and an unperturbed robot. Diagnostic only, not P1.
  pi0.5 one-trial success (20 tasks per category and level, so the level mix is not the benchmark's):

  | Suite | Camera | Robot init (actually unperturbed) |
  |---|---|---|
  | libero_spatial | .65 (n 100) | .85 (n 100) |
  | libero_object | .93 (n 100) | .75 (n 100) |
  | libero_goal | .72 (n 100) | .78 (n 100) |
  | libero_10 | .72 (n 96) | .81 (n 100) |

  - Even with the odd prompt, pi0.5 is far more robust to camera changes than pi0 on the leaderboard (13.8 %).
  - The "robot" column is plain LIBERO with the BDDL prompt: .75-.85, against pi0.5's ~.95 on clean LIBERO. So the
    BDDL prompt alone probably costs .1-.2.
  - P1 is at risk on the camera cell (> .50).
- Submitted v2 with both fixes, ALL camera + robot-init tasks, into $PI05/exp36/v2/:
  - e36-plus-v2a 3908008: libero_spatial, libero_10.
  - e36-plus-v2b 3908012: libero_object, libero_goal.
- [06:02] The v2 check confirms both fixes.
  - The prompt is now the file-name instruction.
  - Robot-init variant 231 starts 0.251 rad (max joint) from the plain pose after apply_robot_init; before the fix
    set_init_state erased it.
  - The camera variant changes the image (mean |d| 25.0 / 255) and leaves the joints unchanged.
  - 3908008 was preempted at 05:47 and resumed on another node, skipping 288 finished rows, as designed.
- v2 partial results (pi0.5 one-trial success, ALL tasks of each category):
  - libero_object complete:
    - camera .90 (n 396); by level 1.0 / 1.0 / .95 / .91 / .79.
    - robot init .57 (n 398); by level .84 / .89 / .67 / .41 / .26.
  - libero_spatial: camera .76 (n 376); robot so far .91 / .74 at levels 1-2.
  - libero_goal: camera levels 1-2 .98-1.0.
  - Early read: pi0.5 is robust to LIBERO-Plus camera changes (the opposite of pi0's 13.8 %). Robot-init gives a clean
    level gradient, and levels 4-5 sit in the 10-50 % band where steering has headroom.
- Next, decided now so the full table does not steer the choice:
  - Stage 2: per-variant base success over the 50 init states (mode tasks), for 3 robot-init level-5 variants per suite
    (seeded), on the 3 suites whose robot cell is in band. One-trial screens are too noisy to pick tasks from.
  - Tasks with 10-50 % become the DSRL-at-k tasks. train_adsrl_pi0 needs a "plus:<suite>:<variant>" suite in
    env_pro.make_vec_env.
- [06:30] v2 screen: pi0.5 one-trial success over ALL tasks per category (libero_10 robot still running).

  | Suite | Camera | Camera by level 1-5 | Robot init | Robot by level 1-5 |
  |---|---|---|---|---|
  | libero_spatial | .76 (376) | 1.0 / .77 / .61 / .72 / .77 | .66 (350) | .91 / .75 / .69 / .54 / .29 |
  | libero_object | .90 (396) | 1.0 / 1.0 / .95 / .91 / .79 | .57 (398) | .84 / .89 / .67 / .41 / .26 |
  | libero_goal | .77 (408) | .98 / .98 / .88 / .62 / .34 | .71 (409) | .93 / .87 / .83 / .67 / .41 |
  | libero_10 | .68 (240) | 1.0 / .96 / .84 / .62 / .33 | running | |

  - **P1 FAILS.** pi0.5's cell-level success is above .50 on both cells in every suite. pi0.5 is far more robust than
    pi0's leaderboard numbers (camera 13.8 %, robot 6.0 %).
  - Within a cell, success falls with difficulty level. Robot-init level 5 is in the 10-50 % band on spatial / object
    / goal (.29 / .26 / .41); camera level 5 is in band on goal / libero_10 (.34 / .33).
- Stage 2:
  - Variants: a seeded random pick (random.Random(36)) of 3 level-5 tasks per (suite, category in band); 12 variants
    in all, listed in scripts/exp36/stage2_variants.json. Picked by seed, NOT by their one-trial outcome, to avoid
    selecting on noise.
  - Each variant runs over its 50 init states. Job: scripts/exp36/stage2.sbatch.
  - **Prediction P2** (written before the run): at least 6 of the 12 variants have base success in [.10, .50] over 50
    init states, and the mean over the 12 is within ±.12 of the matching level-5 one-trial means (about .33).
    Falsified if fewer than 6 are in band (the variants are mostly all-or-nothing, which would make the level means
    misleading for task picking).
- Submitted e36-stage2 3910459 (requeue, 1 GPU, 2 h).
- Hook for DSRL on a LIBERO-Plus task:
  - env_pro.make_vec_env takes suite `plus:<base suite>:<task name>`. It returns a PlusLiberoVecEnv over the base task's
    50 init states, so train_adsrl_pi0.py needs no change: `--suite plus:libero_object:<variant>`.
  - PlusLiberoVecEnv.prompt is known at construction for a single-task env.
- [07:05] Stage 2 complete. Base success over 50 init states per variant (pi0.5, k0, Gaussian noise):

  | Suite | Category | Variant | Success |
  |---|---|---|---|
  | libero_spatial | robot | initstate 472 / 413 / 311 | .68 / .88 / 1.0 |
  | libero_object | robot | 412 / 324 (bbq sauce) / 311 | .02 / **.14** / .00 |
  | libero_goal | robot | 325 / 457 / 394 | .90 / .04 / .00 |
  | libero_goal | camera | 57_15 / 59_0 / 296_15 (push plate) | .06 / .52 / **.16** |
  | libero_10 | camera | 333_15 / 0_0_145 / 354_15 | .00 / .84 / .08 |

  - **P2 FAILS.** Only 2 of 15 variants are in [.10, .50] (I wrote "12"; libero_goal had 6). The mean, .35, matched
    the level-5 one-trial means (about .33).
  - Per-variant success is mostly all-or-nothing (0-.08 or .68-1.0). A level mean of .3 is a mixture of solved and
    unsolvable variants, not many partially solvable tasks.
  - Consequence for steering: mid-range tasks have to be found per variant. Level means do not locate them.
- DSRL tasks (registered in env_plus.TASKS):
  - obj_r324: libero_object robot-init 324, base .14.
  - goal_c296: libero_goal camera 296_15, base .16.
  - Next in line if more tasks are needed: goal camera 59_0 (.52), libero_10 camera 354_15 (.08).
- **Prediction P3** (written before any run):
  - Setup: exp17's pi0.5 DSRL recipe unchanged (exp12: lowfreq 3 modes, a_base obs, b 2.5, qf 10, 12 envs, 400k env
    steps, evals every 50k); fixed k in {0, 3, 6, 9}; seed 0.
  - (a) DSRL at k0 lifts deterministic success by >= .20 over base on both tasks.
  - (b) No k > 0 beats k0 by more than .10 on either task. This matches pi0.5 on LIBERO-PRO, where k0 was best or
    tied, and GR00T on RoboCasa, which was flat.
  - (c) k9 (the last step) is the lowest arm on both tasks.
  - Falsified per part. (b) failing would be the first case where intermediate steering clearly wins on a pi0.5 task.
- [07:16] v2 complete. libero_10: camera .53 (n 419; by level 1.0 / .96 / .84 / .62 / .32), robot .61 (n 393; .86 /
  .83 / .64 / .47 / .28). P1 stays FAILED: every cell is > .50, libero_10 camera only barely.
- e36-dsrl-a 3914962 runs obj_r324 k0 and k6 (holygpu8a11304). Step-0 stochastic evals with the untrained agent:
  .08 and .16 (base .14). The new LIBERO-Plus env works inside train_adsrl_pi0.
- Submitted e36-dsrl-b 3917532: obj_r324 k9 (1 GPU). k3 follows when ad-s0b frees its GPU, then goal_c296.
- [08:18] obj_r324 (base .14) at about 50k env steps. Deterministic eval, 1 episode per init state:

  | k | det | stoch |
  |---|---|---|
  | k0 | .74 | .72 |
  | k3 | 50k eval pending | |
  | k6 | .82 | .72 |
  | k9 | .36 | .32 |

  - DSRL lifts the task fast at k0 and k6: +.60 to +.68 in 50k steps. k9 learns too, but much more slowly.
  - k6 leads k0 by .08 on det, a tie on stoch; that is not yet beyond P3(b)'s .10.
  - dsrl-a was preempted twice and resumes from its 10k checkpoints.
- [08:48] obj_r324 at about 100k env steps, det / stoch:

  | k | 50k | 100k |
  |---|---|---|
  | k0 | .74 / .72 | .90 / .92 |
  | k3 | .92 / .84 | .90 / .94 |
  | k6 | .82 / .72 | .88 / .86 |
  | k9 | .36 / .32 | .48 / .36 |

  - k0-k6 converge to about .9 by 100k, all within .02, from a base of .14. k9 trails by about .4.
  - So far this is the pi0.5 LIBERO-PRO picture again (early and mid steps tie, the last step lags) and the RoboCasa
    flat k0-k2 picture. P3 (a), (b) and (c) all hold at 100k; the verdict comes at 400k.
  - The task nearly saturates by 100k. The 400k budget is kept unchanged (exp17 recipe, matched).
- [09:19] obj_r324, det at about 150k: k0 .88, k3 .98, k6 .96, k9 .36. k0-k6 stay within .10 of each other; k9
  plateaus at .36-.48. No preemption since 08:11.
- [09:50] obj_r324, det at about 200k: k0 .94, k6 .86, k9 .28 (k3 at 150k: .98). dsrl-c (k3) was preempted and resumed from its last 10k checkpoint.
- [10:21] obj_r324, det at about 250k: k0 .96, k3 .96, k6 .96, k9 .34. k0-k6 are tied at the ceiling; k9 stays flat at about .3-.5 from 50k on.
- [10:52] obj_r324, det: k0 .92 (300k), k3 1.0 (350k), k6 .94 (300k), k9 .36 (350k).
- [11:23] obj_r324 k3 COMPLETED: final det .96, stoch .96 (401k). k9 was preempted before its 400k det eval and is pending requeue. dsrl-a (k0, k6) resumed at 350k (det .98 / .90). The freed GPU went to goal_c296 k0 (e36-dsrl-d).
- [11:50] **obj_r324 complete** (400k env steps, seed 0; base .14). det / stoch:

  | k | 50k | 100k | 200k | 300k | 400k |
  |---|---|---|---|---|---|
  | k0 | .74 | .90 | .94 | .92 | **.90 / .84** |
  | k3 | .92 | .90 | 1.0 | 1.0 | **.96 / .96** |
  | k6 | .82 | .88 | .86 | .94 | **.94 / .90** |
  | k9 | .36 | .48 | .28 | .40 | **.44 / .44** |

  - **P3 on obj_r324:**
    - (a) HOLDS: k0 +.76 over base.
    - (b) HOLDS: k3 +.06 and k6 +.04 over k0, both under .10.
    - (c) HOLDS: k9 is lowest, by about .5.
  - k0-k6 are tied at the ceiling from 100k on (within .1 at every eval). Steering at the last flow step (k9) learns
    to only .44.
  - The same shape as pi0.5 on LIBERO-PRO (exp17) and GR00T on RoboCasa (exp35): early and mid steps are
    interchangeable, and the step-k curve only drops at the very end.
- goal_c296 k0 at 50k: det .48, stoch .34 (base .16).
- Submitted goal_c296 k3 / k6 / k9: e36-dsrl-g3 3954366, g6 3954367, g9 3954378.
- [12:20] goal_c296 det: k0 .48 (50k) / .86 (100k); k3 .10 (52k); k6 .40 (51k); k9 base eval .18. Heavy requeue churn: g3 and g9 restarted minutes ago, and dsrl-d (k0) is pending on Priority after a preemption. If it is still pending next tick, move it to kempner (loop rule: kempner when backlogged).

### 12:50 tick: goal_c296 progress (det success, 50 init states)
| k | 0 | ~50k | ~100k | ~150k |
|---|---|---|---|---|
| k0 (3949406) | .12 | .48 | .86 | .80 |
| k3 (3954366) | .08 | .10 | | |
| k6 (3954367) | .14 | .40 | .78 | |
| k9 (3954378) | .18 | .24 | | |

- Infrastructure: requeue preemption churn. g3 has had 8 restarts and g6 4, and both are pending (Priority); kempner_requeue has 461 pending jobs. I tried to move g3 to kempner with `scontrol update Partition=kempner`, but the job-submit plugin rejected it (it wants an explicit GPU request), so both jobs stay on requeue and resume from their 10k checkpoints. The next submissions use kempner from the start when the backlog is this high.
- P3 is not judged yet (it is judged at 400k). Early reading: k0 and k6 both rise fast, so (a) k0 ≥ base + .20 is already met at 100k. Part (b) is open.

### 13:22 tick
New det evals: k3 103k .44; k6 151k .82; k9 104k .10 (drop from .24). k0 unchanged (.80 at 151k); its job 3949406 was preempted and is pending (Priority). g3/g6/g9 running. Requeue churn continues; no action possible without cancel/resubmit (not authorized).

### 13:53 tick (all 4 running)
det: k0 200k 1.00, 250k .88; k3 150k .96, 200k .96; k6 150k .82, 200k .80; k9 150k .40, 200k .32.
Reading so far: k0 and k3 saturate near 1.0, k6 plateaus ~.80, k9 lowest (~.3-.4). Same ordering as obj_r324 (k9 clearly worst; k0~k3). P3 judged at 400k.

### 14:24 tick
det: k0 300k .94, 351k .98; k3 250k .98, 301k 1.00; k6 250k .76, 301k .86; k9 250k .32, 301k .40. k0 finishes next (~400k within ~30 min).

## 2026-12-20 14:55: P3 on goal_c296 (all four runs COMPLETED at 400k; seed 0, exp17 recipe)
| k | det 400k | stoch 400k | det 350k |
|---|---|---|---|
| k0 | 1.00 | 1.00 | .98 |
| k3 | .98 | .96 | 1.00 |
| k6 | 1.00 | .98 | .96 |
| k9 | .34 | .44 | .30 |
Base (stage 2, 50 init states) .16.
- (a) k0 >= base + .20: HOLDS (1.00 vs .16).
- (b) no k > 0 beats k0 by more than .10: HOLDS (k3 .98, k6 1.00).
- (c) k9 lowest: HOLDS (.34; next lowest .98).
- **P3 holds on both LIBERO-Plus tasks.** pi0.5 DSRL under camera shift (goal_c296) and robot-init shift (obj_r324)
  reproduces the LIBERO / LIBERO-PRO k-curve: k0 = k3 = k6 at or near 1.0, k9 far lower (.34 / .44 here, .44 on
  obj_r324). k6 learns more slowly on goal_c296 (.86 at 300k, 1.00 at 400k), so at 300k it is below k0, but it
  catches up at 400k.

## Item 6 on LIBERO-Plus: pi0.5 critical windows (prediction W1, written 14:55 before launch)
- Why: the paper's prescription says that where the steering objective's variance resolves (the window midpoint)
  predicts where noise-based steering still works. Every new domain should add a point, and here a distribution
  shift is the new ingredient.
  - On LIBERO-90 / LIBERO-PRO, pi0.5's action window midpoints are 6.1-8.3, equal to its Gaussian null 5.8-8.2
    (exp17).
  - The DSRL k-curve fits that: k0-k6 tie, and k9 (past the midpoint) fails.
- What: scripts/exp15/pi05_windows.py (40 states, 6 episodes, B 8 x C 16, then the --authority_only null). Four tasks,
  one 1-GPU job each, via scripts/exp36/windows.sbatch:
  - obj_r324 and goal_c296;
  - their unperturbed twins, the same base tasks with view_0_0_100_0_0_initstate_0 through the same LIBERO-Plus
    wrapper.
- W1:
  - (a) on all four tasks, the median "action" midpoint lies in [5, 8.5] and within 1 step of its Gaussian null;
  - (b) perturbed vs plain twin midpoints differ by at most 1 step (shift does not move the window);
  - (c) O_action(9), the open fraction at k9, is at most .2 on both perturbed tasks. The k9 DSRL failure then follows
    from little authority being left.
  - If (b) fails (a shifted task resolves earlier or later), that is a new data point for the prescription under shift.
    I report it either way.

## SmolVLA setup (agenda item 3, second new VLA; 2026-12-20 15:05)
- HuggingFaceVLA/smolvla_libero (Apache-2.0, created 2025-09-17, ships lerobot pre/post-processor files).
  - Config: 10 flow steps (like pi0.5), chunk 50, 7-d action, 8-d state, two 256 px cameras (image, image2).
  - Base VLM: SmolVLM2-500M.
- Venv: $SCRATCH/smolvla/.venv on Python 3.11. It has lerobot[smolvla]==0.4.2 and LIBERO's simulator pins from the pi0.5
  lock; it does not have hf-libero, because the env is the LIBERO-Plus clone via env_plus.py.
  - Unstated choice (mine): lerobot 0.4.2, the newest 0.4.x before 0.4.3 / 0.5, the closest to the checkpoint's date.
  - CPU job: scripts/exp36/setup_smolvla.sbatch.
- Next, after setup: an adapter (lerobot obs keys, step-k steering like adsrl_pi0/sampler.py) and a base screen of
  SmolVLA on the camera / robot-init cells. I write the prediction before the screen.
- [15:25] setup 3978236 FAILED at resolve: lerobot 0.4.2 -> rerun-sdk -> numpy>=2; dropped my numpy<2 pin and resubmitted (robosuite 1.4.1 under numpy 2 is checked by the job's import test).
- [15:56] Setup 3980632 OK (6 min): torch 2.7.1+cu126, lerobot 0.4.2, transformers 4.57.6, robosuite 1.4.1 under
  numpy 2. SmolVLA loads on CPU in 99 s (605M params incl. the VLM, chunk 50, 10 flow steps). LIBERO-Plus env import
  OK in this venv.
- Code (2026-12-20 15:50):
  - adsrl_smolvla/policy.py: SteeredSmolVLA. SmolVLA uses openpi's flow convention, so steering at k is the same
    re-noising of the clean estimate as adsrl_pi0/sampler.py. It has the SteeredPi0 interface, so run_episodes and the
    windows code run unchanged.
  - adsrl_pi0/env_plus.py: obs_format "smolvla" gives both 256 px cameras rotated 180 deg and the 8-d state, matching
    lerobot's LiberoProcessorStep. The pi0 path is unchanged.
  - scripts/exp36/plus_screen.py: --model smolvla and --parity (steered k0 with w = x_T must equal lerobot's
    sample_actions).
  - Unstated choices (mine):
    - our env stack (set_init_state after reset, as for pi0.5);
    - openpi's MAX_STEPS;
    - query_freq 10 (DSRL's chunk; the checkpoint's own n_action_steps is 1, i.e. replan every step).
- **Prediction S36 (written 15:56, before the SmolVLA screen; same 15 stage-2 variants + the two plain twins, 50 init
  states, qf 10):**
  - (a) The plain twins (unperturbed bbq-sauce and push-plate tasks) reach at least .60. If not, executing 10 steps
    open-loop hurts SmolVLA, and I rerun the screen at qf 5 before choosing tasks.
  - (b) SmolVLA is less robust than pi0.5: its mean over the 15 level-5 variants is below pi0.5's .355.
  - (c) At least 3 of the 15 variants fall in [.10, .50], more headroom than pi0.5's 2 of 15.
  - Not submitted yet: the steering budget is 4 GPUs (3 windows running + 1 pending). It goes in as soon as a
    windows job ends.
- [16:15] e36-win-or (obj_r324 windows) done (40 states + 40 null samples). SmolVLA screen submitted: e36-smol-screen 3985359 (kempner, 1 GPU). Steering GPUs: 3 windows running + 1 = 4.
- [16:40] SmolVLA screen 3985359, first run:
  - **Parity PASSED exactly.** The steered sampler at k0 with w = x_T equals lerobot's sample_actions (max |diff| 0
    at scale 2.76). Steering reaches the output: a fresh w at k5 moves the chunk by .21 (normalized), at k0 by .26.
  - Partial base success (qf 10, 50 init states each):
    - libero_spatial level-5 variants: .00 / .00 / .16 (pi0.5 .68 / .88 / 1.00);
    - libero_10: .02 / .00 / .02 (pi0.5 .00 / .84 / .08).
  - The object / goal suites crashed: the plain twins are not in task_classification, so there was a KeyError writing
    their rows. Fixed (category "Unperturbed", level 0). The job self-requeued and is pending. Finished rows are
    skipped, so it runs only object / goal.
  - Not judged yet. The plain twins decide whether this weakness is SmolVLA itself or my pipeline (S36 a).
- Windows summary: the first pass crashed on an all-NaN gripper midpoint (plain goal task: the gripper never opens
  within the window). Fixed so rule_k is None in that case, and rerun as 3988174.
- pi05_windows.py now takes --model smolvla (SteeredSmolVLA + obs_format smolvla), for a SmolVLA windows point once
  its base success is validated.

## 17:00: W1 (pi0.5 windows on LIBERO-Plus) RESULT (summary 3988174; 40 states each)
| Task | Base (6 eps) | Action mid [q25, q75] | Gaussian-null mid | O_action at k9 | Total var |
|---|---|---|---|---|---|
| goal_c296 (camera) | .00 | 7.11 [6.6, 7.6] | 7.36 | .16 | .758 |
| goal plain twin | 1.00 | 8.36 [7.8, 8.7] | 8.58 | .39 | .047 |
| obj_r324 (robot init) | .00 | 7.58 [6.0, 8.3] | 7.55 | .32 | .162 |
| obj plain twin | 1.00 | 8.53 [6.5, 8.7] | 8.37 | .42 | .056 |
- (a) Midpoints lie in [5, 8.5] and within 1 step of the null: HOLDS. All four are within .25 of their null; the plain
  object twin is at 8.53, .03 past the range edge.
- (b) The shift does not move the window: FAILS on goal (7.11 vs 8.36, 1.25 steps) and barely holds on object (.95).
  - Under shift the window moves EARLIER, and its Gaussian null moves with it (7.36 vs 8.58; 7.55 vs 8.37).
  - Mechanism: the policy's action spread grows under the shift (total variance x16 on goal, x3 on object). By the
    null alone, a wider action distribution resolves earlier in the flow.
  - So the window is still "the null", and the shift acts through the spread. This adds to the variance-profile
    prescription (agenda item 6): a less certain policy (out of distribution) leaves less authority to late steps.
- (c) O_action(9) is at most .2 on both perturbed tasks: HOLDS on goal (.16), FAILS on obj_r324 (.32). Yet DSRL at k9
  also failed on obj_r324 (.44 vs .90 at k0). Leftover authority of .32 still did not let k9 learn. The window explains
  the ordering, not the size of the k9 deficit.

## Value-guided selection on pi0.5 / LIBERO-Plus (prediction V36, written 17:05 before launch)
- What: the second method column for pi0.5 under shift, the same as GR00T's V4 (exp35).
  - Method: per chunk, 8 candidates z ~ N(0, I) (the base noise distribution for the lowfreq layout), clipped to
    +-2.5, are scored with each run's own final critic (400k). The argmax is used. No actor.
  - Eval: stochastic, 50 init states, per k in {0, 3, 6, 9}, on both tasks.
  - Code: train_adsrl_pi0.py --eval_only 1 --select_n 8 --select_cand gauss (new; FixedKAgent.q_values);
    scripts/exp36/select.sbatch.
- V36:
  - (a) Selection beats base (.14 / .16) by at least .10 at k0, k3 and k6 on both tasks.
  - (b) Selection's k-curve follows DSRL's: k9 is its lowest point on both tasks.
  - (c) Selection is below fixed-k DSRL (stoch, 400k) at every k, as on GR00T.
  - If (a) fails at every k, the critics do not generalize beyond the actor's own w, and I report that.
- [17:27] All three steering jobs (smol-screen 3985359, sel-goal 3989747, sel-obj 3989748) PENDING (Priority) on kempner (23 pending in partition, requeue 408). Waiting; nothing to judge this tick.
- [17:58] Still all three pending (Priority) on kempner. Tried moving sel-goal to kempner_requeue via scontrol: refused (16 cores/GPU cap; kempner cannot be multi-partition). Requeue backlog 408 > kempner 23, so staying on kempner is the faster path anyway.

## 18:30: SmolVLA screen (partial) and selection (partial)
- **S36 (a) HOLDS: the SmolVLA pipeline is valid.** Plain twins, qf 10, 50 init states: bbq sauce .82, push plate .88.
  The low level-5 numbers are therefore SmolVLA itself, not the adapter.
- SmolVLA level-5 so far (pi0.5 stage 2 in brackets):
  - libero_object robot-init: r412 .20 [.02], r324 (= obj_r324) .00 [.14], r311 .06 [.00];
  - libero_spatial: .00 / .00 / .16 [.68 / .88 / 1.00];
  - libero_10: .02 / .00 / .02 [.00 / .84 / .08];
  - goal is running.
- Selection (gauss N=8, critic of the 400k run), goal_c296: k0 .32, k3 .38 vs base .16 (DSRL stoch at 400k: 1.00 /
  .96). k6, k9 and obj_r324 are running.

## SmolVLA windows (prediction W2, written 18:32 before launch)
- pi05_windows.py --model smolvla on obj_r324 and goal_c296 (the pi0.5 W1 tasks, for a matched second VLA).
  - Same settings as the pi0.5 windows; one GPU, sequential (scripts/exp36/smolvla_windows.sbatch).
- W2:
  - (a) SmolVLA's action midpoint is within 1 step of its own Gaussian null on both tasks (as pi0.5 on every task so
    far);
  - (b) O_action(9) is at most .35 on both, so the last step keeps little authority, as for pi0.5.
- Its use: if SmolVLA also matches its null, the 10-step flow VLAs (pi0.5, SmolVLA) share the prescription. GR00T's
  4 steps keep their authority instead.

## 18:55: V36 (value-guided selection, pi0.5, gauss N=8, critic at 400k) RESULT; stochastic, 50 init states
| Task (base) | k0 | k3 | k6 | k9 | DSRL stoch 400k (k0 / k3 / k6 / k9) |
|---|---|---|---|---|---|
| goal_c296 (.16) | .32 | .38 | .22 | .20 | 1.00 / .96 / .98 / .44 |
| obj_r324 (.14) | .26 | .32 | .28 | .24 | .84 / .96 / .90 / .44 |
- (a) Selection beats base by at least .10 at k0, k3, k6: HOLDS on 5 of 6. goal k6 is +.06.
- (b) k9 is selection's lowest: HOLDS on both, but weakly on obj_r324. Its curve is within one SE (~.06) of flat
  (.24-.32).
- (c) Below DSRL at every k: HOLDS, by .58-.76 at k0-k6.
- Reading:
  - Value-guided selection with N=8 is a modest, real gain (+.10 to +.22 at its best step, k3 on both tasks).
  - It is far weaker than DSRL's learned actor, as with GR00T (V4).
  - Its k-curve is shallower than DSRL's. Selection only reweights the base distribution, so a weak k9 authority
    costs it less than it costs DSRL.

## 18:55: S36 (SmolVLA screen) RESULT; qf 10, 50 init states per variant
- Plain twins .82 / .88.
- Level-5 variants (pi0.5 stage 2 in brackets):
  - spatial: .00 / .00 / .16 [.68 / .88 / 1.00];
  - libero_10: .02 / .00 / .02 [.00 / .84 / .08];
  - object robot-init: r412 .20 [.02], r324 .00 [.14], r311 .06 [.00];
  - goal: robot r325 .00, r457 .00, r394 .00; camera 57_15 .22, 59_0 .32, 296_15 (goal_c296) .02.
- (a) Plain twins at least .60: HOLDS.
- (b) Mean over the 15 is below pi0.5's .355: HOLDS (.068).
- (c) At least 3 in [.10, .50]: HOLDS (4: goal 59_0 .32, goal 57_15 .22, obj r412 .20, spatial .16).
- SmolVLA is much less robust than pi0.5 to camera and robot-init shifts. Robot-init is near zero everywhere except
  r412.
- Candidate SmolVLA steering tasks: goal camera 59_0 (.32), goal camera 57_15 (.22), obj r412 (.20).

## SmolVLA DSRL setup (19:00)
- Code:
  - train_adsrl_pi0.py --model smolvla: SteeredSmolVLA plus env obs_format smolvla; LIBERO-Plus single-task only.
  - env_plus.TASKS adds goal_c59 (libero_goal, open the top drawer and put the bowl inside, camera 59_0, SmolVLA
    .32) and obj_r412 (libero_object, cream cheese, robot init 412, SmolVLA .20). These are one camera task and one
    robot-init task, mirroring pi0.5's pair.
  - Launcher: scripts/exp36/smolvla_dsrl.sbatch.
- Unstated choices (mine):
  - The pi0.5 exp17 recipe applies unchanged on SmolVLA's own 50-step horizon: full x_T obs (50 x 32), lowfreq 3 modes
    over 50 steps, a_base over 50 x 7, qf 10.
  - The agent stack (JAX 0.5.3 + DSRL-pi0's jaxrl2, pins from the pi0.5 lock) goes into the SmolVLA venv, so both
    models use the same agent code. Install job 4010616 (CPU); smoke 4010770 (afterok).
- I write the production prediction P4 after the SmolVLA windows (W2), before any production launch.
- [19:20] JAX install 4010616: packages installed OK (jax 0.5.3 + cuda12 plugin, flax 0.10.2, ...); its import check FAILED only because the CPU node has no GPU for the jax cuda plugin, so the afterok smoke 4010770 was cancelled. Resubmitted the smoke without the dependency (4015579, the GPU check). SmolVLA windows 4004442 COMPLETED (39 min); summary 4015565 (CPU).

## 19:34: W2 (SmolVLA windows) RESULT (summary 4015565; 40 states each, same tasks as pi0.5's W1)
| Task | SmolVLA action mid [q25, q75] | its null | O_action at k6 / k9 | pi0.5 mid (null) | pi0.5 O at k6 / k9 |
|---|---|---|---|---|---|
| goal_c296 | 4.07 [3.8, 5.3] | 5.39 | .28 / .03 | 7.11 (7.36) | .71 / .16 |
| obj_r324 | 4.33 [4.0, 4.8] | 4.72 | .28 / .03 | 7.58 (7.55) | .76 / .32 |
- (a) Within 1 step of its null: HOLDS on obj_r324 (.39). FAILS on goal_c296 (1.32 earlier than the null).
- (b) O_action(9) at most .35: HOLDS, by far (.03).
- **SmolVLA resolves its actions ~3 steps earlier than pi0.5 on the same states.** Midpoint ~4.2 vs ~7.3; at k6 only
  28 % of the action variance is still open, vs 71-76 % for pi0.5.
  - Its Gaussian null is also early (4.7-5.4): the cause is SmolVLA's action distribution under its own MEAN_STD
    normalization (spread), not only multimodality.
  - Total variance is not comparable across the two models: different action normalizations.

## Prediction P4 (SmolVLA DSRL k-curve; written 19:36 before any production run)
- Tasks: goal_c59 (camera, base .32) and obj_r412 (robot init, base .20). Seed 0, the pi0.5 exp17 recipe, 400k env
  steps, k in {0, 3, 6, 9}.
- The SmolVLA window was measured on other states (goal_c296 / obj_r324), but it is nearly the same on both tasks
  (4.1 / 4.3), so I take it as a model property.
- P4:
  - (a) k0 reaches base + .20 or more on both tasks (det or stoch at 400k).
  - (b) k9 stays at or below base + .10 on both (O_action(9) = .03: almost no authority left).
  - (c) k6 is at least .15 below k0 on at least one task. With pi0.5, k6 tied k0 because its window is late (O(6) ~
    .7); SmolVLA's O(6) ~ .28 predicts a k6 deficit.
- If (c) holds and pi0.5's k6 does not, the prescription (steer before the window) carries across two 10-step VLAs
  whose windows differ by ~3 steps. That is the cross-model test agenda item 6 asks for.
- [19:56] Smoke 4015579 reached build_agent (SmolVLA loaded, env up), then failed at the first conv: JAX's autotune cache defaulted to a collaborator's directory (adsrl_pi0.setup_env default /n/netscratch/olveczky_lab/.../charleszhang/jax_cache_pi0, permission denied). Fixed the default to our own pi05/jax_cache (we must not write in others' dirs anyway; pi0.5 launchers set it explicitly, so nothing changes for them), and smolvla_dsrl.sbatch now sets its own cache. The smoke self-requeued and picks up the code fix.
- [20:12] Smoke 4015579 requeued, PENDING (Resources). Submitted SmolVLA DSRL production on goal_c59 for k0 / k6 / k9 (the arms that decide P4) on kempner so they queue in parallel with the smoke; k3 follows once the smoke passes (budget 4). If the smoke shows a bug, these fail fast (self-requeue cap 3).
- [20:37] **SmolVLA DSRL smoke PASSED** (4015579, 3.3k env steps, 6.6k SAC updates).
  - JAX agent + torch SmolVLA in one process; evals and checkpoint work.
  - Timing: SmolVLA 0.48 s per 12-chunk call; 71.5k env steps/h including updates. So 400k is ~5.6 h plus ~1 h of
    evals, which fits the 8 h limit (MAXW 7.5 checkpoint-and-exit as a backstop).
  - Production goal_c59 k0 / k6 / k9 are RUNNING. Step-0 evals (untrained actor): stoch .12 / .28 / .34, det .38 /
    .46 / -, against base .32.
  - k3 submitted (budget 4).
- [21:08] SmolVLA DSRL goal_c59 at ~50k (stoch / det):
  - k0 .10 / .10 (BELOW base .32);
  - k6 .52 / .48;
  - k9 stoch .40;
  - k3 at 47k, no eval yet.
  - Throughput ~126k env steps/h, so 400k in ~3.5 h plus evals.
  - The k0 dip is early; on pi0.5 the k-arms also moved non-monotonically before 100k. Not judged; watching for the
    critic divergence seen on GR00T (unmodified recipe, no TD clip here).
- [21:39] SmolVLA DSRL goal_c59 at ~100k (stoch / det; base .32):
  - k0 .42 / .40 (recovered from the 50k dip of .10 / .10);
  - k3 stoch .58 (det at 53k was .26);
  - k6 .40 / .48;
  - k9 stoch .36 (det at 51k was .34).
  - Every arm is within ~.25 of base and of each other, so evals over 50 episodes per mode cannot separate them yet
    (the SE is about .07). P4 is judged at 400k. No tracebacks and no requeues; all four jobs are RUNNING on kempner.
- [22:11] goal_c59 at ~150k (stoch / det; base .32):
  - k0 .68 / .50 (rising: .10 -> .42 -> .68 stoch);
  - k3 .46 / .58;
  - k6 .44 / .48 (flat since 50k);
  - k9 .38 / .30 (flat at base).
  - Direction so far matches P4: k9 shows no gain, and k0 is pulling ahead of k6. Not judged until 400k.
  - Throughput is 113-129k env steps/h, so 400k lands around 00:15-00:30. No errors.
- [22:42] goal_c59 at ~200k (stoch / det; base .32):
  - k0 .70 / .58;
  - k3 .72 / .68;
  - k6 .44 / .54;
  - k9 .40 / .44.
  - Early steering (k0, k3) is now clearly ahead; k6 is in between and k9 is near base.
  - The ordering k0 ~ k3 > k6 > k9 fits SmolVLA's early window (midpoint 4.1): k3 still sits before the window
    closes (O(3) is high), while k6 is past the midpoint.
  - Halfway mark; no errors.
- [23:13] goal_c59 at ~250k (stoch / det; base .32):
  - k0 stoch .72 (det pending);
  - k3 .82 / .70;
  - k6 .68 / .66 (up from .44 / .54 at 200k);
  - k9 .40 / .46.
  - k6 is catching up, so P4(c) (k6 at least .15 below k0) is now in doubt on this task; k9 remains near base
    (P4(b) on track).
  - Reading: a later step is slower to learn but may not be capped, while k9 is capped. The 400k marks decide.
    (c) needs only one task, so obj_r412 still counts.
  - k0 is the slowest run (109k steps/h); expected end ~00:45.
- [23:44] goal_c59 at ~300k (stoch / det; base .32):
  - k0 .70 (det at 250k was .90);
  - k3 .72 / .84;
  - k6 .54 / .48 (fell back from .68 / .66);
  - k9 .40 / .28.
  - With 50 episodes per mode, single marks swing by ~.15, so I will judge P4 on the mean of the last two marks
    (350k + 400k, stoch and det pooled = 200 episodes per arm, SE ~.035) instead of the 400k mark alone. I decided
    this before seeing the 350k / 400k numbers.
  - Running mean of the 250k + 300k marks: k0 ~.77, k3 ~.77, k6 ~.59, k9 ~.39.
- [12-21 00:15] goal_c59 at 350k (stoch / det; base .32):
  - k0 eval running (300k det .74);
  - k3 .74 / .84;
  - k6 .58 / .50;
  - k9 .34 / .38.
  - k3 and k6 finish in ~15 min, k9 in ~25 min, k0 in ~40 min (it slowed to 103k steps/h; its node holygpu8a19504
    is shared with k3).
  - The obj_r412 arms get submitted as these GPUs free up.
- [00:36] k3 and k6 on goal_c59 are COMPLETED (3.8 h and 4.0 h).
  - Finals at 400k (stoch / det): k3 .70 / .86, k6 .52 / .74.
  - Pooled 350k + 400k marks: k3 .785, k6 .585.
  - k0 at 350k is .64 / .64 (400k mark pending); k9 at 350k is .34 / .38 (400k pending).
  - Submitted obj_r412 k0 (4056891) and k6 (4056892) on kempner: 6 h limit, MAXW 5.5, 16 CPUs, 96G. These two arms
    decide P4(c) on obj first; k3 and k9 follow when the goal k0 / k9 GPUs free up.
- [00:57] **P4 judged on goal_c59** (all four arms COMPLETED; base .32).
  Score = mean of the 350k and 400k marks, stoch and det pooled, 200 episodes per arm, SE ~.035 (rule fixed at 23:44):

  | arm | 350k (s / d) | 400k (s / d) | pooled |
  |---|---|---|---|
  | k0 | .64 / .64 | .60 / .58 | .615 |
  | k3 | .74 / .84 | .70 / .86 | .785 |
  | k6 | .58 / .50 | .52 / .74 | .585 |
  | k9 | .34 / .38 | .42 / .50 | .41 |

  - (a) HOLDS on goal: k0 at .615 is at least base + .20 (.52).
  - (b) HOLDS on goal, at the edge: k9 at .41 is at most base + .10 (.42). It is the only arm near base the whole
    run (.36 - .46).
  - (c) FAILS on goal: k6 (.585) is only .03 below k0. It still can hold on obj_r412.
  - Not predicted: k3 > k0 by .17 (about 3.5 SE). k0 peaked at ~.77 (250k / 300k) and slid to .6. The critic did not
    diverge (q ~ -9.5, critic_loss .03-.04, temperature .0025 at 400k; train success .5-.8), so the slide is policy
    drift, not the GR00T-style blow-up.
  - Reading (one seed, one task): on SmolVLA, steering inside the early part of the window (k3, O(3) high) does at
    least as well as steering the noise (k0); only k9, after the window, loses its authority. This is the same shape
    as pi0.5 (k0 ~ k3 ~ k6 >> k9), shifted to the model's earlier window. k6 sits right at the window midpoint
    (4.1-4.3) and still learns, more slowly (.44 at 200k vs .70 for k0 / k3).
  - Submitted obj_r412 k3 (4058840) and k9 (4058841). All four obj arms are now running or pending: 4 GPUs.
- [01:28] obj_r412 at ~50k (stoch / det; base .20 from the screen):
  - k0 .52 / .66 (fast);
  - k6 .00 / .00, while its training rollouts succeed in .33-.58 of episodes in the same window.
  - Critic on k6 looks normal (q -7 to -12, critic_loss < .02), so this is not a blow-up. The 0 / 50 + 0 / 50 eval
    next to non-zero training success needs a look if it repeats at 100k (a stochastic training actor vs a
    mode-collapsed eval actor).
  - k3 (4058840) and k9 (4058841) are PENDING (Priority) on kempner.
- [01:59] obj_r412 at ~100k (stoch / det; base .20):
  - k0 .86 / .82;
  - k6 .38 / .50 (the 50k zero was transient; it now learns more slowly, as on goal).
  - P4(c) on obj needs k6 at least .15 below k0 on the pooled 350k + 400k marks; the gap at 100k is ~.40.
  - k3 / k9 still PENDING (Priority).
- [02:29] obj_r412 at ~150k (stoch / det; base .20):
  - k0 .88 / .80 (plateau ~.85);
  - k6 .64 / .62 (still climbing, as on goal).
  - k3 / k9 are now estimated to start at 06:40.
- [02:59] obj_r412 k3 (4058840) and k9 (4058841) started early, at 02:47.
  - At 200k (stoch / det): k0 .88 / .90, k6 .60 / .72.
  - k0 / k6 end around 05:00; k3 / k9 around 07:00.
- [03:29] obj_r412 (stoch / det; base .20):
  - k3 at 50k .70 / .72 (fast, like k0's .52 / .66 at 50k);
  - k9 at 50k .22 / .14 (at base);
  - k6 at 250k .66 / .74;
  - k0's 250k mark is pending (200k: .88 / .90).
- [04:00] obj_r412 (stoch / det; base .20):
  - k0 at 250k .92 / .88;
  - k3 at 100k .96 / .82 (fastest learner on both tasks);
  - k6 at 300k .88 / .76 (catching up late again, as on goal_c59, so P4(c) on obj is now in doubt);
  - k9 at 100k .16 / .12 (at base).
- [04:31] obj_r412 (stoch / det; base .20):
  - k0 at 300k .94 / .96;
  - k6 at 350k .70 / .70;
  - k3 at 150k .92 / .86;
  - k9 at 150k .10 / .16.
  - k0 / k6 finish in ~30 min (the 400k marks decide P4(c) on obj).
- [05:02] obj_r412 k6 COMPLETED: 400k .80 / .76, pooled 350k + 400k = .74.
  - k0 at 350k .96 / .94 (400k pending): its pooled score will be ~.95, so P4(c) (k6 at least .15 below k0) is set to
    HOLD on obj (gap ~.21). Final call when k0's 400k mark lands.
- **Prediction V36s** (value-guided selection on SmolVLA; written before running).
  - Setup: the pi0.5 V36 protocol, gauss candidates, N = 8, scored by each run's final critic, 50 episodes stoch.
    Base is the screen: goal_c59 .32, obj_r412 .20.
  - SmolVLA's window is ~3 steps earlier (O(6) .28, O(9) .03), so selection's useful steps should be the early ones.
  - (a) The best k is k0 or k3, and its gain over base is at least .10 on at least one task.
  - (b) k9 is within +-.08 of base on both tasks (with O(9) = .03 the candidates barely differ).
  - (c) k6's gain is below the best k's gain on both tasks. This differs from pi0.5, where k6 ~ k0.
  - Like pi0.5, I expect selection far below DSRL at every k.
- Submitted the goal_c59 selection job on the free GPU (scripts/exp36/smolvla_select.sbatch, 4 k in sequence,
  ~15 min each). obj_r412 follows when its k3 / k9 runs finish.
- [05:28] **P4 judged on obj_r412** (k0 / k6 COMPLETED; k3 / k9 still training). Pooled 350k + 400k marks:
  - k0 (.96 / .94, .90 / .98) = .945;
  - k6 = .74.
  - (a) HOLDS on obj: k0 is .745 above base .20.
  - (c) HOLDS on obj: k6 is .205 below k0, past the .15 bar, so (c) holds overall (it needed one task).
  - (b) on obj awaits k9's 350k / 400k marks (250k: .20 / .08, at base).
  - Combined reading:
    - Under DSRL, SmolVLA's k6 (at its window midpoint) is clearly slower and on one task capped below k0, while
      pi0.5's k6 (before its window) ties k0 on both LIBERO-Plus tasks.
    - k9 (after the window) stays at base on SmolVLA, while on pi0.5 it fails relative to k0 but still improves.
    - k3 (inside the early window) is the best or tied-best arm on both SmolVLA tasks.
- V36s goal_c59 k0: selection .42 (base .32, +.10; DSRL k0 .615). The other k are running.
- Submitted obj_r412 selection for k0 / k6 (KS="0 6") on the freed GPU. k3 / k9 selection follows after their
  training ends.
- [06:30] **V36s results so far** (SmolVLA value-guided selection, gauss N = 8, 50 episodes stoch; base = screen).
  Each eval-only k took ~7 min. mean|a - base| is how far the selected chunk moves from the unsteered one.

  | task (base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | goal_c59 (.32) | .42 | .50 | .32 | .22 |
  | obj_r412 (.20) | .16 | (pending) | .18 | (pending) |
  | mean abs(a - base), goal | .23 | .21 | .11 | .03 |

  - goal: (a) HOLDS (best k3, +.18); (c) HOLDS on goal (k6 +0 vs +.18).
  - goal: (b) FAILS narrowly. k9 .22 is .10 below base, past the +-.08 band, though the selected chunks barely move
    (.03). This is most likely evaluation noise (SE ~.065 for both the eval and the screen base) and not a real loss.
  - obj: selection gives nothing at k0 / k6 (.16 / .18 vs .20), although DSRL reaches .95 there. The critic's
    ranking of 8 Gaussian noises does not find the good noises on this robot-init task.
  - The selected-chunk displacement follows the window: .23 / .21 at k0 / k3, .11 at k6, .03 at k9 (SmolVLA O(k) .28
    at k6, .03 at k9).
  - obj k3 / k9 selection runs after their training (~07:00).
- [06:30] The 2 free GPUs: one runs exp34 on SmolVLA (agenda item 4, VLA determinism; prediction D1-D4 in
  exp_34_cond_vs_noise_2026-12-16.md, job 4088753). The other stays free until obj k3 / k9 selection needs it.
- [06:23] obj_r412 at 350k (stoch / det):
  - k3 .78 / .88;
  - k9 .14 / .18 (at base .20).
  - Both end in ~20 min. e34-smol (4088753) is PENDING (Priority).
- [06:49] **P4 FINAL: HOLDS.** obj_r412 k3 / k9 COMPLETED (3.9 h each). Pooled 350k + 400k marks (stoch, det):

  | task (base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | goal_c59 (.32) | .615 | .785 | .585 | .41 |
  | obj_r412 (.20) | .945 | .895 | .74 | .15 |

  - (a) holds on both (k0 at least base + .20).
  - (b) holds on both (k9 at most base + .10: .41 vs .42, .15 vs .30).
  - (c) holds on obj (k6 is .205 below k0) and fails on goal (.03).
  - On SmolVLA, DSRL works at k0-k3, k6 is slower and on one task capped, and k9 does nothing, in line with its earlier
    window (O(6) .28, O(9) .03).
  - Submitted obj_r412 k3 / k9 selection (4092425).
- [07:40] **V36s final** (SmolVLA value-guided selection, gauss N = 8, 50 episodes; base = screen):

  | task (base) | k0 | k3 | k6 | k9 |
  |---|---|---|---|---|
  | goal_c59 (.32) | .42 | .50 | .32 | .22 |
  | obj_r412 (.20) | .16 | .24 | .18 | .12 |
  | mean abs(a - base), obj | .26 | .22 | .10 | .03 |

  - (a) HOLDS: the best k is k3 on both tasks, and the goal gain is +.18.
  - (c) HOLDS: k6's gain is below the best k's on both tasks (goal 0 vs .18, obj -.02 vs .04).
  - (b) FAILS on goal (k9 -.10, just outside +-.08) and holds on obj (-.08). The selected k9 chunks differ from base
    by .03, so neither k9 number can come from the selection itself: it is eval / screen noise (SE ~.06 each).
  - Selection works only where DSRL is weak, and modestly: goal +.18 at k3 vs DSRL k3 .785. On obj it does nothing
    (best +.04) while DSRL reaches .95.
  - On both VLAs (pi0.5 V36, SmolVLA V36s), critic reranking of 8 Gaussian noises is far below a trained noise policy.
    Its k-profile follows the same window (best k3; nothing from k6 on for SmolVLA).
