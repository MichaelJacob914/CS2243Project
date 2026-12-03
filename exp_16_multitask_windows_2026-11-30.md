# Experiment: Multi-task steering on hard LIBERO tasks: task similarity and how to pick the steering step
Status: Design (2026-11-30). Base screen running; nothing trained yet.

## Goal
exp15 found that one DSRL agent steering π0.5 learns three LIBERO-90 tasks as fast as three single-task agents, but
those tasks saturated quickly. This experiment asks, on harder tasks that do not saturate:
1. Does multi-task steering help or hurt per task, and does that depend on whether the tasks are **semantically
   similar** (same instruction template, e.g. "pick up the book and place it in the … compartment of the caddy") or
   **dissimilar** (different verbs/objects/scenes)?
2. How should the steering step be chosen with several tasks: **k = 0 for all**, **one shared window step** for all,
   a **per-task window step** precomputed from each task's critical window, or **adaptive k** (the agent picks k)?
3. (Cross-model) Are π0's windows like π0.5's (no early decision) or like the robomimic diffusion policies?

## Setup

### Base policy and recipe
π0.5 (openpi `pi05_libero`; not fine-tuned on LIBERO-90, so many LIBERO-90 tasks are hard). DSRL with Charles's
exp12 recipe (`scripts/exp15/slurm/pi05_train.sbatch`): query_freq 10, full x_T, low-frequency noise with 3 modes,
base-action input, action bound 2.5, 12 envs, deterministic eval on all 50 init states of each task.

### Step 1: base screen (job 64863368)
Plain π0.5, query_freq 10, 50 episodes, on the 17 LIBERO-90 tasks whose 20-episode exp11 base was 0.05–0.6:
0, 12, 13, 14, 18, 28, 35, 38, 53, 59, 60, 64, 69, 74, 77, 79, 82.

### Task selection rule (fixed before training)
- Eligible: 50-episode base success in [0.04, 0.50] (hard but with successes for RL to build on).
- Families by instruction template: book→caddy (74, 77, 79, 82), black bowl→plate (12, 13, 14), close drawer (0, 28),
  stove (18, 38), and single tasks (35 microwave, 53 juice→basket, 59 sauce→tray, 60 bowl→tray, 64 stack bowls,
  69 pudding left of plate).
- **Similar groups**: three eligible tasks from one family (one group per family that has three).
- **Dissimilar group**: three eligible tasks from three different families, using tasks that also appear in a similar
  group wherever possible, so each such task is compared with itself across the two groups; mean base matched to
  the similar groups within 0.1.

### Arms (per group, seed 0, 400k env steps per task = 1.2M per 3-task run)
| arm | steering step |
|---|---|
| k0 | 0 for every task (standard DSRL) |
| shared window k | floor(median over the group's tasks of the action-window midpoint) − 1, same for all tasks |
| per-task window k | floor(task's own action-window midpoint) − 1 (`--task_ks`) |
| adaptive | exp12 adaptive k (ρ 0.5, k-entropy detach); per-task chosen steps logged (`eval_per_task_k.csv`) |
| single-task k0 | one agent per task, 400k env steps (baseline for transfer) |
Windows: `pi05_windows.py` (+ `--authority_only` for spread and the Gaussian null) on every eligible task.

### Metrics
- Learning speed per task: mean deterministic success over evals at ≥ 50k per-task env steps; also success at
  100k / 200k / 400k per task and first eval ≥ 0.8.
- Transfer: multi-task minus single-task, per task, at matched per-task env steps.
- Similarity effect: for a task in both a similar and the dissimilar group, transfer(similar) − transfer(dissimilar).
- Step choice: per-task speed across the four arms within a group.
One seed first; a second seed only where seed 0 shows a gap beyond eval noise (±0.07 at 50 episodes).

### Code
`adsrl_pi0/env_multitask.py` (one agent, several tasks; every worker runs any task), `train_adsrl_pi0.py --task_ids
--task_ks`, `adsrl_pi0/rollout.py k_of_init` (per-episode step from its task; the base-action feature uses that step).

### Expected results
From exp15, π0.5's windows are late (~step 6–8) and equal the Gaussian null on most tasks, so per-task and shared
window steps should be similar and close to k0 in effect; the main open questions are transfer and similarity.
If π0's windows show early, task-dependent decisions, the step-choice comparison is repeated on π0.

## Progress Log
- [2026-11-30] Design written. Base screen 64863368 (kempner, pending); π0 venv install runs inside it.
  Per-task step smoke 64864719. Adaptive multi-task arm from exp15 (64843025) keeps losing progress to preemption
  on kempner_requeue (first checkpoint only at 150k).
- [2026-11-30] User: use kempner maximally. Cancelled the requeue adaptive arm (no progress to lose; user-approved) and
  resubmitted on kempner as 64866162. Windows + spread on 0 13 18 35 38 53 (64866327) and 59 69 74 79 82 (64866339).
  Single-task k0 baselines, 400k, seed 0, on 0 13 18 35 38 53 59 69 74 79 82 (64866395..64866639; 14/28/77 exist
  from exp15). Launched before the screen finishes so every eligible task already has its baseline and window.
- [2026-11-30] Per-task step smoke 64864719 passed (eval step histogram only at the assigned 4/6/8).
- [2026-11-30] π0 venv installed in the screen job (core packages identical to Charles's lock; only unpinned
  peripheral packages newer); pi0_libero checkpoint downloaded. π0 windows + spread on LIBERO-10 0/2/4/6/8 (same
  tasks as π0.5): 64879686 (`pi05_windows.py --model pi0`, executed part 5 steps as openpi's LIBERO example).
- [2026-11-30] Partial 50-episode screen: 0 .04, 12 .56, 13 .02, 14 .26, 18 .00, 28 .52, 35 .02, 38 .64, 53 .04,
  59 .32, 60 .56, 64 .56, 69 .04 (exp11's 20-episode numbers were optimistic). Book family pending.
- [2026-11-30] Screen complete (50 eps): book 74 .04, 77 .24, 79 .50, 82 .70. Eligible by the rule ([.04, .50]):
  0, 14, 53, 59, 69, 74, 77, 79. Only the book family has three eligible tasks.
  Groups (by the rule): **similar** S = book→caddy {74, 77, 79} (mean base .26); **dissimilar** D = {77 book,
  14 bowl→plate, 59 sauce→tray} (mean .27; 77 shared with S). No second similar group exists.
  Submitted k0 and adaptive arms for both groups (64883079 S-k0, 64883080 D-k0, 64883111 S-ad, D-ad below);
  window arms wait for the windows of 59/74/79 (64866339).
  Baselines no longer needed by the groups (still pending): 0, 13, 18, 35, 38, 53, 69, 82 (single-task k0).
- [2026-11-30] User approved: cancelled the 8 pending baselines no longer needed (0, 13, 18, 35, 38, 53, 69, 82).
- [2026-11-30] Window-k arms submitted with afterok on the window job 64866339: S shared 64885790, S per-task 64885835,
  D shared 64885836, D per-task 64885837 (`scripts/exp16/slurm/window_arm.sbatch` computes k at start from the
  measured windows by the preregistered rule and logs it). Checked on existing windows: 77 mid 7.93 -> k 6, 14 mid 6.96
  -> k 5 (exp15 used k 6 for #14 by rounding the midpoint to 7.0; exp16 applies floor exactly).

## Results (2026-11-30, seed 0; analysis archive/exp16_analysis/analyze.py)
Speed = mean det success over evals at >= 50k per-task env steps (50 episodes per task per eval, about ±0.07).
Transfer = multi-task speed − single-task k0 speed (seed 0), per task.

Window steps used (preregistered rule from measured midpoints): S 74/77/79 mids 6.0/7.9/8.1 -> per-task k 5/6/7,
shared k 6; D 77/14/59 mids 7.9/7.0/5.6 -> per-task 6/5/4, shared 5.

| group | arm | 74 | 77 | 79 | mean transfer |
|---|---|---|---|---|---|
| single k0 | – | .21 | .96 | .97 | – |
| S (similar) | k0 | .11 | .72 | .37 | −.31 |
| S | shared window k6 | .56 | .81 | .79 | +.01 |
| S | per-task window 5/6/7 | .50 | .89 | .68 | −.02 |
| S | adaptive | .47 | .94 | .73 | .00 |

| group | arm | 77 | 14 | 59 | mean transfer |
|---|---|---|---|---|---|
| single k0 | – | .96 | .74 | .77 | – |
| D (dissimilar) | k0 | .98 | .80 | .87 | +.06 |
| D | shared window k5 | .91 | .87 | .84 | +.05 |
| D | per-task window 6/5/4 (to 300k/task) | .96 | .82 | .87 | +.06 |
| D | adaptive | .97 | .78 | .82 | +.04 |
exp15 group 14/28/77 (dissimilar): k0 +.04, k6 +.01, adaptive +.05.

Reading:
- Similar tasks interfere at k0: one agent on the three book→caddy tasks loses .31 per task against single-task agents
  (79: .97 -> .37). Dissimilar tasks transfer mildly positively (+.04 to +.06) at every step choice.
- Steering at the window step removes the interference in the similar group (shared k6 +.01, per-task −.02,
  adaptive .00), and the hardest task (74, base .04, single .21) gains +.29 to +.35 from its siblings.
- In the dissimilar group the step choice does not matter (all arms within .03).
- Per-task window steps are no better than one shared window step.
- Adaptive k does not specialize by task: chosen-step distributions are broad (mean k 3.4–3.8 on every task, 4.5 on
  #14), similar across tasks; it performs like the window arms.
- Hypothesis for the mechanism: 74 and 79 have the same instruction and 77 differs by one word, so the agent cannot
  easily tell them apart; at k0 its noise sets the whole action, so task-agnostic noise conflicts across tasks; from
  the window step on, π0.5 (which reads the instruction and scene) has already committed to most of the action before
  the noise enters, so a shared steering policy does less harm. Untested.
π0 windows (LIBERO-10 0/2/4/6/8, same measurement): midpoints 5.5–6.2, equal to the Gaussian null on all 5 tasks
(5.6–6.2); spread λ1 1.2–2.4 (π0.5: .02–.06). Like π0.5, π0 makes no early decision; its earlier window comes from
its larger spread. Both VLA flow policies differ from the DPPO robomimic policies, which decide before their null.
Seed 1 of S-k0 and S-k6 (the one large effect): 65103951 / 65103952.
- [2026-11-30] User: scale this up. Dose-response on the similar group (prediction: interference shrinks as k
  approaches the window step ~6, and k past the window learns slower): k 2/4/8/9 seed 0 (k0, k6 exist).
- [2026-11-30] User approved: (a) task-id mechanism test, `--task_onehot 1` (one-hot task id appended to the agent's
  state input only; π0.5 input unchanged), similar group k0 / k6: 65106366 / 65106373; (b) widen eligibility.
  **Widened rule (fixed before the new screen):** 50-episode base in [0.04, 0.70]. Families by instruction template:
  book→caddy (74, 77, 79, 82), bowl→plate (12, 13, 14, 30), "pick up X and put it in the tray" (56, 59, 60; 64 places
  stacked bowls in the tray), "pick up X and put it in the basket" (47, 50, 53, 54), bowl→top drawer (2, 29),
  pudding next to plate (69, 70), drawer close (0, 28). Similar group = 3 eligible tasks of one family (lowest-base
  three if more). Dissimilar group = one task from each of 3 families, reusing similar-group tasks, mean base matched
  within 0.1 of its similar group. Screen of the unmeasured members 2, 29, 30, 47, 50, 54, 56, 70 below.
- [2026-11-30] Scene check: 77 and 79 are the same scene (STUDY_SCENE2: black book, red mug, caddy) and differ only
  in the goal (back vs left compartment); 74 (STUDY_SCENE1, white-yellow mug) has the same instruction as 79. Pair
  test (user OK): same scene / different goal {77, 79} (prediction: interferes at k0) vs same goal / different scene
  {74, 79} (prediction: transfers), each at k0 and the shared window k (rule; expected 7 and 6), 400k per task.

## Results, round 2 (2026-12-01; per-task speed = mean det success at >= 50k per-task env steps; single-task k0 74/77/79 = .21/.96/.97, mean .71)
| run (similar group 74/77/79) | 74 | 77 | 79 | mean |
|---|---|---|---|---|
| k0 seed 0 / seed 1 | .12 / .46 | .72 / .86 | .37 / .68 | .40 / .67 |
| k6 seed 0 / seed 1 | .56 / .50 | .81 / .88 | .79 / .82 | .72 / .73 |
| k2 / k4 / k8 / k9 (seed 0) | .38/.65/.54/.41 | .94/.90/.92/.92 | .49/.86/.80/.68 | .60/.80/.75/.67 |
| task one-hot, k0 / k6 | .68 / .65 | .94 / .98 | .96 / .96 | .86 / .86 |
- Interference at k0 replicates in direction but not size (gap to k6: .32 seed 0, .06 seed 1); k6 is stable across seeds.
- Dose-response: rises from k0 to a peak at k4 (.80), slight decline past the window (k9 .67).
- Task one-hot removes the interference entirely and makes the shared agent beat single-task agents (.86 vs .71;
  74: .21 -> .68); with the task id, k0 = k6. Mechanism: the agent cannot tell the similar tasks apart; the window
  step is a partial fix when no task id is given. User (2026-12-01): no further task-id experiments.
- Pairs (seed 0, 2 tasks x 400k): same scene / different goal {77, 79}: k0 .88/.75, window k7 .82/.72 (both below
  single .96/.97). Same goal / different scene {74, 79}: k0 .49/.98 (74 gains .28), window k6 .08/.43 (collapse,
  unexplained; one seed).
- Round 3 submitted (2026-12-01): screen2 (2 .58, 29 .60, 30 .52, 47 1.0, 50 .96, 54 .90, 56 .98, 70 .72) gives two
  more similar groups by the widened rule: bowl→plate {12, 14, 30} (mean .45), tray {59, 60, 64} (mean .48);
  dissimilar D2 {30, 60, 79} (mean .53). Arms k0 and shared window k (after windows of 12/30/60/64, 65298457);
  single-task baselines 12, 30, 60, 64.
- [2026-12-01] User: focus on multi-task similarity. Similarity ladder of 2-task pairs (k0 and shared window k each,
  400k per task, seed 0): same scene / different goal {77,79} (done), {12,14} (KITCHEN_SCENE2 back vs middle bowl);
  same instruction / different scene {74,79} (done), {12,30} (bowl->plate, KITCHEN_SCENE2 vs 5); same template /
  different object+scene {59,60} (->tray, LIVING_ROOM 3 vs 4); different family+room control {14,59}.
  Jobs 65313934..65314060 (window arms for pairs with 12/30/60 wait on windows 65298457).
  Metrics: transfer (pair speed − single-task speed) per task and time to the task threshold; prediction: interference
  largest for same scene / different goal, transfer for same instruction / different scene, ~0 for the control.
- [2026-12-01] Paper direction (user: "get us a paper"): π0.5 + DSRL on hard LIBERO-90, claim = window step trains
  faster/more reliably on hard tasks and reduces similar-task interference; transport (Charles, 3 seeds) as support
  with the starting-point caveat (no-RL base 0.19/0.25/0.27 at k0/3/5; equal +0.64 gains). Draft: Claude Doc
  "When to Steer: paper draft". E1 single-task hard sweep, tasks 74/59/14/0 × k {0,3,6,9} × seeds 0-2, 400k,
  kempner_requeue, `p1-t<T>-k<K>-s<S>`: 16 submitted (74, 59 × k3/k6/k0 × 3 seeds; 65318100..65318315); 25 left
  (14 fill-ins, k9 on 74/59, task 0) to submit as the 40-job cap frees.
- [2026-12-01] Recipe ablation (user-approved): LIBERO-90 #14, seed 0, 400k, k in {0, 6}: (a) original DSRL-pi0
  tiled noise + a_base (`--steer.w_layout tiled`), (b) low-frequency noise without a_base (`--steer.obs_extra xt`,
  agent sees x_T). Reference = the main sweep's #14 k0/k6 (low-frequency + a_base). Output adsrl_runs/exp16_ablation,
  names abl-t14-k{0,6}-{tiled,noabase}. Submitted by archive/paper_runs/submit_ablation.sh as slots free.
- [2026-12-01] User: evaluate LIBERO-PRO (Zhou et al. 2025, arXiv 2510.03827; github RLinf/LIBERO-PRO @ 0bcf736)
  ASAP; LIBERO-Pro2.0 tried and dropped (user preference). New: adsrl_pi0/env_pro.py (ProLiberoVecEnv: LIBERO-PRO's
  own `liberopro` package + its perturbed BDDL/init files, prompt read from the BDDL), scripts/exp17/pro_base_eval.py
  (Charles's base_eval.py with that env). Smoke: libero_10_swap task 0, 0/4 (leaderboard pi0.5 Pos on LIBERO-10: .08).
  Screen (pi0.5, qf10, run as srun --overlap steps inside the 4 low-priority ladder-pair allocations, no new jobs):
  libero_10_swap / goal_swap / object_swap x 10 tasks x 50 eps, and the unperturbed libero_10/goal/object through the
  same code at 20 eps (validation + per-task base vs perturbed). Output $PI05/exp17/screen_<suite>.csv.
- [2026-12-01] User: dedicate lots of GPU to LIBERO-PRO. Cap (40 jobs) and kempner per-user GPU limit full; cancels
  blocked by the permission classifier, so the screen runs as srun --overlap steps inside 10 existing exp16
  allocations (no CUDA graphs, 4 envs), chunked by task with per-chunk CSVs (screen_<suite><tag>.csv). Fixed
  env_pro.base_suite bug ('libero_object' was stripped to 'libero'). Dedicated job e17-pro-screen 65335183 pending
  (QOSMaxGRESPerUser). Interim: unperturbed libero_goal 10 tasks mean 0.94 (pipeline validated); swap task-specific
  (goal 0: .00, 1: .80, 2: .00, 3: .94; object 0: .54, 1: 1.00, 2: .00; libero_10 0: .00).
