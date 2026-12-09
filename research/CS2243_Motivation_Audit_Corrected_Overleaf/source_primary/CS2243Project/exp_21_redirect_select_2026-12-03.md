# exp21: decision-changing energy and branch-and-select at one denoising step (2026-12-03)

Why: exp19 (pi0.5 / LIBERO-object shifted suites, attractor energies) showed that one gradient-guided step near the end (k9)
matches guiding every step at ~4 % sampler overhead, while early steps (k0) do nothing — but the energies there only
nudge a trajectory the policy already follows. exp21 asks the "when to steer once" question for an energy that must
change a DECISION, and for a steering method without gradients.

## Design
1. **Redirect energy** (`--energy redirect`, libero_object, tasks 0-9 x inits 0-9): attractor to a NON-instructed,
   non-basket object, drawn per episode with rng([seed, task, init, 7]); the episode ends when that object is lifted
   3 cm. Outcome = redirect rate (`lifted`); `lifted_instr` = the instructed object was lifted instead.
   Gradient settings k0 k2 k4 k6 k7 k8 k9 k8-9 k5-9 k0-4 all at matched first-chunk action change .15 / .3 / .6
   (lambda bisected on 10 start states toward the redirect target).
2. **Branch-and-select** (`b<k>:<n>`, no gradients): candidate 0 = unsteered chunk from x_T; candidates 1..n-1
   re-noise at step k (x_k = t_k w + (1 - t_k) a_hat_{k-1}, fresh w); execute the candidate with the lowest energy on
   its executed chunk (candidate 0 when the energy is off). k=0 = best-of-n over fresh x_T. k in 0 2 4 6 8 9, n = 4, 8.
   Run on redirect and on the reach energy of the four shifted suites (x0.3, y0.3, swap, x0.5; inits 0-14, n = 8),
   paired with the exp19 grid base / gradient rows (same x_T stream, `grid/<suite>/reach/s024`, `s689`).

## Jobs (kempner_requeue, 4 GPUs each, pi05_pack.sbatch with retries)
- 66004709 e21-select_a (x0.3, y0.3), 66004713 e21-select_b (swap, x0.5) -> $PI05/exp19/grid/<suite>/reach/s*
- 66004924 e21-redirect_a_v2 (base + select), 66004933 e21-redirect_b_v2 (gradient) -> $PI05/exp21/redirect_v2/r0..r7
- 66004667 / 66004673 (-> $PI05/exp21/redirect/) INVALID TARGETS: started before the fix below. The objects dict also
  holds `<obj>_to_robot0_eef` relative vectors and the redirect draw could pick one. Rows with such a target_obj are
  invalid; the remaining rows used a different draw list and a calibration on mixed targets: do not pool with v2.
  Left running (no authorization to cancel own jobs); can be cancelled if the user says so.
- Summary: `python scripts/exp21/summary.py $PI05/exp21/redirect_v2 --redirect`;
  `python scripts/exp21/summary.py $PI05/exp19/grid/<suite>/reach`.

## Unstated choices (PENDING user approval)
- Redirect target = uniformly drawn non-instructed, non-basket object (not e.g. the nearest one); fixed per episode.
- Redirect episode ends at the redirect lift (no place phase); success = lift 3 cm.
- Select energy = the same attractor energy on the executed chunk (QUERY_FREQ steps), numpy, on env-unit actions;
  ties / inactive energy -> candidate 0. Fresh noise seeded from x_T (deterministic per chunk).
- Select n = 4, 8 (sampler cost ~n x the unguided call, batched); not matched in action change to the gradient
  conditions (select has no strength knob; its action change is reported).
- Redirect calibration targets .15 / .3 / .6 (added .6: redirect likely needs larger changes than reach).

## Results (2026-12-03, all four jobs COMPLETED; n = 100 redirect / 150 per shifted suite, paired with base)
Tables: `python scripts/exp21/summary.py <dir> [--redirect]` (pi05 venv python). Timing (timing.json, batch 10,
redirect lines): base 0.28 s per sampler call; k9 +3 %, k5-9 / k0-4 +13 %, all +26 %; select n = 4 / 8 ~2.5x / ~5x
(episode-mean per-chunk time; 5-7x on the shifted suites at batch 8).

**Redirect (libero_object; base redirect rate 0/100, instructed object lifted 99/100).**
- Branch-and-select never redirects: 0/1200 episodes over k in 0..9, n = 4, 8. The candidates barely differ (executed
  action change .03-.08, largest at k0). pi0.5's choice of object is fixed by the prompt, not by the noise, so there
  is no alternative mode to select.
- Gradient guidance, redirect rate at matched first-chunk action change .15 / .3 / .6:
  k0 .00/.03/.15, k2 .02/.06/.25, k4 .01/.02/.20, k6 .02/.08/.25, k7 .02/.09/.32, k8 .02/.11/.25, **k9 .00/.13/.48**,
  k8-9 .00/.07/.35, k5-9 .00/.14/.35, k0-4 .01/.06/.25, all .00/.14/.38.
- At .6, one step at k9 beats every multi-step set: k9 - all +.10 (paired se .046), k9 - k8-9 +.13 (.049), k9 - k5-9
  +.13 (.049), k9 - k7 +.16 (.056), with a SMALLER executed change over the episode (.32 vs all .44). At .3,
  k9 = all (-.01, se .033). Early steps need huge strength (k0 lambda 5.7e5 vs k9 817) and large action changes
  (k0 1.48) for a small effect.
- Per task, the k9 redirect rate varies .1-.9.

**Branch-and-select vs gradient guidance, reach energy, shifted suites (n = 8, inits 0-14):**
  x0.3 select -.01..+.06 (best b6) vs k9 +.13; y0.3 -.05..+.01 vs k9 +.19; swap +.03..+.05 vs k9 +.28;
  x0.5 .00..+.02 vs k9 +.07. Select is far weaker at 5-7x the sampler cost. Its candidates differ by .02-.19 in
  executed action (more at early k), not enough to reach the target.

**Reading.** For pi0.5 on LIBERO, the noise carries almost no task-level diversity. Steering must push off the
noise-induced distribution, and the last flow step does that most cheaply and most effectively, now also for an energy
that must change the decision. The question of when to steer once is only non-trivial when the policy is multimodal
in its noise (robomimic Avoid, fork section below).

## robomimic Avoid (fork)
D3IL Avoid m1 (DPPO's `avoiding-m5` env + its pretrained diffusion MLP, DDIM K=8, chunk 4 of 2-d xy deltas), CPU.
Code: `scripts/exp21/avoid_guidance.py` (runner), `scripts/exp21/avoid_summary.py`, `scripts/exp21/slurm/avoid_pack.sbatch`.
Window/DSRL reference (exp15): rule step k3; DSRL k2-k4 solve the task by 12k env steps, k0 at 28k, k6 capped .8-.9.

- **Assets restored**: every DPPO checkpoint and normalization file under `dsrl-robot/log` (robomimic and d3il) was
  empty on 2026-12-03 ~21:37. gdown keeps Drive's 2024 mtimes, so netscratch's 90-day mtime purge removed them. The
  Avoid m1 checkpoint and `d3il/avoid_m1/` were re-downloaded (DPPO's public links, `download_dppo_assets.sh`) and
  touched to today's date. The robomimic assets (can/square/transport policies + normalization) are still missing.
- **Energy / target mode**: base mode frequencies at level 3 (gate, 32 eps): mode 5 = 5, mode 6 = 14, collisions 41 %.
  Mode 5 is the minority mode and is exactly the env's task (reward 2 = mode 5 passed + finish), so success under the
  redirected objective = task success, directly comparable with the DSRL/window result.
  Energy = lateral attractor of the chunk's desired x (des + cumsum(a), exact for this env) toward the mode-5 gap
  centre x* = 0.2625, on while the robot is below the level-3 line (y < 0.26).
- **Conditions** (400 episodes each, paired with base by episode id = x_T stream; the reset is deterministic):
  base; select b<k>:<N> for k = 0..7, N = 4, 8; gradient k0..k7, k2-4, k6-7, all at first-chunk action change
  .002 / .004 / .008 env units (~20 / 40 / 80 % of one action; actions span ±0.0125).
- **Job** 66005760 (shared, 36 CPUs, 2.5 h) -> `/n/netscratch/qianqian_lab/Lab/mgjacob/exp21/avoid/{select,gradient}`;
  gate `/n/netscratch/qianqian_lab/Lab/mgjacob/exp21/avoid_gate` (log `logs/exp21/avoid_gate.log`).
- Gate (32 eps): base .16 success (41 % collisions); b3:4 .94 (6 % collisions); gradient k3 at disp .003: .28 success,
  72 % collisions (the attractor pushes straight through obstacles; selection stays on the policy's own samples).

### Unstated choices (PENDING user approval)
- Target mode 5 (minority + the env's own task) with an x-only attractor to the gap centre; y not constrained.
- Energy off from the level-3 line on (the mode is recorded there); no obstacle term in the energy.
- Episodes end at success, at the first collision (task reward can no longer reach 2) or at 100 steps.
- Disp targets .002/.004/.008 env units; calibration on 32 fresh noises at the (deterministic) start state.
- Select fresh noise seeded (seed, episode, chunk, 99); candidate 0 = unsteered chunk; inactive energy -> candidate 0.

### Avoid results (job 66005760, 400 paired episodes per condition, se of the paired difference ~.02-.035)
Base: success .258 (mode 5 = 103, mode 6 = 142, collisions 39 %). Sampler overhead = CPU, batch 16, vs the base call.

| step k | select N=4 gain | select N=8 gain | gradient gain (disp .002 / .004 / .008) |
|---|---|---|---|
| 0 | +.33 | -.05 (79 % coll.) | +.20 / +.16 / -.06 |
| 1 | +.66 | +.44 | +.25 / +.18 / +.10 |
| 2 | **+.69** (.948) | +.54 | +.25 / +.08 / +.13 |
| 3 | **+.69** (.943) | +.63 | **+.28** / +.03 / +.04 |
| 4 | +.66 | +.68 | +.24 / +.01 / -.13 |
| 5 | +.53 | **+.69** (.943) | +.20 / -.18 / -.24 |
| 6 | +.33 | +.46 | -.01 / -.19 / -.26 |
| 7 | +.10 | +.15 | -.19 / -.21 / -.26 |
| k2-4 | | | +.03 / -.16 / -.21 |
| k6-7 | | | -.15 / -.20 / -.26 |
| all | | | -.09 / -.24 / -.26 |
Overhead: select N=4 +8 %, N=8 +33 %; gradient single step +33 % (k7) .. +115 % (k0), k2-4 +133 %, all +261 %.

- Branch-and-select changes the decision almost always (.95 vs .26 base) at one step, with FEWER collisions than base
  (5 % vs 39 %): the candidates are the policy's own samples. Its best step is k2-k3 at N=4 (the window rule's k3 and
  DSRL's best k2-k4); with N=8 the peak moves later (k4-k5) and k0/k1 get worse: more candidates at a wide-open step
  give the greedy per-chunk score more extreme (colliding) samples to pick.
- Gradient guidance with this energy: the best single step is also k3 (+.28 at the smallest strength), but every
  multi-step set (k2-4, k6-7, all) is worse than base, and late steps (k5-k7) and larger strengths drive the robot
  into obstacles (up to 100 % collisions): the energy has no obstacle term and the late-step gradient moves actions
  off the policy's manifold. All-steps is the worst gradient setting here, the opposite of exp19's pi0.5 result.
- Caveat: one energy (x-only attractor, no obstacle term); a collision-aware energy could change the gradient
  numbers, not the selection result.

## Wave 2 (2026-12-04): where the noise decides
Motivation: on pi0.5 / LIBERO (prompt fixes the strategy) one late step wins; on Avoid (strategy set by the noise)
branch-and-select at k2-k3 wins. Wave 2 tests that split more widely.
- **pi0.5 with a generic prompt** (`--prompt`, pipeline + guidance; `policy_obs` replaces the task prompt): libero_object
  "pick up the object and place it in the basket", libero_spatial "pick up the black bowl and place it on the plate"
  (several bowls in each scene). Energy reach = attractor to the instructed object (the env's success object), so the
  energy, not the prompt, names the object. Tasks 0-9 x inits 0-19; select b{0,2,4,6,8,9}:{4,8}, b{0,4,9}:16;
  gradient k0 k2 k4 k6 k7 k8 k9 k8-9 k5-9 k0-4 all at .15 / .3 / .6. Every row now records `first_lifted` (the first
  object lifted 3 cm), the direct measure of which object the noise chose.
  Jobs 66128073 66128098 66128111 66128114 66128135 (e21-generic_p0..p4) -> $PI05/exp21/generic_{object,spatial}/g0..g9.
- **Held-out replicate** of the exp19 grid claim (k9 vs all vs k0, + b6:8), inits 15-29 (unused by the grid), reach,
  4 shifted suites: 66128182 -> $PI05/exp21/replicate/<suite>.
- **Avoid, other target gaps and N scan** (CPU, shared): modes 6 / 7 / 8, select k0..7 x N {2,4,8,16} and gradient
  k0..k7, k2-4, k6-7, all at .002/.004/.008; mode 5 select N 2 and 16. Jobs 66127813 66127823 66127832 66127850
  66127860 66127872 66127885 -> /n/netscratch/qianqian_lab/Lab/mgjacob/exp21/avoid/m{5,6,7,8}/.
- Asset restore (fork): e21-restore-assets 66128078, then exp20 continuations (see its section).

Unstated choices (PENDING): the two generic prompt texts; reach energy toward the env's instructed object under the
generic prompt; `first_lifted` = first non-relative object key above its start height + 3 cm (basket and fixtures
included); 20 inits per task for the generic runs; replicate inits 15-29.

## Wave 2 results (2026-12-04)
**Generic prompt, pi0.5** (200 eps / condition; paired gain vs base, se ~.02-.03):
- libero_object (base .67; the first object lifted is a non-instructed one in 61/200 base episodes, so the noise does
  change the choice): select at most +.07 (b0:16, 10x sampler cost), b{k}:4/8 +.025..+.045 at every k. Gradient at
  .6: k8 +.245, k9 +.235, k8-9 +.255, all +.235, k5-9 +.23, k7 +.20, k6 +.17, k4 +.165, k2 +.14, k0 -.205.
- libero_spatial (base .83; wrong bowl first in 23/200): select -.01..+.03; gradient at .6: k8-9 +.13, all +.125,
  k5-9 +.12, k9 +.11, k8 +.08, ..., k0 -.065.
- Select barely moves the choice (non-instructed first lift 61 -> 50 at b0:16): the chunk-level candidates differ by
  .02-.09 in action, and the object choice is made over several chunks.
**Held-out replicate** (inits 15-29, 150 eps / suite): k9 vs all at matched change, x0.3 +.107/+.080 vs +.060/+.133,
  y0.3 +.22/+.15 vs +.23/+.17, swap +.33/+.18 vs +.35/+.20, x0.5 +.08/+.07 vs +.07/+.07; k0 -.04..+.09; b6:8 +.01..+.07.
  The exp19 claim (one late step ~ all steps, k0 ~ nothing) replicates on unseen inits.
**Avoid m1:** base level-3 modes over 400 eps: gap 5 103, gap 6 142, collided before level 3 155; gaps 7 / 8 never.
- Gap 8 (outside the policy's support): every select (N 2-16, k0..7) and gradient condition reaches gap 8 in 0/400;
  gradient raises collisions to 46-99 %. Selection cannot leave the support; gradient leaves it by crashing.
- Gap 5, N scan (select): best k moves later as N grows: N=2 best k0 (+.52, falls to +.05 at k7); N=4 best k2-k3
  (+.69); N=8 best k5 (+.69); N=16 best k5 (+.66, k0 -.19 with 93 % collisions). Sampler cost +30 % (N=2) to +300 %
  (N=16). More candidates at an early step pick more extreme (colliding) samples under a per-chunk score.
## Wave 3 (queued 2026-12-04, kempner_cpu, run back to back)
avoid_m6/m7 select + grad (66209152 66209162 66209167 66209171), gaps 5 and 6 dense N {3,6,12,32}
(66210006 66210018), DPPO Avoid m2 / m3 policies (new `--policy`) at gaps 5 and 6, select N 2-16 + gradient
(66210063 66210096 66210103 66210113, afterok restore 66209141); restore 66209141 -> exp20 transport / td20
continuations 66209174 66209203. exp22 (fork): pre-deployment estimator of the best step + collision-aware energy.

## Asset purge and restore (2026-12-04)
- Missing after netscratch's 2026-12-03 ~21:37 purge (gdown kept Drive's 2024 mtimes): every robomimic-pretrain
  policy (lift / can / square / transport, incl. the DSRL ddim-100steps square / transport), robomimic/<task>/
  {train,normalization}.npz, D3IL Avoid m2 / m3 checkpoints + data, gym data / checkpoints, the DPPO zoo/.
- Restore job `scripts/exp21/slurm/restore_assets.sbatch` (first submitted on shared as 66128078; the coordinator
  cancelled it and reran it on kempner_cpu as 66209141, FAILED after 7:49 by design: a required asset was still missing).
  Restored and load-checked: lift, can, square, transport policies, robomimic train/normalization for all four,
  Avoid m1-m3, gym. 68 files had their mtime set to the arrival time.
- Still missing: 25 Drive downloads were refused ("Cannot retrieve the public link ... many accesses", Drive rate
  limit): the whole DPPO zoo/, including **transport_pre_diffusion_mlp_ta8_td20 state_8000 (exp20 td20)**, plus the
  furniture med datasets. The script is resumable and fetches only missing files, so a rerun after the rate limit
  clears fills them in.
- At-risk inventory: no file under dsrl-robot/log is dated before 2026-09-05 any more.
- exp20 continuations: the coordinator's 66209174 (transport) and 66209203 (td20), afterok:66209141, are CANCELLED
  because the restore job exited 1. Transport can run now; td20 needs the zoo file first.

## Wave 3 results (2026-12-05; Avoid, 400 eps / condition; gain = target-gap rate vs base, paired)
- **Best select step moves later as N grows** wherever the target has base support >= ~20 %:
  m1 gap 6 (base .355): N2 k1 +.37, N3 k1 +.43, N4 k2 +.46, N6 k3 +.49, N8 k4 +.49, N12 k4 +.45, N16 k4 +.42,
  N32 k5 +.38. m1 gap 5 (base .26): N2 k0 +.52, N4 k2-3 +.69, N8 k5 +.69, N16 k5 +.66. m2 gap 5 (base .21):
  N2 k0 +.27, N4 k0 +.47, N8 k3 +.62, N16 k4 +.61. m3 gap 5 (base .185, collisions .425): N2 k0 +.18; large N at
  early k mostly collides (N16: -.14 at k0, 95 % collisions).
- **Select is useless for low-support targets**: m1 gap 7 (base 0), m2 gap 6 (.03), m3 gap 6 (.05): |gain| <= .05.
- **Late single gradient step can leave the support** (correction of the gap-8 reading above, which held only for
  gap 8): m1 gap 7 (never visited) k7 @ .008 +.83 with 18 % collisions, k6-7 +.79, all +.51, early k ~0 with 80-90 %
  collisions. m1 gap 6: k7 +.49, k6-7 +.46, all +.39. m3 gap 5: k7 +.61 = all +.61. m2: gradient weak (<= +.20 gap 5,
  +.34 k6-7 gap 6). m1 gap 8 (at the wall): nothing works.
- Reading: two regimes. Target in the policy's support -> branch-and-select at a step that moves later with N.
  Target outside / rare -> only a late gradient step works (k7 ~ k6-7 ~ all), when it works at all.
