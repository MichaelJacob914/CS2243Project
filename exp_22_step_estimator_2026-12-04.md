# exp22: estimating the best single steering step before deployment (D3IL Avoid), and a collision-aware energy
Started 2026-12-04, results 2026-12-05. Status: part A (estimator) done on the exp21 ground truth; part B (obstacle
energy) and the energy-free commitment curves are queued (jobs below), not yet run.

## Question
If we steer a frozen diffusion policy at ONE denoising step k, by branch-and-select with N candidates (exp21), which
k is best, and can we estimate it without running steered rollouts?

## Ground truth (exp21, `/n/netscratch/qianqian_lab/Lab/mgjacob/exp21/avoid/`)
Target-gap rate per (policy, gap, N, k), 400 episodes per cell, paired with base (same noise stream). Table:
`scripts/exp22/truth_table.py` -> `/n/netscratch/qianqian_lab/Lab/mgjacob/exp22/truth.csv`. Target rate =
`target_mode` (level-3 gap reached), not the env's success (which is gap 5 + finish).
- The best k moves later as N grows wherever the target has support under the unsteered policy: m1 gap 5 best k by
  N = 2/3/4/6/8/12/16/32: k0/k1/k2/k3/k5/k5/k5/k6 (rates .78-.95, base .26); m1 gap 6: k1/k1/k2/k3/k4/k4/k4/k5
  (.72-.85, base .355); m2 gap 5: N 2/4/8/16 -> k0/k0/k3/k4 (.48-.83, base .21).
- Early steps with large N collide: m1 gap 5 N=32 at k0: 99 % collisions.

## Estimators (`scripts/exp22/avoid_estimators.py`; no steered rollouts)
1. States: every active chunk start (robot below the level-3 line) of 64 UNSTEERED episodes (exp21's x_T stream):
   891 / 1013 / 1081 states for m1 / m2 / m3.
2. On each state, 32 candidates per k drawn exactly as exp21's select draws them (nested: the first N are the
   N-candidate draw). For each target gap and N, the energy-argmin candidate gives
   - **push** = mean executed-action change vs the unsteered candidate (env units, exp21's `disp`), open loop;
   - **gain** = relative energy drop; **risk** = fraction of selected desired paths entering an obstacle radius + 0.01.
   The energy is the deployment energy, but it is only evaluated on these candidates; nothing is rolled out under steering.
   Cost: about 90 s on 1-2 CPUs per policy (all k, N, gaps).
3. Rules compared (`scripts/exp22/analyze.py`):
   - window: k3, exp15's preregistered window rule for m1 (energy- and N-free).
   - max-gain: largest energy drop.
   - gain-safe: gain × (1 − risk).
   - push-cal: the k whose open-loop push is closest to a constant D*. D* = the push at the true best k of ONE
     calibration cell (that cell is excluded from scoring).
   - push-free: D* = push(k0, N=2), the best-of-2 fresh-sample change; no calibration.

## Results (A)
Observation behind push-cal: at the true best k, the CLOSED-loop push is nearly constant within a policy, about 1.4-1.6e-3
(m1, gaps 5 and 6, every N) and about 2.3-2.5e-3 (m2). Selection should move the chunk by about this amount: more
moves into obstacles, less cannot reach the other gap.

Calibrated on m1 gap 5 N=4 only (D* = 2.01e-3 open loop); held-out test = the other 7 N of gap 5 and all of gap 6:

| policy, gap | N=2 | 3 | 4 | 6 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| m1 g5 true best | k0 .78 | k1 .91 | k2 .95 | k3 .94 | k5 .94 | k5 .93 | k5 .92 | k6 .88 |
| m1 g5 push-cal | k0 .78 | k1 .91 | (cal) | k3 .94 | k4 .93 | k5 .93 | k5 .92 | k5 .84 |
| m1 g5 window k3 | .68 | .88 | .94 | .94 | .89 | .81 | .69 | .51 |
| m1 g6 true best | k1 .72 | k1 .78 | k2 .82 | k3 .85 | k4 .85 | k4 .81 | k4 .78 | k5 .73 |
| m1 g6 push-cal | k0 .66 | k1 .78 | k2 .82 | k4 .77 | k4 .85 | k5 .75 | k5 .76 | k5 .73 |
| m1 g6 window k3 | .64 | .72 | .79 | .85 | .81 | .75 | .64 | .43 |

Mean regret (best true rate − rate at the predicted k) on m1: push-cal 0.018 (15 cells); held-out gap 6 alone: push-cal
0.028 vs window 0.089. Window k3 is right only near N = 4-6 and degrades as N grows (regret .30 at gap 6 N=32).
Max-gain and gain-safe always choose k0 (regret 0.45); the open-loop obstacle-risk proxy is flat (0.07-0.10 at every k) and
does not see the compounding that causes the collisions.

Across policies: a D* calibrated on m1 does NOT transfer to m2. m2 tolerates more push (2.66e-3 open loop at its best
k), so m1's D* picks k too late (m2 gap 5 regret: N4 .11, N8 .29, N16 .11). With one calibration cell per policy
(`--cal avoid_m1:5:4 avoid_m2:5:8 avoid_m3:5:2`), m2 gap 5 is exact at N = 2, 4, 16, and the mean regret is 0.022 over 29
test cells. push-free (no calibration) has regret 0.079. So the step estimate needs one cheap per-policy calibration of the tolerated push; within a policy it
transfers across targets and N.

### When is select useless? (support vs gradient)
| policy, gap | base support | best select gain | best gradient gain (setting, coll.) |
|---|---|---|---|
| m1 g5 | .26 | +.69 | +.28 (k3, .44) |
| m1 g6 | .355 | +.49 | +.50 (k7, .15) |
| m2 g5 | .21 | +.62 | +.20 (k2, .41) |
| m3 g5 | .185 | +.18 | +.61 (all, .20) |
| m2 g6 | .03 | +.04 | +.35 (k6-7, .37) |
| m3 g6 | .05 | ~0 | +.15 (all, .80) |
| m1 g7 | 0 | 0 | +.83 (k7, .18) |
| m1 g8 | 0 | 0 | 0 |
- The open-loop gain does not predict usefulness: it is the same size for reachable and unreachable gaps (N=8, k0:
  gap 5 .043, gap 8 .047 on m1).
- The unsteered support of the target (energy-free, from base rollouts) separates the cases: support ≥ ~0.2 → select at
  the push-matched step wins or ties (m1 g5, m1 g6, m2 g5). Support < 0.2 → a late gradient step (k6-k7 or all) wins
  (m3 g5, m2 g6, m3 g6, m1 g7). Neither works on m1 g8. CAVEAT: the 0.2 threshold was read off these same 8 cells; it
  is an observation, not a validated rule. m3 g5 (support .185, base collisions .425) sits right at the boundary.

## Part B and commitment curves: queued, not run
- Opt-in options added to `scripts/exp21/avoid_guidance.py`; their defaults reproduce exp21 exactly:
  - `--obstacle_weight` / `--obstacle_margin`: a squared-penetration term on the chunk's desired 2D path, over the six
    D3IL obstacle cylinders (centres and radii from `avoiding_objects.py`), radius + margin 0.04.
  - `--renoise_ks`: energy-free condition `r<k>`, which executes candidate 1 of select (re-noised at k) with no selection.
- Jobs on kempner_cpu, 30 CPUs each, packed 2 runs per job (`scripts/exp22/slurm/cpu_pack.sbatch`), pending behind
  exp20 (QOS 32-CPU per-user cap):
  - 66211174 m1 estimator + m1 commitment.
  - 66211198 obstacle w=100 gap 5 (select N 4/8 k0-7 + gradient k0..k7, k2-4, k6-7, all).
  - 66211218 the same for gap 6.
  - 66211236 m2/m3 estimators. These recompute the same files that the overlap run already produced.
  - 66211263 m2/m3 commitment curves.
  - 66321915 obstacle margin variants 0.01 and 0.0, gaps 5 and 6 (coordinator request 2026-12-05).
  Outputs go to `/n/netscratch/qianqian_lab/Lab/mgjacob/exp22/{est,commit,obstacle}`.

## Unstated choices (PENDING user approval)
- States for the estimator: 64 unsteered episodes, active chunk starts only.
- push = mean per-step L2 change of the executed chunk (exp21 disp). D* calibrated on a single cell per policy
  (m1 g5 N4, m2 g5 N8, m3 g5 N2).
- risk margin 0.01 (geometric; rod radius not modelled).
- Support threshold 0.2 for "select vs gradient", post hoc.
- Obstacle term: weight 100, margin 0.04. Weight 100 makes the repulsion comparable to the attractor at 2-cm
  penetration; only w = 100 is run.
  Margin 0.04 turned out TOO WIDE (2026-12-05):
  - The level-3 obstacles at x = .35 and .50 (r .025) are .075 from the gap-6 centre, so a repulsion radius of
    .065 leaves a free corridor of only about 2 cm, and the term pushes paths out of the target gap.
  - Quick check, gap 6, 160 eps: gradient k7 target rate .106 vs base .375.
  - Jobs 66211198 / 66211218 and the overlap run in `exp22/obstacle_quick/` stay as the "too-wide margin" data point.
- Margin variants (PENDING), coordinator request 2026-12-05:
  - margin 0.01: radius r + .01, corridor between the gap-6 flanking obstacles .08 wide;
  - margin 0.0: geometric radius, corridor .10.
  - Gaps 5 and 6, same conditions as the 0.04 runs. Job 66321915 (`logs/exp22/j_obst_margin.txt`), outputs
    `exp22/obstacle_margin001/` and `exp22/obstacle_margin00/`.
  - Alternatives not run: margins between .01 and .04; a weight sweep.
- `r<k>` uses select's candidate 1, so it is paired with the exp21 select runs.

## Files
- `scripts/exp22/truth_table.py`
- `scripts/exp22/avoid_estimators.py`
- `scripts/exp22/analyze.py`
- `scripts/exp22/slurm/cpu_pack.sbatch`
- Tables:
  - `/n/netscratch/qianqian_lab/Lab/mgjacob/exp22/analysis_cal_m1g5n4.md` (calibrated on m1 only)
  - `analysis_cal_per_policy.md` (one cell per policy)

## Results B and commitment curves (2026-12-06, compiled by the coordinator; tables: `scripts/exp21/avoid_pivot.py`)
**Commitment (energy-free; re-noise at k, no selection; P(level-3 gap differs from base), 400 eps):**
m1 k0..k7 .66 .62 .62 .56 .53 .42 .29 .12; m2 .65 .61 .62 .59 .52 .45 .28 .14; m3 .67 .69 .68 .66 .64 .52 .41 .22.
The gap decision stays open through ~k4 and commits by k6-k7 (m3 later).
**Collision-aware energy (w 100), select (gain in target rate / collision rate, 400 eps):**
| gap, N | no obstacle term (exp21) | margin .04 | margin .01 | margin 0 |
|---|---|---|---|---|
| g5 N4 best | k2 +.69 | k1 +.63 (.09) | k2 +.70 (.04) | k2-3 +.69 (.05) |
| g5 N8 best | k5 +.69 | k2-3 +.71 (.03) | k4-5 +.69 (.05) | k5 +.69 (.06) |
| g5 N8 at k0 | -.045 (.79) | +.36 (.38) | +.03 (.71) | -.04 (.78) |
| g6 N4 best | k2 +.46 | k1 +.48 (.14) | k1 +.56 (.09) | k1-2 +.49 (.14) |
| g6 N8 best | k4 +.49 | k2 +.56 (.07) | k4 +.56 (.07) | k4 +.51 (.14) |
(exp21 m1 gap 6 N8 k0, no obstacle term: -.11 with .75 collisions.)
- A strong (wide-margin) collision term makes early selection safe and moves the best k EARLIER (N8: k5 -> k2-3 at
  gap 5, k4 -> k2 at gap 6) with collisions 3-7 %; narrow margins give back the no-obstacle pattern. So the
  "best k moves later with N" law is a risk effect: the step is chosen by how much push the score tolerates, which is
  what the push-calibrated estimator measures.
**Gradient with the obstacle term:** wide margin: gap 5 best k6-7 +.49 (weakest lambda; no-obstacle best k3 +.28),
gap 6 best all-steps +.42 (coll .20). Margins .01 / 0: gap 6 k7 +.51 / +.50, k6-7 +.48, all +.45 (= no-obstacle k7
+.49); gap 5 best k3 +.36 / +.30. Stronger lambda still crashes at every margin.
Queued: 66586319 (collision-aware select N 2/16/32 at margins .04 / .01, gap 5) to test the risk reading across N.
