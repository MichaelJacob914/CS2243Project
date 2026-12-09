# exp25: does training-free branch-and-select predict DSRL's best steering step? (2026-12-06)

## Question
exp15 (DSRL at step k, the original project) chose the steering step from the frozen policy's critical window: k* =
floor(window midpoint) − 1. That rule depends on the policy only, so it gives the same k for every task of a policy.

exp21-24 (one-shot steering) found that the best branch-and-select step depends on the task (target gap) and on how far
the selection energy can be exploited. With an aligned energy (collision-aware), the best step is k0-k1 on some cells
and k3-k4 on others.

DSRL learns a noise policy w(s) at step k from the true reward. The true reward penalises collisions, so it is
aligned. Select with N candidates is a training-free, N-sample version of the same choice: a noise picked at step k
per state.

**Hypothesis:**
- DSRL's best step on a task is the best step of aligned select on that task, not the policy-level window step.
- If this holds, a few minutes of select rollouts choose DSRL's step, per task, before any RL.

## Link between the envs (checked in code)
- D3IL's gym envs avoiding-m5..m8 reward passing level-3 gap g (`mode_encoding[g]` +1, finish line +1). After a
  collision, or on leaving the corridor, the reward is a permanent -0.1 (third_party/d3il/.../avoiding.py).
- DSRL on policy m{p} with env avoiding-m{g} is the same cell as the select runs "m{p} g{g}", with the true reward.
- exp15's Avoid DSRL used avoiding-m5 with policy m1 (= cell m1 g5): k2-k4 reached 1.0 at 12k env steps, k0 at 28k,
  and k6 was capped at .8-.9 (GPU, 3 seeds for k0 / k3 / k6). Aligned select on m1 g5 at N=16: best k3.
  This agrees, but it is a single cell.

## Predictions (written before any exp25 DSRL result)

| cell | base target rate | window rule k* (policy only) | aligned select best k, N=16 (margin .04) | attractor select best k, N=16 |
|---|---|---|---|---|
| m1 g5 | .26 | 3 | 3 | 5 |
| m1 g6 | .36 | 3 | 2 (seed 1: 3) | 4 (seed 1: 5) |
| m2 g5 | .18-.21 | ≈4 | 1 (seed 1: 1, k0 within .00) | 4 |
| m2 g7 | .50 | ≈4 | 4 (flat k1-k5) | 4 |
| m3 g5 | .19 | ≈4 | 0 (seed 1: 0) | 7 (nothing works) |
| m3 g8 | .35 | ≈4 | 0 | 0 |

- The window rule's k* for m2 / m3 comes from exp15's K=20 mode-label plan midpoints (log-SNR 2.07 / 1.98, vs m1
  1.05 → k* = 3 at K=8). Mapped to K=8 through m1's K=8 log-SNR-to-step relation, this gives a midpoint ≈ 5.3-5.4, so
  k* ≈ 4. The mapping is approximate (PENDING).
- **Discriminating cells:** m3 g5, m3 g8 and m2 g5. Select predicts k0-k1; the window rule predicts ≈ k4.
- **Prediction:** on these cells, DSRL at k0 learns at least as fast as at k4. On m1 g5, m1 g6 and m2 g7, k2-k4 ≥ k0.
- **Learning speed** is the metric: mean deterministic success over the early evals, and the first env step with
  success ≥ .9. The final success saturates near 1.0 (exp15).

## Setup
- Code: `train_adsrl.py` unchanged (Charles's DSRL-at-step-k, dsrl_na), `--config-name=avoid_m1` with overrides:
  - env_name=avoiding-m{g};
  - base_policy_path / normalization_path of m2 / m3 (DPPO's ft configs);
  - device=cpu.
- Arms: fixed k ∈ {0, 2, 4, 6} × 6 cells × 2 seeds (1, 2) = 48 runs, 15k env steps each.
- Evaluation: a deterministic eval (50 episodes) every 1k env steps, plus the stochastic + deterministic evals every
  4k. Only final.pt is kept (548 MB per run); buffer_size is 20k.
- Gate (job 66801315, 27 min, 4 runs × 6k env steps; the gate checkpoints were deleted):
  - CPU cost per run: ~3.5 cores and 8 GB, ~4.6 env steps/s.
  - After 6k env steps, det success: m1 g5 k0 1.0 and k3 1.0, k6 .4; m1 g6 k3 1.0.
  - So the task saturates within the first ~6k steps, and learning speed must be read from the 1k-step evals.
- Launcher: `scripts/exp25/slurm/dsrl_cpu.sbatch` (CMDS_FILE of "#"-separated override lists, THREADS per run).
- Outputs: /n/netscratch/qianqian_lab/Lab/mgjacob/exp25/.

## Unstated choices (PENDING user approval)
- The ks (0 / 2 / 4 / 6), 2 seeds, env-step budget and early-eval schedule (sized from the gate).
- CPU instead of GPU, with the same hyperparameters as exp15 (layer 2048 × 3, utd 20). Results could differ from the
  GPU runs only at floating-point level.
- The window-rule k* ≈ 4 for m2 / m3 (log-SNR mapping above).
- The metric: learning speed, not final success.

## Progress log
- 2026-12-06 ~23:10: gate 66801315 submitted (shared, 28 CPUs); completed in 27 min.
- 2026-12-06 ~23:45: matrix submitted as 6 jobs × 8 runs (28 CPUs, 100 GB, 5 h):
  - 66804627 (kempner_cpu) and 66804629 / 66804634 / 66804640 / 66804649 / 66804651 (shared);
  - pairs (m3 g5, m3 g8), (m2 g5, m1 g6) and (m1 g5, m2 g7), for seeds 1 and 2.
- Command files: logs/exp25/dsrl_0-5.txt.

## Part 2: reward swap (is DSRL's step preference set by how exploitable its reward is?)
- Same DSRL recipe, with the reward replaced by the select energy (`env.reward_mode=energy`, new option in
  adsrl/avoid_env.py; the default "task" is unchanged).
  - The reward is -10 × energy of the chunk's desired path while the robot is below the level-3 line, and 0 after.
  - Two energies: attractor only (obstacle weight 0), or collision-aware (weight 100, margin .04), as in exp21-24.
  - Success is still evaluated on the true task.
- Gate (66805095, 2.5 min): over 89 active chunks, the energy reward matches the select energy computed from des +
  cumsum(unnormalized actions), max relative error 1.5e-15. Task mode returns the env's own reward.
  Script: scripts/exp25/gate_energy_reward.py.
- Arms: m3 g5, m2 g5 and m1 g6 × {attractor, aligned} × k 0 / 2 / 4 / 6, seed 1, 15k env steps (24 runs).
  - Jobs e25-energy_0-2 (shared). Outputs: exp25/dsrl_energy_{attractor,aligned}.
- **Prediction** (from the select N × k tables):
  - Attractor reward: DSRL's best step is later (m2 g5 / m1 g6 ≈ k4), early k crashes, and m3 g5 is hard at every k.
  - Collision-aware reward: the best step is early (m3 g5 k0, m2 g5 k0-1, m1 g6 k2).
  - If both hold, the select mechanism (exploitable objective → steer later) carries over to RL. This would explain
    when mid-step DSRL beats k0.
- PENDING: energy scale 10 (keeps per-chunk rewards O(0.1-1)); reward 0 after the level-3 line.
- 2026-12-07 02:20: runs are slower than the gate measured. With 8 runs per 28-CPU job and the growing eval cost,
  they make ~0.7-1.2 env steps/s, not 4.6.
  - Most runs reach 15k in 3.8-4.5 h. About 7 runs (several k2 / k4 arms, and the dsrl_0 seed-1 m3 job, which started
    at 01:30) will hit the 5 h limit at ~11-13k steps, without final.pt.
  - Consequence for the analysis: learning speed is compared up to the last env step that every run of a cell
    reached (`summary.py --last`). The task saturates by ~6k (gate), so this keeps the metric.
  - Future packed DSRL jobs: 6 runs per job or a 7 h limit (measured 1 step/s per run under load).
- exp26 critics come from the runs that finish: m1 g5 and m2 g5 (k0 / k6, seed 1) and m3 g5 (k0 / k6, seed 2).

## Results (2026-12-07 04:30; updated 06:58 after dsrl_0, the seed-1 m3 runs, hit the 5 h limit at ~12-13k env steps)

### Measurement problems (found while analysing; they change the metric)
1. **Missing early evals.** No evaluations ran between 1k and 4k env steps. The first 4k env steps are DSRL's initial
   rollouts (init_rollout_steps 250 × 4 envs × 4), which bypass the eval callback. So the learning curves start at
   5k / 8k, where most arms have already learned.
2. **Degenerate k0 det evals.** At k0 the deterministic eval is degenerate: a deterministic actor and the deterministic
   Avoid reset make all 50 episodes identical, so success is 0 or 1. The det-eval AUC therefore cannot compare k0
   with the other arms; the first summary's "AUC 0.800" rows for k0 were exactly this.
- Arms are therefore compared on the stochastic evals (100 episodes) at 8k env steps, which every run has (table:
  figures/exp25_stoch_table.txt, `summary.py --stoch`).

### DSRL's best step (stochastic success at 8k env steps, mean of 2 seeds; base ≈ .2-.6)

| cell | k0 | k2 | k4 | k6 | window rule | aligned select |
|---|---|---|---|---|---|---|
| m1 g5 | 1.00 | .94 | .82 | .34 | k3 | k3 |
| m1 g6 | 1.00 | .98 | .90 | .56 | k3 | k2 |
| m2 g5 | .95 | .96 | .93 | .30 | ≈k4 | k1 |
| m2 g7 | 1.00 | .95 | .83 | .56 | ≈k4 | k4 |
| m3 g5 | .92 | .93 | .82 | .29 | ≈k4 | k0 |
| m3 g8 | .72 | .76 | .64 | .53 | ≈k4 | k0 |

- **The hypothesis (DSRL's best step = aligned select's best step, per task) is not supported.** DSRL's ranking is the
  same in every cell: k0 ≈ k2 > k4 >> k6. Two cells disagree with select: m2 g7, where select predicted k4 and DSRL
  has k0 1.00 vs k4 .83, and m1 g5, where select predicted k3.
- Stated prediction "on m3 g5, m3 g8 and m2 g5, k0 learns at least as fast as k4": it holds (.92 vs .82, .72 vs .64,
  .95 vs .93). But it holds in every other cell too, so it does not discriminate. The select-to-DSRL link fails.
- The window rule's per-policy step (k3 / ≈k4) is also not DSRL's best. k4 learns more slowly than k0-k2 in all 6
  cells. What the window rule does get right: the preference does not depend on the task, and the late step (k6)
  caps out (exp15).
- **Stability (12k stochastic eval, all 12 runs per step; the seed-1 m3 runs end at 12-13k).** Success < .2 at 12k:
  - k0: 10 of 12 runs; k2: 5 of 12; k4: 0 of 12; k6: 0 of 12. The seed-1 m3 runs add one k0 collapse (m3 g8, 0.00) and one stable k0 (m3 g5, .97); the 8k means were already in the table and do not change.
  - Most recover by 15k. One (m1 g5 k0 s1) stays at 0 at 15k.
  - At the 12k eval, training-episode success is .75 (m2 g5 k0 s1) and |a − a_base| jumps from ≈1.1 to 1.8. So the
    snapshot's actor really is off.
  - Why it happens at the same step across runs is unexplained: possibly an evaluation-timing effect, or a shared
    schedule.
  - Reading: the early, high-authority steps learn fastest but are unstable; k4 is slower and stable; k6 is too weak.
    The paper should report this as an observation, not as an explained mechanism.

### Part 2: reward swap (seed 1 only; stochastic success at 8k / 12k / 15k)

| cell | reward | k0 | k2 | k4 | k6 |
|---|---|---|---|---|---|
| m1 g6 | attractor | .35 / 0 / 0 | .01 / .57 / .73 | .23 / .80 / 1.00 | .45 / .40 / .56 |
| m1 g6 | collision-aware | .35 / 0 / 0 | 0 / .67 / .54 | .30 / .79 / .90 | .43 / .53 / .42 |
| m2 g5 | attractor | .94 / 0 / .84 | .93 / .93 / - | .68 / .78 / .72 | .17 / .29 / .33 |
| m2 g5 | collision-aware | .98 / .01 / 1.00 | .91 / .95 / .98 | .72 / .80 / .84 | .19 / .30 / .30 |
| m3 g5 | attractor | .86 / .61 / .59 | .92 / .80 / .28 | .65 / .71 / .74 | .26 / .28 / .32 |
| m3 g5 | collision-aware | .88 / .48 / 1.00 | .85 / .86 / .80 | .78 / .79 / .76 | .23 / .30 / .35 |

- Prediction ("attractor reward → later best step; collision-aware → early") is **supported only on m1 g6**. There,
  training on the energy makes k0 / k2 fail and k4 best, as select predicted for that cell (attractor k4). But the
  collision-aware reward does not fix the early steps on m1 g6, contrary to the prediction.
- On m2 g5 and m3 g5, both energies train like the true reward (k0-k2 best at 8k).
  - One sign of exploitation: on m3 g5 with the attractor, k2 decays from .92 to .28 by 15k; with the collision-aware
    reward it stays at .80.
- One seed. Read as suggestive at most.

### Verdict
- DSRL's step preference is task-independent within a policy family: k0-k2 learn fastest, k4 is slower but stable,
  and k6 is capped.
- One-shot select's task-dependent best step does not transfer to DSRL. RL with a true reward can exploit early steps
  without the selection energy's failure mode.
- Worth stating in the paper as a negative result: training-free select is not a proxy for choosing DSRL's step.
- 2026-12-07 04:40 cleanup: deleted 50 latest.pt files (28.7 GB), each a duplicate of the final.pt beside it (own outputs; final.pt kept for exp26 and the critics). Running m3 seed-1 dirs untouched. exp25 is now 35 GB on netscratch.
