# exp23: branch-and-select at one denoising step on robomimic (2026-12-05)

Why: a third setting for "if we steer once, at which denoising step?" On D3IL Avoid (exp21), branch-and-select
was the strongest steering, and its best step moved later as N grew. On pi0.5 it barely helped, because the noise
carries little diversity. exp20 already measured gradient guidance per step on these robomimic DPPO policies, so
exp23 adds the gradient-free counterpart, paired with exp20's base and gradient rows.

## Design
- `scripts/exp19/robomimic_guidance.py`: new opt-in `--select_ks` / `--select_n`. Defaults (none) reproduce exp20
  exactly; `--settings` is now optional (default empty).
- Condition `b<k>:<N>`:
  - Candidate 0 is the unsteered chunk from x_T.
  - Candidates 1..N-1 re-noise the step-k input with fresh noise seeded (seed, episode, chunk, 99), via
    adsrl/sampler.steered_ddim_sample. At k=0 this is plain best-of-N over fresh x_T.
  - The executed candidate has the lowest exp20 attractor energy over the active arms. Each arm's attractor turns
    off once its object is lifted 3 cm; candidate 0 runs once all arms are off.
  - Steps use DPPO order (0 = noisiest).
- Tasks:
  - can, square (K=8): k = 0..7.
  - transport (K=20): k = 0, 3, 5, 8, 11, 14, 16, 19 (8 evenly spaced).
  - Every task: N in {2, 4, 8, 16}, 200 episodes, reset seed 1000 + e, x_T seed (0, e, c). The exp20 energy, gate
    position scale and seeds are unchanged.
  - lift is not in GUIDE_TASKS, and td20 was left out; neither was run.
- Gate (`scripts/exp23/gate_select.py`, can and transport, real reset states):
  - Candidate 0 equals exp20's unsteered chunk exactly (max |diff| = 0).
  - The selected energy never exceeds candidate 0's.
  - End-to-end smoke run (can, 4 episodes, b0:4 and b7:4 + base): the base rows reproduce exp20's base episode by
    episode (success and steps). Select rows therefore pair with exp20's base and gradient rows.

## Jobs (shared, account qianqian_lab, 32 CPUs = 4 packed runs x (7 sim workers + 1 main))
- 66320296 e23-can_square: can and square, N {2,4} (with base) and N {8,16}.
  Output in /n/netscratch/qianqian_lab/Lab/mgjacob/exp23/{can,square}/{n2_4,n8_16}.
- 66320300 e23-transport_a (k 0 3 5 8) and 66320303 e23-transport_b (k 11 14 16 19), one run per N; base in a_n2.
  Output in .../exp23/transport/{a,b}_n{2,4,8,16}.
- Logs: logs/exp20/e23-*_{0..3}.log. Command files: logs/exp23/*.txt.
- Summary: `python scripts/exp23/summary.py /n/netscratch/qianqian_lab/Lab/mgjacob/exp23 --exp20
  /n/netscratch/qianqian_lab/Lab/mgjacob/exp20`. It gives the gain-by-(k, N) table, the best k per N, the fraction of
  chunks where a non-base candidate ran, sampler time, and exp20's best single-step and all-steps gradient gain.

## Unstated choices (PENDING)
- Selection score = the exp20 attractor energy (same arms, gate position scale and lift switch-off) over the whole
  H-step chunk. The executed part is shorter for transport (act_steps < H).
- Candidate noise is seeded (seed, e, c, 99), so the candidates are reproducible across runs.
- Transport k grid = round(linspace(0, 19, 8)).
- 200 episodes per condition (exp20 used 300 for can/square and 200 for transport). Pairing is by episode id.
- 7 sim workers per run (exp20: 8-14) to pack 4 runs per 32-CPU job. Episode results do not depend on the worker
  count (seeded per episode).
- The base runs only once per task (can/square n2_4, transport a_n2) and is paired across sub-directories. This is
  justified by the verified determinism.

## Results
(pending)

## Results (2026-12-06, compiled by the coordinator; `python scripts/exp23/summary.py $SCR/exp23 --exp20 $SCR/exp20`)
200 eps per cell, paired with base; se ~.04-.05.
- **can** (base .395): select best k per N: N2 k0 +.335, N4 k1 +.36, N8 k2 +.35, N16 k3 +.35 (k0 at N16 -.22).
  Sampler cost 1.24x / 1.47x / 1.92x / 2.77x. exp20 gradient best: single step +.14 (k7 @ .15), all +.16 (@ .4).
  Select beats gradient ~2.5x and shows the same law as Avoid: best k moves later as N grows.
- **square** (base .465): select hurts at k0-k6, more with N (N16 k1 -.30); only k7 is >= 0 (+.03..+.075, n.s.).
  exp20 gradient also hurts (all -.12 / -.31). The attractor energy is wrong for square's insertion phase.
- **transport** (base .155): small gains, +.10 at best (k16, N 2/8/16; se .04); exp20 gradient best single +.095
  (k2 @ .4), all +.05.
Queued: 66586221 (can N=32, square N=32 at k6/k7), 66586242 (td20 select, k {0,3,5,8,11,14,16,19} x N 2-16).

## exp23b: does the exp22 step estimator transfer to robomimic? (2026-12-06)
### Plan / method
- `scripts/exp23/robomimic_estimators.py` is the robomimic counterpart of exp22's avoid_estimators.py.
  - It uses UNSTEERED rollouts only: exp23's 200 base episodes, same reset and x_T seeds.
  - It keeps every chunk start where some attractor is on: 9,981 states on can, 10,898 on square.
  - At each k it draws 32 nested candidates exactly as `Guide.select` does.
  - Per (N, k) it records the open-loop push of the energy-argmin candidate (exp23's disp, env units), the relative
    energy drop, and per k the energy-free spread (mean change of 31 re-noised candidates vs candidate 0).
- Parity check, run inside the job: the argmin of the first N candidates equals `Guide.select`'s executed chunk
  exactly (64 states, k {0, 4, 7}, N {2, 32}).
- Cost: 17 min for both tasks in one shared job (66588156, 20 CPUs). The 14-episode timing and parity job was
  66587553.
- `scripts/exp23/estimator_analysis.py` scores the rules against the exp23 truth: paired success gain vs base per
  (N, k). Only cells with the full k sweep are scored.
- Rules:
  - k0: plain best-of-N.
  - fixed-cal: the calibration cell's best k, for every N.
  - max-gain.
  - push-cal: D* = push at the calibration cell's true best k.
  - push-free.
  - avoid-D*: no robomimic calibration. Pick the k whose push / spread(k0) is closest to r*, Avoid's calibrated
    D* / Avoid's spread(k0), taken from exp22's estimates.
- Output: $SCR/exp23/est/{can,square}/estimates.csv and analysis_cal_can4.md.

### Results (can N=32 now complete: 66586221)
Calibration on can N=4 (D* = 0.432 env units). Avoid r* = 0.656, from m1 gap 5 N=4.

| can N | true best k (gain) | push-cal | avoid-D* | push-free | fixed-cal k1 | k0 | max-gain |
|---|---|---|---|---|---|---|---|
| 2 | k0 +.34 | k0 +.34 | k0 +.34 | k0 +.34 | k1 +.32 | k0 +.34 | k1 +.32 |
| 4 | k1 +.36 | (cal) | k1 +.36 | k2 +.35 | (cal) | k0 +.30 | k1 +.36 |
| 8 | k2 +.35 | k2 +.35 | k2 +.35 | k3 +.27 | k1 +.34 | k0 +.09 | k0 +.09 |
| 16 | k3 +.35 | k3 +.35 | k3 +.35 | k4 +.27 | k1 +.29 | k0 −.22 | k0 −.22 |
| 32 | k5 +.30 | k3 +.29 | k3 +.29 | k4 +.28 | k1 +.14 | k0 −.34 | k0 −.34 |

Mean regret on can:
- push-cal: .003 (4 cells). With calibration on N=8 it is also .003; on N=2 it is .049.
- avoid-D*: .002 (5 cells).
- push-free: .039.
- fixed-cal: .06 (.024 with N=8, .38 with N=2).
- k0: .31.
- max-gain: .30.

avoid-D* stays good when r* comes from other Avoid calibration cells, but the regret grows:

| Avoid cell | r* | can regret |
|---|---|---|
| m1 g6 N4 | .67 | .008 |
| m2 g5 N8 | .80 | .020 |
| m3 g5 N2 | .53 | .022 |
| m1 g5 N8 | .54 | .022 |

All of these are far below the naive rules (~.30).

Caveat: near the optimum, the can gain curve is flat. For N 4-16, k1-k3 lie within ~.02 (se ~.045). So the low regret
mostly says "avoid k0 and avoid too late". The exact argmin is not resolved: N32's k5 +.30 vs k3 +.29 is a tie
within noise.

On square, every rule fails (regret .16-.22). The truth is "only k7 is ≥ 0", because the attractor energy is wrong
for square's insertion phase, so select hurts at every k < 7. A push-matching rule assumes the energy is useful, and
the open-loop push cannot tell when it is not.

Reading:
- The push-calibrated estimator transfers to a second setting.
- After normalising push by the policy's own fresh-sample spread at k0, Avoid's calibration predicts can's best k
  for every N without any can rollouts.
- The tolerated push is ~0.5-0.8 × spread(k0) in both settings.
- The rule presupposes an energy aligned with success (square is the counterexample).

### Unstated choices (PENDING)
- Estimator states = the exp23 base episodes, all 200 of them, rather than a separate seed set. Same as exp22, which
  used the exp21 x_T stream.
- Cross-setting normalisation = push / spread(k0), with spread measured on the same states, in env units. An
  alternative would be per-dimension action scaling.
- Calibration cell can N=4. N=2 and N=8 are reported as a sensitivity check.
- The candidate draw is duplicated in robomimic_estimators.py and verified identical to `Guide.select`, instead of
  refactoring robomimic_guidance.py, which the queued td20 job imports.
- `scripts/exp19/slurm/robomimic_pack.sbatch` gained an optional SCRIPT variable. The default is unchanged.
- The job ran on `shared` (allowed for CPU work), not kempner_cpu. The kempner_cpu per-user 32-CPU cap was taken by
  queued 30-CPU jobs, which would have delayed this 17-minute job by hours.

### td20 select (job 66586242, completed in 2 h 08 min; added 2026-12-06)
Base success .13; 200 episodes per cell; N 2/4/8/16 × k 0, 3, 5, 8, 11, 14, 16, 19.
- Every cell lies in [-.035, +.10], with se ≈ .035. The best per N is +.04 / +.065 / +.10 / +.085, at k14 / k5 /
  k3 / k19, so the best k shows no structure.
- The maximum over 32 cells is inflated by selection. Gradient guidance (exp20) is also ≈ 0.
- Reading: td20, like transport, is a null task for this energy. Neither family moves success, so it gives no
  timing signal. Report td20 and transport as "energy not aligned / no effect", next to square, where select hurts.
