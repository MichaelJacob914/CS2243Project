# exp28: does a base-policy success critic fix select on robomimic square? (2026-12-07)

## Why
exp23: on robomimic **can** (base .395) select with the hand-written attractor gives +.35 and follows the N×k law; on
**square** (base .465) every k < 7 HURTS (N16 k1 −.30), and gradient guidance hurts too. Our explanation: the attractor
(end-effector → object) is misaligned with square's insertion phase. That explanation is testable: replace the energy
with one aligned with success by construction and see whether select turns positive on square.
- Energy: E = −(mean − β·std) logit of a success critic Q^π(s, a) fitted on the frozen policy's own rollouts (exp27
  method, `scripts/exp27/mc_critic.py collect_robo` / `fit --label success`). No RL, no reward shaping.
- If square turns positive, the paper's claim becomes "select works whenever the energy is aligned; a Monte-Carlo critic of
  the base policy is an aligned energy you can always build", with a second domain (robomimic) beyond Avoid.

## Design (under the user's 2026-12-07 ~15:15 authorization "go do what you want"; recorded here)
- Data: 4,000 base episodes per task (square, can), robomimic_guidance's env/sampler; reset seeds 100000 + e, x_T seed
  1000 (evaluation: reset 1000 + e, x_T seed 0; disjoint). Per chunk: model-space state, executed chunk.
- Label: task success of the chunk's episode (= the evaluation metric). Ensemble of 5 MLPs (3 × 256), bootstrap over
  episodes, 10 % validation episodes, 30 epochs (as exp27).
- Energy on every chunk (the attractor's lift gating is not used: the critic covers all phases).
- Grid: k 0-7 × N 2 4 8 16, β ∈ {0, 1}, 200 episodes, paired with base (same seeds as exp23, so cells also pair with
  exp23's attractor cells).

## Predictions (written before any run)
1. Alignment: on square, the best (k, N) with β = 0 gains ≥ +.10 over base (exp23 attractor: best +.075 n.s., k<7 all
   negative). Falsified if no cell reaches +.10.
2. On square, ≥ 50 % of the k < 7 cells are ≥ 0 with the critic (attractor: 0 %).
3. On can, the critic's best gain is within .10 of the attractor's (+.335 to +.36 at N 2-16).
4. N×k law: on both tasks the best k at N=16 is ≥ the best k at N=2, and k0's gain at N=16 is below its peak over N.
5. Pessimism (β = 1) raises k0 at N=16 over β = 0 on ≥ 1 of 2 tasks (weak; exp27 tests it at scale).

## Runs
- 66933216 e28-collect (shared, 30 CPU): smoke, then collect square + can 4,000 eps each, fit success critics → /n/netscratch/qianqian_lab/Lab/mgjacob/exp28/critics/{square,can}.pt
- Smoke (inside 66933216, passed): 30-episode square critic (2 epochs), 14-episode select: base .43, b0:4 .29, b7:4 .64
  (14 eps each; plumbing check only, not evidence). Sampler 15.8 ms (base) / 28 ms (N=4) per batch-7 call.
- Grid (shared, 28 CPU, afterok 66933216; logs/exp28/{square,can}.txt; β 0 with base, β 1 --no_base):
  66934518 e28-square, 66934536 e28-can → exp28/{square,can}/b{0,1}/episodes.csv.
- 66933216 COMPLETED (62 min). Base rollouts (reset 100000 + e): can success .449 (252,933 chunks), square .491
  (322,910). Critics: can val AUC .897 (BCE .442 vs constant .629), square AUC .900 (BCE .624 vs .671). Square's
  per-chunk BCE gain is small despite the AUC: success is decided late (insertion), so early chunks are hard to call.

## Partial read at 18:00 (grids ~60 % done; full table after completion)
square β0: base .465 → b3:4 / b4:4 .855 (+.39), every k ≤ 6 cell so far above base (attractor: all k < 7 negative).
can β0: b2:8 .865 (+.47; attractor best +.36). Avoid exp27: m1 g5 b3:8 1.000 (base .258), m3 g5 b0:8 .998 (base .185).
k0 already falls with N (m1 g5: .993 at N4 → .600 at N32; can .850 at N4 → .735 at N16).

## exp28b / exp28c (added 18:10 under the same authorization; predictions written before launch)
- exp28b transport (base .155, attractor best +.10): 3,000 base episodes (26 workers), same critic recipe, grid
  k {0 3 5 8 11 14 16 19} (as exp23) × N 2-16, β 0, 200 eps.
  Prediction: best critic gain ≥ +.15 (exceeds the attractor's +.10); the k0 gain at N=16 is below its peak.
  Risk: transport success .155 means ~465 positive episodes and 100-chunk episodes; the critic may be weak (val AUC
  < .75 would make a null result uninformative; report AUC with it).
- exp28c data scaling: refit square / can critics on the first M = 100 / 300 / 1,000 episodes, select at
  k {0 2 4} × N {4 16}. Prediction: M = 1,000 within .05 of M = 4,000's best; M = 100 keeps ≥ half the M = 4,000 gain
  at N=4 but loses more at N=16 (a weaker critic is easier to exploit: N×k law with critic quality).
- Jobs: 66961990 e28-scaling (shared 28 CPU) → exp28/scaling/{square,can}/M{100,300,1000}; 66962011 e28-tcollect →
  critics/transport.{npz,pt}; 66962030 / 66962053 e28-transport_{a,b} (afterok 66962011; logs/exp28/transport_{a,b}.txt)
  → exp28/transport/n{2,4,8,16}.
- 66934518 / 66934536 COMPLETED (1.5 h / 0.9 h); 66961990 scaling COMPLETED (48 min); 66962011 transport collection
  COMPLETED (2.4 h: 3,000 eps, 286,633 chunks, success .182; critic val AUC .897, val BCE .659 vs constant .495 =
  miscalibrated but ranks well). Transport grid 66962030 / 66962053 still running at ~23:00.
  Scaling critics (val AUC): square M100 .79 / M300 .86 / M1000 .89; can .75 / .92 / .93 (all with val BCE above the
  constant predictor at M ≤ 300: overfit, 30 epochs on little data).

## Results (2026-12-07 ~23:00; `python scripts/exp28/summary.py figures/exp28` → figures/exp28/summary.txt, exp28_<task>.csv)
200 eps per cell, paired with exp23's base (same seeds; the exp28 base rerun agrees per episode 1.000 on square and can,
.850 on transport: transport's simulation is not bit-reproducible across jobs, so its pairing is weaker); se ≈ .04.
| task | base | attractor best (exp23) | attractor k<last cells ≥ 0 | critic β0 best (k, N) | critic k<last cells ≥ 0 | critic β1 best |
|---|---|---|---|---|---|---|
| square | .465 | +.075 (k7, N2) | 1/29 | **+.395** (k3, N16; k3/k4 N4 +.39) | **28/28** | +.375 |
| can | .395 | +.36 (k1, N4) | 33/35 | **+.470** (k2, N8) | 28/28 | +.490 |
| transport (partial) | .155 | +.105 (k16) | 25/28 | **+.260** (k5 N4, k8 N16) | 22/22 | — |
Prediction checks:
1. square best ≥ +.10: **+.395. CONFIRMED** (the attractor's failure on square was the energy, not select).
2. square k<7 cells ≥ 0 with the critic ≥ 50 %: **28/28. CONFIRMED.**
3. can critic within .10 of the attractor: **+.47 vs +.36, beats it. CONFIRMED.**
4. N×k law: best k at N16 ≥ at N2 (square 3 ≥ 2, can 2 ≥ 1, transport 8 ≥ 5) and k0 at N16 below its peak (square .285
   < .320, can .340 < .455, transport .130 < .225). **CONFIRMED on all 3 tasks**, but milder than on Avoid: k0 stays
   strongly positive at N16 (the critic is not exploited much by N ≤ 16).
5. β1 raises k0@N16: square +.015, can +.010 (within noise). Not informative at N ≤ 16.
exp28b transport: best ≥ +.15 **CONFIRMED (+.26)**; k0@N16 below its peak CONFIRMED (partial grid).
exp28c data scaling (k {0,2,4} × N {4,16}; M = 4,000 bests on the same cells: square +.39, can +.465):
| M episodes | square best | square k0 N4 / N16 | can best | can k0 N4 / N16 |
|---|---|---|---|---|
| 100 | +.075 | −.02 / −.105 | +.130 | +.055 / −.245 |
| 300 | +.170 | +.11 / +.05 | +.175 | +.055 / −.150 |
| 1,000 | +.260 | +.22 / +.115 | +.295 | +.255 / +.165 |
| 4,000 | +.390 | +.32 / +.285 | +.465 | +.455 / +.340 |
- "M = 1,000 within .05 of M = 4,000": **FALSIFIED** (−.13 / −.17): the gain keeps growing with data to 4,000 episodes.
- "M = 100 keeps ≥ half the gain at N = 4": **FALSIFIED** (square .075 / .39, can .13 / .465).
- "a weaker critic loses more at N = 16": **PARTLY**. can: k0's N4 → N16 change is −.30 (M100), −.205 (M300), −.09
  (M1000), −.115 (M4000): weak critics are gamed sooner. square: −.085 / −.06 / −.105 / −.035, no clear order. The best
  step does not move with M (can k2 throughout; square k4 at M300 / M1000, k3-k4 at M4000). Main scaling message:
  select's gain grows steadily with the critic's data, from ~nothing at 100 episodes.

## exp28d: large N on robomimic (added ~23:00; predictions before launch)
The robomimic law was mild at N ≤ 16 (k0 still +.29 / +.34 at N16). Extend square and can to N 32 and 64, k 0-7,
β 0 and 1, 200 eps (same seeds; outputs exp28/<task>/b<β>/n{32,64}, so the summary merges them).
Predictions: (1) with β 0, k0 at N=64 is ≥ .10 below its peak over N on both tasks; (2) the best k at N=64 is ≥ the
best k at N=16 on both; (3) β 1 keeps k0 at N=64 above β 0 on both (as on Avoid, 5/6).
- exp28d jobs: 67022005 square b0, 67022037 square b1, 67022044 can b0, 67022070 can b1 (logs/exp28/<task>_largeN_b<β>.txt).
- exp28d COMPLETED (67022005 / 67022037 / 67022044 / 67022070, 1.1-1.2 h); transport_b COMPLETED (~4.5 h); final
  summary job 7563 (Slurm IDs wrapped) → figures/exp28/summary.txt, figures refreshed in the meeting page.

## exp28d results (2026-12-08 ~01:00) and final transport
| task | β0 k0 gain N2 → peak → N64 | best k by N (2, 4, 8, 16, 32, 64) | best cell overall | β1 k0 @N64 |
|---|---|---|---|---|
| square | .195 → .320 (N4) → .195 | 2, 3, 2, 3, 5, 4 | +.405 (k4, N64) | .185 (β0 .195) |
| can | .375 → .455 (N4) → .155 | 1, 2, 2, 2, 3, 3 | +.470 (k2, N8) | .125 (β0 .155) |
| transport (N ≤ 16) | .180 → .225 (N4) → .130 (N16) | 5, 5, 5, 8 | +.260 (k5 N4, k8 N16) | — |
All 42 k<7 square / can cells with the critic are ≥ 0 at both β (attractor: 1/29 on square). Transport 28/28 k<19 ≥ 0.
Prediction checks: (1) k0 ≥ .10 below its peak at N=64: square −.125, can −.30, **CONFIRMED**; (2) best k at N64 ≥ at
N16: square 4 ≥ 3, can 3 ≥ 2, **CONFIRMED**; (3) β1 keeps k0 higher at N64: square −.01, can −.03, **FALSIFIED** — on
robomimic the ensemble spread does not track the exploited error (on Avoid it did in 5/6). Possible reason (untested):
robomimic's 23-dim state and 4×7 chunks leave the bootstrap members agreeing off-support.

## exp28e (added 2026-12-08 ~01:10; predictions before launch)
- Replicate on fresh seeds (reset 5000 + e, x_T seed 7, 400 eps; same critics, β 0): square k {0,3,4} × N {4,64},
  can k {0,2,3} × N {4,64}, with its own base. Prediction: every replicated gain within 2 pooled se (~.10) of the
  original; square's best replicated cell ≥ +.30; k0 at N64 below k0 at N4 on both.
- transport N = 32 at k {0,5,8,11,16} (200 eps, paired with exp23 base). Prediction: k0 at N32 ≤ its N16 value
  (+.13), and the best k at N32 ≥ 8.
- Jobs: 12284 e28-replicate → exp28/replicate/{square,can}; 12303 e28-transport32 → exp28/transport/n32{a,b} (picked up by summary.py's transport glob).

## exp28e replicate result (2026-12-08 02:00; job 12284, 400 eps, reset 5000 + e, x_T seed 7; se ≈ .03)
Base on this seed set: square .517, can .522 (original 200-ep base .465 / .395).
| cell | square original → replicate | can original → replicate |
|---|---|---|
| k0 N4 | +.320 → +.268 | +.455 → +.393 |
| k2 N4 | — | +.465 → +.375 |
| k3 N4 | +.390 → +.308 | +.410 → +.296 |
| k4 N4 | +.390 → +.303 | — |
| k0 N64 | +.195 → +.033 | +.155 → +.030 |
| k2 N64 | — | +.350 → +.243 |
| k3 N64 | +.340 → +.255 | +.395 → +.260 |
| k4 N64 | +.405 → +.278 | — |
Checks: (1) every replicated gain within ~.10 of the original: **6/12, FALSIFIED** — every cell is lower (by .05-.16).
Two causes, both expected in hindsight: the original cells were picked as maxima of a 48-cell grid at se .04 (winner's
curse), and the replicate base is higher (.52), leaving less headroom. (2) square best replicated ≥ +.30: **+.308,
CONFIRMED**. (3) k0 at N64 below k0 at N4 on both: **CONFIRMED**, and more sharply (+.27 → +.03, +.39 → +.03).
Numbers to quote: square ≈ +.30, can ≈ +.38 at their best steps (replicate); the k0 collapse at N = 64 is robust.

## exp28e transport N = 32 result (2026-12-08 03:10; job 12303, 2.3 h; summary job 58478)
N32 gains (paired with exp23 base): k0 +.010, k5 +.075, k8 +.145, k11 +.185, k16 +.170 (se ≈ .04).
Best k by N: 5, 5, 5, 8, 11 (N = 2, 4, 8, 16, 32); k0 .225 (N4) → .010 (N32).
Checks: k0 at N32 ≤ its N16 value (+.13): **+.01, CONFIRMED**; best k at N32 ≥ 8: **k11, CONFIRMED**. Transport now
shows the cleanest robomimic version of the N×k law (the best step moves 5 → 8 → 11 as N doubles from 8 to 32).
