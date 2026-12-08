# exp27: a critic of the frozen policy from its own rollouts (no RL) as the select energy (2026-12-07)

## Why
exp26 showed that a learned value E = −Q(s, a) is a general energy: select with it matches the hand-written
collision-aware energy, and the N×k law holds. But those critics came from DSRL runs, so the claim leans on RL training.
The weakest link for the paper: "you need an RL critic". Here the critic needs only reward-labelled rollouts of the
frozen policy:

- Q^π(s, a) = P(target gap reached | execute chunk a in state s, then follow the base policy π).
- Monte-Carlo labels on π's own rollouts are unbiased samples of Q^π (on-policy).
- Selecting argmax Q^π among π's own candidates is one step of policy improvement restricted to π's samples. As N grows
  and the branch step moves earlier, candidates leave the data Q^π was fitted on, so approximation error is exploited:
  the N×k law should reappear.
- A bootstrap ensemble gives an uncertainty estimate. A pessimistic energy, mean − β·std of the logits, should resist
  exploitation, so k0 should keep paying off to larger N.

## Design (user 2026-12-07 ~15:15: "okay go do what you want. Your job is just to get me strong paper results";
choices below made under that authorization, recorded here)
- Data: 4000 base-policy episodes per policy (m1 / m2 / m3), avoid_guidance's env and sampler, x_T seed 1000
  (disjoint from evaluation seeds 0 / 1). Per chunk: normalized state (4), executed chunk in model space (4 × 2).
- Label: 1[level-3 mode == g] of the chunk's episode, i.e. exactly the evaluation metric target_mode. One critic per
  (policy, gap g).
- Model: ensemble of 5 MLPs (3 × 256, ReLU) on [state, chunk] → logit, BCE, AdamW 1e-3, 30 epochs, each member on a
  bootstrap resample of training episodes; 10 % of episodes held out (BCE, AUC reported).
- Energy: E = −(mean logit − β·std logit), active on every chunk (as exp26). β = 0 (plain) and β = 1 (pessimistic).
- Evaluation: the exp26 select grid (k 0-7 × N 2-64, 400 episodes, seed 0 rollouts, base paired), so cells compare
  directly with the attractor, collision-aware and DSRL-critic energies.
- Cells: m1 g5, m2 g5, m3 g5 (β 0 and 1), m1 g6, m2 g7, m3 g8 (β 0 and 1).

## Predictions (written before any run)
1. N×k law: with β = 0, k0's gain is lower at N=64 than at its peak in ≥ 5 of 6 cells, and the best step at N=64 is
   later than at N=2 in ≥ 4 of 6.
2. No RL needed: the best β = 0 select gain is within .10 of the best DSRL-critic select gain (exp26) in ≥ 5 of 6
   cells.
3. Coverage: Q^π is fitted only on π's own samples (narrowest data), so its k0 gain at N=64 is ≤ the DSRL k0 critic's in
   ≥ 4 of 6 cells.
4. Pessimism: β = 1 raises k0's gain at N=64 over β = 0 in ≥ 4 of 6 cells (exploitation delayed), with best gain within
   .05 of β = 0.
   If 4 fails, ensemble disagreement does not track the exploited error here; report it.

## Runs
- Smoke 66932183 (COMPLETED 3.5 min): 100 m2 episodes (86 s on 8 workers), 2-epoch fits, 26-episode select with
  --mcq_ckpt ran end to end. Smoke fits: g5 val AUC .70, g7 .76 (2 epochs, 1,747 chunks; not used further).
- 66933395 e27-collect (kempner_cpu, 27 CPU): 4,000 episodes each for m1 / m2 / m3, critics for gaps 5-8 →
  /n/netscratch/qianqian_lab/Lab/mgjacob/exp27/critics/avoid_m{p}_g{g}.pt.
- Grid (shared, 28 CPU, afterok 66933395; β 0 and β 1 per job; logs/exp27/<cell>.txt): m1_g5 66933429, m2_g5 66933456,
  m3_g5 66933466, m1_g6 66933481, m2_g7 66933494, m3_g8 66933504. Output exp27/<cell>/b{0,1}/select.
- 66933395 COMPLETED (39 min). Collection: m1 4,000 eps (73,828 chunks; modes 5-8 .22/.37/0/0, collisions .41), m2
  (80,805; .20/.03/.49/0, .30), m3 (77,470; .19/.05/.01/.38, .39). Critics used by the grid (val episodes):
  m1 g5 AUC .877 (BCE .289 vs constant .499), m2 g5 .861 (.269 / .446), m3 g5 .840 (.266 / .423),
  m1 g6 .867 (.398 / .682), m2 g7 .851 (.406 / .665), m3 g8 .837 (.457 / .693). All well above the constant predictor.
- All six grid jobs COMPLETED (2.1-3.0 h). Summary: `python scripts/exp27/summary.py figures/exp27` →
  figures/exp27/{summary.txt, exp27.csv}; figure figures/exp28/avoid_mc_critic.png (scripts/exp28/figure.py).

## Results (2026-12-07 ~23:00; 400 eps per cell, paired with base; se ≈ .02-.025)
| cell | base | best MC β0 (k, N) | best MC β1 | best DSRL critic (exp26) | k0 gain N2 → peak → N64 (β0) | best k at N2 / N64 | k0@N64 β0 / β1 / DSRL-k0 critic |
|---|---|---|---|---|---|---|---|
| m1 g5 | .26 | +.743 (k3, 8) | +.743 | +.720 | .58 → .74 → .03 | 0 / 4 | +.03 / +.33 / +.51 |
| m2 g5 | .21 | +.785 (k2, 8) | +.787 | +.767 | .47 → .76 → −.08 | 0 / 4 | −.08 / +.04 / +.27 |
| m3 g5 | .19 | +.815 (k1, 32) | +.815 | +.802 | .41 → .81 → .76 | 1 / 2 | +.76 / +.78 / +.69 |
| m1 g6 | | +.642 (k5, 32) | +.637 | +.627 | .49 → .58 → .19 | 1 / 5 | +.19 / +.47 / +.26 |
| m2 g7 | | +.495 (k1, 4) | +.495 | +.497 | .45 → .48 → .00 | 0 / 6 | +.00 / +.26 / +.32 |
| m3 g8 | | +.565 (k1, 2) | +.568 | +.570 | .54 → .54 → −.35 | 1 / 7 | −.35 / −.35 / +.10 |
(base rates for the second gaps are in exp26; gains are paired against each run's own base.)

Prediction checks (written before the runs):
1. N×k law: **6/6** (k0 below its peak at N=64 in all 6; best step later at N=64 than N=2 in all 6). CONFIRMED.
2. No RL needed: best MC gain within .10 of the best DSRL-critic gain in **6/6**; it is in fact ≥ the DSRL best in 4/6
   (m2 g7 −.002, m3 g8 −.005). CONFIRMED, stronger than predicted.
3. Coverage: MC k0@N64 ≤ the DSRL k0 critic's in **5/6** (exception m3 g5, where neither critic is exploited). CONFIRMED.
4. Pessimism: β = 1 raises k0@N64 in **5/6** (m1 +.30, m2 +.12, m1 g6 +.28, m2 g7 +.26, m3 g5 +.02; m3 g8 no change)
   with best gain within .05 of β = 0 in 6/6. CONFIRMED: ensemble disagreement tracks the exploited error and delays the
   collapse of early steps without costing peak gain.

Reading: a critic fitted only to the frozen policy's own rollouts (4,000 episodes, MC labels, no RL, no reward shaping)
is the best select energy we have on Avoid; the N×k law holds for it exactly as for the hand-written and DSRL energies.
Collisions at the best cells ≤ .06. Narrow on-policy data makes k0 collapse at large N (P3), and pessimism partly
repairs it (P4).

## exp27b: does the frozen two-probe rule pick the step for the MC critic? (2026-12-08 ~03:20; prediction before run)
The rule (exp24, scripts/exp24/probe_rule.py) is frozen: per-policy D* from exp22, probe at N=16 with episodes 0-49,
scored on episodes 50-399, N ≤ 16. New input only: open-loop push estimates under the MC-critic energy
(scripts/exp22/avoid_estimators.py --mcq_ckpt, one run per cell; NMAX 32 so N ≤ 32), and exp27's β0 grids.
Code fix needed for this (recorded): avoid_estimators.py had not been updated for exp26's energy(…, obs) signature and
the Steer value_ckpt field; it now passes the chunk-start obs to the energy (identical output for hand-written energies).
Estimator states are the attractor-active chunk starts (y < L3_Y), as before; the critic is active on every chunk in
the rollouts, so D* is applied on a subset of states (choice, recorded).
Predictions: (1) N ≤ 16 (frozen scope): probe-rule mean regret ≤ .05 and ≤ min(push-cal, k0) + .01;
(2) extension to N ≤ 32 (labelled, not the frozen scope): probe-rule regret ≤ .08.
- Jobs: 59316 e27-est (estimators → exp27/est/<pol>_g<g>/estimates.csv); 59545 e27-probe (afterok) → figures/exp27/probe_rule_n{16,32}.txt

## exp27b result (2026-12-08 03:30; 59316 4 min, 59545; figures/exp27/probe_rule_n{16,32}.txt)
| scope | probe rule | push-cal only | k0 only | probe 95 % CI | probe − push-cal | probe − k0 |
|---|---|---|---|---|---|---|
| N ≤ 16 (frozen), 24 cell × N | **.010** | .051 | .097 | [.008, .022] | [−.046, −.031] | [−.092, −.075] |
| N ≤ 32 (extension), 30 | **.010** | .056 | .142 | [.009, .034] | [−.051, −.022] | [−.138, −.107] |
Probe calls: m3 g5 "aligned → k0" (its hindsight best is k0-k1 at every N); the other 5 cells "gameable → push-cal".
Checks: (1) ≤ .05 and ≤ min(single rules) + .01: **.010, CONFIRMED**; (2) N ≤ 32 ≤ .08: **.010, CONFIRMED**.
The rule was frozen on hand-written energies (exp24) and transfers without change to a learned energy; its regret
here is the lowest of the six settings tested.
