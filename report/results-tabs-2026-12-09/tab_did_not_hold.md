# Did not hold

This tab keeps the record honest. It lists every number across the project's experiment notes and report JSONs that was later
superseded, retracted, invalidated by a bug, lost to a failed or cancelled run, confounded, or not replicated, plus every
preregistered prediction that failed. None of these should be presented as results. Each bullet gives what was claimed,
the number, why it does not hold (quoting the note), what replaced it, and the original source. Success is in %, gains in pp.
Grouped by base model, then task.

---

## DPPO diffusion MLP, robomimic can (K = 8; Charles exp_0–exp_14, Michael exp_20–exp_29)

- **k0 DSRL with x_T in every network input.** Stoch success 18.0 ± 0.8 % (det 14.4 %) vs upstream DSRL-NA 49.3 %. Why:
  "Every run of the old Step 1 code (x_T everywhere) is invalid for comparing k values". Replaced by `xT_inputs=none` at
  k0: 53.3 ± 1.4 % stoch (3 seeds). Source: `exp_1_regression_base_eval_2026-11-03.md` §Results (Verdict) & §Analysis.
- **Fixed k4 with x_T in every input (`all`).** 72–192k mean stoch 27.2 % vs 55.1 % for `actor_noise_critic`. Why: `all`
  is `"old behaviour"` and halves 200k success (`0.27 -> 0.55`). Replaced by the `actor_noise_critic` default. Source:
  `exp_1_regression_base_eval_2026-11-03.md` §Progress Log (17:05), §Results (`Fixed k=4`) & §Analysis.
- **Base success 37.5 % (n = 200).** Why: superseded by the 1,500-episode recheck: "The true base success is 0.42 ±
  0.013". Replaced by 42.1 % (SE 1.3). The 48.5 % "gauss at k0" (n = 200) is "probably eval noise". Source:
  `exp_1_regression_base_eval_2026-11-03.md` §Results (Task B); `exp_2_wave0_can_2026-11-03.md` §No-RL per-k reference &
  §Base success re-check.
- **Fixed-k gains against the 42 % base.** E.g. k1 95.7 % = +53.6 pp. Confounded: re-noising alone (w = 0 at k1, no RL)
  gives 82.6 %; "The w=0, k=1 gain is real (+0.40, more than 30 SE) and needs no RL ... RL gains at k≥1 should be
  compared against 0.83, not 0.42." Replaced by per-k no-RL references (`exp_2`) and, for selection, the `exp_29`
  decomposition. Source: `exp_2_wave0_can_2026-11-03.md` §Progress Log (09:10) & §Base success re-check;
  `CS2243Project-charles/report/assets/data/can_results.json`.
- **"w ~ N(0, I) at step k reproduces the base policy."** "The gauss sanity check FAILS: gauss is not equal to base"; the
  sampler re-noises the posterior mean x0_hat (mode-seeking), "not DDPM resampling". Source:
  `exp_2_wave0_can_2026-11-03.md` §No-RL per-k reference.
- **Constant-noise diagnostic, 20 episodes.** Fresh x_T per chunk 70 % (14 / 20). Why: "most likely an unlucky small
  sample" (p ≈ 0.01 at the true 42 %). Source: `exp_2_wave0_can_2026-11-03.md` §Analysis notes & §Base success re-check.
- **Paired comparisons in exp_2 (base_eval_wk, CEM, spot check).** Why: eval-seeding bug, not fixed: "estimates are
  unbiased, but evals cannot be reproduced and 'same episode seeds' comparisons ... are not paired." Source:
  `exp_2_wave0_can_2026-11-03.md` §Base success re-check.
- **Upstream det eval at init, 0 / 10 vs 7 / 10 stoch.** Why: "Upstream's 7/10 does not measure the base policy". Source:
  `exp_1_regression_base_eval_2026-11-03.md` §Progress Log (14:15); `exp_2_wave0_can_2026-11-03.md` §Base success re-check.
- **Best-of-N smoke on a k4 checkpoint.** N = 1 72.5 % vs N = 8 70 % on 40 episodes. Smoke only, never followed up
  (Charles's Fig 7 lists `"best-of-N at eval"` as pending). Source: `exp_2_wave0_can_2026-11-03.md` §Progress Log (19:00);
  `CS2243Project-charles/report/assets/data/fig7_ablations.json`.
- **Guidance smoke, 12 episodes.** k7 67 % vs base 42 %. PRELIMINARY; the final sweep gives a single late step +14 pp vs
  all steps +16 pp. Source: `exp_20_robomimic_guidance_2026-12-03.md` §Gate; `exp_23_robomimic_select_2026-12-05.md`
  §Results; `STEERING-RESULTS-2026-12-06.md` §1.
- **MC-critic select gains on can (exp28).** Best +47.0 pp (k2, N = 8); k0 N = 4 +45.5, k2 N = 4 +46.5, k3 N = 4 +41.0,
  k0 N = 64 +15.5. The fresh-seed replicate is lower in every cell: +39.3 / +37.5 / +29.6 / +3.0; "every cell is lower (by
  .05-.16)", attributed to winner's curse on a 48-cell grid and a higher replicate base (52.2 vs 39.5 %). Replaced by
  "Numbers to quote: ... can ≈ +.38 at their best steps (replicate)". Source: `exp_28_robomimic_value_2026-12-07.md`
  §exp28e replicate result.
- **Raw select gain on can as "selection".** Best +47.0 pp = re-noise alone +25.5 + selection +21.5 (exp29): "On can,
  about half of the best select gain is re-noising alone". Confounded; report the selection part. Source:
  `exp_29_renoise_control_2026-12-08.md` §Interim result & §Conclusion; `figures/exp29/summary.txt`.
- **Low-data critics (exp28c).** M = 100 / 300 episodes give +13.0 / +17.5 pp, but "val BCE above the constant predictor
  at M ≤ 300: overfit". Not a clean low-data estimate. Source: `exp_28_robomimic_value_2026-12-07.md` §exp28b/exp28c &
  §Results.
- **Smoke tests at 50k env steps.** Adaptive 67.5 % -> 11–17 %, k4 62 % -> 18–22 %. Smoke runs, superseded by the 1M
  Wave 0 finals. Source: `exp_1_regression_base_eval_2026-11-03.md` §Results (`Smoke tests`).
- **exp23's label "single step +.14 (k7 @ .15)".** The raw `exp20/can/episodes.csv` rows give k7 at target .15 +13.3 pp
  and k0 at target .4 +14.0 pp; which cell the +.14 refers to could not be confirmed. Source:
  `exp_23_robomimic_select_2026-12-05.md` §Results vs raw `exp20/can/episodes.csv`.
- **exp28 partial reads ("b2:8 .865 (+.47)", "can .850 at N4 -> .735 at N16").** Preliminary, superseded by the final
  grid (consistent with it). Source: `exp_28_robomimic_value_2026-12-07.md` §Partial read at 18:00.
- **Fourth can residual-SAC run in `app_stability.json`.** Two runs labelled `seed1` (peak / final 54 / 46.5 % and 59 /
  52.5 %); probably the β = 0.1 and β = 0.3 runs (cf. `exp_2` log 09:10: residual β.1 48.7 %, β.3 53.0 % L3); ambiguous
  labels in the JSON, unresolved. Source: `CS2243Project-charles/report/assets/data/app_stability.json`;
  `exp_2_wave0_can_2026-11-03.md` §Progress Log (09:10).

## DPPO diffusion MLP, robomimic square (K = 8)

- **Best-of-N with the OmniGuide attraction energy.** Hurts at k0–k6 (1 of 29 cells with k < 7 at or above 0; N = 16
  k1 −30 pp). Why: "The attractor energy is wrong for square's insertion phase." Replaced by the MC success critic: best
  +40.5 pp (42 / 42 cells ≥ 0). Source: `exp_23_robomimic_select_2026-12-05.md` §Results;
  `exp_28_robomimic_value_2026-12-07.md` §exp28d; `figures/exp28/summary.txt`.
- **Step estimators on square.** "every rule fails (regret .16-.22)" because the attractor is misaligned. Not replaced.
  Source: `exp_23_robomimic_select_2026-12-05.md` §exp23b Results.
- **MC-critic select gains on square (exp28).** Best +40.5 pp (k4, N = 64); k3 N = 4 +39.0, k4 N = 4 +39.0, k0 N = 64
  +19.5. Replicate: +27.8 / +30.8 / +30.3 / +3.3. Replaced by "Numbers to quote: square ≈ +.30". Source:
  `exp_28_robomimic_value_2026-12-07.md` §exp28e replicate result.
- **Charles's status box: "adaptive (0.96, three seeds) and random k (0.96)" vs `fig5_summary.json` (97–98 %).** No L3
  JSON for square exists, so the status box and JSON use different metrics: the status box matches `exp_3` Wave 1 L3
  means (adaptive .937 / .955 / .975 -> 95.6 %; uniform .948 / .960 / .958 -> 95.5 %), while `fig5_summary.json` stores
  single last evals (97–98 %). Source: `CS2243Project-charles/report/index.html` §Status;
  `exp_3_wave1_square_transport_2026-11-04.md` §Progress Log (2026-11-05 16:45);
  `CS2243Project-charles/report/assets/data/fig5_summary.json`.
- **exp28 smoke (30-episode critic, 14-episode select).** Base 43 %, b0:4 29 %, b7:4 64 %. Why: "plumbing check only,
  not evidence". Source: `exp_28_robomimic_value_2026-12-07.md` §Runs (job 66933216).
- **exp28 partial read 18:00 ("square β0: base .465 → b3:4 / b4:4 .855 (+.39)").** Preliminary, superseded by the
  final grid (consistent: +39.0 pp at both cells). Source: `exp_28_robomimic_value_2026-12-07.md` §Partial read at 18:00.
- **exp28 Results quote "best +.395 (k3, N16)".** Holds only for N ≤ 16; the final grid best is +40.5 pp (k4, N = 64).
  Source: `exp_28_robomimic_value_2026-12-07.md` §Results vs §exp28d.
- **Square base 40 % in the DPPO weight fine-tuning note.** Differs from every other square base (46.5–52.7 %); the note
  does not state its protocol; unresolved. Source: `exp_15_window_rule_2026-11-24.md` §6.

## DPPO diffusion MLP, robomimic transport (td100, K = 20)

- **3M snapshot ordering.** k3 48.7 % > k5 44.0 % > k0 38.7 %; adaptive mean 48 % vs random-k mean 55 %. Superseded by
  9M with 3 seeds: k5 91.0 % (`transport_seeds_final.json`: 91.1 %), k3 89.6 %, k0 83.2 %, adaptive (fix) 90.8 %,
  random 84 % (JSON: 84.4 %). Source: `exp_3_wave1_square_transport_2026-11-04.md` §Progress Log (2026-11-05 16:45);
  `exp_5_transport_6M_2026-11-05.md` §Progress Log (2026-11-05 21:25); `exp_10_seeds_transport_libero_2026-11-09.md`
  §Results; `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.
- **"Adaptive k is not better than random k" (4.0M).** Adaptive mean 60 % vs random 69 % at 4.024M; Charles's HTML Claim
  3: "adaptive (0.61) is behind both". Superseded at 9M: adaptive (fix) 90.8 ± 0.1 % vs random 84 % (JSON: 84.4 %).
  Caveat in `exp_5`: the 500k-chunk replay buffer starts FIFO-overwriting the warm start at ~4M. Source:
  `exp_5_transport_6M_2026-11-05.md` §Setup & §Progress Log (2026-11-06 12:07);
  `CS2243Project-charles/report/index.html` §Claims; `exp_10_seeds_transport_libero_2026-11-09.md` §Results.
- **6M seed-1 snapshot.** L3 k0 79.3 %, k3 88.5 %, k5 86.8 %, k8 82.3 % (`transport_6M.json`, also quoted in `exp_15` §2
  "at 6M env steps"). Superseded by 9M 3-seed L3 (k3 89.6 %, k5 91.1 %, k0 83.2 %). Source:
  `CS2243Project-charles/report/assets/data/transport_6M.json`; `exp_15_window_rule_2026-11-24.md` §2;
  `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.
- **Charles's windows report (Nov 12).** "at 8–9M env steps, fixed k = 3 and k = 5 reach 0.91–0.92 success, against 0.87
  for adaptive k (before the entropy fix) and 0.82 for k = 0", and a recommendation to drop the learned step choice.
  Written before the final; final L3: k3 89.6, k5 91.1, adaptive-before-fix 89.3, adaptive (fix) 90.8, k0 83.2 %.
  Source: `CS2243Project-charles/report/windows/index.html` §What this means for the project;
  `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.
- **"At 6.6M steps adaptive k (fix) was at 0.83, level with k=0 (0.82)".** No JSON stores L3 at 6.6M; the seed-mean
  single eval at 6.58M in `exp_10` log (14:19) is adaptive 86.8 % (0.92 / 0.845 / 0.84). Unverifiable as L3 from JSONs.
  Source: `exp_10_seeds_transport_libero_2026-11-09.md` §Results & §Progress Log (2026-11-13 14:19).
- **k3 / k5 beat k0 (DSRL).** k5 91.0 vs k0 83.2 % (9M, 3 seeds); "k3 reaches high success ~27 % sooner than k0"
  (Matthias). Confounded, unresolved for this policy: "under steer.xT_inputs=auto the k0 actor sees the state only, every
  k>0 actor also sees x_T". The input-matched k0 control was run only on td20 and DP transport_mh (where it erased the
  gain, +12 → +2 pp); no input-matched k0 run on this transport is reported. Also: the RL gain over each step's own no-RL
  start is equal (k0 +61, k3 +64, k5 +60 pp; `exp_16` "equal +0.64 gains"), so the final gap partly reflects starting
  points. A second untested alternative: re-noising at k > 0 helps without RL (`exp_29`: "still needs the
  temperature-matched DSRL control"). Source: `exp_10_seeds_transport_libero_2026-11-09.md` §Results;
  `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening; `exp_14_critical_windows_2026-11-10.md` §Results (Rule 3);
  `exp_16_multitask_windows_2026-11-30.md` §Results round 2 (2026-12-01); `exp_29_renoise_control_2026-12-08.md` §Conclusion.
- **4.8M status-box sweep.** "steps 0, 3 and 5 are at 0.77, 0.75 and 0.77; steps 8, 11 at 0.67, 0.59; steps 14–19 at
  0.17–0.35": Nov 6 snapshot, superseded by the 6M / 9M tables. Source: `CS2243Project-charles/report/index.html` §Status.
- **exp10 interim at 8.5M.** Adaptive fix 90 %, k3 90 %, k5 91 %, k0 83 %: superseded by the 9M final. Source:
  `exp_10_seeds_transport_libero_2026-11-09.md` §Progress Log (2026-11-15 09:55).
- **First-pass base vs K.** "K=20 and K=10 both 0.140 vs K=100 0.215" (200 episodes): superseded by the pooled
  600-episode table. Source: `exp_1_regression_base_eval_2026-11-03.md` §Progress Log (14:10) & §Results (Task B).
- **exp20 seed-1 guidance replicate.** Never ran (65938635 FAILED at start, `calib.json` not yet written; afterok
  replicates "will not start"). The transport guidance table is one seed. Source:
  `exp_20_robomimic_guidance_2026-12-03.md` §Sweep (16:40); `exp_19_guidance_2026-12-03.md` §Broad sweep (22:40).
- **exp13 headroom, seed 1 alone: "best-of-N at k=0 adds nothing".** (ii) 80.5 % vs (iii) 81 % (seed 1). Why: "was seed
  noise". Replaced by 3 seeds: (ii) 87.3 % vs (iii) 82.5 %, +4.8 pp, McNemar p = 0.011. Source:
  `exp_13_kick_headroom_dip_2026-11-10.md` §Results (Phase 0B) & §Analysis;
  `CS2243Project-charles/report/assets/data/exp13_headroom.json`.
- **exp13 phase effect on the critic's preferred step.** Seed 1: permutation p = 0.013 (loose phase median argmax-k 9).
  Did not replicate (seeds 2 / 3: p = 0.41 / 0.17). Source: `exp_13_kick_headroom_dip_2026-11-10.md` §Results (Phase 0B
  seed replicate) & §Analysis.
- **exp13 run U (unpaired).** Why: the eval-seeding bug made arms unpaired, so McNemar on it is "meaningless". Replaced by
  paired run P. Source: `exp_13_kick_headroom_dip_2026-11-10.md` §Progress Log (17:55) & §Results (Phase 0B).
- **Equal-strength adaptive k (exp13).** Last det 90.5 / 90 / 93 % at 6.53–7.04M; no 9M final. Job 60087686 "FAILED ...
  with an empty run log ... consistent with the outage"; resubmitted as 62382400, pending at the last log entry. Source:
  `exp_13_kick_headroom_dip_2026-11-10.md` §Progress Log (2026-11-20 12:30).
- **Equal-strength k8 vs standard k8.** `k8_eq` 84.5 % (9M) vs standard k8 82.3 % "at its 6M budget". Confounded by the
  budget difference; 1 seed. Source: `exp_13_kick_headroom_dip_2026-11-10.md` §Progress Log (2026-11-14 06:19).
- **exp14 intermediate data.** Null not run through identical sampler (pre-fix \|ΔR\|/SE up to 12.7 at k19; gate seed 6
  superseded); restore non-determinism (same chunk diverged 4–7.5 cm); stale OSC controller cache B1 corrupted 64 Stage 1
  chunks ("Stage 1 executions are rerun"); Stage 4 budget negative for 6 states (B2); analysis `KeyError: 72`. All fixed
  before the final analysis; rule outcomes unchanged. Source: `exp_14_critical_windows_2026-11-10.md` §Design change 2,
  §Design change 7 & §Progress Log (2026-11-11 09:55, 2026-11-12 00:25).
- **exp14 Rule 3 used to pick among early steps.** Spearman ρ = 0.95 holds, but the note: "The ranking is driven by the
  late steps (14–19) ... It does not discriminate among early steps." Scope limit. Source:
  `exp_14_critical_windows_2026-11-10.md` §Analysis.
- **Charles's undecided-share table.** Uses 330 states while its caption says 319 (values differ ≤ 0.01). Source:
  `exp_14_critical_windows_2026-11-10.md` §Progress Log (2026-11-12 14:20).
- **Attractor-energy best-of-N on transport.** "+.10 at best (k16, N 2/8/16; se .04)"; classified "energy not aligned /
  no effect". Replaced by the MC critic: +26.0 pp (k8, N = 16; also k5, N = 4). Source:
  `exp_23_robomimic_select_2026-12-05.md` §Results & §td20 select; `exp_28_robomimic_value_2026-12-07.md` §exp28d;
  `figures/exp28/summary.txt`.
- **exp28b "transport (partial)" row.** Best +26.0 pp, 22 / 22 cells. Superseded by the full grid (33 / 33; best +26.0 pp
  k8 N = 16). Source: `exp_28_robomimic_value_2026-12-07.md` §Results vs `figures/exp28/summary.txt`.
- **Paired transport comparisons.** Transport rollouts are not bit-reproducible: base agreement .850 (`exp_28`) and .880
  (`exp_29`); base 15.5 vs 14.5 %. Pairing is weaker than on can / square. Source:
  `exp_28_robomimic_value_2026-12-07.md` §Results; `exp_29_renoise_control_2026-12-08.md` §Final.
- **exp20 guidance sweep on transport.** The `exp_20` note ends before results; jobs "reach their 5 h limit with ~19-22
  of 40 conditions"; 66209174 CANCELLED (restore failed). The "null for every setting" result rests on `STEERING` only.
  Source: `exp_19_guidance_2026-12-03.md` §Broad sweep (22:40); `exp_21_redirect_select_2026-12-03.md` §Asset purge and
  restore; `STEERING-RESULTS-2026-12-06.md` §1.
- **Stale figure captions in Charles's report.** Fig 4b: "transport is still running toward 9M" (it finished); header
  "updated 2026-11-04 · WORK IN PROGRESS · CAN ONLY · 1 SEED"; Fig 2 and Fig 4 / 5 use the single last eval while Seeds
  e / f use L3 (k5 92 % vs 91.1 %). Source: `CS2243Project-charles/report/index.html` header & figure captions;
  `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.

## DPPO-zoo transport td20 (K = 20; Michael exp15–exp23)

- **Early gap-study tables.** Seed 1 k8 26 % vs k0 4 % (`exp_15` §6) and the 3-seed "2 of 3" table. Superseded by 5 seeds:
  k0 (state only) mean 2 %, k8 mean 19 %, input-matched k0 mean 6 %; "k8 > input-matched k0 in 2 of 3 matched seeds".
  Source: `exp_15_window_rule_2026-11-24.md` §6; `exp_17_libero_pro_2026-12-01.md` §Re-plan & §2026-12-02 evening
  (2026-12-03 night).
- **Interim input-matched values.** s3 2 % at 1.92M ("job timed out"), state-only s4 8 % and s5 0 % at 1.54M. Superseded
  by the 2M finals (s3 4 %, s4 0 %, s5 0 %). Source: `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening (2026-12-03 &
  2026-12-03 night).
- **"td20 k0 falls below the base policy in every seed; k8 keeps it in 2."** Written at 3 seeds; not restated for 5. At
  5 seeds k0 (.04 / .00 / .04 / .00 / .00) is still below 17 % in all 5, and k8 (.26 / .04 / .32 / .14 / .20) is above
  17 % in 3 of 5. Source: `exp_17_libero_pro_2026-12-01.md` §Re-plan (2026-12-02) & §2026-12-02 evening (2026-12-03 night).
- **Interim values at 1.79M (14 h limit).** k0 s4 .04, k8 s4 .08, k0 s5 .02. Superseded by the 2M finals (.00 / .14 /
  .00). Source: `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening (2026-12-03 afternoon & night).
- **"k8 > k0 in 3 of 4 finished seed pairs" (interim).** Superseded at 2M by "k8 > state-only k0 in 5 of 5 seeds; k8 >
  input-matched k0 in 2 of 3 matched seeds". Source: `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening (2026-12-03 &
  2026-12-03 night).
- **exp20 td20 seed-1 guidance replicate.** Never ran (65939024 waited on a `calib.json`; the 12-04 continuation 66209203
  was cancelled when the asset restore failed). The td20 guidance table is one seed. Source:
  `exp_20_robomimic_guidance_2026-12-03.md` §Sweep (16:35); `exp_21_redirect_select_2026-12-03.md` §Asset purge and restore.
- **IDQL and DQL baselines.** "fell to ~0 on that policy by 3–4M env steps". Source: `exp_15_window_rule_2026-11-24.md` §6.
- **Select and guidance on td20.** Every select cell −3.5 to +10 pp, "no structure"; "The maximum over 32 cells is
  inflated by selection"; guidance "is also ≈ 0". Null task for this energy. Source: `exp_23_robomimic_select_2026-12-05.md`
  §td20 select.
- **td20 continuation.** Checkpoint lost in the 2026-12-03 netscratch purge, still missing on 2026-12-04 (Drive rate
  limit): "td20 needs the zoo file first". Source: `exp_21_redirect_select_2026-12-03.md` §Asset purge and restore.

## Diffusion Policy (Chi et al.) low-dim transformers

### transport_mh
- **"k2 beats k0 (DSRL)".** k2 57 % vs k0 51 % (`exp_15`). Confounded: an input-matched k0 (actor sees x_T) reaches 61 %
  mean at 2M vs k2 63 %: "k2 - k0: +.12 state-only, +.02 input-matched ... here the input, not the step, carries the
  gain." Source: `exp_15_window_rule_2026-11-24.md` §1; `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening (2026-12-03
  afternoon).
- **Interim gap table "3 of 3".** k0 51 / 29 / 29 %, k2 57 / 39 / 37 %. Superseded by 2M finals: k0 46 / 38 / 68 %, k2
  64 / 62 / 62 % ("k2 ahead in s1, s2; s3 k0 ahead"). The seed-1 k0 value changes (51 vs 46 %), unresolved. Source:
  `exp_17_libero_pro_2026-12-01.md` §Re-plan (2026-12-02) & §2026-12-02 evening (2026-12-03).
- **Interim input-matched k0 at 1.66M.** 52 / 44 / 58 %. Superseded by 2M finals 68 / 64 / 52 %. Source:
  `exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening (2026-12-03 & 2026-12-03 afternoon).

### Diffusion Policy CNNs
- Excluded: "effectively deterministic (per-dim action std ~3e-4 across noises ...)". Source:
  `exp_15_window_rule_2026-11-24.md` §1.

## D3IL Avoid, DPPO diffusion MLP (K = 8; Michael exp15–exp29)

### m1 (avoid_d56)
- **"Selection cannot leave the support; gradient leaves it by crashing" (gap 8).** Corrected in wave 3: "Late single
  gradient step can leave the support (correction of the gap-8 reading above, which held only for gap 8)" (m1 gap 7: k7
  +83 pp, 18 % collisions). Source: `exp_21_redirect_select_2026-12-03.md` §Wave 2 results & §Wave 3 results.
- **"k2–k4 solve it at 12k env steps, k0 at 28k" (DSRL, one seed).** Not reproduced: the `exp_17` gap study is a saturated
  tie (k0 and k3 100 % in 3 seeds), and `exp_25` (m1 gap 5, stochastic success at 8k, 2 seeds) gives k0 100, k2 94, k4 82,
  k6 34 %; "The window rule's k3 / k4 is also slower than k0-k2". Source: `exp_15_window_rule_2026-11-24.md` §1;
  `exp_17_libero_pro_2026-12-01.md` §Re-plan (2026-12-02); `exp_25_dsrl_vs_select_2026-12-06.md` §Results;
  `STEERING-RESULTS-2026-12-06.md` §8.
- **Obstacle margin .04 on gap 6.** Gradient k7 target rate 10.6 % vs base 37.5 % (160 episodes): "TOO WIDE" (gap-6
  corridor ~2 cm); margin .06 "closes the corridor of gap 6" (+26 pp). Kept as data points only. Source:
  `exp_22_step_estimator_2026-12-04.md` §Unstated choices; `exp_24_iterated_select_2026-12-06.md` §Aligned-energy test m1 g6.
- **Open-loop energy gain as a usefulness predictor.** N = 8, k0: gap 5 .043 vs gap 8 .047, yet gap 8 is never reached:
  "The open-loop gain does not predict usefulness". Source: `exp_22_step_estimator_2026-12-04.md` §When is select useless.
- **DSRL k0 seed 1, gap 5.** Collapsed at the 12k eval and "stays at 0 at 15k". Source:
  `exp_25_dsrl_vs_select_2026-12-06.md` §Results (Stability).
- **exp21 32-episode gate.** m1 base 16 %, 41 % collisions; b3:4 94 % success with 6 % collisions; gradient k3 at .003
  28 % with 72 % collisions. Superseded by the 400-episode runs (base 25.8 %). Source:
  `exp_21_redirect_select_2026-12-03.md` §robomimic Avoid (fork) & §Avoid results.
- **Iterated / three-stage select as a better use of compute (exp24 hypothesis).** Did not hold on m1 g5 or m1 g6.
  Recorded as a negative result, not a retraction. Source: `exp_24_iterated_select_2026-12-06.md` §Iterated select m1 g5 & g6.

### m2 (avoid_d57)
- **Transferring m1's calibration to m2.** push-cal regrets N = 4 / 8 / 16: .11 / .29 / .11 (does not transfer). Replaced
  by per-policy calibration. Source: `exp_22_step_estimator_2026-12-04.md` §Results (A).
- **DSRL k0 on gap 5.** "both m2 g5 k0 DSRL runs (seeds 1 and 2) collapsed at the 12k eval". Source:
  `exp_26_value_energy_2026-12-07.md` §Result 2026-12-07 09:10 (citing `exp_25`).
- **Held-out gap 7 step predictions.** push-cal mean regret .068 and push-free .065, both worse than a fixed k3 (.038).
  Source: `exp_24_iterated_select_2026-12-06.md` §Held-out cells, first results.
- **Two values for one cell.** Gap 6 k6–7 gradient +34 (`exp_21`) vs +35 pp (`exp_22`); gap 7 k7 gradient +16 (regime
  table) vs +15 pp (hybrid section). Unresolved. Source: `exp_21_redirect_select_2026-12-03.md` §Wave 3 results;
  `exp_22_step_estimator_2026-12-04.md` §When is select useless; `exp_24_iterated_select_2026-12-06.md` §12-cell regime
  table vs §Hybrid results.

### m3 (avoid_d58)
- **Gap 8 first gradient result.** "A late gradient step wins: k7 +.37" (PRELIMINARY). The final at the larger targets is
  +65 pp (100 % target rate, 0 collisions); +37 is the small-target value. Source:
  `exp_24_iterated_select_2026-12-06.md` §Held-out cells, first results vs §Held-out: m3 g8 gradient.
- **Aligned select on gap 8 vs N.** "Not monotone in N: N=4 / 8 at k0 give only +.12 / +.17 ... no explanation yet."
  Source: `exp_24_iterated_select_2026-12-06.md` §Collision-aware select on m3 gap 8.
- **Aligned-estimator example "push-cal k6 (.28) vs truth k0 (.89)" (gap 5).** .89 matches no gain for the cell (+70.75 pp
  at k0, N = 16); these are target rates (base .185 + .71 ≈ .895), not gains. Source:
  `exp_24_iterated_select_2026-12-06.md` §Does the step estimator follow the aligned energy.
- **DSRL seed-1 runs.** Hit the 5 h limit at ~12–13k env steps; gap 8 k0 seed 1 collapsed (0 % at 12k). `exp_26`'s m3
  critics are seed 2 for this reason. Source: `exp_25_dsrl_vs_select_2026-12-06.md` §Results;
  `exp_26_value_energy_2026-12-07.md` §Setup.
- **exp26 m3 26-episode preview.** Base 4 %; b0:4 92 %, 4 % collisions; b0:64 81 %; b7:4 4 %; b7:64 12 %; k7 15 %; all
  23 %. The author marks it "not a result". Source: `exp_26_value_energy_2026-12-07.md` §Progress log (02:55, timing pilot
  66839430).
- **exp26 first 400-episode m3 rows.** Critic trained at k0, N = 2 success: b1:2 56 %, b2:2 55 %, b3:2 49 %, b4:2 41 %,
  b5:2 30 %. Preliminary; superseded by the final m3 grid (consistent). Source: `exp_26_value_energy_2026-12-07.md`
  §Progress log (03:20).

### Avoid, pooled over cells
- **exp25 DSRL metrics.** "Missing early evals. No evaluations ran between 1k and 4k env steps"; "Degenerate k0 det evals"
  (deterministic actor + deterministic reset → 50 identical episodes); "the first summary's 'AUC 0.800' rows for k0 were
  exactly this" (RETRACTED). Replaced by stochastic success at 8k. Source: `exp_25_dsrl_vs_select_2026-12-06.md`
  §Measurement problems.
- **exp25 stochastic table file.** `figures/exp25_stoch_table.txt` contains only `/bin/bash: /.venv-pi05/bin/python: No
  such file or directory`; the table exists only in the note. Source: `figures/exp25_stoch_table.txt`;
  `exp_25_dsrl_vs_select_2026-12-06.md` §Results.
- **exp25 collapse at the 12k eval.** Success < 20 % for k0 in 10 of 12 runs, k2 5 of 12, k4 and k6 0 of 12; "Most recover
  by 15k"; cause "unexplained". Source: `exp_25_dsrl_vs_select_2026-12-06.md` §Results (Stability).
- **"The tolerated push measures how far the energy can be trusted."** Retracted: "the push estimator does not detect
  alignment". Under the aligned energy push-cal regret .146 vs .076 for always-k0 (verdict "NO"). Source:
  `exp_24_iterated_select_2026-12-06.md` §Does the step estimator follow the aligned energy.
- **Aligned hybrid "worse than select alone".** Corrected: "holds for 2 of 4 cells only". Source:
  `exp_24_iterated_select_2026-12-06.md` §Gradient and hybrid under the aligned energy, all 4 cells.
- **Select beats gradient on a learned value by "+.4-.6".** Corrected 2026-12-07 to "+.24 to +.63" (the old range "held
  on m3 only"). Source: `exp_26_value_energy_2026-12-07.md` §Final results (Verdict 3).
- **N × k law "17 of 18" critic runs.** Corrected to "15 of 16". Source: `exp_26_value_energy_2026-12-07.md` §exp26 overall.
- **max-gain and gain-safe step rules.** "always choose k0 (regret 0.45)". Source: `exp_22_step_estimator_2026-12-04.md`
  §Results (A).
- **Support rule (≥ ~0.2 → select, else gradient).** Read post hoc from 8 cells; right on 3 of 4 held-out cells, missed
  m3 g8. Source: `exp_22_step_estimator_2026-12-04.md` §When is select useless; `exp_24_iterated_select_2026-12-06.md`
  §12-cell regime table.
- **Seed-1 "first, partial" probe-rule rows.** Regrets .017 / .040 (3 cells). Superseded by all 6 cells: .030 / .033.
  Source: `exp_24_iterated_select_2026-12-06.md` §Seed-1 replicate (3 cells) vs §Results 2026-12-07 early morning (6 cells).
- **Number restatements.** m1 gap 6 best gradient +50 (`exp_22`) vs +49 (`exp_21`) vs 0.495 in `cost_gain.csv`: all three
  round the CSV value 49.5 pp. Source: `exp_21_redirect_select_2026-12-03.md` §Wave 3; `exp_22_step_estimator_2026-12-04.md`
  §When is select useless; `figures/exp24/cost_gain.csv`.
- **exp26 partial reads during the 2026-12-07 cluster outage.** E.g. m3 g8 DSRL-critic-at-k6 "k0 gain .34 → −.03 at
  N=32, collisions .70"; "m1 g6 and m3 g8 follow predictions 1 and 3". Superseded by the completed second-gap grids;
  consistent with them. Source: `exp_26_value_energy_2026-12-07.md` §Status 2026-12-07 10:10.
- **exp28 "partial read at 18:00" success rates for Avoid.** "m1 g5 b3:8 1.000 (base .258)"; "m3 g5 b0:8 .998 (base
  .185)"; "m1 g5: .993 at N4 → .600 at N32" for k0. Preliminary; superseded by the `exp_27` final grids. Source:
  `exp_28_robomimic_value_2026-12-07.md` §Partial read at 18:00.

## DPPO Furniture-Bench diffusion MLP (ta8 / td100; Charles exp_6)

### one_leg_low
- **LC4 trust-region gain.** Det 60 % at 15.1M env steps (+15 pts), back to 42 % at 29.6M: "a transient gain (+15 pts at
  15M) that is not held." Replaced by the 8×-actor stabilization (72 % at 44M, prelim., 1 seed). Source:
  `exp_6_furniture_2026-11-06.md` §Progress Log (19:00, 19:30, 2026-11-07 00:40).
- **LC1 / LC2 learning checks.** Det 44.4 → 10.8 % (LC1); 43.9 → 0.0 % (LC2, "collapsed fully"). Source:
  `exp_6_furniture_2026-11-06.md` §Progress Log (15:12) & §Results (`Phase 0: learning checks`).
- **Cancelled stabilization variants.** `stab_n256` 41 → 31 % ("falling, below base"); `stab_tr_lr1e-4` 43 → 29 % ("below
  base, no trend"); `stab_n256_tr_lr1e-4_ags16` 40 → 30 %; `stab_ws0.25` flat 43 % ("the bound is too tight");
  `stab_b1024_u128_ags16_buf8M` 45 → 25 % ("same early collapse"). Source: `exp_6_furniture_2026-11-06.md` §Progress Log
  (21:20, 21:55, 23:35, 2026-11-07 00:40).
- **Crashed `stab_ags4_buf8M`.** 43 → 57 %, then a PhysX `cudaMainGjkEpa` failure after 2.4 h (23M env steps); "the process
  then exits 0, so the job looks COMPLETED". Source: `exp_6_furniture_2026-11-06.md` §Progress Log (2026-11-07 00:15).
- **k0 at n = 2048.** "printed one training episode then made no progress ... (no error)"; not reproduced. Source:
  `exp_6_furniture_2026-11-06.md` §Progress Log (15:10).
- **Residual SAC β = 0.3.** Untrained residual 0.0 % vs base 44 %: "β=0.3 is far too large here". Replaced by β = 0.05
  (smoke only). Source: `exp_6_furniture_2026-11-06.md` §Progress Log (14:08, 21:20).
- **Unfinished.** The stabilized run's seed-2 replicate was at 41 % when last logged; no final. Source:
  `exp_6_furniture_2026-11-06.md` §Progress Log (2026-11-07 00:40).

### lamp_low and round_table_low
- **The sweep.** 19 runs over all three tasks, launched 2026-11-07 10:30, "Sweep cancelled by user" 11:00; no results.
  lamp fixed k0 (58697200) "ended after 4 min with exit 0 (not investigated)". Source: `exp_6_furniture_2026-11-06.md`
  §Progress Log (2026-11-07 10:30, 11:00).

## Toy diffusion policy, 2D point mass (exp14 Stage 0)

- **Stage 0 as preregistered (P = 16, seed 1).** Route width 3.06 [2.44, 3.39] vs null 5.52 [3.09, 8.10]: "the null's
  16-point bootstrap interval overlaps the policy's, so (a) fails." Replaced by the P = 64 design. Source:
  `exp_14_critical_windows_2026-11-10.md` §Progress Log (2026-11-10 21:46).
- **Gate seed 6 pass.** Superseded: it "used the biased exact-posterior null". Replaced by seed 7 (3.41 vs 6.46). Source:
  `exp_14_critical_windows_2026-11-10.md` §Progress Log (2026-11-10 22:29, 22:55).
- **Gate seed 8.** (a) fails: "the intervals overlap by 0.47". Counted in the accepted 8 / 9. Source:
  `exp_14_critical_windows_2026-11-10.md` §Design change 4 & §Progress Log (2026-11-10 23:25).
- **Two-rise branch.** False positives (ΔBIC 14.9 at P = 16; 17.2 on PC2 at seed 7); dropped by the user (Design change 3).
  Source: `exp_14_critical_windows_2026-11-10.md` §Design change 3 & §Progress Log (21:46, 22:55).
- **Top-of-chain check at P = 16.** Failed twice in the power diagnostic (one energy-test p = 0.004 among 18 tests; one
  \|R(t=99)\| = 0.056 vs the 0.05 threshold); the note calls both "threshold artefacts"; not a gate. Source:
  `exp_14_critical_windows_2026-11-10.md` §Progress Log (2026-11-10 22:30).
- **Charles's windows report: "width is 3.1 against 5.5 ... passed this check in 8 of 9 repeats".** 3.1 / 5.5 are the
  failed seed-1 P = 16 numbers (`exp_14` 21:46); 8 / 9 is the P = 64 final procedure (`exp_14` §Design change 4). Source:
  `CS2243Project-charles/report/windows/index.html` §Check (Toy check caption); `exp_14_critical_windows_2026-11-10.md`.

## π0 (`pi0_libero`), LIBERO-10 (Charles exp_7–exp_10)

- **exp_7 fixed k > 0 and adaptive runs.** E.g. task 8 k3 det 8 %, task 4 k3 20 %, task 6 k3 52 %; adaptive picked k9
  in ~45 % of chunks. Confounded by the setup: tiled noise is off-distribution (base mean 87 % full vs 15 % tiled) and
  "The 1600-d x_T observation alone destroys k=0 DSRL learning" (control: task 4 det 14 % vs 82 %). Replaced by `exp_9` /
  `exp_10` low-frequency noise + a_base: k3 93 / 98 / 95 % on tasks 4 / 6 / 8. Source: `exp_7_pi0_libero_2026-11-07.md`
  §Progress Log (09:05) & §Results; `exp_8_structured_noise_2026-11-08.md` §Progress Log (14:45);
  `exp_9_lowfreq_abase_2026-11-08.md` §Results.
- **exp_8 structured-noise runs.** Results section never written; interim values only in log. Superseded by `exp_9`.
  Source: `exp_8_structured_noise_2026-11-08.md` Status & §Progress Log (14:45).
- **Charles's caption "On task 8 every method briefly collapses at the first eval (50k steps)".** Only some seeds collapse:
  k0 2 / 62 / 72 %, k3 0 / 2 / 56 %, adaptive 66 / 92 / 2 %. Source: `CS2243Project-charles/report/index.html` (`Seeds c`
  caption); `CS2243Project-charles/report/assets/data/pi0_seeds_curves.json`.
- **"Fresh agent" noise-pattern rows.** They test tiling + tanh scale shrink only, "not any pattern a trained agent
  learned" (Fable caveat). Source: `exp_7_pi0_libero_2026-11-07.md` §Progress Log (10:50).
- **exp_9 smokes.** Task 8 k3 det 92 → 2 % in 33k steps (entropy 32.7 → −2.6); adaptive check "Far too early to judge".
  Smoke only. Source: `exp_9_lowfreq_abase_2026-11-08.md` §Progress Log (17:10, 19:30).
- **exp_7 sweep, mean of the last 3 deterministic evals per task (k3 / k6 / k8 / adaptive).** Task 4 14.7 / 33.3 / 38.7 /
  30.0 %; task 6 45.3 / 62.7 / 59.3 / 62.7 %; task 8 8.0 / 13.3 / 29.3 / 29.3 % (`pi0_final.json`). The `exp_7` log's
  last evals differ (task 4 det 0.20 / 0.34 / 0.50 / 0.30; task 8 det 0.08 / 0.10 / 0.30 / 0.32); the first bullet above
  quotes last single evals. Same confound: `exp_8`, "exp7 k>0 runs were handicapped twice, by tiled noise (diagnostic) and
  by the raw x_T input." Source: `exp_7_pi0_libero_2026-11-07.md` §Progress Log (09:05);
  `exp_8_structured_noise_2026-11-08.md` §Progress Log (14:45); `CS2243Project-charles/report/assets/data/pi0_final.json`.
- **exp_7 reading "Every k>0 run ends far below plain pi0 ... the trained agent is actively making the policy worse".**
  Explained by the two confounds, not by the step; with the `exp_9` layout k3 matches k0. The adaptive drift to k9 (~45 %
  of chunks) also disappeared with the k-entropy fix ("No drift toward late steps"). Source:
  `exp_7_pi0_libero_2026-11-07.md` §Progress Log (09:05); `exp_9_lowfreq_abase_2026-11-08.md` §Results.
- **exp_8 structured noise with x_T in the agent input, k0, b = 1 / b = 2.5.** Mean of the last 3 det evals: task 4
  78.7 / 65.3 %, task 6 80.7 / 83.3 %, task 8 74.0 / 65.3 %. Its own control shows "The 1600-d x_T observation alone
  destroys k=0 DSRL learning". Superseded by `exp_9`'s structured + a_base runs (84.7 / 86.0 / 87.3 %). Source:
  `exp_8_structured_noise_2026-11-08.md` §Progress Log (14:45); `exp_9_lowfreq_abase_2026-11-08.md` §Results;
  `CS2243Project-charles/report/assets/data/pi0_final.json`.
- **exp_7 learning checks on task 4 (400k env steps, tiled noise).** k0 final det 52 % / stoch 59 % (200 eps) vs base
  72 %; adaptive stoch ending 0.56; fixed k6 + full x_T 0.12–0.34 ("no clear trend", cancelled at 55 min). Superseded by
  the 1M sweep (itself confounded for k > 0). Source: `exp_7_pi0_libero_2026-11-07.md` §Progress Log (19:00).
- **exp_7 / exp_8 / exp_9 smokes.** `exp_7` adaptive GPU smoke det 0.86 → 0.00 at 32,761 steps; `exp_8` task 8 structured
  b = 2.5 det 0.74 → 0.40 at 21.5k ("too short to read anything into"); `exp_9` adaptive keep 0.72 → 0.30, adaptive detach
  0.74 → 0.04 at 21.8k. Early collapses that full runs recovered from. Source: `exp_7_pi0_libero_2026-11-07.md` §Progress
  Log (21:15); `exp_8_structured_noise_2026-11-08.md` §Progress Log (10:25); `exp_9_lowfreq_abase_2026-11-08.md` §Progress
  Log (19:30).
- **Failed runs (no data lost).** LIBERO worker EOFError killed `exp_7` t4_ad 58796596 and t6_k0 58796597, `exp_8` t6
  control 58944002, `exp_9` t4_k3 59007658; all resubmitted fresh and completed. Source: `exp_7_pi0_libero_2026-11-07.md`
  §Progress Log (21:50); `exp_8_structured_noise_2026-11-08.md` §Progress Log (14:45); `exp_9_lowfreq_abase_2026-11-08.md`
  §Progress Log (17:50).

## π0.5 (`pi05_libero`)

### LIBERO-10 #8 and LIBERO-90 #14 / #28 / #77 (Charles exp11–12; Michael exp15–16)
- **LIBERO-90 base at 20 episodes (exp11).** E.g. #14 35 %, #28 35 %, #77 30 %, #82 25 %. Why: "exp11's 20-episode
  numbers were optimistic" (`exp_16`). Replaced by 50-episode qf10 bases: #14 26 %, #28 50 %, #77 20 % (`exp_12`) and the
  `exp_16` screen (#82 70 %). Source: `exp_11_pi05_port_2026-11-09.md` §Results; `exp_12_pi05_libero_2026-11-09.md` §Step 1;
  `exp_16_multitask_windows_2026-11-30.md` §Progress Log (2026-11-30).
- **#14 and #77: window-rule step k6 learns faster.** #14 seed 0: k6 84 % vs k0 74 % (~2× faster); "seed 1 did not
  replicate it" (k6 68 % vs k0 77 %); two-seed means k0 76 % vs k6 76 %. Same on #77: seed 0 k6 99 % [first ≥ 90 at 50k]
  vs k0 96 % [100k], two-seed means 94 vs 93 %. Source: `exp_15_window_rule_2026-11-24.md` §4.
- **#14 window step "k6".** `exp_15` rounded the midpoint 6.96 to 7.0; `exp_16`'s exact floor rule gives k5. Source:
  `exp_16_multitask_windows_2026-11-30.md` §Progress Log (2026-11-30).
- **Similar-task interference at k0 (group S {74, 77, 79}).** Transfer −31 pp (seed 0). "replicates in direction but not
  size (gap to k6: .32 seed 0, .06 seed 1)". Source: `exp_16_multitask_windows_2026-11-30.md` §Results & §Results round 2.
- **Two-task pair {74, 79} at window k6.** 8 / 43 %: "collapse, unexplained; one seed". Source:
  `exp_16_multitask_windows_2026-11-30.md` §Results round 2.

### LIBERO-PRO libero_object x0.3 / y0.3 / swap (Michael exp17–21)
- **P1 interim, seed 0.** Task 0 k0 96 % vs k6 58 % at 50k; task 1 96 vs 46 %. Superseded by P1 complete: "Every task is a
  tie across k within seed noise". Source: `exp_17_libero_pro_2026-12-01.md` §Progress Log (22:20) & §Re-plan (2026-12-02).
- **Constant-noise tickets, seed 0: k3 / k6 beat k0 on search tasks.** Top-3 mean +9 / +11 pp vs +1 pp. "The seed-0
  search-task advantage of k3/k6 over k0 did NOT replicate (seeds 1, 2: k0 tickets +.08 to +.13)." Source:
  `exp_18_tickets_2026-12-02.md` §Results & §Replication.
- **exp18 transfer deltas.** Caveat: base from stochastic episodes on inits 25–49, DSRL from det evals on all 50 inits.
  Source: `exp_18_tickets_2026-12-02.md` §DSRL zero-shot transfer.
- **Guidance single-step gains at inits 0–24.** k1 +10.0, k4 +10.0, k2 +8.0, k7 +6.7, k5 +5.3 pp. On held-out inits 25–49:
  k1 0.0, k4 −0.7, k2 −3.3, k7 0.0, k5 −2.0 pp (early/mid single steps regress to base). What held: all steps +10.7 pp,
  k9 +6.7 pp. Source: `exp_19_guidance_2026-12-03.md` §Progress Log (2026-12-03 night, Held-out confirmation).
- **"place HURTS on y0.3".** Retracted: it "came from the first tasks only (task-major order); on all 10 tasks y0.3/place
  is +.05..+.07". Source: `exp_19_guidance_2026-12-03.md` §Broad sweep (22:40).
- **exp19 λ = 4 rows and the old uncalibrated grid.** λ = 4 conditions are no-ops (base replicates 39–43 %); old-grid
  rows are uncalibrated. Source: `exp_19_guidance_2026-12-03.md` §Progress Log (12:15, 14:30, 15:00).
- **exp19 interim grid (29 %).** "best late single step ... at +3-7% vs +33-55% sampler time"; "gated / hover / reach give
  +.15..+.36 on swap and y0.3". Superseded by the 99 % grid (+4 % vs +52 %; swap +10 to +24, y0.3 +5 to +26 pp). Source:
  `exp_19_guidance_2026-12-03.md` §Broad sweep (evening vs 22:40).
- **Pre-deployment step estimator.** Spearman .57 (n = 11), caveat: "a trivial 'always late' prior also predicts [it]".
  Source: `exp_19_guidance_2026-12-03.md` §Framing (2026-12-03 night).
- **Shift screens x0.2 / x0.4 / y0.2 / y0.4.** "died with its host job" (FAILED). Source:
  `exp_17_libero_pro_2026-12-01.md` §Progress Log (22:20).
- **Multi-task P2, k6 seed 1.** Crashed 3× (EGL, exit −6) at 600k; "the retry loop ... then exited 0, hiding the failure"
  (fixed); resumed. The first P2 pack was OOM-killed. Source: `exp_17_libero_pro_2026-12-01.md` §Progress Log (22:20);
  `exp_18_tickets_2026-12-02.md` §Replication (2026-12-02 bottom).

### Unperturbed libero_object / libero_spatial / libero_10 (Michael exp21, exp24)
- **Redirect v1 (jobs 66004667 / 66004673).** INVALID: targets drawn from `<obj>_to_robot0_eef` relative vectors; "do not
  pool with v2". Replaced by the v2 runs. Source: `exp_21_redirect_select_2026-12-03.md` §Jobs.
- **libero_goal flip-rate probe.** FAILED: the target is a region, "No fallback was added". Source:
  `exp_24_iterated_select_2026-12-06.md` §Flip-rate probe results.
- **exp24 inits-0–9 reading "k2 lifts as much as k9 at large λ" (libero_10 redirect).** Inits 0–9: k2 +36 vs k9 +30 pp.
  On inits 10–29: k2 +22 / +26 vs k9 +33 / +38 pp (preregistered part 1 FAILED). Source:
  `exp_24_iterated_select_2026-12-06.md` §π0.5 k2 replicate.

### π0.5, failed runs re-run with no data lost
- `exp_12`: 8 jobs failed within 3 min (wandb 0.31), 2 runs crashed with LIBERO SIGABRT; `exp_17`: P2 pack OOM-killed
  (rerun at 120 GB); `exp_19`: EGL worker aborts (resumed); `exp_16`: `exp_15` multi-task adaptive arm preempted on
  requeue (resubmitted on kempner). Source: `exp_12_pi05_libero_2026-11-09.md` §Progress Log;
  `exp_16_multitask_windows_2026-11-30.md` §Progress Log; `exp_17_libero_pro_2026-12-01.md` §Progress Log;
  `exp_19_guidance_2026-12-03.md` §Broad sweep.

## Charles's report (stale text)

- Fig 7 promises "Top-3-k restriction, noise trust region, best-of-N at eval, entropy target for k"; only ρ = 0.25 on can
  exists (+1.2 pp, one seed). Fig 3b–c JSON: "denoising loss on executed actions is not computed yet". Fig 6 JSON: "Phase
  labels from obs are pending." Source: `CS2243Project-charles/report/index.html` (`MAIN_FIGS`);
  `CS2243Project-charles/report/assets/data/{fig7_ablations,fig3bc_distance,fig6_k_usage}.json`.
- The "Seeds" intro says "Data as of Nov 10, 12:27", which is older than the final `transport_seeds_final.json` (Nov 15).
  Source: `CS2243Project-charles/report/index.html` §Three seeds;
  `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.

---

## Preregistered predictions that failed

### DPPO robomimic can
- `exp_4`: k7 at noise bound c = 3 "should reach ≈ .90+" if authority is the whole story; observed 85.2 %. Source:
  `exp_4_bound_sweep_can_2026-11-04.md` §Hypothesis & §Progress Log (23:40).
- `exp_28d` (3): "β 1 keeps k0 at N=64 above β 0": −3 pp (12.5 vs 15.5 %), FALSIFIED. P5 (β = 1 raises k0 at N = 16):
  +1.0 pp, "within noise. Not informative". Source: `exp_28_robomimic_value_2026-12-07.md` §Results & §exp28d.
- `exp_28c`: "M = 1,000 within .05 of M = 4,000": −17 pp, FALSIFIED. "M = 100 keeps ≥ half the gain at N = 4": +13.0 of
  +46.5 pp, FALSIFIED. Source: `exp_28_robomimic_value_2026-12-07.md` §Results.
- `exp_28e` (1) (can + square): all 12 cells within ~.10 of the original: 6 / 12, FALSIFIED. Source:
  `exp_28_robomimic_value_2026-12-07.md` §exp28e replicate result.
- `exp_29` check 3 ("at N = 16, the best k ≥ 1 selection gain exceeds k0's"): fails on can (k4 +27.0 vs k0 +28.5 pp;
  within noise). Passes on square and transport (2 of 3, "PASS as written"). Source:
  `exp_29_renoise_control_2026-12-08.md` §Final.

### DPPO robomimic square
- `exp_28d` (3): β = 1 keeps k0@N64 higher: −1 pp (18.5 vs 19.5 %), FALSIFIED. P5: +1.5 pp, within noise. Source:
  `exp_28_robomimic_value_2026-12-07.md` §Results & §exp28d.
- `exp_28c`: "M = 1,000 within .05": −13 pp, FALSIFIED. "M = 100 keeps ≥ half": +7.5 of +39 pp, FALSIFIED. "a weaker
  critic loses more at N = 16": "no clear order". Source: `exp_28_robomimic_value_2026-12-07.md` §Results.
- `exp_28e` (1): shared with can, FALSIFIED. Source: `exp_28_robomimic_value_2026-12-07.md` §exp28e replicate result.

### DPPO robomimic transport (td100)
- `exp_13` early dip: "Kick + zero-init removes the dip ... A lower starting entropy should shrink it." Failed: "none of
  the three fixes prevents the dip"; kick + zero-init worst (17–21 % → 0 %). Cancelled at 1.66M. Source:
  `exp_13_kick_headroom_dip_2026-11-10.md` §Expected results & §Progress Log (2026-11-11 09:40).
- `exp_14` Rule 2 ("Windows differ across phases"): fails; cluster-label phase-median gap 0.42 steps, p = 0.66. Source:
  `exp_14_critical_windows_2026-11-10.md` §Results.
- `exp_14` Rule 1 for the critic value: 11 / 319 vs 0, a 3.4-point difference < the 10-point margin, fails for value.
  Source: `exp_14_critical_windows_2026-11-10.md` §Results.
- `exp_13` equal strength: "If k only acts as an authority dial, matched strength makes k=0/3/5/8 tie." No verdict in the
  note (`k3_eq` 88.3, `k5_eq` 90.8, `k8_eq` 84.5 vs k0 83.2 %, 1 seed). Not evaluated. Source:
  `exp_13_kick_headroom_dip_2026-11-10.md` §Expected results & §Progress Log (2026-11-14 06:19).

### Toy diffusion policy, 2D point mass
- `exp_14` Stage 0: expected "Stage 0 passes". Failed criterion (a) on the preregistered run (seed 1, P = 16) and on gate
  seed 8 (final procedure). Source: `exp_14_critical_windows_2026-11-10.md` §Expected results & §Progress Log (21:46, 23:25).

### Diffusion Policy transport_mh and square_mh
- `exp_15` §1 preregistered window rule (k* = 2): misses the best step on both (`transport_mh` CEM best k6 51 %;
  `square_mh` CEM best k0 87 %, DSRL k0 91 %). Source: `exp_15_window_rule_2026-11-24.md` §1.

### D3IL Avoid
- `exp_25` (all 6 cells): "DSRL's best step = aligned select's best step, per task": NOT SUPPORTED. DSRL ranks k0 ≈ k2 >
  k4 >> k6 in every cell; m2 g7 (select predicted k4; DSRL k0 100 vs k4 83 %) and m1 g5 disagree. The window rule's k3 /
  ≈k4 is also not DSRL's best (k4 slower than k0–k2 in 6 / 6). Source: `exp_25_dsrl_vs_select_2026-12-06.md` §Results.
- `exp_25` Part 2 reward swap ("attractor reward → later best step; collision-aware → early"): supported only on m1 g6
  (1 of 3 cells, one seed); "the collision-aware reward does not fix the early steps on m1 g6, contrary to the
  prediction". Source: `exp_25_dsrl_vs_select_2026-12-06.md` §Part 2: reward swap.
- `exp_24` large N ("with the aligned energy the gain saturates at k0-k1"): FAILED, driven by m2 g5 and m3 g5: "The
  collision-aware energy is also exploitable once N is large". Source: `exp_24_iterated_select_2026-12-06.md` §Results
  2026-12-07 early morning (Large N).
- `exp_24` regime rule on held-out m3 g8 (select ≥ gradient): FAILS; gradient k7 +65 pp vs best select +17 (attractor) /
  +51 pp (aligned). Source: `exp_24_iterated_select_2026-12-06.md` §Held-out: m3 g8 gradient & §Collision-aware select on
  m3 gap 8.
- `exp_26` P2 ("narrow k6 critic exploited sooner"): REVERSED on m2 g5 ("not seed noise") and on m2 g7. P1 (k0 peaks then
  falls) fails for the k6 critic on m2 g7 (ceiling cell). Source: `exp_26_value_energy_2026-12-07.md` §Result 2026-12-07
  09:10 & §Result 2026-12-07 14:25.
- `exp_27` per-cell checks: P3 FALSE on m3 g5 ("where neither critic is exploited"); P4 FALSE on m3 g8 ("no change"). The
  aggregate thresholds (P3 5 / 6, P4 5 / 6) were still met. Source: `exp_27_base_critic_2026-12-07.md` §Results;
  `figures/exp27/summary.txt`.

### π0 LIBERO-10
- None failed (`exp_10` §Setup: "LIBERO all ≥0.9 final; differences only in early learning" — held: all three methods
  reach 0.90–0.98 with AUCs within 0.03, `exp_10` §Analysis). Source: `exp_10_seeds_transport_libero_2026-11-09.md` §Setup
  & §Analysis.

### π0.5 LIBERO
- `exp_12` (LIBERO-10 #8, LIBERO-90 #14 / #28 / #77): "ad ≥ k0 if adaptive k helps on π0.5": not supported (ties within
  2.5 pp). Source: `exp_12_pi05_libero_2026-11-09.md` §Setup & §Analysis.
- `exp_16` group S dose-response ("interference shrinks as k approaches the window step ~6, and k past the window learns
  slower"): partially; the peak is at k4 (80 %), not k6; k9 67 %. Source: `exp_16_multitask_windows_2026-11-30.md` §Results
  round 2.
- `exp_16` pair {74, 79} "transfers": holds at k0 only (window k6 collapses to 8 / 43 %). Source:
  `exp_16_multitask_windows_2026-11-30.md` §Results round 2.
- `exp_24` libero_10 redirect, k2 replicate part 1 ("k2's lift within ±.08 of k9's at the large target"): FAILED on inits
  10–29 (k2 +22 / +26 vs k9 +33 / +38 pp). Part 2 held. Source: `exp_24_iterated_select_2026-12-06.md` §π0.5 k2 replicate.

### DPPO Furniture-Bench
- No preregistered prediction. The launch condition ("if k0 does not climb above base by ~100–150k updates, decide on the
  trust region / a smaller noise bound / a larger update budget") was not met by LC3 / LC4 at default settings. Source:
  `exp_6_furniture_2026-11-06.md` §Next Steps & §Progress Log (19:30).

---

## Source disagreements resolved

- **`exp_9`'s "exp7 tiled k=0 (mean of last 3)" 0.83 / 0.97 / 0.89 vs `exp_7`'s 0.82 / 0.96 / 0.94.** Resolved: `exp_9`
  quotes det L3 means from `pi0_final.json` (82.7 / 96.7 / 88.7 %), while `exp_7`'s progress log quotes single last evals.
  Source: `exp_9_lowfreq_abase_2026-11-08.md` §Results; `exp_7_pi0_libero_2026-11-07.md` §Progress Log (09:05);
  `CS2243Project-charles/report/assets/data/pi0_final.json`.
- **`exp_8` structured b = 1 on task 8: 0.70 (`exp_9`) vs 0.76 (`exp_8` log).** Resolved: L3 is 74.0 % (last 3 evals 76,
  76, 70 % in `pi0_final.json`); `exp_9` quoted the last single eval (0.70) while `exp_8`'s interim log read at 952k (0.76).
  Source: `exp_8_structured_noise_2026-11-08.md` §Progress Log (14:45); `exp_9_lowfreq_abase_2026-11-08.md` §Setup;
  `CS2243Project-charles/report/assets/data/pi0_final.json`.
- **Charles's "50-episode qf10 base .74 / .26 / .50 / .20" in `exp_15` §3.** Mapping: LIBERO-10 #8, LIBERO-90 #14, #28,
  #77. Source: `exp_12_pi05_libero_2026-11-09.md` §Step 1; `exp_15_window_rule_2026-11-24.md` §3.
- **`exp_13` "standard noise seed 1 k0 0.832" equals the `exp_10` 3-seed mean.** Both are correct: seed-1 L3 is 83.2 % and
  the 3-seed mean is also 83.2 % (seeds 83.2 / 84.2 / 82.2 %). Source: `exp_13_kick_headroom_dip_2026-11-10.md` §Progress
  Log (2026-11-14 06:19); `CS2243Project-charles/report/assets/data/transport_seeds_final.json`.
- **`exp_15` §2 transport "at 6M: k3 .885, k5 .868, k8 .823, k0 .793".** These are seed-1 L3 at ≤ 6M from
  `transport_6M.json`, superseded by 9M. Source: `exp_15_window_rule_2026-11-24.md` §2;
  `CS2243Project-charles/report/assets/data/transport_6M.json`.
- **Avoid aligned push-cal regret: .146 vs .149.** Resolved: .146 is mean regret over all 400 episodes (`aligned_estimator.py`,
  `exp_24` §Does the step estimator follow the aligned energy), whereas .149 is mean regret over held-out episodes 50–399
  (`probe_rule.py`, `exp_24` §Two-probe step rule & `STEERING-RESULTS-2026-12-06.md` §2).

## Still unresolved

- Transport td100: no input-matched k0 control, so the k3 / k5 > k0 gap is not separated from the x_T-input confound
  (`exp_17_libero_pro_2026-12-01.md` §2026-12-02 evening).
- Equal-strength adaptive k: "k=1–5" (`exp_10` log 2026-11-15 09:55) vs "k=0–5" (`exp_10` §Results) in 79 % of chunks at
  ~5.2M; `transport_k_choice.json` at 7.04M gives 66.4 % for steps 0–5 (a different time point).
- td20 base: 17 % (`exp_15_window_rule_2026-11-24.md` §6) vs "base stoch .14" (`exp_17_libero_pro_2026-12-01.md` §Re-plan
  2026-12-02); the protocol difference is not stated.
- DP `transport_mh` seed-1 k0: 51 % (`exp_17` §Re-plan 2026-12-02 & `exp_15` §1) vs 46 % (`exp_17` 2026-12-03 final).
- Avoid m2 g7 k7 gradient +16 (`exp_24` 12-cell regime table) vs +15 pp (`exp_24` hybrid section); m2 g6 k6–7 +34
  (`exp_21` §Wave 3) vs +35 pp (`exp_22` §When is select useless).
- Transport window midpoint "~6" (`exp_15` §2, mode-label / `exp_14` discrete choice) vs "9.0 vs 13.6" (`exp_15` §3,
  action midpoint).
- Square base 40 % in `exp_15` §6 vs 46.5–52.7 % everywhere else (protocol not stated).
- Fourth can residual-SAC run in `CS2243Project-charles/report/assets/data/app_stability.json` (two runs labelled `seed1`;
  probably β = 0.1 and β = 0.3).
- `exp_23` §Results "single step +.14 (k7 @ .15)" on can: raw `exp20/can/episodes.csv` gives k7 at .15 (+13.3 pp) and k0
  at .4 (+14.0 pp).
- Avoid `exp_15` m1 g5 DSRL: "one seed" (`exp_15_window_rule_2026-11-24.md` §Results) vs "GPU, 3 seeds for k0 / k3 / k6"
  (`exp_25_dsrl_vs_select_2026-12-06.md` §Link between the envs).
- Avoid bases: m2 g5 21 % / 21.25 % / 18–21 %; m1 g6 35.5 % (`exp_21`/`exp_24`) vs 36 % (`exp_25` Predictions table).
- Avoid `exp_25` m2 g5 reward-swap k2 at 15k: missing (`-`) in `exp_25_dsrl_vs_select_2026-12-06.md` §Part 2 table.
