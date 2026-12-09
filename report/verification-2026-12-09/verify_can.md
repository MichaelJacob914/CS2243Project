# Verification: tab "robomimic can" (doc node cde5ecb9-629e; local results-tabs-2026-12-09/tab_can.md) - 2026-12-09

Checked every number in tables and prose against original sources only (Michael's notes exp_0 .. exp_29, figures/exp28 and
exp29 summary.txt, raw exp20 episodes.csv / calib.json; Charles's report/assets/data/*.json, report/index.html, exp_0 .. exp_4).
Doc edits went in as direct edits (doc rev 1 -> 48). The doc tab has no "Did not hold" section (that block exists only in the
local file, for the Did-not-hold tab); its fixes were applied to the local file only. Local backup of the pre-fix file:
/tmp/verify_cansq/tab_can.orig.md. Line numbers below are in the ORIGINAL local file.

## Counts (table cells counted per value; ± se counted with their value)
- VERIFIED: ~760 numbers (all of Tables 1.1-1.4, 2.1, 2.3, 3.1-3.3, 3.5, 3.6, 4.1, 4.2, 4.4, 4.5, 5.1, 5.3, 5.4, the
  exp29 re-noise / selection columns of 4.3, model card values, headline / how-to-read / diagnostics numbers).
- DERIVED (arithmetic rechecked, all correct): ~140 (Table 1.1 gain columns from rounded L3 - 42.1 and L3 - no-RL;
  Table 3.4 regrets and means (k2 critic mean 2.25 shown as 2.3); 86.5 % = 39.5 + 47.0; 1.4x GPU-h; 27 % of k0 std;
  +7.9 pp; -30 pp; Table 4.3 re-noise-only successes = 39.5 + gain).
- DERIVED FROM RAW CSV (Table 2.2, recounted with awk): base 117/300 = 39.0 % and all 39 cells (13 settings x 3
  targets) match exactly, success and gain; λ -> target mapping via exp20/can/calib.json; mean realized disp rises with
  target in every row (checked).
- FIXED (MISMATCH -> source value): 5 numbers + 2 wrong bold/quote attributions (below).
- REMOVED (NOT FOUND / misattributed): 4 in the doc tab + 3 in the local Did-not-hold block.
- ADDED (derived, labelled): 2 cells (Table 4.3 k5 / k6 re-noise-only success).
- CITATIONS added / sharpened: 37 in the doc (sections, log timestamps, JSON keys); 6 more in the local Did-not-hold block.

## Fixes (old -> new; source)
1. Table 5.2 c = 1.5, k3 (line 361): 0.086 -> 0.085 (bound_sweep.json can k3 c1.5 action_std 0.08546).
2. Table 5.2 c = 2, k3 (l. 362): 0.142 -> 0.141 (0.14146).
3. Table 5.2 c = 3, k2 (l. 363): 0.362 -> 0.361 (0.36149).
4. Table 5.2 c = 3, k5 (l. 363): 0.224 -> 0.223 (0.22346). (Bolding unchanged; all still >= 0.0837.)
5. Table 5.3 how-to-read (l. 379): entropy "falls 2.03 -> 1.27 / 1.27 / 1.32" -> "(ρ = 0.5, seeds 1 - 3) falls 2.02 - 2.03 ->
   1.27 / 1.27 / 1.32 (... app_k_entropy.json, metric pi_k_entropy, env steps 0 and 1M)" (start values 2.0248 / 2.0275 / 2.0248).
6. Table 5.2 how-to-read (l. 365): quote "0.083 against 0.084" is not in the source -> (exp_4 'Hypothesis': "spread 0.083 ≈ 0.084").
7. Table 5.2 how-to-read (l. 367): prediction quote "k7 at c=3 should reach ≈.90+" -> cited to exp_4 'Hypothesis', spacing as
   in the note ("≈ .90+"), observed 85.2 % cited to Table 1.3.
8. Model card, success definition (l. 13): "(Charles counts it per chunk as sum(r - 1) > -1)" - no source contains this ->
   replaced by "(Michael's protocols: first reward > 0, episode stops, exp20 note 'UNSTATED CHOICES'; Charles's evals: any
   chunk with reward > -1, exp_2 'Base success re-check')"; horizon 300 cited to dsrl_can.yaml max_episode_steps.

## Removals
1. Table 2.1 how-to-read (l. 114): "guidance moves can by about one sixth of the base gap" - no source; arithmetic does not
   give it either (16 pp of a 60.5 pp gap = 0.26). Removed; kept "select ... about 2.5x more" with exp23 'Results' quote
   "Select beats gradient ~2.5x".
2. Table 2.2 how-to-read (l. 139): "(exp23 quotes se ~ 4 - 5 pp per 200-ep gain)" - exp23's "se ~.04-.05" is for its own
   200-ep select cells, not for exp20's 300-ep cells -> replaced by "(300 eps per cell; no se is reported for these cells)".
3. Model card (l. 7): "part D section 5" (an inventory reference, not evidence) -> "key base_policy_path" of dsrl_can.yaml.
4. Table 2.2 source (l. 120): "Not in any note; not reviewed." -> recount statement (see counts).
Local Did-not-hold block only:
5. (l. 435) quote "shown to be worse" - not in exp_1 -> "Why: same old input layout (x_T in Q(s,a)); exp_1 Analysis: "Q(s,a)
   should never see x_T"".
6. (l. 464) "part E item 10" -> "`fig7_ablations.json` (`pending` list; `rows` ρ = 0.25 delta +0.0117)"; "listed in the Fig 7
   caption" -> "listed as `pending` in `fig7_ablations.json`".
7. (l. 466) "part E item 12" -> "`app_stability.json` (two can `residual_sac` rows with run "seed1")" (values 54 / 46.5 and
   59 / 52.5 verified there).
8. (l. 455-456) misquote "winner's curse on a 48-cell grid at se .04, higher replicate base" -> paraphrase labelled as such,
   cited to exp28 'exp28e replicate result'. (l. 458) "within noise. Not informative" -> "within noise", "Not informative at
   N ≤ 16" (exp28 Results check 5). (l. 447) prediction quote corrected to exp_4's wording "If authority is the whole story,
   k7 at c=3 should reach ≈ .90+".

## Added (derived, labelled)
- Table 4.3 re-noise-only success k5 "–" -> 48.5 (derived), k6 "–" -> 45.5 (derived) = base 39.5 + re-noise gain +9.0 / +6.0
  (figures/exp29/summary.txt); source line now says r0 - r4, r7 come from exp29 'Interim result' and k5 / k6 are derived.

## Table 2.2 label (as required)
Source line now starts "Source: derived from raw episodes (no note reports them): awk count of `success` in
/n/netscratch/.../exp20/can/episodes.csv"; model card guidance-base row now "derived from raw episodes (no note reports
them): 117 / 300 successes in the base rows of exp20 episodes.csv, recounted with awk 2026-12-09".

## Citations added / sharpened (doc and local)
Model card: config key; success definition sources; best-of-N base -> figures/exp28 + exp29 summary.txt; other bases ->
exp28 'Runs' (66933216 COMPLETED line) and 'exp28e replicate result'. Table 1.1: exp_2 Progress Log 2026-11-04 09:10
(first det eval >= 80 %). Table 1.2: ρ = 0.25 L3 -> exp_2 Progress Log 09:10. Table 1.3: exp_4 Progress Log 2026-11-04 23:40.
Table 2.2: raw-CSV label + recount. Table 2.3: exp20 note 'Gate', Timing lines. Table 3.1: sampler cost -> exp23 'Results
(2026-12-06)'; N = 32 tie quote -> exp23b caveat. Table 3.2: exp28 'Results' + 'exp28d results'; critic stats -> exp28 'Runs'
job 66933216. Table 3.5: exp28 'exp28b / exp28c' val-AUC line + summary.txt 'critic M100 / M300 / M1000'. Table 3.6: exp28
'exp28e replicate result'. Preregistered checks: exp28 'Results' prediction checks + 'exp28d results' (1)-(2). Table 4.1:
exp_2 'Base success re-check' table. Table 4.2: exp_2 'No-RL per-k reference'. Table 4.3: exp29 'Interim result' + 'Final'.
Table 4.4: β = 0.1 and CEM -> exp_2 Progress Log 2026-11-04 09:10 / 2026-11-03 19:30. Select-on-DSRL-actor -> exp_2 Progress
Log 2026-11-03 19:00. Table 5.1: exp_1 Results 'Authority'. Table 5.2: exp_4 'Hypothesis' table; untrained values -> exp_4
Progress Log 2026-11-04 11:45. Table 5.3: app_k_entropy.json pi_k_entropy; fig6_k_usage.json (b). Table 5.4: exp23 'exp23b'
Results. Other diagnostics: window rule -> exp15 'Results' §1; gate -> exp20 'Gate'; MC critic -> exp28 'Runs'; base
variation -> model card rows; compute -> exp_0 'Single run' table (45.2 env steps/s, 15.7 ms), exp28 'Runs', exp29 'Runs',
exp23b 'Plan / method'.

## Checked and left as is (notable)
- Charles L3 vs LE: Table 1.1/1.2 L3 = can_results.json `final` (mean of last 3 evals); LE = fig2_sweep.json / fig5_summary.json
  `final_success` (last eval); LE mean ± SE = fig4_curves.json at 1M (adaptive 94.3 ± 0.3, random 92.7 ± 1.1). No mix-ups.
- Table 2.2 / exp23 "+.14 (k7 @ .15)": raw rows give k7 @ .15 = +13.3 and k0 @ .4 = +14.0; the tab already flags this.
- Figure rows: regret figure (k0 ~.11, k2 ~.02, k7 ~.29) and gain-vs-N panel labels checked against the PNGs in
  report/presentation-assets-2026-12-09/4_best_of_n/.

## Could not decide
- Model card "Base success, RL protocol": exp_2's re-check table is the source; Charles's report README says "Final success is
  the last deterministic eval", while can_results.json uses mean of last 3. The tab labels both (L3 / LE); no change.
- "Deterministic step-0 eval of the untrained k0 actor = 0.00 %" (local Did-not-hold): the reading "it measures w = 0 at k0"
  rests on exp_1 debug job 57485874 ("actor mean w = 0, i.e. x_T = 0 gave 0/10"), not a direct statement about the 0.00 %;
  left as written.
