# Verification: tab "robomimic square" (doc node 924daf57-fd35; local results-tabs-2026-12-09/tab_square.md) - 2026-12-09

Checked every number in tables and prose against original sources only (Michael's notes exp_15 .. exp_29, figures/exp28 and
exp29 summary.txt, raw exp20 episodes.csv / calib.json; Charles's report/assets/data/*.json, report/index.html, exp_0 .. exp_4).
Doc edits went in as direct edits (doc rev 1 -> 41). The doc tab has no "Did not hold" section; its fixes were applied to the
local file only. Local backup of the pre-fix file: /tmp/verify_cansq/tab_square.orig.md. Line numbers are in the ORIGINAL file.

## Counts (table cells counted per value; ± se counted with their value)
- VERIFIED: ~640 numbers (Tables 1.1, 1.2, 2.1, 2.3, 3.1-3.3, 3.5, 3.6, 4.1, the exp29 columns of 4.2, 4.3, 4.4, 5.1, 5.2,
  5.3, model card, headline / how-to-read / diagnostics numbers). Table 1.1 "Last 3 evals" match app_perk_curves.json at
  1.888M / 1.952M / 2M; L3 = exp_3 Progress Log 2026-11-05 16:45; LE = fig2_sweep.json.
- DERIVED (rechecked, correct): ~110 (Table 1.1 gains = L3 - 50.5; Table 1.2 mean L3; Table 3.4 regrets and means; 87.0 % =
  46.5 + 40.5; 12.5 pp; Table 3.5 N4 -> N16 k0 differences; 1.5x GPU-h; 17 % and 55 % ratios; Table 4.2 re-noise successes).
- DERIVED FROM RAW CSV (Table 2.2, recounted with awk): base 158/300 = 52.7 % and all 26 cells (13 settings x targets .15
  / .4) match exactly; the .05 target indeed has no rows; λ -> target via exp20/square/calib.json.
- FIXED (MISMATCH -> source value): 7 (below).
- REMOVED / rewritten (NOT FOUND or misattributed): 2 in the doc tab + 2 in the local Did-not-hold block.
- ADDED (derived, labelled): 2 cells (Table 4.2 k5 / k6) and a bold moved.
- CITATIONS added / sharpened: 35 in the doc; 2 more in the local Did-not-hold block.

## Fixes (old -> new; source)
1. Table 3.5 source (l. 204): "se 4.2 - 4.8 pp" -> "se 4.2 - 4.9 pp" (figures/exp28/summary.txt square M300 k0 N4 ±0.049).
2. Table 4.1 source (l. 241): "SE ~ 3.5 pp" -> "SE 2.7 - 3.5 pp" (norl_per_k.json square k0 w = 0 se 0.0275).
3. Table 5.1 how-to-read (l. 308): "against 44 % at k6" -> "43 %" (fig3a_authority.json 0.03356 / 0.07774 = 0.432).
4. Table 5.2 c = 3, k7 cell (l. 319): 0.029 -> 0.028 (bound_sweep.json 0.02849); how-to-read (l. 321) "k7 reaches only
   0.029" -> "0.028" (55 % unchanged: 0.0285 / 0.0523 = 0.545).
5. Table 5.3 how-to-read (l. 332): "then about 0.24" -> "then 0.23 - 0.30 (fig6_k_usage.json (b))" (k1 shares by tenth:
   .378, .457, .301, .280, .237, .249, .241, .238, .233, .235).
6. Same line: entropy "falls 2.03 -> 1.21 / 1.21 / 1.20" -> "(ρ = 0.5, seeds 1 - 3) falls 2.03 - 2.04 -> 1.21 / 1.21 / 1.20
   (... app_k_entropy.json, metric pi_k_entropy, env steps 0 and 2M)" (start 2.026 / 2.035 / 2.031).
7. Table 4.2 bold (l. 261 / 263): "bold = best per column" had **56.5** at k3 because k5 / k6 were "–"; k5 re-noise-only
   success is 46.5 + 11.5 = 58.0 (figures/exp29/summary.txt). k3 unbolded; k5 -> **58.0** (derived); k6 -> 50.5 (derived).
   Source line now says r0 - r4, r7 come from exp29 'Interim result' and k5 / k6 are derived.
8. Headline 2 (l. 26): "(N = 16, k1: −30.0 pp)" attached to "≥ 0 in only 1 of 29 cells" named the worst cell, not the
   non-negative one -> "(k3, N = 2: +0.5 pp; worst cell N = 16, k1: −30.0 pp)" (summary.txt square attractor).
9. Figures table (l. 358): "attractor (top, all negative except k7)" -> "(top, k < 7 below zero except k3 at N = 2, +0.5)"
   (summary.txt; the PNG shows k3 N2 at ~0).
10. Table 4.3 how-to-read (l. 282): "(det step-0 eval <= 4.5 %)" -> "(step-0 eval <= 4.5 %, exp_3 Progress Log 2026-11-04
   12:15)": the note does not say det.

## Removals
1. Model card success definition (l. 13): "(Charles counts it per chunk as sum(r - 1) > -1)" - no source -> "(Michael's
   protocols: first reward > 0, episode stops, exp20 note 'UNSTATED CHOICES'; Charles's evals: any chunk with reward > -1,
   exp_2 'Base success re-check')"; horizon 400 cited to dsrl_square.yaml max_episode_steps.
2. Table 2.2 source (l. 92): "Not in any note; not reviewed." -> recount statement.
Local Did-not-hold block only:
3. (l. 374) "(part D ambiguity list)" (inventory, not evidence) -> "Source: exp28 note 'Results' table (P1) vs 'exp28d
   results' table (final grid)".
4. (l. 376-377) misquote "winner's curse on a 48-cell grid at se .04, higher replicate base" -> paraphrase labelled as such,
   cited to exp28 'exp28e replicate result'.

## Table 2.2 label (as required)
Source line now starts "Source: derived from raw episodes (no note reports them): awk count of `success` in
/n/netscratch/.../exp20/square/episodes.csv"; model card guidance-base row now "derived from raw episodes (no note
reports them): 158 / 300 successes in the base rows of exp20 episodes.csv, recounted with awk 2026-12-09".

## Citations added / sharpened
Model card: success-definition sources; best-of-N base -> figures/exp28 + exp29 summary.txt; other bases -> exp28 'Runs'
(66933216 COMPLETED line), 'exp28e replicate result', exp15 'Results' §6. Table 2.2 raw-CSV label. Table 2.3 exp20 'Gate'
Timing lines. Table 3.1 exp23 'Results (2026-12-06)'. Table 3.2 exp28 'Results' + 'exp28d results'; critic stats exp28
'Runs' job 66933216. Table 3.5 exp28 'exp28b / exp28c' (val AUC line, "no clear order") + summary.txt M-blocks. Table 3.6
exp28 'exp28e replicate result'. Preregistered checks: exp28 'Results' + 'exp28d results'. Table 4.1 exp_2 'No-RL per-k
reference'. Table 4.2 exp29 'Interim result' + 'Final' (job 280269 named; was "job shared with can"); check 3 -> exp29
'Final'. Table 4.3 exp_3 Progress Log 12:15. Table 5.1 exp_1 Results 'Authority'. Table 5.3 app_k_entropy.json,
fig6_k_usage.json (b). Other diagnostics: exp23 'exp23b'; exp15 'Results' §1; exp20 'Gate'; exp28 'Runs'; base variation ->
model card rows; compute -> exp_3 Progress Log 2026-11-04 12:15 (20.3 env steps/s), exp_1 Task B wall time (4.4 min), exp28
'exp28b / exp28c' completion line (1.5 h), exp29 'Runs', exp28 'Runs' smoke line (15.8 / 28 ms).

## Checked and left as is (notable)
- Charles L3 vs LE: Table 1.2 per-seed L3 from exp_3 (.937/.955/.975 adaptive, .948/.960/.958 random); LE from
  fig5_summary.json; LE mean ± SE from fig4_curves.json at 2M (97.3 ± 0.3, 97.0 ± 0.6; residual 1.7 ± 0.7). Charles's HTML
  status box "adaptive (0.96, three seeds) and random k (0.96)" confirmed in report/index.html.
- Table 4.4 DPPO blocks (96-99 / 43 / 41, base .40) and quote "for weight fine-tuning the preference flips": exp15 §6.
- Regret figure values (k0 ~.13, k4 ~.02, k7 ~.22) checked against the PNG.

## Could not decide
- Square base 40 % in exp15 §6 vs 46.5 - 52.7 % elsewhere: the note gives no protocol; kept, labelled unresolved (both sources
  kept as the brief requires).
