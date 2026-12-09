# Verification: D3IL Avoid tab, section 3 (Best-of-N / select), Tables 3.1-3.50 - 2026-12-09

Scope: section 3 only ("## 3. Best-of-N (select)" through the last pooled bullet before "## 4."), local file
`report/results-tabs-2026-12-09/tab_avoid.md` and doc node e1ad1c43-70c9 (doc 0979feb7-ed2d-4221-a27d-d5dfe843e75f,
tab 7b26f879-9059). Nothing outside section 3 was edited. Doc edits: two `update` calls (rev 8 -> 21 -> 39), all
find-based text replacements; the local file got the identical 31 replacements (lines 312-1094 changed only).

## Counts
- VERIFIED: ~3,500 numbers.
  - 3,176 grid / summary values checked cell by cell with awk against the CSVs (all match; formatting fraction x 100):
    - Table 3.1: `figures/exp21/avoid_select_nk.csv` (64 values).
    - 12 DSRL-critic grids (3.4, 3.5, 3.13, 3.14, 3.22, 3.23, 3.29, 3.30, 3.39, 3.40, 3.45, 3.46):
      `figures/exp26/value_nk.csv` / `value_nk_second.csv`. That is 1,152 values (gain + collisions).
    - 12 MC-critic grids (3.7, 3.8, 3.15, 3.16, 3.25, 3.26, 3.31, 3.32, 3.41, 3.42, 3.47, 3.48): `figures/exp27/exp27.csv`.
      That is 1,152 values.
    - 3.9, 3.33, 3.34, 3.35: `figures/exp24/cost_gain.csv`, select rows (400 values).
    - 3.10, 3.18 (and 3.17 again): `figures/exp24/aligned_nk.csv` (96 values). Note: the CSV has CRLF line ends and
      the cell label is "policy m1, gap 6".
    - Margin-sweep tables 3.3, 3.12, 3.21, 3.28, 3.38, 3.44: `figures/exp24/margin_sweep.csv` (120 values + best k).
    - 3.20, 3.37: `figures/exp26/energy_law.csv` (192 values).
  - Bold markers: in every k x N grid, the bolded step(s) per N column were recomputed as the argmax (ties
    included). Every table matches, including the ties: 3.7 N4 k0/k1, 3.8, 3.16, 3.22 N32, 3.23 N16, 3.26 N64,
    3.30, 3.31 N16, 3.32 N8, 3.34 N4, 3.41, 3.45 N32 and 3.46 N8. Table 3.33 correctly has no bold (all zero).
  - About 340 values in the note-sourced summary tables, each checked against the note text:
    - 3.2: exp22 'Results B'; exp24 'Collision-aware select N-scan', 'Prospective probe-rule test'; margin_sweep.
    - 3.6, 3.24: exp26 'Result 2026-12-07 09:10'.
    - 3.11: exp22 'Results B'; exp24 'Aligned-energy test, m1 g6', large-N table, prospective, seed-1.
    - 3.19: exp24 'Aligned-energy test, m2 g5', large-N, prospective.
    - 3.27: exp24 'Aligned-energy test, m2 g7', prospective.
    - 3.36: exp24 'Collision-aware select on m3 gap 5', prospective, large-N.
    - 3.43: exp24 'Held-out cells', 'Collision-aware select on m3 gap 8', prospective.
    - 3.49: Tables 3.x and exp22 / exp24 regime tables. Gradient column checked against cost_gain.csv
      (m1 g6 k7 +49.5).
    - 3.50: `figures/exp27/summary.txt` and the exp27 'Results' table.
  - Prose / bullets: about 100 numbers and quotes, all found in the notes.
    - Base rates in the headings.
    - Protocol paragraph: se 2-3.5 pp, w 100, 4,000 episodes, 5-MLP.
    - Captions: job ids, chunk counts 73,828 / 80,805 / 77,470, AUC .877 / .867 / .861 / .851 / .840 / .837.
    - "How to read" lines and the gap 7 / gap 8 bullets.
    - Seed-1 bullets.
    - Pooled tallies: 15 of 16; P1-P4 6/6, 6/6, 5/6, 5/6; coverage 5 / 3 pairs.
    - Quotes: "is not seed noise", "KEY RESULT", "Monotone in every cell up to m = .04", the exp24 large-N verdict, and
      STEERING-RESULTS-2026-12-06.md line 156.
- DERIVED (arithmetic or argmax read off verified grids, rechecked): about 15. They are:
  - 3.1: best-step sequence k0 -> k6; k0 negative from N=8.
  - 3.9: best-step sequence and peak +49.25.
  - 3.34: "every k < 6 at N >= 16 <= -8 pp, 75-100 % collisions" (min gain -8 at k5 N16; collisions 75.25-100).
  - 3.49: "MC matches or beats every other energy in 4 of 6 cells" (fails m2 g7 49.5 < 49.75 and m3 g8
    56.5 < 57).
  - 3.42: "k1-k3, N >= 32".
  - 3.50: the k0 trajectories at the notes' precision.
  - 3.24: the 46 / 37 pp drops are also stated in exp26.
- MISMATCH fixed: 1 (both sources kept, see Fix 1).
- NOT FOUND / removed: 0.
- Citations added or sharpened: 30 (listed below).

## Fixes (old -> new)
1. Table 3.2 (m1 g5 collision-aware), row N=32, column "Attractor only":
   - Old: `k6 +63`. New: `k6 +62.25 (exp24 note: +63)`.
   - Source conflict, both kept: `figures/exp21/avoid_select_nk.csv` row "policy m1, gap 5",N=32,k=6 gives gain 0.6225.
     This agrees with exp_22 'Ground truth' table "m1 g5 true best N=32 k6 .88" (= .2575 + .6225). The exp_24 note,
     section 'Collision-aware select N-scan, Avoid m1 gap 5', table row "attractor only (exp21)", says "k6 +.63".
   - The caption now states the conflict: "The attractor column matches figures/exp21/avoid_select_nk.csv at the
     notes' precision except N=32, where the CSV gives +62.25 and the exp24 N-scan table +.63 (both kept)."
2. Table 3.49, m1 g5, column "Collision-aware":
   - Old: `+71.75 (k3, N=16, m .04)`.
   - New: `+71.75 (k3, N=16, m .04; m .02 k3 N=8 is +72 at the notes' 2-decimal precision, Table 3.2)`.
   - Reason: the column is "best margin and N". The margin .02 N=8 value is known only as "+.72" (exp_24, section
     'Prospective probe-rule test', "k3 +.72/.02"), so it may be 71.5-72.25 and can exceed +71.75. Not decidable
     from the notes; see Open items.

## Citations added / sharpened (old -> new, doc and local identical)
3. Protocol paragraph, end:
   - Old: "... β = 0 or 1 (exp27)."
   - New: adds "Protocol sources: exp_21_redirect_select_2026-12-03.md (branch-and-select design; se in 'Avoid
     results'), exp_22_step_estimator_2026-12-04.md ('Part B': obstacle term w 100), exp_26_value_energy_2026-12-07.md
     ('Setup', critic seeds), exp_27_base_critic_2026-12-07.md ('Design', 'Runs')."
4. Table 3.1 "How to read":
   - The 94.8 / 94.3 % and 5 % vs 39 % values now cite exp_21_redirect_select_2026-12-03.md, section 'Avoid results',
     job 66005760.
   - "93 %" now cites exp_21 'Wave 2 results'.
   - "99 %" now cites exp_22_step_estimator_2026-12-04.md 'Ground truth'.
5. Table 3.2 caption:
   - "exp24 N-scan (job 66586319)" -> "exp_24_iterated_select_2026-12-06.md, section 'Collision-aware select N-scan,
     Avoid m1 gap 5' (job 66586319)".
   - "N=4 / 8: exp22 Results B;" -> "N=4 / 8 and the k0 at N=8 row: exp_22_step_estimator_2026-12-04.md, section
     'Results B and commitment curves', collision-aware table;".
   - "margin .02: exp24 prospective runs (jobs ...)." -> "margin .02: exp_24, section 'Prospective probe-rule test:
     obstacle margin .02' (jobs ...)." plus the N=32 conflict sentence (Fix 1).
6. Table 3.6 caption: "exp26 (e26-m1s2)" -> "exp_26_value_energy_2026-12-07.md, section 'Result 2026-12-07 09:10:
   critic-seed replicate' (e26-m1s2)".
7. Table 3.24 caption: the same for e26-m2s2.
8. Table 3.11 caption:
   - Old: "exp24 aligned test (job 66635163), large-N jobs 66800128 / 66800142 / 66800175, exp22 Results B (margins
     0 / .01 at N=4 / 8), exp24 prospective margin .02;"
   - New: "exp_24_iterated_select_2026-12-06.md sections 'Aligned-energy test, m1 g6' (job 66635163), 'Results,
     2026-12-07 early morning' large-N table (jobs ...) and 'Prospective probe-rule test: obstacle margin .02';
     exp_22_step_estimator_2026-12-04.md 'Results B and commitment curves' (margins 0 / .01 at N=4 / 8); k0 at N=16
     row: figures/exp24/margin_sweep.csv;"
9. Table 3.19 caption:
   - "exp24 aligned test (job 66635159" -> "exp_24_iterated_select_2026-12-06.md sections 'Aligned-energy test, m2 g5'
     (job 66635159".
   - "large-N jobs, prospective margin .02;" -> "'Results, 2026-12-07 early morning' large-N table and 'Prospective
     probe-rule test: obstacle margin .02'; k0 at N=16 row: figures/exp24/margin_sweep.csv;".
10. Table 3.27 caption:
    - "Attractor: held-out job 66588421; margins .04 / .06: aligned test job 66635161" -> "Source:
      exp_24_iterated_select_2026-12-06.md. Attractor and margins .04 / .06: section 'Aligned-energy test, m2 g7',
      attractor row = held-out job 66588421, margins = aligned test job 66635161".
    - "margin .02: prospective run. 400 eps per cell, se ~3 pp." -> "margin .02: section 'Prospective probe-rule
      test: obstacle margin .02'; k0 at N=16 row: figures/exp24/margin_sweep.csv. 400 eps per cell, se ~3 pp
      (section 'Held-out cells, first results')."
11. Table 3.36 caption: "exp24 collision-aware select (job 66610246), prospective margin .02, large-N jobs;" ->
    "exp_24_iterated_select_2026-12-06.md sections 'Collision-aware select on m3 gap 5' (job 66610246), 'Prospective
    probe-rule test: obstacle margin .02' and 'Results, 2026-12-07 early morning' large-N table; k0 at N=16 margins
    .02 / .04: figures/exp24/margin_sweep.csv;".
12. Table 3.43 caption:
    - Old: "Attractor: held-out job 66588421; margins .01 / .04: job 66610228; margin .02: prospective run."
    - New: "Source: exp_24_iterated_select_2026-12-06.md. Attractor: section 'Held-out cells, first results' (job
      66588421); margins .01 / .04: section 'Collision-aware select on m3 gap 8' (job 66610228); margin .02: section
      'Prospective probe-rule test: obstacle margin .02'; N=16 margin .02 values: figures/exp24/margin_sweep.csv."
13. Table 3.50 caption: after "DSRL critic = best of the exp26 critics." add "Also exp_27_base_critic_2026-12-07.md,
    section 'Results', table and prediction checks."
14. Seed-1 bullets:
    - After Table 3.12: "(jobs 66670511 / ...)" -> "(exp_24_iterated_select_2026-12-06.md, section 'Seed-1
      replicate', jobs ...)".
    - After Tables 3.21 and 3.38: "Seed-1 replicate:" -> "Seed-1 replicate (exp_24, section 'Seed-1 replicate'):".
15. Table 3.14 "How to read": "+59-61 pp for the collision-aware energy" + "(exp_26, section 'Result 2026-12-07 14:25'
    table)".
16. Table 3.20 "How to read": peak-N ordering + "(exp_26, section 'Cross-energy summary figure')".
17. Table 3.35 "How to read": "(+61 pp)" -> "(+61 pp; exp_24, section 'Collision-aware select on m3 gap 5 (job
    66610246): KEY RESULT')".
18. Pooled bullets:
    - "N x k law tallies": cites STEERING-RESULTS-2026-12-06.md line 156 for the quote and exp_24 'Seed-1 replicate'
      for the gains; exp_26 'Final results' verdict 1 and 'exp26 overall'; exp_27 'Prediction checks'.
    - "Coverage effect": cites exp_26 'Result 2026-12-07 14:25', prediction 3.
    - "exp27 preregistered checks": cites exp_27 'Prediction checks' and figures/exp27/summary.txt 'prediction tally'.
    - "Large-N verdict (exp24)" -> "Large-N verdict (exp_24, section 'Results, 2026-12-07 early morning';
      margin-sweep quote: section 'Paper figures')". In the doc this label is inside the bold run.
    - "Revised regime statement (exp24)" -> "(exp_24, section 'Collision-aware select on m3 gap 8')".

## Checked and left unchanged (already sourced adequately)
- Every CSV-backed grid caption names the CSV and job.
- The m1 gap 7/8, m2 gap 6 and m3 gap 6/7 bullets cite "exp21 wave 2 / wave 3" and "exp22 support table". These match
  exp_21 'Wave 2 results' / 'Wave 3 results' and exp_22 'When is select useless?'.
- Table 3.33 "How to read" cites Table 2.5 for +98 pp. That matches exp_24 'Held-out: m3 g8 gradient and m2 g8',
  "k7 +.98 / .02".

## Open items (could not decide)
- Table 3.49, m1 g5 collision-aware best: +71.75 is the best value known at full precision (margin_sweep.csv, m .04
  N=16). Margin .02 at N=8 (k3) is recorded only as "+.72" (exp_24 prospective table). Margin .02 at N=16 is
  "+.72/.03" in that note but 0.715 / 0.0275 in margin_sweep.csv, which is consistent with rounding. Resolving which
  is larger needs the raw exp24/margin02 per-episode CSVs, which the brief does not allow for a new analysis. The
  cell now carries both values.
- Note-precision rounding, verified within rounding and left as is:
  - Table 3.2 attractor N=4 / N=8 "+69" (CSV 69 / 68.5; exp22 prints +.69 for both).
  - Table 3.36 N=32 "k7 +4" (CSV 3.5; exp24 prints +.04).
  - Table 3.16 "collisions 0.3 %" (CSV 0.25 %; summary.txt 0.003).
