# Verification: D3IL Avoid tab, part 1 (model card, headlines, sections 1, 2, 4, 5, 6) - 2026-12-09

Scope: `report/results-tabs-2026-12-09/tab_avoid.md` and doc node e1ad1c43-70c9 (tab 7b26f879-9059), everything
except section 3 (best-of-N, other verifier). Headline numbers that depend on section 3 were checked against their
original sources (figures/exp21/avoid_select_nk.csv, figures/exp27/summary.txt, figures/exp27/exp27.csv, exp_27 note).
The "Did not hold" / "Numbers not resolved" blocks at the end of the local file are NOT in the doc tab (find_none on
the doc), so their two fixes were applied to the local file only.

Sources opened: exp_14, exp_15, exp_17, exp_21, exp_22, exp_24, exp_25, exp_26, exp_27, exp_28 (partial-read lines),
exp_29, STEERING-RESULTS-2026-12-06.md; figures/exp21/avoid_select_nk.csv, figures/exp24/{cost_gain,commitment,
aligned_nk}.csv, figures/exp24/probe_rule_bootstrap.txt, figures/exp27/{exp27.csv,summary.txt,probe_rule_n16.txt,
probe_rule_n32.txt}, figures/exp25_stoch_table.txt; code/config for the model card: scripts/exp15/tasks.py,
cfg/adsrl/avoid_m1.yaml, scripts/exp28/compare_figs.py, scripts/exp24/cost_gain_figure.py,
scripts/demo/slurm/avoid_demo.sbatch; the section-6 PNGs michael_probe_rule.png and michael_avoid_dsrl_curves.png
(viewed) and the file list of report/presentation-assets-2026-12-09/.

## Counts (approximate per-entry counts; every table cell and every prose number was checked)

| Part | Verified | Derived (arithmetic rechecked) | Fixed | Removed | Citations added / sharpened |
|---|---|---|---|---|---|
| Model card | ~70 | 0 | 1 | 0 | 1 |
| Headlines (6 bullets) | ~45 | 3 (74k-81k rounding of 73,828-80,805; 95.5-98.5 % = base + gain; 93-100 % range) | 0 | 0 | 0 (all cite tables) |
| Section 1 (Tables 1.1-1.8 + bullets) | ~190 | 3 (k0-k4 within 3 pp; k0 within 1-4 pp; 1 of 3 cells) | 1 (citation of a quote) | 0 | 16 |
| Section 2 (Tables 2.1-2.10 + bullets) | ~565 | 3 (32 pp = 83 - 51; Table 2.9 cross-refs; "best +18.75") | 3 | 0 | 25 |
| Section 4 (Tables 4.1-4.7 + bullets) | ~405 | 0 | 0 | 0 | 19 |
| Section 5 (Tables 5.1-5.17 + bullets) | ~520 | ~60 (Table 5.13 select success x6; Table 5.15 23 ranges; Table 5.16 best-per-family rows; 89.25 %; "5-10x") | 2 | 0 | 30 |
| Section 6 (figures/videos) | ~12 | 0 | 0 | 0 | 4 |
| Did not hold / Numbers not resolved (local only) | ~45 | 0 | 2 (citations to inventory parts) | 0 | 2 |
| **Total** | **~1,850** | **~70** | **9** | **0** | **~97** |

No number in my scope was NOT FOUND; nothing was removed. No numeric MISMATCH in any table cell: every cell of
Tables 2.1, 2.2, 2.5, 2.6, 2.7, 4.3, 4.4, 4.5, 4.6, 5.1, 5.10, 5.11, 5.12, 5.15 was compared one by one against the
CSV/TXT it names, and Tables 1.1-1.8, 2.3, 2.4, 2.8, 2.10, 4.1, 4.2, 4.7, 5.3-5.9, 5.13, 5.14, 5.16, 5.17 against the
note tables. The fixes are about wrong labels/provenance, one imprecise prose claim, one missing cell and citations.

## Fixes (old -> new; doc and local file unless stated)

1. Model card, "Who ran it" (MISMATCH). Old: "Michael (exp15-exp29), all on CPU." New: "Michael (exp15-exp29).
   exp21-exp27 Avoid runs on CPU (exp_21 'robomimic Avoid (fork)'; exp_25 Setup, device=cpu); the earlier exp15
   Avoid DSRL runs were on GPU (exp_25 'Link between the envs')." Source: exp_25 line 24 "(GPU, 3 seeds for k0 / k3 /
   k6)".
2. Table 2.2 caption, provenance (MISMATCH). Old: "`figures/exp24/cost_gain.csv` (exp24 rerun of the exp21 grid)".
   New: "`figures/exp24/cost_gain.csv`, panel 'm1 gap 6, attractor energy', family 'gradient' (data: the exp21 wave
   2-3 m1 gap-6 runs under exp21/avoid/m6, collected by scripts/exp24/cost_gain_figure.py; exp_24 'Paper figures')".
   Source: scripts/exp24/cost_gain_figure.py PANELS line 30 (globs exp21/avoid/m6/* and exp24/largeN/m1/m6_attractor);
   no exp24 rerun of the gradient grid exists. Values unchanged (all 99 match the CSV).
3. Table 2.5 "How to read" (imprecise). Old: "k0-k3 stay at 0 with 85-91 % collisions". New: "k0-k3 stay at about
   0 (at most +2 pp) with 85-91 % collisions". Source: cost_gain.csv m2 gap 8 strongest λ: k1 +0.5, k2 +0.75, k3 +2
   (exp_24 itself says "k0-k3 ≈ 0").
4. Table 2.9 caption (label). Old: "exp24 12-cell regime table and Tables 2.2-2.8; attractor energy; 400 eps per
   condition." New: "Sources: Tables 2.2, 2.3, 2.5, 2.6, 2.8; exp_24 12-cell regime table and
   STEERING-RESULTS-2026-12-06.md §1. m1 g6 is a tie with select (+49) in the regime table, not a gradient win; ...".
   Source: exp_24 regime table row "m1 g6 | .355 | +.49 | +.50 (k7, .15) | tie"; STEERING §1 lists only m1 g7, m2 g8,
   m3 g8, m3 g5. The table title "Cells where gradient wins" was kept; the caption now flags the m1 g6 row.
5. Table 5.9, seed-1 collision-aware row, "(cell, N) pairs" cell. Old: "-". New: "24". Source:
   STEERING-RESULTS-2026-12-06.md §2 probe-rule table, row "seed-1 replicate, aligned (24, all 6 cells)".
6. Table 5.16 caption. Old: "(derived in the inventory)". New: "(derived from the CSV; rechecked 2026-12-09)". The
   inventory is not evidence; I recomputed every best-per-family row with awk on figures/exp24/cost_gain.csv: m1 g6
   gradient k7:5960 +0.495/.15, select b4:8 NFE 36 +0.4925/.145 wall 2.4558, iterated s3-5:4 NFE 32 +0.485/.165 wall
   3.1347, hybrid h1x8@k7:3000 +0.59/.055; m2 g8 k7:2510 +0.98/.02, select all 0 (b0:2 0/.3725), hybrid +1.0 (h1x4 and
   others tie); m3 g5 attractor all:568 +0.61/.205 (k7:1010 +0.6075/.20), b0:2 +0.185/.3675, h5x4@k7:1010 +0.5125/.3025;
   m3 g5 aligned all:568 +0.595/.22, b2:64 +0.7575/.0575 wall 9.8904, h0x8@k7:502 +0.3875/.24. All match the table.
7. Section 1, m2 stability bullet (citation of a quote). Old: "...so the actor snapshot really changed (exp25)."
   New: "...(first sentence quoted from exp_26_value_energy_2026-12-07.md, 'Result 2026-12-07 09:10', side
   observation citing exp25; 75 % and |a - a_base|: exp_25 Results, 'Stability')." The quoted words "both m2 g5 k0
   DSRL runs (seeds 1 and 2) collapsed at the 12k eval" occur only in exp_26 (lines 148, 216), not in exp_25.
8. "Did not hold", exp25 stochastic table file (local file only; block not in the doc tab). Old: "Source: part D
   11.2." New: "Source: the file itself (one line) and exp_25 'Measurement problems' (names it as the table file)."
   Verified: figures/exp25_stoch_table.txt is the single line "/bin/bash: /.venv-pi05/bin/python: No such file or
   directory".
9. "Numbers not resolved", exp15 seeds (local file only). Old: "\"one seed\" (exp15 / part C)". New: "\"One seed
   unless stated\" (exp_15 Results header)". Source: exp_15 Results paragraph "One seed unless stated."

Cosmetic: one doc op left " , panel" (space before comma) after fix 2; corrected in the next call. No other side
effects.

## Citations added or sharpened (all applied to doc and local file)

Every table caption in my scope now names the note file and the section/table heading, or the CSV/TXT plus panel /
rows. Prose bullets with numbers got a parenthetical source. List (old caption/phrase -> new source text):
- Table 1.1: "exp25, ..." -> exp_25 Results table 'DSRL's best step ...' + 'Predictions' table.
- Table 1.2: "Sources as listed per row" -> exp_15 Results §1 (Avoid m1 row), §2, §6; exp_17 '[2026-12-02] Gap study'
  (Avoid row); exp_25 Setup 'Gate (job 66801315 ...)'.
- Tables 1.3 / 1.5 / 1.7: "exp25 part 2, ..." -> exp_25 'Part 2: reward swap' results table (m1 g6 / m2 g5 / m3 g5 rows).
- Tables 1.4 / 1.6: "exp25, same protocol ..." -> exp_25 Results 'DSRL's best step' + 'Predictions' (m2 / m3 rows).
- Table 1.8: -> exp_25 Results 'Stability (12k stochastic eval ...)' bullet; STEERING §8.
- Section 1 bullets: m1 / m3 stability -> exp_25 Results 'Stability'; step ranking -> exp_25 Results 'DSRL's best
  step' + STEERING §8; hypothesis numbers -> Tables 1.4, 1.6, exp_25 Results; cross-policy context -> exp_17
  'Re-plan (2026-12-01 late)' and 'Gap study'; compute -> exp_25 Setup 'Evaluation', 'Gate', Part 2 note 02:20.
- Table 2.1: "exp21 wave 1, job 66005760" -> exp_21 'Avoid results (job 66005760 ...)' table, gradient column.
  Prose: 44 % -> exp_22 'When is select useless?'; "up to 100 % collisions" -> exp_21 bullets under 'Avoid results';
  gate -> exp_21 'robomimic Avoid (fork)' Gate line; both "Collision-aware energy (exp22 B)" bullets -> exp_22
  'Results B', paragraph 'Gradient with the obstacle term'; DSRL-critic bullet -> exp_26 'Gradient with -Q (all 6
  runs done 05:20)' table and 'Final results' table.
- Table 2.2: see fix 2; prose -> exp_21 'Wave 3 results', exp_24 12-cell regime table; "k7 lower" -> exp_24
  all-4-cells aligned table; quick check -> exp_22 'Unstated choices' (margin 0.04 "TOO WIDE").
- Table 2.3: -> exp_21 'Avoid results' (g5), 'Wave 2 results' / 'Wave 3 results' (g7, g8); cost_gain.csv (g6);
  exp_22 support table (collisions).
- Table 2.4: -> exp_21 'Wave 3 results'; exp_22 support table; exp_24 'Held-out cells, first results (job
  66588421)', 'Held-out: m3 g8 gradient and m2 g8 (job 66588445)', regime table, 'Hybrid results, m2 g7 / g8'.
- Table 2.5: -> cost_gain.csv panel 'm2 gap 8, attractor energy' gradient rows (exp24/heldout/m2/m8, job 66588445).
- m2 g5 bullet: -> exp_24 'Gradient under the aligned energy' + all-4-cells table; exp_26 'Gradient with -Q' table.
- Table 2.6: -> cost_gain.csv panel 'm3 gap 5, attractor energy' gradient rows (exp21/avoid/m3/m5); "+18.5 pp" ->
  figures/exp21/avoid_select_nk.csv m3 gap 5 N=2 k0 (0.185).
- Table 2.7: -> cost_gain.csv panel 'm3 gap 5, collision-aware energy' gradient rows (grad_aligned_0, job 66800230).
- Table 2.8: -> exp_22 support table; exp_24 regime table, 'Held-out m3 gap 7 (job 66588457)', 'Held-out: m3 g8
  gradient and m2 g8', 8-cell hybrid table (k7 +37 at the small λ). m3 g8 aligned bullet -> exp_24 all-4-cells
  table; m3 g5 DSRL-critic bullet -> exp_26 'Gradient with -Q' table.
- Table 2.9: fix 4. Table 2.10: -> exp_24 'Gradient and hybrid under the aligned energy, all 4 cells' table; quote
  -> STEERING §7. Learned-critic bullet -> exp_26 'Final results' verdict 3 + 'Gradient with -Q' table.
- Tables 4.1 / 4.2: -> exp_24 'Iterated select, Avoid m1 gap 5 / gap 6' tables; gate bullet -> exp_24 Results
  'Gate 66587673'.
- Tables 4.3 / 4.4 / 4.5 / 4.6: -> cost_gain.csv panel + family 'select + k7 gradient' (jobs 66626083 / 66626104 /
  66626151 / hybrid_aligned); Table 4.6 select-alone references -> figures/exp24/aligned_nk.csv.
- Section 4 bullets: m1 g5, m1 g7, m2 g5, m2 g7, m3 g8 hybrid bullets and hybrid gate -> the exp_24 hybrid
  sections by heading; Table 4.7 -> exp_24 'Hybrid, all 8 cells' table; aligned statement -> exp_24 all-4-cells
  table; iterated select -> exp_24 'Iterated select, Avoid m1 gap 5'; controls -> exp_29 (robomimic only).
- Table 5.1: -> exp_22 'Results B and commitment curves' + figures/exp24/commitment.csv 'Avoid m1..m3' rows.
- Table 5.2: per-row sources (exp_15 §1 / exp_25 'Predictions'; exp_22 'Estimators', 'Results (A)', 'Unstated
  choices'; exp_24 'Held-out test' plan; exp_27 'Runs').
- Tables 5.3 / 5.4: -> exp_22 'Results (A)' table (m1 g5 / m1 g6 rows); regret prose -> exp_22 text under the table.
- Section 5 bullets: open-loop gain -> exp_22 'When is select useless?' bullets; base-eval variation m1 / m2 / m3 ->
  exp_21, aligned_nk.csv base, exp_25 'Predictions', exp_24 plan, exp_27 'Runs'; m2 g5 D* -> exp_22 'Results (A)',
  'Ground truth'; aligned estimator example -> exp_24 'Does the step estimator follow the aligned energy?'; m3 g8 ->
  regime table.
- Table 5.5 -> exp_24 'Held-out cells, first results (job 66588421)' regret table. Table 5.6 -> exp_24 'Held-out m3
  gap 7 (job 66588457) and the 12-cell regime table'. Table 5.7 -> exp_22 'Results (A)' text + STEERING §2 push-cal
  table; risk proxy -> exp_22. Table 5.8 -> exp_24 'Does the step estimator follow the aligned energy? (job
  66669662)'. Table 5.9 -> exp_24 'Two-probe step rule', 'Prospective probe-rule test: obstacle margin .02',
  'Results, 2026-12-07 early morning'; STEERING §2 table. Table 5.10 -> + exp_24 'Bootstrap intervals for the probe
  rule'. Table 5.11 -> + exp_27 'exp27b result' table; single-rule CIs -> probe_rule_n16/_n32.txt last line.
- Table 5.13 -> exp_25 'DSRL's best step'; exp27.csv (beta 0, N=16) at the probe_rule_n16.txt step; exp_27 Results
  / summary.txt for best-anywhere; saturation -> exp_25 'Predictions' citing exp15.
- Table 5.14 -> exp_21 overhead line + 'Wave 2 results'; exp_24 gates; exp_26 progress log 02:55 (pilot 66839430).
- Table 5.16 -> fix 6; prose -> cost_gain.csv rows b0:4 / b0:8 / b0:16 / b2:64, exp_24 'Paper figures'.
- Table 5.17 -> exp_25; exp_27 'Runs'.
- Section 6: intro line added (captions checked against the PNGs and avoid_demo.sbatch); video 1 21 % -> exp_21
  'Wave 3 results'; video 3 +24 / +78 -> exp_24 'Large N' table; video 4 -> exp_26 'Final results' (m3 k6 seed-2
  critic, k0 at N=64 -0 with 82 % collisions, best k5 +36), matching CK=.../m3_g5_k6_s2 in avoid_demo.sbatch.

## Spot checks behind the "verified" claims (selected)

- Headline 1: avoid_select_nk.csv m1 g5 N=2 k0 0.5225, N=4 k2 0.69, N=8 k5 0.685, N=32 k6 0.6225, N=32 k0 -0.245;
  exp27.csv m1_g5 beta 0 k0 N=64 0.03 (collision 0.7125), k4 N=64 0.7175; summary.txt k0 N4 +0.735. exp26 "15 of 16";
  exp27 "N×k law 6/6".
- Headline 2: summary.txt best MC b0 +0.743 / +0.785 / +0.815 / +0.642 / +0.495 / +0.565 (= 74.25 / 78.5 / 81.5 /
  64.25 / 49.5 / 56.5 pp in exp27.csv); collisions at best ≤ 0.0575; exp27 P2 "≥ the DSRL best in 4/6 (m2 g7 −.002,
  m3 g8 −.005)".
- Headline 3 / Tables 5.9-5.11: probe_rule_bootstrap.txt and probe_rule_n16/n32.txt match every bracket.
- Table 5.13: probe steps k5 / k5 / k4 / k3 / k0 / k6 (probe_rule_n16.txt N16) -> exp27.csv gains 0.72 / 0.625 /
  0.7725 / 0.455 / 0.80 / 0.4675; + bases 25.75 / 35.5 / 21.25 / 50 / 18.5 / 35 = 97.75 / 98.0 / 98.5 / 95.5 / 98.5 /
  81.75 (matches; same as PROBE_K16 and BASE in scripts/exp28/compare_figs.py).
- Table 5.17: 15,008 and 4 x 2 x 15,008 = 120,064 from scripts/exp28/compare_figs.py lines 124-147.
- Model card: checkpoints (scripts/exp15/tasks.py lines 33-35), mlp_dims [512, 512, 512], denoising_steps 20,
  ddim_steps 8, obs_dim 4, action_dim 2, act_steps 4, max_episode_steps 100 (cfg/adsrl/avoid_m1.yaml); "~20 per
  episode" (compare_figs.py line 159); exp14 toy = 2D point mass (exp_14 Stage 0).
- Section 6 figures: michael_probe_rule.png shows 6 settings with probe regret .010-.036 (= 1.0-3.6 pp);
  michael_avoid_dsrl_curves.png titles "10 of 12 / 5 of 12 / 0 of 12 / 0 of 12 runs below .2 at 12k".

## Could not decide / left as is (noted, not changed)

1. Table 5.6, m3 g7 "Best select -1": the exp24 regime table prints 0; the m3 g7 text says "Select is -.01
   everywhere". Both are the note's own numbers; left as -1.
2. Table 5.16 vs exp_24 'Paper figures': the note says on m1 g6 "Select and iterated select reach +.48-.49 only at
   32-33 NFE"; the CSV's best select is b4:8 at NFE 36 (+49.25) and iterated s3-5:4 at NFE 32 (+48.5). The tab uses
   the CSV; the note's "32-33 NFE" is not reconciled.
3. Table 4.6 λ values: exp_24 says the aligned-energy hybrid's "λ is recalibrated on that energy", but the CSV
   conditions use λ 502 / 1010 / 2000, the same as the attractor m3 g5 panel. Values match the CSV; the
   recalibration claim is not checked.
4. Table 2.9 title "Cells where gradient wins" kept; the m1 g6 row is a regime-table tie (flagged in the caption).
   Whether to drop the row is an editorial choice.
5. The "Did not hold" and "Numbers not resolved" blocks are not in the Avoid doc tab (probably on the Did-not-hold
   tab). My fixes 8 and 9 there are local only; whoever owns that tab should apply them there.
6. Table 1.2 "exp15 one seed" vs exp25 "GPU, 3 seeds for k0 / k3 / k6": two original sources disagree; both kept
   (already listed under "Numbers not resolved").
7. Table 5.13 compares DSRL env success (exp25) with select target-gap rate (exp27); the tab already says so. Not a
   number error, but the comparison is across protocols.
