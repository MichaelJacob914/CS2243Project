# Verification: 2D point-mass toy tab (2026-12-09)

Tab: doc node c684a50d-d221 (container 0979feb7-ed2d-4221-a27d-d5dfe843e75f); local copy
report/results-tabs-2026-12-09/tab_toy.md. Doc rev after edits: 10.

Original sources used: /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_14_critical_windows_2026-11-10.md
(cited as exp_14 with file line numbers), /n/home12/mgjacob/CS2243Project-charles/report/windows/index.html (line 154,
"Toy check" caption), file-system checks of report/assets/ in both repos, report/presentation-assets-2026-12-09/00_INDEX.md.

## Counts

| Block | Numbers checked | Verified | Derived (rechecked) | Fixed | Removed |
|---|---|---|---|---|---|
| Intro + model card + "what is measured" + gate | 24 | 24 | 0 | 0 | 0 (inventory claim reworded, see 1) |
| Headlines | 17 | 17 | 0 | 0 | 0 |
| Table 5.1 | 60 | 60 | 0 | 0 | 0 |
| Table 5.1 "How to read" | 4 | 2 | 0 | 2 (3.4 / 6.5 rounded and "about half" ratio claim) | 0 |
| Table 5.2 | 34 | 31 | 3 ((b) 9 / 9, (c) 9 / 9, null-vs-null 0 / 9; also stated verbatim in Design change 4) | 1 (caption seeds 1-5 -> 2-5) | 0 |
| Table 5.3 + how to read | 22 | 22 | 0 | 0 | 0 |
| Estimator checks + design consequences | 20 | 20 | 0 | 0 | 0 |
| Figures | 2 dates/times | 2 | 0 | 0 | 0 |
| Did-not-hold section (local file only; not in the doc copy) | 22 | 20 | 0 | 2 (Charles quote wording; attribution of 3.1 / 5.5) | 0 |
| Total | ~205 | ~198 | 3 | 5 | 0 |

Citations added or sharpened: 9 (intro; model-card source line; model-card checkpoint cell; "what is measured"; gate;
Table 5.1 source; Table 5.2 source; estimator checks; figures bullet). All references to the inventories ("the
inventory", "parts A-E", "part B §1.2", "part E §0", "part E §A.3.d") were replaced by original sources.

## Fixes (old -> new), applied to doc and local file

1. Intro. Old: "The inventories contain one synthetic setting: ... No other toy or synthetic task appears in parts A-E
   (D3IL Avoid has its own tab)." (inventory as evidence). New: "Among the experiment notes (exp_0-exp_29,
   STEERING-RESULTS-2026-12-06.md, IN_FLIGHT_2026-12-03.md), only exp_14 has a toy task (grep "toy", 2026-12-09): the 2D
   point-mass toy that gated exp14's critical-window measurement (D3IL Avoid has its own tab)." Checked: grep -il toy over
   those files returns only exp_14.
2. Model card checkpoint cell. Old: "path not given in the inventory). Trained 30k steps in 35 s, final loss 0.046". New:
   "exp_14 gives no checkpoint path; Stage 0 outputs in results/exp14/stage0/). Trained 30k steps in 35 s, loss 0.046
   (exp_14 21:46 entry)" (exp_14 line 304: "train 30k steps in 35 s, loss 0.046"; "Outputs: results/exp14/stage0/").
3. Table 5.1 "How to read" (claim not in source; ratio not an allowed derivation). Old: "the policy's route curve is
   always about half as wide as the null's (3.4 vs 6.5 at the accepted gate); the failures are interval overlaps, not
   reversed point estimates." New: "the policy's route width is below the null's in every row (3.41 vs 6.46 at the accepted
   gate); the failures are interval overlaps, not reversed point estimates (a reversed point estimate occurs only in the
   P = 16 power diagnostic, seed 2, Table 5.3)." (exp_14 line 295: P = 16 seed 2 = 4.06 / 3.72.)
4. Table 5.2 caption. Old: "22:30 (power diagnostic, job 59625978, seeds 1-5) and 23:35 (seeds 9-16, job 59651324); part
   B §1.2." exp_14 line 295: job 59625978 ran "measurement seeds 2–5 (seed 1 = the original run)". New: "22:30 (power
   diagnostic, job 59625978, seeds 2-5; seed 1 = the 21:46 run), 23:25 (seed 8) and 23:35 (seeds 9-16, job 59651324);
   final-row 8 / 9 and 9 / 9 counts as stated in Design change 4." (exp_14 line 70: "(a) passed 8/9 ...; (b), (c) and
   null-vs-null passed 9/9".)
5. Did-not-hold, Charles quote (local file only; the doc copy has no Did-not-hold section). Old: quoted as "policy window
   width 3.1 against 5.5 for the control ... passed 8 of 9 repeats" and asserted "3.1 / 5.5 are the seed-1 P = 16 numbers".
   The caption actually reads "In log-SNR units, the policy's width is 3.1 against 5.5 for the control. The method passed
   this check in 8 of 9 repeats" (windows/index.html line 154), and the same caption describes "64 chunks × 16 redraws per
   step", so the seed-1 (P = 16) attribution is an inference, not a source statement. New text quotes the caption exactly,
   says 3.1 / 5.5 "match" seed 1 (3.06 / 5.52, exp_14 21:46) and that the run behind them is not stated in either source.

## Citations added (no number changed)

- Model card source line: "Source: exp_14_critical_windows_2026-11-10.md, status line, Setup "Stages" (Stage 0) and
  "Estimators", Progress Log 2026-11-10 21:46, Design change 4."
- "What is measured": '(exp_14 Setup "Estimators": "Resolved fraction" and "Gaussian null"; "Expected results")' (lines
  25, 27, 172).
- Gate paragraph: '(exp_14 Setup "Stages", Stage 0; Design change 3 dropped the two-rise clause of (c).)' (lines 156-159,
  62).
- Table 5.1 source: "21:46, 22:29, 22:55, 23:25 and 23:35 entries (exp_14_critical_windows_2026-11-10.md)" (lines 304,
  287, 279, 271, 267).
- Estimator checks: "sampler-sanity numbers from the 21:46, 22:29 and 22:55 entries; R(t = 99) ≤ 0.03 from the 22:30
  entry" (lines 304, 287, 279, 295).
- Figures: "(grep finds no reference in CS2243Project-charles/report/index.html or report/windows/index.html,
  2026-12-09)" replaced "part E §0".

## Spot notes on verified items

- Seed 1 / 6 / 7 / 8 rows: exp_14 lines 304 / 287 / 279-284 / 271-276 match every width, interval, midpoint, −ln λ_max,
  PC1 value and ΔBIC (14.9; 17.2 with null 5.1). Seeds 9-16: line 267-270 (2.88–3.77, 4.98–6.43, −0.97 to −1.28 vs
  ≈ −1.16, 5 / 90 vs 0 / 90, power ≈ 0.9).
- Table 5.3: line 297 lists five P = 16 pairs and four P = 64 pairs; seeds 1-5 / 2-5 mapping follows "seed 1 = the
  original run" (line 295) and seed 1 = 3.06 / 5.52 (line 304).
- Estimator checks: line 305 (≤ 0.026, λ = 0.01–2, ≤ 0.036, 4.39); |R| ≤ 0.016 / 0.017 and energy p values lines 282,
  292, 304.
- Figure files: report/assets/figs/exp14_stage0_control.png exists in both repos (137,997 bytes each); report/assets/ has
  only data/ and figs/ in both repos, so anim/ and video/ do not exist. 00_INDEX.md has no toy entry; its
  charles_window_width_vs_null.png row is "44 / 77 states vs 0 / 77", i.e. transport states.
- Model card "Who ran: Charles": exp_14 is in the exp_0-exp_14 range the brief assigns to Charles, and its paths are under
  /n/netscratch/olveczky_lab/Lab/charleszhang/; "Fable" from the status line.

## Could not decide / left as is

- The source of Charles's caption numbers 3.1 / 5.5 (see fix 5). Possibly the 2026-11-12 animation data job 60036820
  ("per-state widths and midpoints for the video"), but no source gives those values; left open.
