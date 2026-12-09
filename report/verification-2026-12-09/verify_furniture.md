# Verification: FurnitureBench tab (2026-12-09)

Tab: doc node 390048e1-d1b5 (container 0979feb7-ed2d-4221-a27d-d5dfe843e75f); local copy
report/results-tabs-2026-12-09/tab_furniture.md. Doc rev after edits: 15.

Only original source used: /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_6_furniture_2026-11-06.md
(cited below as exp_6, with line numbers of that file). Presentation index checked:
report/presentation-assets-2026-12-09/00_INDEX.md (grep -i furniture: no hit).

## Counts

| Block | Numbers checked | Verified | Derived (rechecked) | Fixed | Removed |
|---|---|---|---|---|---|
| Model card | 34 | 34 | 0 | 0 | 0 |
| Headlines | 16 | 13 | 2 (+31.5 pp; "30 min later") | 1 (base range of learning checks) | 0 |
| Table 0.1 + bullets | 14 | 13 | 1 ("four other stabilization variants" = count of 00:40 still-running list) | 0 | 0 |
| Table A1.1 | 58 | 58 | 0 | 1 (LC4 outcome, sources disagree; both kept) | 0 |
| Table A1.2 + bullet | 76 | 68 | 7 (gain column +31.5 / +0.5 / +12.5 / +18.5 / +15.5 / +12.5 / +5.5) | 1 (caption base quote) | 0 |
| Table A4.1 + bullet | 7 | 6 | 0 | 1 (K not stated in the 14:08 entry) | 0 |
| Table A5.1 + bullet | 12 | 11 | 1 (0.9 pp) | 0 | 0 |
| Table B5.1 + B1 | 8 | 8 | 0 | 0 | 0 |
| Table C5.1 | 7 | 6 | 1 (1.7 pp) | 0 | 0 |
| Did-not-hold section (local file only; not in the doc copy) | 42 | 42 | 0 | 0 | 0 |
| Total | ~274 | ~259 | 12 | 4 | 0 |

Citations added or sharpened: 14 (model-card source line; Hardware headline; 3 Table 0.1 bullets; A1.2 caption;
A4.1 caption; n = 2048 bullet; collapse bullet x2; CEM bullet x2; B1 x2).

Nothing was NOT FOUND; nothing removed.

## Fixes (old -> new), applied to doc and local file

1. Headline 2 (MISMATCH of meaning). Old: "No learning check ended above the K = 20 base (41.8-42.1 %)". LC3's last det
   eval is 44 % (exp_6 line 128, "last 0.44 (26M)"), which is above 42.1 %, so the sentence was false as written. The note
   judges against a base range: "neither LC3 nor LC4 ends above base (0.41–0.45 at this K=20)" (exp_6 line 61).
   New: "No learning check ended above base (exp_6 19:30 entry: "neither LC3 nor LC4 ends above base (0.41–0.45 at this
   K=20)"; measured K = 20 base 42.1 / 41.8 %)".
2. Table A1.1, LC4 Outcome (sources disagree, both kept). Old: "Finished its 5 h". exp_6 line 61 (19:30): "LC4 ...
   finished: det eval 0.42 at the end (29.6M env steps, 230k updates)"; exp_6 line 60 (19:35): "LC4 ... det eval fell
   further to 0.37 at 26M ...; cancelled ~35 min early since the trend was clearly down". New: "Finished per the 19:30
   entry ("LC4 ... finished"); the 19:35 entry says "cancelled ~35 min early" (entries disagree)". "5 h" itself is the
   ≤5 h job limit (exp_6 line 66), not a stated run length.
3. Table A1.2 caption (MISMATCH of quote). Old: 'the note quotes the base as "0.40-0.45"' - that string is not in exp_6.
   New: 'the note quotes the base as "0.42–0.45" (00:40 entry) and "0.40–0.44" (21:20 entry)' (exp_6 lines 50, 57).
4. Table A4.1 caption. Old: "β = 0.3, 64 envs, K = 20, det eval". The 14:08 entry (exp_6 line 79) does not state K; the
   base 0.44 and its ±0.12 come from the 13:30 GPU smoke at K = 20 (line 87). New: "β = 0.3, 64 envs, det eval; 1 seed.
   The 14:08 entry does not restate K; its base (44 %) is the 13:30 GPU smoke at K = 20 (±12 from that entry)."
5. Headline 5 citation. Old: "(compute tab)". New: "(exp_6 Analysis, "Hopper bug" and "No GPU packing")" (exp_6 lines
   133-134).

## Citations added (no number changed)

- After "Model card": "Source: exp_6_furniture_2026-11-06.md, status line, "Decisions (user, 2026-11-06)", "Setup
  (Phase 0, as implemented)", "Sweep setup", Results "Phase 0: base policy", Progress Log 2026-11-06 13:00 and
  2026-11-07 11:00."
- Table 0.1 bullets: '(exp_6 "Setup (planned)" and "Sweep setup")' (lines 17, 34); '(exp_6 2026-11-07 00:40 entry)'
  (line 50); '(exp_6 11:00 entry)' (line 48).
- n = 2048 adaptive bullet: "(exp_6 Progress Log 15:30)" (line 66).
- Collapse bullet: "(exp_6 Progress Log 15:00, 15:12, 21:20, 00:40)" (lines 70, 67, 57, 50) and '(exp_6 Analysis,
  "Early collapse of k0 DSRL")' (line 135).
- CEM bullet: "(exp_6 21:20 entry)" (line 57), "(19:35 entry)" (line 60).
- B1: "(exp_6 11:00 entry)" (line 48), "(exp_6 21:20 and 19:30 entries)" (lines 57, 61).

## Spot notes on verified items

- Base success table: exp_6 Results "Phase 0: base policy" (lines 97-104) matches A5.1 / B5.1 / C5.1 and the model card
  exactly (one_leg 0.414 / 0.421 / 0.418 / 0.405 / 0.408; lamp 0.033 / 0.040 / 0.036 / 0.025 / 0.043; round_table 0.033 /
  0.050 / 0.050). Smoke 0.44 (±0.12) line 87; A100 probe 0.035 (±0.02) line 75.
- A1.1 curves: lines 63-64, 67, 70, 73, 128-129. A1.2 curves and job ids: lines 50-58. Did-not-hold numbers: lines 50-58,
  51 (crash), 68 (n = 2048 stall), 48 (lamp k0), 79 (residual).
- Derived arithmetic rechecked: 72 − 40.5 = 31.5; 41 − 40.5 = 0.5; 53 − 40.5 = 12.5; 59 − 40.5 = 18.5; 56 − 40.5 = 15.5;
  46 − 40.5 = 5.5; 41.4 − 40.5 = 0.9; 5.0 − 3.3 = 1.7; 11:00 − 10:30 = 30 min.
- A6: 00_INDEX.md has no furniture entry (grep). Who ran = Charles: exp_6 is in the exp_0-exp_14 range that the brief
  assigns to Charles; line 93 "Phase 0 ... delegated to a subagent".

## Could not decide / left as is

- Table 0.1 and C1 say round_table jobs were "cancelled before starting". exp_6 line 49 says they had "afterany on the
  one_leg jobs" and line 48 that 18 queued/running jobs were cancelled at 11:00; the note never says explicitly that they
  had not started. Kept (follows from the afterany dependency, since the one_leg jobs were cancelled at the same time).
- Model card "trained with 100 DDPM steps" rests on the checkpoint name "td100" and the "DDPM-100 (DPPO sampler)" column;
  the note does not say "trained with" in words. Kept.
- The doc copy has no "Did not hold" section (its A1.2 caption points to the Did-not-hold tab, which is not in my scope);
  the local file's section was checked and is accurate.
