# Verification: Compute and cost tab (2026-12-09)

Tab: doc node a684f98d-cc75 (container 0979feb7-ed2d-4221-a27d-d5dfe843e75f); local copy
report/results-tabs-2026-12-09/tab_compute.md. Doc rev after edits: 53.

Every table's source line cited the inventories ("part A §1.5", "part E §D", ...), which are not evidence. All 23 source
lines were replaced by the original notes / JSON / CSV, and every number was rechecked there. Sources opened:
exp_0, exp_1, exp_2, exp_3, exp_4, exp_5, exp_6, exp_7, exp_9, exp_10, exp_11, exp_12, exp_13, exp_14, exp_15, exp_17,
exp_18, exp_19, exp_20, exp_21, exp_22, exp_23, exp_24, exp_25, exp_26, exp_27, exp_28, exp_29 (adsrl_window copies),
IN_FLIGHT_2026-12-03.md, CS2243Project-charles/report/README.md (line 34), report/windows/index.html (line 263),
report/assets/data/{fig5_summary, can_results, transport_seeds_final, exp13_headroom}.json, figures/exp24/cost_gain.csv.

## Counts (numbers are approximate per table; every one was looked up)

| Table | Numbers | Verified | Derived (rechecked) | Fixed | Removed |
|---|---|---|---|---|---|
| Definitions | 6 | 6 | 0 | 0 | 0 |
| 1.1 can DSRL cost | 40 | 40 | 2 (adaptive / random means already in can_results.json) | 1 (how-to-read) | 0 |
| 1.2 can throughput | 40 | 40 | 0 | 0 | 0 |
| 1.3 can training-free | 35 | 33 | 1 (1.4 ms = 4.5 − 3.1) | 2 (exp28c scope; exp29 "1 h") | 0 |
| 2.1 square DSRL cost | 30 | 30 | 0 | 0 (caption only) | 0 |
| 2.2 square throughput | 11 | 11 | 0 | 1 (k6 / k7 column meaning) | 0 |
| 2.3 square training-free | 25 | 24 | 0 | 1 (exp29 "1 h") | 0 |
| 3.1 transport DSRL cost | 35 | 34 | 1 (residual 0.3 = mean of 0 / 0 / 1 %) | 1 (how-to-read "about 2x") | 0 |
| 3.2 transport throughput | 20 | 20 | 0 | 0 | 0 |
| 3.3 exp13 best-of-N | 16 | 14 | 2 (+4.8 / +5.3 pp) | 1 (misquoted "+22-30 % wall per arm", scope) | 0 |
| 3.4 exp14 cost | 12 | 12 | 0 | 0 | 0 |
| 3.5 transport training-free | 30 | 28 | 0 | 2 ("up to ~4.5 h"; exp29 "2.5 h, 28 CPUs") | 0 |
| 4.1 td20 | 28 | 27 | 0 | 1 (14 h limit range) | 0 |
| 5 DP | 0 | - | - | 1 (statement re-sourced) | 0 |
| 6.1 Avoid DSRL | 22 | 17 | 0 | 1 (adaptive-k scope) | 2 rows (5 numbers) |
| 6.2 Avoid sampler | 20 | 20 | 0 | 0 | 0 |
| 6.3 Avoid NFE vs gain | 52 | 52 | 0 (best-row choice rechecked) | 0 | 0 |
| 6.4 Avoid critic data | 15 | 15 | 0 | 0 | 3 policy names |
| 7.1 π0 | 30 | 25 | 0 | 3 (~50 GPU-h; exp_7 runs; exp10 3.5 h) | 0 |
| 8.1 π0.5 exp11-12 | 12 | 12 | 0 | 0 | 0 |
| 8.2 π0.5 LIBERO-PRO | 30 | 27 | 0 | 3 (P2 memory; "measured" on E1; per-condition time) | 0 |
| 8.3 π0.5 LIBERO | 30 | 29 | 1 (−8 % = 0.92x) | 1 (how-to-read range) | 0 |
| 9.1 / 9.2 furniture | 62 | 62 | 0 | 0 | 0 |
| 10.1 toy | 14 | 14 | 0 | 0 | 0 |
| Total | ~620 | ~592 | ~8 | 19 | 2 rows + 3 names |

Citations added or sharpened: 23 table source lines, the intro, and 3 bullets (Table 2.2 base eval, Table 9.1 packing and
planned-sweep bullets), plus in-cell notes for Tables 6.3 how-to-read and 3.3 how-to-read.

## Removals

1. Table 6.1 row "Per run (derived) | ≈ 3.5 cores x 3.8-4.5 h ≈ 13-16 core-h". Not in exp_25; it is a product
   (multiplication is not an allowed derivation), and "~3.5 cores" is the gate's per-run cost (exp_25 line 55), while
   production ran 8 runs per 28-CPU job (line 70).
2. Table 6.1 row "Rollouts used | one DSRL run 8k-15k chunks, against critic data ≈ 77k chunks per policy (asset
   michael_rollout_cost.png)". The only place these numbers appear is report/presentation-assets-2026-12-09/00_INDEX.md
   (line 60); figures/compare-20261208/ has only PNGs; no note states "8k-15k chunks" for a DSRL run (exp_25 counts env
   steps, 15k per run). The critic chunk counts remain in Table 6.4 (exp_27).
3. Table 6.4 policy names "(avoid_d56)", "(avoid_d57)", "(avoid_d58)". grep over all exp_*.md and STEERING-RESULTS finds
   no "d56/d57/d58".

## Fixes (old -> new; source)

1. Table 1.1 how-to-read. Old: "adaptive and random k cost ~1.4-1.5x the fixed-k run for no gain on can" (ratio, not in
   any source). New: "adaptive and random k cost 2.48-2.65 GPU-h per run against 1.77-1.79 for fixed k, for no gain on can
   (93.4 / 92.4 vs 93.2 %)" (fig5_summary.json gpu_hours; can_results.json final).
2. Table 1.3 row. Old: "Critic data-scaling study (exp28c, can) | 48 min". exp_28 line 54/57: job 66961990 refit square and
   can critics, "scaling COMPLETED (48 min)". New label: "(exp28c, can + square in one job, 66961990)".
3. Tables 1.3 / 2.3 exp29. Old: "1 h, 28 CPUs" and "shared 1 h job with can, 28 CPUs". exp_29 line 37 reads "280269
   e29-cansq (shared 28 CPU, 1 h)"; it does not say whether 1 h is the limit or the run time. New: "job 280269, shared,
   28 CPUs; listed as "1 h" in exp_29 Runs (time limit or run time not stated)" / "same job 280269 as can (shared, 28 CPUs;
   "1 h" as listed in exp_29 Runs)".
4. Table 3.5 exp29. Old: "2.5 h, 28 CPUs (job 280286)". Same line: "280286 e29-transport (2.5 h)"; no CPU count. New: "job
   280286, listed as "2.5 h" in exp_29 Runs (time limit or run time and CPU count not stated)".
5. Table 3.5 exp28b. Old: "up to ~4.5 h per grid job". exp_28 line 100: "transport_b COMPLETED (~4.5 h)" (one job). New:
   "transport_b grid job ~4.5 h".
6. Table 2.2. Old row "Fixed k6 / k7 | 20.8 / 21.7" under the header "Train rate / effective", which reads as train 20.8 /
   effective 21.7. exp_3 12:15 table: train rate 20.8 / 21.7 for k6 / k7, Eff "—". New: "20.8 / 21.7 (train rate for k6 /
   k7; effective not given)".
7. Table 3.1 how-to-read. Old: "at about 2x the GPU-h; exp10 gives the reason". New: "at 48.6-48.8 GPU-h per run vs
   22.2-25.5; exp_10 Discussion gives the reason" (fig5_summary.json; exp_10 line 120).
8. Table 3.3 how-to-read. Old: 'cost "+22-30 % wall per arm" over N = 1'. exp_13 line 135 reads "the 640-candidate arms
   cost +22–30% per arm over N=1", and it refers to the seed-1 runs U / P (wall 434-623 s), not the s2 / s3 walls in the
   table. New: "cost +22–30 % wall time per arm over N = 1 (exp_13 Phase 0B, seed-1 runs; smoke: ~10 % ...), for +4.8-5.3
   pp (derived: 87.3 − 82.5, 87.8 − 82.5)".
9. Table 4.1 row. Old: "a 14 h job limit was reached at ~1.79-1.92M env steps (interim log); one input-matched run "timed
   out" at 1.92M". exp_17: "td20 seeds 4/5 (e17-gap-td20-45 65591277) hit the 14 h limit at 1.79M" (line 140);
   "input-matched k0 ... (1.92M, job timed out ...)" (line 117) - the 1.92M job's limit is not stated. New: 'td20 seeds 4/5
   (job 65591277) "hit the 14 h limit at 1.79M"; input-matched k0 at 1.92M: "job timed out"'. Label "(exp15 / exp17 gap
   study)" -> "(exp17 td20 gap study)" (the numbers are all exp_17).
10. Table 6.1 row label. Old: "Adaptive k (exp15)". exp_15 line 135-136: "Adaptive k never beat the best fixed k (...
    Avoid, DP tasks, π0.5) and costs 1.4–2× the wall time" - not Avoid-specific. New: "Adaptive k (exp15, pooled over
    Avoid, DP tasks and π0.5)".
11. Table 7.1 row exp_7 total. Old: "15 π0 runs, ~50 GPU-h (blind review notes, context only)". exp_7 20:35 entry:
    "→ ≈51 GPU-h" (a priori, before launch); no measured total in exp_7. New: "15 π0 runs; a priori estimate ≈51 GPU-h
    (exp_7 2026-11-07 20:35 entry); no measured total".
12. Table 7.1 row exp_7 runs. Old: "420-460k env steps/h; task 8 adaptive took 3.7 h". The source is exp_9, which says
    both "exp7 t8 adaptive took 3.7 h in total" (line 91) and "exp7 t8 k3 took 3.7 h" (line 112) and "exp7 t8 k3/k0 at
    the same stage, 420–460k/h" (line 111). New: 't8 k3 / k0 at 420–460k env steps/h; "exp7 t8 adaptive took 3.7 h" and
    "exp7 t8 k3 took 3.7 h" (both quoted in exp_9)'.
13. Table 7.1 row exp10 seeds. Old: "~3.5 h per run, 1 H100 each, 18 runs". exp_10 lines 9 and 12 are the plan ("~3.5 h
    each"; "18 × 3.5 h ≈ 63 GPU-h"). New: "planned ~3.5 h per run, 1 H100 each, 18 runs (exp_10 Plan; no measured time)".
14. Table 8.2 row exp17. Old: "(measured ~27 GB RSS, ...); multi-task P2 needed 120 GB after an OOM at 48 GB". exp_17 line
    50: "(measured E1: ~27 GB RSS, ~1.5 cores average)"; line 63-64: "OOM-killed (... 48-50 GB at the 48G step limit);
    resubmitted with RUN_MEM=120G". New: "(measured on E1: ~27 GB RSS ...); multi-task P2 was resubmitted with 120 GB after
    an OOM at the 48 GB limit".
15. Table 8.2 row exp19 sweep. Old: "~5 min start-up + 7.4 min per 150-episode condition; 150-episode condition ~15
    CPU-hours vs ~5 GPU-minutes". exp_19 13:15 entry: "~5 min startup + 7.4 min/condition" (episode count not stated);
    CPU-feasibility entry: "A 150-episode condition (~4,000 chunk calls) would take ~15 CPU-hours vs ~5 GPU-minutes".
    New: "~5 min start-up + 7.4 min per condition (requeue, 13:15 entry); a 150-episode condition estimated at ~15
    CPU-hours vs ~5 GPU-minutes (CPU-feasibility entry)".
16. Table 8.3 how-to-read. Old: "a last-step gradient costs 0-17 % extra sampler time". exp_24 libero_10 table has k9 at
    0.95× / 0.92× (faster than base). New: "a last-step gradient changes sampler time by −8 % to +17 % (0.92x on libero_10
    to +17 % on CPU)".
17. Table 2.1 caption. Old: "final success = single last eval (part E §A.2; no L3 JSON for square)". New: 'final success
    = fig5_summary.json "final_success" = the last deterministic eval (report/README.md line 34)'. Values unchanged
    (96.5 / 98 / 97-98-97 / 96-97-98 / 0.5-1.5-3 all match the JSON).
18. Section 5. Old: "No compute or cost numbers in the inventories." New: "No compute or cost number found in the notes
    for these policies (grep of exp_15-exp_17, 2026-12-09)."
19. Intro. Old: "numbers are copied from the inventories (parts A-E) and the notes they cite." New: states the 2026-12-09
    check against notes, Charles's report and figures files.

## Source lines (all 23 replaced; summary)

1.1 fig5_summary.json (task = can) + can_results.json "final". 1.2 exp_0 Results tables, exp_1 throughput paragraph,
exp_2 19:58 / 19:30 / Residual SAC, exp_3 12:15 "Can C1 rates", exp_4 23:40 / 11:45. 1.3 exp_23 Results / Jobs, exp_23b
cost, exp_28 Runs / exp28b-c / exp28d lines, exp_29 Runs, exp_20 timing. 2.1 fig5_summary.json (task = square) +
README.md line 34. 2.2 exp_3 12:15 "Square rates" + exp_1 line 90. 2.3 exp_20 timing, exp_28 smoke / 66933216 /
66934518 / exp28d, exp_29 Runs. 3.1 fig5_summary.json (task = transport), exp_10 Results table, transport_seeds_final.json
"means". 3.2 exp_3 13:00, exp_5 01:05 / 12:30, exp_10 11-09 20:19 / 11-10 04:19, exp_13 11-13 16:30, exp_1 line 90.
3.3 exp_13 "Phase 0B seed replicate" + wall line 166, Phase 0B bullets, 17:27 entry, exp13_headroom.json. 3.4 exp_14
2026-11-11 10:55 / 12:45 / 13:10, 2026-11-12 00:00; windows/index.html line 263. 3.5 exp_20 timing, exp_28 exp28b-e
lines, exp_29 Runs, exp_19 22:40. 4.1 exp_17 2026-12-03, exp_20 timing, exp_23 "td20 select". 6.1 exp_25 Setup / Progress,
exp_15 Discussion. 6.2 exp_21 Overhead + Wave 2, exp_24 timing + hybrid gate, exp_26 timing. 6.3 figures/exp24/cost_gain.csv
+ exp_24 cost_gain section. 6.4 exp_27 Model / collection / grid, exp_22 cost. 7.1 exp_7, exp_9, exp_10 Plan, exp_11.
8.1 exp_12, exp_11. 8.2 exp_17, exp_18, exp_19, IN_FLIGHT "Cost so far", exp_21. 8.3 exp_21 timing + generic prompt,
exp_24 libero_10 table, commitment curve (job 66587235, line 31), flip-rate probe (job 66651191). 9.1 exp_6 Results
"Phase 0: throughput" + 00:40 + 22:20. 9.2 exp_6 Results + 13:45 + 14:30. 10.1 unchanged (exp_14 log).

## Spot notes on verified items

- fig5_summary.json: every GPU-h / wall-h in Tables 1.1, 2.1, 3.1 matches to the printed decimals (e.g. can k0 1.768 /
  10.61; transport adaptivedetach s1-s3 48.595 / 48.697 / 48.771; residual 3M 4.887 / 4.830 / 4.826).
- Table 6.3: awk over cost_gain.csv, max gain per (panel, family), returns exactly the 13 rows in the table with the same
  NFE, gain, collision and wall_x_base.
- Table 3.4 total "about 0.8 GPU-h and 315 CPU core-h" = windows/index.html line 263, verbatim.
- Table 9.1 / 9.2: exp_6 Results "Phase 0: throughput" table and bullets (lines 106-121), 00:40 entry (2.64k, 9.5M/h,
  228M/24 h), 22:20 entry (21.0 / 27.2 / 40.0 ms), 14:36 entry (306 vs 140 s), "Compute estimate" (200-400 GPU-h).
- Table 10.1: exp_14 lines 304, 295, 287, 279, 271, 267, 178.

## Could not decide / left as is

- Table 1.3 row "NFE per decision (ideal count, derived from the exp24 rule at K = 8)": applies exp_24's counting rule
  (line 645, PENDING) to can's K = 8; no note computes NFE for can. Kept as a definition, labelled "derived".
- exp_29 "1 h" / "2.5 h": whether these are walltime requests or measured run times cannot be told from the note (kept
  with that caveat).
- Table 2.2 residual "33" sits under "Train rate / effective" with no effective rate (source "—"); left as is.
- Table 6.1 "Gate run | ~3.5 cores, 8 GB, ~4.6 env steps/s": exp_25 line 55 lists this under the setup as "CPU cost per
  run"; line 93 calls 4.6 "the gate measured". Kept.
