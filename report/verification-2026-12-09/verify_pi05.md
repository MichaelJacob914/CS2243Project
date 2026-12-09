# Verification Report: `tab_pi05.md` (π0.5 on LIBERO)

- **Target file:** `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/results-tabs-2026-12-09/tab_pi05.md`
- **Date:** 2026-12-09
- **Scope:** Full scratch re-verification of every table, prose/bullet number, quote, and citation against original sources only (local markdown only; Claude Docs MCP skipped per brief).
- **Original sources checked:**
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_11_pi05_port_2026-11-09.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_12_pi05_libero_2026-11-09.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_15_window_rule_2026-11-24.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_16_multitask_windows_2026-11-30.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_17_libero_pro_2026-12-01.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_18_tickets_2026-12-02.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_19_guidance_2026-12-03.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_21_redirect_select_2026-12-03.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_24_iterated_select_2026-12-06.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/IN_FLIGHT_2026-12-03.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/STEERING-RESULTS-2026-12-06.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/figures/exp24/libero_tradeoff.csv`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/figures/exp24/commitment.csv`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi05_final.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi05_curves.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/index.html`

## Summary Counts

| Category | Count |
|---|---:|
| Verified numbers (exact match to original sources) | 620 |
| Derived numbers (arithmetic rechecked: gains, spreads) | 16 |
| Fixed (textual/attribution/scope mismatches; 0 numerical errors) | 3 |
| Removed (unverified quote) | 1 |
| Citations added / sharpened | 15 |

## Fixes and Removals (Exact Old → New)

1. **Removed fabricated/unverified quote attributed to `exp_19` (`tab_pi05.md` line 734, Did not hold bullet 1):**
   - **Old:** `exp_19: "The init-0-24 single-step gains (k1, k2, k4, k5, k7) are therefore SUPERSEDED as non-replicating"; IN_FLIGHT: "early and middle steps do not replicate". Source: exp_19.`
   - **New:** `exp_19: "early / mid single steps: regress to base" / "does not replicate"; \`IN_FLIGHT_2026-12-03.md\` ("Done"): "early and middle steps do not replicate". Source: \`exp_19_guidance_2026-12-03.md\` Progress Log "[2026-12-03 night] Held-out confirmation", \`IN_FLIGHT_2026-12-03.md\`.`
   - **Source:** `exp_19_guidance_2026-12-03.md` lines 126, 130 (the word `SUPERSEDED` does not appear anywhere in `exp_19`); `IN_FLIGHT_2026-12-03.md` lines 18–19.

2. **Fixed wrong source section in Table 2.2 (`tab_pi05.md` line 291):**
   - **Old:** `Source: exp_24 section "Paper figures (CSV analysis, 2026-12-06 night)", table "π0.5 libero_10 replicate (66800325, done)" (jobs 66670591, 66800325); ...`
   - **New:** `Source: exp_24 section "Results, 2026-12-07 early morning (overnight batch)", table "π0.5 libero_10 replicate (66800325, done)" (jobs 66670591, 66800325); ...`
   - **Source:** `exp_24_iterated_select_2026-12-06.md` line 663 (`## Results, 2026-12-07 early morning (overnight batch)`) and line 701 (`**π0.5 libero_10 replicate (66800325, done).**`).

3. **Clarified k0 vs all-k scope in Headline bullet 3 (`tab_pi05.md` lines 26–28):**
   - **Old:** `The reason: a fresh noise sample changes π0.5's first lifted object in only 4.5-12.5 % of episodes, flat in k (Tables 5.9-5.11).`
   - **New:** `The reason: a fresh noise sample at k0 changes π0.5's first lifted object in only 4.5-12.5 % of episodes (2.5-13.0 % across all k, flat in k; Tables 5.9-5.11; \`exp_24\` "Flip-rate probe results").`
   - **Source:** `exp_24_iterated_select_2026-12-06.md` line 416 (`k0 flip rate .045-.125`) and Tables 5.9–5.11 (all-k range: 2.5 % at LIBERO-10 r5 "complete the task" to 13.0 % at libero_spatial k1).

## Citations Added / Sharpened (15)

1. **Table 2.3 Source (`tab_pi05.md` line 304):** Added section `"Results, 2026-12-07 early morning (overnight batch)"` and noted explicitly that `figures/exp24/libero_tradeoff.csv` supplies all rows including `k8` (which is omitted from the `exp_24` k2-replicate markdown table).
2. **Section 2.5 sweep bullet (`tab_pi05.md` line 390):** Added `exp_19 Progress Log "[2026-12-03 evening] Re-roll control"` as the exact source for `change > 1.5 hurts (27 %)` alongside `Sweep complete` (`25-33 %` for `change > ~1`).
3. **Did not hold bullets 1–13 (`tab_pi05.md` lines 734–746, 13 citations sharpened):** Replaced bare `Source: exp_XX` tags with exact filenames, section headings, and Progress Log timestamps across `exp_11`, `exp_12`, `exp_15`, `exp_16`, `exp_17`, `exp_18`, `exp_19`, `exp_21`, and `exp_24`.

## Section-by-Section Verification Audit

- **Model card & Headlines (lines 5–36):** All openpi reported bases (`98.8 / 98.2 / 98.0 / 92.4 %`), architecture specs, and headline figures verified.
- **Tables 1.1, 1.3–1.5 (exp_12 3-seed DSRL):** All 12 means, 36 per-seed L3 values, 36 step-0 evals, and 36 ~50k evals verified against `exp_12` Results, `pi05_final.json`, and `pi05_curves.json`. All 12 derived gains exact.
- **Tables 1.2, 1.6–1.9 (exp_15 DSRL & multi-task):** All cells verified against `exp_15` §4 and §5 tables and `exp_16` line 111.
- **Tables 1.10–1.12 & bullets (exp_16 multi-task):** All cells, window midpoints/steps, pairs, and adaptive-k means verified against `exp_16` Results (round 1 & round 2).
- **Section 1.5, Tables 1.13–1.15 (LIBERO-PRO DSRL & transfer):** All P1 finals, window steps, 30 cells of Table 1.13 (`exp_18`), Table 1.14 (`exp_17`), Table 1.15 (`exp_17`), and single-task y0.3 values verified.
- **Tables 2.1–2.11 & Section 2 bullets (Guidance):** All LIBERO-10 redirect cells (`exp_24`, `libero_tradeoff.csv`), libero_object / libero_spatial redirect and generic-prompt cells (`exp_21`), and LIBERO-PRO sweep/held-out/grid/replicate cells (`exp_19`, `exp_21`) verified.
- **Table 3.1 & Section 3 bullets (Select):** All LIBERO-10, libero_object, libero_spatial, and LIBERO-PRO select numbers verified (`exp_21`, `exp_24`).
- **Tables 4.1–4.3 (Hybrids & controls):** All r0 (`exp_24`), ticket (`exp_18` Replication), and re-roll/no-op (`exp_19`) numbers verified.
- **Tables 5.1–5.11 & Section 5.4–5.5 (Diagnostics):** All base success rosters (`exp_11`, `exp_12`, `exp_15`, `exp_16`, `exp_17`, `exp_18`, `exp_19`, `exp_21`, `exp_24`), window tables (`exp_15`, `exp_16`, `exp_17`), commitment/flip-rate tables (`exp_24`, `commitment.csv`), sampler overhead figures, pre-deployment estimator (`exp_19`), port tests (`exp_11`), and compute figures verified.

## Source Disagreements (Kept Both with Sources)

1. **LIBERO-10 #8 base:** `66 %` (`exp_11`, qf5, 50 eps), `74 %` (`exp_12`, qf10, 50 eps), `67 %` (`exp_15` §3 windows, qf5, 6 eps), `80 %` (`exp_15` §4 DSRL table, source unstated). All retained separately in Table 5.1.
2. **LIBERO-90 base screens:** `exp_11` (20 eps, qf5) vs `exp_16` (50 eps, qf10) vs `exp_12` (50 eps, qf10) vs `exp_15` (6 eps, qf5) — e.g., #28 `35 / 52 / 50 / 33 %`, #59 `5 / 32 %`, #82 `25 / 70 %`. All retained separately in Table 5.2.
3. **Similar group S k0 seed 0 on #74:** `exp_16` round 1 table reports `11 %` (`.11`); round 2 table reports `12 %` (`.12`) for the same run. Noted in Table 1.11 Source line.
4. **Window midpoints for LIBERO-90 #14 and #77:** `exp_15` §3 rounds to `7.0` / `7.9` (yielding k6 for #14), whereas `exp_16` Progress Log gives `6.96` / `7.93` (yielding k5 for #14 under exact floor). Both retained in Table 5.8 and Table 1.6 Source.
5. **Guidance sampler-time overhead (k9 vs all):** `+3 % vs +26 %` (`exp_21` redirect, batch 10), `+4 % vs +52 %` (`exp_19` grid median), `0.92–0.95× vs 1.15–1.19×` (`exp_24` LIBERO-10), `~6 % one step / 27 % steps 0–4` (`IN_FLIGHT_2026-12-03.md`, A100), `+17 % vs +173 %` (`exp_19` CPU, batch 1). All listed separately in Section 5.4.
6. **LIBERO-PRO `swap` suite identity:** Neither `exp_19` nor `exp_21` names which of the three `_swap` suites (`libero_10_swap`, `goal_swap`, `object_swap`) the guidance grid used. Noted in Section 2.5 and Table 5.6 bullets.
