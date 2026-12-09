# Verification Report: `tab_pi0.md` (π0 on LIBERO-10)

- **Target file:** `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/results-tabs-2026-12-09/tab_pi0.md`
- **Date:** 2026-12-09
- **Scope:** Full scratch re-verification of every table, prose/bullet number, quote, and citation against original sources only (local markdown only; Claude Docs MCP skipped per brief).
- **Original sources checked:**
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_7_pi0_libero_2026-11-07.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_8_structured_noise_2026-11-08.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_9_lowfreq_abase_2026-11-08.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_10_seeds_transport_libero_2026-11-09.md`
  - `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_16_multitask_windows_2026-11-30.md`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_final.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_seeds_curves.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_zero_noise.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_noise_pattern.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_dist.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/pi0_adaptive_k.json`
  - `/n/home12/mgjacob/CS2243Project-charles/report/index.html`

## Summary Counts

| Category | Count |
|---|---:|
| Verified numbers (exact match to original sources) | 440 |
| Derived numbers (arithmetic rechecked: means, gains, ranges) | 51 |
| Fixed (numerical mismatches) | 0 |
| Removed (unsourced numbers/claims) | 0 |
| Citations added / sharpened | 10 |

## Section-by-Section Verification Audit

- **Model card (lines 5–17):** All 16 protocol/architecture numbers and all per-task base success values verified against `exp_7` Setup, Progress Log 2026-11-07 15:47 / 19:00, Progress Log 2026-11-08 00:04 / 01:00 / 01:50 / ~12:00, `exp_9` Setup, and `exp_10` Results.
- **Headline results (lines 19–33):** All numbers verified against Tables 1.1–4.1 and `exp_16` Results ("π0 windows"). Derived layout gain range `2.0-10.6 pp` rechecked: task 4 `93.3 − 82.7 = 10.6`, task 6 `98.7 − 96.7 = 2.0`, task 8 `98.7 − 88.7 = 10.0`.
- **Tables 1.1, 2.1, 3.1 (3-seed DSRL):** All `exp_10` note finals and AUCs verified against `exp_10` Results LIBERO table. All 27 step-0 values, 27 ~50k values, and 9 per-seed L3 means (`92.7 / 93.1 / 89.8`, `97.1 / 97.8 / 98.0`, `96.9 / 94.2 / 94.0`) recomputed directly from `pi0_seeds_curves.json` last 3 evals per seed — exact. All 9 gains vs base (`76 / 78 / 66 %`) exact.
- **Tables 1.2, 2.2, 3.2 (noise layout & x_T control):** All 18 finals, 18 SEs, and 12 start values verified against `pi0_final.json` (tasks 4, 6, 8) and cross-checked against `exp_9` Results and `exp_7` Progress Log 2026-11-08 09:05.
- **Tables 1.3, 2.3, 3.3 (base success):** All rows verified against `exp_7` Phase 0, seed-1 rerun, zero-noise plain row, noise-pattern iid k0 row, and `exp_9` eval_at_start / Fable 10.6k smoke note.
- **Tables 1.4, 2.4, 3.4 (zero-noise w=0):** All 30 success values verified against `exp_7` Progress Log 2026-11-08 00:04 / 01:00 / 01:50 and `pi0_zero_noise.json`. All 30 derived gains exact. Action distance `0.089 → 0.026` on task 8 verified (`exp_7` line 51).
- **Tables 1.5, 2.5, 3.5 (noise pattern):** All 48 cells verified against `exp_7` Progress Log 2026-11-08 ~12:00 and `pi0_noise_pattern.json` (including the 2 task-8 k8 untrained-agent cells `19 %` and `48 %` from JSON).
- **Diagnostic bullets (lines 116–118, 197–199, 281–283):** All 15 starting-point values verified (`exp_7` Phase 0 table 2). All 30 `pi0_dist.json` first → last distances verified. All 30 `pi0_adaptive_k.json` last-column fractions verified. Task 8 det eval histogram `115, 187, 169, 63, 77, 70, 29, 46, 37, 6` (sum = `799`) verified (`exp_9` line 131; `index.html` line 304).
- **Table 4.1 (10-task base roster) & Section 4.2–4.3:** All 77 cells in Table 4.1 verified against `exp_7` Results tables. Sanity check task 0 (`86 / 94 / 94 / 96 / 80 %`) verified (`exp_7` lines 73, 129). Section 4.2 windows (`5.5-6.2`, null `5.6-6.2`, λ1 `1.2-2.4` vs π0.5 `0.02-0.06`) verified (`exp_16` lines 73, 126–127). Section 4.3 compute numbers verified (`exp_7`, `exp_9`, `exp_10`).
- **Did not hold (lines 331–342):** All 53 numbers and quotes verified against `pi0_final.json`, `pi0_seeds_curves.json`, `exp_7`, `exp_8`, `exp_9`, and `index.html`.

## Fixes and Citation Sharpening Applied

1. **Table 1.2 Source line (`tab_pi0.md` line 64):**
   - Old: `Source: Charles report \`pi0_final.json\`, ... cross-check exp_9 "Results" table ...`
   - New: Named full paths/filenames `CS2243Project-charles/report/assets/data/pi0_final.json`, `exp_9_lowfreq_abase_2026-11-08.md` "Results", and `exp_8_structured_noise_2026-11-08.md` Setup / Progress Log 2026-11-08 14:45.
2. **Did not hold bullets 1–8 and 10 (`tab_pi0.md` lines 333–342, 9 citations sharpened):**
   - Old: Vague source tags (`Source: exp_7, exp_8, pi0_final.json`, `Source: exp_7, exp_9`, `Source: exp_7 log`, etc.).
   - New: Added exact filenames (`exp_7_pi0_libero_2026-11-07.md`, `exp_8_structured_noise_2026-11-08.md`, `exp_9_lowfreq_abase_2026-11-08.md`), sections (`Goal`, `Setup`, `Results`, `Analysis`), Progress Log timestamps (`2026-11-07 19:00`, `2026-11-07 21:15`, `2026-11-07 ~21:50`, `2026-11-08 09:05`, `2026-11-08 10:25`, `2026-11-08 14:45`, `2026-11-08 17:10`, `2026-11-08 17:50`, `2026-11-08 19:30`), and JSON filters (`pi0_final.json`, task/round).

## Source Disagreements (Kept Both with Sources)

1. **Task 8 plain π0 base:** `65.5 ± 3.4 %` in `exp_7` zero-noise job (200 eps; `pi0_zero_noise.json`, `pi0_seeds_curves.json`, `index.html`) vs `66 %` in `exp_7` Phase 0 (50 eps) and `exp_10` Results table vs `67.5 %` in `exp_7` seed-1 rerun (200 eps) vs `61 %` in `exp_7` noise-pattern iid k0 (100 eps). All retained separately in Table 3.3.
2. **10-task full-noise mean:** `exp_7` Results Phase 0 table 1 prose gives `0.866` (`86.6 %`); Phase 0 table 2 mean row gives `0.87` (`87 %`). Both noted in Table 4.1 and Section 5.
3. **3-seed finals rounding:** `exp_10` Results table gives 2-digit rounded finals (`93/93/90`, `97/98/98`, `97/94/94 %`); `pi0_seeds_curves.json` exact 3-seed L3 means are `92.7/93.1/89.8`, `97.1/97.8/98.0`, `96.9/94.2/94.0 %`. Both columns kept side by side in Tables 1.1, 2.1, 3.1.
4. **Charles report caption "Seeds c" (`index.html` line 318):** Claims "On task 8 every method briefly collapses at the first eval (50k steps)", whereas `pi0_seeds_curves.json` shows only some seeds collapse (`k0 2/62/72 %`, `k3 0/2/56 %`, `adaptive 66/92/2 %`). Flagged in Table 3.1 note and Did not hold.
