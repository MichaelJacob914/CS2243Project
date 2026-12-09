# Verification Report: `tab_transport.md` (2026-12-09)

- **Target file**: `/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/results-tabs-2026-12-09/tab_transport.md`
- **Scope**: Local markdown file only (Claude Docs MCP not available in this session). Every number, quote, and citation checked exclusively against original sources (Charles's JSONs in `/n/home12/mgjacob/CS2243Project-charles/report/assets/data/`, `report/index.html`, `report/windows/index.html`, `report/README.md`, `cfg/adsrl/transport.yaml`, `exp_1..exp_14_*.md`, and Michael's `exp_15..exp_29_*.md`, `STEERING-RESULTS-2026-12-06.md`, `figures/exp28/summary.txt`, `figures/exp29/summary.txt`). No inventory files were used as evidence.

## Summary Counts

| Category | Count |
|---|---:|
| **Verified** (individual numerical values / table cells confirmed verbatim or via fraction -> % conversion in original sources) | 824 |
| **Derived** (simple arithmetic from verified source numbers, rechecked and confirmed exact) | 43 |
| **Fixed** (mismatches or inaccurate numerical claims corrected to original sources) | 6 |
| **Removed** (unsourced claims, unsourced quotes, or inventory citations removed) | 3 |
| **Citations added / sharpened** (missing citations added or vague/inventory citations replaced with exact files, sections, and JSON keys) | 23 |

---

## Every Fix Applied (Old -> New)

1. **Headline results, line 32 (maximum critic selection gain)**
   - **Old**: `the critic's choice adds up to +18.0 pp (Table 4.1).`
   - **New**: `the critic's choice adds up to +19.5 pp (at k0, N = 4; +18.0 pp at k8, N = 16) (Table 4.1).`
   - **Source**: `figures/exp29/summary.txt`, lines 28 and 31 (`k0` sel N4 = `+0.195±0.044`, `k8` sel N16 = `+0.180±0.047`); `exp_29_renoise_control_2026-12-08.md`, line 74.

2. **Headline results, line 34 (attractor select SE at peak)**
   - **Old**: `attractor select at most +10.5 pp (se ~3.8), no k structure (Tables 2.1, 3.1).`
   - **New**: `attractor select at most +10.5 pp (se 3.8-4.0), no k structure (Tables 2.1, 3.1).`
   - **Source**: `figures/exp28/summary.txt`, line 133 (`k16` gains `+0.105` have SE `0.038` at N2, `0.039` at N8, `0.040` at N16).

3. **Table 4.1 prose, line 278 (`k8` at N = 32 misstated as +13.0 to +18.0 pp)**
   - **Old**: `k0's selection gain falls from +19.5 (N 4) to -2.0 pp (N 32); k8 / k16 keep +13.0 to +18.0 at N 16-32.`
   - **New**: `k0's selection gain falls from +19.5 (N 4) to -2.0 pp (N 32); at N = 16 k8 / k16 are +18.0 / +14.0 pp, and at N = 32 k11 / k16 keep +10.0 / +13.0 pp (k8 +6.5 pp).`
   - **Source**: `figures/exp29/summary.txt`, lines 31–34 (`k8` N16 = `+0.180`, N32 = `+0.065`; `k11` N32 = `+0.100`; `k16` N16 = `+0.140`, N32 = `+0.130`).

4. **Table 5.1b, line 321 (`bound_c = 1.0`, `k = 3` rounding mismatch)**
   - **Old**: `| 1.0 | 0.053 | 0.049 | ...`
   - **New**: `| 1.0 | 0.053 | 0.048 | ...`
   - **Source**: `CS2243Project-charles/report/assets/data/bound_sweep.json`, line 747 (`task="transport"`, `k=3`, `bound_c=1.0`, `action_std=0.04847695305943489`, rounds to `0.048`).

5. **Table 5.1b, line 323 (`bound_c = 2.0`, `k = 19` rounding mismatch)**
   - **Old**: `| 2.0 | ... | 0.065 | 0.017 | k17 |`
   - **New**: `| 2.0 | ... | 0.065 | 0.016 | k17 |`
   - **Source**: `CS2243Project-charles/report/assets/data/bound_sweep.json`, line 1363 (`task="transport"`, `k=19`, `bound_c=2.0`, `action_std=0.01645755022764206`, rounds to `0.016`).

6. **Did not hold, Bullet 6, lines 473–475 (6.6M L3 falsely marked "cannot be checked", 2-seed k0 caveat omitted, inventory cited)**
   - **Old**: `"At 6.6M adaptive k (fix) was at 0.83, level with DSRL (0.82)" (exp10 Analysis / HTML Seeds e): cannot be checked; no JSON stores L3 at 6.6M. The seed-mean single eval at 6.584M is 86.8 % (adaptive), 85.3 % (k0). Source: Charles report inventory E.9.`
   - **New**: `"At 6.6M adaptive k (fix) was at 0.83, level with DSRL (0.82)" (exp_10_seeds_transport_libero_2026-11-09.md, section 'Results'; CS2243Project-charles/report/index.html, caption Seeds e): confirmed from transport_seeds_curves.json (mean of each seed's last 3 evals at <= 6.584M = 83.1 % for adaptive, 82.2 % for k0; superseded by the 9M final in Table 1.1). For reference, the single-eval mean at 6.584M is 86.8 % for adaptive (3 seeds) and 85.3 % for k0 (seeds 2-3 only; seed 1 was evaluated at 6.512M at 79.5 %). Source: transport_seeds_curves.json, exp_10_seeds_transport_libero_2026-11-09.md, CS2243Project-charles/report/index.html.`
   - **Source**: `CS2243Project-charles/report/assets/data/transport_seeds_curves.json` (lines 1524–1526, 1600–1602, 1676–1678, 1721, 1770, 1819 for `k0`; lines 1904–1906, 1978–1980, 2052–2054, 2093, 2129 for `adaptive`); `exp_10_seeds_transport_libero_2026-11-09.md`, line 106 (section 'Results', not Analysis); `CS2243Project-charles/report/index.html`, line 320 (`Seeds e`).

---

## Every Removal Applied (Old -> New)

1. **Table 2.1 prose, lines 157–158 (unverified raw-file row count on scratch)**
   - **Old**: `The output files hold 15,800 episode rows = 79 conditions x 200 episodes (derived), so the sweep finished.`
   - **New**: Removed the unverified raw-file row-count assertion; retained the verified planned condition count in Table 2.1's protocol line (`79 conditions = 26 settings x 3 targets + 1 base, derived from exp_20 section 'Sweep'`), noting that completed summary numbers are quoted in `exp_23_robomimic_select_2026-12-05.md`, section 'Results (2026-12-06)'.
   - **Reason**: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/transport/` was not accessible/verified in this environment, and no original `.md` note states `15,800 episode rows`.

2. **Did not hold, Bullet 13, lines 488–489 (and Table 2.1 line 146): unsourced `"will not start"` quote**
   - **Old**: `never ran (65938635 FAILED at start, calib.json not yet written; afterok replicates "will not start").` (and line 146: `(the seed-1 replicate never started)`)
   - **New**: `job 65938635 FAILED at start (calib.json not yet written); resubmitted as 65938985 (afterok:65936377), but no seed-1 replicate results are recorded in exp_20 or exp_23.` (and line 146: `(no seed-1 replicate results recorded)`)
   - **Reason**: `exp_20_robomimic_guidance_2026-12-03.md` (lines 62–64, 70–71) records that `65938635` failed at start for missing `calib.json` and was resubmitted as `65938985 (afterok:65936377)`; the quote `"will not start"` does not appear in `exp_20`, `exp_23`, or `STEERING-RESULTS-2026-12-06.md`.

3. **Inventory references removed (Tables 1.2, 1.3, and Did not hold Bullet 6)**
   - **Old**: `k14-k19 derived in the inventory from app_perk_curves.json` (line 67); `L3 derived in the inventory, matching the HTML` (line 89); `Source: Charles report inventory E.9.` (lines 474–475).
   - **New**: Replaced with direct original-source derivations and citations (`app_perk_curves.json`, `exp13_equal_strength.json`, `exp_13_kick_headroom_dip_2026-11-10.md`, `transport_seeds_curves.json`, `exp_10_seeds_transport_libero_2026-11-09.md`, `CS2243Project-charles/report/index.html`).

---

## Citations Added or Sharpened (23)

1. Model card, line 16: Added exact sources for exp23 base (`exp_23_robomimic_select_2026-12-05.md`, section 'Results (2026-12-06)'), exp28 agreement (`figures/exp28/summary.txt`; `exp_29_renoise_control_2026-12-08.md`, section 'Predictions'), and exp29 agreement (`figures/exp29/summary.txt`), and clarified which base each agreement compares against.
2. Model card, line 17: Added `exp_28_robomimic_value_2026-12-07.md`, section 'exp28b / exp28c'.
3. Table 1.1 header: Added `transport_seeds_curves.json` and sharpened `exp10 note` to `exp_10_seeds_transport_libero_2026-11-09.md`, section 'Results'.
4. Table 1.1 bullet 2: Added `train_curves.json` (`task="transport"`, `metric="success_rate"`, `env_steps=8995232`).
5. Table 1.1 bullet 3: Added `fig2_sweep.json` (`task="transport"`, `steps_to_80pct_best`) and sharpened `exp17` to `exp_17_libero_pro_2026-12-01.md`, section '2026-12-02 evening'.
6. Table 1.1 bullet 4: Sharpened `exp17` to `exp_17_libero_pro_2026-12-01.md`, section '2026-12-02 evening', plus `cfg/adsrl/transport.yaml`.
7. Table 1.2 header: Added `fig3bc_distance.json` (seed 1) for Distance to base action; sharpened `exp14 Finding 3` to `exp_14_critical_windows_2026-11-10.md`, section 'Results'; specified `transport_6M.json` (`panel_b`).
8. Table 1.2 notes: Added `train_curves.json` (`env_steps=5987232`), `fig2_sweep.json` (`steps_to_80pct_best`), and `CS2243Project-charles/report/index.html` (`MAIN_FIGS` `fig2_sweep`).
9. Table 1.3 header: Sharpened to `exp13_equal_strength.json` (panels `3`, `5`, `8`, `adaptive`), `exp_13_kick_headroom_dip_2026-11-10.md` (Progress Log 2026-11-14 06:19 and 2026-11-20 12:30), and `CS2243Project-charles/report/index.html` (`X13 c`).
10. Table 1.4 bullet: Added `app_k_entropy.json` (`task="transport"`, `metric="pi_k_entropy"`, `adaptivedetach_rho0.5_s{1,2,3}`).
11. Table 1.5 header: Sharpened to `exp13_dip.json` (panels `0`, `3`) and `exp_13_kick_headroom_dip_2026-11-10.md` (Progress Log 2026-11-11 09:40).
12. Table 2.1 header and bullets: Sharpened to `exp_20_robomimic_guidance_2026-12-03.md` (sections 'Gate' and 'Sweep'), `exp_23_robomimic_select_2026-12-05.md` (section 'Results (2026-12-06)'), and `STEERING-RESULTS-2026-12-06.md` (section 5).
13. Table 3.1 header: Sharpened to `exp_23_robomimic_select_2026-12-05.md` (sections 'Design', 'Jobs', 'Results (2026-12-06)', 'td20 select') and `figures/exp28/summary.txt` (transport `attractor` table).
14. Table 3.2 header: Sharpened to `exp_28_robomimic_value_2026-12-07.md` (sections 'exp28b / exp28c', 'Results', 'exp28d results', 'exp28e transport N = 32 result') and `figures/exp28/summary.txt` (transport `critic b0` table).
15. Table 3.4 header: Sharpened to `exp_13_kick_headroom_dip_2026-11-10.md` (section 'Results -> Phase 0B seed replicate').
16. Table 3.5 header: Sharpened to `exp_14_critical_windows_2026-11-10.md` (section 'Results', Stage 4) and `CS2243Project-charles/report/windows/index.html` (Finding 4).
17. Table 4.1 header: Sharpened to `exp_29_renoise_control_2026-12-08.md` (section 'Final: transport') and `figures/exp29/summary.txt` (transport table).
18. Table 4.2 header: Sharpened to `norl_per_k.json` (`task="transport"`) and `exp_2_wave0_can_2026-11-03.md` (section 'No-RL per-k reference').
19. Table 4.3 header and prose: Added `train_curves.json` (`group="Residual SAC, β=0.3"`, `env_steps=2995232`) and `exp_5_transport_6M_2026-11-05.md` (section 'Setup').
20. Tables 5.2–5.8 headers: Sharpened all seven diagnostic tables to exact filenames and sections (`exp_13_kick_headroom_dip_2026-11-10.md` Phase 0A / Phase 0B; `exp_14_critical_windows_2026-11-10.md` section 'Results' / 'Analysis'; `exp_15_window_rule_2026-11-24.md` sections 'Rule' and 'Results' 1–3; `exp_17_libero_pro_2026-12-01.md` section 'Re-plan'; `exp_1_regression_base_eval_2026-11-03.md` section 'Results -> Task B').
21. Base-eval variation bullets: Added `transport_seeds_curves.json`, `transport_6M.json`, `exp_3_wave1_square_transport_2026-11-04.md` (Progress Log 2026-11-04 12:15 and 2026-11-05 16:45), `app_perk_curves.json`, and `CS2243Project-charles/report/index.html` (Status finding 1).
22. Compute bullets: Added `exp_5_transport_6M_2026-11-05.md` (Progress Log 2026-11-06 01:05 and 12:30), `exp_28_robomimic_value_2026-12-07.md`, and `exp_29_renoise_control_2026-12-08.md` (section 'Runs').
23. Did not hold Bullets 6 and 13: Replaced inventory / vague citations with exact original sources.

---

## Minor Source Disagreements & Unresolved Notes

1. **Table 1.1 `k5` L3 mean (`91.1 %` vs `0.910`)**: `transport_seeds_final.json` (`means`) gives `0.9105555...` (`91.1 %`), while `exp_10_seeds_transport_libero_2026-11-09.md` (section 'Results', line 101) prints `0.910 ± 0.005`. Both are already noted in Table 1.1's footnote.
2. **Table 1.3 adaptive equal-strength last 3 evals (`90.0, 90.5, 93.0` vs `0.905/0.90/0.93`)**: `exp13_equal_strength.json` (panel `adaptive`, `equal`, lines 1352–1354 and 1392–1394) and `CS2243Project-charles/report/index.html` (caption `X13 c`, line 312) give `0.90, 0.905, 0.93` at `6.528M / 6.784M / 7.040M`, whereas `exp_13_kick_headroom_dip_2026-11-10.md` (Progress Log 2026-11-20 12:30, line 48) writes `0.905/0.90/0.93 at 6.53–7.04M` (`0.905` was at `6.272M`). Table 1.3 follows the JSON and HTML (`90.0, 90.5, 93.0`).
3. **Table 5.4 undecided value share (319 vs 330 states)**: `exp_14_critical_windows_2026-11-10.md` (section 'Results', line 323) gives the 319-state values to 3 decimals (`0.955 / 0.906 / 0.859 / 0.781 / 0.690 / 0.567 / 0.445 / 0.044`), which Table 5.4 uses; `CS2243Project-charles/report/windows/index.html` (Finding 3, line 202) prints 2-decimal rounded values (`0.95 / 0.90 / 0.85 / 0.78 / 0.69 / 0.57 / 0.44 / 0.04`).
4. **Raw CSV verification for `exp20` transport**: `/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/transport/` was not accessible in this session's sandbox, so the raw-file episode row count (`15,800`) could not be independently checked and was removed from `tab_transport.md`.
