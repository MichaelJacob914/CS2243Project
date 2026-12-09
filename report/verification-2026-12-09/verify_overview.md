# Verification report: Overview and findings (`overview_snapshot.md`)

Date: 2026-12-09  
Target snapshot (unchanged): `report/verification-2026-12-09/overview_snapshot.md` (node `c3545403-6281`, rev 32)  
Scope: Verified every table, headline number, and prose/bullet claim against ORIGINAL sources only (`exp_0..exp_29_*.md`, `STEERING-RESULTS-2026-12-06.md`, `figures/exp*/`, `cfg/adsrl/avoid_m1.yaml`, `CS2243Project-charles/report/assets/data/*.json`, `CS2243Project-charles/report/index.html`).

---

## Summary counts

- **Verified (exact or unit-converted from original source):** 134
- **Derived (verified arithmetic from original source values):** 44
- **Mismatches / Fixes needed:** 9
- **Removed / Unsourced (NOT FOUND):** 1
- **Citations to add / sharpen:** 24 (the snapshot has almost no section-level or JSON-key citations on tables or prose)

---

## Fixes needed (MISMATCH)

1. **Avoid DSRL rollout cost unit error (4× error in ratio) — Section 6, line 212**
   - **Old:** `one DSRL run uses 8k–15k chunks. So select costs **5–10× one DSRL run in rollouts**`
   - **New:** `one DSRL run uses 8k–15k env steps (2k–3.75k chunks at chunk size 4). So select's 77k-chunk critic (~309k env steps) costs **~20–39× one DSRL run in rollouts**`
   - **Source:** `exp_25_dsrl_vs_select_2026-12-06.md` §Setup line 51 (`15k env steps each`) and §Results line 113 (`8k env steps`); `cfg/adsrl/avoid_m1.yaml` line 30 (`act_steps: 4`) and line 75 (`buffer_size ... transitions (chunks); >= total_timesteps / act_steps`); `exp_27_base_critic_2026-12-07.md` §Runs lines 48–49 (m1 73,828, m2 80,805, m3 77,470 chunks; mean 77,368 chunks).

2. **Robomimic transport "last step" regret is k16, not k19 — Section 4, line 167**
   - **Old:** `| robomimic transport | k8 of 20 | 9.0 | **2.1** | 6.8 |` (under column `Regret: always the last step (pp)`)
   - **New:** Either clarify column/cell as `6.8 (k16; k19 not run at N=32, 19.8 over N=2–16)` or report `19.8 (k19, N=2–16)`.
   - **Source:** `figures/exp28/summary.txt` lines 139–146 (`exp_28_robomimic_value_2026-12-07.md` §exp28e). At N = 2, 4, 8, 16, 32, best gains are `+0.195, +0.260, +0.235, +0.260, +0.185` (sum `1.135`). `k16` gains are `+0.110, +0.160, +0.175, +0.180, +0.170` (sum `0.795`), giving `(1.135 - 0.795)/5 = 6.8 pp`. `k19` was NOT run at N = 32; over N = 2–16 its gains are `+0.030, +0.050, +0.040, +0.040` (sum `0.160`) vs bests sum `0.950`, giving `(0.950 - 0.160)/4 = 19.75 pp` (`19.8 pp`).

3. **`can` RL range "92–98 % for every k 0–6" / "at every k" overstates k5–k7 — General findings line 68, Section 6 lines 219 & 227, What not to present line 261**
   - **Old:**
     - Line 219: `| can | 42 / 39.5 | **92–98** for every k 0–6, adaptive and random k | 86.5 (k2, N = 8) |`
     - Line 227: `| **can** | **92–98 %** at every k (base 42 %) | ...`
     - Line 261: `every method ends at 92–99 % under RL`
   - **New:**
     - Line 219: `**92–96** L3 (**93–97.5** last eval) for k0–k3/k4, adaptive (93.4) and random k (92.4); k5–k7 drop to 87.7 / 84.0 / 77.3 L3`
     - Line 227: `**92–96 %** L3 for k0–k3, adaptive, random k (k4–k7: 90–77 %; base 42.1 %)`
     - Line 261: `every early/mid step, adaptive, and random k end at 92–99 % under RL (only late steps k5–k7 on can and k7 on square drop lower; π0 LIBERO-10 task 4 adaptive is 90 %)`
   - **Source:** `CS2243Project-charles/report/assets/data/can_results.json` lines 10–133 (L3: k0 93.2%, k1 95.7%, k2 95.2%, k3 92.0%, k4 90.2%, k5 87.7%, k6 84.0%, k7 77.3%, adaptive 93.4%, uniform_k 92.4%); `fig2_sweep.json` lines 6–83 (last eval: k0–k7 94.0, 97.5, 94.5, 96.0, 93.0, 89.0, 84.0, 79.5%); `exp_3_wave1_square_transport_2026-11-04.md` line 53 (square L3 k0–k7: 94.8, 96.5, 94.5, 95.8, 96.0, 95.3, 92.5, 81.2%); `exp_10_seeds_transport_libero_2026-11-09.md` line 114 (π0 task 4 adaptive 90%).

4. **Transport k3 per-seed values falsely marked "not reported" — Section 2, line 97**
   - **Old:** `| Fixed step | k3 | 89.6 | not reported | +6.4 |`
   - **New:** `| Fixed step | k3 | 89.6 | 91 / 90 / 88 | +6.4 |`
   - **Source:** `exp_10_seeds_transport_libero_2026-11-09.md` §Results line 100 (`0.896 ± 0.007 | 0.91 / 0.90 / 0.88`); `CS2243Project-charles/report/assets/data/transport_seeds_final.json` lines 61–110 (`0.9083 / 0.8967 / 0.8833`, mean `0.8961`).

5. **π0.5 LIBERO-10 guidance row mislabelled "(3 init sets)" — Section 3, line 133**
   - **Old:** `| π0.5 LIBERO-10 only (3 init sets) | k8 / k9 | **+31** / +30 | +28 | Tie |`
   - **New:** `| π0.5 LIBERO-10 (inits 0–9) | k8 / k9 | **+31** / +30 | +28 | Tie on inits 0–9; on held-out inits 10–19 / 20–29, k9 +33 / +38 vs all +24 / +23 (3-set mean k9 +33.7 vs all +25.0) |`
   - **Source:** `exp_24_iterated_select_2026-12-06.md` lines 586–590 (inits 0–9: k9 +.30, k8 +.31, all +.28), lines 704–708 & 747–748 (inits 0–9 / 10–19 / 20–29: k9 +.30 / +.33 / +.38 vs all +.28 / +.24 / +.23); `STEERING-RESULTS-2026-12-06.md` §1 line 21 and §7 line 155.

6. **Transport authority ratio "13 %" vs exact "14 %" (13.6 %) — General findings line 52, Section 1 lines 74 & 79**
   - **Old:** `13–27 %` (lines 52, 74) and `**13 %**` (line 79)
   - **New:** `14–27 %` (exact: `13.6–27.1 %`) and `**14 %**` (`13.6 %`)
   - **Source:** `CS2243Project-charles/report/assets/data/fig3a_authority.json` lines 153 & 305: transport k0 `action_std = 0.083212`, k19 `action_std = 0.011328`; ratio = `0.0113277 / 0.0832120 = 13.61 %`, which rounds to `14 %` (the snapshot divided the rounded 3-decimal values `0.011 / 0.083 = 13.25 %`).

7. **Transport uniform-random k mean & delta rounding — Section 2, line 100**
   - **Old:** `| Uniform random k | varies | 84 | 80 / 90 / 83 | +0.8 |`
   - **New:** `| Uniform random k | varies | 84.4 (exp_10: 84) | 80.5 / 90.0 / 82.8 | +1.3 (+0.8 from rounded 84) |`
   - **Source:** `exp_10_seeds_transport_libero_2026-11-09.md` §Results line 102 (`0.84 | 0.80 / 0.90 / 0.83`); `CS2243Project-charles/report/assets/data/transport_seeds_final.json` lines 267, 284, 301, 344 (seeds `0.805, 0.900, 0.8283`, mean `0.8444`; `84.44 - 83.17 = +1.28 pp`). Also note k5 exact JSON mean is `91.06 %` (rounds to `91.1 %`; `exp_10` §Results prints `0.910`).

8. **Avoid base success range scope — Models and tasks table, line 34**
   - **Old:** `**.185–.500** per cell (policy × target gap)`
   - **New:** `**.185–.500** on the 6 main cells (0–.05 on low-support cells)`
   - **Source:** `exp_24_iterated_select_2026-12-06.md` lines 227–241 (12-cell regime table: 6 main cells .185–.500; 6 low-support cells 0–.05).

9. **Square guidance row precision — Section 3, line 139**
   - **Old:** `| **square** (hand-written energy) | none | no gain | −12 to −31 | Energy misaligned: guidance hurts |`
   - **New:** `| **square** (hand-written energy) | none | hurts / no gain | −12 / −31 (all-steps at two targets) | Energy misaligned: guidance hurts |`
   - **Source:** `exp_23_robomimic_select_2026-12-05.md` §Results line 60 (`exp20 gradient also hurts (all -.12 / -.31)`).

---

## Removals / Unsourced claims (NOT FOUND)

1. **`about 6 GPU-hours on can` — Section 7, line 255**
   - **Old:** `Claim 2 needs DSRL at k0 with a scaled-down starting noise (temperature-matched), about 6 GPU-hours on can.`
   - **Action:** Remove `about 6 GPU-hours on can` (not present in `exp_29_renoise_control_2026-12-08.md` §Conclusion line 92, which only states `that still needs the temperature-matched DSRL control`; if a compute estimate is wanted, derive explicitly from `fig5_summary.json` where 1M steps of can k0 = 1.77 GPU-h/seed, so 3 seeds ≈ 5.3 GPU-h).

---

## Required citations to add when rewriting the Overview

Every table and standalone prose number in the Overview currently lacks exact original-source citations. Add:
- **Models & tasks table:** `cfg/adsrl/avoid_m1.yaml`, `exp_21_redirect_select_2026-12-03.md` §Wave 3, `exp_23_robomimic_select_2026-12-05.md` §Results, `exp_24_iterated_select_2026-12-06.md` 12-cell table, `exp_28_robomimic_value_2026-12-07.md` §Results, `exp_29_renoise_control_2026-12-08.md` §Final, `CS2243Project-charles/report/assets/data/fig_base_success.json`, `exp_12_pi05_libero_2026-11-09.md` §Step 1 & §Results.
- **Section 1 table & bullets:** `CS2243Project-charles/report/assets/data/fig3a_authority.json`; `exp_14_critical_windows_2026-11-10.md` §Results (Rules 1–2) & §Analysis; `exp_24_iterated_select_2026-12-06.md` §pi0.5 commitment curve & §Flip-rate probe results.
- **Section 2 tables & bullets:** `exp_10_seeds_transport_libero_2026-11-09.md` §Results, `transport_seeds_final.json`, `fig2_sweep.json`, `transport_6M.json`, `can_results.json`, `exp_3_wave1_square_transport_2026-11-04.md` log 2026-11-05; `exp_17_libero_pro_2026-12-01.md` log 2026-12-03; `exp_25_dsrl_vs_select_2026-12-06.md` §Results; `exp_12_pi05_libero_2026-11-09.md` §Step 1 & §Results, `pi05_final.json`.
- **Section 3 table & prose:** `STEERING-RESULTS-2026-12-06.md` §1 & §3b; `exp_21_redirect_select_2026-12-03.md` §Results & §Wave 3; `exp_24_iterated_select_2026-12-06.md` §Held-out, §pi0.5 redirect on libero_10, §π0.5 libero_10 replicate, §Paper figures (`cost_gain.png`); `exp_23_robomimic_select_2026-12-05.md` §Results.
- **Section 4 tables:** `exp_27_base_critic_2026-12-07.md` §Results, `figures/exp27/summary.txt`; `exp_28_robomimic_value_2026-12-07.md` §exp28d & §exp28e, `figures/exp28/summary.txt`.
- **Section 5 bullets & table:** `CS2243Project-charles/report/assets/data/exp13_headroom.json`, `fig5_summary.json`, `exp_10_seeds_transport_libero_2026-11-09.md` §Results; `exp_24_iterated_select_2026-12-06.md` §Two-probe step rule, §Prospective probe-rule test, §Seed-1 replicate; `exp_27_base_critic_2026-12-07.md` §exp27b result, `figures/exp27/probe_rule_n16.txt`.
- **Section 6 tables & bullets:** `exp_25_dsrl_vs_select_2026-12-06.md` §Results, `figures/exp27/probe_rule_n16.txt`, `figures/exp27/summary.txt`, `exp_27_base_critic_2026-12-07.md` §Runs, `cfg/adsrl/avoid_m1.yaml`; `can_results.json`, `fig2_sweep.json`, `exp_3` log 2026-11-05, `exp_10` §Results, `exp_28` §Results/§exp28c/§exp28d, `exp_29` §Final.
- **Section 7 table & bullets:** `exp_29_renoise_control_2026-12-08.md` §Predictions, §Interim result, §Final, §Conclusion; `figures/exp29/summary.txt`; `CS2243Project-charles/report/assets/data/norl_per_k.json`.
- **What not to present:** `exp_7_pi0_libero_2026-11-07.md` §Results (Phase 0 table); `CS2243Project-charles/report/index.html` lines 135, 151–163, 290, 292–293; `fig7_ablations.json`.
