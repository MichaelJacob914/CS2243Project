# Verification report: Did not hold (`tab_did_not_hold.md`)

Date: 2026-12-09  
Target file (updated in place): `report/results-tabs-2026-12-09/tab_did_not_hold.md`  
Scope: Verified every bullet, number, quoted reason, and source citation against ORIGINAL sources only (`exp_1..exp_29_*.md`, `STEERING-RESULTS-2026-12-06.md`, `figures/exp*/`, `CS2243Project-charles/report/assets/data/*.json`, `CS2243Project-charles/report/index.html`, `CS2243Project-charles/report/windows/index.html`). Removed all non-evidence citations to `part A–E` inventories and sibling `tab_*` files.

---

## Summary counts

- **Verified (exact numbers/quotes from original sources):** 218
- **Derived (verified arithmetic from original sources):** 14
- **Fixed (factual, quote, or status mismatches):** 9
- **Removed (unsourced claims):** 0 (no unsourced numbers found; all inventory/tab references removed and replaced with original sources)
- **Citations added / sharpened (replaced `part A–E` / `from tab_*` with exact original files & sections):** 112

---

## Every fix applied to `tab_did_not_hold.md`

1. **Square status-box "adaptive (0.96, three seeds) and random k (0.96)" falsely marked "Unverifiable" — line 69–70**
   - **Old:** `No L3 JSON for square exists; the stored last evals are 97-98 %. Unverifiable. Source: part E §E.11.`
   - **New:** Explained that while no L3 JSON exists for square, the status box matches `exp_3_wave1_square_transport_2026-11-04.md` §Progress Log (2026-11-05 16:45) L3 means (adaptive `.937/.955/.975` -> 95.6 %; uniform `.948/.960/.958` -> 95.5 %), whereas `fig5_summary.json` stores single last evals (97–98 %).
   - **Source:** `exp_3_wave1_square_transport_2026-11-04.md` line 53; `CS2243Project-charles/report/index.html` line 155; `CS2243Project-charles/report/assets/data/fig5_summary.json`.

2. **Avoid aligned push-cal regret `.146` vs `.149` falsely marked "unresolved" — lines 246–247 & 470**
   - **Old:** `Aligned push-cal regret .146 (STEERING text) vs .149 (table), unresolved.` (also listed in `## Still unresolved`).
   - **New:** Moved to `## Source disagreements resolved`: `.146` is mean regret over all 400 episodes (`aligned_estimator.py`, `exp_24` line 477), whereas `.149` is mean regret over held-out episodes 50–399 (`probe_rule.py`, `exp_24` line 504 & `STEERING-RESULTS-2026-12-06.md` §2 table).
   - **Source:** `exp_24_iterated_select_2026-12-06.md` lines 477 & 504.

3. **td20 interim bullet mislabelled "(input-matched, interim)" — line 156**
   - **Old:** `"k8 > k0 in 3 of 4 finished seed pairs" (input-matched, interim). Final is 2 of 3 matched seeds.`
   - **New:** `"k8 > k0 in 3 of 4 finished seed pairs" (interim). Superseded at 2M by "k8 > state-only k0 in 5 of 5 seeds; k8 > input-matched k0 in 2 of 3 matched seeds".`
   - **Source:** `exp_17_libero_pro_2026-12-01.md` lines 119 & 144–145 (input-matched only ever had 3 seeds, s2–s4).

4. **Misquote on `exp_1` k4 `all` arm — line 17**
   - **Old:** `the all arm is "old behaviour, shown to be worse".`
   - **New:** `all is "old behaviour" and halves 200k success (0.27 -> 0.55).`
   - **Source:** `exp_1_regression_base_eval_2026-11-03.md` lines 19 & 105.

5. **Misquote on `td20` continuation — line 165**
   - **Old:** `"td20 continuation cannot run until restored"`
   - **New:** `"td20 needs the zoo file first"`
   - **Source:** `exp_21_redirect_select_2026-12-03.md` line 184.

6. **Wrong source note cited for Avoid m2 k0 collapse quote — line 205**
   - **Old:** `Source: exp25 (part D §2.1).`
   - **New:** `Source: exp_26_value_energy_2026-12-07.md §Result 2026-12-07 09:10 (citing exp_25).`
   - **Source:** `exp_26_value_energy_2026-12-07.md` line 216 (verbatim quote appears in `exp_26`, not `exp_25`).

7. **Wrong source note cited for π0.5 multi-task adaptive preemption — line 372–373**
   - **Old:** `exp_15 multi-task adaptive arm preempted on requeue ... Source: exp_12, exp_15, exp_17, exp_19, exp_21`
   - **New:** `exp_16: exp_15 multi-task adaptive arm preempted on requeue (resubmitted on kempner).` Cited `exp_16_multitask_windows_2026-11-30.md` §Progress Log (lines 64–66).

8. **Non-verbatim quote `"largely held"` for π0 LIBERO-10 — line 435**
   - **Old:** `"largely held"`
   - **New:** `held: all three methods reach 0.90–0.98 with AUCs within 0.03, exp_10 §Analysis`
   - **Source:** `exp_10_seeds_transport_libero_2026-11-09.md` lines 11 & 123.

9. **Intro & section headings referencing inventories (`parts A-E`, `from tab_*`) — lines 3, 452, and all bullets**
   - **Old:** Referenced `the five inventories (parts A-E)`, `(part A §1.1)` … `(part E §E.11)`, and `(from tab_can)` … `(from tab_pi05)`; heading `## Inventory disagreements resolved for this tab`.
   - **New:** Replaced every single inventory/tab citation across all 112 bullets with exact original-source file names and sections/JSON keys; renamed heading to `## Source disagreements resolved`.

---

## Could not decide / remaining open items

- The 12 items under `## Still unresolved` in `tab_did_not_hold.md` represent genuine ambiguities or unstated protocols in the original notes themselves (e.g., `exp_15` §6 square base 40%, `exp_17` DP `transport_mh` seed-1 k0 51% vs 46%, `exp_23` can single-step +.14 vs raw `exp20` CSV, `app_stability.json` duplicate `seed1` label). They are preserved accurately with their exact original-source citations.
