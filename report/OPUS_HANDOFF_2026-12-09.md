# Opus Handoff README: Artifact Verification, Framing Prescriptions & Redesigned Figures (2026-12-09)

**Target Claude Docs artifact:** `https://claude.ai/artifact/2AsZq2Ae81uhSwEEgxq6op`  
**Container:** `{"kind": "project", "id": "0979feb7-ed2d-4221-a27d-d5dfe843e75f"}`

This README summarizes all local verification work, numerical fixes, user framing prescriptions, and redesigned figures prepared after the previous session hit its usage limit. Use this file to sync the Claude Docs artifact with the verified local markdown files and updated assets.

---

## 1. Status of All Tabs (What Still Needs Syncing to Claude Docs)

Tabs **already verified and synced** to Claude Docs in the prior session (do NOT re-edit unless cross-referencing):
- `D3IL Avoid (m1, m2, m3)` — node `e1ad1c43-70c9` (`verify_avoid_part1.md`, `verify_avoid_part2.md`)
- `robomimic can` — node `cde5ecb9-629e` (`verify_can.md`)
- `robomimic square` — node `924daf57-fd35` (`verify_square.md`)
- `Other robomimic policies` — node `0ddd560e-f93f` (`verify_other_robomimic.md`)
- `FurnitureBench` — node `390048e1-d1b5` (`verify_furniture.md`)
- `2D point-mass toy` — node `c684a50d-d221` (`verify_toy.md`)
- `Compute and cost` — node `a684f98d-cc75` (`verify_compute.md`)

Tabs **verified locally here and READY TO SYNC** to Claude Docs:
1. **`Overview and findings`** — node `c3545403-6281`
   - **Verified & rewritten source:** `report/results-tabs-2026-12-09/tab_overview.md`
   - **Audit report:** `report/verification-2026-12-09/verify_overview.md`
   - **Action:** Update the Overview tab to match `tab_overview.md` (apply all 9 numerical fixes, 1 removal, 24 source citations, the user's updated framing for Sections 2 and 3, and the new figure names in `3_guidance/`).
2. **`Did not hold`** — node `32facbed-7bf1`
   - **Verified local source:** `report/results-tabs-2026-12-09/tab_did_not_hold.md`
   - **Audit report:** `report/verification-2026-12-09/verify_did_not_hold.md`
   - **Action:** Sync the 9 fixes and 112 original-source citations (replacing all `part A–E` / `from tab_*` citations) into node `32facbed-7bf1`.
3. **`π0 on LIBERO`** — node `69383ca8-c9fb`
   - **Verified local source:** `report/results-tabs-2026-12-09/tab_pi0.md`
   - **Audit report:** `report/verification-2026-12-09/verify_pi0.md`
   - **Action:** 0 numerical errors; apply the 10 sharpened original-source citations listed in `verify_pi0.md`.
4. **`π0.5 on LIBERO and LIBERO-PRO`** — node `6a44aa49-d3ea`
   - **Verified local source:** `report/results-tabs-2026-12-09/tab_pi05.md`
   - **Audit report:** `report/verification-2026-12-09/verify_pi05.md`
   - **Action:** 0 numerical errors; apply the 3 textual/scope fixes (incl. removing the fabricated `exp_19` quote and fixing Table 2.2's source section), 15 sharpened citations, and split the merged `"**Table ...** Source: ..."` lines into separate paragraphs.
5. **`robomimic transport`** — node `3295b372-37ef`
   - **Verified local source:** `report/results-tabs-2026-12-09/tab_transport.md`
   - **Audit report:** `report/verification-2026-12-09/verify_transport.md`
   - **Action:** 824 verified, 43 derived; sync the 6 fixes (incl. headline max critic selection gain `+19.5 pp` at `k0, N=4` vs `+18.0 pp` at `k8, N=16`, Table 4.1 `k8` at `N=32` = `+6.5 pp`, Table 5.1b rounding `0.048` / `0.016`), 3 removals (unverified `15,800` CSV row count, unsourced `"will not start"` quote, inventory citations), and 23 sharpened original-source citations into node `3295b372-37ef`.

---

## 2. Critical Numerical Fixes for `Overview and findings` (Node `c3545403-6281`)

All 9 mismatches + 1 removal from `verify_overview.md` (already applied in `tab_overview.md`):

1. **Avoid DSRL rollout cost 4× unit error (§6):** `8k–15k` is **env steps** (`2k–3.75k` chunks at `act_steps=4`), NOT chunks (`exp_25`, `cfg/adsrl/avoid_m1.yaml`). Therefore select's 77k-chunk critic (~309k env steps) costs **~20–39×** one DSRL run in rollouts, NOT `5–10×`.
2. **Transport "last step" regret is `k16`, not `k19` (§4):** `6.8 pp` is **k16** over `N=2–32` (`figures/exp28/summary.txt`). `k19` was not run at `N=32`; over `N=2–16` its regret is **19.8 pp**.
3. **`can` RL range overstated for `k5–k7` (Findings, §6, What not to present):** `can_results.json` L3 is `92.0–95.7 %` for `k0–k3`, adaptive (`93.4 %`), and random k (`92.4 %`), dropping to `90.2 / 87.7 / 84.0 / 77.3 %` at `k4–k7` (not `92–98 % for every k 0–6`).
4. **Transport `k3` per-seed values (§2):** Replace `not reported` with `90.8 / 89.7 / 88.3` (`transport_seeds_final.json`; `exp_10` rounds to `91 / 90 / 88`).
5. **π0.5 LIBERO-10 guidance row mislabelled "(3 init sets)" (§3):** `+31 / +30 vs +28` is **inits 0–9 only** (`exp_24`). Across all 3 init sets, `k9` clearly beats `all` (**+33.7** mean: `+30 / +33 / +38` vs **+25.0** mean: `+28 / +24 / +23`).
6. **Transport authority ratio (§1 & Findings):** `0.011328 / 0.083212 = 13.61 %` rounds to **14 %** (not `13 %`), so write **14–27 %** (`fig3a_authority.json`).
7. **Transport uniform-random k mean (§2):** JSON mean is **84.4 %** (`80.5 / 90.0 / 82.8`, `+1.3 pp` vs DSRL; `exp_10` rounds to `84 %`, `+0.8 pp`).
8. **Avoid base success scope (Models table):** `.185–.500` is the **6 main cells**; low-support cells are `0–.05` (`exp_24`).
9. **Square guidance row (§3):** Change `no gain | −12 to −31` to `hurts / no gain | −12 / −31` (`exp_23` §Results).
10. **REMOVAL (§7):** Delete unsourced `about 6 GPU-hours on can` (not present in `exp_29_renoise_control_2026-12-08.md`).

---

## 3. User Framing Prescriptions (Must Be Reflected in `Overview and findings`)

Based on Michael's inline review comments and follow-up discussion (preferred paper narrative: **Option B** — full 3-family empirical study, summarized in `report/MEETING_PITCH_OPTION_B_2026-12-09.md`):

0. **Plain-English jargon:** Explicitly define **"action spread" (authority)** in Notation and Section 1 (freeze the state up to step `k`, inject 64 random noises, finish denoising, measure the std of the resulting robot actions = *how much changing the noise at step `k` can still move the final action*). Already written into `tab_overview.md`.
1. **Section 2 (RL on the noise) — Tone & Model Clarity:**
   - **Lead with the honest takeaway:** Intermediate-step RL shows **inconsistent benefits** across models, tasks, and metrics (both final success and training efficiency). Sometimes an intermediate step helps (transport `k5` 91.0 % vs `k0` 83.2 %; Avoid `k4` avoiding the 12k collapse), but we cannot reliably isolate a general intermediate-k win, LIBERO saturates, and the transport `td100` headline has an unresolved `x_T` input confound (`exp_17`).
   - **Name the frozen base model on every table and every figure bullet** (`DPPO MLP td100`, `DPPO MLP avoid_d56/d57/d58`, `π0.5`).
   - **Explain `michael_avoid_dsrl_curves.png` explicitly:** it plots Avoid DSRL at only 4 evaluation checkpoints (`0, 8k, 12k, 15k` env steps), showing the `12k` collapse in 10/12 `k0` runs vs 0/12 `k4` runs against training-free critic select.
2. **Section 3 (Guidance) — Alignment, Null Results, and Why π0.5 Redirect Was Tested:**
   - **Frame around energy alignment + null/negative results:** Late single-step guidance (`k7` on Avoid, `k9` on π0.5) matches or beats every-step guidance *when the energy aligns with the target*, whereas hand-written robomimic energies yield modest gains (`can` +14/+16 pp), **null results** (`transport` ±10 pp), or **negative results** (`square` −12/−31 pp).
   - **Explicitly justify the π0.5 redirect test** (so readers aren't confused why guidance contradicts the language prompt): π0.5's base noise changes the lifted object in only 4.5–12.5 % of episodes, so best-of-N redirects **0 of 1,200** episodes; guiding toward a non-instructed object tests **out-of-support steering** — whether a gradient push can move a strongly committed VLA where its own noise never goes.

---

## 4. Redesigned Figures (Already Generated & Verified on Disk)

The two confusing `3_guidance/` plots (`michael_gradient_cost_gain.png` with cryptic internal IDs like `h5x4@k7:2510`, and `michael_pi05_libero_tradeoff.png` with 25 unconnected scatter dots) have been replaced by three clean, publication-ready figures generated by `scripts/exp28/redesign_rl_guidance_figs.py` from verified original CSVs (`figures/exp24/cost_gain.csv`, `figures/exp24/libero_tradeoff.csv`):

- `report/presentation-assets-2026-12-09/3_guidance/guidance_one_step_vs_all_steps.png` — **New Section 3 headline:** horizontal grouped bar chart of one late step vs every step across ALL tasks, explicitly showing aligned energies vs weakly aligned / null (transport) / misaligned (square) energies.
- `report/presentation-assets-2026-12-09/3_guidance/guidance_avoid_cost_vs_gain.png` — Clean Pareto-only gain vs network evaluations on D3IL Avoid (DPPO MLP m1/m2/m3), plain-English annotations, zero cryptic IDs.
- `report/presentation-assets-2026-12-09/3_guidance/guidance_pi05_by_step.png` — Clean 2-panel curve of π0.5 LIBERO-10 redirect gain and instructed-object lift retention vs denoising step `k` (mean ± min–max over 3 init sets), with the `Best-of-N = 0 %` reference line.

`report/presentation-assets-2026-12-09/00_INDEX.md` and `report/presentation-assets-2026-12-09.zip` have been updated to include these figures and clarify the exact base models for all `2_rl/` figures.

---

## 5. Checklist for Opus Agent

1. Read `report/results-tabs-2026-12-09/tab_overview.md` and update **Overview and findings** (`c3545403-6281`) to match it (preserving existing tab-mention chips).
2. Read `report/verification-2026-12-09/verify_did_not_hold.md` and `tab_did_not_hold.md`, and sync fixes/citations to **Did not hold** (`32facbed-7bf1`).
3. Read `verify_pi0.md` and `verify_pi05.md` and sync the citation/text fixes (plus split merged `"**Table ...** Source:"` lines in `π0.5`) to `69383ca8-c9fb` and `6a44aa49-d3ea`.
4. Check `report/verification-2026-12-09/verify_transport.md` (and `tab_transport.md`) and sync any transport fixes/citations to `3295b372-37ef`.
5. Optionally embed or reference the 3 redesigned `3_guidance/` figures in the Overview's Section 3.
