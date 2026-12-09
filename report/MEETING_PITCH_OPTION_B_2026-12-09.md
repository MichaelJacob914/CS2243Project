# 3:00 PM Coauthor Meeting Pitch — Narrative Option B (2026-12-09)

**Working title:** *When Should We Steer a Frozen Diffusion Policy?*  
**Format:** Workshop paper (4–8 pages) — unified empirical study across all three steering families (**RL on the noise / DSRL**, **gradient guidance**, **Best-of-N selection**).  
**All numbers below are verified against original notes/JSONs** (see `report/verification-2026-12-09/`).

---

## 1. The 30-Second Pitch (Core Thesis)

Steering a frozen diffusion or flow policy at denoising step `k` (from `k = 0` noisiest to `k = K-1` cleanest) turns **one knob**: how much authority goes to the steering signal vs. stays locked in the frozen base policy.

- **There is no universal "best `k`"** — the optimal `k` depends on the **steering family, signal trustworthiness, and policy support**:
  - **Best-of-N (selection):** an **intermediate `k`** acts as a built-in trust region that prevents scorer exploitation as `N` grows (even after removing the re-noising confound).
  - **Guidance (gradients):** **one late step (`k = K-1`)** matches or beats guiding every step at a fraction of the compute *when the energy aligns* — and pushes out-of-support where selection fails — while misaligned energies give null or negative results.
  - **RL on the noise (DSRL):** intermediate-`k` benefits are **inconsistent** across tasks and models (easy tasks saturate; Avoid improves stability; transport's `+7.8 pp` gain has an open `x_T` input confound we should close).
- **One fixed `k` per policy suffices across every family:** per-state adaptive `k` has zero headroom and costs 2× compute, while a 50-episode two-probe rule picks the right fixed `k` with `1.0–3.6 pp` regret.

---

## 2. Three Steering Families at a Glance

| Family | Optimal `k` | Mechanism | Works when | Fails / Confounded when |
|---|---|---|---|---|
| **1. Best-of-N (select)** | **Intermediate `k`** (shifts earlier if scorer is well-aligned) | Trust region against scorer over-optimization as `N` grows | Policy already has support on target (`> 6 %`) + reasonable scorer | Base support `< 6 %` (`π0.5` redirect: `0 / 1,200` episodes); part of gain on `can` is re-noising |
| **2. Guidance (gradient)** | **Last step (`k = K-1`)**, single step | Local nudge preserves trajectory coherence at `~1/8` compute of all-steps | Differentiable energy aligns with target (even out-of-support: `π0.5`, rare Avoid gaps) | Hand-written energy is misaligned (`square` `−12/−31 pp`) or uninformative (`transport` null `±10 pp`) |
| **3. RL on the noise (DSRL)** | **Task- & stability-dependent** (no universal intermediate-`k` win) | Online optimization on true reward; avoids proxy-scorer exploitation | Hard tasks where offline selection falls short (`transport`: `91 %` vs `41.5 %` select) | Easy tasks saturate (`can`/`square`/`π0.5` `92–99 %`); `k0` unstable on Avoid (`10/12` collapse at 12k); `td100` has `x_T` input confound |

---

## 3. Claim-by-Claim Outline (Evidence + Figures to Show)

### Claim 1 — Control over the action decays monotonically with `k`, and discrete choices commit early
- **Verified evidence:**
  - Action spread at `k = K-1` vs. `k0` drops to **27 %** (`can`, `K=8`), **17 %** (`square`, `K=8`), and **14 %** (`transport`, `K=20`, exact `13.6 %`) (`fig3a_authority.json`, 500 states × 64 noises, no training).
  - On `transport`, discrete action clusters and gripper state are **half decided by step 5–6 of 20** with **no shift across task phases** (`p = 0.66`, preregistered, `exp_14`), whereas critic value is decided late (`step 16–17`).
  - On `π0.5`, a fresh `k0` noise changes the first lifted object in only **4.5–12.5 %** of episodes (`exp_24`).
- **Figures to show (`1_control/`):** `charles_authority_vs_k.png`, `charles_decision_step_by_phase.png`, `michael_commitment.png`.

### Claim 2 — Best-of-N: intermediate `k` prevents scorer exploitation as `N` grows (and survives the re-noising confound)
- **Verified evidence:**
  - Across **9 settings** (6 Avoid cells + 3 robomimic tasks, MC critic of frozen policy), always selecting at one fixed intermediate `k` has **median regret 2.1 pp** (max `9.1 pp`) vs. up to **48.4 pp** at `k0` and **64.5 pp** at the last step (`exp_27`, `exp_28`).
  - Example (`Avoid m1 gap 5`, base `25.8 %`): `k0` peaks at `+74 pp` (`N=4`) then collapses to **`+3 pp` (`N=64`)**; `k3` holds **`+68 pp` (`N=64`)**.
  - **Confound check (`exp_29`, 200 paired eps):** Re-noising alone accounts for `+25.5` of `+47.0 pp` on `can`, `+5.0` of `+40.5 pp` on `square`, and `+11.0` of `+27.0 pp` on `transport`. After subtracting it, **`k0`'s pure selection gain still drops 12.5–30 pp** from small to large `N` on all three tasks (`can` `+40→+10`, `square` `+27.5→+15`, `transport` `+19.5→−2`), while the best intermediate `k` stays within `3 pp`.
- **Figures to show (`4_best_of_n/`, `7_renoise_confound/`):** `michael_gain_vs_N_three_steps.png`, `michael_regret_three_steps.png`, `michael_renoise_vs_select.png`.

### Claim 3 — Guidance: one late step (`k = K-1`) suffices when energy aligns, pushes out-of-support where selection fails, and fails/is null when misaligned
- **Verified evidence:**
  - **Aligned energies:** Avoid `k7` gives **+61 to +98 pp** vs. all-steps **+51 to +63 pp** (at `+2` evals/chunk vs. `+16`). On `π0.5` LIBERO redirect (testing out-of-support steering where Best-of-N gets **0 / 1,200** redirects), `k9` gives **+48 pp** vs. all-steps **+38 pp** (`+3 %` vs. `+26 %` sampler time; LIBERO-10 3-set mean **+33.7** vs. **+25.0 pp**).
  - **Weak / null / misaligned hand-written energies:** `can` `+14` (one step) vs. `+16 pp` (all); `transport` **null** (within `±10 pp`); `square` **hurts** (`−12 / −31 pp`).
- **Redesigned figures to show (`3_guidance/`):**
  - `guidance_one_step_vs_all_steps.png` *(new headline: all tasks incl. null & negative)*
  - `guidance_avoid_cost_vs_gain.png` *(clean Pareto-only replacement)*
  - `guidance_pi05_by_step.png` *(clean 2-panel redirect gain + prompt retention vs. `k`)*

### Claim 4 — RL on the noise (DSRL): intermediate-`k` benefits are inconsistent across models and tasks
- **Verified evidence:**
  - **Saturated tasks (cannot separate `k`):** `can` (`92.0–95.7 %` L3 for `k0–k3`), `square` (`92.5–96.5 %` L3 for `k0–k6`), `π0.5` LIBERO (`92–99 %` across 4 tasks × 3 seeds).
  - **Stability on Avoid (`avoid_d56/d57/d58`, 6 cells × 2 seeds):** `k0` learns fastest by 8k env steps (`93.2 %`) but collapses `< 20 %` in **10 / 12 runs at 12k**; `k4` (`82.3 %` at 8k) collapses in **0 / 12 runs** (`exp_25`).
  - **Transport (`td100`, 3 seeds, 9M steps):** `k5` reaches **91.0 %** vs. `k0` **83.2 %** (`+7.8 pp`, non-overlapping seeds, `transport_seeds_final.json`).
  - **Open confound (`exp_17`):** Under `xT_inputs=auto`, `k0` sees state only while `k > 0` also sees `x_T`. Input-matched `k0` controls split: on `td20`, `k8` still beats `k0+x_T` (`19 %` vs `6 %`), but on Diffusion Policy `transport_mh`, `k0+x_T` closes the gap (`+12 → +2 pp`). **No `k0+x_T` control exists yet on `td100`.**
- **Figures to show (`2_rl/`):** `charles_transport_3seeds_final.png`, `michael_avoid_dsrl_curves.png`, `charles_pi05_dsrl_final.png`.

### Claim 5 — One fixed `k` per policy suffices (no per-state headroom; two-probe rule works)
- **Verified evidence:**
  - Per-state `(k, noise)` critic choice on `transport`: **87.8 %** vs. best-of-640 at `k0` **87.3 %** (`600` paired eps, `p = 0.83`, `exp13_headroom.json`).
  - Adaptive `k` ties `k5` (`90.8 %` vs. `91.0 %`) at **~2× GPU-hours** (`49` vs. `22–25`, `fig5_summary.json`).
  - Frozen **two-probe rule** (50 episodes at `k0` and one calibrated step) achieves **1.0–3.6 pp regret** across all 6 Avoid settings, including prospective critic and margin-0.02 tests (`exp_24`, `exp_27`).
- **Figures to show (`5_choosing_k/`):** `charles_no_headroom.png`, `michael_probe_rule.png`.

---

## 4. Decisions to Make at the 3:00 PM Meeting

1. **Approve the 1–2 targeted GPU runs to make Claim 4 airtight:**
   - **Priority 1 (must-do for Option B):** **Input-matched `k0` DSRL on `transport td100`** (3 seeds, `k0` actor sees `x_T`, ~70 GPU-h total). Either outcome makes the paper stronger:
     - If `k0+x_T` stays ~83% → intermediate `k5` is a **confirmed** RL win on hard manipulation.
     - If `k0+x_T` rises to ~90% → clean **myth-busting** result that the `x_T` input, not step `k`, drove the headline gain.
   - **Priority 2 (optional):** Temperature-matched `k0` DSRL control on `can` or `transport` (closes the `exp_29` re-noising confound for RL too).
2. **Agree on cross-family cost framing:** Avoid's offline MC critic uses `~77k` chunks (`~309k` env steps) per policy vs. `8k–15k` env steps for one DSRL run (**~20–39×** one DSRL run), so frame Best-of-N's critic as *amortized across target gaps/tasks* rather than cheaper for a single task.
3. **Agree on what stays out of the main paper:** FurnitureBench (incomplete), π0 tiled-noise bug, residual SAC (mis-initialized), 6M transport snapshots, and `charles_k_sweep.png`'s noisy steps-to-80% panel.
4. **Action item for Charles:** Grab his robomimic rollout videos (`report/assets/videos/`, untracked in git) if we want them for slides/website.
