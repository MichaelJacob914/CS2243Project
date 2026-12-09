# When should we steer? Combined results

2026-12-09 · @Michael Jacob

We compare **three ways to steer a frozen diffusion or flow policy at one denoising step k: RL on the injected noise (DSRL), gradient guidance, and best-of-N selection**, each under several steering signals (task reward, OmniGuide attraction and repulsion energies, learned critics), on five tasks and four base policy families. **Main result: in every family, the useful step is set by how far the steering signal can be trusted, and one fixed step per policy suffices.** Exploitable signals push the best step later in denoising; well-aligned signals allow earlier steps. Section 7 measures one confound, re-noising alone.

**This tab is the summary.** Every result, organized by base model and task (one sub-tab each, never mixed), is in **Results by model and task**; costs are in **Compute and cost**; superseded, invalidated, and failed results are in **Did not hold**.

All figures and videos named below are in `report/presentation-assets-2026-12-09/` (zip: `report/presentation-assets-2026-12-09.zip`), with one subfolder per section.

---

## Notation

| Term | Meaning |
|---|---|
| **K** | Number of denoising steps of the base policy: 8 for can, square, and Avoid; 20 for transport; 10 flow steps for π0.5 |
| **k** | The step where we steer, counted from the noisiest. **k0** = initial noise (the only step standard DSRL steers); **k = K−1** = last step; "intermediate" = anything in between |
| **N** | Number of candidate action chunks drawn per decision in best-of-N |
| **Success** | % of evaluation episodes that succeed |
| **Gain** | Steered success − base success, in percentage points (**pp**) |
| **Action spread (authority)** | Starting from the same robot state, inject 64 different random noises at step `k` and finish denoising: the standard deviation of the resulting final actions. Plain English: *how much changing the noise at step `k` can still move the robot's final action* |
| **Regret** | Success (pp) lost against the best step at the same N; **lower is better** |
| **Cell** (Avoid) | One base policy (`m1`, `m2`, `m3`) paired with one target gap (gap 5–8) |
| **Energy** | The steering signal for guidance and best-of-N (lower = better): a OmniGuide **attractor** (distance to the target), a **collision-aware** attractor (adds an obstacle penalty), or a **learned critic** (−predicted success) |
| **DSRL** | RL family: a small noise policy trained with the task reward outputs the noise injected at step k |
| **Guidance** | Gradient family: at step k, push the sample down the energy's gradient (strength λ, matched across steps) |
| **Best-of-N (select)** | Selection family: draw N candidates re-noised at step k, execute the lowest-energy one. No policy training |
| **Re-noise only** | Control: execute one re-noised candidate at step k with no energy or critic |

---

## Models and tasks

Every base policy is **frozen**; steering never changes its weights. All robomimic and Avoid policies are DPPO's released pretrained diffusion policies (MLP, low-dimensional state input, no images). **π0.5** is the only vision-language-action (VLA) model.

*Sources: `cfg/adsrl/avoid_m1.yaml`, `exp_21_redirect_select_2026-12-03.md` §Wave 3, `exp_23_robomimic_select_2026-12-05.md` §Results, `exp_24_iterated_select_2026-12-06.md` 12-cell table, `exp_28_robomimic_value_2026-12-07.md` §Results, `exp_29_renoise_control_2026-12-08.md` §Final, `CS2243Project-charles/report/assets/data/fig_base_success.json`, `exp_12_pi05_libero_2026-11-09.md` §Step 1 & §Results.*

| Task | What the robot must do | Success means | Base policy (frozen) | Obs / action dim, chunk | Steps K | Base success | Run by |
|---|---|---|---|---|---|---|---|
| **Avoid** (D3IL), 3 policies **m1 / m2 / m3** | Planar arm moves through rows of obstacles to a finish line; many routes are possible | Passes a chosen **target gap** (5–8) in the third row | DPPO diffusion MLP `avoid_d56 / d57 / d58` (each prefers different routes) | 4 / 2, chunk 4 | 8 | **.185–.500** on the 6 main cells (0–.05 on low-support cells) | Michael |
| **can** (robomimic) | One arm picks up a can and places it in the correct bin | Task done within 300 steps | DPPO diffusion MLP `can_pre_diffusion_mlp_ta4_td20` | 23 / 7, chunk 4 | 8 | **.395** (Charles's eval .421) | both |
| **square** (robomimic) | One arm picks up a square nut and fits it on a peg | Task done within 400 steps | DPPO diffusion MLP `square_pre_diffusion_mlp_ta4_td100` | 23 / 7, chunk 4 | 8 (DDIM) | **.465** (Charles .505) | both |
| **transport** (robomimic, two arms) | Two arms hand a hammer from one bin to the other | Task done within 800 steps | DPPO diffusion MLP `transport_pre_diffusion_mlp_ta8_td100` (width 2048) | 59 / 14, chunk 8 | 20 | **.145–.155** (Charles .195) | both |
| **LIBERO** (`libero_10` / `object` / `spatial`; LIBERO-PRO) | Language-instructed manipulation in simulated kitchens and tabletops | Instructed task done (guidance redirect runs: lifting a non-instructed target object) | **π0.5** (Physical Intelligence, openpi), vision-language-action model, flow matching | Images + language / 7, action chunks | 10 flow steps | 20–74 % on Charles's 4 tasks (DSRL lifts them to 92–99 %) | both |

Charles also ran DSRL on **π0** (see the **π0 on LIBERO** sub-tab). Michael's and Charles's base numbers differ because evaluation seeds and episode counts differ; every gain in this doc is measured against the base of the same run.

---

## Three ways to steer

All three act at **one denoising step k** of the frozen policy. They differ in what signal they need and what they cost.

| Family | What it does at step k | Signal it needs | Training | Extra cost per decision | Signals we tried | Tasks |
|---|---|---|---|---|---|---|
| **1. RL on the noise (DSRL)** | A small trained policy chooses the noise injected at step k | Task **reward** | Yes: RL with environment rollouts | One small network call | Task reward | Avoid, can, square, transport, π0.5 LIBERO |
| **2. Guidance (gradient)** | Nudges the sample down the gradient of an energy | A **differentiable** energy | None | One gradient (≈ +2 network evaluations) | OmniGuide attraction; distance to a target object (π0.5) | Avoid, can, square, transport, π0.5 LIBERO-10 |
| **3. Best-of-N (select)** | Draws N candidates re-noised at step k, executes the lowest-energy one | Any **scoring** energy (no gradient) | None for the policy; a critic is fit once offline | N network evaluations | Attractor; collision-aware attractor; critic of the frozen policy (4,000 base episodes); DSRL's own critic | Avoid, can, square, transport |

---

## General findings across the three families

1. **Control over the action falls with k, in every family.** At the last step an injection moves the action only **14–27 %** as much as at k0 (exact: 13.6–27.1 %; Charles, 3 tasks, `fig3a_authority.json`); transport's discrete action choices are half decided by step **5–6 of 20** (`exp_14`). *(Section 1.)*
2. **The best step depends on how far the steering signal can be trusted — and RL benefits from intermediate k are inconsistent across models and tasks.**
   - **RL:** Intermediate steps sometimes help on final performance or stability (transport **k5 91.0 %** vs **k0 83.2 %**, 3 seeds; Avoid collapses in **10 / 12** runs at k0 vs **0 / 12** at k4), but gains are inconsistent across tasks/models, LIBERO saturates, and the transport headline has an unresolved `x_T` input confound (`exp_17`). *(Section 2.)*
   - **Guidance:** When the energy aligns with the target, **one late step** is best (Avoid k7, π0.5 k9); when misaligned or poorly specified, guidance gives null results (transport ±10 pp) or actively hurts (square −12 / −31 pp). *(Section 3.)*
   - **Best-of-N:** With an exploitable energy the best step moves **later as N grows**; with an aligned energy it moves back to **k0–k1**. *(Section 4.)*
3. **Support decides between selecting and pushing.** Best-of-N can only pick what the policy already produces: cells where the target has base support **< .06** gain **≤ +.04** (`exp_24`). Guidance can push where selection cannot (π0.5 non-instructed objects: 0 of 1,200 redirects for select vs +48 pp for k9 guidance; rare Avoid gaps). *(Sections 3–4.)*
4. **One fixed step per policy is enough.** Adaptive k ties the best fixed k (transport **90.8 %** vs **91.0 %**, at ~2× GPU-hours; `transport_seeds_final.json`, `fig5_summary.json`); per-state choice of k has no headroom (**87.8 %** vs **87.3 %**, p = 0.83; `exp13_headroom.json`); two cheap probes pick the step with **1.0–3.6 pp** regret (`exp_24`, `exp_27`). *(Section 5.)*
5. **More steering is not better at matched compute.** Guiding every step is no better than one late step (π0.5 **+48** one step vs **+38** every step; Avoid m1 gap 7 **+83** vs **+51**); iterated selection never beats one-step selection. *(Sections 3–4.)*
6. **The families trade training for signal quality.** On the same robomimic checkpoints RL reaches **92–96 %** L3 on can (k0–k3), **92.5–96.5 %** L3 on square (k0–k6), and **91.0 %** on transport (k5); best-of-N with a learned critic reaches **86.5 / 87.0 / 41.5 %**; guidance with a OmniGuide attraction energy gives **+14 pp** on can, null on transport, and hurts square. RL needs reward and training; selection needs a trustworthy scorer; guidance is cheapest (**+3 %** sampler time on π0.5) but only helps where its energy is aligned. *(Section 6.)*
7. **Caveat: part of the best-of-N gain is re-noising, not selection.** On can, re-noising alone gives **+25.5 pp** of the best **+47.0 pp**; on square (**+5.0** of **+40.5 pp**) and transport (**+11.0** of **+27.0 pp**) most of the gain is the critic's choice (`exp_29`). *(Section 7.)*

---

## 1. Control over the action falls with k

**Result: at the last step, injecting fresh noise changes the final robot action only 14–27 % (exact: 13.6–27.1 %) as much as at k0, on every task, with no training involved.**

*What "action spread" means:* freeze the robot state and denoising trajectory up to step `k`, inject 64 different random Gaussian noises at step `k`, finish denoising, and measure the standard deviation of the 64 resulting robot actions (averaged over action dimensions and 500 states). A smaller number means the base policy has already locked in the action and the steering knob has less leverage.

*Source: `CS2243Project-charles/report/assets/data/fig3a_authority.json` (500 dataset states × 64 Gaussian noises per state; DPPO diffusion MLPs).*

| Task (DPPO diffusion MLP) | K | Action spread at k0 (std) | Action spread at last step (std) | **Last step / k0** |
|---|---|---|---|---|
| can (`can_pre_diffusion_mlp_ta4_td20`) | 8 | 0.131 | 0.036 | **27 %** (27.1 %) |
| square (`square_pre_diffusion_mlp_ta4_td100`) | 8 | 0.078 | 0.013 | **17 %** (16.7 %) |
| transport (`transport_pre_diffusion_mlp_ta8_td100`) | 20 | 0.083 | 0.011 | **14 %** (13.6 %) |

- **Discrete choices are made early** (`exp_14_critical_windows_2026-11-10.md` §Results Rules 1–2 & §Analysis; Charles, transport `td100`, preregistered, no RL): which action cluster and which gripper state is chosen is **half decided by step 5–6 of 20**, in every task phase (no shift across phases, p = 0.66). The critic's value is decided much later, at step 16–17.
- **π0.5 commits almost regardless of the noise** (`exp_24_iterated_select_2026-12-06.md` §pi0.5 commitment curve & §Flip-rate probe results; Michael): a fresh `k0` noise sample changes the first object π0.5 lifts in only **4.5–12.5 %** of episodes (all-k range 2.5–13.0 %, flat in k). On Avoid (`avoid_d56/d57/d58`), the gap choice is still open at early steps.

**Figures** (`1_control/`): `charles_authority_vs_k.png`, `charles_decision_step_by_phase.png`, `michael_commitment.png`.

---

## 2. RL on the noise (DSRL): inconsistent benefits from intermediate steps

**Result: we see inconsistent benefits from intermediate-step RL across models, tasks, and metrics (both final success and training efficiency).** Sometimes an intermediate step helps — on robomimic transport (`td100`), DSRL at k5 reaches **91.0 %** vs **83.2 %** at k0 (+7.8 pp, 3 seeds each), and on D3IL Avoid (`avoid_d56/d57/d58`), k4 avoids the 12k-step collapse seen at k0 — but we cannot reliably isolate a general intermediate-k win across tasks, and the transport headline carries an unresolved input confound.

**Caveat: the k0 and k > 0 actors do not see the same inputs** (`exp_17_libero_pro_2026-12-01.md` log 2026-12-03). Under `steer.xT_inputs=auto`, the k0 noise policy sees only the state, whereas every k > 0 policy also sees the initial noise `x_T`. Input-matched k0 controls (k0 actor also sees `x_T`) split by model:
- On **DPPO-zoo transport (`td20`)**, the step itself matters (input-matched k0 still collapses: 6 % vs k8 19 %, 3 seeds).
- On **Diffusion Policy `transport_mh`**, the extra input explains almost all of the gain (k2 − k0 gap drops from +12 pp state-only to +2 pp input-matched, 3 seeds).
- **No input-matched control exists for the `td100` checkpoint behind the 91.0 % vs 83.2 % headline**, so present it with this caveat.

**Robomimic transport — frozen DPPO diffusion MLP `transport_pre_diffusion_mlp_ta8_td100` (K = 20)**  
*Source: `exp_10_seeds_transport_libero_2026-11-09.md` §Results; `CS2243Project-charles/report/assets/data/transport_seeds_final.json` (Charles; base 19.5 %; 9M env steps; mean of last 3 deterministic evals, 200 eps each).*

| Method | Steering step | Success (%) | Per seed (%) | vs DSRL (pp) |
|---|---|---|---|---|
| DSRL | k0 | 83.2 | 83.2 / 84.2 / 82.2 | — |
| Fixed step | k3 | 89.6 | 90.8 / 89.7 / 88.3 | +6.4 |
| Fixed step | **k5** | **91.0** (JSON: 91.1) | 90.3 / 92.0 / 90.8 | **+7.8** (+7.9) |
| Adaptive k (learned per state) | varies | 90.8 | 91.0 / 90.8 / 90.7 | +7.6 |
| Uniform random k | varies | 84.4 (`exp_10`: 84) | 80.5 / 90.0 / 82.8 | +1.3 (+0.8) |

*Late steps (1 seed each):* transport `k14` 46 %, `k19` 20 % at 6M steps (`fig2_sweep.json`, `transport_6M.json`); `can` (`can_pre_diffusion_mlp_ta4_td20`) drops from 92.0–95.7 % L3 at k0–k3 to 90.2 / 87.7 / 84.0 / 77.3 % L3 at k4–k7 (`can_results.json`); `square` (`square_pre_diffusion_mlp_ta4_td100`) stays 92.5–96.5 % L3 for k0–k6 and drops to 81.2 % L3 at k7 (`exp_3_wave1_square_transport_2026-11-04.md` log 2026-11-05).

**D3IL Avoid — frozen DPPO diffusion MLPs `avoid_d56 / d57 / d58` (K = 8)**  
*Source: `exp_25_dsrl_vs_select_2026-12-06.md` §Results (Michael; 6 cells × 2 seeds = 12 runs per step; 100 stochastic eval episodes; evaluated at 0, 8k, 12k, and 15k env steps).*

| Steering step | Success at 8k env steps, mean of 6 cells (%) | Runs below 20 % at 12k env steps |
|---|---|---|
| k0 | 93.2 | **10 of 12** (collapsed) |
| k2 | 92.0 | 5 of 12 |
| **k4** | 82.3 | **0 of 12** |
| k6 | 43.0 | 0 of 12 |

*How to read:* k0 learns fastest by 8k steps but collapses in 10 of 12 runs at 12k steps (many then partially recover by 15k); k4 learns slower and never collapses; k6 is too weak.

**LIBERO — frozen VLA `π0.5` (`pi05_libero`, K = 10 flow steps)**  
*Source: `exp_12_pi05_libero_2026-11-09.md` §Step 1 & §Results; `CS2243Project-charles/report/assets/data/pi05_final.json` (Charles; 3 seeds, 1M env steps; mean of last 3 deterministic evals, success %).*

| LIBERO task | Untrained π0.5 | k0 (DSRL) | k3 | Adaptive k |
|---|---|---|---|---|
| LIBERO-10 #8 | 74 | 93.6 | 93.1 | 91.8 |
| LIBERO-90 #14 | 26 | 95.1 | 94.9 | 94.2 |
| LIBERO-90 #28 | 50 | 98.4 | 99.1 | 99.3 |
| LIBERO-90 #77 | 20 | 99.1 | 98.7 | 97.1 |

*How to read:* DSRL lifts every task to **92–99 %**, and k0 / k3 / adaptive tie. LIBERO saturates, so this shows RL steering works on π0.5 but cannot separate k.

**Caveat on `charles_k_sweep.png`:** uses single last eval (so transport k8 = 88 % overstates its 82 % last-3 mean) and 1 seed per step on can/square/late-k transport; its bottom row ("steps to 80 % of best") shows how noisy and inconsistent training efficiency is across k.

**Figures** (`2_rl/`):
- `charles_transport_3seeds_final.png` & `charles_transport_9M_curves.png` — DPPO MLP `td100` on transport (3 seeds, 9M steps).
- `charles_k_sweep.png` — DPPO MLPs on can, square, transport (final success & steps-to-80% vs k; illustrates inconsistent efficiency).
- `michael_avoid_dsrl_curves.png` — DPPO MLPs `avoid_d56/d57/d58` on Avoid (DSRL evaluated at 0/8k/12k/15k env steps showing the 12k collapse at k0/k2 vs stability at k4, compared against training-free critic select).
- `charles_pi05_dsrl_final.png` — `π0.5` on 4 LIBERO tasks (3 seeds; saturated tie).

---

## 3. Guidance: one late step works when the energy aligns — and fails or is null when it does not

**Result: when the differentiable energy aligns with the desired behavior, one gradient step at the last denoising step matches or beats guiding every step at a fraction of the cost (Avoid up to +98 vs +59 pp; π0.5 redirect +48 vs +38 pp at +3 % vs +26 % sampler time). When the energy is poorly aligned or insufficient, guidance produces null results (robomimic transport, ±10 pp) or hurts (robomimic square, −12 / −31 pp).**

**Why did we test π0.5 guidance on a non-instructed object (contradicting the language prompt)?** Because π0.5 is strongly committed to its language instruction: fresh noise changes the first lifted object in only 4.5–12.5 % of episodes, so best-of-N selection redirects **0 of 1,200** episodes (gain ≤ +7 pp). Guiding toward a non-instructed object tests **out-of-support steering** — whether a gradient push can move a strongly committed VLA where its own noise never goes. It can (+48 pp at k9), though stronger late guidance naturally overrides the instructed-object lift.

*Source: `STEERING-RESULTS-2026-12-06.md` §1 & §3b; `exp_21_redirect_select_2026-12-03.md` §Results & §Wave 3; `exp_24_iterated_select_2026-12-06.md` §Held-out, §pi0.5 redirect on libero_10, §π0.5 libero_10 replicate, §Paper figures (`cost_gain.png`); `exp_23_robomimic_select_2026-12-05.md` §Results.*

Gain over base (pp) for **one guided step vs guiding every step** (strength matched; Michael; bold = larger of the two):

| Task & base model (energy) | Energy alignment | Best single step | One step | Every step | Reading |
|---|---|---|---|---|---|
| **Avoid** m1, gap 7 (`avoid_d56`, attractor) | Aligned | k7 (last) | **+83** | +51 | One step better |
| **Avoid** m2, gap 8 (`avoid_d57`, attractor) | Aligned | k7 | **+98** | +59 | One step better |
| **Avoid** m3, gap 8 (`avoid_d58`, attractor) | Aligned | k7 | +65 | +63 | Tie |
| **Avoid** m3, gap 5 (`avoid_d58`, attractor) | Aligned | k7 | +61 | +61 | Tie |
| **π0.5 LIBERO**, redirect to non-instructed object (target-object distance) | Aligned to redirect (contradicts prompt) | k9 (last of 10) | **+48** | +38 | One step better (paired +10 ± 4.6 pp); +3 % vs +26 % sampler time. At k0, ≤ +15 at any strength |
| **π0.5 LIBERO-10**, 3 init sets (target-object distance) | Aligned to redirect | k9 | **+33.7** mean (+30 / +33 / +38) | +25.0 mean (+28 / +24 / +23) | Ties on inits 0–9 (+30/+31 vs +28); k9 clearly wins on held-out inits 10–19 & 20–29 |
| **can** (`can_pre_diffusion_mlp_ta4_td20`, OmniGuide) | Weakly aligned | one step | +14 | +16 | Tie (modest gain) |
| **transport** (`transport_pre_diffusion_mlp_ta8_td100`, OmniGuide) | Null | none | within ±10 | within ±10 | **Null result** |
| **square** (`square_pre_diffusion_mlp_ta4_td100`, OmniGuide) | Misaligned | none | hurts / no gain | −12 / −31 | **Negative result:** misaligned energy hurts |

**Cost on Avoid** (`figures/exp24/cost_gain.csv`): one k7 gradient step (≈ 2 extra network evaluations per chunk, total 10 vs base 8) gives +49.5 / +98.0 / +60.5 pp on m1 gap 6 / m2 gap 8 / m3 gap 5; best-of-N with the same attractor at ~3× the compute gives +48.5 / 0 / +18.0 pp. Best-of-N surpasses gradient guidance on Avoid only with a better (collision-aware) energy and ≥ 64 network evaluations (+61 pp at 64, +71 pp at 128).

**Figures** (`3_guidance/`):
- `guidance_one_step_vs_all_steps.png` *(redesigned headline)* — One late gradient step vs every step across all tasks, grouped by aligned vs weakly aligned / null / misaligned energy.
- `guidance_avoid_cost_vs_gain.png` *(redesigned, replaces cluttered `michael_gradient_cost_gain.png`)* — Clean Pareto curves of gain vs network evaluations on D3IL Avoid (no cryptic internal IDs).
- `guidance_pi05_by_step.png` *(redesigned, replaces messy scatter `michael_pi05_libero_tradeoff.png`)* — π0.5 LIBERO-10 redirect gain and instructed-object retention cleanly plotted vs denoising step k (mean ± range over 3 init sets), plus best-of-N = 0 % reference.
- **Videos** (`videos/`): the four `pi05_libero10_*.mp4` clips (no steering / guidance at k0 / guidance at k9, side by side).

---

## 4. Best-of-N (select): an intermediate step holds up as N grows

**Result: always selecting at one fixed intermediate step loses at most 9.1 pp against the best step (median 2.1 pp) across 9 settings. Always selecting at k0 (plain best-of-N) loses up to 48.4 pp; always at the last tested step loses up to 64.5 pp.**

*Sources: `exp_27_base_critic_2026-12-07.md` §Results, `figures/exp27/summary.txt`; `exp_28_robomimic_value_2026-12-07.md` §exp28d & §exp28e, `figures/exp28/summary.txt`.*

**Example** (Avoid m1 gap 5, base 25.8 %, MC critic of frozen policy, 400 eps): gain over base (pp) as N grows. k0 collapses because selection exploits the critic's errors; k3 does not.

| Steering step | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| k0 (best-of-N) | **+58** | **+74** | +70 | +60 | +34 | +3 |
| k3 (intermediate) | +41 | +71 | **+74** | **+74** | **+72** | **+68** |

**All 9 settings.** Regret = success (pp) lost against the best step at each N, averaged over N = 2–64 (transport N = 2–32). **Lower is better; bold = best rule per row.**

| Setting | Middle step used (k of K) | Regret: always k0 (pp) | **Regret: always the middle step (pp)** | Regret: always the last step (pp) |
|---|---|---|---|---|
| Avoid m1 gap 5 | k1 of 8 | 21.0 | **3.0** | 56.4 |
| Avoid m2 gap 5 | k2 of 8 | 23.7 | **2.1** | 64.5 |
| Avoid m3 gap 5 | k1 of 8 | 1.6 | **0.4** | 64.0 |
| Avoid m1 gap 6 | k3 of 8 | 15.7 | **1.7** | 45.2 |
| Avoid m2 gap 7 | k3 of 8 | 13.1 | **4.5** | 33.8 |
| Avoid m3 gap 8 | k6 of 8 | 48.4 | **9.1** | 24.0 |
| robomimic square | k4 of 8 | 13.0 | **1.8** | 21.9 |
| robomimic can | k2 of 8 | 10.8 | **2.3** | 29.1 |
| robomimic transport | k8 of 20 | 9.0 | **2.1** | 6.8 (k16; k19 not run at N=32, 19.8 over N=2–16) |

*Setup:* energy = MC critic of the frozen policy fit on its own rollouts; Avoid 400 episodes per (k, N), robomimic 200. The middle step is the fixed step with lowest regret (hindsight best case); Section 5 shows how to pick it without hindsight. On robomimic part of this gain is re-noising alone (Section 7).

**Figures** (`4_best_of_n/`): `michael_gain_vs_N_three_steps.png`, `michael_regret_three_steps.png`; all steps: `michael_avoid_all_steps.png`, `michael_robomimic_all_steps.png`. **Videos** (`videos/`): `avoid_2_when_to_branch.mp4`, `avoid_3_collision_aware_energy.mp4`, `avoid_4_learned_value_exploited.mp4`.

---

## 5. Choosing the step: one per policy, not per state

**Result: learning k per state buys nothing over the best fixed step, and a cheap two-probe rule picks that step with only 1.0–3.6 pp regret.**

**Learning k per state does not help (Charles, transport `td100`, 3 seeds):**
- Choosing `(k, noise)` per state with the critic over 20 × 32 options: **87.8 %**; best-of-640 at k0: **87.3 %** (600 paired episodes, p = 0.83; `CS2243Project-charles/report/assets/data/exp13_headroom.json`). No headroom.
- Adaptive k ties the best fixed step (90.8 % vs 91.0 % at k5; `transport_seeds_final.json`) but costs **49 GPU-hours per run vs 22–25** (`fig5_summary.json`).
- The decision window does not move across task phases (Section 1, p = 0.66), so there is no phase-dependent step to learn.

**Picking the step per policy (Michael, Avoid).** The two-probe rule runs N = 16 at k0 and at a calibrated later step on 50 episodes, keeps k0 if it is at least as good, and is scored on held-out episodes 50–399. Regret in pp; **lower is better; bold = best rule per row.**  
*Sources: `exp_24_iterated_select_2026-12-06.md` §Two-probe step rule, §Prospective probe-rule test, §Seed-1 replicate; `exp_27_base_critic_2026-12-07.md` §exp27b result, `figures/exp27/probe_rule_n16.txt`.*

| Avoid setting | Always k0 | Always the calibrated step | **Two-probe rule** |
|---|---|---|---|
| Attractor energy, seed 0 | 28.1 | 4.4 | **2.7** |
| Attractor energy, seed 1 | 21.8 | 5.4 | **3.0** |
| Collision-aware energy, seed 0 | 7.7 | 14.9 | **3.6** |
| Collision-aware energy, seed 1 | 8.0 | 14.1 | **3.3** |
| Collision-aware, margin 0.02 (prospective) | 13.0 | 7.7 | **2.0** |
| Critic of the frozen policy (prospective) | 9.7 | 5.1 | **1.0** |

*How to read:* each single rule fails in some setting (k0 under the attractor, the calibrated step under the collision-aware energy); the probe rule is best in every row. "Prospective" = the rule was frozen before those runs existed.

**Figures** (`5_choosing_k/`): `charles_no_headroom.png`, `michael_probe_rule.png`.

---

## 6. Comparing the families on the same tasks

**Result: on Avoid, select with no RL lands within 6 pp of DSRL's best step in every cell (ahead in 3 of 6). On robomimic transport, RL wins by about 50 pp.**

**D3IL Avoid** (success %; **bold = higher of the two methods**):  
*Sources: `exp_25_dsrl_vs_select_2026-12-06.md` §Results; `figures/exp27/probe_rule_n16.txt`; `figures/exp27/summary.txt`.*

| Cell | Base | DSRL, best step at 8k env steps | Select, probe-rule step, N = 16 | Select − DSRL (pp) |
|---|---|---|---|---|
| m1 gap 5 | 25.8 | **100** (k0) | 98 (k5) | −2 |
| m2 gap 5 | 21.2 | 96 (k2) | **98** (k4) | +2 |
| m3 gap 5 | 18.5 | 93 (k2) | **99** (k0) | +6 |
| m1 gap 6 | 35.5 | **100** (k0) | 98 (k5) | −2 |
| m2 gap 7 | 50.0 | **100** (k0) | 96 (k3) | −4 |
| m3 gap 8 | 35.0 | 76 (k2) | **82** (k6) | +6 |

*Protocol:* DSRL = 100 stochastic eval episodes, mean of 2 seeds, step picked in hindsight. Select = 400 episodes, seed 0, step picked by the frozen probe rule (no hindsight).

- **Rollouts** (`exp_25` §Setup/§Results, `cfg/adsrl/avoid_m1.yaml`, `exp_27` §Runs): select's critic is trained on ~77k chunks per policy (4,000 episodes ≈ 309k env steps at chunk size 4), shared across all target gaps; one DSRL run uses **8k–15k env steps** (= **2k–3.75k chunks**). Thus select's critic costs **~20–39× one DSRL run in rollouts**, plus N candidates per decision at test time. Untested: a critic fit on DSRL-sized data. On robomimic, 1,000 episodes keep about 2/3 of the gain (`exp_28`).
- **Stability:** select does not train, so it cannot collapse; DSRL at k0 collapsed in 10 of 12 runs at 12k env steps (Section 2).

**Robomimic** (success %; same base checkpoints, but not paired: different eval seeds and protocols; **bold = higher**):  
*Sources: `can_results.json`, `fig2_sweep.json`, `exp_3` log 2026-11-05, `exp_10` §Results, `transport_seeds_final.json`; `exp_28` §Results/§exp28c/§exp28d, `exp_29` §Final.*

| Task | Base (Charles / Michael) | RL on the noise (Charles, L3) | Select, best cell (Michael) |
|---|---|---|---|
| can | 42.1 / 39.5 | **92.0–95.7** L3 (93.0–97.5 last) for k0–k3, adaptive (93.4), random k (92.4); k4–k7 drop to 90.2–77.3 | 86.5 (k2, N = 8) |
| square | 50.5 / 46.5 | **92.5–96.5** L3 for k0–k6, adaptive, random k (k7 = 81.2) | 87.0 (k4, N = 64) |
| transport | 19.5 / 14.5–15.5 | **91.0** (k5); 83.2 (k0) | 41.5 (k8, N = 16; or k5, N = 4) |

*How to read:* select is training-free and gets most of the way on can and square; it does not replace RL on hard tasks like transport.

**All three families, task by task** (indicative only: each cell is a different run with its own energy, base, and eval seeds; bold = best family on that task):

| Task | 1. RL on the noise (task reward) | 2. Guidance (OmniGuide attraction energy) | 3. Best-of-N (critic of the frozen policy) |
|---|---|---|---|
| **can** | **92.0–95.7 %** L3 for k0–k3, adaptive, random k (k4–k7: 90–77 %; base 42.1 %) | +14 pp one step, +16 every step | 86.5 % (k2, N = 8; base 39.5 %) |
| **square** | **92.5–96.5 %** L3 for k0–k6 (k7: 81.2 %; base 50.5 %) | hurts / no gain; every step −12 / −31 pp | 87.0 % (k4, N = 64; base 46.5 %) |
| **transport** | **91.0 %** (k5; base 19.5 %) | null (within ±10 pp) | 41.5 % (k5, N = 4; base 14.5 %) |
| **Avoid** (6 cells) | 93.2 % at k0 after 8k steps, collapses in 10 / 12 at 12k; k4 stable | **+61 to +98 pp** with one k7 step (4 cells, attractor) | within 6 pp of RL's best step in every cell, ahead in 3 / 6 |
| **π0.5 LIBERO** | **92–99 %** on the instructed task (base 20–74 %) | **+48 pp** redirect to a non-instructed object (one step, k9) | ≤ +7 pp redirect (0 of 1,200 episodes) |

On π0.5, the RL column measures the instructed task and the other two measure redirection, so compare within a column, not across.

**Figures** (`6_comparing_families/`): `michael_avoid_dsrl_vs_select.png`, `michael_rollout_cost.png`. **Video:** `videos/avoid_1_base_policy_modes.mp4` (what a cell is: one policy, several gaps).

---

## 7. The confound: re-noising alone helps

**Result: on can, about half of the best select gain is re-noising alone (+25.5 of +47.0 pp); on square and transport most of the gain is the critic's choice. After removing it, k0's selection gain still shrinks as N grows on all three tasks, while an intermediate step's does not.**

Why it matters: steering at k ≥ 1 rebuilds the step-k input from the denoiser's clean-action estimate plus fresh noise, which makes samples less random. That alone can beat the base policy, with no RL and no selection. Charles's review flagged it (`notes/blind_review_2026-11-08.md`) and his no-RL figure measured it (`norl_per_k.json`: can 42.1 % → 66.5 % at k1 with Gaussian w). `exp_29` repeats it on Michael's exact seeds: **re-noise only** = execute the single re-noised candidate select would draw, without the critic.

**exp29** (`exp_29_renoise_control_2026-12-08.md` §Final; `figures/exp29/summary.txt`; Michael; 200 episodes per condition, paired by episode; gains in pp; **bold = larger part of the best cell's gain, and the large-N value in the last two rows**):

|  | can | square | transport |
|---|---|---|---|
| Base success (%) | 39.5 | 46.5 | 14.5 |
| Re-noise only, best step (%) | 65.0 (k1, k2) | 58.0 (k5) | 25.5 (k5) |
| Best select cell (k, N) | k2, N = 8 | k4, N = 64 | k5, N = 4 |
| Its gain = re-noise part + selection part | +47.0 = **+25.5** + 21.5 | +40.5 = 5.0 + **35.5** | +27.0 = 11.0 + **16.0** |
| Selection part at k0: small N → large N | +40.0 (N = 4) → **+10.0** (N = 64) | +27.5 → **+15.0** | +19.5 (N = 4) → **−2.0** (N = 32) |
| Selection part at the best intermediate step | k3: +24.0 → **+22.5** | k4: +34.0 → **+35.5** | k5: +16.0 → k16: **+13.0** |

*How to read the last two rows:* k0's selection gain falls 12.5–30 pp as N grows; the intermediate step's stays within 3 pp. At small N (2–8) k0 is as good or better, and single-N comparisons (e.g. N = 16) are within ~2 standard errors.

- **Predictions written before launch** (`exp_29` §Predictions & §Final): base reproduces (**pass**); can re-noise ≥ +8 pp (**confirmed**, +25.5); selection ≥ +15 pp at the best cell (**confirmed** on all three); intermediate beats k0 at N = 16 on 2 of 3 tasks (**pass**: square and transport; can fails).
- **Still open** (`exp_29` §Conclusion): the same control for RL (DSRL at k0 with temperature-matched scaled-down starting noise; not yet run).

**Figures** (`7_renoise_confound/`): `charles_no_rl_renoise.png`, `michael_renoise_vs_select.png`. Note: `exp_29_renoise_control_2026-12-08.md`.

---

## What not to present

- **Can, square, and LIBERO as evidence about k:** every early/mid step, adaptive, and random k end at 92–99 % under RL (only late steps k5–k7 on can and k7 on square drop lower; π0 LIBERO-10 task 4 adaptive is 90 %), so they cannot separate methods. Use them only to show that steering works.
- **Broken or unfinished:** residual SAC (mis-initialized, not a weak baseline); FurnitureBench (never compared); π0 with DSRL's tiled noise (drops untrained π0 from 87 % to 15 %, `exp_7` §Results).
- **Stale figures:** Charles's `fig7_ablations` (placeholder), `transport_6M` (replaced by 9M), `fig6_k_usage` (mostly noise). His report header still reads "CAN ONLY · 1 SEED" and its Nov 6 bullets contradict the final numbers (`CS2243Project-charles/report/index.html` lines 135, 151–163); quote the final last-3 means.
- **Seed counts to state:** most of Charles's can, square, and late-k results are 1 seed; the Avoid select cells are 1 seed × 400 episodes (a seed-1 critic replicate exists for the N × k pattern).

---

## Where the files are

- **Figures and videos for this doc:** `steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/` (one subfolder per section, plus `videos/` and `appendix/`; `00_INDEX.md` says what each file shows), and the same as `presentation-assets-2026-12-09.zip`.
- **Missing:** Charles's robomimic rollout videos (base, DSRL, fixed k, adaptive). His repo does not track `report/assets/videos/`; ask him for that folder.
- **Charles's sources:** `CS2243Project` commit `c57e3ea`; notes `exp_0` to `exp_14`; figures `report/assets/figs/`; numbers `report/assets/data/*.json`.
- **Michael's sources:** branch `guidance-and-windows-20261203`; notes `exp_15` to `exp_29` and `STEERING-RESULTS-2026-12-06.md`; HTML version of this doc at `report/combined-2026-12-08/index.html`.
- **Matt:** the D3IL Avoid task and multi-injection sampler (commit `d7dc26e`), used by every Avoid result above.
