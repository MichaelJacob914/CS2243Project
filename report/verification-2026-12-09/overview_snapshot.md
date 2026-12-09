<!-- Plain-text snapshot of doc tab 'Overview and findings' (node c3545403-6281), rev 32, taken 2026-12-09 before verification edits. Table header separators omitted. -->

# When should we steer? Combined results

2026-12-09 · 

We compare **three ways to steer a frozen diffusion or flow policy at one denoising step k: RL on the injected noise (DSRL), gradient guidance, and best-of-N selection**, each under several steering signals (task reward, hand-written energies, learned critics), on five tasks and four policies. **Main result: in every family, the useful step is set by how far the steering signal can be trusted, and one fixed step per policy suffices.** Exploitable signals push the best step later in denoising; well-aligned signals allow earlier steps. Section 7 measures one confound, re-noising alone.

**This tab is the summary.** Every result, organized by base model and task (one sub-tab each, never mixed), is in Results by model and task; costs are in Compute and cost; superseded, invalidated and failed results are in Did not hold.

All figures and videos named below are in one folder, `report/presentation-assets-2026-12-09/` (zip: `report/presentation-assets-2026-12-09.zip`), with a subfolder per section.

## Notation

| Term | Meaning |
| **K** | Number of denoising steps of the base policy: 8 for can, square and Avoid; 20 for transport; 10 flow steps for π0.5 |
| **k** | The step where we steer, counted from the noisiest. **k0** = the initial noise (the only step DSRL steers); **k = K−1** = the last step; "intermediate" = anything in between |
| **N** | Number of candidate action chunks drawn per decision in best-of-N |
| **Success** | % of evaluation episodes that succeed |
| **Gain** | Steered success − base success, in percentage points (**pp**) |
| **Regret** | Success (pp) lost against the best step at the same N; **lower is better** |
| **Cell** (Avoid) | One base policy (m1, m2, m3) with one target gap (gap 5–8) |
| **Energy** | The steering signal for guidance and best-of-N (lower = better): a hand-written **attractor** (distance to the target), a **collision-aware** attractor (adds an obstacle penalty), or a **learned critic** (−predicted success) |
| **DSRL** | RL family: a policy trained with the task reward outputs the noise injected at step k |
| **Guidance** | Gradient family: at step k, push the sample down the energy's gradient (strength λ, matched across steps) |
| **Best-of-N (select)** | Selection family: draw N candidates re-noised at step k, execute the lowest-energy one. No training |
| **Re-noise only** | Control: execute one re-noised candidate, no energy |

## Models and tasks

Every base policy is **frozen**; steering never changes its weights. All robomimic and Avoid policies are DPPO's released pretrained diffusion policies (MLP, low-dimensional state input, no images). π0.5 is the only vision-language model.

| Task | What the robot must do | Success means | Base policy (frozen) | Obs / action dim, chunk | Steps K | Base success | Run by |
| **Avoid** (D3IL), 3 policies **m1 / m2 / m3** | Planar arm moves through rows of obstacles to a finish line; many routes are possible | Passes a chosen **target gap** (5–8) in the third row | DPPO diffusion MLP `avoid_d56 / d57 / d58` (each prefers different routes) | 4 / 2, chunk 4 | 8 | **.185–.500** per cell (policy × target gap) | Michael |
| **can** (robomimic) | One arm picks up a can and places it in the correct bin | Task done within 300 steps | DPPO diffusion MLP `can_pre_diffusion_mlp_ta4_td20` | 23 / 7, chunk 4 | 8 | **.395** (Charles's eval .421) | both |
| **square** (robomimic) | One arm picks up a square nut and fits it on a peg | Task done within 400 steps | DPPO diffusion MLP `square_pre_diffusion_mlp_ta4_td100` | 23 / 7, chunk 4 | 8 (DDIM) | **.465** (Charles .505) | both |
| **transport** (robomimic, two arms) | Two arms hand a hammer from one bin to the other | Task done within 800 steps | DPPO diffusion MLP `transport_pre_diffusion_mlp_ta8_td100` (width 2048) | 59 / 14, chunk 8 | 20 | **.145–.155** (Charles .195) | both |
| **LIBERO** (libero_10 / object / spatial; LIBERO-PRO) | Language-instructed manipulation in simulated kitchens and tabletops | Instructed task done (guidance runs: reaching a non-instructed target object) | **π0.5** (Physical Intelligence, openpi), vision-language-action model, flow matching | Images + language / 7, action chunks | 10 flow steps | 20–74 % on Charles's 4 tasks (DSRL lifts them to 92–99 %) | both |
Charles also ran DSRL on **π0** (appendix only). "Ours" and "Charles's" base numbers differ because the evaluation seeds and episode counts differ; every gain in this doc is measured against the base of the same run.

## Three ways to steer

All three act at **one denoising step k** of the frozen policy. They differ in what signal they need and what they cost.

| Family | What it does at step k | Signal it needs | Training | Extra cost per decision | Signals we tried | Tasks |
| **1. RL on the noise (DSRL)** | A small trained policy chooses the noise injected at step k | Task **reward** | Yes: RL with environment rollouts | One small network call | Task reward | Avoid, can, square, transport, π0.5 LIBERO |
| **2. Guidance (gradient)** | Nudges the sample down the gradient of an energy | A **differentiable** energy | None | One gradient (≈ +2 network evaluations) | Hand-written attractor; distance to a target object (π0.5) | Avoid, can, square, transport, π0.5 LIBERO-10 |
| **3. Best-of-N (select)** | Draws N candidates re-noised at step k, executes the lowest-energy one | Any **scoring** energy (no gradient) | None for the policy; a critic is fit once offline | N network evaluations | Attractor; collision-aware attractor; critic of the frozen policy (4,000 base episodes); DSRL's own critic | Avoid, can, square, transport |

## General findings across the three families

- **Control over the action falls with k, in every family.** At the last step an injection moves the action only **13–27 %** as much as at k0 (Charles, 3 tasks); transport's action is half decided by step **5–6 of 20**. (Section 1.)

- **The best step is set by how far the steering signal can be trusted.**

- RL: k0 is unstable (Avoid: collapses in **10 / 12** runs at k0, **0 / 12** at k4); transport **k5 91 %** vs **k0 83 %** (3 seeds; k0's actor sees fewer inputs, see section 2).

- Guidance: **one late step** is best (Avoid k7, π0.5 k9).

- Best-of-N: with an exploitable energy the best step moves **later as N grows**; with an aligned energy it moves back to **k0–k1**. (Sections 2–4.)

- **Support decides between selecting and pushing.** Best-of-N can only pick what the policy already produces: cells where the target has base support **< .06** gain **≤ +.04**. Guidance can redirect where selection cannot (π0.5 non-instructed objects, rare Avoid gaps). (Sections 3–4.)

- **One fixed step per policy is enough.** Adaptive k ties the best fixed k (transport **.908** vs **.910**, at 2× GPU-hours); per-state choice of k has no headroom (**87.8** vs **87.3 %**); two cheap probes pick the step with **1.0–3.6 pp** regret. (Section 5.)

- **More steering is not better at matched compute.** Guiding every step is no better than one step (π0.5 **+.48** one step vs **+.38** every step; Avoid m1 **+.83** vs **+.51**); iterated selection never beats one-step selection. (Sections 3–4.)

- **The families trade training for signal quality.** On the same robomimic checkpoints RL reaches **92–98 %** (can, square) and **91 %** (transport), best-of-N with a learned critic **86.5 / 87 / 41.5 %**, guidance with a hand-written energy **+.14** on can and hurts square. RL needs reward and training; selection needs a trustworthy scorer; guidance is cheapest (**+3 %** sampler time on π0.5) but only helps where its energy is aligned. (Section 6.)

- **Caveat: part of the best-of-N gain is re-noising, not selection.** On can, re-noising alone gives **+.255** of the best **+.470**; on square (**+.050** of **+.405**) and transport (**+.110** of **+.270**) most of the gain is the critic's choice. (Section 7.)

## 1. Control over the action falls with k

**Result: at the last step, injected noise spreads the action only 13–27 % as much as at k0, on every task, with no training involved.**

| Task (Charles, 500 states × 64 noises) | K | Action spread at k0 (std) | Action spread at last step (std) | **Last step / k0** |
| can | 8 | 0.131 | 0.036 | **27 %** |
| square | 8 | 0.078 | 0.013 | **17 %** |
| transport | 20 | 0.083 | 0.011 | **13 %** |

- **Discrete choices are made early (Charles, exp14, transport, preregistered, no RL):** which action cluster and which gripper state is chosen is **half decided by step 5–6 of 20**, in every task phase (no shift across phases, p = 0.66). The critic's value is decided much later, at step 16–17.

- **π0.5 commits almost regardless of the noise (Michael):** a fresh noise sample changes the first object π0.5 lifts in only **4.5–12.5 %** of episodes. On Avoid, the gap choice is still open at early steps.

**Figures** (`1_control/`): `charles_authority_vs_k.png`, `charles_decision_step_by_phase.png`, `michael_commitment.png`.

## 2. RL on the noise: an intermediate step beats k0

**Result: on robomimic transport, DSRL at k5 reaches 91.0 % vs 83.2 % at k0 (+7.8 pp; 3 seeds each, seed ranges do not overlap).** Very late steps are too weak, and on Avoid the early steps are unstable.

**Caveat: the k0 and k > 0 actors do not see the same inputs.** In these runs the k0 noise policy sees only the state; every k > 0 policy also sees the initial noise x_T. Input-matched k0 controls (k0 actor also sees x_T; exp_17) split: on the DPPO-zoo transport checkpoint td20 the step itself matters (input-matched k0 still collapses: 6 % vs k8 19 %), but on the Diffusion Policy transport_mh the input carries the gain (k2 − k0 gap +12 pp state-only → +2 pp input-matched). **No input-matched control exists for the td100 checkpoint behind the 91 % vs 83 % headline**, so present it with this caveat.

**Robomimic transport** (Charles; base 19.5 %; 9M env steps; mean of the last 3 deterministic evals):

| Method | Steering step | Success (%) | Per seed (%) | vs DSRL (pp) |
| DSRL | k0 | 83.2 | 83 / 84 / 82 | — |
| Fixed step | k3 | 89.6 | not reported | +6.4 |
| Fixed step | **k5** | **91.0** | 90 / 92 / 91 | **+7.8** |
| Adaptive k (learned per state) | varies | 90.8 | 91 / 91 / 91 | +7.6 |
| Uniform random k | varies | 84 | 80 / 90 / 83 | +0.8 |
Late steps (Charles, 1 seed each): transport **k14 46 %, k19 20 %** at 6M steps; can and square k7 about 77–81 %.

**D3IL Avoid** (Michael; DSRL at step k; 6 cells × 2 seeds = 12 runs per step; 100 stochastic eval episodes):

| Steering step | Success at 8k env steps, mean of 6 cells (%) | Runs below 20 % at 12k env steps |
| k0 | 93.2 | **10 of 12** (collapsed) |
| k2 | 92.0 | 5 of 12 |
| **k4** | 82.3 | **0 of 12** |
| k6 | 43.0 | 0 of 12 |
How to read: k0 learns fastest but collapses; k4 is slower but never collapses; k6 is too weak. Same shape as transport.

**Caveat:** Charles's k-sweep figure uses the single last eval, so its transport k8 point (88 %) overstates the last-3 mean (82 %).

**DSRL on π0.5** (Charles; 3 seeds, 1M env steps; success %):

| LIBERO task | Untrained | k0 (DSRL) | k3 | Adaptive k |
| LIBERO-10 #8 | 74 | 93.6 | 93.1 | 91.8 |
| LIBERO-90 #14 | 26 | 95.1 | 94.9 | 94.2 |
| LIBERO-90 #28 | 50 | 98.4 | 99.1 | 99.3 |
| LIBERO-90 #77 | 20 | 99.1 | 98.7 | 97.1 |
How to read: DSRL lifts every task to **92–99 %**, and the three steps tie. LIBERO saturates, so this shows that steering works but says nothing about which k.

**Figures** (`2_rl/`): `charles_transport_3seeds_final.png`, `charles_transport_9M_curves.png`, `charles_k_sweep.png`, `michael_avoid_dsrl_curves.png`, `charles_pi05_dsrl_final.png`.

## 3. Guidance: one late gradient step is enough

**Result: one gradient step at the last denoising step matches or beats guiding at every step, at a fraction of the cost (π0.5 +48 vs +38 pp; Avoid up to +98 vs +59 pp). Guidance only helps where its energy points the right way: it does nothing on transport and hurts square.**

Gain over base (pp) for one guided step vs guiding every step, strength matched (Michael; bold = the larger of the two):

| Task (energy) | Best single step | One step | Every step | Reading |
| **π0.5 LIBERO**, redirect to a non-instructed object (distance to the target object) | k9 (last of 10 flow steps) | **+48** | +38 | One step better (paired +10 ± 4.6 pp); +3 % sampler time vs +26 %. At k0, ≤ +15 at any strength |
| π0.5 LIBERO-10 only (3 init sets) | k8 / k9 | **+31** / +30 | +28 | Tie |
| **Avoid** m1, gap 7 (attractor) | k7 (last) | **+83** | +51 | One step better |
| Avoid m2, gap 8 (attractor) | k7 | **+98** | +59 | One step better |
| Avoid m3, gap 8 (attractor) | k7 | +65 | +63 | Tie |
| Avoid m3, gap 5 (attractor) | k7 | +61 | +61 | Tie |
| **can** (hand-written energy) | one step | +14 | +16 | Tie |
| **square** (hand-written energy) | none | no gain | −12 to −31 | Energy misaligned: guidance hurts |
| **transport** (hand-written energy) | none | within ±10 | within ±10 | No effect |
**Cost.** On Avoid, one k7 step (≈ 2 extra network evaluations) gives +49 / +98 / +61 pp (m1 gap 6 / m2 gap 8 / m3 gap 5); best-of-N with the same attractor at 3× that cost gives +49 / 0 / +18. Best-of-N closes the gap only with a better energy: with the collision-aware energy it keeps rising to +61 at 64 and +71 at 128 evaluations.

**Why guidance, not selection, on π0.5.** A fresh noise sample changes the first object π0.5 lifts in only 4.5–12.5 % of episodes (section 1), so best-of-N has nothing to choose between: it redirects **0 of 1,200** episodes (gain ≤ +7 pp at any step and N). A gradient step can push the action where the policy's own noise never goes.

**Figures** (`3_guidance/`): `michael_gradient_cost_gain.png` (gain vs network evaluations), `michael_pi05_libero_tradeoff.png` (redirect vs keeping the instructed object, by step and strength). **Videos** (`videos/`): the four `pi05_libero10_*.mp4` clips (no steering / guidance at flow step 0 / at the last flow step, side by side).

## 4. Best-of-N (select): an intermediate step holds up as N grows

**Result: always selecting at one fixed intermediate step loses at most 9.1 pp against the best step (median 2.1 pp) across 9 settings. Always selecting at k0 (plain best-of-N) loses up to 48.4 pp; always at the last step up to 64.5 pp.**

**Example** (Avoid m1 gap 5, base 25.8 %): gain over base (pp) as the number of candidates N grows. k0 collapses because selection starts exploiting the critic's errors; k3 does not.

| Steering step | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
| k0 (best-of-N) | **+58** | **+74** | +70 | +60 | +34 | +3 |
| k3 (intermediate) | +41 | +71 | **+74** | **+74** | **+72** | **+68** |
**All 9 settings.** Regret = success (pp) lost against the best step at each N, averaged over N = 2–64 (transport 2–32). **Lower is better; bold = best rule per row.**

| Setting | Middle step used (k of K) | Regret: always k0 (pp) | **Regret: always the middle step (pp)** | Regret: always the last step (pp) |
| Avoid m1 gap 5 | k1 of 8 | 21.0 | **3.0** | 56.4 |
| Avoid m2 gap 5 | k2 of 8 | 23.7 | **2.1** | 64.5 |
| Avoid m3 gap 5 | k1 of 8 | 1.6 | **0.4** | 64.0 |
| Avoid m1 gap 6 | k3 of 8 | 15.7 | **1.7** | 45.2 |
| Avoid m2 gap 7 | k3 of 8 | 13.1 | **4.5** | 33.8 |
| Avoid m3 gap 8 | k6 of 8 | 48.4 | **9.1** | 24.0 |
| robomimic square | k4 of 8 | 13.0 | **1.8** | 21.9 |
| robomimic can | k2 of 8 | 10.8 | **2.3** | 29.1 |
| robomimic transport | k8 of 20 | 9.0 | **2.1** | 6.8 |
Setup: energy = a critic of the frozen policy fit on its own rollouts; Avoid 400 episodes per (k, N), robomimic 200. The middle step is the fixed step with the lowest regret, so this table is a best case for it; section 5 shows how to pick it without hindsight. On robomimic part of this gain is re-noising alone (section 7).

**Figures** (`4_best_of_``n/`): `michael_gain_vs_N_three_steps.png`, `michael_regret_three_steps.png`; all steps: `michael_avoid_all_steps.png`, `michael_robomimic_all_steps.png`. **Videos** (`videos/`): `avoid_2_when_to_branch.mp4`, `avoid_3_collision_aware_energy.mp4`, `avoid_4_learned_value_exploited.mp4`.

## 5. Choosing the step: one per policy, not per state

**Result: learning k per state buys nothing over the best fixed step, and a cheap two-probe rule picks that step with only 1.0–3.6 pp regret.**

**Learning k per state does not help (Charles, transport, 3 seeds):**

- Choosing (k, noise) per state with the critic, over 20 × 32 options: **87.8 %**; best-of-640 at k0: **87.3 %** (600 paired episodes, p = 0.83). No headroom.

- Adaptive k ties the best fixed step (90.8 % vs 91.0 % at k5) but costs **49 GPU-hours per run vs 22–25**.

- The decision window does not move across task phases (section 1), so there is no phase-dependent step to learn.

**Picking the step per policy (Michael, Avoid).** The two-probe rule runs N = 16 at k0 and at a calibrated later step on 50 episodes, keeps k0 if it is at least as good, and is scored on held-out episodes 50–399. Regret in pp; **lower is better; bold = best rule per row.**

| Avoid setting | Always k0 | Always the calibrated step | **Two-probe rule** |
| Attractor energy, seed 0 | 28.1 | 4.4 | **2.7** |
| Attractor energy, seed 1 | 21.8 | 5.4 | **3.0** |
| Collision-aware energy, seed 0 | 7.7 | 14.9 | **3.6** |
| Collision-aware energy, seed 1 | 8.0 | 14.1 | **3.3** |
| Collision-aware, margin 0.02 (prospective) | 13.0 | 7.7 | **2.0** |
| Critic of the frozen policy (prospective) | 9.7 | 5.1 | **1.0** |
How to read: each single rule fails in some setting (k0 under the attractor, the calibrated step under the collision-aware energy); the probe rule is best in every row. "Prospective" = the rule was frozen before those runs existed.

**Figures** (`5``_choosing_k/`): `charles_no_headroom.png`, `michael_probe_rule.png`.

## 6. Comparing the families on the same tasks

**Result: on Avoid, select with no RL lands within 6 pp of DSRL's best step in every cell (ahead in 3 of 6). On robomimic transport, RL wins by about 50 pp.**

**D3IL Avoid** (success %; **bold = higher of the two methods**):

| Cell | Base | DSRL, best step at 8k env steps | Select, probe-rule step, N = 16 | Select − DSRL (pp) |
| m1 gap 5 | 25.8 | **100** (k0) | 98 (k5) | −2 |
| m2 gap 5 | 21.2 | 96 (k2) | **98** (k4) | +2 |
| m3 gap 5 | 18.5 | 93 (k2) | **99** (k0) | +6 |
| m1 gap 6 | 35.5 | **100** (k0) | 98 (k5) | −2 |
| m2 gap 7 | 50.0 | **100** (k0) | 96 (k3) | −4 |
| m3 gap 8 | 35.0 | 76 (k2) | **82** (k6) | +6 |
DSRL: 100 stochastic eval episodes, mean of 2 seeds, step picked in hindsight. Select: 400 episodes, seed 0, step picked by the frozen probe rule (no hindsight).

- **Rollouts:** select's critic is trained on about 77k chunks per policy (4,000 episodes), shared by all target gaps; one DSRL run uses 8k–15k chunks. So select costs **5–10× one DSRL run in rollouts**, plus N candidates per decision at test time. Untested: a critic fit on DSRL-sized data. On robomimic, 1,000 episodes keep about 2/3 of the gain.

- **Stability:** select does not train, so it cannot collapse; DSRL at k0 collapsed in 10 of 12 runs (section 2).

**Robomimic** (success %; same base checkpoints, but not paired: different eval seeds and protocols; **bold = higher**):

| Task | Base (Charles / Michael) | RL on the noise (Charles) | Select, best cell (Michael) |
| can | 42 / 39.5 | **92–98** for every k 0–6, adaptive and random k | 86.5 (k2, N = 8) |
| square | 50.5 / 46.5 | **92–98** (same) | 87 (k4, N = 64) |
| transport | 19.5 / 15.5 | **91.0** (k5); 83.2 (k0) | 41.5 (k8, N = 16) |
How to read: select is training-free and gets most of the way on can and square; it does not replace RL on hard tasks.

**All three families, task by task** (indicative only: each cell is a different run with its own energy, base and eval seeds; bold = the best family on that task):

| Task | 1. RL on the noise (task reward) | 2. Guidance (hand-written energy) | 3. Best-of-N (critic of the frozen policy) |
| **can** | **92–98 %** at every k (base 42 %) | +14 pp one step, +16 every step | 86.5 % (k2, N = 8; base 39.5 %) |
| **square** | **92–98 %** at every k (base 50.5 %) | no gain; every step −12 to −31 pp | 87.0 % (k4, N = 64; base 46.5 %) |
| **transport** | **91.0 %** (k5; base 19.5 %) | no effect (within ±10 pp) | 41.5 % (k5, N = 4; base 14.5 %) |
| **Avoid** (6 cells) | 93 % at k0 after 8k steps, but collapses in 10 / 12 runs; k4 stable | **+61 to +98 pp** with one k7 step (4 cells, attractor) | within 6 pp of RL's best step in every cell, ahead in 3 / 6 |
| **π0.5 LIBERO** | **92–99 %** on the instructed task (base 20–74 %) | **+48 pp** redirect to a non-instructed object (one step, k9) | ≤ +7 pp redirect (0 of 1,200 episodes) |
On π0.5 the RL column measures the instructed task and the other two measure redirection, so compare within a column, not across.

**Figures** (`6_``comparing_families``/`): `michael_avoid_dsrl_vs_select.png`, `michael_rollout_cost.png`. **Video:** `videos/avoid_1_base_policy_modes.mp4` (what a cell is: one policy, several gaps).

## 7. The confound: re-noising alone helps

**Result: on can, about half of the best select gain is re-noising alone (+25.5 of +47.0 pp); on square and transport most of the gain is the critic's choice. After removing it, k0's selection gain still shrinks as N grows on all three tasks, while an intermediate step's does not.**

Why it matters: steering at k ≥ 1 rebuilds the step-k input from the denoiser's clean-action estimate plus fresh noise, which makes samples less random. That alone can beat the base policy, with no RL and no selection. Charles's review flagged it (`notes/blind_review_2026-11-08.md`) and his no-RL figure measured it (can 42 % → 67 % at k1). exp29 repeats it on our exact seeds: **re-noise only** = execute the re-noised candidate select would draw, without the critic.

**exp29** (Michael; 200 episodes per condition, paired by episode; gains in pp; **bold = the larger part of the best cell's gain, and the large-N value in the last two rows**):

|  | can | square | transport |
| Base success (%) | 39.5 | 46.5 | 14.5 |
| Re-noise only, best step (%) | 65.0 (k1, k2) | 58.0 (k5) | 25.5 (k5) |
| Best select cell (k, N) | k2, N = 8 | k4, N = 64 | k5, N = 4 |
| Its gain = re-noise part + selection part | +47.0 = **+25.5** + 21.5 | +40.5 = 5.0 + **35.5** | +27.0 = 11.0 + **16.0** |
| Selection part at k0: small N → large N | +40.0 (N = 4) → **+10.0** (N = 64) | +27.5 → **+15.0** | +19.5 (N = 4) → **−2.0** (N = 32) |
| Selection part at the best intermediate step | k3: +24.0 → **+22.5** | k4: +34.0 → **+35.5** | k5: +16.0 → k16: **+13.0** |
How to read the last two rows: k0's selection gain falls 12.5–30 pp as N grows; the intermediate step's stays within 3 pp. At small N (2–8) k0 is as good or better, and single-N comparisons (e.g. N = 16) are within about 2 standard errors.

- **Predictions written before launch:** base reproduces (**pass**); can re-noise ≥ +8 pp (**confirmed**, +25.5); selection ≥ +15 pp at the best cell (**confirmed** on all three); intermediate beats k0 at N = 16 on 2 of 3 tasks (**pass**: square and transport; can fails).

- **Still open:** the same control for RL. Claim 2 needs DSRL at k0 with a scaled-down starting noise (temperature-matched), about 6 GPU-hours on can.

**Figures** (`7_renoise_confound/`): `charles_no_rl_renoise.png`, `michael_renoise_vs_select.png`. Note: `exp_29_renoise_control_2026-12-08.md`.

## What not to present

- **Can, square and LIBERO as evidence about k:** every method ends at 92–99 % under RL, so they cannot separate methods. Use them only to show that steering works.

- **Broken or unfinished:** residual SAC (mis-initialized, not a weak baseline); furniture (never compared); π0 with DSRL's tiled noise (drops untrained π0 from 87 % to 15 %).

- **Stale figures:** Charles's `fig7_ablations` (placeholder), `transport_6M` (replaced by 9M), `fig6_k_usage` (mostly noise). His report header still reads "CAN ONLY · 1 SEED" and its Nov 6 bullets contradict the final numbers; quote the final last-3 means.

- **Seed counts to state:** most of Charles's can, square and late-k results are 1 seed; the Avoid select cells are 1 seed × 400 episodes (a seed-1 critic replicate exists for the N × k pattern).

## Where the files are

- **Figures and videos for this doc:** `steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/` (one subfolder per section, plus `videos/` and `appendix/`; `00_INDEX.md` says what each file shows), and the same as `presentation-assets-2026-12-09.zip`.

- **Missing:** Charles's robomimic rollout videos (base, DSRL, fixed k, adaptive). His repo does not track `report/assets/videos/`; ask him for that folder.

- **Charles's sources:** `CS2243Project` commit `c57e3ea`; notes `exp_0` to `exp_14`; figures `report/assets/figs/`; numbers `report/assets/data/*.json`.

- **Michael's sources:** branch `guidance-and-windows-20261203`; notes `exp_15` to `exp_29` and `STEERING-RESULTS-2026-12-06.md`; HTML version of this doc at `report/combined-2026-12-08/index.html`.

- **Matt:** the D3IL Avoid task and multi-injection sampler (commit `d7dc26e`), used by every Avoid result above.

