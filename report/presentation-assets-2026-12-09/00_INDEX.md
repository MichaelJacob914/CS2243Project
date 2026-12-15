# Presentation assets: When should we steer? (2026-12-09)

Every figure and video for the combined results doc, one folder per doc section. The doc compares three steering
families at one denoising step k: 1. RL on the noise (DSRL), 2. gradient guidance, 3. best-of-N selection. Files are copies; the originals stay
where the "Source" column says. Charles = CS2243Project commit c57e3ea (`report/assets/figs/`); Michael = branch
guidance-and-windows-20261203.

**Notation used in all figures.** K = number of denoising steps (can / square / Avoid 8, transport 20, π0.5 10 flow
steps). k = the step where we steer, counted from the noisiest: k0 = the initial noise (what DSRL steers), k = K−1 =
the last step. N = candidates per chunk in selection. Gain = steered success − base success, in percentage points.
Regret = success lost against the best step at the same N (lower is better).

## 1_control: control over the action falls with k

| File | Shows | Source |
|---|---|---|
| charles_authority_vs_k.png | How far an injection at step k can move the action, by k/(K−1); falls to 15–20 % of k0 at the last step on every task | Charles fig3a_authority |
| charles_decision_step_by_phase.png | Step where transport's action cluster / grippers are half decided: ≈ 5–6 of 20 in every task phase | Charles exp14_midpoints_by_phase |
| charles_window_width_vs_null.png | Decision windows are narrower than a Gaussian control (44 / 77 states vs 0 / 77) | Charles exp14_width_vs_null |
| michael_commitment.png | How often a fresh sample changes the outcome, by step: Avoid still open early; π0.5 4.5–12.5 % | Michael exp24 |

## 2_rl: RL on the noise (DSRL at step k)

| File | Shows | Source |
|---|---|---|
| charles_transport_3seeds_final.png | **Headline.** DPPO MLP `td100` on transport, 3 seeds, 9M steps: k0 83.2 %, k3 89.6 %, k5 91.0 %, adaptive 90.8 %, random k 84.4 % (note `x_T` input confound) | Charles transport_seeds_final |
| charles_transport_9M_curves.png | Same DPPO MLP `td100` transport runs as learning curves | Charles transport_9M |
| charles_k_sweep.png | DPPO MLPs on can, square, transport: final success & steps-to-80% vs k (1 seed each; single last eval; shows inconsistent training efficiency) | Charles fig2_sweep |
| michael_avoid_dsrl_curves.png | DPPO MLPs `avoid_d56/d57/d58` on Avoid DSRL at k0 / k2 / k4 / k6 (12 runs each, eval at 0/8k/12k/15k env steps): k0 collapses in 10 / 12 at 12k, k4 in 0 / 12 | Michael compare_figs |
| charles_pi05_dsrl_final.png | DSRL on `π0.5` (`pi05_libero`), 4 LIBERO tasks, 3 seeds: 92–99 %, k0 / k3 / adaptive tie (saturated) | Charles pi05_final |

## 3_guidance: one late gradient step

| File | Shows | Source |
|---|---|---|
| guidance_one_step_vs_all_steps.png | **Headline (redesigned).** One late gradient step vs every step across ALL tasks, grouped by aligned energies (Avoid, π0.5) vs weakly aligned / null / misaligned OmniGuide attraction energies on robomimic (can, transport, square) | Michael exp23 / exp24 / STEERING-RESULTS |
| guidance_avoid_cost_vs_gain.png | **Redesigned** (replaces `michael_gradient_cost_gain.png`). Clean Pareto-only gain vs network evaluations on D3IL Avoid (DPPO MLP m1/m2/m3), plain-English labels | Michael figures/exp24/cost_gain.csv |
| guidance_pi05_by_step.png | **Redesigned** (replaces `michael_pi05_libero_tradeoff.png`). π0.5 LIBERO-10 redirect gain & instructed-object retention vs flow step k (3 init sets), plus best-of-N = 0 % reference | Michael figures/exp24/libero_tradeoff.csv |
| michael_gradient_cost_gain.png | *(Superseded by `guidance_avoid_cost_vs_gain.png`)* Original raw scatter + Pareto plot with internal condition IDs | Michael exp24 |
| michael_pi05_libero_tradeoff.png | *(Superseded by `guidance_pi05_by_step.png`)* Original unconnected scatter plot | Michael exp24 |

## 4_best_of_n: branch-and-select at step k

| File | Shows | Source |
|---|---|---|
| michael_gain_vs_N_three_steps.png | **Headline.** Gain vs N for k0, the best fixed middle step and the last step, 9 settings | Michael compare_figs |
| michael_regret_three_steps.png | **Headline.** The same as one regret number per step and setting | Michael compare_figs |
| michael_avoid_all_steps.png | Avoid, all steps k0–k7, gain vs N (critic of the frozen policy) | Michael exp28 figure |
| michael_robomimic_all_steps.png | Robomimic, all steps, OmniGuide energy (top) vs critic (bottom) | Michael exp28 figure |

## 5_choosing_k: one step per policy

| File | Shows | Source |
|---|---|---|
| charles_no_headroom.png | Per-state choice of (k, w) by the critic 87.8 % vs best-of-640 at k0 87.3 % (p = 0.83) | Charles exp13_headroom |
| michael_probe_rule.png | **Headline.** Two-probe rule regret 1.0–3.6 pp vs k0-always and calibrated-always, 6 Avoid settings | Michael probe_figure |

## 6_comparing_families

| File | Shows | Source |
|---|---|---|
| michael_avoid_dsrl_vs_select.png | **Headline.** Per Avoid cell: base, DSRL best step, critic select (probe-rule step, N = 16) | Michael compare_figs |
| michael_rollout_cost.png | Env interaction in chunks of 4 env steps: one DSRL run 2.0k–3.75k chunks (8k–15k env steps), the per-cell DSRL sweep 30k, critic data ≈ 77k chunks per policy (~21–39× one DSRL run, ~2.6× the sweep) | Michael compare_figs |

## 7_renoise_confound

| File | Shows | Source |
|---|---|---|
| charles_no_rl_renoise.png | No RL, no selection: re-noising once at step k; can 42 % → 67 % at k1 | Charles norl_per_k |
| michael_renoise_vs_select.png | **Headline.** exp29: select gain split into re-noise only (gray) + what the critic adds (shaded) | Michael exp29 summary |

## 8_images: high-dimensional image diffusion contrast (DiT-XL-2-256, K = 20)

| File | Shows | Source |
|---|---|---|
| image_authority_vs_robotics.png | **Headline.** Normalized authority vs k/(K-1): DiT-XL-2-256 collapses to 1.2 % latent / 1.7 % pixel at k=19 vs 14–27 % in robotics | exp30 + Charles fig3a_authority |
| image_redirect_hacking_vs_true.png | **Headline.** Semantic redirect (ResNet-50 proxy vs independent ConvNeXt): intermediate noise opt (k12–16) reaches 31–33 % ConvNeXt (43.8 % top-1) vs 2.9 % at k0 and 0.7 % at k19; mid-late windows beat all-steps 3.5–4.4× | exp30 prod_redirect |
| image_sr4x_all_methods.png | **Headline.** 4× Super-Resolution (aligned physical likelihood): bounded noise opt peaks at k12 (16.33 dB vs 9.88 at k0, 8.24 at k19); 4-step windows peak at k4–7 (12.74 dB); aligned Best-of-N peaks early (k0 10.93 dB) | exp30 prod_sr4x |
| image_dual_objective_pareto.png | **Headline.** Dual-objective steering (maximize warmth/contrast while preserving ImageNet class): early k destroys class (10–23 %); late k weakens style; intermediate k (k8 single-step, k4–11 windows) sits on the Pareto frontier | exp30 prod_dual |

## videos

| File | Shows |
|---|---|
| avoid_1_base_policy_modes.mp4 | Same start, same policy (m2), different noise → different gaps; unsteered m2 reaches gap 5 in 21 % of episodes |
| avoid_2_when_to_branch.mp4 | Attractor energy, m2: step 0 with N = 8 reaches gap 5; step 0 with N = 64 is gamed (collision); step 5 with N = 64 reaches gap 5 |
| avoid_3_collision_aware_energy.mp4 | Collision-aware energy is still gamed at step 0, N = 64; step 3, N = 64 reaches gap 5 (400 eps: +24 pp vs +78 pp) |
| avoid_4_learned_value_exploited.mp4 | m3 with a DSRL critic: step 0, N = 4 reaches gap 5; step 0, N = 64 collides; step 5, N = 64 reaches gap 5 |
| pi05_libero10_t5_i2.mp4 | π0.5 steered to a non-instructed object: no steering / guidance at flow step 0 / at the last flow step (9). Only step 9 redirects |
| pi05_libero10_t2_i0.mp4 | Same, "turn on the stove and put the moka pot on it"; target frypan |
| pi05_libero10_t0_i6.mp4 | Same, "put both the alphabet soup and the tomato sauce in the basket"; target butter |
| pi05_libero10_t9_i1.mp4 | Same, "put the yellow and white mug in the microwave and close it"; target porcelain mug (step 0 still follows the instruction) |

**Missing:** Charles's robomimic rollout videos (base / DSRL / fixed k / adaptive). His repo's `.gitignore` excludes
`report/assets/videos/`, so they are only on his account; ask him for that folder.

## appendix (supporting or superseded)

| File | Shows |
|---|---|
| michael_branching_fan.png | Illustration: candidates branched at an early vs late step |
| michael_avoid_attractor_nk.png | N × k law with the OmniGuide attractor energy (exp21) |
| michael_avoid_collision_aware_nk.png | N × k law with the collision-aware energy (exp24) |
| michael_margin_sweep.png | Collision-margin sweep (exp24) |
| michael_energy_law.png | Best step vs N under four energies (exp26) |
| michael_dsrl_critic_nk.png | Select with DSRL's own critic as the energy (exp26) |
| michael_exp17_curves.png | DSRL step sweep on LIBERO-PRO, Avoid, transport (1–3 seeds per curve; early window-rule test) |
| charles_undecided_share_vs_rl_gain.png | Undecided share of the critic value vs RL gain per k (ρ = 0.95, driven by late steps) |
| charles_learning_curves_all_methods.png | Learning curves for every method and task |
| charles_pi0_tiled_noise.png | DSRL-π0's tiled noise collapses untrained π0 (87 % → 15 %) |
| charles_compute_summary.png | Final success, AUC and GPU-hours per method |

## 8_images: high-dimensional image diffusion contrast (DiT-XL-2-256, K = 20)

| File | Shows | Source |
|---|---|---|
| image_authority_vs_robotics.png | **Headline.** Authority vs k/(K-1): DiT-XL-2-256 (1.2% latent / 1.7% pixel at k19) vs robotics (14–27%) | exp30 + Charles fig3a |
| image_redirect_hacking_vs_true.png | **Headline.** Semantic redirect (ResNet-50 proxy vs independent ConvNeXt): intermediate k=12–16 noise opt jumps 11× over k0; DPS k10–19 beats all-steps 3.5× | exp30 |
| image_sr4x_all_methods.png | **Headline.** 4× super-resolution across Best-of-N, guidance, and bounded noise opt (peaks at k=12: 16.33 dB vs 9.88 at k0 and 8.24 at k19) | exp30 |
| image_dual_objective_pareto.png | **Headline.** Dual-objective steering (warmth/contrast vs keeping ImageNet class intact): crossover & Pareto frontier showing intermediate k sweet spot | exp30 |
