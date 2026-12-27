# Merge checklist — our contributions to `icml2027_draft_2026-12-16.tex`

Written 2026-12-25 for the one person who has to put these into the real paper repository. Thirteen snippets,
each self-contained: a table or figure environment, then the proposed prose as a comment block, then the
sources. Nothing here edits the draft; every change the draft itself needs is listed under "Edits to the draft"
below.

Checked across all thirteen plus the draft: **no duplicate labels, and after `missing_figures.tex` is merged the
only dangling `\cref` left in the whole paper is `fig:guidance_strength`, which is in the protein/gait appendix
and is not ours.** Macros used are covered by packages the draft already loads (`booktabs` incl. `\cmidrule`,
`cleveref`, `graphicx`, `amsmath`); no `\multirow`. The only citation key any snippet needs,
`wagenmaker2025dsrl`, is already cited by the draft.

## Merge first — this one unblocks the build

| snippet | what it is |
|---|---|
| `missing_figures.tex` | The six `figure` environments the draft `\cref`s but never contained. **The image files all exist**, in `report/latex_figures_final/` (see its `MANIFEST.txt`); copy them to `Figures/michael_figures/`, which is where the paths point. The draft already names five of them in its trailing plain-text "Figures: …" paragraphs in Sec. 5.1 and `app:pi0` — those paragraphs can be deleted once these are in. |

## Results snippets

| snippet | goes in | what it adds |
|---|---|---|
| `vla_window.tex` | Sec. 5.1 + 5.2 | The RoboCasa DSRL window figure and its text; now carries the clustered-bootstrap interval for the authority correlation and the within-model / within-benchmark values. |
| `vla_setups.tex` | new appendix `app:vla_setups` | Every VLA setup in one table, the LIBERO-Plus per-step gain ratios (`tab:vla_liberoplus_k`), and the critic-divergence / TD-clip paragraph. |
| `variance_summary_robot.tex` | Fig. `variance_summary`(c) | Replaces the single "Robot control" row with one row per VLA, labelled by source. |
| `variance_share_robot.tex` | Sec. `other_modalities` | The noise-share values for Fig. `variance_summary`(a). |
| `image_methods_timing.tex` | Sec. 6.1 or appendix | Method-specific timing on the standard image benchmarks. |
| `image_window.tex` | Sec. 6.1 | Is every-step guidance necessary? — the window result for images. |
| `images_dsrl_control.tex` | Sec. 6.1 | The re-noise-only control for the warmth comparison, and the amortized-actor limitation. |
| `image_stepcount.tex` | Sec. 6.1 or appendix | A10: the window as a chain fraction under a 5x change in step count. |
| `image_dimension.tex` | Sec. 6.1 or appendix | A11: the same under a 4x change in state dimension. Final at n = 200 per cell. |
| `image_window_decomposition.tex` | Sec. 6.1 | A14: where the window sits = a model term + an objective term, additively, validated by leave-one-cell-out. |
| `image_conditioning.tex` | Sec. 6.1 | **A12 + A13: the one axis that moves the window.** Conditioning PRESENT or absent does nothing; conditioning STRENGTH (CFG 1 -> 9) pulls the half-gain point from 0.456 to 0.218, paired difference +0.238 [+0.166, +0.402]. Written 12-26. |
| `vla_task_window.tex` | Sec. `robotics_dsrl` | **The robot counterpart of the image task result**, from the 200-episode re-evaluation: within one pi0.5 policy the window's position differs by task by ~0.25 of the chain (two comparisons exclude zero), and on two of five tasks there is no window to speak of. Written 12-26. |
| `vla_noise_schedule.tex` | Sec. `robotics_dsrl` (main text) | **W1: the robot window is a NOISE LEVEL, not a chain fraction.** Five RoboCasa tasks probed on the policy's own sampler grid and on a shifted one: the window moves +0.049 [+0.021, +0.082] in noise against the +0.218 a chain fraction requires; every task excludes it. This is the experiment that licenses the "intervene while t > ~.55" form of the prescription -- the step-count sweep cannot, because on a uniform grid the two readings are the same number (same caveat as `image_stepcount`). Written 12-26. |
| `vla_model_window.tex` | Sec. `robotics_dsrl`, next to `vla_noise_schedule` | **Which noise level is per-policy.** pi0.5 RoboCasa t* = .60 mean, pi0.5 LIBERO .25, SmolVLA LIBERO-Plus .54 -- the same architecture disagrees with itself across checkpoints by .35, and two architectures on the SAME benchmark and tasks differ by ~.3, against a .04-.17 task spread within a checkpoint. The robot counterpart of A17. Written 12-26. |
| `cross_modality_window.tex` | Sec. 7 Discussion (or end of Sec. 6) | **The synthesis: every window we measured, images and robots, in one unit (log-SNR).** Spans ~6 nats; ordered by OBJECTIVE more than by model or modality (inverse problems latest at -4.5, aesthetic earliest at +1.6, robot task success and learned preference rewards between); the robot points fall INSIDE the image range. Adds no new measurement, only the common unit. Written 12-26. |
| `selection_proxy_timing.tex` | Sec. `robotics_bon` | Best-of-N on a proxy energy hurts most exactly where the noise has most authority; the rule that reconciles it with the LIBERO-Object result. |
| `vla_adaptive_liberopro.tex` | Sec. `robotics_dsrl` + `app:pi0` | The learned step distribution on LIBERO-Pro, which is at chance. |

Open layout question, yours to make: `image_methods_timing`, `image_stepcount`, `image_dimension`,
`image_window_decomposition` and `image_conditioning` are five tables for one section. Main text probably wants one or two of them, with the rest in an appendix; `image_window_decomposition` and `image_conditioning` are the two that state a general result rather than a
robustness check; `image_stepcount` and `image_dimension` are the robustness checks and read naturally as an
appendix pair, since both report that nothing moved.

## Edits to the draft itself

1. **l.446, "We observe the same pattern for $\pi_0$ and on LIBERO-Pro."** The $\pi_0$ half is right — its
   learned step distribution puts 51 / 59 / 63 % of the mass on $t\le3$ against 40 % uniform
   (`11b_rl_adaptive_t_pi0_libero.png`), matching LIBERO-90's 50 / 62 / 66 %. **The LIBERO-Pro half is wrong:**
   our six runs give 40 / 45 / 54 % and 43 / 50 / 42 %, i.e. at chance in five of six, and adaptive never beats
   $t=0$. Narrow the sentence to $\pi_0$ and point LIBERO-Pro at `tab:vla_adaptive_liberopro`.
   (The appendix sentence at l.766 is a different, weaker claim — "intermediate steering again shows no
   consistent advantage over initial steering" — and our data supports it. No change needed there.)
2. **l.510, "harder to hack than the jerk proxy."** True on LIBERO-Object and not in general. At the first step,
   best-of-8 is 1.15x the base rate on LIBERO-Object and 0.32x on RoboCasa `PickPlaceToasterToCounter` with the
   same energy family. Either drop "harder to hack" or add the qualifier in `selection_proxy_timing.tex`.
3. The trailing plain-text "Figures: …" paragraphs in Sec. 5.1 and `app:pi0` become redundant once
   `missing_figures.tex` is merged.

## Still absent from this tree (so the draft cannot be built here)

`icml2027.sty`, `references.bib`, `Figures/michael_figures/rl_sweep_libero.pdf`, and the other authors'
figures (Matthias's, Paul's, Charles's). This is a partial copy of the paper repository; "does not compile here"
is about the copy, not about the paper.

## Smaller things for you to decide

- Keep or drop the old pi0 robot row in Fig. `variance_summary`(c).
- The draft's 1.3 % / 6.6 % noise shares, against our measured values.
- The pi0 OmniGuide peak at $t=7$ in the draft against our $k=9$.
- When the robot and image sections are read together, state the step-count drift once rather than claiming
  exact fraction invariance in both.
