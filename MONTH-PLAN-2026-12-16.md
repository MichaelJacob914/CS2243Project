# One-month experiment plan (user 2026-12-16 ~14:00)

User: "we have about a month to get all of our experiments in and then write up the paper. ... we are not trying to
necessarily propose a methodology, we just want to do some pretty comprehensive experiments on understanding the idea
of critical windows in different modalities of diffusion to see if we can make some general takeaways for the reader.
... it is just important that we are using our GPU as best we can. We will want to do multiple datasets, multiple
diffusion models, nonlinear tasks, etc ... explore the images and the robotics in parallel".

Goal: an empirical study, not a method. Experiments finish by about **2027-01-16**, then the paper is written.
Budget: 4 GPUs at all times (RESEARCH-AGENDA / AUTONOMOUS-LOOP). Default split: **2 GPUs for images and 2 for robotics**.
A track's slot can go to the other track only while that track is blocked (setup, failed smoke).

## Common protocol (every cell)
- Steering at denoising step k is measured at 11 values of k along the trajectory.
- Methods:
  - one gradient step (guide1) at 3 strengths;
  - 4-step window guidance and all-step guidance;
  - best-of-N re-noised at k;
  - re-noise-only control;
  - mixed (best-of-N at k1, then gradient at k2);
  - per-sample noise optimization (guidance-like; NOT DSRL).
- Also measured: the resolved-variance profile rho_f(k) and tau_var, used to test the prescription (agenda item 6).
- Each cell gets a written prediction before launch. Results are read per model and per task. A claim counts as general
  only if it holds in most cells.

## Images track (2 GPUs)
| # | Model (space, conditioning) | Data | Tasks | Status / cost |
|---|---|---|---|---|
| I1 | DiT-XL/2 (latent, class) | ImageNet val, 100 images | sr4, box, deblur | done |
| I2 | ADM 256 (pixel, class) | ImageNet val, 100 images | sr4, box, deblur | running, ETA 12-16 23:30 |
| I3 | DiT-XL/2 | 100 ImageNet classes | aesthetic, PickScore, HPS (+ held-out ImageReward, CLIP) | running, ETA 12-16 23:45 |
| I4 | SD3.5-Medium (latent, text, flow) | DrawBench 200 prompts | same rewards | ready, ~47 GPU-h |
| I5 | FFHQ-256 DDPM of DPS (pixel, unconditional) | FFHQ, 100 images | sr4, box, deblur + nonlinear | to set up |
| I6 | ADM uncond (pixel) | ImageNet val | linear + nonlinear | ready |
| I7 | all inverse models | - | nonlinear tasks: phase retrieval, nonlinear blur (DPS's own operators), HDR | to implement |
| I8 | one model at K=50 steps | - | one inverse task + one reward | checks that the critical window is a fraction of the trajectory, not a fixed step |
| I9 | (stretch) a second text model or a video / audio diffusion model | - | - | only if the core cells finish early |

## Robotics track (2 GPUs)
| # | Policy (action head) | Benchmark | Status |
|---|---|---|---|
| R0 | pi0 / pi0.5 (flow) | LIBERO, LIBERO-PRO | done earlier (exp17 etc.) + e17-ad-s0 pending |
| R1 | GR00T N1.5 (flow, K=4) | RoboCasa365 tasks with 10-50% base success | env build, smoke, base screen |
| R2 | SmolVLA (flow) | LIBERO-Plus camera / robot-init cells | to set up |
| R3 | pi0.5 | RoboCasa365 (openpi fork) | to set up |
| R4 | per cell | best-of-N at k, guidance at k, learned DSRL at k (trained noise policy, as in exp17/30) | after base screens |

## Bookmarked
- Learned noise-delta "image DSRL" (small CNN predicting a noise delta at step k, trained across samples; user
  2026-12-16). Return to it when the core cells are in.

## Throughput
- Every image suite is sized from measured s/item. Batch candidates and items per forward where the code allows.
- Robotics sims are CPU-bound: request enough CPUs per GPU for the parallel envs.
- No idle slot: as soon as a slot frees, the next cell of the same track starts (prediction already written).
