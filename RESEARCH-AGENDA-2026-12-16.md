# Research agenda (user 2026-12-16), in priority order

Timeline and scope (user 2026-12-16 ~14:00): about one month for all experiments, then the paper. Comprehensive empirical
study of critical windows across diffusion modalities; images and robotics run in parallel (2 + 2 GPUs). See
MONTH-PLAN-2026-12-16.md.

Goal: turn "Intervention Timing in Diffusion and Flow Models" (report/paper/icml2027_draft_2026-12-16.tex) into a
submittable paper: more comprehensive evals in all four domains (robotics, images, proteins, motion; we own robotics
and images) and experiments that give actionable insights: a prescription / theory for when to steer, given the task,
the reward, the modality and the steering method.

## In flight (2026-12-16)
- exp32 image benchmarks (exp_32_image_benchmarks_2026-12-16.md): smoke job e32-smoke (kempner, 1 A100) -> then
  production: SD3.5 on DrawBench x {aesthetic, PickScore, HPSv2.1}; DiT on 100 ImageNet classes (same rewards) and
  DPS inverse problems (sr4, box, deblur) on 100 ImageNet val images. Size shards from the smoke timings.
- LIBERO-PRO adaptive k (exp_17 bottom): e17-ad-s0 (requeue, 2 A100s), tasks 2, 9, seed 0. Compare with the existing
  3-seed fixed-k runs ($SCRATCH/pi05/adsrl_runs/exp17; scripts/exp17/summarize_runs.py). No extra seeds unless needed.

## Next, when GPUs free (each needs a written prediction first)
1. Two pixel-space image diffusion models for exp32 (user: "results from two image space diffusion models"), e.g.
   ADM / guided-diffusion ImageNet 256 and the FFHQ-256 DDPM of DPS (both are the DPS benchmark's own models), or
   another open pixel-space model. Same suites (reward alignment where a prompt / class exists; DPS inverse problems).
2. Mixed steering (professor's suggestion): best-of-N combined with gradient guidance, e.g. branch-and-select at one
   step plus a guidance step at another, vs each alone at matched network evaluations. Images first (cheap), then VLA.
3. (User 2026-12-16 10:20: "We will probably want to do both SmolVLA and one of the GR00T models, we might consider
   moving towards harder benchmarks as well ... the model can't fail all the time, but it should generally fail. That
   is what makes an interesting benchmark.") Both SmolVLA and a GR00T model (exp_33_new_vla_2026-12-16.md); pick
   benchmarks where the base VLA has non-zero but generally low success (headroom for steering), not saturated LIBERO.
   Decided (user 2026-12-16 10:50: "Sure, we can use GR00TN1.5, and RoboCasa265 [365] and Libero-Plus is fine"):
   GR00T N1.5 + SmolVLA (+ pi0.5); hard benchmarks RoboCasa365 (main) and LIBERO-Plus (camera / robot-init cells).
   Earlier wording: Other open-weight VLAs (user: "GROOT or the newer one"): GR00T N1.5 / N1.6 (flow-matching action head), SmolVLA,
   ... with public LIBERO checkpoints. DSRL, adaptive DSRL, guidance, best-of-N at step k. Check weights / licenses
   and LIBERO checkpoints online first; pick one with a working LIBERO eval.
4. VLA determinism (user): how deterministic are VLAs, and is it because the prompt pins the action? In the OmniGuide
   LIBERO-Object setup we give a vague prompt ("pick up the object and place it in the basket"): with explicit
   multimodality, does the noise choose the object? Measure, per state, over many noise draws: which object is
   approached / lifted (mode count, entropy), action spread, R^2_noise, vague vs specific prompts, pi0 vs pi0.5
   (and the new VLA).
5. Image DSRL in general spaces (user): look at scripts/exp30/run_image_dsrl.py. A learned noise policy at step k used
   either to optimize an auxiliary reward or as an intermediate "refiner" that cleans up the sample. Write a design
   note (what is learned, inputs, loss, which k, what baseline) before running anything.
   BOOKMARKED (user 2026-12-16 13:45): "inference time DSRL is basically equivalent to guidance, not what I was looking
   for. I wanted you to train a lightweight CNN that would predict a noise delta, similar to our other experiments with
   image DSRL ... it is sort of like learned guidance ... we can just bookmark it for now but eventually we will want
   to return to it." So: an amortized, learned noise policy (small CNN: x_k [+ condition] -> delta on the noise at step
   k), trained by RL / reward gradients across many samples, as in exp30, and NOT per-sample noise optimization
   (exp32's `nopt` arm is DNO/ReNO-style per-sample optimization, i.e. guidance-like; it must not be called DSRL).
   Return to it after the VLA items.
6. Prescription / theory: measure the variance profile rho_f(t) (paper eq. resolved_variance) for each image reward
   and VLA objective; test whether it predicts the best step per method (noise-based: before tau_var; gradient: after
   the clean estimate becomes informative). This is the paper's unifying claim; every new domain should add a point.

## Dropped
- Toy tasks (robomimic can / square / transport, D3IL Avoid, 2-D toys): "for a paper these are not significant".

## Rule (user 2026-12-17)
"don't do stupid experiments which maybe technically favor our argument but are useless for the real world. For example
changing the instruction mid-denoising is obviously going to favor intermediate steering I think, or having the task and
the steering contradict each other unless there is a safety reason like collision. Just, dont do bullshit".

- Every steering objective must be one practitioners use:
  - task success or reward;
  - safety (collision);
  - real distribution shift;
  - image rewards and inverse problems.
- Prompt swaps mid-denoising, exp21 redirect and opposite-verb prompts are out. Their existing results are
  diagnostics at most, never paper evidence for intermediate steering.

## Rule (user 2026-12-18): modifications must earn their place
"in the end its okay if some methods arent stable etc. ... if we make modificiations to DSRL to make our intermediate
steering work, we can only justify those if the performance is better. If it is not that, then it is better to just
report that this methodology shows intermediate steering instabilities".
- Keep a modification only if it improves performance at matched budget. It must apply to all k alike, k0 included.
- Always report the unmodified recipe next to it.
- Otherwise report the instability (when, for which k, and how often) as a result.

