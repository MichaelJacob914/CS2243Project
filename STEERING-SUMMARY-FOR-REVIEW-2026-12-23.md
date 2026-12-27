# Steering timing in diffusion / flow models: what has been done (summary for review, 2026-12-23)

Written for a reviewer with no prior context. Repository: `steering-timing-poc-20261021/adsrl_window/`. Per-experiment
notes are `exp_<N>_*.md`; the running log is `STEERING-RESULTS-2026-12-06.md`; the agenda is
`RESEARCH-AGENDA-2026-12-16.md`; the paper draft is `report/paper/icml2027_draft_2026-12-16.tex`.

## 1. Goal

Do a thorough empirical study, then give a prescription for **when during denoising to steer** a frozen diffusion
or flow model:
- Steering means changing the sample toward a reward, task success or a measurement, without retraining the model.
- The prescription should depend on the modality, the steering method, the reward and the model.
- Two modalities are ours:
  - robot action policies (vision-language-action models, VLAs);
  - images.
- Working paper: "Intervention Timing in Diffusion and Flow Models".

## 2. Terms

- **Flow step k:** the denoising step at which steering is applied. k0 is the first step, at pure noise; the last
  step is K−1. pi0.5 and SmolVLA have K = 10, GR00T N1.5 has 4, the images use 20.
- **Steering methods compared:**
  - **Gradient guidance** at step k: OmniGuide / DPS style, using the gradient of an energy through the clean
    estimate.
  - **Select (best-of-N)** at step k: branch N re-noised candidates at k and keep the best under an energy or
    critic.
  - **DSRL** (Wagenmaker et al. 2025, "steering your diffusion policy with latent-space RL"):
    - The policy stays frozen. An RL agent (SAC) learns to output the noise the policy samples from, rewarded by
      task success.
    - Standard DSRL sets only the initial noise (k0).
    - Our variant injects the agent's noise at step k: low-frequency DCT noise, 3 modes × action channels.
  - **Adaptive k:** a hybrid SAC agent that also chooses k per decision.
  - **Value-guided selection:** rerank N noises with a learned critic, with no actor.
- **Control authority O(k):** variance of the executed action chunk over the injected noise at step k, divided by
  the same at k0.
  - It is cheap and needs no training. It measures how much the noise at step k can still change the output.
  - The "critical window" is where it collapses.
- **Base:** the frozen, unsteered policy's success rate.

## 3. Models and benchmarks covered

| Domain | Models | Benchmarks / objectives |
|---|---|---|
| Robots (early, now dropped as "toys") | DPPO D3IL Avoid m1-m3, robomimic DPPO can / square / transport | guidance and select with attractor / collision-aware / learned-value energies |
| Robots (VLAs) | pi0, pi0.5 (Physical Intelligence), GR00T N1.5 (NVIDIA), SmolVLA (HF) | LIBERO, LIBERO-PRO, LIBERO-Plus (camera / robot-init shift), RoboCasa365 kitchen tasks; reward = task success |
| Images | DiT-XL/2 (latent, class), SD3.5-Medium (latent, text), ADM guided-diffusion (pixel, class and unconditional) | reward alignment (PickScore, HPSv2.1, aesthetic, ImageReward), DPS inverse problems (4x SR, box inpaint, deblur) on ImageNet |

## 4. Results by phase

### 4a. Training-free steering on small robot policies and pi0.5 LIBERO (exp15-29, late Nov – early Dec)
- **Gradient guidance: one late step is enough.**
  - One step at the last steps matches or beats guiding at every step, at about 1/8 the extra compute.
  - Shown on pi0.5 LIBERO (k9 +.48 vs all-steps +.38; replicated on held-out inits and libero_10) and on Avoid (all
    cells).
  - On pi0.5, early gradient steps do almost nothing, even at huge strength.
- **Select: the best step depends on N and on how far the energy can be trusted.**
  - With an exploitable energy, the best step moves later as N grows, about one step per doubling of N. Large N at
    early k finds energy-lowering crashes.
  - With an energy aligned with success, early branching wins (k0-k1, gains up to +.71).
  - The same law holds with a learned-value energy (−Q from a DSRL critic) and with a Monte-Carlo critic of the base
    policy.
- **Select needs support.** It helps only if the policy's own noise already reaches the target. pi0.5 on LIBERO is
  nearly noise-deterministic (a fresh noise changes the first lifted object in 4.5-12.5% of episodes), so select never
  redirects it, while late gradient does.
- **A two-probe rule picks select's step** with low regret (.010-.036) across held-out cells, seeds and energies.
- **Window rule (exp15 / 16):** per-policy O(k) profiles. pi0.5 on LIBERO resolves its actions late (midpoint about
  step 8.4 of 10).
- **DSRL vs select (exp25, Avoid):** select's best step does NOT predict DSRL's. DSRL ranks k0 ≈ k2 > k4 >> k6
  everywhere.
- The user later dropped Avoid / robomimic as "not significant for a paper". Their laws are preliminary evidence
  only.

### 4b. Images (exp30, exp32, exp34, exp37; Dec 9-21) — essentially complete
- **Reward alignment** (DiT on 100 ImageNet classes; SD3.5 on 100 DrawBench prompts; 3 rewards):
  - **Best-of-N:** best at k0, decaying monotonically (SD3.5 PickScore gain .68 at k0 → .03 at k19).
  - **Single-step gradient guidance:** best late (k16-18); it HURTS at k ≤ 8 on SD3.5.
  - **Late guidance window** (w16): the best single method.
  - **Mixed:** selection at k0 plus one gradient step at k16 beats both parts on all 3 rewards, with better
    held-out metrics.
  - Reward hacking (aesthetic) happens late, not early.
- **Inverse problems** (DiT and pixel ADM, DPS-style):
  - The measurement sets the window: ADM with and without class labels gives the same best step in 9 of 9 cells.
  - Mixing does not help aligned inverse energies.
- **Condition vs noise (exp34):**
  - Class-conditional models fix the class mid-trajectory (ADM k≈9, DiT k≈11 of 20); the noise keeps shaping the
    image after that.
  - In SD3.5, the text encoder resolves 14 of 16 homonyms. Where the noise picks the meaning (bass, pitcher), it
    commits by k2-4.
- **Amortized image DSRL (exp37):** a small CNN noise policy at step k on DiT, trained by REINFORCE or by reward
  gradients and tested on held-out classes.
  - NEGATIVE: never meaningfully better than plain re-noising (best +.08 PickScore at k16).
  - Per-sample selection (+1.14) and per-sample optimization (+2.39) are far stronger.
- **Open:** one optional cell, ADM text-to-image, to separate class conditioning from pixel versus latent space.
- **Image prescription so far:** select / noise-based methods early (before the variance is resolved); gradient
  methods late (once the clean estimate is informative). Mixing helps for preference rewards.

### 4c. VLAs with DSRL at step k (exp17, 35, 36, 38; Dec 1-23)

| Model / benchmark | k-curve of DSRL success | Control-authority explanation |
|---|---|---|
| pi0.5, LIBERO-PRO and LIBERO-Plus (2 shifted tasks) | k0 ≈ k3 ≈ k6 >> k9; k9 stays near base | noise resolved only in the last ~2 of 10 steps (midpoint 7.1-8.5) |
| SmolVLA, LIBERO-Plus (2 tasks) | k0, k3 good; k6 slower and lower; k9 at base | resolves ~3 steps earlier (midpoint 4.1-4.3) |
| GR00T N1.5, RoboCasa (5 tasks, 2-3 seeds) | flat through its last step (k0-k3); only a small k3 penalty on 2 tasks | noise keeps 35-64% authority even at its last step |
| pi0.5, RoboCasa365 (5 tasks, running) | see below; gain gone once O ≲ .35 | resolves much earlier than on LIBERO (midpoint 2.6-4.0) |

- **Common finding:** DSRL works only while the injected noise still has authority. Where the window closes
  depends on the model AND on the checkpoint / benchmark: pi0.5 resolves late on LIBERO and early on RoboCasa.
- **Recipe issues (GR00T):**
  - Unmodified DSRL diverged its critic in 6 of 8 runs.
  - A TD-target clip, applied to all k alike, fixed it. It was kept under the user's rule that modifications must
    improve performance (it won 12 of 12 post-divergence comparisons).
  - The noise bound was reduced from 2.5 to 1.0 after actor saturation.
  - Both recipes are reported.
- **Value-guided selection** beats base (by .10-.22 on pi0.5 LIBERO-Plus) but is far below DSRL. Its k-curve follows
  the same window.
- **Adaptive k:**
  - Done on pi0.5 LIBERO-PRO (3 seeds) and GR00T RoboCasa (4 tasks).
  - It matches fixed k0, and its learned k distribution stays near uniform.
  - Both settings have flat k-curves, so adaptive had nothing to find. It has NOT been tried where k matters (pi0.5
    RoboCasa).

**pi0.5 on RoboCasa365, the current experiment (exp38).** The table gives 300k-step finals as gain over each task's
pooled unsteered base, seed 0 unless marked.

| Task | k0 | k3 | k4 | k5 | k6 | k8 |
|---|---|---|---|---|---|---|
| CoffeeSetupMug | +.27 | +.17 (seed 1 +.07) | – | +.01 (seed 1 0) | – | 0 |
| PickPlaceToasterToCounter | +.45 | – | +.38 | running | +.05 | – |
| OpenStandMixerHead | +.31 | +.28 | +.22 | running | – | – |
| TurnOffStove | no gain at any k (as on GR00T: the task, not the model) | | | | | |
| TurnOnElectricKettle | running (k0, k3, k5, k6) | | | | | |

- **The first threshold reading was falsified.** I read off one task that DSRL learns where O ≳ .5; it failed when
  OpenStandMixerHead k4 (O = .39) kept 70% of k0's gain.
- **Gains vanish at O ≈ .33 and .29.** A post-hoc threshold O* ≈ .35 is being tested out of sample: toaster k5 and
  mixer k5, plus a full kettle profile.
- **The speed question:** is late k only slower (CoffeeSetupMug k5 / k8 trained to 600k) or limited in final level?
  Toaster k6 suggests a level limit.
- **Caveat:** one seed per point mostly. Run-to-run noise of a gain is about ±.07 (n = 100 eval episodes), and one
  seed-1 replicate showed a smaller effect than seed 0.

### 4d. VLA determinism / ambiguity (exp34; agenda item 4)
- **pi0.5, LIBERO-Object, prompt vs noise:**
  - The prompt explains about 83% of the first-chunk action variance.
  - Under a vague prompt ("pick up the object and place it in the basket"), the noise variance is 1.44x larger.
  - The noise then picks the object: in 37% of episodes the instructed object is not lifted first. Success is .62
    vs 1.00 instructed.
  - Both the prompt and the noise act only in the last ~2 of 10 flow steps. Ambiguity makes the noise matter more,
    but does not make it decide earlier.
- **SmolVLA:** the vague prompt does not widen its actions (1.04x). It mostly stalls (lifts nothing in 41% of
  episodes): out of distribution rather than multimodal.
- **GR00T:** prompt-swap diagnostics only. It commits to the instruction by flow step 1-2 of 4. These are not paper
  evidence, under the "no contrived experiments" rule.
- **Not done:**
  - pi0;
  - naturally multimodal tasks (several valid solutions under a normal instruction);
  - the link to steering (does real multimodality make early noise-based steering more valuable?).

## 5. Current prescription (draft)

1. **Measure the noise-authority profile O(k) first.** It is cheap, needs no training, and predicts where
   noise-based steering (select, DSRL) stops working, across pi0.5 (two benchmarks), SmolVLA and GR00T.
2. **Noise-based steering (select, DSRL, best-of-N):** steer early, before the window closes. Starting from k0 is
   never worse in any setting so far. Large N at early k needs an energy aligned with the true objective, or it
   finds reward hacks.
3. **Gradient guidance:** steer late, where the clean estimate is informative. One late step about equals all-step
   guidance at a fraction of the cost (robots and images).
4. **Mixing** (select early, one gradient step late) helps for image preference rewards, but not for aligned
   inverse problems.
5. **Learned / amortized noise policies:** RL over the noise works for robots (DSRL) but not, so far, for images
   (exp37).

## 6. Pending choices made without user approval (from the exp notes)

1. GR00T DSRL: the agent reads GR00T's backbone features (not a pixel CNN). Budget 300k steps; seeds; MLP sizes
   and 10 Qs; episode ends at first success; 7 envs, UTD 20; low-frequency noise parameterization.
2. LIBERO-Plus: re-apply the robot-init perturbation after loading the init state (a fix to the benchmark env).
3. pi0.5 RoboCasa:
   - replanning every 5 steps, with fresh seeded noise per chunk;
   - reusing GR00T's final recipe unchanged;
   - time-matched k0 / 3 / 5 / 8 (k8 rather than k7);
   - the agent sharing the GPU with the policy, and CUDA torch installed into its venv;
   - authority-measurement settings: 30 states, 8 base noises × 8 draws;
   - gains measured against a base pooled per task;
   - which follow-up tasks / k to test, and the 600k budget.

## 7. Weak points a reviewer should check

- Few seeds per point. pi0.5 RoboCasa conclusions rest mostly on seed 0, and seed 1 already shrank one effect.
- The O* ≈ .35 threshold is post hoc; the out-of-sample tests are still running.
- O(k) uses two variants (DSRL's low-frequency noise vs full Gaussian noise; executed steps vs whole chunk). They
  rank tasks the same, but their absolute values differ.
- Chunk lengths differ across benchmarks (10 vs 50 steps), which complicates cross-benchmark O comparisons.
- The 300k-step budget may truncate slow learners; the 600k runs test this.
- Robot evaluation is 50 episodes per mode. Eval-to-eval swings of ±.15 are common mid-training.

## 8. Proposed next steps

1. Finish the pi0.5 RoboCasa threshold, speed and kettle tests (running; about 10-20 h).
2. Adaptive k on pi0.5 RoboCasa: the first setting where k matters, so the first real test of whether adaptive
   learns to prefer early k.
3. User idea (2026-12-23): measure conditional variance, mode choice and the flow step where the mode is decided on
   **naturally multimodal tasks** (several valid solutions, normal prompts), across pi0, pi0.5, GR00T and SmolVLA.
   - Mostly inference, no RL.
   - Then test whether early noise-based steering is worth more there.
4. Optional: ADM text-to-image cell.
5. Consolidate into the paper's main figures: O(k) profiles vs per-k steering gains, across models and modalities.
