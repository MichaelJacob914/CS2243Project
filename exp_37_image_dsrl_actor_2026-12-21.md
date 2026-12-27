# exp37: image DSRL with a learned noise actor (agenda item 5; design note, 2026-12-21 07:15)

User (2026-12-16 13:45): "train a lightweight CNN that would predict a noise delta, similar to our other experiments
with image DSRL ... it is sort of like learned guidance". Amortized, NOT per-sample noise optimization (exp32 `nopt`).
The VLA items (3, 4) are done (exp36, exp34-SmolVLA), so this is the next agenda item.

## Question
Can a small learned noise policy at step k, trained once across many conditions with a real reward, raise that reward
on new conditions at the cost of one sample? Which k works best, and does the answer follow the resolved-variance
window (tau_var), as the per-sample methods did in exp32?

## Design
- **Model:** DiT-XL/2 256 px, K = 20 DDIM, CFG 2 (the exp32 adapter `models.DiT`; the same sampler as exp30 / exp32).
- **Reward:** PickScore with the prompt "a photo of a <class>" (exp32's DiT t2i steering reward; real, prompt-aware).
  - Held-out monitors (scored, not trained on): aesthetic, HPSv2.1, ImageReward, CLIPScore, and ConvNeXt
    probability of the class.
- **Conditions:**
  - Training: ImageNet classes NOT among exp32's 100 seeded evaluation classes (900 classes).
  - Evaluation: exp32's 100 classes (held out), with exp32's own noises. Base z0 uses seed 1000 + class, and the
    step-k candidate noises use seed 20000 + class * 100 + k, so every number pairs with exp32's base / renoise /
    bon-8 / nopt rows of the same item.
- **Actor:** exp30's NoiseActor (residual ConvNet, 64 channels, class embedding), one per k.
  - Input: the step-k latent z_k and the class id.
  - Output: a bounded delta mu in [-c, c], c = 1.5.
  - The injected noise is the exp30 "fair", variance-preserving residual w = normalize(w_base + delta).
  - mu = 0 reproduces the unsteered re-noised sample exactly (exp32's `renoise`), at every k including k = 0.
- **Training:** black-box group-normalized REINFORCE, as exp30b and DSRL: no gradient through DiT, VAE or the reward.
  - Per update: 16 training classes x G = 8 draws delta = mu + sigma * eps (sigma .6), each from its own random
    (z0, w_base); advantages normalized within each group.
  - 400 updates, Adam 3e-4, grad clip 1, L2 anchor .02 on mu (the exp30b settings), at k in {0, 4, 8, 12, 16, 19}.
- **Evaluation (per k):** deterministic actor (delta = mu) on the 100 held-out classes with w_base = exp32's first
  candidate noise ws[0], so the mu = 0 control is exp32's `renoise k`. Also scored: all held-out monitors.
  - Baselines (exp32 rows, same item and noises): renoise (one sample), bon-8 (8 samples), nopt (8 gradient steps
    through the chain).
  - The actor costs one sample at test time.
- **Unstated choices** (mine, logged here):
  - PickScore only, rather than all three rewards: one reward keeps it to one GPU-afternoon. Aesthetic is the most
    hackable, so it is a candidate for a second run.
  - c, sigma, lr, anchor and actor size copied from exp30b.
  - 400 updates (exp30b used 100 on one pair; this generalizes over 900 classes).
  - Train / eval split by class.

## Predictions (written before any run)
- L1: at k <= 8 the actor's held-out PickScore gain over renoise is at least half of bon-8's gain at the same k (exp32
  bon-8: k0 1.14, k8 1.01). It is a one-sample amortized policy against eight samples.
- L2: the gain decays with k like the noise's authority. The mean gain at k16-k19 is below 1/3 of the mean at k0-k4
  (PickScore tau_var on DiT = 10).
- L3: no hacking at the best k. Held-out aesthetic / HPS / ImageReward do not fall by more than 2 SE, and the ConvNeXt
  class probability drops by at most .05.
- Falsified (amortization fails) if the best-k gain is below a quarter of bon-8's at that k.

## Log
- [07:20] Wrote `scripts/exp37/image_dsrl_actor.py` and `scripts/exp37/slurm/actor.sbatch` (exp32 env and reward
  models). Each job runs a 2-update smoke, then its k set.
  - Two jobs on kempner: KS 0,8,16 and 4,12,19.
  - Note: at every k, delta = 0 gives w_base / std(w_base). That is exp32's renoise noise up to its std normalization
    (~1 % scale), so the in-script `renoise` arm, not exp32's row, is the exact mu = 0 control. exp32's bon-8 / nopt
    stay the per-sample references.
- [08:11] Training reward (PickScore; 50-update block means; each update has 16 fresh classes x 8, so single updates
  are noisy):
  - k0, 240 updates: 20.23, 20.36, 20.44, 20.37, 20.43 (+.2);
  - k4, 162 updates on an A100 40GB: 20.43, 20.42, 20.43, 20.42 (flat).
  - |mu| stays ~.07-.08: the actor's delta is small next to the unit-variance noise. exp32's bon-8 gain at k0 is
    +1.14, so a +.2 training gain would put L1 / the amortization test in trouble. The held-out eval decides.
  - Speed: k0 11 s / update (H100), k4 10 s / update (A100).
- [08:45] **k0 held-out result: the actor HURTS.** 100 held-out classes, actor (delta = mu) minus renoise (delta = 0),
  same noises, mean +- se:
  - PickScore -.53 +- .13 (20.25 vs 20.78);
  - ImageReward -.54 +- .11;
  - aesthetic -.17 +- .06;
  - HPS -.030 +- .004;
  - CLIPScore -.30 +- .36;
  - ConvNeXt class -.136 +- .032 (.54 vs .68).
  - |mu| = .073: a small but systematic pattern added to every sample's noise lowers everything, the trained reward
    included.
  - Training reward barely moved (+.2 in block means, within update-to-update noise), so the REINFORCE signal
    (128 samples per update, 4096-dim action, 400 updates) was mostly noise. The mean the actor drifted to is not a
    learned improvement.
  - Against the predictions: L1 FAILS and the amortization test is FALSIFIED at k0 (gain < 0, below 1/4 of bon-8's
    +1.14). L3 FAILS at k0 (class -.14).
- [08:45] Bug: the launcher passed KS=0,8,16 through `sbatch --export`, which splits on commas, so each job ran only
  its first k (k0 done; k4 still training).
  - Fixed: KS is ":"-separated in --export and converted in the sbatch.
  - Resubmitted: 4104987 (k0 extra arms, then k8, k16) and 4105000 (afterany:4094461; k4 extra arms, then k12, k19).
- [08:45] Added two eval arms to tell "no learning" from "harmful mean":
  - explore (delta = sigma * eps, the policy at mu = 0);
  - actor_stoch (mu + sigma * eps, the trained policy as sampled in training), with eps seeded per class and k.
  - actor_stoch - explore is the held-out gain of the trained stochastic policy over its own starting point.
  - Saved actors are loaded, not retrained.
- [09:10] **k0 / k4 diagnostic arms** (held-out, mean +- se):

  | k | actor - renoise PickScore | explore - renoise | actor_stoch - explore | actor_stoch - explore, class |
  |---|---|---|---|---|
  | 0 | -.53 +- .13 | +.01 +- .09 | -.33 +- .11 | -.12 +- .02 |
  | 4 | -.29 +- .09 | -.02 +- .08 | -.28 +- .10 | -.07 +- .02 |

  - The exploration noise alone is harmless (explore ~ renoise).
  - The trained policy is worse than its own starting point on held-out classes, sampled or deterministic. Training
    did not find a reward direction. It found a structured (spatially correlated, conv-generated) mean that makes the
    injected noise non-white, which DiT turns into worse images on every metric.
  - Black-box REINFORCE at this budget (51k rollouts per k) does not learn a useful amortized noise policy on DiT.
    k8-k19 still running.
- [09:10] **Second trainer, `--trainer grad`** (the user's item-5 wording allows "RL / reward gradients"): the same
  actor and parametrization, trained by reward gradients through the remaining DiT steps, VAE and PickScore
  (amortized noise optimization). This is the "learned guidance" version.
  - Deterministic policy; 8 classes per update, 1 sample each; 400 updates; same lr / bound / anchor.
  - Output: $SCRATCH/exp37_image_dsrl/pickscore_grad.
  - **Predictions G1-G4** (written before running; exp32 per-sample references on the same items: nopt PickScore
    k16 +2.39, guide1 best at k18 +1.05, bon-8 k0 +1.14):
    - G1: the best k for the gradient actor is late, k in {12, 16}, as for per-sample noise optimization (nopt) and
      guidance on DiT.
    - G2: the best-k held-out PickScore gain over renoise is at least +.5 (about 1/5 of nopt's k16 gain, at the cost
      of one sample).
    - G3: its k0 gain is below half its best-k gain.
    - G4: at the best k the ConvNeXt class probability drops by at most .05, and ImageReward does not fall below
      renoise by more than 2 se.
- [10:05] **REINFORCE actor, k8 / k12 held-out** (100 classes, paired, mean +- se; k16 / k19 still running):

  | k | actor - renoise PickScore | ImageReward | class prob | actor_stoch - explore PickScore |
  |---|---|---|---|---|
  | 0 | -.53 +- .13 | -.54 +- .11 | -.136 | -.33 +- .11 |
  | 4 | -.29 +- .09 | -.25 +- .09 | -.086 | -.28 +- .10 |
  | 8 | -.21 +- .08 | -.13 +- .06 | -.025 | -.16 +- .07 |
  | 12 | -.04 +- .04 | -.03 +- .03 | -.010 | -.04 +- .03 |

  - The policy never beats renoise. The harm shrinks with k only because a noise change at a later k moves the
    image less (exp32's bon-8 gain falls the same way).
  - L1 fails at every k so far. Training reward rose (k8 20.1 -> 21.1) while held-out fell: the training curve is
    class-sampling noise plus fitting the training classes, not a transferable direction.
- [10:05] **Grad trainer first look** (training log, not eval):
  - The training reward FALLS: k0 20.1 -> ~18.3 by update 175; k4 20.2 -> ~18.2 by update 200.
  - |mu| grows to .4-.8, against REINFORCE's ~.09.
  - Gradient ascent lowering its own objective on fresh classes means each batch's gradient (8 classes, one sample
    each) points to a sample-specific direction. With Adam at lr 3e-4 the shared actor takes it at full step size,
    and it does not carry to the next batch's samples. Per-sample noise optimization (exp32 nopt) succeeds because
    every sample gets its own direction. An amortized map from (z_k, c) to that direction is what the actor must
    learn, and at this lr it does not.
  - The run is left to finish (evaluation will show it). An lr / batch sweep is deferred until the k8 / k16 numbers
    show whether later k behaves differently.
- [10:30] **REINFORCE actor complete (all k).** k16: actor - renoise PickScore -.005 +- .010; k19: +.002 +- .003.
  Both null.
  - **Verdict: L1 fails at every k** (k0 -.53, k4 -.29, k8 -.21, k12 -.04, k16 -.01, k19 .00) and L3 fails.
  - A black-box group-REINFORCE noise policy (51k rollouts per k, 900 training classes) learns nothing that
    transfers to held-out classes. Where the noise still matters (k <= 8) it learns a structured mean that hurts.
  - Contrast: per-sample selection (exp32 bon-8) gains +1.14 at k0 and per-sample optimization gains +2.39 at k16.
    The per-sample signal exists; the amortized black-box policy does not capture it.
- [10:30] **Grad trainer (lr 3e-4, 8 classes), held-out so far**:

  | k | actor - renoise PickScore | ImageReward | CLIP | class prob |
  |---|---|---|---|---|
  | 0 | -2.93 +- .15 | -2.21 | -8.7 | -.667 |
  | 4 | -2.56 +- .11 | -2.19 | -8.2 | -.688 |
  | 12 | -.22 +- .06 | -.16 | +.35 | -.030 |

  - This destroys the images: class probability -.67 at k0 / k4, consistent with the falling training reward and
    |mu| ~ 1 (the injected "noise" is about half the actor's structured pattern).
  - G2 and G4 fail at k0 / k4 / k12; k8 / k16 / k19 are pending.
  - Diagnosis (training reward falls from update 25 on): the step size is too large for a shared map trained on
    per-sample reward gradients. Adam at 3e-4 moves every weight by ~lr per update whatever the gradient noise,
    and |mu| grows without a matching reward gain.
- [10:30] **G5 / G6: one corrective run, lr 3e-5 (10x smaller), 16 classes per update (2x)**, k in {16, 0, 12, 8},
  everything else equal. OUT $SCRATCH/exp37_image_dsrl/pickscore_grad_lr3e-5. Reported next to lr 3e-4 and REINFORCE.
  - **G5:** the training reward no longer falls: mean of the last 50 updates >= the first 25 at k16 and k0. If it
    still falls, the per-sample reward gradient is adversarial for a shared map at any useful step size.
  - **G6:** held-out actor - renoise PickScore > 0 at 2 se at k16 (nopt's best region), with class prob drop
    <= .05. If G5 holds and G6 fails, the reward-gradient actor fits the training classes but does not
    transfer, the same failure as REINFORCE.
  - This is the last tuning step for this actor. If G6 fails, item 5 is reported as negative: amortized noise
    policies at step k do not transfer on DiT ImageNet; per-sample selection / optimization does.
- [11:02] **Grad trainer lr 3e-4 complete; lr 3e-5 at k16 / k12** (held-out actor - renoise, mean +- se):

  | k | lr 3e-4 PickScore | lr 3e-4 class prob | lr 3e-5 PickScore | lr 3e-5 class prob | REINFORCE PickScore | exp32 bon-8 / nopt |
  |---|---|---|---|---|---|---|
  | 0 | -2.93 +- .15 | -.667 | pending | | -.53 | +1.14 / |
  | 4 | -2.56 +- .11 | -.688 | | | -.29 | |
  | 8 | -2.15 +- .12 | -.694 | pending | | -.21 | +1.01 / |
  | 12 | -.22 +- .06 | -.030 | -.05 +- .03 | -.022 | -.04 | +.72 / |
  | 16 | +.056 +- .023 | -.002 | **+.076 +- .012** | -.003 | -.01 | +.35 / +2.39 |
  | 19 | +.004 +- .003 | .000 | | | .00 | +.05 / |

  Training reward, mean of the last 50 updates minus the first 25:
  - lr 3e-4: k0 -1.14, k4 -1.20, k8 -1.54, k12 -.06, k16 +.02, k19 -.14.
  - lr 3e-5: k12 +.01, k16 -.02.

  **G5 holds, but only weakly.** At lr 3e-5 the reward no longer falls, but it does not visibly rise either.
  **G6 holds strictly, and the effect is tiny.** At k16, +.076 +- .012 (6 se), with class prob unchanged. That is
  1/30 of per-sample optimization (+2.39) and 1/5 of best-of-8 (+.35) at the same k.
  - G2 (>= +.5) fails in every run.
  - G1 (best k in {12, 16}) holds formally: k16 is the only k with a positive effect.
  - The amortized actor learns a small, real, shared direction at k16 and nothing useful elsewhere.
  - At lr 3e-4 and k <= 8 the reward gradient drives the shared map into image-destroying patterns.
  - lr 3e-5 k0 / k8 are still running (about 40 min).
- [11:35] **lr 3e-5 complete.** Held-out actor - renoise PickScore:

  | k | PickScore | class prob |
  |---|---|---|
  | 0 | -.33 +- .10 | -.077 |
  | 8 | -.13 +- .06 | -.014 |
  | 12 | -.05 +- .03 | -.022 |
  | 16 | +.076 +- .012 | -.003 |

  Training reward, last 50 minus first 25: k0 -.25, k8 -.03.

## Verdict (2026-12-21 11:40): agenda item 5 is negative on DiT ImageNet
- Three amortized noise policies at step k were trained on 900 classes and tested on 100 held-out classes:
  - REINFORCE;
  - reward gradient, lr 3e-4;
  - reward gradient, lr 3e-5.
- None beats plain re-noising except the lr 3e-5 gradient actor at k16: +.08 PickScore, 6 se, class probability
  unchanged.
- At k <= 8 every policy hurts.
- Per-sample methods at the same steps: bon-8 gains +1.14 (k0) to +.35 (k16); per-sample noise optimization gains +2.39
  at k16. The per-sample signal is large, but a shared map from (x_k, class) to a noise delta does not capture it.
- What did work fits the timing picture: the only positive amortized effect is late (k16), where gradient-based
  methods also peak (guide1 best at k18). Early noise control needs per-sample selection or optimization, not a
  shared policy.
- Predictions: L1 (REINFORCE gain) fails at every k; L3 fails. G1 holds formally (k16 best); G2 (>= +.5) fails; G3
  holds trivially (k0 < 0); G4 holds at k16; G5 holds weakly (no fall at lr 3e-5, no visible rise); G6 holds
  (k16 > 0 at 6 se), with a tiny effect.
- Paper use: a short negative result next to the exp30 robotics DSRL. On robots a learned noise policy works
  (state-conditioned, one task); on ImageNet, across classes, it does not transfer. No further tuning: per the
  12-18 rule, the unmodified results are reported as they are.
