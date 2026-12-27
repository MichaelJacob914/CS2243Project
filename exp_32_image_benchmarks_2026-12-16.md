# exp32: when to steer, on standard image-guidance benchmarks (2026-12-16)

## Goal
User 2026-12-16: "run more comprehensive sweeps on the image diffusion models. We only did one task, but you should
look for guidance benchmarks online and use those to really do this in mass." The paper's image section (exp30/31)
rests on one hand-made objective (warmth = mean(R - B)) with a ConvNeXt subject check, 64 samples. exp32 repeats the
step-k sweep on the benchmarks the test-time steering literature uses, on both image models.

## Benchmarks (code: scripts/exp32/; data and weights: $SCRATCH/exp32_image_bench, scripts/exp32/prepare.py)
1. Text-to-image reward alignment (DNO, ReNO, DAS, FK steering): SD3.5-Medium on all 200 DrawBench prompts (Saharia et
   al. 2022); DiT-XL/2 on 100 seeded ImageNet classes with the prompt "a photo of a <class>". Steering rewards:
   LAION aesthetic predictor (the reward DAS uses to study over-optimization), PickScore, HPSv2.1. Every output is
   scored by all of: aesthetic, CLIPScore (prompt fidelity), PickScore, HPSv2.1, ImageReward (held-out), plus ConvNeXt
   class probability on DiT. Reward hacking = proxy up while held-out rewards / CLIPScore go down (DAS protocol).
2. Inverse problems (DPS benchmark, Chung et al. 2023): 4x super-resolution (avg-pool), box inpainting (center
   128x128), Gaussian deblur (61 px, sigma 3), sigma_y = 0.05, on 100 of 200 seeded ImageNet val images at 256 px
   (DiT, true class label); PSNR and LPIPS against the real image. Here the energy is aligned with the truth.
Methods on one step grid k in {0, 2, ..., 18, 19} (K = 20), same base noise per item: single-step gradient guidance
at 3 strengths (lam = .05 / .15 / .45 x sqrt(D), unit-normalized gradient on E(decode(x0_hat))), 4-step windows and
all-step guidance (= DPS-style) at the same total size, re-noise control, best-of-8 at step k, noise optimization at
k in {0, 4, 8, 12, 16, 19} (8 Adam steps, bounded variance-preserving, DNO/ReNO = inference-time DSRL).

## Unstated choices (mine; user may revise)
- Prompt set DrawBench (all 200) for SD3.5; PartiPrompts downloaded as a second set, not run yet.
- DiT classes / val images seeded (seed 32) samples of all classes / all 50k val images (no published subset fits
  a class-conditional 256 px model); DiT inverse problems conditioned on the true class (DiT is class-conditional).
- Guidance step applied to the step-j input before the step (exp31 convention; exp30 DiT applied it after).
- Strength grid in units of sqrt(D) so the two latent sizes (16x64x64 vs 4x32x32) get comparable relative pushes.

## Predictions (written before launch)
- B1 (hackable reward, aesthetic): single-step guidance and noise optimization at k <= 2 raise the aesthetic score most
  but lower CLIPScore (and DiT ConvNeXt class prob) below base by more than at k = 8-12; at k = 8-12 the proxy gain
  is at least half of the k = 0 gain with CLIPScore within 1 point of base. k = 19 changes almost nothing (delta_lat
  smallest, proxy gain < 20 % of the best k).
- B2 (preference rewards PickScore / HPS, better aligned with prompts): held-out rewards move with the proxy (positive
  cross-reward gains) at intermediate k; the early-k CLIPScore drop is smaller than for aesthetic.
- B3 (best-of-N): proxy gain is largest at k = 0 and decays with k; held-out rewards and CLIPScore are not below base
  at any k (selection keeps prior samples).
- B4 (inverse problems, aligned energy): single-step guidance gains in PSNR peak at an intermediate k (4-14), not at
  k = 0 (blurry x0_hat) or k = 19; all-step guidance is best overall; the step of the best single-step gain is
  stable across the 3 strengths.
Falsified per item: e.g. B1 fails if CLIPScore at k = 0 is not lower than at k = 8-12, or the k = 8-12 proxy gain is
< 50 % of k = 0's.

## Progress Log
- [2026-12-16 00:55] Smoke 2778549 (kempner, A100) failed after 2 min, before any item: ImageReward's package
  `__init__` imports OpenAI's `clip` module (its AestheticScore / CLIPScore wrappers), which prepare had not installed.
  Fix: prepare.sbatch now also installs git+https://github.com/openai/CLIP.git (--no-deps, into PYLIB); smoke.sbatch
  installs it if missing and now runs each spec independently (a failing spec no longer hides the others).
  Resubmitted e32-smoke 2780065 (kempner, 1 A100, 2 h).

## Pixel-space models (agenda item 1; added 2026-12-16 01:10)
User: "results from two image space diffusion models". Chosen: the two ADM ImageNet-256 models of openai/guided-diffusion
(Dhariwal & Nichol 2021): `adm` = class-conditional 256x256_diffusion.pt, `admu` = unconditional
256x256_diffusion_uncond.pt (the DPS benchmark's own ImageNet prior). Both run the existing suites unchanged (same 100
classes / prompts, same 100 val images, same step grid), so every comparison with DiT is item-matched. Adapter:
scripts/exp32/models.py ADM; setup: scripts/exp32/slurm/prepare_pixel.sbatch (e32-prep-pixel 2780324, kempner_cpu).
Unstated choices (mine): ADM-cond unguided (no classifier guidance, no CFG: not trained with a null class); K = 20 DDIM
with the same diffusers spacing as DiT; fp16 UNet as released; the FFHQ-256 model of DPS left out for now (needs FFHQ
test images we do not have; Drive-hosted weights); admu on the t2i suite steers an unconditional prior toward the
class prompt (the prompt reaches the model only through the reward).
Predictions (written before any pixel run):
- PX1: B1-B4 hold on `adm` by the same falsification criteria as on DiT (pixel space does not change the timing law).
- PX2: noise-based steering has more authority on the unconditional model: best-of-8 at k = 0 raises PickScore and
  CLIPScore (vs its own base) more on `admu` than on `adm`, and on `admu` the best-of-8 gain at k = 8 is still >= 50 %
  of its k = 0 gain (more variance left unresolved without class conditioning).
- PX3: in pixel space the decode is the identity, so x0_hat itself is the image: the best single-step inverse-problem
  step on `adm` / `admu` is not earlier than on DiT for sr4 and deblur (early pixel x0_hat is a blurry mean image).
Falsified per item: PX2 fails if admu's k = 0 best-of-8 PickScore gain <= adm's, or its k = 8 gain < 50 % of k = 0's.
- [2026-12-16 01:15] Pixel smoke e32-smoke-pixel 2780455 (kempner, 1 A100, 2 h, afterok prep 2780324). Steering GPU
  use: e32-smoke 1 + e32-smoke-pixel 1 + e17-ad-s0 2 (pending on requeue) = 4.
- [2026-12-16 01:50] Smoke 2780065 and pixel smoke 2780455 both failed at setup, before any item:
  (1) ImageReward's package `__init__` also imports its ReFL training code -> HF `datasets` (not installed), and its
  BLIP ViT needs timm (pinned 0.6.13, absent); (2) guided-diffusion's setup.py builds an empty wheel (no module).
  Fixes: rewards.py imports ImageReward's model class without running the package `__init__` (bare package module with
  the real search path; model code unchanged); scripts/exp32/slurm/ensure_deps.sh installs clip + timm==0.6.13
  (--no-deps) and clones openai/guided-diffusion @ 22e0df8 onto PYTHONPATH; all prepare / smoke scripts source it.
  Resubmitted e32-smoke 2788879 and e32-smoke-pixel 2788886 (kempner, 1 A100 each). Steering GPUs: 1 + 1 + 2 (e17-ad-s0
  still pending) = 4.

## Mixed steering: best-of-N then a gradient step (agenda item 2, professor's suggestion; design 2026-12-16 02:00)
Method `mix` (to add to run_bench.py after the smokes pass, default off so existing rows are unchanged): best-of-8 at
step k1 (selected by E on the final output, as `bon`), then on the selected trajectory one guidance step at k2 > k1
(middle strength, as `guide1`), rolled out to the end. Grid (k1, k2) in {0, 4, 8} x {8, 12, 16}, k2 > k1.
Compute match: mix costs 8(K - k1) + (K - k2) forward evaluations + one backward (~2 forwards) <= 9(K - k1), so the
matched selection baseline is best-of-9 at k1 (`bon` n = 9, added for k1 in {0, 4, 8}); also compared with guide1 at
k2 alone (cheaper) and bon-8 at k1 alone.
Predictions (written before any mix run):
- M1 (inverse problems, aligned energy): mix (k1 = 0, k2 = the best guide1 step) beats both best-of-9 at k1 = 0 and
  guide1 at k2 alone in PSNR on all 3 tasks; gains roughly add (mix gain >= the larger single gain + half the smaller).
- M2 (hackable aesthetic reward): mix raises the proxy above both components, but its held-out change (ImageReward,
  CLIPScore) is no better than guide1's alone: selection is prior-safe and guidance carries the hacking.
- M3: unlike Avoid (select then a k7 gradient step was worse than select alone in 2 of 4 cells under the barrier
  energy), on the smooth image energies mix >= best-of-9 alone in >= 2 of 3 inverse tasks: the gradient is informative
  everywhere here, so the second step does not undo the selection.
Falsified per item: M1 fails if mix < max(bon9, guide1) on 2+ tasks; M3 fails if mix < bon9 on 2+ tasks.
- [2026-12-16 02:30] Smoke 2788879 PASSED (all 3 specs, 108 rows each, every reward scored). Mean s/row on the smoke
  grid: DiT guide1 0.8, guidewin 1.4-1.8, bon-8 0.5-0.6, nopt (2 Adam steps) 2.7; SD3.5 guide1 1.3, guidewin 3.4,
  bon-8 4.0, nopt 5.4. Extrapolated to the full grid (33 guide1, 8 window, 11 bon / renoise, 6 nopt x 8 steps rows +
  scoring): ~130 s per item-task on DiT (one 100-item, 3-task suite ~11 GPU-h), ~280 s on SD3.5 (200 prompts x 3
  rewards ~47 GPU-h). Anecdote only (1 item): SD3.5 guide1 at k0 lowered the aesthetic score it was pushing up
  (5.46 -> 4.14) while k10 / k19 raised it, the early sign reversal of the paper.
  Pixel smoke 2788886 failed at the first guidance step: the released guided-diffusion AttentionBlock always wraps
  itself in the repo's own checkpoint, whose backward differentiates w.r.t. the frozen parameters. Fix in the ADM
  adapter: call the block's `_forward` directly (identical forward; DPS's copy of the code does the equivalent).
  Base samples ran: adm item 0 cn_cls .50, aesthetic 3.99; admu cn_cls .0002 (unconditional, as expected).
  Submitted: e32-smoke-pixel 2799018 (rerun) and production e32-dit-inv 2799031 (DiT inverse, 100 images, 1 A100,
  14 h, out runs/dit_inverse). Steering GPUs: 1 + 1 + e17-ad-s0 2 (pending) = 4.
- [2026-12-16 02:40] Mixed steering implemented in run_bench.py (`--mix`, default off: existing runs unchanged). For
  k1 in {0, 4, 8}: the 8 bon candidates of step k1 plus a 9th draw (seed 90000 + 100 item + k1) are rolled out;
  bon n = 9 recorded (matched compute); mix = the best of the first 8, then guide1 (middle strength) at each
  k2 in {8, 12, 16} > k1, rerun from k1 (cost 9 (K - k1) + one backward, i.e. matched to bon-9). Rows resume into the
  same CSVs, so a later `--mix` pass over a finished suite computes only the new rows. Needs a smoke before use.
- [2026-12-16 03:00] Pixel smoke 2799018 PASSED (adm / admu x inverse / t2i, 108 rows each). s/row: guide1 1.1-1.3,
  guidewin 1.9-2.5, bon-8 2.3-2.9, nopt (2 steps) 4.0-4.4: ~1.6x DiT, ~17-20 GPU-h per 100-item, 3-task suite.
  Mix smoke (srun --overlap in 2799018; DiT sr4, 2 items, smoke grid): runs, 58 rows. Item 48 PSNR: base 7.9, bon-9 k0
  9.6, guide1 k10 8.9, mix k0->k12 10.9, k4->k16 11.4; item 69: bon-9 k0 8.8, mix k0->k8 10.2. Direction of M1/M3,
  2 items only.
  Observation for B4 (smoke grid, middle strength, 2 items): inverse problems barely move on DiT (base 7.5 dB, best =
  all-step guidance 10-11 dB) but strongly on the pixel models (base 8.6-9.0 dB; 4-step window at k4 or all-step
  19-21 dB on sr4 / deblur, single step at k10 ~15 dB). Same relative push (lam in units of sqrt(D)), so either the DiT
  decoder / CFG absorbs latent pushes or the latent gradient is poorly conditioned; the full strength grid (0.45) will
  show whether DiT just needs a larger push. If DiT stays near base at 0.45, its inverse-problem numbers say little about
  timing and the pixel models carry B4.
  Submitted e32-adm-inv 2805579 (adm inverse, 100 images, --mix, 1 A100, 24 h). Steering GPUs: e32-dit-inv 1 +
  e32-adm-inv 1 (both pending) + e17-ad-s0 2 (pending) = 4.
- [2026-12-16 04:00] e32-dit-inv running at 5.3 min per item (3 tasks): 100 items ~9 h. Interim, first 6-7 items
  (PSNR gain over base, paired): single-step guidance at lam .45 is NEGATIVE at k0-k8 on all 3 tasks (-1.3 to -3.9 dB,
  worst at k2-k4), crosses zero at k10 and rises monotonically to k19 (+3.3 to +3.9); all-step guidance at .45 is best
  (+5.5 to +6.4), nopt at k12 +2.9 to +3.1. If this holds at 100 items, B4 fails on DiT in its first half: the best
  single step is the LAST one, not an intermediate one; the early-step sign reversal of the paper appears even with an
  aligned energy in latent space. Not a result yet (n = 6-7).
- [2026-12-16 05:45] Resolved-variance profile for free (agenda item 6): bon rows now store all candidate energies
  (`cand_energies`, ;-joined; the paper's eq. resolved_variance numerator uses exactly 8 completions of a re-noised
  chain). rho_f(k) = 1 - mean_items Var(E | x_k) / Var(E), with Var(E) from the k = 0 candidates pooled with the
  across-item spread (definition to fix in summarize.py before reading numbers). Existing CSVs keep their header
  (the running e32-dit-inv has no such column: its rho_f needs the later --mix pass or a rerun of bon rows only).
  Checked with srun --overlap in 2799031 (DiT sr4, 2 items): e.g. item 69 candidate spread k0 .13-.25, k10 .190-.197,
  k19 .1930-.1931. Note: the 9-candidate batch and the 8-candidate batch give the same 8 noises energies equal to
  ~0.5 % (bf16 batch-size rounding), not bitwise.
  Prediction R1 (written now, before any profile): per (model, reward), tau_var (rho_f = .5) falls before the step
  where bon's gain drops below half its k = 0 gain, and tau_var is earlier for the conditional models than for admu
  and for SD3.5 than for DiT on prompt-dependent rewards (PickScore / HPS); gradient guidance's best single step is
  >= tau_var for every nonlinear reward (the paper's prescription). Falsified if bon's half-gain step precedes tau_var
  in >= 2 of the (model, reward) pairs, or guide1's best step < tau_var in >= 2.
- [2026-12-16 07:10] e32-adm-inv started 06:30, 9.6 min per item (3 tasks + mix): ~16 h for 100 items.
  Interim DiT inverse, 42 items (PSNR gain over base, paired; identical pattern on sr4 / box / deblur, sr4 shown):
  guide1 by k (0, 2, ..., 18, 19):
    lam .05: +0.4 +0.8 +1.3 +1.4 +1.2 +0.9 +0.7 +0.6 +0.6 +0.6 +0.7   (peak k4-k6)
    lam .15: -0.4 -1.4 -0.8 +0.9 +2.1 +2.1 +1.9 +1.8 +1.7 +1.7 +1.9   (peak k8-k10; negative k0-k4)
    lam .45: -0.7 -1.9 -1.6 -1.2 +0.6 +2.0 +2.9 +3.5 +3.7 +4.0 +4.3   (monotone, peak k19; negative k0-k6)
  bon-8: +1.7 at k0-k2, decays monotonically to 0 at k19. nopt: k0 +2.8, k4 +4.2, k8 +4.2, k12 +3.8, k16 +1.9.
  Windows (lam .15): w4 +3.6 > w8 +3.0 > w12 +2.0 > w16 +1.8 > w0 +1.4; all-step +4.5 (.15), +7.9 (.45).
  Reading so far: (i) B4's "intermediate peak" holds at small / middle strength but its "best step stable across
  strengths" FAILS: the best single step moves later as the push grows (k4-6 -> k8-10 -> k19), and the early-step sign
  reversal appears only for larger pushes. This is the opposite of the paper's protein / gait claim that strength does
  not move the optimal step, so the paper's statement needs a qualifier (domain-dependent) once this holds at 100.
  (ii) B3 direction holds (bon best at k0, decays). (iii) Noise optimization is best at intermediate k (k4-k8), not
  k0: inference-time DSRL prefers an intermediate entry point even with an aligned energy. (iv) A 4-step window at k4
  (+3.6) beats any single step at the same total size (+2.1).
- [2026-12-16 07:45] summarize.py: separate figure lines for bon n8 / n9 and per-k2 mix lines; new
  resolved_variance.txt (rho_cond with denominator E_items Var(E | x_0) = variance left given the prompt / class /
  measurement; rho_marg with the pooled Var(E) incl. the across-item spread; tau_var = first k with rho_cond >= .5).
  Checked on the 2-item smoke (DiT sr4): rho_cond .00 / .96 / 1.00 at k 0 / 10 / 19.
  Progress: e32-dit-inv 47/100, e32-adm-inv 6/100.
- [2026-12-16 08:15] Interim ADM (pixel, class-cond) inverse, 10-11 items, sr4 PSNR gain (box / deblur alike):
  guide1 lam .05 peak k6 (+4.7), .15 peak k8-10 (+6.9), .45 peak k14 (+8.9); k0-k2 -3 to -4.7 at every strength.
  Same strength-dependent shift of the best step as DiT, larger gains (PX3: best step not earlier than DiT's: holds so
  far). bon-8 +1.0-1.2 (k0-k4) decaying; nopt k8 +8.0, k12 +7.4, k0 +0.0; windows w4 +8.6, all .15 +9.1.
  Mix: k0->k8 +6.9 = guide1 k8 alone (+6.9); bon-9 k0 +1.0: selection adds nothing on top of the guidance step here
  (M1 fails so far on adm: gains do not add). rho_cond: .75 at k2, .91 at k4, .99 at k8 (tau_var = 2 on all 3 tasks).
  R1 so far: bon half-gain step (~k8) after tau_var: holds; guide1 best >= tau_var: holds. But noise optimization is
  best at k8, where 99 % of the variance is resolved: nopt behaves like a gradient method (it differentiates through
  the chain), not like noise selection. The prescription has to class nopt with gradient guidance.

### Result: DiT-XL/2 inverse problems, 100 ImageNet val images (e32-dit-inv 2799031, done 2026-12-16 12:00, 8.6 h)
PSNR gain over the unsteered sample of the same image (mean; 95 % CI in runs/dit_inverse via summarize.py).
sr4 (box and deblur within ~0.6 dB, same shape):
  guide1 k = 0 2 4 6 8 10 12 14 16 18 19
    lam .05  +0.65 +0.90 +1.41 +1.43 +1.17 +0.87 +0.73 +0.65 +0.60 +0.60 +0.68   best k4-k6
    lam .15  -0.47 -1.24 -0.52 +0.79 +2.00 +1.93 +1.87 +1.76 +1.70 +1.73 +1.88   best k8
    lam .45  -0.67 -1.90 -1.46 -1.16 +0.46 +1.94 +3.02 +3.56 +3.80 +4.09 +4.28   best k19
  bon-8: k0 +1.85 +- .33, k4 +1.65, k8 +1.01, k12 +0.59, k16 +0.26, k19 0.
  renoise (no selection): k0 +0.03, k8-k14 +0.24-0.27 (re-noising alone smooths the image a little, which PSNR
  rewards: selection gain = bon - renoise, e.g. k8 +0.75; check LPIPS before quoting PSNR-only gains).
  nopt: k0 +2.84, k4 +3.92, k8 +4.36 +- .34, k12 +3.91, k16 +1.88.
  windows (lam .15): w0 +1.79, w4 +3.61, w8 +2.89, w12 +2.05, w16 +1.84; all-step +1.62 / +4.70 / +8.05.
Against the predictions:
  B4 (aligned energy): "single-step gain peaks at intermediate k (4-14)": HOLDS at lam .05 (k4-6) and .15 (k8);
    FAILS at .45 (k19). "all-step best overall": HOLDS (+8.05 at .45). "best step stable across the 3 strengths":
    FAILS clearly (k4-6 -> k8 -> k19). Early steps (k0-k4) are harmful at .15 / .45 even with an aligned energy.
  B3 (bon best at k0, decays): HOLDS (monotone decay, CIs separate k0 from k8).
  New: noise optimization peaks at k8, after most of the variance is resolved (see the ADM profile), above its k0 value
  by +1.5 dB (CIs separate).
Next: e32-dit-t2i 2903884 submitted (DiT reward alignment, 100 classes, --mix, 1 A100, 16 h). A --mix / candidate
energy pass over dit_inverse later (bon-9, mix and rho_f for DiT).

### 2026-12-16 13:50: naming correction for `nopt` (user)
- `nopt` is per-sample noise optimization (DNO / ReNO style). The user: "inference time DSRL is basically equivalent to guidance, not what I was looking for."
- From now on, `nopt` is reported as a guidance-like per-sample optimizer and is never called DSRL.
- Learned noise-delta DSRL (a small CNN trained across samples, as in exp30) is bookmarked as agenda item 5.

Breadth check of guide1 at 13:50 (PSNR gain over unsteered, best k per task):
- DiT, 100 images: best k 6 / 8 / 19 at the three strengths on all three tasks.
- ADM, 47 images: best k 6 / 8-10 / 14-16.
- So the dependence of the best step on strength is the same across sr4, box and deblur, and across both models.

### 2026-12-16 23:25: e32-dit-t2i 2903884 finished (DiT-XL/2, 100 classes, 3 rewards, 20 steps)
Summary: `figures/exp32/dit_t2i/{summary.txt,resolved_variance.txt,dit_*.png}`.
Gains are over the unsteered sample of the same item, n=100.

Best-of-8 gain by step k:

| Reward | k0 | k8 | k12 | k16 | k19 |
|---|---|---|---|---|---|
| aesthetic | .52 | .43 | .36 | .28 | .03 |
| pickscore | 1.14 | 1.01 | .72 | .35 | .05 |
| hps | .034 | .029 | .013 | .007 | .001 |

- Single-step guidance (guide1, strength .05/.15):
  - best at LATE steps for all 3 rewards: aesthetic k18 +.58, pickscore k18 +1.05, hps k18 +.031;
  - at k0-k4: +.01-.13 on pickscore, ~0 on aesthetic;
  - strength .45 hurts at every k.
- Resolved variance tau_var(cond) (k where rho_f = .5): aesthetic 12, hps 12, pickscore 10.
  rho_marg(0) is .38-.52, i.e. 40-50% of the reward variance is fixed by the class alone.
- Mix (best-of-8 at k1, then guide1 .15 at k2), aesthetic: k0+k16 gives +.80.
  - That is above best-of-9 at k0 (+.55) and above guide1 at k16 (+.43).
  - Held-out metrics for that mix: ImageReward +.33, CLIPScore +.53, ConvNeXt class +.035.
  - Held-out metrics for guide1 at k16: ImageReward +.12, CLIPScore -.23.
- Strongest proxy gains:
  - nopt at k16 (aesthetic +1.70, pickscore +2.39), but with CLIPScore -1.05 on aesthetic;
  - all-step guidance .45 (pickscore +2.55).

Against the predictions:
- B1 FAILS (inverted): guidance on the hackable aesthetic reward does almost nothing at k<=2. Its gain and its
  CLIPScore cost (-.46 to -.63) both sit at k16-k19. On DiT, late steps are where a reward gradient can still move the
  image, and also where it hacks.
- B3 HOLDS for all 3 rewards: monotone decay from k0, and held-out metrics are not below base except CLIPScore at
  aesthetic k4 (-.17).
- R1 HOLDS (5 of 6 checks):
  - the best guide1 step (k18) is >= tau_var for all 3 rewards;
  - the step where best-of-N drops below half its k0 gain comes after tau_var for aesthetic (~16.5 vs 12) and pickscore
    (~13.5 vs 10);
  - the one miss is hps (~11 vs 12).
- M2 half FAILS, favourably: mix beats both components on the proxy (holds), and its held-out change is BETTER than
  guide1 alone, not equal. Early selection carries prior-safe gains, and the late gradient adds the proxy on top.
- Cross-model picture so far (DiT inverse + DiT t2i + ADM inverse): selection works best at k0 and decays as the
  variance resolves; gradients work best at or after tau_var. The best gradient step moves later with strength
  (inverse problems) and sits at the last steps for preference rewards.

### 2026-12-17 01:15: e32-adm-inv 2805579 finished (ADM-256, 100 items, sr4 / box / deblur, 20 steps)
Summary: `figures/exp32/adm_inverse/`. PSNR gain over the unsteered sample of the same item, n=100.

Best-of-8 PSNR gain by step k (all 3 tasks):

| k0 | k4 | k8 | k12 | k19 |
|---|---|---|---|---|
| +1.55-1.58 | +1.03-1.08 | +.48-.49 | +.23 | 0 |

Best guide1 step by strength:

| Task | .05 | .15 | .45 |
|---|---|---|---|
| sr4 | k6 (+5.20) | k8 (+8.23) | k14 (+9.62) |
| box | k6 (+3.82) | k10 (+4.51) | k16 (+5.57) |
| deblur | k6 (+5.10) | k8 (+7.27) | k14 (+8.21) |

- guide1 at k0-k2 HURTS at every strength (-1.4 to -3.0 dB).
- All-step guidance .15: +10.9 / +7.3 / +11.1 dB (sr4 / box / deblur).
- nopt is best at k8: +8.6 / +3.4 / +8.0 dB.
- Resolved energy variance: tau_var(cond) = 2 on all 3 tasks (rho_cond .67 at k2, .91 at k4). rho_marg(0) = .55-.60.

Against the predictions:
- The 47-item breadth read is confirmed on 100 items: the best gradient step moves later with strength (k6 -> k8-10 ->
  k14-16).
- R1 HOLDS on ADM:
  - best-of-N falls to half its k0 gain at ~k5, after tau_var = 2;
  - every best guide1 step is >= tau_var.
  - Note that on ADM the energy variance resolves very early (k2) while best-of-N still pays until ~k8.
- M1 FAILS on 2 of 3 tasks. Mix (best-of-8 at k0, then guide .15 at the best k) is below guide1 alone at that k:
  - sr4: +7.70 vs +8.23;
  - deblur: +6.68 vs +7.27;
  - box: +4.45 vs +4.46 at k8. At k12 the mix is +5.05 vs +3.28 for guide1 alone.
  - So the gains do not add: selection at k0 and a well-placed gradient step compete for the same variance on the
    aligned energy.
- M3 HOLDS: mix >= best-of-9 at k0 (+1.6) on all 3 tasks.
- Contrast with DiT t2i (preference rewards): there, the mix beat both components. Mixing helps when the gradient alone
  is weak (late preference-reward guidance, +.4-.6), and does not help when one gradient step already captures most of
  the gain (aligned inverse energy, +4-8 dB).
- [2026-12-17 12:10] Cell I4 launched: SD3.5-M t2i, DrawBench, 100 prompts (n matches DiT t2i), aesthetic / PickScore /
  HPS, --mix, as 2 requeue shards (e32-sd35-t2i-0 3200312, -1 3200335) into runs/sd35_t2i.
  - Predictions: B1-B3, M2 and R1 above. R1 already predicts that tau_var on PickScore / HPS comes earlier for SD3.5
    than for DiT.
  - New, given DiT's result: guide1's best step is again in the last quarter (k >= 15) for all 3 rewards, and best-of-N
    again decays monotonically from k0.
- [2026-12-17 13:40] Requeue backlogged: Slurm's start estimate for the sd35 shards is 16:00. Shard 1 was moved to
  kempner: the pending 3200335 was cancelled and resubmitted with the same args. A100-40GB is fine: the sd35 t2i
  smoke 2788879 passed on one. Shard 0 (3200312) stays on requeue.
- [2026-12-17 17:45] SD3.5 shard 0 (pending 3200312) cancelled to free its slot for exp35 (GR00T DSRL) under the 4-GPU
  cap. It is resubmitted (same args, resumes rows) when a slot frees. Shard 1 runs on kempner.
- [2026-12-18 09:50] **SD3.5-M t2i (cell I4) DONE**: both shards, 100 DrawBench prompts, aesthetic / PickScore / HPS.
  - Summary: figures/exp32/sd35_t2i/ (summary.txt, resolved_variance.txt, one figure per reward). Gains are paired
    over the unsteered sample of the same prompt.
  - Best-of-8 proxy gain by step k:

    | Reward | k0 | k2 | k4 | k8 | k12 | k16 | k19 |
    |---|---|---|---|---|---|---|---|
    | aesthetic | .41 | .35 | .30 | .25 | .17 | .15 | .02 |
    | PickScore | .68 | .56 | .45 | .37 | .23 | .11 | .03 |
    | HPS | .027 | .021 | .018 | .011 | .006 | .002 | .001 |

  - Single-step guidance (guide1): the best step is k18 for all 3 rewards.
    - Gains: aesthetic +.55 (lambda .05), PickScore +.94 (lambda .15), HPS +.030 (lambda .15).
    - At k <= 8, guide1 LOWERS the proxy at every strength and costs held-out ImageReward (up to -2.8). Early
      gradients on SD3.5's blurry x0_hat are harmful.
  - Windowed guidance (guidewin, lambda .15):
    - the late window w16 is best of all methods on PickScore (+2.18) and aesthetic (+1.37);
    - on HPS, w16 gives +.057; the all-step window gives +.044 and the early window w0 hurts.
  - nopt (per-sample noise optimization, guidance-like, not DSRL) is also best at k16: aesthetic +1.71, PickScore +2.20.
  - Mix (best-of-8 at k0 + guide .15 at k16) beats both components on all 3 rewards:
    - aesthetic .50 vs bon .41 / guide .20;
    - PickScore .78 vs .68 / .11;
    - HPS .039 vs .027 / .013.
    - Held-out ImageReward for the PickScore / HPS mix is +.35 / +.33, as large as best-of-8's.
  - tau_var (rho_cond = .5): aesthetic k6, PickScore k4, HPS k4. DiT t2i: 12 / 10 / 12.
- Predictions:
  - B1 FAILS (inverted, as on DiT): early guidance or noise optimization does not raise the aesthetic score, it lowers
    it. k19 guidance keeps 84 % of the best gain, so "k19 changes almost nothing" also fails for guidance. It holds for
    best-of-N (5 %) and renoise.
  - B2 partial: held-out ImageReward moves with the proxy only for late guidance (k >= 14, +.03 to +.09) and for
    selection; intermediate-k guidance hurts it.
  - B3 HOLDS for all 3 rewards: monotone decay from k0, with held-out ImageReward >= 0 at every k.
  - M2 partial: the proxy is above both components (holds). Held-out ImageReward is better than guide1's (+.06 vs
    -.04), so "no better than guide1" fails on that metric.
  - R1 HOLDS on all checks:
    - best-of-N's half-gain step (aesthetic k12, PickScore k10, HPS k8) is after tau_var (6 / 4 / 4);
    - guide1's best step (k18) is after tau_var for all 3;
    - tau_var is earlier for SD3.5 than for DiT on PickScore / HPS (4 vs 10 / 12).
  - New prediction (best guide1 step in the last quarter, best-of-N decays from k0): HOLDS.
- Cross-model picture (DiT t2i, SD3.5 t2i, DiT and ADM inverse):
  - selection works best at k0, gradients work best late (after tau_var);
  - the mix of a k0 selection with a late gradient step is best on preference rewards for both t2i models.
- [2026-12-21 11:45] **Cell I6 launched: `admu` (unconditional pixel ADM-256, DPS's own ImageNet prior)** on both suites,
  matched to adm / DiT: inverse (sr4 / box / deblur, the same 100 val images) and t2i (the same 100 classes, the prompt
  reaching the model only through the reward), --mix, 2 shards each, kempner (4 steering GPUs; the robotics track has
  no cell ready: R3 still needs setup).
  - Out: runs/admu_inverse, runs/admu_t2i.
  - Predictions (written 2026-12-16, unchanged): PX1 (B1-B4 hold), PX2 (noise authority larger without class
    conditioning: admu k0 bon-8 PickScore / CLIP gain > adm's, and its k8 gain >= 50 % of its k0 gain), PX3 (best
    single-step inverse step not earlier than DiT's).
  - Added now, PX4: on the inverse suite, admu's best single-step guide1 k and its tau_var are within 2 steps of
    adm's. The class label does not move the inverse-problem window, because the measurement pins the image.
- [2026-12-21 12:05] I6 timing: admu inverse 10.1-10.6 min / item, t2i 10.8 min / item (A100-40GB). 50 items per shard
  is ~9 h, so all four shards finish around 21:00-21:30, inside their 12 h / 16 h limits.
- [2026-12-21 20:13] **I6 admu INVERSE COMPLETE** (100 val images, shards 4130616 / 4130623;
  figures/exp32/admu_inverse/). The t2i shards are still running.
  - Best single-step guide1 k, admu vs adm. Best by PSNR gain, then best by proxy energy:

    | Task, lam | adm | admu |
    |---|---|---|
    | box .05 / .15 / .45 | k6 / k10 / k16; k6 / k8 / k14 | identical |
    | deblur .05 / .15 / .45 | k6 / k8 / k14; k6 / k8 / k14 | identical |
    | sr4 .05 / .15 / .45 | k6 / k8 / k14; k6 / k8 / k14 | identical |

    - Peak PSNR gains agree within 0.1 dB in every cell (e.g. sr4: adm +5.20 / +8.23 / +9.62, admu +5.11 / +8.19 /
      +9.65).
  - tau_var = 2 on all three tasks for both models. rho_cond at k2 / k4 / k8: admu .62-.63 / .89-.90 / .99.
  - **PX4 HOLDS, exactly:** the same best k in 9 of 9 cells and the same tau_var. The class label does not move the
    inverse-problem window.
  - PX3 for admu follows from adm's (identical best steps).
  - Other admu numbers:
    - bon-8 PSNR +1.3-1.5 at k0-k2, decaying to ~0 by k16. The same shape as adm.
    - nopt best at k8-k12, as on adm.
    - guidewin w4 / all .15 is the best overall (box +5.6 / +6.4).
  - PX2 (t2i noise authority) waits for the t2i shards (~20:30 / ~21:15).
  - Caveat on PX2's first clause (admu k0 bon-8 gain > adm's): there is no full adm t2i run, only the 2-item smoke.
    Only its second clause (admu k8 bon-8 gain >= 50 % of its k0 gain) can be judged from I6 alone. The first needs
    an adm t2i run (2 shards x ~9 h); that is queued behind the exp38 robotics runs.
- [2026-12-21 21:05] **I6 admu T2I COMPLETE** (100 classes, shards 4130624 / 4130627; figures/exp32/admu_t2i/).
  Gains are over the unsteered sample of the same item. The DiT-XL/2 t2i run (class-conditional latent) is the
  available reference.
  - bon-8 selected on PickScore. PickScore gain at k0 / 4 / 8 / 12 / 16:
    - admu: +.99 / +.90 / +.53 / +.31 / +.18;
    - DiT: +1.14 / +1.17 / +1.01 / +.72 / +.35.
  - tau_var (PickScore / HPS / aesthetic):
    - admu 8 / 8 / 14;
    - DiT 10 / 12 (pickscore / hps, exp32 R1).
  - **PX2, second clause, HOLDS narrowly:** admu's k8 bon-8 gain is 54 % of its k0 gain on PickScore and 96 % on
    CLIPScore (limit 50 %).
  - PX2, first clause (vs adm): untestable without an adm t2i run.
  - Against DiT, the idea behind PX2 is not supported. Without class conditioning, admu keeps LESS late selection
    authority than DiT (k8 / k0: 54 % vs 88 %) and has a smaller k0 gain (+.99 vs +1.14). Its PickScore variance is
    resolved earlier (tau_var 8 vs 10). The pixel model commits to its global layout earlier than the latent DiT.
    This is confounded with pixel vs latent space.
  - guide1 on admu:
    - At weak strength (lam .05) the best step is late (k18, PickScore +.93), as on DiT.
    - At lam .45 the best step is k0 (+.44, and +.31 on aesthetic). Strong early gradients do not break the
      unconditional pixel prior; on DiT they hurt (lam .45: -.04 to -.50).
  - On the aesthetic and HPS tasks admu's bon-8 decays from k2-k4 (aesthetic k8 already <= 0), again earlier than DiT.
  - Next for I6 (optional, ~18 GPU-h): adm t2i, for PX2's first clause and to separate class conditioning from pixel
    space. Behind the exp38 robotics runs.

## 2026-12-25 — A10: does the steering window sit at a fixed chain FRACTION when the step count changes?
Every exp32 number is at K = 20 sampling steps, and the paper reports all timing as the chain fraction t/T. That
normalization has never been tested: the whole framing rests on one chain length. User authorized more compute
(2026-12-25); scope is images only (no biology, no new modalities).

- Change: `--K` in `scripts/exp32/run_bench.py` with `grids_for_K()`, which places the k grid, the nopt grid and the
  windows at the SAME chain fractions for any K. Verified: K = 20 reproduces the old KS / NOPT_KS / WINDOWS exactly
  ([0,2,...,18,19]; [0,4,8,12,16,19]; w0/w4/w8/w12/w16 + all). `models.py` threads K into SD35 / DiT / ADM; both
  underlying steerers already took K and call set_timesteps(K), so the schedule is re-spaced, not truncated.
  Added `--no_windows` and `--no_nopt` to keep the scan cheap.
- Cells: DiT PickScore (latent, preference reward, tau_var .50 at K=20 = step 10) and ADM sr4 (pixel, inverse
  problem, tau_var .10 = step 2). They bracket the range of the A9 table.
- Design: K in {10, 50} against the existing K = 20 runs; methods bon-8 and guide1 at lambda_rel .15 only; the same
  100 items, n = 50 of them, same seeds.

- **Prediction A10** (written before the run):
  - (a) **Fraction invariance of selection.** Best-of-8's gain is largest at k = 0 at every K, and the chain fraction
    at which it keeps half its k=0 gain stays within +-.10 of the K = 20 value (DiT PickScore .675, ADM sr4 .285).
    Falsified if either moves by more than .15, or if the half-gain lands at a fixed ABSOLUTE step across K
    (i.e. the fraction scales like 1/K).
  - (b) **Fraction invariance of guidance.** The best single guidance step stays within +-.10 of its K = 20 fraction
    (DiT PickScore .90 = step 18; ADM sr4 .40 = step 8). Falsified if either moves by more than .15.
  - (c) **Per-step strength is not the explanation.** lambda_rel is a per-step size, so a K = 50 chain applies 2.5x
    the total guidance of K = 20 at the same lambda. If (b) holds in fraction but the GAIN at the best step scales
    roughly with K, the step location is schedule-determined and the magnitude is dose-determined; that is the
    expected outcome and is recorded, not predicted as pass/fail.
  - Why it matters either way: if (a) and (b) hold, the paper's t/T normalization is earned and the practical rule
    ("steer noise before tau_var, guidance after") transfers to any step budget. If they fail, the timing claims are
    specific to a 20-step chain and must be stated that way — a real qualification, not a dead end.
  - Unstated choices, PENDING: K in {10, 50}; n = 50 items; one strength (.15); the two cells.
- **Launched** e32-a10 = job 5072524 (kempner_requeue, 4 GPU, 16 h): RUNS "dit|t2i|pickscore|10; dit|t2i|pickscore|50;
  adm|inverse|sr4|10; adm|inverse|sr4|50", N_ITEMS 50, LAM 0.15, `--no_windows --no_nopt`. One process per GPU,
  requeue-safe. Launcher `scripts/exp32/slurm/a10_stepcount.sbatch` (new).

### 2026-12-25 03:50 — A10 interim (K = 10 done, K = 50 partial). Analysis `scripts/exp32/a10_stepcount_table.py`.
Gains paired per item against that item's own unsteered sample, so the K = 20 reference (n = 100) is comparable
with the A10 runs (n = 50). Everything below is in chain fractions k/K.

**DiT PickScore** (n = 50 / 100 / 49):

| K | bon8 best | bon8 half-gain | guide1 .15 best | its gain |
|---|---|---|---|---|
| 10 | f .00 (+1.19) | f .611 | f .80 | +1.03 |
| 20 | f .20 (+1.17; .00 is +1.14, flat) | f .675 | f .90 | +1.05 |
| 50 | f .00 (+1.09) | f .717 | f .90 | +1.01 |

**ADM sr4** (n = 50 / 100 / **18 of 50, incomplete**):

| K | bon8 best | bon8 half-gain | guide1 .15 best | its gain |
|---|---|---|---|---|
| 10 | f .00 (+1.04) | f .302 | f .40 | +8.21 |
| 20 | f .00 (+1.58) | f .284 | f .40 | +8.23 |
| 50 | f .20 (+1.49) [n=18] | f .462 [n=18] | f .50 | +7.63 |

- **A10(a), selection:** HOLDS on DiT. Best-of-8 is best at or flat around f = 0 at every K, and the half-gain
  fraction moves .611 -> .675 -> .717, i.e. within the +-.10 bar of the K = 20 value, and nothing like the 1/K
  scaling a fixed absolute step would give (that would put K = 50's half-gain at f .27). NOT YET JUDGED on ADM:
  its K = 50 cell is at 18 of 50 items, where the half-gain reads .462 against .284 — past the .15 falsification
  bar, but the k0 gain there (+1.04) is still climbing toward the +1.5 of the other two K, so the curve is not
  settled. Decide at n = 50.
- **A10(b), guidance:** HOLDS on both cells so far. The best single guidance step is f .80 / .90 / .90 on DiT and
  f .40 / .40 / .50 on ADM: within +-.10 of the K = 20 fraction everywhere.
- The whole guidance CURVE is fraction-invariant, not only its peak. On ADM it is negative early at every K
  (f 0: -3.01 / -2.99 / -3.53), crosses zero at f ~.20-.30, peaks at f .40-.50, and decays to +2.1-2.5 late.
  On DiT it is ~0 until f .6, then rises to the peak and falls back at the last step.
- The peak guidance gain barely moves with K (DiT +1.03 / +1.05 / +1.01; ADM +8.21 / +8.23 / +7.63), as it should:
  guide1 is a SINGLE step of size lambda_rel*sqrt(D), so its total dose does not depend on K. A10(c) as written
  (dose scaling with K) applies to the window/all-step methods, which this scan does not run; it is not testable
  here and is withdrawn rather than scored.
- Reading, if ADM confirms: the paper's t/T normalization is earned on the image side. The practical rule
  (select early, apply the gradient at or after tau_var) transfers across a 5x change in step budget, so it is a
  statement about the schedule, not about a 20-step chain.

### 2026-12-25 04:45 — **A10 VERDICT: both clauses HOLD.** e32-a10 5072524 COMPLETED, all 4 cells n = 50.

| cell | K | bon8 best f | bon8 k0 gain | half-gain f | guide1 .15 best f | its gain |
|---|---|---|---|---|---|---|
| DiT PickScore | 10 | .00 | +1.19 ± .12 | **.611** | **.80** | +1.03 ± .07 |
| | 20 | .20 | +1.14 ± .10 | **.675** | **.90** | +1.05 ± .05 |
| | 50 | .00 | +1.06 ± .13 | **.727** | **.90** | +0.99 ± .06 |
| ADM sr4 (dB) | 10 | .00 | +1.04 ± .15 | **.302** | **.40** | +8.21 ± .26 |
| | 20 | .00 | +1.58 ± .15 | **.284** | **.40** | +8.23 ± .28 |
| | 50 | .10 | +1.38 ± .19 | **.357** | **.50** | +7.22 ± .22 |

- **A10(a) HOLDS.** Half-gain fractions stay within ±.10 of the K = 20 value in both cells: DiT .611 / .675 / .727
  (max deviation .064), ADM .302 / .284 / .357 (max .073). The n = 18 interim at 03:50 read ADM K50 at .462, past
  the bar; at n = 50 it is .357. The interim was unsettled, as flagged — the full sample decides it.
  - The fixed-ABSOLUTE-step alternative is excluded by a wide margin: it predicts the K = 50 half-gain at
    13.5/50 = .27 (DiT) and 5.7/50 = .11 (ADM), against the measured .727 and .357.
- **A10(b) HOLDS.** Best guidance fraction: DiT .80 / .90 / .90, ADM .40 / .40 / .50. Max deviation .10, none past
  the .15 bar; every move is one grid point.
- **Correction to the prediction's wording.** (a) said bon8's gain is "largest at k = 0 at every K". Strictly it is
  not: DiT K20 peaks at f .20 and ADM K50 at f .10. Both are within one se of their own k0 value
  (+1.17 ± .09 vs +1.14 ± .10; +1.46 ± .12 vs +1.38 ± .19). The accurate claim, which the data do support, is that
  selection is best over a FLAT PLATEAU in the first ~20 % of the chain at every K, and falls monotonically after.
- **A10(c) withdrawn, not scored:** ill-posed as written. guide1 is a single step of size lambda_rel*sqrt(D), so its
  dose does not depend on K; the near-constant peak gains confirm it. Dose scaling applies to the window methods,
  which this scan did not run.
- **Honest limit: the TIMING transfers, the MAGNITUDE does not.** On ADM, bon8 at k0 is +1.04 ± .15 dB at K = 10
  against +1.58 ± .15 at K = 20 (~2.5 se apart): a coarser chain leaves less residual variance for resampling to
  exploit. Report the window as transferable and the gain as something to remeasure per budget.
- Snippet written: `report/paper/snippets/image_stepcount.tex` (table tab:image_stepcount + proposed paragraph;
  no \multirow, since the draft does not load that package).

### 2026-12-25 06:05 — A11 prediction: is the steering window a chain fraction across STATE DIMENSION too?
A10 showed the window is a fraction of the chain, not a step index, under a 5x change in step budget. The
companion axis the user named (conditioning / noise schedule / task / modality / **dimensionality**) is the state
dimension. Our cross-family numbers cannot answer it: ADM (3x256x256 = 196,608 dims, half-gain at .28) against
DiT (4x32x32 = 4,096 dims, half-gain at .68) differ in family, schedule and task at the same time.

**Design.** One model, one schedule, one task, one reward; only the dimension moves. SD3.5-Medium, DrawBench
prompts, PickScore, K = 20 rectified-flow Euler, CFG 4.5, lam_rel .15, Best-of-8 and one guidance step, gains
paired per prompt against that prompt's own unsteered sample. Generation resolution 512 (the existing exp32 run),
768 and 1024 px, i.e. latent 16 x (res/8)^2 = **65,536 / 147,456 / 262,144** dims, a 4x span.
- The scheduler's timestep shift is held at its 512 default; SD3's resolution-dependent shifting is deliberately
  NOT used, because it would move the noise schedule with the dimension and confound exactly what we separate.
- Guidance strength is relative (lam = lam_rel * sqrt(D) in run_bench), so the dose is the same fraction of the
  latent norm at every resolution; this is dose-matched by construction, unlike A10(c), which was ill-posed.
- 512 is SD3.5-M's lower supported resolution and 1024 its native one, so neither point is outside the model's
  trained range; this is why the test uses SD3.5 rather than DiT or ADM, each of which has one trained resolution.

**Prediction A11** (fractions t/T; 512 reference from the A9 table, n = 100; new cells n = 50):
- (a) **Selection timing is dimension-invariant.** The Best-of-8 half-gain fraction at 768 and 1024 is within
  +-.10 of the 512 value (8.6/20 = .43). Falsified if either deviates by more than .10 and the deviations are
  ordered by dimension.
- (b) **Guidance timing is dimension-invariant.** The best single guidance step stays at .90 +- one grid point
  (.10) at both resolutions (512: step 18 of 20). Falsified by a move of more than .10.
- (c) **Magnitude is not.** The Best-of-8 gain at t = 0 is SMALLER at 1024 than at 512 (512: +0.68 PickScore),
  because 8 candidates cover a 4x larger noise space less well. Falsified if the 1024 gain is >= the 512 gain
  within 1 se. This is the dimensional analogue of A10's "timing transfers, magnitude does not".
- Reasoning: tau_var is a property of the conditional-variance curve of the objective, which is set by what the
  prompt leaves undetermined, not by how many coordinates encode it. (a) + (b) + A10 together would say the window
  sits at a fixed chain fraction under both the step budget and the state dimension, within a family.
- A result where (a) and (b) fail would be the more interesting one: it would mean the prescription has to be
  restated per resolution, and would put a question mark over every cross-model comparison in the paper.

**Unstated choices, PENDING (user):** holding the scheduler shift fixed rather than using SD3's resolution-dependent
shift; 768 and 1024 as the two added points; n = 50 against the 512 reference's n = 100; PickScore only (not
aesthetic or HPS); reusing the existing 512 run rather than re-running it at n = 50 (A10's K = 20 check showed the
reuse is exact once steps are divided by K).

**Code.** `scripts/exp32/run_bench.py --res` (new, SD3.5 only) threaded to `models.py` `SD35(res=...)` and
`load_model(..., res=...)`; DiT and ADM assert res is None (one trained resolution each). The latent shape becomes
(16, res/8, res/8), so D, the noise draws and the guidance dose all follow. `scripts/exp32/slurm/a11_dimension.sbatch`
(new, one resolution per 1-GPU job). `ast.parse` and `bash -n` pass.

**Launched 06:10.** `e32-a11-768` = job 5102112 and `e32-a11-1024` = job 5102173, kempner_requeue, 1 GPU each
(6 h / 12 h), `--export=ALL,RES=<res>,N_ITEMS=50,LAM=0.15`. Separate 1-GPU jobs rather than one 2-GPU pack so they
backfill sooner and the cheap cell is not held by the expensive one. Steering budget after this: 4 jobs of 6
(2 robot DSRL on kempner, these 2 on requeue). Analysis will extend `scripts/exp32/a10_stepcount_table.py`, whose
paired-gain and half-point code is resolution-agnostic.

### 2026-12-25 07:00 — A11 interim (NOT scored): guidance timing is dimension-invariant, selection timing may not be
Analysis: `scripts/exp32/a11_dimension_table.py` (new) on `scripts/exp32/bench_tables.py` (new). The reader,
paired-gain and half-point code moved out of `a10_stepcount_table.py` into `bench_tables.py` so A10 and A11 are
two configurations of one printer; **A10 re-run after the move reproduces its published table digit for digit**
(DiT half-gain .611 / .675 / .727, ADM .302 / .284 / .357, best guidance fractions .80 / .90 / .90 and
.40 / .40 / .50).

**Correction found by that re-run.** The A10 verdict entry and `image_stepcount.tex` said ADM's guidance gain at
t = 0 runs "-3.53 / -2.99 / -2.64" and "$-3.5$ to $-2.6$ dB". The K = 10 value is **-3.01**, not -3.53; the true
range is -3.0 to -2.6. Transcription error on my side, not a data change. The snippet is fixed. Nothing else moves:
the sign, the ordering and the conclusion (negative at t = 0 at every K) are unchanged.

**A11 interim**, 512 px n = 100 (the existing benchmark), 768 px n = 49, **1024 px n = 27 of 50**:

| res | latent dims | bon8 best f | bon8 gain at t=0 | bon8 half-gain f | best guide f | its gain |
|---|---|---|---|---|---|---|
| 512 | 65,536 | .00 | +0.68 +- .06 | **.431** | .90 | +0.94 +- .07 |
| 768 | 147,456 | .00 | +0.90 +- .12 | **.358** | .90 | +0.94 +- .09 |
| 1024 | 262,144 | .00 | +0.71 +- .08 | **.168** (n = 27) | .90 | +0.71 +- .09 |

- **A11(b) HOLDS, and cleanly.** The best single guidance step is step 18 of 20, f = .90, at all three resolutions,
  and the whole guidance curve keeps its shape: negative and flat early (-3.2 to -2.6 at f = 0), crossing zero
  between f .70 and .80, peaking at .90, falling back at .95. A 4x change in state dimension does not move it.
- **A11(a) is in trouble and is NOT scored yet.** The half-gain fraction falls monotonically with dimension,
  .431 -> .358 -> .168, and the 1024 deviation (.263) is far outside the +-.10 bar the prediction set. That is the
  prediction's explicit falsifier (deviation > .10 AND ordered by dimension). But 1024 is at n = 27 of 50, and A10
  taught this exact lesson one night ago: its ADM K = 50 cell read .462 at n = 18 (outside the bar) and settled at
  .357 (inside) at n = 50. **Unsettled until n = 50.** The 768 cell, nearly complete at n = 49, deviates by .073,
  inside the bar.
- **A11(c) also looks wrong, same caveat.** It predicted the selection gain at t = 0 would shrink with dimension;
  measured .68 / .90 / .71, which is not monotone and puts 1024 level with 512. If this holds at n = 50, the
  honest statement is that the selection MAGNITUDE is roughly dimension-independent here, unlike its behaviour
  across step counts (A10), where it changed by 50 %.
- If (a) survives to n = 50, the reading is not "the fraction rule fails" but something sharper and worth the
  paper: the two method families scale differently. Guidance timing is set by when the clean estimate becomes
  informative, which is a property of the schedule and holds per fraction. Selection timing is set by when the
  REWARD's variance resolves, and at higher resolution a larger share of the state is fine detail that PickScore
  does not score, so the reward-relevant variance can resolve earlier in the chain even though the pixels do not.
  That is checkable in the same runs through tau_var (rho_cond) rather than by argument, and would be the next step.
- Job note: `e32-a11-768` (5102112) was PREEMPTED on requeue and restarted on another node at 06:46; it skipped
  its 45 finished items in under a minute and resumed at item 46, which is the resume path working as designed.

### 2026-12-25 07:30 — A11: the 768 cell is final; a first look at the mechanism (tau_var), which does NOT line up
`e32-a11-768` (5102112) COMPLETED, n = 50. `e32-a11-1024` (5102173) was preempted at item 37 and is requeued with
BeginTime 07:28:58; it resumes from its shard CSV, so no work is lost.

| res | dims | bon8 gain at t=0 | bon8 half-gain f | best guide f | guide gain | n |
|---|---|---|---|---|---|---|
| 512 | 65,536 | +0.68 +- .06 | .431 | .90 | +0.94 +- .07 | 100 |
| 768 | 147,456 | +0.87 +- .12 | **.363** | .90 | +0.96 +- .09 | **50, final** |
| 1024 | 262,144 | +0.71 +- .09 | .226 | .90 | +0.71 +- .09 | 38, interim |

- **A11(b) HOLDS at 768 with the full sample** (best guidance step 18 of 20, f = .90, gain +0.96 against 512's
  +0.94). Third resolution still interim but sitting on the same f = .90.
- **A11(a) HOLDS at 768**: half-gain .363 against 512's .431, a deviation of .068, inside the +-.10 bar.
- **1024 is still the open cell.** Its half-gain has climbed with the sample, .168 (n = 27) -> .226 (n = 38), the
  same direction A10's ADM K = 50 cell moved before settling inside its bar. It needs .331 or later to come inside
  the bar at n = 50; that is a large move from .226, but the cell is not scored until it is complete.
- **A11(c) looks falsified**, pending 1024: the selection gain at t = 0 is .68 / .87 / .71, not the monotone decline
  predicted. 768's +0.87 is 1.4 se above 512's +0.68, so if anything the middle resolution is the strongest.

**Mechanism check (new, `scripts/exp32/a11_tau_var.py`).** The explanation I floated at 07:00 was that at higher
resolution more of the state is fine detail PickScore does not score, so the reward's conditional variance resolves
earlier in the chain and selection loses its edge sooner. That is testable without new compute: rho_cond(k), the
share of the reward's conditional variance already resolved at step k, comes from the 8 candidate energies stored
in every bon-8 row (the same quantity `summarize.py` writes; recomputed here in stdlib so it runs on the login
node). Crossing of rho_cond = .5, linearly interpolated, as a chain fraction:

| res | rho_cond at f = .10 | tau_var (interpolated) | bon8 half-gain f |
|---|---|---|---|
| 512 | .240 | .184 | .431 |
| 768 | .324 | **.242** | .363 |
| 1024 | .546 | **.092** | .226 (interim) |

- **The mechanism is NOT supported across all three points.** It predicts tau_var and the half-gain move together.
  They do at 1024 (both much earlier: reward variance is already .55 resolved at a tenth of the chain, against .24
  at 512). They move in OPPOSITE directions at 768: tau_var is LATER than 512's (.242 vs .184) while the half-gain
  is EARLIER (.363 vs .431).
- So one of three things is true, and I am not yet choosing between them: (i) the 768 cell is noisy at n = 50 --
  tau_var is a first-crossing statistic and its rho curve dips at f = .20 (.447) between neighbours at .324 and
  .573, which looks like sampling noise; (ii) the half-gain and tau_var genuinely decouple, and the earlier claim
  in `image_methods_timing.tex` that selection decays "as the objective's variance resolves" is weaker than
  written; (iii) dimension is not the operative variable and something else about 768 is.
- Recorded as a negative result for the proposed mechanism, not as support. The next move is decided by the 1024
  cell: if its half-gain lands outside the bar AND its tau_var stays at ~.09, the pair of extremes supports the
  mechanism and 768 is the odd point; if 1024 comes back inside the bar, A11(a) simply holds and no mechanism is
  needed. Either way the interpretation waits for n = 50 rather than being written now.

### 2026-12-25 08:25 — A11 at full sample: (b) HOLDS, (c) not supported, (a) UNRESOLVED (my bar was too fine)
All three cells at n = 50 (512 px is the existing benchmark run, n = 100). `e32-a11-1024` 5102173 DONE.

| res | dims | bon8 gain at t=0 | bon8 half-gain f | best guide f | guide gain |
|---|---|---|---|---|---|
| 512 | 65,536 | +0.68 +- .06 | .431 | .90 | +0.94 +- .07 |
| 768 | 147,456 | +0.87 +- .12 | .363 | .90 | +0.96 +- .09 |
| 1024 | 262,144 | +0.81 +- .10 | .273 | .90 | +0.78 +- .10 |

- **A11(b) HOLDS, cleanly.** The best single guidance step is step 18 of 20 (f = .90) at all three resolutions, and
  the whole curve keeps its shape: about -2.6 to -3.5 at f = 0, rising monotonically, crossing zero between f .70
  and .80, peaking at .90, falling at .95. A 4x change in state dimension does not move guidance timing at all.
- **A11(c) NOT SUPPORTED.** It predicted the selection gain at t = 0 would shrink with dimension. Measured
  .68 / .87 / .81: 1024 is +0.13 ABOVE 512 (difference se .117, about 1.1 se), so there is no decrease, and the
  data also exclude a large one. The dimensional analogue of A10's "magnitude does not transfer" is simply false
  here; magnitude is roughly flat in dimension while it moved 50 % across step counts.
- **A11(a): UNRESOLVED, and the fault is in the prediction, not the data.** The point estimates are ordered by
  dimension (.431 / .363 / .273) and the 1024 deviation (.158) is outside the +-.10 bar I pre-registered, which
  would read as falsified. But the half-gain point is an interpolated statistic of a whole curve, and I set that
  bar without knowing its sampling error. A 2000-resample item bootstrap (`scripts/exp32/half_gain_bootstrap.py`,
  new; items are the unit because the gains are paired per item):

  | cell | half-gain f | 95 % CI |
  |---|---|---|
  | 512 px, n = 100 | .431 | [.328, .506] |
  | 768 px, n = 50 | .363 | [.302, .419] |
  | 1024 px, n = 50 | .273 | **[.181, .452]** |

  The 1024 interval is +-.14 wide and CONTAINS the 512 value. The test cannot see an effect the size of the bar it
  was given: **the pre-registered +-.10 bar is finer than n = 50 resolves for this statistic.** Scoring it either
  way would be reading noise. Recorded as unresolved; see the extension below.
  (This is also why the interim readings drifted .168 -> .226 -> .273 as n grew, exactly as A10's ADM K = 50 cell
  drifted .462 -> .357. Both are the same statistic finding its feet, not a trend.)

**Retroactive check of A10 with the same bootstrap.** A10's clauses were scored against the same +-.10 bar, so
they need the same treatment:

| A10 cell | half-gain f | 95 % CI |
|---|---|---|
| DiT K=10 | .611 | [.556, .694] |
| DiT K=20 | .675 | [.638, .722] |
| DiT K=50 | .727 | [.672, .789] |
| ADM K=10 | .302 | [.214, .379] |
| ADM K=20 | .284 | [.238, .344] |
| ADM K=50 | .357 | [.289, .454] |

- **A10's headline survives untouched**, because it never rested on the +-.10 bar: the fixed-step alternative
  predicts .27 (DiT) and .11 (ADM) at K = 50 against measured .727 [.672, .789] and .357 [.289, .454]. Both
  excluded by far more than the intervals are wide. That is the claim in `image_stepcount.tex`.
- **One honest addition for that snippet.** On DiT the point estimates drift monotonically later with K
  (.611 / .675 / .727), and the K = 10 and K = 50 intervals barely touch. So the fraction is not perfectly
  invariant in K either: there is a small systematic drift of about +.06 per 2.5x in K, at the edge of what the
  data resolve. It does not change the conclusion (a step index would need a drift ten times larger and in the
  other direction) but the snippet should say "nearly invariant, with a small drift" rather than "invariant".
  ADM shows no resolved drift. Note the two drifts point OPPOSITE ways: later with more steps, earlier with more
  dimensions, which is a further reason not to read either as a single underlying scale.

**Mechanism (tau_var) at full sample**, interpolated crossing of rho_cond = .5: 512 .184, 768 .242, 1024 .092.
Still not monotone in dimension, so the "the reward resolves earlier at higher resolution" story is supported at
1024 (rho_cond .543 at a tenth of the chain against .240 at 512) and contradicted at 768. Left as a negative
result; it should not be written into the paper on three points.

**A11b: the extension that would settle (a).** To separate .431 from .273 the intervals have to be about half as
wide, which needs ~4x the items. Launching three cells at n = 200, all with the SAME reduced grid (base, bon-8,
guide1 at .15), which also removes the one asymmetry in A11: the 512 reference came from the full benchmark run
rather than from a matched one.
- 768 and 1024 extend their existing directories in place (run_bench skips the 50 finished items), so only 150 new
  items each.
- 512 goes to a NEW directory `a11_sd35_pickscore_res512` rather than extending the benchmark run: adding
  reduced-grid items to `runs/sd35_t2i` would change the n behind the already-written A9 table while leaving its
  window and nopt columns at n = 100. The benchmark run is left exactly as it is.
- **Prediction A11b** (same bar, now with a statistic that can carry it): at n = 200 the 1024 px half-gain
  fraction and its 95 % interval lie entirely below .331 (= .431 - .10), and the three point estimates stay
  ordered by dimension. Falsified if the 1024 interval still contains .431, or if the ordering breaks.
  A11b is a power fix, not a new question: (b) and (c) are already settled and are not re-scored.

### 2026-12-25 10:35 — scheduling correction: the move to kempner was the wrong call
At 10:05 I moved the 1024 px cell off kempner_requeue to escape repeated preemption. It landed on an A100-40GB and
ran at **4.3 min/item** against the **2.5 min/item** it had been getting. Checking the partitions explains it: the
`kempner` partition is entirely A100-40GB, while the H100 and H200 nodes sit on `kempner_requeue`. Non-preemptible
hardware here IS the slow hardware, so the move cost more than the preemptions it avoided -- 8.2 h of remaining work
against 4.8 h, which would not have fit the job's wall clock.
Reversed: cancelled my own 5143202, resubmitted as `e32-a11b-1024h` 5146178 on kempner_requeue with
`--constraint=cc9.0` (H100/H200, still not a single-model pin). It resumes from item 85 of 200.
Rule for next time: before moving a job to kempner for stability, check that partition's GPU types; preemption on
fast hardware with a working resume path beats a guaranteed slot on hardware that is 1.7x slower.
Progress at 10:35: 512 px 133/200, 768 px 116/200, 1024 px 85/200.

### 2026-12-25 11:05 — A11b interim power check (not a result)
Bootstrap on the partial A11b data, to find out whether n = 200 will actually resolve the question before spending
three more hours on it. Not scored; the cells are at 153 / 125 / 87 of 200.

| cell | n | half-gain f | 95 % CI | width |
|---|---|---|---|---|
| 512 px, benchmark run | 100 | .431 | [.328, .506] | .178 |
| 512 px, matched grid | 153 | .454 | [.374, .530] | .156 |
| 768 px | 125 | .376 | [.336, .440] | .104 |
| 1024 px | 87 | .299 | [.240, .451] | .211 |

- **The protocol change is clean.** The new matched-grid 512 cell gives .454 against the benchmark run's .431, well
  inside either interval, so dropping the window and nopt arms does not move the number. That removes the one
  asymmetry A11 had.
- **n = 200 should just barely resolve it.** Widths scale about as 1/sqrt(n): projecting, 1024 lands near
  [.23, .37] and 512 near [.39, .52]. Those separate, but by about .02. If the point estimates drift together the
  answer will still be "unresolved", and that is the answer I will report rather than stretching the sample again.
- The 1024 interval is wide AND asymmetric (long upper tail) because the first-crossing statistic jumps when the
  gain curve is flat near the half level. I checked an alternative with lower variance -- retention,
  gain(f) / gain(0) at a fixed fraction -- on the n = 50 data: at f = .30 it reads .60 / .62 / .46 and at f = .50
  .41 / .36 / .36, so it does not separate the cells cleanly either, and 768 sits above 512 in one of them.
  Recorded because I looked at it; NOT substituted for the pre-registered statistic, which would be fishing. The
  half-gain point stays the primary read.

### 2026-12-25 12:05 — A11b: 512 px complete; the 1024 estimate has walked back INSIDE the bar
`e32-a11b-512` finished at n = 200. Current state:

| cell | n | half-gain f | 95 % CI | deviation from 512 |
|---|---|---|---|---|
| 512 px | **200, final** | .427 | [.346, .508] | -- |
| 768 px | 151 | .374 | [.335, .424] | .053 |
| 1024 px | 101 | .338 | [.263, .428] | **.089** |

- **512 is stable under the protocol change and the sample increase**: .431 at n = 100 on the old benchmark grid,
  .427 at n = 200 on the matched grid. The reference is solid.
- **The 1024 estimate has risen monotonically with sample size**: .168 (n = 27), .226 (38), .273 (50), .299 (87),
  **.338 (101)**. At n = 50 it was .158 below 512 and outside the +-.10 bar; it is now .089 below and INSIDE it.
  Had I scored this at n = 50 I would have published a falsification that the data were already walking away from.
- Still not scored. The cell runs to n = 200.

**Is the half-gain statistic biased early at small n?** The obvious explanation for that monotone climb is a
downward bias: a first-crossing statistic can be tripped early by noise in the curve, which would make every
n = 50 cell in A10 and A11 read earlier than the truth. Tested directly on the only cell measured at n = 200, by
subsampling it (`scripts/exp32/half_gain_bias.py`, new):

| subsample n | median | mean | bias vs full sample | 5th-95th |
|---|---|---|---|---|
| 25 | .414 | .420 | -.007 | .260-.601 |
| 50 | .431 | .427 | +.000 | .294-.537 |
| 100 | .425 | .426 | -.001 | .361-.501 |
| 150 | .427 | .427 | +.000 | .387-.469 |

- **No bias at any sample size.** The hypothesis is wrong and is recorded as such. The statistic is unbiased but
  wide: at n = 50 its 5th-95th range spans .24 of the chain, which is the whole effect we are trying to measure.
- Consequence for A10: its n = 50 cells are NOT systematically early, so the DiT drift with K (.611 / .675 / .727)
  is not an artefact of sample size. It stays as written in `image_stepcount.tex`.
- Consequence for A11: the 1024 climb is an unbiased estimator wandering, which is exactly why the n = 50 reading
  should not have been scored and why A11b was the right call rather than a way of fishing for a nicer answer.

### 2026-12-25 13:05 — A11's settled halves written up; selection MAGNITUDE is flat in dimension
At the larger samples now available (512 px n = 200, 768 px n = 180, 1024 px n = 117) the two settled clauses are
much cleaner than they were at n = 50:

| res | guide at t=0 | zero crossing | best guide f | gain there | **bon8 gain at t=0** |
|---|---|---|---|---|---|
| 512 | -2.61 | .70-.80 | .90 | +0.935 +- .042 | **+0.722 +- .047** |
| 768 | -2.95 | .70-.80 | .90 | +0.945 +- .047 | **+0.697 +- .047** |
| 1024 | -2.91 | .70-.80 | .90 | +0.808 +- .057 | **+0.734 +- .055** |

- **Guidance timing is dimension-invariant on every feature of the curve**, not just the peak: same best step
  (18 of 20), same sign at t = 0, same zero crossing. Only the peak magnitude declines mildly at 1024 (2 se).
- **Selection magnitude is flat**: .722 / .697 / .734, all within one standard error of each other across a 4x
  change in dimension. At n = 50 these read .68 / .87 / .81 and I noted 768 as 1.4 se above 512; with 2-3x the
  items that apparent difference is gone. One more instance of the same lesson -- n = 50 is simply not enough for
  this benchmark, whatever the statistic.
- A11(c) is therefore not just unsupported but **cleanly contradicted**: the selection gain does not shrink with
  dimension. The reason the prediction was wrong is worth stating: eight candidates do cover a 262k-dimensional
  space far worse than a 65k-dimensional one, but PickScore responds to a low-dimensional property of the image,
  so the effective search space is not the latent.

Written up as `report/paper/snippets/image_dimension.tex` (table `tab:image_dimension` + proposed text). The
snippet carries an explicit DO-NOT-MERGE note: the selection-timing row is left blank until A11b finishes at
n = 200, because that estimate has moved from .273 (n = 50) to .338 (n = 101) and any number taken from the
partial sample would be noise.

### 2026-12-25 13:40 — the small step-count drift shows up in BOTH modalities, in the same direction
Checking `vla_window.tex`'s step-count claim against its source (exp38 F1, 12-23 05:50) turned up a connection
neither note had made.

**Robots (exp38 F1, toaster, authority midpoint).** Injecting at step k of a K-step sampler, the step where the
noise still controls half the executed-chunk variance:

| sampler | midpoint in step index | midpoint in chain fraction t |
|---|---|---|
| K = 5 | 2.5 | .49 |
| K = 10 | 4.5 | .55 |
| K = 20 | 8.8 | .56 |

**Images (A10, DiT + PickScore, best-of-8 half-gain fraction).** .611 (K = 10) -> .675 (K = 20) -> .727 (K = 50).

Both are the same shape of result: the step INDEX moves with K while the FRACTION is nearly fixed, and in both
there is a small residual drift to LATER fractions as K grows -- about +.07 over a 4x change in K on the robot,
+.12 over a 5x change on the image model. Two different models, two different modalities, two different
quantities (action variance against a learned preference reward), same direction and comparable size.
This is worth a sentence in the paper, because it means the "nearly, not exactly, invariant" qualifier I added to
`image_stepcount.tex` this morning is not an image-side quirk: it is the same qualifier the robot section needs.

The exp38 note attributes the robot drift to a discretization effect -- the injected noise replaces the noise of
ONE step, whose share of the remaining stochasticity depends on how coarse the steps are. That explanation may or
may not carry to best-of-N on an image reward, and I am NOT asserting that it does: our best-of-N re-noises one
step too, but the quantity being halved is a reward gain rather than an action variance, and exp38's own
companion measurement (total authority vz(0) growing .91 -> 1.58 with K) does not obviously line up with the
one-step-share argument. Recorded as an open mechanism, with the empirical parallel stated plainly.
Action: when the robot and image sections are merged, state the drift once, in both, rather than claiming exact
fraction invariance in either.

### 2026-12-25 14:05 — A11b: 768 px complete and EQUAL to 512; the dimension ordering has dissolved
`e32-a11b-768` finished at n = 200.

| cell | n | half-gain f | 95 % CI | at n = 50 |
|---|---|---|---|---|
| 512 px | 200 | **.427** | [.346, .508] | .431 (n = 100) |
| 768 px | **200** | **.427** | [.379, .484] | .363 |
| 1024 px | 141 | .376 | [.296, .449] | .273 |

- **512 and 768 are identical to three decimals** at full sample, after reading .431 and .363 at n = 50-100.
- The 1024 estimate has continued to climb: .273 (n = 50) -> .299 (87) -> .338 (101) -> **.376 (141)**. Its
  deviation from the reference is now .051, half the +-.10 bar.
- **The ordering by dimension that looked so convincing this morning (.431 / .363 / .273) has dissolved entirely.**
  Every cell has moved toward the same value as its sample grew, and the two that are finished agree exactly.
  Barring a reversal in the last 59 items, A11(a) will be scored as HOLDING: selection timing is invariant to a 4x
  change in state dimension, as guidance timing and selection magnitude already are.
- Still not scored; 1024 runs to n = 200 (about 2.5 h).

**What this cost and what it bought.** The n = 50 reading was a clean, ordered, mechanistically plausible
falsification -- and it was noise. Three things kept it out of the paper: a bootstrap interval on the statistic
rather than a bare point estimate; a pre-registered bar that I checked against that interval instead of against
the point; and the rule that an interim is never scored. The extension cost about 11 GPU-hours. Publishing
"selection timing depends on dimension" and having it fail to replicate would have cost considerably more.

### 2026-12-25 16:00 — A12 prediction: the conditioning axis, from data we already have
The user's framing for this paper is "conditioning vs noise schedule vs task vs modality vs dimensionality". We
have measured the schedule (A10, step count), the dimension (A11) and the task and modality throughout. The
**conditioning** axis has been sitting in the original benchmark unexamined: `runs/adm_inverse` and
`runs/adm_t2i` are ADM's **class-conditional** checkpoint and `runs/admu_inverse` and `runs/admu_t2i` its
**unconditional** one, at the same 256 px, the same K = 20, the same k grid, the same items, the same five
tasks (sr4, deblur, box, pickscore, aesthetic) and the same rewards. The only difference between the two columns
is whether the denoiser sees an ImageNet class label. No new compute is needed.

Why it is worth asking. The two readings of our results make opposite predictions here:
- **"The window is where the conditioning has not yet pinned the sample down."** Then removing the condition
  should push the window LATER: an unconditional chain still has semantic content to decide further along, so
  the noise keeps its authority for a larger fraction of the chain.
- **"The window is a property of the chain itself"** (what A10 and A11 have been saying: the half-gain fraction
  barely moves when the step count changes by 5x or the dimension by 4x). Then conditioning should not move it
  either, and the explanation for where the window sits has to be the schedule's own noise level, not the
  information the model is given.

**Prediction A12 (written before running the table):** removing the condition moves the best-of-8 half-gain
point LATER by at least $0.05$ of the chain in at least 3 of the 5 tasks, and in no task earlier by more than
$0.05$. **Falsified** if the shift is within $\pm 0.03$ in at least 3 of 5 tasks (the invariance reading wins),
or if 3 or more tasks move EARLIER by more than $0.05$ (the opposite sign).
Scored on the half-gain fraction, the same statistic as A10 and A11, with the same item bootstrap for intervals
where the shift is near the bar. Script: `scripts/exp32/a12_conditioning_table.py`.

### 2026-12-25 16:10 — A12 VERDICT: FALSIFIED. Conditioning does not move the window (weak test, see below)
`scripts/exp32/a12_conditioning_table.py`, best-of-8 half-gain point as a chain fraction, K = 20, n = 100 each:

| task | class-conditional | unconditional | shift |
|---|---|---|---|
| sr4 | f = 0.284 | f = 0.286 | +0.002 |
| deblur | f = 0.286 | f = 0.286 | +0.000 |
| box | f = 0.279 | f = 0.285 | +0.006 |

All three shifts are inside $\pm 0.03$, which is the falsifier I wrote down: **the invariance reading wins and
the "conditioning pins the sample down" reading loses on this test.** The agreement goes well beyond the
summary statistic -- the whole paired-gain curve is the same model to model (bon-8 at f = 0, .1, .2, .3:
+1.58 / +1.41 / +1.08 / +0.74 conditional against +1.51 / +1.35 / +1.06 / +0.71 unconditional), and so is the
guidance curve (best single step at f = 0.40 for both, +8.23 against +8.19; sign change between f = 0.20 and
0.30 for both).

**The conditioning is real and correctly matched.** `run_bench` gives the conditional ADM the **true ImageNet
class of each target image** (`cond: r["class"]`, run_bench l.158), and the two columns are different
checkpoints (`256x256_diffusion.pt` vs `256x256_diffusion_uncond.pt`), not one model with the label blanked.

**But this is a weak test, and I am recording it as one rather than claiming more than it carries.** The class
label barely changes the OUTCOME either: selection buys +1.58 vs +1.51 PSNR, a difference of about 0.07 dB. A
knob that does not move the result cannot be expected to move the result's timing, so the clean part of this
finding is narrow: *on a task where conditioning contributes little, removing it changes neither how much
steering buys nor when.* The t2i half (pickscore, aesthetic) cannot settle the stronger version: the
class-conditional `adm_t2i` run has no best-of-N rows.

The axis is still worth a real test, and the dial for it is **conditioning strength**, not presence: DiT runs at
CFG 2.0 and SD3.5 at CFG 4.5, and CFG is exactly "how hard the condition pulls". Prediction A13 below.

### 2026-12-25 16:20 — A13 prediction: conditioning STRENGTH (CFG scale), the dial A12 was missing
A12 removed the condition and nothing moved, but on a task where the condition barely helped either. The honest
follow-up is a dial rather than a switch: classifier-free guidance scale is literally "how hard the condition
pulls the sample", and SD3.5-Medium's velocity is $v_\text{uncond} + s\,(v_\text{cond} - v_\text{uncond})$
(`scripts/exp31/run_sd35_steering.py` l.136), so $s$ is a clean knob on exactly the quantity A12 could only
toggle. $s = 1$ is the conditional model with no amplification; the release default is $4.5$.

Setup: SD3.5-Medium, 512 px, K = 20, PickScore on the same DrawBench prompts, the same reduced grid (base,
bon-8, guide1 at relative strength .15), n = 200 -- identical in every respect to the A11 512 px cell, which
supplies the $s = 4.5$ point for free. New cells at $s = 1.0,\ 2.5,\ 7.0,\ 9.0$. Measured cost of that cell:
22 min, so four cells is about 1.5 h on one GPU. `--cfg` is plumbed through `run_bench.py` -> `models.py` ->
`SD35Steerer` exactly as `--res` was for A11; nothing else about the chain changes.

**Prediction A13 (written before launch).** If the window is where the conditioning has not yet pinned the
sample down, pulling harder should pin it sooner: the best-of-8 half-gain fraction should move EARLIER as $s$
rises, monotonically over the five points, with the $s = 1$ to $s = 9$ difference at least $0.08$ of the chain.
**Falsified** if the $s = 1$ to $s = 9$ difference is under $0.04$ (a third axis on which the window does not
move, which would be a result in its own right), or if the ordering is reversed (later with more guidance).
Intervals from the same item bootstrap as A10 / A11; the call is made on the end points, with the middle
points reported as the monotonicity check.

Standing caveat for whatever comes out: CFG changes image quality as well as conditioning strength, so a shift
here would be evidence that *something about how committed the sample is* sets the timing, not specifically
the conditioning. The no-shift outcome is the cleaner one to interpret, and it is the one the first three axes
(step count, dimension, condition present/absent) point to.

### 2026-12-25 16:35 — A11 COMPLETE. (a) HOLDS, (b) HOLDS, (c) CONTRADICTED, A11b FALSIFIED
The 1024 px cell finished at n = 200 (its log's final-segment elapsed reads 222.7 min, but that is one segment of a job preempted several times; the per-item rate measured on an H100 was 2.4 min). All three cells are now matched -- same reduced
grid, same n, same prompts and reward -- so the table below has no asymmetry left in it:

| res | latent dim | n | bon-8 gain at t=0 | half-gain fraction | 95 % CI | best guidance step |
|---|---|---|---|---|---|---|
| 512 px | 65,536 | 200 | $+0.72 \pm .05$ | **0.427** | [0.346, 0.508] | f = 0.90, $+0.94 \pm .04$ |
| 768 px | 147,456 | 200 | $+0.72 \pm .05$ | **0.427** | [0.379, 0.484] | f = 0.90, $+0.93 \pm .04$ |
| 1024 px | 262,144 | 200 | $+0.76 \pm .05$ | **0.368** | [0.322, 0.416] | f = 0.90, $+0.90 \pm .04$ |

Cross-check: the original benchmark run at 512 px (n = 100, FULL grid including windows and nopt) gives 0.431.
The matched reduced-grid cell gives 0.427, so dropping those arms changed nothing.

**Scored against what was written down.**
- **A11(a) HOLDS.** "The best-of-8 half-gain fraction at 768 and 1024 is within $\pm.10$ of the 512 value."
  Deviations are $0.000$ and $-0.059$. Both inside the bar, and the second is the only one that is nonzero.
- **A11(b) HOLDS.** "The best single guidance step stays at $.90 \pm .10$." It is exactly $0.90$ at all three,
  with peak gains $+0.94 / +0.93 / +0.90$.
- **A11(c) CONTRADICTED.** I predicted the $t=0$ selection gain would be SMALLER at 1024 because 8 candidates
  cover a 4x larger noise space less well. It is $+0.72 / +0.72 / +0.76$ -- flat, and if anything larger at
  1024. The falsifier ("1024 gain $\ge$ 512 gain within 1 se") is met.
- **A11b FALSIFIED.** It predicted the 1024 interval would lie entirely below $.331$ and the three points would
  stay ordered by dimension. The interval is $[0.322, 0.416]$, and 512 and 768 are equal to three decimals, so
  the ordering clause fails outright.

**Is the 1024 drift real?** New in `half_gain_bootstrap.py`: a PAIRED bootstrap. The cells share items, so
resampling the shared items once and recomputing both curves on the same draw removes the item variance they
have in common -- a much tighter test than comparing two separate intervals.
```
   768 px - 1024 px: +0.059  95% CI [-0.009, +0.133]  contains 0  (n=200 shared items)
   512 px - 1024 px: +0.058  95% CI [-0.038, +0.150]  contains 0
   512 px -  768 px: -0.001  95% CI [-0.098, +0.088]  contains 0
```
So even paired, the 1024 shift does not clear zero. The honest statement is **"no resolved shift across 4x the
latent dimension, with a hint of an earlier window at 1024 that n = 200 cannot separate from zero"** -- not
"the window moves earlier in higher dimension".

**Why (c) failing matters more than it looks.** The reason I gave for predicting it -- 8 candidates cover a 4x
larger space less well -- is the standard intuition, and it is wrong here because **PickScore responds to a
low-dimensional property of the image** (what it depicts, roughly how it is composed). The latent is 262,144
numbers; the reward cares about a handful of directions in it. So the effective search space is set by the
reward, not by the state, and that is also why (a) holds: neither the amount of search needed nor its timing
tracks the nominal dimension.

**Where A11 leaves the paper.** Three axes now tested, all with pre-registered predictions:

| axis | varied by | half-gain fraction |
|---|---|---|
| step count K (A10) | 5x (10 -> 50) | drifts LATER, $+0.06$ per $2.5\times$ on DiT; $0.28$--$0.36$ on ADM |
| state dimension (A11) | 4x (65k -> 262k) | $0.427 / 0.427 / 0.368$, no resolved shift |
| conditioning present (A12) | on / off | $0.284 / 0.286 / 0.279$ vs $0.286 / 0.286 / 0.285$, no shift |

The step count is the one axis that moves it, and even there the drift is small next to the spread between
tasks (ADM's inverse problems sit at $0.28$, DiT's reward task at $0.68$ -- a factor of two). **The task, not
the chain's size or shape, is what sets where the window is.** That is the sentence the image section should
lead with, and A13 (conditioning strength) is the last axis that could overturn it.
*(AMENDED 18:25. That bolded sentence is WITHDRAWN. The comparison behind it was ADM's inverse tasks against
DiT's reward task, which changes the model and the task at once. A14 separated them over all 18 cells: task and
model contribute about equally, and the window decomposes additively into a model term and an objective term.
The three perturbation results above are unaffected -- only the explanation I hung on them was wrong.)*

### 2026-12-25 17:00 — A13 sizing correction, and a measurement rule I should have applied
`e32-a13-cfg` 5213530 was submitted with a 3 h wall clock on the basis that the identical 512 px A11 cell took
"22 min for n = 200". **That 22 min was a RESUMED job.** Reading its log through instead of its tail shows the
truth: the first pass reached item 30 at 18.3 min, was preempted, and the second pass walked item 1..30 in
0.3 min because `run_bench` skips rows already in the shard CSV. The real cost is **0.60 min/item, about 2 h per
cell**, which the new A13 cell independently confirms (item 30 at 18.1 min). Four cells is ~8 h, not 1.5 h.

Rule for next time: **take a per-item rate from a stretch of the log, never a job's total elapsed time**, because
every exp32 job on `kempner_requeue` has been preempted at least once and a resumed job's elapsed time measures
only the remainder.

**Design change, and it is an improvement rather than a retreat.** Cancelled my own 5213530 and resubmitted as
`e32-a13-cfg-ends` 5218067 with **the two end points only, CFG 1.0 and 9.0, n = 200, 6 h**. The prediction is
scored on the end points ("the call is made on the end points, with the middle points reported as the
monotonicity check"), and the 4.5 midpoint already exists as the A11 512 px cell at the same n. So the end points
answer the question in ~4 h instead of ~8, and $s = 2.5$ and $7.0$ are worth running only if the end points
move. If they do not, the monotonicity of a flat line is not a finding.
Nothing is wasted: the CFG 1.0 cell keeps its 30 finished items and the new job resumes into them.

### 2026-12-25 18:05 — A14 prediction: is it the task or the model that sets where the window is?
A10, A11 and A12 all say the same thing from different directions: perturbing the chain (step count, state
dimension, conditioning) barely moves the half-gain fraction. What I have been asserting in their wake -- "the
task, not the chain, sets the window" -- is so far an impression from three numbers noticed in passing, not a
measurement. The benchmark already has every cell needed to make it one: five models or checkpoints
(DiT-XL/2, SD3.5-M, ADM class-conditional, ADM unconditional, and the resolution/step-count variants) across
seven tasks (pickscore, aesthetic, hps, sr4, deblur, box, and the reward variants).

**Prediction A14 (written before the survey):** laying out the best-of-8 half-gain fraction for every
(model, task) cell we have, **the spread ACROSS TASKS within one model is larger than the spread ACROSS MODELS
within one task** -- concretely, the median within-model range across tasks exceeds the median within-task range
across models by at least a factor of 1.5. **Falsified** if the two are within a factor of 1.5 of each other, or
if the within-task range is the larger one, either of which would mean the window is a property of the model (or
of the model-task pair) and the prescription cannot be stated per task.

Known tension, recorded now so it cannot be waved away later: the three pickscore cells I have already seen read
0.675 (DiT), 0.427 (SD3.5) and 0.431 (ADM unconditional). That is a 0.25 within-task range, which is larger than
the 1024 px dimension effect and larger than anything A10-A12 produced -- so the prediction is genuinely at risk,
and DiT is the cell to look at hardest. Script: `scripts/exp32/half_gain_survey.py`.

### 2026-12-25 18:25 — A14 VERDICT: FALSIFIED, and the replacement is better than what I predicted
`scripts/exp32/half_gain_survey.py`, best-of-8 half-gain fraction at K = 20, every cell the benchmark has:

| model | box | sr4 | deblur | hps | pickscore | aesthetic |
|---|---|---|---|---|---|---|
| DiT-XL/2 256 | 0.439 | 0.444 | 0.445 | 0.542 | 0.675 | 0.817 |
| SD3.5-M 512 | -- | -- | -- | 0.331 | 0.431 | 0.528 |
| ADM 256 cond | 0.279 | 0.284 | 0.286 | -- | -- | -- |
| ADM 256 uncond | 0.285 | 0.286 | 0.286 | 0.306 | 0.431 | 0.534 |

**FALSIFIED.** Median within-model range across tasks 0.223, median within-task range across models 0.198,
ratio **1.12** against the 1.5 I required. Task and model matter about equally, so "the task sets the window"
-- which I had written into the A11 verdict three hours ago on the strength of three numbers -- is wrong as
stated and is withdrawn.

**What the table actually shows, which I did not predict.** The task ordering is IDENTICAL in every model:
the three pixel inverse problems first and nearly on top of each other, then hps, then pickscore, then
aesthetic. Models differ by what looks like a constant offset. Fitting that directly,
$f(\text{model},\text{task}) = \mu + a_\text{model} + b_\text{task}$:

```
mu = 0.424
model offsets  SD3.5-M -0.087,  ADM uncond -0.069,  ADM cond -0.048,  DiT-XL/2 +0.137
task effects   box -0.096, sr4 -0.092, deblur -0.092 | hps -0.024 | pickscore +0.095 | aesthetic +0.209
residuals      rms 0.022, max 0.047   (total spread across cells: 0.537)
```
**Leave-one-cell-out: the additive fit predicts a held-out cell to within 0.036 on average (max 0.090), against
0.123 for a grand-mean predictor.** So the structure generalizes; it is not 9 parameters absorbing 18 numbers.

**The statement this supports.** Where the steering window sits decomposes, to within about 0.05 of the chain,
into a model term and an objective term that simply add. Neither alone is the answer, which is why A14 failed,
and the decomposition is a more useful thing to tell a practitioner than either: measure the window once per
model and once per objective, and you can predict the pair you have not run.

**And the objective term is interpretable, in the direction the rest of the paper argues.**
- The three inverse problems agree to 0.007 within every model, although they are different degradations
  (4x downsampling, deblurring, box inpainting). What they share is that the objective is consistency with a
  FIXED OBSERVATION, which the coarse structure of the sample settles early.
- The preference rewards come later and in order of how global they are: hps (-0.024), pickscore (+0.095),
  aesthetic (+0.209). Aesthetic is the one that depends least on what the image depicts and most on how it
  looks, and it is the latest by a wide margin.
- ADM conditional and unconditional sit 0.021 apart, the smallest gap in the model column -- an independent
  confirmation of A12 from a completely different arrangement of the same data.

**Caveats, recorded rather than buried.** 18 cells, 4 models, 6 tasks, with missing cells (ADM conditional has
no t2i best-of-N rows, SD3.5 no inverse suite); the leave-one-out test is what carries the claim, not the
residuals. Every cell is one model at one resolution and one K, so the model offset absorbs architecture,
pixel-vs-latent space, guidance scale and training data all at once -- it says the offset exists and is stable,
not what causes it. A13 (guidance scale) tests one of those four candidates directly.

### 2026-12-25 19:10 — A15 prediction: does the objective term have a mechanism?
A14 says the half-gain fraction is a model offset plus an objective effect, with the objectives ordered
inverse problems (-0.09) < hps (-0.02) < pickscore (+0.10) < aesthetic (+0.21) in every model. That is a
description. The obvious mechanism is that an objective's window sits where the objective is still undetermined
by the partially denoised sample -- i.e. that the ordering is the ordering of how fast each reward's conditional
variance resolves along the chain.

We already have that quantity. Each bon-8 row stores the 8 candidates' energies, so
rho_cond(k) = 1 - E_items[Var(E | x_k)] / E_items[Var(E | x_0)] is computable for every cell with no new compute
(`a11_tau_var.py`, stdlib). tau_var = the first k with rho_cond >= 0.5, as a chain fraction.

**I have to record that this explanation already failed once.** On 12-25 07:30 I proposed tau_var as the
mechanism for the A11 dimension effect; it fit 1024 and was contradicted at 768, and I logged it as a negative
result and kept it out of the paper. This is the same quantity tested on a DIFFERENT axis -- across objectives
rather than across resolutions -- so it is a new test, not a second attempt at the old one, but the prior is
worse than it would be if I had not already tried.

**Prediction A15 (written before running it):** over all 18 (model, task) cells, the half-gain fraction and
tau_var, both as chain fractions, have Spearman correlation **>= 0.7**, and within each model tau_var reproduces
the objective ordering A14 found. **Falsified** if Spearman < 0.4, or if the ordering fails in half or more of
the models. Between 0.4 and 0.7 is "related but not the mechanism", which I will report as such rather than
rounding up. Script: `scripts/exp32/tau_var_survey.py`.

### 2026-12-25 19:25 — A15 VERDICT: FALSIFIED on the criterion as written, and the honest reading is "strong predictor, not the mechanism"
`scripts/exp32/tau_var_survey.py`, 15 cells that have both quantities:

| model | task | half-gain $f$ | $\tau_\text{var}$ |
|---|---|---|---|
| ADM cond | box / deblur / sr4 | .279 / .286 / .284 | .074 / .074 / .075 |
| ADM uncond | box / deblur / sr4 | .285 / .286 / .286 | .079 / .079 / .080 |
| ADM uncond | hps / pickscore / aesthetic | .306 / .431 / .534 | .362 / .391 / .605 |
| SD3.5-M | hps / pickscore / aesthetic | .331 / .431 / .528 | .153 / .184 / .253 |
| DiT-XL/2 | hps / pickscore / aesthetic | .542 / .675 / .817 | .506 / .492 / .527 |

**Spearman(half-gain, tau_var) = 0.925**, far above the 0.70 I required. **But the ordering clause fails in
2 of the 4 models, which is "half or more", so by the criterion I wrote down A15 is FALSIFIED.** I am scoring
it that way rather than quietly dropping the clause.

**What is actually going on, separating the two failures.**
- **ADM conditional "fails" over a range of 0.007.** Its three half-gain values are .279 / .286 / .284 and its
  three tau_var values .074 / .074 / .075. Neither quantity resolves an ordering there, so the mismatch is
  noise being compared with noise. This failure is not evidence against anything.
- **DiT genuinely fails.** Across its three reward tasks the half-gain fraction spans .542 -> .817 while
  tau_var is flat at .49--.53. On the one model where the objective effect is largest, the proposed mechanism
  does not move at all.

**Removing the model offset, which is what the claim is actually about.** A15 is a claim about the OBJECTIVE
term, so the right test centres both quantities within each model:
```
all 15 cells, centred within model        Spearman 0.754
the 9 reward cells only, centred          Spearman 0.600
```
So the relationship survives removing the model offset, and then weakens when the easy contrast (inverse
problems against reward tasks) is taken away. 0.600 is squarely in the band I pre-registered as "related but
not the mechanism".

**And tau_var is systematically EARLY.** Every cell has tau_var below its half-gain fraction, by a lot in the
ADM inverse cells (.075 against .283). The reward's variance is more than half resolved long before selection
has lost half its advantage -- so even where the two track each other, they are not the same event, and
tau_var cannot be offered as a definition of the window.

**Unexpected, and worth more than the prediction was.** The model MEANS of the two quantities are in the same
rank order and move together: half .283 / .355 / .430 / .678 against tau .074 / .266 / .197 / .508 for ADM
cond / ADM uncond / SD3.5 / DiT. So tau_var tracks part of the MODEL offset as well as part of the objective
effect -- which is not what a mechanism for one term alone would do, and is a hint that both terms of A14's
decomposition share a common cause rather than being independent.

**Status for the paper.** This is the second time a tau_var explanation has come up short (the first was the
A11 dimension axis on 12-25 07:30). It goes in the log and stays out of the paper as a mechanism. What can be
said in the paper, if anything, is the weaker and defensible version: the objective ordering is *correlated*
with how fast the objective's conditional variance resolves, strongly across families and weakly within them,
and DiT is a counterexample to any stronger claim. A14's decomposition does not depend on it.

### 2026-12-25 19:40 — A13 first end point complete (CFG 1.0); not scored until CFG 9.0 lands
`a13_sd35_pickscore_cfg1.0` finished at n = 200. Against the CFG 4.5 cell at the same n, same grid, same prompts:

| | half-gain $f$ | gain at $t=0$ | gain at $f=0.5$ | at $f=0.9$ |
|---|---|---|---|---|
| CFG 1.0 | **0.456** | $+1.30$ | $+0.59$ | $+0.11$ |
| CFG 4.5 | **0.427** | $+0.72$ | $+0.32$ | $+0.06$ |

**Timing: +0.029, a sixth of the 0.08 the prediction needs, and in the predicted direction.** CFG 9.0 decides
it; if it comes in near 0.42 the prediction is falsified and conditioning strength joins step count, dimension
and conditioning presence as an axis the window ignores.

**Magnitude: nearly double.** Selection at $t=0$ buys $+1.30$ at CFG 1.0 against $+0.72$ at CFG 4.5, and the
ratio holds along the whole curve (1.8x at $f=0$, 1.8x at $f=0.5$, 1.8x at $f=0.9$). This is the first knob in
the image experiments that moves the magnitude by a large factor, and it moves it *uniformly* -- the curve is
scaled, not reshaped. That is a cleaner version of the "timing transfers, magnitude does not" split than A10
gave, and it has an obvious reading: a weakly guided model leaves more PickScore on the table, so there is more
for selection to recover, but WHEN that headroom is available does not change.
Worth saying plainly because it cuts against a natural objection to the whole paper -- that a timing result
might be an artefact of how much room a particular setup leaves for improvement. Here the room changes by 1.8x
and the timing moves by 0.03.

### 2026-12-25 21:20 — A13 interim at n = 176: the CFG 9.0 cell is far earlier, and this would be the first axis that moves the window
NOT SCORED -- the cell has 24 items left. Recording it now so the reading is on the page before the final number.

| | half-gain $f$ | gain at $t=0$ |
|---|---|---|
| CFG 1.0 (n=200) | 0.456 | $+1.30$ |
| CFG 4.5 (n=200) | 0.427 | $+0.72$ |
| CFG 9.0 (n=176) | **0.212** | $+0.79$ |

If that survives to n = 200 with its interval, the end-point difference is 0.244 against the 0.08 the
prediction asks for, monotone and in the predicted direction, and **A13 HOLDS** -- making conditioning STRENGTH
the first axis in these experiments that clearly moves the window, against step count, state dimension and
conditioning presence, which do not.

Two things to be careful about when it is scored, written now rather than after seeing the number:
1. **Is it an artefact of CFG 9.0 being a degraded sampler?** The $t=0$ gain is $+0.79$, essentially the same as
   CFG 4.5's $+0.72$, so selection has the same headroom to work with; what changed is how fast that headroom
   decays along the chain, not how much there is. That is the right shape for a real timing effect, and it is
   the opposite of the CFG 1.0 cell, where the headroom changed (1.8x) and the timing did not.
2. **It does NOT explain A14's model offset, and I should not claim it does.** Across models the offsets run
   DiT (CFG 2.0) $+0.137$, ADM (unguided) $-0.05/-0.07$, SD3.5 (CFG 4.5) $-0.087$. If guidance strength set the
   offset, unguided ADM would be the latest of the three and it is among the earliest. So guidance strength
   moves the window WITHIN a model without accounting for the differences BETWEEN models -- a real effect and a
   genuinely separate one. Any temptation to merge the two stories should be resisted at the point of writing.

### 2026-12-25 21:40 -- A13 VERDICT: conditioning strength moves the window (HOLDS)

All three cells now at n=200 (CFG 9.0 finished in job 5218067). `half_gain_bootstrap.py` group
"A13 SD3.5 / PickScore, K=20, 512 px, by CFG scale"; item bootstrap B=2000; the CFG 4.5 cell is the
A11 512 px cell, same grid and items.

| CFG scale | n | best-of-8 gain at t=0 | half-gain fraction | 95% CI |
|---|---|---|---|---|
| 1.0 (no guidance) | 200 | +1.30 | 0.456 | [0.393, 0.515] |
| 4.5 (default)     | 200 | +0.72 | 0.427 | [0.348, 0.513] |
| 9.0               | 200 | +0.79 | 0.218 | [0.088, 0.255] |

Paired bootstrap (shared items resampled once, both curves recomputed):

- CFG 1.0 - CFG 9.0: **+0.238** [+0.166, +0.402] -- excludes 0
- CFG 4.5 - CFG 9.0: **+0.208** [+0.130, +0.395] -- excludes 0
- CFG 1.0 - CFG 4.5: +0.029 [-0.065, +0.126] -- contains 0

**Scored against the prediction written at 16:20 before launch**: "the best-of-8 half-gain fraction
should move EARLIER as s rises, monotonically over the five points, with the s=1 to s=9 difference at
least 0.08 of the chain. Falsified if the difference is under 0.04 ... or if the ordering is reversed."
The end-point difference is 0.238, three times the bar, in the predicted direction, and the three
points are ordered 0.456 > 0.427 > 0.218. **A13 HOLDS.**

Honest qualification: the monotonicity is carried entirely by the high end. The 1.0 -> 4.5 step is
+0.029 with an interval that contains 0, so on this evidence the window is *flat* from no guidance to
the default scale and then moves sharply earlier by 9.0. I am not claiming a smooth monotone trend; the
claim the data supports is "strong guidance pins the sample early, weak and default guidance do not
differ". The 2.5 and 7.0 cells conditioned on the end points moving would locate the knee, but the
knee's position is not needed for the paper's claim and each cell costs ~2 h.

Two cautions, written at 21:20 before the final number was read, both survive:

1. **Not a degraded-sampler artefact.** The headroom at t=0 is unchanged across scales (+0.79 at 9.0 vs
   +0.72 at 4.5); only the decay along the chain changed. At CFG 1.0 the gain is ~1.8x the CFG 4.5 gain
   at *every* point of the curve -- the curve is scaled, not reshaped -- so "more guidance leaves less
   to gain" does not explain the shift either.
2. **It does NOT explain A14's model offsets.** If conditioning strength set the model offset, the
   unguided ADM would have the latest window of the four models; it has one of the earliest
   (offset -0.069 vs DiT +0.137). The two stories stay separate at the point of writing.

**Where this leaves the four axes.** Dimensionality (A11): no effect, falsified. Conditioning
present/absent (A12): no effect, falsified, and independently confirmed by the additive fit putting ADM
cond and uncond 0.021 apart. Model vs task (A14): both matter and add, with task the larger term
(spread 0.305 vs 0.224) -- "model vs task" as a contest is falsified, the additive decomposition
replaces it. Conditioning STRENGTH (A13): the one knob so far that clearly moves the window.

### 2026-12-26 01:30 -- A12 + A13 written up: `report/paper/snippets/image_conditioning.tex`

The A13 result is the only axis that moved the window, so it needs to reach the paper rather than sit
in this log. New snippet pairs it with A12 in one table, because they are the two halves of the same
question and the literature usually conflates them: **conditioning present or absent** (ADM
class-conditional vs unconditional, three tasks, shifts within 0.03) against **conditioning strength**
(SD3.5-M, CFG 1.0 / 4.5 / 9.0, half-gain 0.456 / 0.427 / 0.218).

Everything the verdict entry established is carried into the snippet as comments so it cannot drift:
the paired intervals, the fact that the monotonicity is carried by the strong end alone (CFG 1.0 vs
4.5 contains zero), the proposed text phrased as "strong guidance closes the window early" rather than
as a smooth trend, and both pre-written objections -- the headroom answer (+0.79 vs +0.72 at $t=0$;
the CFG 1.0 curve is scaled 1.8x at every point, not reshaped) and the warning not to merge A13 with
A14's model offsets.

`MERGE.md` updated: the snippet is listed, the stale "subsumes the conditioning result" note on
`image_window_decomposition` is removed (A12 and A13 are now their own table), and the open layout
question now reads five tables for one section with a recommendation -- `image_window_decomposition`
and `image_conditioning` state results, `image_stepcount` and `image_dimension` are robustness checks
that both report nothing moved and read naturally as an appendix pair.

### 2026-12-26 02:00 -- PREDICTION A16 (written before launch): the noise schedule, and what it decides

The axis list the user gave is conditioning / noise schedule / task / modality / dimensionality. Four are
answered (A10 step count, A11 dimension, A12+A13 conditioning, A14 model vs task). **The noise schedule has
never been varied**: A11 deliberately FROZE the timestep shift at its 512 px default so that the dimension
test would not be confounded by it. This is the missing cell, and it happens to be the one that decides
between two readings of everything above.

**The two hypotheses.** Every result so far is quoted as a chain FRACTION t/T. Under one reading the window
really lives at a fraction of the chain (H_time); under the other it lives at a NOISE LEVEL, and the
fraction is only a proxy that happens to work because every model so far shares a schedule (H_noise). No
experiment run so far separates them -- not even A10, since changing the step count at a fixed shift leaves
the fraction-to-sigma map almost unchanged. Changing the shift breaks the map apart.

SD3.5's flow-matching schedule is sigma = s*u / (1 + (s-1)*u) over K linearly spaced u, with the released
s = 3.0. The measured half-gain fraction at s = 3.0 is 0.427, which sits at **sigma = 0.786**. Holding that
sigma fixed and re-reading it through the other two schedules:

| shift s | H_time predicts | H_noise predicts |
|---|---|---|
| 1.0 | 0.427 | **0.204** |
| 3.0 (released, measured) | 0.427 | 0.427 |
| 6.0 | 0.427 | **0.589** |

The two predictions are 0.22 and 0.16 apart, against a bootstrap half-width of about 0.08, so one cell at
each end separates them.

**Pre-registered scoring.** H_noise is CONFIRMED if both end cells land within 0.10 of 0.204 and 0.589 and
the ordering is s=1 < s=3 < s=6. H_time is CONFIRMED if both land within 0.10 of 0.427 and the s=1 to s=6
difference is under 0.08. Anything else -- the window moving in the predicted direction but by less than
half the predicted amount, say -- is recorded as a PARTIAL result and described as such, not rounded to
whichever hypothesis it is nearer. **I predict H_noise**, because A13 showed the window responds to how
fast the sample is pinned down, and the schedule controls exactly that.

**Why this matters for the paper regardless of which way it falls.** If H_noise holds, every table's
"chain fraction" should be relabelled as a noise level, the prescription becomes schedule-independent
("intervene while sigma is above ~0.8"), and A14's model offsets get a candidate explanation (different
models ship different schedules). If H_time holds, the fraction is the right unit after all and the
prescription stays as written, which is a cleaner story but a weaker one.

Implementation: `--shift` added to `run_bench.py` and to `models.py`'s SD3.5 wrapper, which re-derives the
schedule AFTER constructing exp31's steerer so that exp31's released code is untouched. Cells: s = 1.0 and
s = 6.0, n = 200, everything else identical to the A11 512 px cell (CFG 4.5, PickScore, same prompts, same
reduced grid). ~2 h per cell.

### 2026-12-26 02:35 -- A16 re-sized: 1.08 min/item on an A100, not 0.60

The A16 job's own log gives 27.0 min at item 25, i.e. **1.08 min per item** -- 1.8x the 0.60 min/item
measured for the identical A13 cells. The difference is the GPU: A13 ran under `--constraint=cc9.0`
(H100/H200), A16 was submitted with `cc9.0|cc8.0` after the queue wait and landed on an A100. At
1.08 min/item a 200-item cell takes 3.6 h, so two cells never fit the 5.5 h walltime.

Cancelled my own job after 29 minutes and resubmitted as two single-cell jobs, `e32-a16-s1.0` 5332601
and `e32-a16-s6.0` 5332605, which run in parallel and need ~3.6 h each. `run_bench` skips items already
in `results_shard0.csv`, so the 25 finished shift-1.0 items carry over and nothing was wasted but the
model load.

**Rule extended.** The 12-25 rule was "take a per-item rate from a stretch of the log, never a job's
total elapsed time". Add: **a rate is only valid for the GPU it was measured on.** An A100 is ~1.8x an
H100 on this workload, which is the difference between a job that fits its walltime and one that does
not. Either pin the constraint to the GPU the estimate came from, or size the walltime for the slowest
GPU the constraint admits. I did neither here.

### 2026-12-26 03:10 -- A16 sanity check: the shift really is changing the sampler

Before trusting a null result later, I checked that the knob does anything at all. Item 0 (prompt
category "Colors"), base PickScore, same seed and same prompt in all three cells:

```
shift 1.0   21.521
shift 3.0   21.967   (the A11 512 px cell, released default)
shift 6.0   21.889
```

Three different numbers, so the schedule is genuinely being re-derived; had the wrapper's edit been a
no-op these would be identical. The ordering is also what the schedule predicts: shift 1.0 spends the
fewest steps at high noise and loses a little quality, while 6.0 stays near the default.

That quality difference is worth one sentence in the write-up but does not threaten the measurement:
the half-gain fraction is normalized within each cell by that cell's OWN gain at $t=0$, so a cell being
slightly worse overall does not move it mechanically. As in A13 I will report each cell's $t=0$ gain
next to its half-gain fraction so a reader can see the headroom directly.

The A16 cells and their paired differences are already wired into `half_gain_bootstrap.py`, so scoring
is one command when the cells finish (~06:15). Rates: 1.04 and 1.07 min/item, both as re-estimated.

### 2026-12-26 06:15 -- A16 VERDICT: the window is at a NOISE LEVEL, not a chain fraction (H_noise CONFIRMED)

Both cells finished at n = 200. Scored against the predictions written at 02:00, before launch.

| timestep shift | H_time predicted | H_noise predicted | **measured** | 95% CI |
|---|---|---|---|---|
| 1.0 | 0.427 | 0.204 | **0.263** | [0.220, 0.307] |
| 3.0 (released) | 0.427 | 0.427 | 0.427 | [0.348, 0.513] |
| 6.0 | 0.427 | 0.589 | **0.588** | [0.497, 0.651] |

Paired bootstrap over the shared items: shift 1.0 - 6.0 = **-0.326** [-0.391, -0.237]; 1.0 - 3.0 =
-0.164 [-0.245, -0.080]; 3.0 - 6.0 = -0.162 [-0.233, -0.077]. All three exclude zero.

**Scoring.** The rule was: H_noise confirmed if both end cells land within 0.10 of 0.204 and 0.589 with
the ordering 1.0 < 3.0 < 6.0; H_time confirmed if both land within 0.10 of 0.427 with an end-to-end
difference under 0.08. Measured errors against H_noise are **0.059 and 0.001**; the ordering holds; the
end-to-end difference is 0.326, four times the threshold that would have falsified movement.
**H_noise is CONFIRMED and H_time is falsified.** The shift = 6.0 cell landed on its prediction to one
part in a thousand, which I did not expect and is worth stating plainly rather than smoothing over.

**The same numbers read as noise levels**, which is the form the paper should use:

| shift | half-gain chain fraction | sigma there |
|---|---|---|
| 1.0 | 0.263 | 0.723 |
| 3.0 | 0.427 | 0.786 |
| 6.0 | 0.588 | 0.787 |

The chain fraction moves by 0.33 across the three schedules; the noise level at which the window closes
moves by 0.06. Had the window been at a fixed fraction (0.427), the corresponding sigmas would have been
0.551 / 0.786 / 0.880 -- a spread of 0.33 in the other variable. The invariant is sigma.

**Not perfect, and I am not going to round it off.** The shift = 1.0 cell closes at sigma 0.723 against
0.787 for the other two -- about 1.2 steps of that chain early, and its 0.059 deviation in fraction,
while inside the pre-registered tolerance, is the one real residual. Two readings are available and I
cannot separate them with this data: either the invariant is approximately-but-not-exactly a noise
level, or shift 1.0 (which no one ships) is far enough from the trained schedule that the model is
slightly off-distribution. Worth one sentence of honesty in the paper, not a third cell.

**What this changes.**

1. **Every timing number in the paper should carry its noise level, not only its chain fraction.** The
   prescription becomes schedule-independent: intervene while sigma is above about 0.75, which is a
   statement a reader can apply to a sampler we never tested. "Intervene in the first 40 % of the
   chain" is only true for schedules like the ones we ran.
2. **A14's model offsets now have a candidate cause.** DiT, ADM and SD3.5 ship different noise
   schedules, so their different half-gain FRACTIONS may be one half-gain SNR seen through three
   parameterizations. That is testable with no GPU at all -- the schedules are analytic -- and is the
   next thing to do: map every A14 cell to its log-SNR and see whether the model term collapses. If it
   does, the decomposition simplifies from "a model term plus a task term" to "a task term, plus
   whatever schedule the model ships".
3. **A13 (guidance strength) is NOT explained away by this.** Its three cells share one schedule, so
   the CFG effect moves the sigma at which the window closes -- a genuinely separate factor from the
   schedule's reparameterization of time. The two results compose: the schedule says WHERE a given
   sigma falls in the chain, the guidance says WHICH sigma matters.
4. **A10 and A11 are unaffected**: both held the schedule fixed, which is exactly why A11 froze the
   timestep shift. That decision, made to avoid a confound, is what makes this cell interpretable.

### 2026-12-26 06:50 -- A17: the schedule does NOT explain A14's model offsets (negative, no GPU)

The A16 verdict said the model offsets "now have a candidate cause" -- different models ship different
schedules -- and that mapping every A14 cell to log-SNR would test it without a GPU.
`scripts/exp32/a17_logsnr_recode.py` does that, with the schedules read out of the code that produced
the cells rather than assumed.

| fit | model spread | task spread | model/task | residual rms |
|---|---|---|---|---|
| A14 as published (chain fraction) | 0.224 | 0.305 | 0.73 | 0.022 of 0.537 |
| A14 re-expressed (log-SNR, nats) | 2.362 | 3.357 | 0.70 | 0.251 of 3.36 |

**The model term does not collapse: 0.73 -> 0.70, which is nothing.** The additive structure survives
the change of variable about equally well in both units, and the models stay as far apart as they were.

**The reason was visible in the code and I should have checked it before writing "candidate cause".**
DiT-XL/2 and both ADM checkpoints use the *identical* schedule -- diffusers `DDIMScheduler`, linear
betas 1e-4 .. 0.02, 1000 train steps, K = 20 leading spacing -- confirmed from DiT's
`scheduler_config.json` and ADM's explicit constructor in `models.py`. Two of the three offsets
therefore *could not* have been a schedule artefact under any re-expression, and only SD3.5 was ever in
play. A one-minute read of the constructors would have told me the test could at best explain part of
the gap. The test was still worth running -- it puts a number on it -- but the framing in the 06:15
entry was overconfident and is corrected here.

**This narrows the A16 claim, and the narrower claim is the one that goes in the paper.** Both results
are true and they are about different things:

- **Within a model** (A16): change the schedule and the window stays at the same noise level while its
  chain fraction moves by 0.33. sigma is the invariant.
- **Across models** (A17): the noise level ITSELF differs by model. On PickScore, DiT's window closes
  at log-SNR -0.17 and unguided ADM's at -2.69, on the same schedule.

So "intervene while sigma is above about 0.75" is a **per-model** prescription, not a universal
constant: the right way to state it is that a model has one window expressed in noise, which transfers
across schedules and step counts but must be measured once for that model. My status note last tick
said it was schedule-independent, which is right, and implied it was model-independent, which this
shows it is not.

**One more thing this kills.** DiT runs at CFG 2.0 and ADM runs unguided, on the same schedule, and
A13 says stronger guidance closes the window EARLIER -- yet DiT's window is the LATEST of the four by a
wide margin. The guidance-strength effect therefore cannot be extended across models either; it holds
within a model, where everything else is held fixed. The 21:20 caution ("do not merge the two
stories") is now a measured result rather than a caution.

### 2026-12-26 10:00 -- A16 propagated into the existing snippets, and A10's claim narrowed

The A16 result changes the unit every image table should report, so the affected snippets now carry the
noise levels and, where needed, a correction.

**A10 (step count) is the one that needed a correction, not just an annotation.** Its caption reads
"Steering time is a chain fraction, not a step index". That is true against a step index -- which it
excludes by a wide margin -- but it reads as evidence that the FRACTION is the invariant, and A16 shows
it is not. Worse, this experiment could not have discovered that. Holding the noise level at its K = 20
value, the half-gain fraction a noise-invariant window predicts is:

| | K=10 | K=20 | K=50 | shift over 5x |
|---|---|---|---|---|
| SD3.5 (flow, shift 3) | 0.405 | 0.427 | 0.441 | 0.036 |
| DiT / ADM (VP linear) | 0.390 | 0.440 | 0.469 | 0.079 |

Both are **inside A10's own +-0.10 agreement band**. Fraction-invariance and noise-invariance make
near-identical predictions when only the step count changes at a fixed schedule; separating them
required changing the schedule, which is exactly what A16 did. Suggested caption: "Steering time is not
a step index", with the text saying plainly that this experiment does not distinguish the two and
pointing at the one that does. Recorded in the snippet so it cannot be merged in its old form.

**A11 and A13 needed only the extra column.** At a fixed schedule the change of unit is a monotone
relabelling, so neither result moves:

- A11: 512 px sigma 0.786, 768 px 0.786, 1024 px 0.826 -- still a null, now in the section's unit.
- A13: CFG 1.0 sigma 0.765, CFG 4.5 0.786, CFG 9.0 **0.910**.

A13 in noise is the better statement and should be the one in the text: **stronger guidance closes the
window at a HIGHER noise level** -- the sample is pinned down earlier in noise, not merely earlier in
the chain. It also shows A13 and A16 are independent in a way the fraction obscured: A16 moves where a
given sigma falls in the chain, A13 moves which sigma matters, and the two are now measured in the same
unit without overlapping.

### 2026-12-27 00:10 -- PREDICTIONS A18 + A19 (written before launch): the two single-model image results, on a second model

**Why.** User 2026-12-26 23:55: make sure the results span multiple models and datasets before a write-up goes to the
partners. The audit found two image results that rest on SD3.5 alone: A16 (the window is a noise level, not a chain
fraction) and A13 (conditioning strength moves the window). The robot side of A16 is being extended the same night
(exp_38 W1-LIBERO). Each gets one cheap repeat on a second model, same statistic (best-of-8 half-gain fraction, items
bootstrapped, paired with the released cell on shared items), same reduced grid as A10 / A16.

**A18 -- noise schedule on a DDPM model (ADM class-conditional, pixel space, sr4, K = 20).** The released cell uses
diffusers' 'leading' DDIM spacing (950, 900, ..., 0); half-gain .284 [.238, .349] (n = 100) = log-SNR -4.51. The
alternative is the EDM / Karras rho = 7 spacing, the standard non-uniform spacing for this model family, mapped to the
nearest training timestep in log sigma: 999, 971, 940, 908, 872, 833, 790, 743, 689, 627, 556, 472, 373, 265, 164, 88,
41, 16, 4, 0 (computed with stdlib from the linear beta schedule; the job's gate asserts models.karras_timesteps
reproduces it). Holding log-SNR -4.51 fixed:

| hypothesis | predicted half-gain under Karras spacing |
|---|---|
| H_fraction (same chain fraction) | .284 |
| H_noise (same noise level) | **.419** (from the released interval's ends: .379-.469) |

Gap .135 against a half-width of ~.04-.05 at n = 200. **Prediction: H_noise.** Rule: H_noise CONFIRMED if the Karras
cell is within .07 of .419 and the paired difference Karras - leading excludes 0 (positive); H_fraction CONFIRMED if
within .07 of .284 and the paired difference is under .05 or includes 0; anything else PARTIAL, described as measured.

**A19 -- conditioning strength on a second model (DiT-XL/2, PickScore, K = 20).** Released CFG 2.0: half-gain .675
[.638, .722] (n = 100). New cells CFG 1.0 and 4.0 (the DiT paper's two published settings bracket these: 1.5 for FID,
4.0 for samples). A13 on SD3.5: stronger guidance -> earlier window, carried by the high end (4.5 -> 9: -.21; 1 -> 4.5:
flat). **Prediction: the same sign on DiT** -- CFG 4.0 earlier than 2.0 by >= .08, CFG 1.0 no earlier than 2.0 - .05.
Rule: REPLICATES if the paired difference CFG 1.0 - CFG 4.0 excludes 0 with positive sign; FAILS TO REPLICATE if it
includes 0 and is under .08 in size; otherwise PARTIAL. If it fails, A13 is stated as an SD3.5 result only.

Code: `models.py` gains `karras_timesteps` and an ADM `spacing` argument (default 'leading' = every earlier run), and
DiT now accepts `cfg` (default 2.0 = every earlier run); `run_bench.py --spacing`. Exp30's DiTSteerer already took
`cfg_scale`, so it is untouched. Launcher `scripts/exp32/slurm/a18_a19.sbatch`, 2 GPUs, ~3 h (ADM ~.8 min/item from
A10's K = 10/50 timings; DiT ~.3 min/item).
Launched e32-a18a19 = job 5578475 (kempner_requeue, 2 GPUs).
