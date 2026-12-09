# exp29: how much of the robomimic select gain is just re-noising at step k? (2026-12-08)

## Why
Charles's blind review (CS2243Project-charles notes/blind_review_2026-11-08.md) flags a sampler-temperature confound:
re-noising the step-k input from the posterior mean x0_hat (adsrl/sampler.steered_ddim_sample) is mode-seeking, so
k >= 1 samples are better than base even without RL or selection (his can numbers: w = 0 at k1 .42 -> .83; Gaussian
w at k >= 1 .51-.67; 1,500 eps). Our exp28 critic select draws its candidates with the same sampler, and our best can
cell (.865) is barely above his w = 0 restart. So part of the select gain, and part of "intermediate k beats k0",
may be this sampler effect rather than selection. Same base checkpoints and K as Charles (cfg/adsrl/*.yaml =
scripts/exp15/tasks.py; K 8 / 8 / 20).

## Design
- New condition "r<k>" in scripts/exp19/robomimic_guidance.py (--renoise_ks): draw exactly the candidate 1 that
  "b<k>:N" draws (step-k input re-noised with noise seeded (seed, e, c, 99)) and always execute it, on every chunk,
  no energy or critic. r0 = a fresh x_T (base distribution, different noise). b<k>:N paths are unchanged (pick=None).
- Same protocol as exp28: seed 0, seed0 1000, 200 episodes, paired with base (base is rerun and must equal exp28's).
- Steps: can / square k 0-7; transport k {0 3 5 8 11 14 16 19} (exp28b's grid).
- Decomposition per (k, N): select gain = re-noise gain (r_k - base) + selection gain (b<k>:N - r_k).
- Choice (not stated by the user, logged here): the control is one re-noised candidate (Gaussian w), not w = 0; it is
  what our candidates actually are. Episodes 200 to pair with exp28 (SE ~.035 per cell).

## Predictions (written before launch)
0. Sanity: base equals exp28's base exactly (same seeds: can .395, square .465, transport per exp28b); r0 within
   +-.07 of base.
1. The sampler effect exists here: on can, r_k - base >= +.08 for some k in 1-3 (Charles: Gaussian w at k >= 1 gives
   +.09 to +.25 on can, different eval protocol).
2. Selection adds beyond it: at each task's best exp28 cell (k*, N*), b<k*>:N* - r_k* >= +.15 on can and square and
   >= +.08 on transport. If this fails, the robomimic select gains are mostly sampler temperature and the story
   changes.
3. Intermediate k still beats k0 after the subtraction: at N = 16, the best k >= 1 selection gain (b - r_k) exceeds
   k0's selection gain (b0:16 - r0) on at least 2 of 3 tasks.
   Amendment (written after launch, before any result; 2026-12-08): transport rollouts are not bit-reproducible
   (exp28's base rerun agreed with exp23's base on 85 % of episodes, .145 vs .155; Charles saw the same), so the
   exact-match part of check 0 applies to can and square only; transport base must agree within +-.05.

## Runs
- 280269 e29-cansq (shared 28 CPU, 1 h) -> exp29/{can,square}; 280286 e29-transport (2.5 h) -> exp29/transport_{a,b}. Logs logs/exp20/e29-*_{0,1}.log.

## Interim result: can and square (2026-12-08 ~16:00; 280269 COMPLETED; summary 287188 -> figures/exp29/)
Paired by episode (can / square base reruns agree with exp28 on 200/200 episodes).

| | can | square |
|---|---|---|
| base | .395 | .465 |
| re-noise only, r0 / r1 / r2 / r3 / r4 / r7 | .450 / .650 / .650 / .565 / .500 / .470 | .510 / .555 / .560 / .565 / .515 / .480 |
| best select cell | k2 N8 +.470 = re-noise +.255 + selection +.215 | k4 N64 +.405 = re-noise +.050 + selection +.355 |
| selection gain (b - r_k), k0 at N 4 / 16 / 64 | +.400 / +.285 / +.100 | +.275 / +.240 / +.150 |
| selection gain, best k >= 1 at N 4 / 16 / 64 | k3 +.240 / k4 +.270 / k3 +.225 | k4 +.340 / k4 +.310 / k4 +.355 |

Checks:
0. Base exact (can .395, square .465, 200/200 agreement); r0 - base +.055 / +.045, within +-.07. PASS.
1. Can re-noise gain >= +.08 for some k in 1-3: +.255 at k1 and k2. CONFIRMED (replicates Charles's norl_per_k on
   our seeds: his Gaussian-w k1 +.24).
2. Selection gain at the best cell >= +.15: can +.215, square +.355. CONFIRMED (transport pending).
3. At N = 16, best k >= 1 selection gain > k0's: square yes (+.310 vs +.240); can NO (k4 +.270 vs k0 +.285, within
   noise). Pending transport (needs 2 of 3).
Reading:
- On can, about half of the best select gain is re-noising alone (+.255 of +.470), and the intermediate step's
  advantage at small N is mostly that: after subtraction, k0 has the largest selection gain at N <= 16.
- The "intermediate holds up as N grows" claim survives in the selection component only at large N: can N64 k0 +.100
  vs k3 +.225 (N32 +.190 vs +.260); square N64 k0 +.150 vs k4 +.355.
- Square's gain is almost all selection (re-noise <= +.115 at every k).
- So the robomimic half of claim 3 must be stated as: re-noising at k1-k3 is itself a large, training-free gain on
  can; on top of it, critic selection adds +.2 to +.35, and at large N it adds more at an intermediate step than at k0.

## Final: transport (2026-12-08 ~17:10; 280286 COMPLETED; summaries 305772 / 305945 -> figures/exp29/)
Transport base .145 (= exp28's rerun base; per-episode agreement .880, not bit-reproducible as expected). Gains here
are vs this base, so they differ slightly from exp28's summary (which used exp23's base .155).

| transport | value |
|---|---|
| re-noise only, r0 / r3 / r5 / r8 / r11 / r14 / r16 / r19 | .185 / .220 / .255 / .235 / .240 / .190 / .195 / .230 (gains +.040 to +.110) |
| best select cell | k5 N4 +.270 = re-noise +.110 + selection +.160 (k8 N16 +.270 = +.090 + .180) |
| selection gain, k0 at N 4 / 16 / 32 | +.195 / +.100 / -.020 |
| selection gain, best k >= 1 at N 4 / 16 / 32 | k5 +.160 / k8 +.180 / k16 +.130 |

Checks (all three tasks):
0. PASS: can / square base exact; transport base agrees within .05 (identical mean .145); r0 - base +.055 / +.045 /
   +.040.
1. CONFIRMED: can re-noise +.255 at k1-k2.
2. CONFIRMED: selection gain at the best cell can +.215, square +.355, transport +.160 (>= +.08).
3. PASS as written, 2 of 3: at N = 16 square (k4 +.310 vs k0 +.240) and transport (k8 +.180 vs k0 +.100); can fails
   (k4 +.270 vs k0 +.285). Each margin is within ~2 se; only the pattern across N is clear: k0's selection gain falls
   with N on all three tasks (can +.400 -> +.100 at N4 -> N64, square +.275 -> +.150, transport +.195 -> -.020) while
   the best intermediate step's stays roughly flat.

Conclusion for the narrative:
- The sampler-temperature confound is real and large only on can (re-noising alone +.255 of the +.470 best gain);
  on square (+.050 of +.405) and transport (+.110 of +.270) most of the gain is the critic's choice.
- After removing it, the robust statement is about N: best-of-N at k0 loses its selection gain as N grows on all three
  tasks; an intermediate step keeps it. At small N (2-8) k0 is as good or better.
- This does not test claim 2 (RL at intermediate k vs DSRL); that still needs the temperature-matched DSRL control.
