# Experiment: Critical windows as a recipe for choosing the steering step
Status: Main results complete (2026-11-29). Running: multi-task adaptive-k arm on π0.5 (job 64843025).

## Goal
exp14 found that the transport diffusion policy decides its action in a window of noise levels. This experiment asks
whether that window, measured on the frozen policy with no RL, tells you **where to steer**:
1. Does steering at the step just before the window beat standard DSRL (k = 0), and does steering after it hurt?
2. Can the window be computed fast, and does the recipe carry over across policies (DPPO MLPs, Diffusion Policy
   transformers, π0.5), RL methods (DSRL, constant-noise CEM, DPPO, IDQL/DQL) and tasks (robomimic, D3IL Avoid, LIBERO)?
3. Does one steering agent transfer across tasks (multi-task π0.5)?

## Setup

### Window measurement (no training)
- **Open fraction O_f(k)**: inject a fresh noise w at step k while keeping the earlier noise fixed (8 base noises × 32
  steering noises per state), and compare the spread of the resulting actions with the spread of fresh samples.
  O ≈ 1: feature f is still open at k (steering can change it); O ≈ 0: already decided. exp14's estimators, unchanged
  (`scripts/exp14/windows.py`, `measure.py`), on 100 dataset states per policy.
- **Window midpoint**: the step where the decided fraction 1 − O crosses 0.5. Features: the whole action chunk,
  each gripper sign, and the GMM mode label on multimodal states ("plan" form: re-noise the base action to step k).
- **Gaussian null**: the same measurement on a Gaussian with the policy's own per-state covariance. It shows what spread
  plus the noise schedule alone produce; a window earlier than the null means the policy commits to a decision early.
- **Spread ("authority")**: top eigenvalue λ1 of the action covariance at a state. Low spread = little for noise to steer.

### Rule (preregistered 2026-11-24, before any RL result)
**k\* = floor(window midpoint) − 1**. Rule A (final form): midpoint of the mode label (plan form); on π0.5 (no mode
label) the action midpoint. Rule B (latest step at which the gripper decision is still open) was proposed later and
dropped (worse than A).

### Policies
- DPPO-family MLPs: robomimic lift/can/square/transport (DSRL configs, Charles's checkpoints) and 42 DPPO "zoo"
  checkpoints (every non-image DPPO pretrained diffusion policy: robomimic, D3IL Avoid, kitchen, furniture, gym).
- Diffusion Policy (Chi et al. 2023) low-dim checkpoints, CNN and transformer, wrapped as DPPO models with
  deterministic DDIM (`scripts/exp15/dp_adapter.py`); hard tasks: tool_hang_ph, transport_mh, square_mh (transformers).
- π0.5 (openpi `pi05_libero`, flow matching, 10 Euler steps) on LIBERO-10 #0/2/4/6/8 and LIBERO-90 #14/28/77, with
  Charles's steered sampler (`adsrl_pi0/sampler.py`).

### RL methods and arms
- DSRL (Charles's `train_adsrl.py` / `train_adsrl_pi0.py`): fixed k = 0, the rule's k\*, adaptive k; one seed first,
  a second seed only where seed 1 showed a gap.
- Constant-noise CEM (`scripts/cem_noise.py --k`): one noise per task injected at step k, k = 0..6, no RL.
- Official DPPO (irom-princeton/dppo @ cc7234a): PPO over the denoising chain; `dppo_ft_denoising_offset.patch`
  lets it fine-tune any equal-size block of DDPM steps (t = 0 is the last, cleanest step). IDQL and DQL from the same repo.
- Multi-task π0.5: one DSRL agent on LIBERO-90 #14, #28, #77 at once (`adsrl_pi0/env_multitask.py`); the agent sees
  the same inputs as single-task (image, robot state, π0.5's proposed action), no task id.

### Code and outputs
Everything is in `scripts/exp15/` (see its README for every command). Training code changes: `adsrl/avoid_env.py`,
`adsrl/dp_robomimic.py`, `adsrl_pi0/env_multitask.py`, `cfg/adsrl/{avoid_m1,dp_robomimic,transport_td20}.yaml`,
small additions to `train_adsrl.py`, `train_adsrl_pi0.py`, `scripts/cem_noise.py`, and a checkpoint fix in
`adsrl/agent.py` (model and replay buffer carry the same generation tag; a mismatched pair is refused).
Outputs on scratch: windows `/n/home12/mgjacob/steering-timing-poc-20261021/windows_multitask/results_*`, π0.5 windows
`/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/windows`, robomimic/Avoid runs
`/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/adsrl_runs_window`, DPPO runs `.../dsrl-robot/dppo_runs`, π0.5 runs
`/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/adsrl_runs/{window_val,multitask}`.

## Results
Success = deterministic eval success. π0.5 evals are 50 episodes (± ~0.06); robomimic DSRL evals are 50 episodes,
CEM final evals 100 (± ~0.045). One seed unless stated.

### 1. The rule on policies where the window has structure
| task (K) | rule k\* | best k observed (source) |
|---|---|---|
| can (8) | 1 | k1 .957 > k2 .952 > k0 .932 (Charles sweep) |
| square (8) | 1 | k1 .965, flat .945–.965 for k0–5, k7 .81 (Charles) |
| transport (20) | 4 | k5 .910 > k3 .896 > k0 .832 (3 seeds, Charles) |
| D3IL Avoid m1 (8) | 3 | k2–k4 solve it at 12k env steps, k0 at 28k, k6 capped at .8–.9 (ours) |
| DP tool_hang (8) | 2 | CEM k1 .85, k2/k3 .80, k0 .64, k4 .63 |
| DP transport_mh (8) | 2 | CEM rises to k6 .51 (k2 .44); DSRL k2 .57 > k0 .51 > adaptive .45 |
| DP square_mh (8) | 2 | CEM k0 .87, others .68–.81; DSRL k0 .91 / k2 .89 / adaptive .90 |

The rule matches the best step on can, square, transport, Avoid and tool_hang, and misses transport_mh and square_mh.
Those two are Diffusion Policy transformers with ~100–1000× less spread than the DPPO-family policies (λ1 ≈ 0.001
vs 0.1–0.9): noise has little to steer in most of their states, so the choice of k barely matters there. Diffusion
Policy CNNs are effectively deterministic (per-dim action std ~3e-4 across noises, also under DP's own DDPM sampler)
and were excluded.

### 2. Steering after the window hurts (every policy tested)
- Charles's transport sweep (K = 20, window midpoint ~6), at 6M env steps: k3 .885, k5 .868, k8 .823, k0 .793,
  k11 ~.59, k14–19 .21–.54. can and square: k7 .77 / .81 vs .93–.97 for k0–6. A wider noise bound at k7 recovers
  part of the loss (can .77 → .85, exp4): after the window the noise simply has less leverage.
- Avoid: k6 capped at .8–.9 while k2–k4 reach 1.0.
- π0.5: k9 (past its window) mean success .45 vs .74 (k0) on LIBERO-90 #14 and .74 vs .96 on #77 (table 4).

### 3. π0.5 windows: late, and fully explained by spread + schedule
| task | base | action window midpoint (step of 10) | Gaussian-null midpoint | λ1 |
|---|---|---|---|---|
| LIBERO-10 #0 | 1.00 | 6.2 | 6.1 | .026 |
| LIBERO-10 #2 | 1.00 | 7.3 | 7.5 | .058 |
| LIBERO-10 #4 | 1.00 | 6.2 | 5.8 | .022 |
| LIBERO-10 #6 | 1.00 | 8.0 | 5.8 | .016 |
| LIBERO-10 #8 | .67 | 8.0 | 8.2 | .026 |
| LIBERO-90 #14 | .33 | 7.0 | 7.1 | .33 |
| LIBERO-90 #28 | .33 | 7.5 | 8.3 | .082 |
| LIBERO-90 #77 | .00 | 7.9 | 8.2 | .10 |
- The window is nearly the same on all 8 tasks. In log-SNR (+1.0 to +2.8) it lies inside the DPPO-family range
  (−0.3 to +3.2); the late step index comes mostly from π0.5's uniform flow-time grid (step 5 = log-SNR 0).
- It equals the Gaussian null on 7 of 8 tasks: π0.5 decides nothing earlier than its spread and schedule imply. DPPO
  robomimic policies decide 2–8 steps before their null (transport 9.0 vs 13.6, lift 8.1 vs 16.0).
- Consequence: on π0.5, O_action ≥ 0.9 up to step ~5, so steps 0–5 keep nearly full control and should perform alike.
  This also explains Charles's exp12 tie (k0 = k3 = adaptive at .92–.99).
- Base success here is from 6 episodes (qf5 rollouts); Charles's 50-episode qf10 base: .74 / .26 / .50 / .20.

### 4. π0.5 DSRL validation (Charles's exp12 recipe, only the steering step changed, 400k env steps)
Mean det success over the evals at 50k–400k (learning speed); in brackets the first eval ≥ 0.9.
| task | k0 | rule k | k4 | k9 (past the window) |
|---|---|---|---|---|
| LIBERO-90 #14 | .74 [350k]; seed 1 .77 [351k] | k6 .84 [150k]; seed 1 .68 [250k] | .76 [300k] | .45 [never] |
| LIBERO-90 #77 | .96 [100k]; seed 1 .92 [101k] | k6 .99 [50k]; seed 1 .88 [150k] | .96 [100k] | .74 [200k] |
| LIBERO-90 #28 | .87 [101k] | k6 .86 [250k] | – | – |
| LIBERO-10 #8 (base .80) | .71 [300k] | k7 .73 [never] | – | – |
- Seed 0 favored the rule's step (~2× faster on #14 and #77); **seed 1 did not replicate it**. Two-seed means:
  #14 k0 .76 vs k6 .76; #77 k0 .94 vs k6 .93. As the Gaussian-null reading predicts, k0 through k6 tie on π0.5.
- Past the window (k9) is clearly worse on both tasks tested.

### 5. Multi-task π0.5: one agent on LIBERO-90 #14, #28, #77 (1.2M env steps = 400k per task)
Per-task det success at matched per-task env steps (multi-task) vs single-task agents (k0, seeds 0/1).
| per-task steps | #14 multi k0 / k6 | #14 single | #28 multi k0 / k6 | #28 single | #77 multi k0 / k6 | #77 single |
|---|---|---|---|---|---|---|
| ~100k | .78 / .84 | .44 / .62 | .82 / .80 | .92 | 1.0 / 1.0 | .92 / .92 |
| ~200k | .90 / .82 | .76 / .78 | .86 / .82 | .94 | 1.0 / .98 | .98 / .88 |
| ~400k | .90 / .90 | .94 / .90 | .98 / .96 | .88 | 1.0 / .90 | 1.0 / .98 |
One shared agent, with no task label, matches the single-task agents at the same per-task budget (faster on #14,
equal elsewhere). k0 and k6 tie here too. An adaptive-k multi-task arm (can the agent pick a different step per task?)
is running; it logs the steps chosen per task (`eval_per_task_k.csv`).

### 6. Other RL methods
- **DPPO (fine-tunes the weights), equal 10-step blocks**, final success:
  transport late (t 0–9) .89–.93, middle ~.29, early ~.18; can late .98–1.0, middle .95–.97, early .82–.91;
  square late .96–.99, middle .43, early .41 (base .40). The late block is best on every task and the blocks
  containing the window are worst: for weight fine-tuning the preference flips.
- On the same frozen policy (DPPO's transport mlp ta8 td20, base .17): DPPO late block .89–.93 vs DSRL (final eval
  at 2M) k0 .04, rule k8 .26, adaptive .10. DSRL barely moves this policy; DPPO fine-tuning does.
- IDQL and DQL (DPPO repo, original configs) fell to ~0 on that policy by 3–4M env steps.
- Adaptive k never beat the best fixed k (robomimic: Charles's 3-seed results; here: Avoid, DP tasks, π0.5) and
  costs 1.4–2× the wall time.

### 7. Fast window estimates
Per-state windows vary (IQR 5–10 of 20 steps on manipulation/furniture). Branch-16 / bisect-16 (one base noise,
16 steering noises: ~6 % of the full measurement's denoiser calls, bisect-16 less) track the per-state window (Spearman ~0.56; mean error
2.2 vs 2.6 steps for a per-task constant; better on 38 of 56 policies). The free "drift" estimate (from one sampling
run) fails; a ridge regression from state to window is worse than the per-task constant. On π0.5 the window follows
from the spread alone (section 3), which needs only fresh samples.

## Analysis
- **Do not steer after the window.** This is the robust result: every policy and method tested (DSRL on robomimic,
  Avoid and π0.5; CEM) loses when steering starts after the decision is made.
- **Steering at or before the window is safe; the window step is sometimes clearly better** (Avoid ~2×, transport
  .91 vs .83, tool_hang CEM .85 vs .64), and never clearly worse than k = 0. On policies whose window is just
  spread + schedule (π0.5), every step before it behaves the same.
- **The window is cheap to compute** from the frozen policy (minutes; no RL), and the spread λ1 says whether steering
  is worth doing at all. Recipe: report λ1 and the window together; steer at floor(midpoint) − 1 or earlier.
- **Adaptive k buys nothing** over a fixed step chosen from the window, at 1.4–2× the cost.
- **Intervention type matters.** Noise steering wants early-to-window steps; weight fine-tuning (DPPO) wants the
  late steps, and does much better than DSRL on DPPO's own transport policy.
- **One steering agent transfers across LIBERO tasks** without a task label, at no cost per task.
- Caveats: mostly one seed; the one replicated π0.5 gap vanished. LIBERO with π0.5 saturates near 1.0. The rule
  misses on low-spread Diffusion Policy transformers.

## Next Steps
- Adaptive multi-task arm (64843025): does π(k) differ by task?
- Held-out task: evaluate the multi-task agent on a LIBERO task it never trained on.
- A policy with structured windows at scale (a robomimic DPPO policy with more seeds) for the "window step is better"
  claim, which currently rests on single seeds outside Charles's transport.
