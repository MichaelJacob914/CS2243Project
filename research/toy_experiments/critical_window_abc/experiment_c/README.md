# Experiment C: terminal reward-only fixed-step DSRL

[Results and interpretation](findings.md) · [paired effects](paired_contrasts.csv) · [individual learning curves](learning_curves.png).

The unit of replication is one independently trained actor **and both twin critic systems**, not a held-out trajectory. Nominal runs use steps 0, 2, 6 and 11 at five paired training seeds. Evaluation commands are deterministic actor means passed through tanh, one command per chunk, with no search. The shared frozen science definitions are in [SPEC.md](../shared/SPEC.md).

## What was ported

Trace the fixed-step dispatch in [agent.py](../../../../adsrl/agent.py), the actual [vendored learner](../../../../third_party/stable-baselines3-py38/stable_baselines3/dsrl/dsrl.py), [training assembly](../../../../train_adsrl.py), and [transport settings](../../../../cfg/adsrl/transport.yaml). The [terminal adaptation](learner.py) retains their separate policies and update order:

1. A tanh-squashed Gaussian actor sees requested side, goal/.25, obstacle half-width/.25, half-height/.35, tolerance/.05, and both original standard-normal seed coordinates. At **all** steps the actor and noise critics receive this same vector. The seed-omission sensitivity alone removes its final two values.
2. Two independent action critics see only task/geometry plus the two executed trajectory coefficients. Every transition terminates, so the target is exactly its observed binary reward. Omitting the multiplied-by-zero target bootstrap and Polyak network has no effect on any gradient.
3. The actor ascends the smaller noise-critic prediction with learned entropy regularization (target 0, initial temperature 1). This graph does not go through the environment. The noise critics are distilled **head by head** from decoded *action critic*, not label or oracle, predictions on a separately sampled replay minibatch. The Gaussian distillation proposals are unbounded, not clipped and not counted as feasible actor commands/environment queries.
4. Two 64-unit linear–LayerNorm–tanh hidden layers replace transport's three 2,048-unit layers. All optimizers use Adam, LR 0.0003, batch 256. One update to each of actor, action critics, temperature and noise critics follows each new labeled chunk after the 1,024-chunk base warm-up (transport uses larger update ratios). The 65,536-label confirmation uses **two of each update** per post-warm chunk; its 32,768-label checkpoint isolates extra updates at equal samples.

The actor never sees the denoised prefix, margins, oracle commands, feasibility labels, or differentiable reward. A 1,024-chunk warm-up is drawn from the unsteered policy, not fabricated by clipping a no-op command into the box. Replay stores executed coefficients and binary labels. Training is chronological, one sample followed by its updates, not a block of data collected by a stale actor. Task/noise streams and CPU initialization are paired across action times, not weights trained by another arm. Primary actor training and restarts never read witness labels or weights. Both transport and this port use no TF32, no AMP and no compilation. This is an adaptation, not a claim that the multi-chunk robot training loop was executed.

## Frozen splits, gates and execution

All C seeds, anchors, witnesses and gates are in [threshold.json](threshold.json). Steps 0/2: **T=.2908783**; all four: **T=.1842319**. Both had the required .04 headroom and passed the disjoint privileged actor-class feasibility check. The lower anchor is the maximum of base and all untrained actor success fractions in the comparison set, not a post-training choice. Thresholds precede the first smoke curve. [calibrate.py](calibrate.py) fits isolated witness actors to pilot-oracle commands using 2,048 fixed regression updates and measures hard success on a separate bank. It saves **no learner weights**.

- Five training seeds 2243200–2243204; training contexts are iid uniform over eight signed tasks with independent Gaussian seeds. Both horizons use the same first 32,768 contexts. No other training seed's buffer is reused.
- Curve seed 2243220, fresh final seed 2243221, held-out geometry seed 2243222: 4,096 independent paths per signed task (32,768 per bank), paired across methods. The geometry bank fixes the new obstacle at d=.375, b=.40, both signs of both magnitudes .20/.35, and evaluates both .035 and .075 tolerances.
- Calibration and witness seeds 2243210–2243212 are disjoint. Diagnostic probes 2243230 and smoke seed 2243240 are also disjoint; neither selects steps.
- [Decoder](environment.py): uncapped monotone pilot map; CPU-generated FP64 route lookup table on [-12,12] with spacing 1/4096, FP32 interpolation, exact pilot fallback outside the table, analytic linear endpoint. Actor/critic and replay data are FP32. The [parity test](verify.py) compares this implementation against the original FP64 repository sampler and eight-segment geometry using unbounded Gaussian probes, the physical adapter, and identity. [CPU evidence](decoder_parity_cpu.json) and [CUDA evidence](decoder_parity_cuda.json): 98,304 checks **per device**, no mismatches; max coefficient discrepancy below 0.0000007.
- Representative CPU and CUDA smoke runs included 2,048 labeled chunks, 1,024 post-warm updates, three full evaluation checkpoints and transfers. Same torch 2.12.1+cu130 build, RTX 5090, FP32, deterministic algorithms, CUDA synchronized before timing, single CPU torch thread, CUDA matmul and cuDNN TF32 disabled. CPU active/total 5.625/5.697s (182 updates/s active); CUDA 12.396/26.850s (82.6 updates/s active; 88,342,016 B peak torch allocation; initial CUDA evaluation incurred startup overhead). CPU won even excluding startup; all full runs use **CPU**. Raw times in [benchmarks/](benchmarks/), release in [learner review](../review/learner_review.md).
- A four-worker CPU pool submits all four timesteps of each nominal seed together; secondary pair jobs are interleaved. Worker count controls concurrency, not scientific budgets. Thread-level and shared-system contention can affect elapsed time; do not interpret small runtime differences as intrinsic. Checkpoints are atomic and contain networks, optimizers, temperature, original replay, RNG, update count and curves. Queues skip completed jobs and resume unfinished jobs (maximum lost work less than 4,096 labels).

## Commands

From this directory, use an environment with the validated CUDA build (even for the CPU benchmark). The execution interpreter on this machine was `E:/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe`. For a clean-room reproduction set `MPLCONFIGDIR` to a writable directory. Start a fresh output copy or use existing checkpoint/resume semantics; do not replace an earlier scientific freeze with a different threshold.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python calibrate.py
python -m unittest -v test_learning
python verify.py cpu
python verify.py cuda
python train.py --smoke --device cpu --k 2 --seed 2243240 --horizon 2048
python train.py --smoke --device cuda --k 2 --seed 2243240 --horizon 2048
python queue_jobs.py nominal strong physical omission matched --workers 4
python analyze.py
python diagnostics.py
python audit_replay.py
python account.py
python realized.py
```

The coupled-output matching stage uses [B's calibrations](../experiment_b/rms.csv): it skips a comparison if either solution is infeasible under W≤1 rather than silently enlarging the actor box. Common physical-box arms use command relative to the unchanged base prefix, radii .25 and .50 on both steps. Their oracle ceilings need not be the same as the nominal ceiling or exceed the nominal common threshold; the raw learned reward and *own* oracle gap remain meaningful.

[Realized controls](realized_commands.csv) distinguish the actor's normalized output from the absolute replacement that would produce the same input. A physical control may require an equivalent absolute command outside the native unit box: that is a deliberate change of feasible set, not physical-box saturation. Signed clearance is positive only for collision-free requested-side paths; landing error is measured in physical endpoint units.

Both benchmark devices used the same **CPython 3.13.12 (64-bit Windows, MSC v.1944)** interpreter. PyTorch reports RTX 5090 compute capability **(12, 0)**, total device memory 34,162,016,256 B, and `torch.cuda.is_bf16_supported() == True`. Only **FP32** was tested for training and device selection; hardware BF16 support is not a BF16 timing or equivalence claim. The measured smoke peak was **88,342,016 B** (84.25 MiB) allocated by PyTorch, not total display/process VRAM.

The device comparison is specific to this eager one-chunk/one-update pipeline. It includes a host decision for out-of-table fallback in the decoder; that can synchronize CUDA. It is not a general statement about GPU performance for batched robotics or a compiled/fused learner.

During the original execution, [fill_tail.py](fill_tail.py) was scheduled alongside the main queue: it can use two otherwise idle slots while the last two strong jobs run, and joins each matched k0/k2 physical pair before the main physical queue resumes. Completed files are reused by the main queue, not additional experimental fits. Replaying the main queue alone gives identical sample/optimizer budgets; elapsed times can change with co-running workloads.

## Measurements and uncertainty

Each run records its [per-seed checkpoints and logs](runs/). Pretraining, 1,024 labels and each further 1,024-label checkpoint are evaluated without updating the actor. `training_sec` includes reward collection/backprop/minibatch distill, not evaluation; setup, evaluation and overall timed wall are separately reported. Overall timed wall ends before the three untouched final/geometry evaluation banks. Cumulative evaluation reward calls include separate base and policy scoring. Training labels and training reward calls coincide exactly; repeated minibatches and distillation generate zero new reward calls.

“Active CPU training seconds” means elapsed wall seconds inside the training segments on the one-thread CPU backend (including scheduling delays), **not** operating-system process CPU time. The accounting table additionally brackets original end-to-end wall including the final banks via NTFS creation/write metadata. Simultaneous job times cannot be summed to get workstation calendar time.

The decoder actually uses a lookup table: `distill_suffixes` counts sample-level logical suffixes (`256 × updates`), not neural-network calls or a claim that all denoising steps were rerun. Prefix arrays and a route table are prepared once per run. Per update: one sampled policy forward, one action-twin forward for its supervised loss, one noise-twin forward for the policy objective, one decoded action-twin forward for the distillation target, one noise-twin forward for the distillation loss, and four backward passes counting entropy. Each post-warm chunk adds one sampling actor forward; each checkpoint uses one evaluation actor batch. Tables and prefix caching charge actual setup time separately.

[Analysis](analyze.py) integrates early success by the trapezoid rule through 16,384 labels, then divides by 16,384 (normalized early AUC). Runs must exceed T on two consecutive checkpoints; time is the **first** of the two, not the confirmation visit. Noncrossers are right-censored at the common horizon; restricted means use that horizon rather than dropping failures. Equal-time AUC linearly interpolates paired curves on common observed active CPU time through the smaller of the two 16,384-label times. Five paired training seeds drive intervals: unadjusted two-sided 95% Student intervals and exact paired sign-flip p-values; with five nonzero pairs the latter cannot be smaller than .0625 (two-sided). Secondary endpoints and near ties are descriptive. Sampling variation means a finite-bank estimate may slightly exceed the population ceiling.

[Post-training diagnostics](diagnostics.py) sample 512 paired task/prefixes, 32 uniform actions per prefix and an independent analytic good-command area. Critic ranking error is discordance on positive/negative pairs **within the same task/prefix**, with half credit for ties and no weight for all-equal prefixes. Hard reward derivatives are not used. Dimensionless margins use clearance divided by required height and landing slacks divided by aperture width; report command/atanh-command local row norms and singular values both on fixed probes and at the policy's deterministic actions. Gradient SNR uses 64 independent batch-256 replay-state samples with fresh policy noise at a frozen checkpoint; reward and unit-temperature entropy objective gradients are separated. At the terminal checkpoint, where exact optimizer moments and temperature are saved, also compute the **actual conditional Adam parameter step** and its reward marginal (full step minus entropy-only step with identical moments) and entropy marginal (full minus reward-only). These marginals need not add because Adam is nonlinear. Check the step formula against a real PyTorch Adam call on the first probe batch. Intermediate snapshots lack optimizer moments; only objective-gradient statistics are reported there. Diagnostics and privileged witnesses do not enter training.
