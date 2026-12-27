# exp38: pi0.5 on RoboCasa365 (month plan R3), 2026-12-21

Goal: a second VLA on the main hard benchmark, next to GR00T N1.5 (exp35), so the RoboCasa k-curve is not one model's.
Same protocol as exp35: base screen of atomic-seen tasks for ones with 10-50 % base success, then DSRL at fixed k
(exp17 recipe) on the tasks shared with exp35 where possible, plus value-guided selection.

## Setup facts (12:40)
- Checkpoint: robocasa/robocasa365_checkpoints pi05_pretrain_human300 (multitask, step 75000, its own norm_stats.json),
  already fetched to $SCRATCH/exp33_robocasa/ckpt. Fork config `pi05_pretrain_human300`: Pi0Config(pi05=True,
  max_token_len=200), LeRobotRobocasaDataConfig. RobocasaInputs needs three cameras (base, wrist, right) for pi0.5.
- The fork's openpi/models/pi0.py is byte-identical to our upstream openpi (pi05/openpi_upstream), so
  adsrl_pi0/sampler.py's steered sampler applies unchanged. The fork's config.py imports robocasa at module level.
  The plan is to vendor robocasa_policy.py unchanged and build the config without importing the fork's config.py.
- Env conflict: LIBERO needs robosuite 1.4.1 and RoboCasa needs the robosuite fork, so a separate venv is required:
  $SCRATCH/exp33_robocasa/venv-pi05-robocasa, built from the pi0.5 lock with the robosuite / robocasa sources on a .pth
  (scripts/exp38/slurm/env_pi05_robocasa.sbatch, e38-env 4144125, kempner_cpu).
- Unstated choice (mine): numpy stays at openpi's 1.26.4, although robocasa pins 2.2.5. The env smoke decides.

## Next
1. Read the fork's eval client (examples/robocasa/main.py): obs keys, camera names, state layout, action chunk
   execution (replan steps), episode horizon.
2. A RoboCasa vec env for pi0.5 (reuse adsrl_gr00t/env.py's workers where possible), a parity smoke (our steered
   sampler at k = K equals the fork's policy inference on the same obs and noise), then a base screen.
- [13:05] First venv build (e38-env 4144125) failed: re-resolving the lock hits openpi's unsatisfiable lerobot
  dependency. The rebuild (e38-env2 4147182) installs the lock exactly (--no-deps).
- [13:05] Code:
  - adsrl_pi0/sampler.py: SteeredPi0.load is split into load + from_parts (same Policy; LIBERO paths unchanged).
  - adsrl_pi0/robocasa_policy.py: vendored unchanged from the fork @ 5a6beda.
  - adsrl_pi0/robocasa.py: load_pi05_robocasa, pi05_obs (from adsrl_gr00t.env.policy_obs), env_actions (robocasa's
    convert_action, batched).
  - scripts/exp38/screen.py + slurm/screen.sbatch: reuses adsrl_gr00t.env.RoboCasaVecEnv unchanged (same gym env and
    seeded resets as exp35).
  - Unstated choices (mine, PENDING): replan every 5 steps as the fork's client (GR00T used 16); a fresh seeded noise
    per chunk; episode e uses seed e.
- **Prediction S1 (written before the screen):** pi0.5's atomic_seen mean over the 18 tasks at 21 episodes is within
  +-.12 of the leaderboard's 39.6 %. At least 4 tasks fall in 10-50 %, and at least 2 of them are tasks GR00T also has
  there (OpenDrawer, OpenCabinet, TurnOnMicrowave, CoffeeSetupMug, TurnOffStove, PickPlaceDrawerToCounter,
  PickPlaceCounterToCabinet), which allows a matched-task DSRL comparison.
- GPU plan: all 4 steering GPUs hold the admu image cells until ~21:00. The parity check plus a 1-task smoke runs as an
  overlap step inside one admu job (A100-40GB; admu uses little memory; XLA mem fraction capped), so the screen can
  start as soon as a slot frees.
- [13:37] The venv's import check showed robocasa needs gymnasium / qpsolvers, and it asserts numpy == 2.2.5 at import.
  numpy is now 2.2.5 (the earlier "stays at 1.26.4" choice is withdrawn). JAX 0.5.3, flax and torch 2.7 support numpy 2;
  the parity check will catch any numeric change. Rebuild e38-env4 4153748.
- [13:47] venv OK (e38-env4: jax 0.5.3, numpy 2.2.5, mujoco 3.3.1, robocasa imports, 18 atomic_seen tasks).
  - Smoke (parity + OpenDrawer, 4 episodes, 2 envs) runs as an overlap step in e32-admu-t2i-1 4130627 (A100-40GB, 20 GB
    free; XLA fraction .4). Log: logs/slurm/e38-smoke-overlap.out; out: $SCRATCH/exp38_pi05_robocasa/smoke.
- [13:58] Smoke 1 failed at policy build: I had used upstream's quantile normalization, but the checkpoint has no state
  quantiles. The fork's DataConfig keeps use_quantile_norm=False (its create_base_config does not set it), so pi0.5
  RoboCasa uses mean / std; fixed to match the fork.
  - Checked: transforms.py, tokenizer, model.py, gemma, siglip, policy.py, normalize.py and ModelTransformFactory are
    identical between the fork and our upstream; pi0_config.py differs only in PyTorch compile options. Smoke rerun.
- [14:20] **Parity:** steered sampler at k = K vs openpi Policy.infer (same obs, same noise): max |diff| 4.0e-3 in env
  units over the (50, 12) chunk. This is bf16 rounding between two compiled programs, the same size as LIBERO pi0.5's
  accepted 3.3e-3 (exp19 gate). Tolerance set to 1e-2; a wiring error would show up as O(.1-1).
  - Also fixed: the fork's RobocasaOutputs slices actions[:, :12], so the output transforms now run per sample (on a
    batch the slice cut the time axis).
- [14:30] Smoke 4 died in parity with 'Failed to capture gpu graph' (CUDA graphs on a shared GPU): XLA command buffers off (--xla_gpu_enable_command_buffer=, as exp17 / exp19 / exp31 do when sharing a GPU), also in screen.sbatch. Rerun.
- [14:40] Smoke 5: GPU OOM loading a kernel (XLA preallocated 40 % = 16 GB next to admu's 20 GB). Rerun without preallocation (XLA_PYTHON_CLIENT_PREALLOCATE=false, as exp31 on shared GPUs).
- [14:50] **Smoke PASSED.**
  - Parity 9.6e-4 this run (4.0e-3 earlier: bf16 rounding varies between runs).
  - OpenDrawer 2/4 (successes at 234 and 256 steps; failures run the full 750).
  - 176 s for 4 episodes on 2 envs, of which 108 s simulation (1990 steps).
- [14:52] **Base screen launched:** atomic_seen, 18 tasks x 21 episodes, 4 envs, as an overlap step in
  e32-admu-t2i-1 4130627. It uses the CPUs and the ~20 GB of GPU memory that job leaves idle, so it is no extra
  allocation; it is resume-safe if that job ends first.
  - Estimate ~2.5 h. Out: $SCRATCH/exp38_pi05_robocasa/screen_atomic. Log: logs/slurm/e38-screen-overlap.out.
  - Judged against S1.
- [17:52] **Atomic screen done** (pi0.5 pretrain_human300, target split, 21 episodes per task, replan every 5 steps).
  GR00T N1.5's exp33 screen (same 21-episode size) is shown next to it.

  | Task | pi0.5 | GR00T |
  |---|---|---|
  | CloseBlenderLid | .10 | .10 |
  | CloseFridge | .52 | .81 |
  | CloseToasterOvenDoor | .00 | .57 |
  | CoffeeSetupMug | **.19** | .33 |
  | NavigateKitchen | .00 | .00 |
  | OpenCabinet | .62 | .48 |
  | OpenDrawer | .76 | .43 |
  | OpenStandMixerHead | **.48** | .67 |
  | PickPlaceCounterToCabinet | .71 | .48 |
  | PickPlaceCounterToStove | **.38** | .62 |
  | PickPlaceDrawerToCounter | .71 | .24 |
  | PickPlaceSinkToCounter | .81 | .57 |
  | PickPlaceToasterToCounter | **.33** | .86 |
  | SlideDishwasherRack | 1.00 | .52 |
  | TurnOffStove | **.14** | .33 |
  | TurnOnElectricKettle | **.29** | .91 |
  | TurnOnMicrowave | .00 | .38 |
  | TurnOnSinkFaucet | .57 | .62 |

  - **S1 HOLDS on all three parts.**
    - Mean .423, against the leaderboard's 39.6 % (+-.12).
    - 6 tasks fall in 10-50 % (bold).
    - 2 of them, CoffeeSetupMug and TurnOffStove, are also in GR00T's band.
  - The two models' per-task rates hardly correlate: pi0.5 wins the drawer / cabinet / pick-place-to-counter tasks
    and loses the kettle / toaster / microwave ones. pi0.5's two zeros (CloseToasterOvenDoor, TurnOnMicrowave)
    against GR00T's .57 / .38 are model differences, not a pipeline fault: the mean matches the leaderboard, and
    the same code solves 15 other tasks.
  - **DSRL task choice:** CoffeeSetupMug (.19). It is the matched task, since GR00T DSRL already has fixed-k curves
    there with 2 seeds (exp35). Second task: TurnOffStove (.14), which is in both models' bands.
- [17:54] **DSRL port (exp35's trainer, the same agent for both VLAs):**
  - train_adsrl_gr00t.py gets `--policy {gr00t, pi05}` and `--agent_device`. The policy constants come from the policy
    object (SteeredGr00t gains them as class attributes; GR00T behaviour is unchanged). The executed chunk length is
    EXEC_STEPS (GR00T 16 = horizon; pi0.5 5).
  - adsrl_pi0/robocasa.py SteeredPi05RoboCasa:
    - encode: PaliGemma prefix-output mean (2048) + normalized state (32), the analogue of GR00T's backbone mean + state;
    - sample: the steered sampler -> env action dict.
  - Unstated choices (mine, PENDING):
    - the same SAC recipe as exp35 (lowfreq 3 modes x 12 real channels, magnitude 2.5, 10 Qs, discount .999 per chunk,
      UTD 20, 300k env steps);
    - pi0.5 chunks are 5 env steps, so ~3x more agent decisions and updates per env step than GR00T;
    - SAC on CPU torch: the pi0.5 venv's torch is CPU-only (JAX's CUDA 12.9 libraries vs torch's 12.4 pins).
  - Smoke (CoffeeSetupMug k3, 1500 env steps, 2 envs, episodes capped at 150 steps) as an overlap step in 4130627.
- [18:05] **Smoke result: the pipeline works end to end, but the CPU agent is too slow.**
  - Base eval ran (2 episodes, 0 successes, 39 s). Collection took 26 s per 300 env steps.
  - 1,200 SAC updates took 281 s, i.e. 0.23 s per update on CPU torch.
  - At exp35's recipe (300k env steps, 5-step chunks, UTD 20 ≈ 1.2M updates) that is ~3 days of updates alone.
  - Fix: the CUDA 12.6 build of torch 2.7.1 goes into the venv (--no-deps), reusing JAX's CUDA 12.9 libraries
    (same majors). Torch's missing libraries are added at its pins: curand, cusparselt, nvtx, cufile, triton.
    CPU job 4195984. Then re-time the smoke with `--agent_device cuda`.
  - The smoke step was stopped (my own overlap step).
  - Unstated choice (PENDING): the agent shares the GPU with the JAX policy.
- [18:07] **Production plan: pi0.5 DSRL on CoffeeSetupMug at fixed k, matched to exp35's final GR00T recipe.**
  - Recipe: exp35's clipped b1 recipe (`--action_magnitude 1 --q_bound 1`); everything else at the trainer defaults.
    These are 300k env steps, 7 envs, UTD 20, 10 Qs, lowfreq 3 modes x 12 channels, and evals at 50k steps on the
    50 held-out seeds, with a deterministic final.
    - Why b1q and not the pi0.5 LIBERO recipe (b = 2.5)? It is the recipe GR00T's CoffeeSetupMug numbers come from.
      b = 2.5 saturated and collapsed GR00T (exp35 01:30).
  - k: pi0.5 has 10 flow steps, GR00T 4. The time-matched k are pi0.5 k0 / k3 / k5 / k8, at noise level t = 1 / .7 /
    .5 / .2 (GR00T k0..k3: t = 1 / .75 / .5 / .25). For the last one, k7 (t .3) and k8 (t .2) are equally close;
    k8 was picked to cover the late end. Unstated choice, PENDING.
  - Seed 0 first, then seed 1 if there is GPU time.
  - Compute: two runs per 80 GB GPU (as exp35), so 2 GPUs for the 4 k. Launch when the I6 admu shards free GPUs
    (~20:30-21:30).
  - **Prediction P1** (deterministic success at 300k, 50 held-out seeds, seed 0):
    - (a) DSRL helps pi0.5 as it helped GR00T: at least 3 of the 4 k reach >= their own base eval + .08. GR00T's
      CoffeeSetupMug gains were +.06 to +.12.
    - (b) k matters little: max - min over the 4 k <= .15 (GR00T: .10 and .08 on its 2 seeds).
    - (c) Secondary, not a claim: the latest k (k8) is the lowest, as GR00T's k3 was on 2 of 3 learning tasks.
    - Falsified if 2 or more k gain < .08 (DSRL does not transfer to pi0.5 here), or if the spread is > .15
      (timing matters for pi0.5 although it did not for GR00T).
- [18:20] CUDA torch installed (2.7.1+cu126, job 4195984). `torch.cuda` and JAX share the GPU in one process.
  - GPU-agent smoke: same task, k3, b1q recipe. It ran as an overlap step on the shared A100-40GB of I6 job 4130627.
  - 1,200 updates took 39.8 s, i.e. 33 ms per update, 7x faster than CPU.
  - Collection: 36.7 s per 300 env steps with 2 envs.
  - For scale, GR00T exp35 ran ~13-16 ms per update and ~24 ms per env step with 7 envs, two runs per H100.
  - Estimate per pi0.5 run on its own 80 GB GPU share: ~1.2M updates x ~15-30 ms = 5-10 h, plus ~3 h of collection.
    That fits a 1-day limit; the requeue self-restart covers preemption.
- [18:24] GPU smoke COMPLETED: 1,500 env steps, 6,000 updates, base / stochastic / deterministic evals, checkpoint.
  - Steady state per 300 env steps: collect ~39 s, update ~38.5 s (32 ms per update), on the shared A100-40GB.
  - Q falls smoothly (-6.6 to -28.7) inside the clip, and the temperature anneals. Evals are 0 / 2 on 150-step-capped
    episodes; that is only a pipeline check.
  - Ready for production. Launch when the I6 GPUs free.
- [19:45] Launched e38-cm-k03 (job 4212602, kempner_requeue, one 80 GB cc9.0 GPU, 16 CPUs, 128G, 24 h):
  CoffeeSetupMug k0 + k3, seed 0, b1q (suffix _b1q), logs/exp38/. It took the GPU freed by I6 inverse shard 1.
  k5 + k8 go on the next free GPU.
- [20:13] e38-cm-k03 was preempted twice in its first ~30 min (19:54 and ~20:10); it requeues and resumes.
  e38-cm-k58 (job 4219776, k5 + k8, same recipe) was submitted at 20:12 into the GPU freed by I6 inverse shard 0;
  it started on holygpu8a09303. If k03 keeps getting preempted, it moves to non-preemptible kempner (steering budget
  rule: kempner when requeue is backlogged). An in-place scontrol partition move was refused by the submit filter;
  the job stays on requeue.
- [20:20] Both e38 jobs were preempted again (k58 at 20:17, 5 min after starting: 3 preemptions in 30 min on
  requeue). Both were moved, still pending, to non-preemptible kempner with
  `scontrol update Partition=kempner Gres=gpu:1 NumCPUs=16`. That form passes the submit filter; Partition alone
  did not. Same resources and job count; logged in COORDINATION.txt.
- [20:20] **Second task: TurnOffStove (pi0.5 base .14; GR00T base ~.32).** k0 + k3 go on the 4th steering GPU now,
  k5 + k8 when I6 t2i-1 frees its GPU (~21:15). Same b1q recipe, seed 0.
  - Why: GR00T DSRL did NOT learn on TurnOffStove at any k (exp35 T2: gains -.04 to +.02). It and
    PickPlaceDrawerToCounter are GR00T's two non-learning tasks. The pi0.5 run tells whether that failure belongs to
    the task or to the model.
  - **Prediction P2** (deterministic, 300k, seed 0): the failure belongs to the task. At most 1 of the 4 k reaches
    its own base + .08.
    - Falsified if 2 or more k gain >= .08. That would make the GR00T failure model-specific; pi0.5's lower base
      (.14) leaves more room.
- [20:23] Correction to the 20:20 move: kempner is A100-40GB (cc8.0) only, so the moved jobs' cc9.0 constraint
  became BadConstraints there. All three e38 jobs are back on kempner_requeue (H100 / H200, two runs per GPU). They
  will be preempted at times; every run resumes from its 10k-step checkpoint.
  - Not used: kempner A100-40GB, one run per GPU. That would need 4 GPUs for 4 runs, and two pi0.5 processes (~20 GB
    each with 7 EGL envs) do not fit in 40 GB.
  - Job 4221088 = e38-ts-k03 (TurnOffStove k0 + k3, P2).
- [20:56] Base evals (50 held-out seeds, Gaussian w, after the preemptions; checkpoints written):
  - CoffeeSetupMug: k0 .22, k3 .24. The screen gave .19 on fewer episodes.
  - TurnOffStove: k0 .22, k3 .24. The screen gave .14. The equal rates across tasks are a coincidence: the success
    strings differ episode by episode.
  - Base eval ~10-12 min per run (7 envs; mean successful length CoffeeSetupMug ~515, TurnOffStove ~405 steps).
  - e38-cm-k03 and e38-ts-k03 are training. e38-cm-k58 is pending on requeue (Priority).
- [21:35] Training rate (H100 / H200, two runs per GPU): one round of 7 episodes is ~4,200 env steps.
  - Each round takes ~76-105 s of collection plus ~315-410 s of updates (19-25 ms per update, UTD 20 on 5-step
    chunks).
  - 300k env steps is therefore ~8-10 h of training, plus ~1.5 h of evals.
  - Early warning: train success drops to 0 once the updates start, on every run.
    - CoffeeSetupMug k0: .00 / .29 / 0 / 0 / 0. k3: 0 x 5.
    - TurnOffStove k0: .29 / .14 / .14 / 0. k3: .43 / 0 / 0 / 0.
    - CoffeeSetupMug k5: .43 / 0 / 0.
    - The base rate is ~.22, so 7 failures out of 7 has p ~ .2 per round; several zero rounds in a row is unlikely
      by chance.
  - Q stays inside the clip. CoffeeSetupMug k3 drifts down (-80 to -142), the others sit at -20 to -48.
  - Entropy is at its target (-18).
  - GR00T b1 dipped too early on (CoffeeSetupMug at 50k: .28 / .32 vs base .40 / .34) before recovering.
  - **Decision rule:** if the 50k stochastic evals are all <= .06 (a collapse like GR00T's b2.5), check the
    saturation of the actor's z, as in exp35 01:30, before reading the run further.
- [22:05] ~40k env steps on the first pairs (k5 / k8 at ~29k; TurnOffStove k5 / k8 at ~14k). All 4 jobs running.
  - Mean train success since updates began:
    - CoffeeSetupMug: k0 .02, k3 .01, k5 .02, k8 .14 (base .22-.24);
    - TurnOffStove: k0 .15, k3 .14 (base .22 / .24).
  - CoffeeSetupMug at early k is still near 0 after ~30k steps of updates. The latest k (k8), whose noise has the
    least authority, is the only one near base.
  - The 50k stochastic evals (~22:30-23:00) decide between a transient dip and a collapse (the 21:35 decision rule).
- [22:25] **50k stochastic evals, CoffeeSetupMug: k0 0 / 50, k3 0 / 50** (bases .22 / .24). Collapsed.
  - The 21:35 decision rule triggered. Diagnosis with exp35's scripts/exp35/diag/buffer_z_stats.py on the 50k
    replay buffers (srun --overlap in the training jobs). Bound b = 1; "saturated" means |z| > .92 b:

    | Buffer eighth | CoffeeSetupMug k0: abs z / saturated / per-dim mean | k3 | TurnOffStove k0 |
    |---|---|---|---|
    | 1st (mostly the N(0, I) warm-up) | .74 / .30 / .13 | .74 / .30 / .13 | .76 / .32 / .11 |
    | 2nd | .71 / .30 / .40 | .72 / .32 / .49 | .70 / .28 / .37 |
    | 4th | .75 / .35 / .35 | .77 / .40 / .48 | .74 / .34 / .36 |
    | 8th | .74 / .35 / .34 | .73 / .34 / .35 | .74 / .34 / .36 |

    - NOT the GR00T b2.5 failure: saturation stays flat at .30-.40 and does not climb toward the bound.
    - What changes at once when the updates start is the per-coordinate MEAN of z: from .1 to .35-.5. The actor
      settles on one shared offset of ~.4 sigma on all 36 low-frequency coefficients, then holds it. TurnOffStove
      has the same offset and keeps some successes (train ~.15); CoffeeSetupMug does not.
    - Successful terminals in the buffer, per eighth:
      - CoffeeSetupMug: 1 / 1 / 0 / 1 / 0 / 0 / 0 / 0 (k0) and 0 / 0 / 0 / 0 / 0 / 0 / 1 / 0 (k3);
      - TurnOffStove k0: 3 / 0 / 1 / 3 / 0 / 1 / 2 / 0.
      - The critic has almost no positive signal on CoffeeSetupMug, so the offset is a prior-free drift rather than
        anything learned from success.
  - This is the early DSRL dip seen in exp13 and exp35, deeper on pi0.5 (0 vs GR00T's .28 / .32 at 50k).
  - Decision: the runs keep their 300k budget; P1 / P2 are judged at 300k as written. No method change: rule 5
    requires any modification to beat the unmodified recipe at all k.
  - Recovery check, the same rule as exp35 23:57: if CoffeeSetupMug k0 / k3 are both still < .10 at 150k, the
    recipe does not recover on pi0.5 within budget, and that is the P1 result.
- [22:58] 50k stochastic evals (50 held-out seeds). Bases in parentheses:

  | Task | k0 | k3 | k5 | k8 |
  |---|---|---|---|---|
  | CoffeeSetupMug | 0 (.22) | 0 (.24) | .04 (.20) | .24 (.28) |
  | TurnOffStove | .18 (.22) | .16 (.24) | (at 47k) | (at 47k) |

  - On CoffeeSetupMug the dip shrinks monotonically with k: -.22 / -.24 / -.16 / -.04. A later k gives the agent's
    noise less authority, so a badly calibrated early actor does less damage. That is the same window effect that
    selection showed, here in its harmful direction.
  - TurnOffStove dips only mildly (-.04 / -.08). Its buffer has ~4x more successes (22:25 diagnosis).
  - Training success over the last 5 rounds: CoffeeSetupMug k0 / k3 now show sporadic successes (.14-.29 in 2 of 5
    rounds); k5 is still 0 x 5; k8 is ~.2.
  - Next evals at 100k (~01:00-01:30).
- [23:44] TurnOffStove 50k evals: k5 .20 (base .18), k8 .28 (base .22). So TurnOffStove at 50k is k0 / k3 / k5 / k8 =
  .18 / .16 / .20 / .28; the dip appears only at k0 and k3.
  - CoffeeSetupMug k0 / k3 have reached 100k; their training success is recovering (k0 last 6 rounds mean .19, k3
    .07).
  - Faster than estimated: ~100k env steps in ~2.8 h, so a run takes ~9 h. Finals are due ~05:00-07:00.
- [23:59] **CoffeeSetupMug 100k stochastic: k0 .26 (base .22; 0 at 50k), k3 .14 (base .24; 0 at 50k).** The dip
  was transient, as on GR00T. k0 is already above its base. k3 is still .10 below its base but has left 0.
  - The 150k recovery rule (22:25: both < .10) is already moot.
  - P1 is judged at 300k.
- [00:51, 12-22] All 100k stochastic evals are in. Columns: base / 50k / 100k.

  | Task | k0 | k3 | k5 | k8 |
  |---|---|---|---|---|
  | CoffeeSetupMug | .22 / 0 / .26 | .24 / 0 / .14 | .20 / .04 / .20 | .28 / .24 / .18 |
  | TurnOffStove | .22 / .18 / .14 | .24 / .16 / .18 | .18 / .20 / .22 | .22 / .28 / .20 |

  - Every 100k eval is within .10 of its own base. No gain yet anywhere.
  - The CoffeeSetupMug dip has healed at k0 / k5. Q is steady at -33 to -46.
  - GR00T on CoffeeSetupMug was also flat at 100k (k0 .32, k2 .34 vs bases .40 / .34) and gained only by 200-300k.
  - e38-cm-k58 was preempted once more (restarted ~23:56) and resumed from its checkpoint.

[01:50, 12-22] 150k stochastic evals (n=50) are in for CoffeeSetupMug k0 and k3. Columns: base / 50k / 100k / 150k.
- k0: .22 / 0 / .26 / **.38** (+.16 over base)
- k3: .24 / 0 / .14 / **.32** (+.08 over base)

These are the first evals above base + .08, the P1 threshold, which is judged on the deterministic finals. The order
k0 > k3 matches GR00T, where the gain shrank with k. The k5/k8 runs (CoffeeSetupMug at 143k/134k) and the TurnOffStove
runs have no 150k eval yet; TurnOffStove k0 and k3 are evaluating now.

e38-ts-k58 (4227417) was preempted again and is PENDING (Priority). It resumes from its 140k checkpoint
(k5 141k / k8 139k at the preemption) and loses at most ~10k env steps per run. No action needed.

Prediction for the next read (written before seeing it): CoffeeSetupMug k5 at 150k ≥ .20, and k8 at 150k ≤ .32 (the
gain is smaller at late k). TurnOffStove k0 and k3 at 150k within .10 of base (P2: no learning).

[02:50, 12-22] 150k stochastic evals (n=50), all except TurnOffStove k5/k8. Columns: base / 100k / 150k / gain over base.

| run | base | 100k | 150k | gain |
|---|---|---|---|---|
| CoffeeSetupMug k0 | .22 | .26 | .38 | +.16 |
| CoffeeSetupMug k3 | .24 | .14 | .32 | +.08 |
| CoffeeSetupMug k5 | .20 | .20 | .22 | +.02 |
| CoffeeSetupMug k8 | .28 | .18 | .14 | −.14 |
| TurnOffStove k0 | .22 | .14 | .12 | −.10 |
| TurnOffStove k3 | .24 | .18 | .18 | −.06 |

Check of the 01:50 predictions:
- CoffeeSetupMug k5 ≥ .20: HOLDS (.22).
- CoffeeSetupMug k8 ≤ .32: HOLDS (.14).
- TurnOffStove k0 and k3 within .10 of base: HOLDS, but k0 is exactly at the edge (−.10).

On CoffeeSetupMug the gain now falls monotonically with k: +.16 / +.08 / +.02 / −.14 at k0/3/5/8, a spread of .30.
This contradicts the shape P1 predicted, which was ≥3 of 4 k gaining ≥ .08 with spread ≤ .15. If it holds at 300k,
P1 FAILS on its spread clause: pi0.5 steering helps only at early flow steps (t ≥ .7). GR00T's k0..k3 cover
t = 1..~.25 in 4 steps, and its gain also shrank with k, but only from +.12 to +.06.

Caveat: n = 50 per eval gives SE ≈ .06–.07, so any single cell differing by ≤ .13 is within noise. The monotone order
across 4 k is the stronger evidence, but it is still one seed. I do not decide anything before the 300k deterministic
finals. If the shape persists, the planned follow-up is a second seed for k0 and k8 on CoffeeSetupMug only (2 runs). I
add no new k; the effect would be clearly beyond noise only if k0 − k8 ≥ .25 in both seeds.

e38-ts-k58 resumed (4227417, RUNNING 27 min), with TurnOffStove k5 at 146k and k8 at 155k. All 4 jobs are running.

Prediction for 200k (CoffeeSetupMug k0/k3 evaluating now): k0 ≥ .30 and k3 ≥ .24, and k8 < k0 at every later eval.

[03:55, 12-22] 200k stochastic evals (n=50). Columns: base / 150k / 200k / gain.

| run | base | 150k | 200k | gain |
|---|---|---|---|---|
| CoffeeSetupMug k0 | .22 | .38 | **.56** | **+.34** |
| CoffeeSetupMug k3 | .24 | .32 | **.46** | **+.22** |
| CoffeeSetupMug k5 | .20 | .22 | .16 | −.04 |
| CoffeeSetupMug k8 | .28 | .14 | (at 200k) | |
| TurnOffStove k0 | .22 | .12 | .20 | −.02 |
| TurnOffStove k3 | .24 | .18 | .14 | −.10 |

TurnOffStove k5 and k8 (150k): .20 and .22, both at base.

Check of the 02:50 predictions:
- CoffeeSetupMug k0 ≥ .30: HOLDS (.56).
- k3 ≥ .24: HOLDS (.46).
- k8 < k0 at every later eval: holds so far.

CoffeeSetupMug splits cleanly into two groups. k0 and k3 (t = 1 and .7) learn: +.34 and +.22, larger than GR00T's
+.06 to +.12. k5 and k8 (t = .5 and .2) do not. The k3 − k5 difference is .30; with SE ≈ .07 per eval that is ~3σ, and
the k0 − k5 difference is ~4σ. The window closes between t = .7 and t = .5. On LIBERO, pi0.5's critical window
(action midpoint) was at k7–8.5 (t ≈ .3–.15), and DSRL succeeded up to k6. So on RoboCasa the window is either earlier,
or k5 fails for a reason other than authority.

New diagnostic (written before running it): scripts/exp38/control_authority.py measures control authority
O(k) = Var_z(executed chunk | x_T) at step k / the same at k0. Here z is DSRL's own 3-mode low-frequency action
(lowfreq_noise, as in training) and the chunk is the first 5 steps × 12 dims, in normalized model space.
- States: 10 held-out reset seeds (20000+) × chunks 0/15/30 of an unsteered rollout.
- Draws: 8 base noises × 8 z draws per state.
- Cost: one GPU for minutes, as an overlap step in e38-cm-k58.

Prediction P5 (authority explains the k-curve):
- O(3) ≥ .5 and O(5) ≤ .3 on CoffeeSetupMug.
- Falsified if O(5) ≥ .5: then z still moves the chunk at k5 and the k5 failure is not missing authority. The
  candidates would be credit or optimization, e.g. the z effect being too state-specific to learn at UTD 20.

[04:07, 12-22] Control authority on CoffeeSetupMug: 30 states (10 seeds × chunks 0/15/30), 8 x_T × 8 z each.
O(k) is the mean over states of Var_z(chunk | x_T) at k / the same at k0, with bootstrap 95% CI.
Raw rows: $S/exp33_robocasa/exp38/authority_CoffeeSetupMug/authority.csv.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| O(k) | 1 | 1.07 | .84 | **.66** [.58,.75] | .42 | **.33** [.26,.40] | .19 | .10 | **.04** | .01 |
| chunk 0 | 1 | 1.15 | .78 | .56 | .34 | .30 | .16 | .07 | .03 | .01 |
| chunk 15 | 1 | 1.06 | .89 | .70 | .38 | .25 | .12 | .06 | .03 | .01 |
| chunk 30 | 1 | .99 | .84 | .73 | .54 | .42 | .28 | .17 | .07 | .02 |

P5 check:
- Clause 1, O(3) ≥ .5: HOLDS (.66).
- Clause 2, O(5) ≤ .3: FAILS narrowly (.33, CI .26–.40).
- The falsifier (O(5) ≥ .5) is not met.

So P5 partly holds. Authority falls smoothly and crosses .5 at k ≈ 3.7, between the learning k3 (.66) and the
non-learning k5 (.33). k8 keeps 4%, which fully explains its failure. k5 still keeps a third of k0's authority yet
gains nothing (−.04), so authority alone does not set a sharp threshold. The DSRL gain falls faster than authority:
+.34 / +.22 / −.04 against O = 1 / .66 / .33. Later in the task (chunk 30) authority lasts longer: O(5) = .42 there,
against .25–.30 earlier.

Caveats:
- The LIBERO midpoint of k7–8.5 came from a different measure: exp34/36 used full-dimensional re-noising (fresh noise
  mixed into the clean estimate) and the action-variance midpoint, not the lowfreq z of DSRL. The two cannot be compared
  directly, so "the RoboCasa window is earlier than LIBERO's" stays unestablished.
- Running the same z-authority measure on the LIBERO pi0.5 runs would settle it. That is queued for after the exp38
  finals, when a GPU frees, not now.

[04:53, 12-22] New stochastic evals (n=50):
- CoffeeSetupMug at 250k: k0 .46 (200k: .56), k3 .40 (200k: .46).
- CoffeeSetupMug k8 at 200k: .22 (base .28).
- TurnOffStove at 200k: k5 .16, k8 .22.

The k0 and k3 drops (−.10 and −.06) are within one-eval noise (the SE of a difference is ≈ .10). Both runs stay
+.16–.24 over base, and both still lead k5 and k8 (≤ base) by ≥ .18. The 02:50 prediction "k8 < k0 at every later eval"
holds so far. TurnOffStove is flat at all k (P2 on track).

Finals at 300k (stochastic + deterministic, n=50 each): CoffeeSetupMug k0 and k3 ~06:15, TurnOffStove k0 and k3
~07:30, the k5/k8 runs ~08:00–08:30. All 4 jobs are running.

[05:52, 12-22] Evals since 04:53 (stochastic, n=50):
- CoffeeSetupMug, final at 300k: k0 .44 and k3 .44 (both +.20 to +.22 over base). The deterministic finals are running.
- CoffeeSetupMug at 250k: k5 .28 (+.08, its first eval above base) and k8 .18.
- TurnOffStove at 250k: k0 .16 and k3 .24.

[06:20, 12-22] CoffeeSetupMug k0 and k3 finished (job 4212602 DONE). Finals at 300k (n=50):

| run | base | stoch | det |
|---|---|---|---|
| k0 | .22 | .44 | **.52** (+.30) |
| k3 | .24 | .44 | **.32** (+.08) |

The pooled base over the four runs' unsteered evals is .235 (n=200). k0 det is +.29 against it, k3 det +.09.

P1 stands at 2 of 4 so far, both exactly or above base + .08. It fails if k5 or k8 misses; k8 is near certain to miss
(stochastic ≤ base at every eval). Judged when the k5/k8 finals arrive.

The other three jobs were preempted around 06:05–06:10 and restarted on new nodes; they resume from their last
checkpoints, so the k5/k8 and TurnOffStove finals slip to ~08:30–09:30.

Plan change (freed GPU, steering at 4 GPUs): instead of the 02:50 plan (second seed for k0 and k8), I run a second seed
for k3 and k5. Reasons:
- k0 vs k8 is already supported by 5 consecutive evals plus authority (O(8) = .04).
- The open question is the k3 → k5 boundary. Single-seed k3 det .32 vs stoch .44 and k5's late .28 make it the
  uncertain part.
- Both runs pack on one GPU as before: e38-cm-k35s1, CoffeeSetupMug k3 and k5, seed 1, the same b1q recipe, 300k env
  steps (~10 h).

Prediction P6 (written before launch), using the mean of the stochastic and deterministic finals:
- seed-1 k3 ≥ .32 (≥ base + .08) and seed-1 k5 ≤ .28.
- Seed-pooled (s0 + s1), k3 − k5 ≥ .10.
- Falsified if seed-1 k5 ≥ seed-1 k3: then the k3/k5 boundary is seed noise, and the window claim rests only on
  k0/k3 vs k8.
[06:21, 12-22] Launched e38-cm-k35s1 = job 4325548 (kempner_requeue, 1 GPU). Steering: 4 GPUs (cm-k58, ts-k03, ts-k58, cm-k35s1).

[07:22, 12-22] TurnOffStove k0 and k3 finished (job 4221088 DONE). Finals at 300k (n=50):

| run | base | stoch | det |
|---|---|---|---|
| k0 | .22 | .24 | .24 |
| k3 | .24 | .18 | .24 |

Neither run learns: 0 of 2 so far reach base + .08, as P2 predicts. CoffeeSetupMug k5 final stoch is .16 (base .20);
its det eval and k8's finals are pending. e38-ts-k58 was preempted again (PENDING); e38-cm-k35s1 is running (~25k).

Same-measure LIBERO comparison. scripts/exp38/control_authority.py gains --w full: full Gaussian w over the whole
(H, 32) noise, exp15 pi05_windows' steering noise, plus the whole-chunk variance (vz_all). O_full(k) on the whole
chunk is then the same open fraction as the LIBERO pi0.5 "O_action": O_action(6) = .71–.76 on plain LIBERO tasks
(2026-12-20 entry); the action midpoint was 8.4–8.5 plain and 7.1–7.6 under shift.

Prediction P7 (written before running): on CoffeeSetupMug, O_full_action(6) ≤ .50. That is the pi0.5 window opening
earlier on RoboCasa than on LIBERO, consistent with the DSRL k-curve.
- Falsified if O_full_action(6) ≥ .65 (LIBERO-like). Then the RoboCasa k5 failure is not an earlier window. The
  candidates would be the lowfreq parametrization or the task's difficulty (base .2 vs LIBERO's base .14–.16, but
  LIBERO tasks are short).
- Same 30 states and seeds as the 04:07 lowfreq run; overlap step in e38-cm-k58.

[07:31, 12-22] (Timestamp fix: the entry above was written at 07:22, not 07:35.)

Full-noise authority on CoffeeSetupMug: the same 30 states, w ~ N(0, I) over the whole (H, 32) noise.
Raw rows: $S/exp33_robocasa/exp38/authority_full_CoffeeSetupMug/authority.csv. Bootstrap 95% CI in brackets.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| exec (first 5 steps) | 1 | 1.05 | .85 | .79 | .56 | .41 [.32,.52] | .28 | .16 | .08 | .02 |
| whole chunk (50 × 12) | 1 | .96 | .71 | .51 | .34 | .23 | **.14** [.12,.16] | .08 | .04 | .01 |
| lowfreq z, exec (04:07) | 1 | 1.07 | .84 | .66 | .42 | .33 | .19 | .10 | .04 | .01 |

P7: O_full_action(6) = .14 ≤ .50. HOLDS by a wide margin; on LIBERO pi0.5 it was .71–.76.
- Whole-chunk midpoint (O = .5): k ≈ 3.0 here vs 8.4–8.5 on plain LIBERO (7.1–7.6 under shift).
- Exec midpoint: k ≈ 4.4.

So the RoboCasa pi0.5 checkpoint commits its actions ~4–5 flow steps earlier than pi0.5 on LIBERO.

Caveat on comparability: pi05_libero predicts 10-step chunks of 7 dims, while this checkpoint predicts 50-step chunks
of 12 dims. "Whole chunk" therefore covers 10 vs 50 steps. The exec measure (5 executed steps on both) is the cleaner
comparison, and it still gives O(6) = .28 here. I have no LIBERO exec O(6) in the notes to quote, so the exec
comparison is left open.

Post hoc reading (a hypothesis, not a tested prediction): DSRL at step k learns where the exec open fraction is ≳ .5
and fails below.
- RoboCasa: k0/k3 (O_exec 1/.79) learn; k5/k8 (.41/.08) do not.
- LIBERO pi0.5: k0–k6 learn and k9 fails (O_action(6) .71–.76).
- SmolVLA (P4): k6 deficit with O_action(6) = .28.

All three agree with one threshold. A real test needs a k chosen in advance at O ≈ .5 on a new model or task. That is
the next design question, not a launch now.

[08:25, 12-22] CoffeeSetupMug k5 and k8 finished (job 4219776 DONE). All CoffeeSetupMug finals at 300k (n=50 each):

| k | base | stoch | det | mean of the finals (n=100) | vs own base | vs pooled base .235 |
|---|---|---|---|---|---|---|
| 0 | .22 | .44 | .52 | .48 | +.26 | +.245 |
| 3 | .24 | .44 | .32 | .38 | +.14 | +.145 |
| 5 | .20 | .16 | .28 | .22 | +.02 | −.015 |
| 8 | .28 | .14 | .28 | .21 | −.07 | −.025 |

P1 verdict, FAILS:
- Its first clause (≥ 3 of 4 k reach base + .08 deterministic) holds only formally: k0 yes, while k3 (.32) and k5
  (.28) sit exactly on the threshold and k8 misses.
- Its spread clause fails: the deterministic gains are +.30 / +.08 / +.08 / 0, a spread of .30 > .15.
- On the n=100 mean, gains are confined to k0 and k3, and k5/k8 sit at base. This is the shape the authority profile
  predicts.
- k5's det .28 against its stoch .16 is within the noise of two n=50 evals.

Comparison with GR00T (exp35, 2 seeds, det): CoffeeSetupMug k0..k3 = .50 / .52 / .45 / .42, all +.06 to +.12 over
base. pi0.5's early k gains more (+.26) and its late k nothing. The GR00T run never steered past t ≈ .25, and the GR00T
authority profile has not been measured.

Plan: an a-priori test of the threshold reading ("DSRL learns where O_exec ≳ .5").
1. Authority screen, now on 1 GPU (job e38-auth): pi0.5's other in-band tasks OpenStandMixerHead (.48),
   PickPlaceCounterToStove (.38), PickPlaceToasterToCounter (.33) and TurnOnElectricKettle (.29), lowfreq and full,
   10 seeds × 3 chunks each.
2. Decision rule (fixed now): take the task with the largest lowfreq O_exec(5).
   - If that is ≥ .55, train DSRL there at k5 plus k0 as the learnability control, packed on 1 GPU.
     Prediction: k5 gains ≥ .10 over base on the mean of its finals.
   - If no task reaches .55, take the task with the smallest O_exec(3) and train at k3 plus k0.
     Prediction: k3 does NOT gain if O_exec(3) ≤ .4.
   - Either way, the k is chosen from authority alone, before any training on that task.
[08:27, 12-22] e38-auth = job 4342054 (kempner_requeue, 1 GPU). Steering: ts-k58, cm-k35s1 and e38-auth = 3 GPUs.

[09:10, 12-22] Authority screen, lowfreq z (DSRL's own action), executed chunk, 29–30 states per task. The
full-noise pass is still running.

| task (pi0.5 base) | O(3) | O(4) | O(5) | O(6) |
|---|---|---|---|---|
| OpenStandMixerHead (.48) | .64 | **.39** | .24 | .14 |
| PickPlaceCounterToStove (.38) | .71 | .49 | .35 | .22 |
| PickPlaceToasterToCounter (.33) | .78 | **.58** | .44 | .29 |
| TurnOnElectricKettle (.29) | .75 | .57 | .39 | .26 |
| CoffeeSetupMug (ref) | .66 | .42 | .33 | .19 |

Decision rule of 08:25:
- No task has O(5) ≥ .55, so branch 2 applies: the task with the smallest O(3) is OpenStandMixerHead (.64).
- Branch 2 only predicts "no gain" when O(3) ≤ .4. At .64, the threshold reading predicts k3 LEARNS there, the same as
  on CoffeeSetupMug, so the run would not discriminate.

Plan change (logged): use the same k on two tasks whose O straddles .5. Every task crosses .5 between k3 and k5, and
at k4 (t = .6) the tasks differ most.

Prediction P8 (fixed before any training on these tasks; gains = mean of the stochastic and deterministic finals at
300k, n=100, vs each run's own base eval):
- (a) PickPlaceToasterToCounter k4 (O = .58): gain ≥ +.10.
- (b) OpenStandMixerHead k4 (O = .39): gain ≤ +.05.
- Validity condition: each task's k0 control gains ≥ +.10. If a control fails, that task's k4 verdict is void (the task
  is not learnable by this recipe).
- The threshold reading is falsified if (a) fails while its control holds, or if (b) gains ≥ .10 while (a) holds.

Launch:
- e38-tt-k04 now (PickPlaceToasterToCounter k0 + k4, seed 0, b1q, 1 GPU; steering 4 GPUs incl. the e38-auth screen).
- e38-sm-k04 (OpenStandMixerHead k0 + k4) when e38-auth or e38-ts-k58 frees a GPU.
[09:12, 12-22] e38-tt-k04 = job 4352961.

[09:52, 12-22] e38-auth finished. Full-noise O on the same 29–30 states per task:

| task | lowfreq exec O(4) | full exec O(3) / O(4) / O(5) | full whole-chunk O(4) | midpoint (whole chunk) |
|---|---|---|---|---|
| OpenStandMixerHead | .39 | .64 / .45 / .28 | .26 | k ≈ 2.6 |
| CoffeeSetupMug | .42 | .79 / .56 / .41 | .34 | k ≈ 3.0 |
| TurnOnElectricKettle | .57 | .76 / .63 / .46 | .35 | k ≈ 3.2 |
| PickPlaceCounterToStove | .49 | .73 / .57 / .39 | .41 | k ≈ 3.5 |
| PickPlaceToasterToCounter | .58 | .82 / .69 / .50 | .50 | k ≈ 4.0 |

All three measures rank the tasks the same way at k4, with the toaster task the latest and the mixer task the earliest,
so P8's two tasks straddle the threshold under every measure. Across the 5 tasks, pi0.5's RoboCasa window midpoint
lies at k 2.6–4.0 (t ≈ .74–.6), far earlier than LIBERO's 8.4.

Other results:
- TurnOffStove k8 final: stoch .14, det .12 (base .22). TurnOffStove k5 final stoch .24 (base .18); its det eval is
  running.
- Seed 1 CoffeeSetupMug at 100k: k3 .10 (base .22) and k5 .20 (base .12). This is the same early dip seed 0 showed at
  50–100k, so nothing to read yet.
- e38-tt-k04 (4352961) was preempted after its base evals (toaster k0 base .44, k4 base .40) and is PENDING.
- e38-sm-k04 = job 4361841 submitted.
- Steering: ts-k58 and cm-k35s1 running, tt-k04 and sm-k04 pending = 4 GPUs.

[10:50, 12-22] TurnOffStove k5 finished (job e38-ts-k58 DONE). Final at 300k: stoch .24, det .26 (base .18).
TurnOffStove deterministic finals vs own base: k0 .24 (.22, +.02), k3 .24 (.24, 0), k5 .26 (.18, +.08), k8 .12
(.22, -.10).
- **P2 HOLDS**: 1 of 4 k reaches base + .08 (k5, exactly on the line; mean of stoch+det is +.07). The TurnOffStove
  failure belongs to the task, as on GR00T, not to the model.
- P8 base evals: OpenStandMixerHead k0 .64, k4 .66 (high base; the k0 control needs >= .74 to count). Toaster k0
  .44, k4 .40. Both P8 jobs are now running. e38-cm-k35s1 (P6) was preempted and is PENDING.

Plan addition: P9, within-task straddles (one free GPU after ts-k58). P8 compares two tasks, so a task-difficulty
difference could mimic the threshold. P9 moves k across O = .5 inside each P8 task. Exec O, lowfreq / full:
- OpenStandMixerHead k3: .64 / .64 (above the threshold; mixer k4 is .39 / .45, below it).
- PickPlaceToasterToCounter k6: .29 / .35 (below the threshold; toaster k4 is .58 / .69, above it).

- **Prediction P9** (gain = mean of stoch+det finals at 300k vs own base, n=100, seed 0, b1q):
  - (a) Mixer k3 gains >= +.10.
  - (b) Toaster k6 gains <= +.05.
  - Validity: as in P8, a task's verdict is void if its k0 control gains < +.10.
  - Falsified if (a) fails while the mixer control holds, or if toaster k6 gains >= .10 while the toaster control
    holds.
  - Together with P8, a holding P9 gives, inside each task, learning on the high-O side and none on the low-O side.
- Launch: e38-p9 (OpenStandMixerHead k3 + PickPlaceToasterToCounter k6, 1 GPU). Steering goes to 4 GPUs: tt-k04,
  sm-k04, p9 and cm-k35s1 (pending).
[10:51, 12-22] e38-p9 = job 4371117.

[11:48, 12-22] All 4 steering jobs are RUNNING: cm-k35s1 (resumed), tt-k04, sm-k04, p9.
- P9 base evals: OpenStandMixerHead k3 .58, PickPlaceToasterToCounter k6 .42.
- Mixer at 50k (stochastic): k0 .60 (base .64), k4 .70 (base .66). Too early to read; seed 0 CoffeeSetupMug was at 0
  at 50k.
- No other new evals.

[12:47, 12-22] All 4 jobs are running. cm-k35s1 was preempted once more and resumed on holygpu8a09304.
50k stochastic evals (n=50):

| run | base | 50k |
|---|---|---|
| toaster k0 | .44 | .16 |
| toaster k4 | .40 | .58 |
| mixer k3 | .58 | .74 |
| toaster k6 | .42 | .48 |

- Seed-1 CoffeeSetupMug k5 at 150k: .18 (base .12).
- None of these is read before 300k. 50k numbers swing widely: seed 0 CoffeeSetupMug k0 went 0 -> .48.

[13:46, 12-22] 100k stochastic evals (n=50):

| run | exec O lowfreq / full | base | 50k | 100k |
|---|---|---|---|---|
| toaster k0 | 1 | .44 | .16 | .78 |
| toaster k4 | .58 / .69 | .40 | .58 | .54 |
| mixer k0 | 1 | .64 | .60 | .92 |
| mixer k4 | .39 / .45 | .66 | .70 | .84 |

- Early signal against P8(b): mixer k4 is +.18 over its base at 100k, where P8 predicts <= +.05 at 300k. Its k0
  control is also high (+.28), so the mixer verdict is valid if this holds.
- If mixer k4 ends >= +.10, P8 is falsified in its second clause. The O ≈ .5 reading would then be wrong as a hard
  threshold, at least on an easy task: base .65, short episodes ~210 steps.
  - Candidate explanation, logged now and not tested: on a task the base mostly solves, the small exec authority left
    at k4 is enough to fix the few failing states.
  - P9(a), mixer k3, would then be uninformative (it should also gain).
- Seed-1 CoffeeSetupMug k3 at 150k: .10 (base .22); seed 0 was .32 at 150k. k5 is at .18 (base .12). P6 is at risk:
  its first clause needs s1 k3 >= .32 at 300k.
- Judged only at 300k, as written. Nothing changes in the runs.

[14:45, 12-22] Stochastic evals (n=50):
- Mixer at 150k: k0 .86, k4 .84 (bases .64 / .66). Mixer k4 holds at +.18. P9 mixer k3 at 100k: .80 (base .58).
- Toaster k6 at 100k: .46 (base .42).
- Seed-1 CoffeeSetupMug at 200k: k3 .18 (base .22), k5 .24 (base .12). Seed 1 now has k5 above k3, the reverse of
  seed 0 (k3 .46 / k5 ~.20 at 200k). P6 is falsified if s1 k5 >= s1 k3 at 300k, which is the current trend.
- Working reading, to be judged at the finals: the seed-0 CoffeeSetupMug k3 >> k5 gap and the "O ≈ .5 threshold" may
  be seed noise plus one task. Two independent signs point the same way:
  - mixer k4 (O .39) learning;
  - seed-1 k5 ≥ k3.
  - If both hold at 300k, the threshold claim is withdrawn. The RoboCasa statement then reduces to: k0 learns best;
    gains fall with k only where O falls below ~.2 (k8: −.07 on CoffeeSetupMug, −.10 on TurnOffStove).
- Jobs: sm-k04 was preempted (PENDING, BeginTime requeue). p9 was preempted and resumed. tt-k04 and cm-k35s1 are
  running.

[15:44, 12-22] Toaster at 150k (stochastic): k0 .78 (base .44), k4 .66 (base .40). Both learn; k0 is ahead by .12.
- Both P8 toaster clauses are on track.
- All 4 jobs are running; sm-k04 resumed after its preemption. No other new evals.

[16:43, 12-22] Latest stochastic evals (n=50), gain over own base:

| task | k0 | k3 | k4 | k6 |
|---|---|---|---|---|
| toaster (200k / 150k for k6) | .92 (+.48) | – | .70 (+.30) | .34 (−.08) |
| mixer (200k / 150k for k3) | .94 (+.30) | .82 (+.24) | .78 (+.12) | – |

Seed-1 CoffeeSetupMug at 250k: k3 .10 (base .22), k5 .18 (base .12). Neither learns. P6 heads to FAIL: s1 k3 is far
below .32, and s1 k5 > s1 k3.

Emerging picture, to be judged at the 300k finals: within each task the gain falls steadily with k.
- Toaster: +.48 / +.30 / −.08 at k0 / k4 / k6.
- Mixer: +.30 / +.24 / +.12 at k0 / k3 / k4.
- This is a graded decline, not a cliff at O ≈ .5. Mixer k4 (O .39) still gains, and toaster k6 (O .29) does not.
- In both tasks the gain stays roughly proportional to exec O with an offset. If P8(b) fails, a graded law fits
  better than a threshold. Candidate law, to be tested after the finals by pooling all (task, k) points: gain/gain(k0)
  vs O(k).
- Seed 1's CoffeeSetupMug learns at neither k3 nor k5. Seed 0 learned at k3 (+.14), so CoffeeSetupMug is a
  seed-sensitive task at mid k: few-seed comparisons there are unreliable.

[17:45, 12-22] e38-cm-k35s1 finished (DONE). Seed-1 CoffeeSetupMug finals at 300k:

| k | base | stoch | det | mean (n=100) |
|---|---|---|---|---|
| k3 | .22 | .22 | .34 | .28 |
| k5 | .12 | .20 | .22 | .21 |

- **P6, judged as written:**
  - s1 k3 >= .32: FAILS (.28).
  - s1 k5 <= .28: holds (.21).
  - Seed-pooled k3 − k5 >= .10: holds (k3 (.38+.28)/2 = .33, k5 (.22+.21)/2 = .215, gap .115).
  - Falsifier "s1 k5 >= s1 k3": not met (.21 < .28). P6 is not falsified, but holds weakly; its first clause fails.
- The bases are evals of the same unsteered policy: z = 0 at any k gives the base noise, as in exp35. Their spread
  across the 6 CoffeeSetupMug runs (.12–.28, n=50 each) is sampling noise. Against the pooled CoffeeSetupMug base
  (.213, n=300), the seed-1 gains are k3 +.07 and k5 0.
  - Seed-0 gains against the pooled base: k0 +.27, k3 +.17, k5 +.01, k8 −.00.
  - From now on gains are read against the pooled per-task base. Choice logged PENDING. It is more precise than
    each run's own n=50 base, and the own-base numbers stay in the tables.

Plan: one GPU is free. P10 adds an out-of-sample point for the graded-vs-threshold question.
- A rough graded fit on the points so far: gain(k) / gain(k0) ≈ clip((O_lowfreq(k) − .25) / .45, 0, 1). Points used:
  toaster k4 / k6, mixer k3 / k4, CoffeeSetupMug k3 / k5 / k8; partly from pre-300k evals, so not final.
- TurnOnElectricKettle k5 has exec O lowfreq .39 / full .45, the same O as mixer k4, on a fifth task with no runs yet.
- **Prediction P10** (gain = mean of stoch+det finals at 300k vs the pooled kettle base, seed 0, b1q):
  - Kettle k5 gains >= +.08, with gain(k5) / gain(k0) in [.1, .6]. The graded fit gives .31.
  - The threshold reading predicts <= +.05.
  - Validity: void if kettle k0 gains < +.15.
  - Falsifies the graded fit if k5 gains <= 0 while k0 gains >= +.20.
  - One run cannot settle this, since the noise SE of a gain is ~.07. P10 is one more point for the pooled law, which
    is fit and judged on all (task, k) finals once P8 / P9 / P10 land.
- Launch: e38-p10 (TurnOnElectricKettle k0 + k5, 1 GPU). Steering stays at 4 GPUs.
[17:46, 12-22] e38-p10 = job 4467098. Also on toaster k6 at 200k: .48 (base .42).

[18:42, 12-22] Preemptions: tt-k04 and p10 are requeued (BeginTime), sm-k04 is PENDING (Priority). p9 is running.
- Toaster k0 at 250k: .72 (from .92 at 200k; 50k-scale swings).
- Mixer k3 at 200k: .92 (base .58). Toaster k6 at 200k: .48 (base .42).
- P10 base evals: kettle k0 .18, k5 .26 (pooled kettle base .22).
- Finals slip by the preemption time. No action.

[19:41, 12-22] All 4 jobs are running again. 250k stochastic evals (n=50), gain vs the pooled base (toaster .42, mixer .63):

| task | k0 | k3 | k4 | k6 |
|---|---|---|---|---|
| toaster | .72 (+.30) | – | .72 (+.30) | .54 (+.12) |
| mixer | .94 (+.31) | – | .88 (+.25) | – |

Mixer k3 is .92 at 200k.
- At 250k, toaster k4 equals k0, and toaster k6 (O .29) has climbed to +.12: .34 / .48 / .54 over 150 / 200 / 250k.
  P9(b) (<= +.05) is now at risk too.
- If toaster k6 ends >= +.10, gains at 300k would be nearly flat in k down to O ≈ .3. The k-dependence would then be
  mostly in learning speed, not in the final level.
  - Toaster k6 lags k0 by ~100k: k0 was at .78 by 100k, k6 still .46.
  - The 300k budget would then measure "how fast", not "how far".
  - This would also reconcile CoffeeSetupMug: there, k0 / k3 needed 150–200k to rise.
  - Test after the finals: steps-to-half-gain per (task, k) from the eval curves, against O. No new runs needed.

[20:40, 12-22] OpenStandMixerHead finals at 300k (sm-k04 is ending):

| k | exec O lowfreq | own base | stoch | det | mean (n=100) | gain own / pooled base (.627) |
|---|---|---|---|---|---|---|
| k0 | 1 | .64 | .94 | .92 | .93 | +.29 / +.30 |
| k4 | .39 | .66 | .80 | .88 | .84 | +.18 / +.21 |

- **P8(b) FAILS**: mixer k4 gains +.18 against <= +.05 predicted, with a valid control (k0 +.29). P8 as a whole is
  falsified if (a), toaster k4 >= +.10, holds; toaster k4 is +.32 over its own base at 250k, so this is almost certain.
  The O ≈ .5 threshold reading is withdrawn for RoboCasa pi0.5.
- The rough graded fit (17:45) predicted a ratio of .31 for mixer k4; the observed ratio is .62–.70. That fit also
  underpredicts.
- Working hypothesis H-speed: k sets the learning speed more than the final level.
  - Toaster k6 is still climbing at 250k.
  - Mixer k4 reaches 90% of k0's level.
  - CoffeeSetupMug k0 / k3 needed 150–200k before rising.
  - The 300k budget truncates slow runs, so the "window" seen at 300k would be partly a sample-efficiency window.

- **Prediction P11** (H-speed, CoffeeSetupMug seed 0, b1q, 600k env steps, fresh runs, suffix _b1q600):
  - (a) k5 (O .33; 0 gain at 300k on both seeds): its mean of the stoch+det finals at 600k is >= .35, against the
    pooled base .213 and k0's 300k level .48.
  - (b) k8 (O .04): stays <= .28 at 600k, so no gain. Under H-speed, k8 would need ~25x k0's steps.
  - (c) The k5 curve reaches .35 only after 300k env steps.
  - Falsified if k5 at 600k is <= .28, which means k5 is limited in level, not only in speed.
  - The other branch: if (a) holds but (c) fails (k5 >= .35 by 300k), seed noise explains the 300k results rather
    than speed.
  - Fresh runs rather than extending the finished ones, because the replay buffer is sized from --total_env_steps. The
    k5 / k8 runs at 300k serve as the same-seed matched references up to 300k: same seed, same code, so the same
    trajectory up to 300k except for GPU nondeterminism.
- Launch: e38-p11 (CoffeeSetupMug k5 + k8, --total_env_steps 600000), when sm-k04 frees its GPU. ~20 h of running
  time, resuming through preemptions.

[21:12, 12-22] tt-k04 and sm-k04 are DONE. PickPlaceToasterToCounter finals at 300k (pooled toaster base .42, from k0 .44 / k4 .40 / k6 .42):

| k | exec O lowfreq | stoch | det | mean (n=100) | gain own base / pooled |
|---|---|---|---|---|---|
| k0 | 1 | .86 | .88 | .87 | +.43 / +.45 |
| k4 | .58 | .78 | .82 | .80 | +.40 / +.38 |
| k6 | .29 | .42 | .52 | .47 | +.05 / +.05 |

- **P8(a) HOLDS** (toaster k4 +.40, control +.43). **P8 is FALSIFIED** through (b): mixer k4 +.18 with a valid control.
- **P9(b) HOLDS**, on the line: toaster k6 +.05 <= +.05, control valid. P9(a), mixer k3, is pending; it was .80 at
  250k.
- H-speed takes a hit on the toaster: k6 did not keep climbing (250k .54, then 300k .42 / .52). Toaster k6 looks
  level-limited near base, not slow. P11 still tests H-speed on CoffeeSetupMug k5.

All seed-0 finals so far, gain ratio = gain(k) / gain(k0) against pooled bases:

| task | k | exec O lowfreq | ratio |
|---|---|---|---|
| toaster | k4 | .58 | .84 |
| CoffeeSetupMug | k3 | .66 | .63 (seed 1: .26) |
| mixer | k4 | .39 | .70 |
| CoffeeSetupMug | k5 | .33 | .04 (seed 1: 0) |
| toaster | k6 | .29 | .11 |
| CoffeeSetupMug | k8 | .04 | 0 |

- The drop lies between O ≈ .39 (ratio .70) and O ≈ .33 (ratio ≈ 0): steep, at O ≈ .35 rather than .5.
- This is a POST HOC revision of the threshold. It counts only if confirmed out of sample, so P12 below tests it.

**Prediction P12** (revised threshold O* ≈ .35, out of sample; seed 0, b1q, 300k; ratio against the existing seed-0
k0 runs and pooled bases):
- (a) Toaster k5 (O .44): ratio >= .5, i.e. gain >= +.22.
- (b) Mixer k5 (O .24): ratio <= .3, i.e. gain <= +.09.
- Falsified if (a) gives a ratio < .3, or (b) gives a ratio > .5.
- (a) and (b) both on the wrong side means O does not order learnability across tasks at all.
- Mixed outcomes are reported as they are.

Launch:
- e38-p11 (CoffeeSetupMug k5 + k8, 600k).
- e38-p12 (PickPlaceToasterToCounter k5 + OpenStandMixerHead k5, 300k).
- Steering = p9 + p10 + p11 + p12 = 4 GPUs.
[21:14, 12-22] e38-p11 = job 4511080 (--total_env_steps 600000, suffix _b1q600); e38-p12 = job 4511081. Kettle 50k: k0 .00, k5 .30 (pooled base .22). Unstated choices, PENDING: P12 task/k choice; the P11 600k budget.

[22:12, 12-22] e38-p9 DONE. OpenStandMixerHead k3 final at 300k: stoch .90, det .90 = .90 (own base .58). The pooled
mixer base is .62 (k0 .64, k4 .66, k3 .58, k5 .60), so the gain is +.28 and the ratio to k0 (+.31 at pooled .62) is .90.
- **P9 HOLDS** in full: (a) mixer k3 +.28 >= +.10; (b) toaster k6 +.05 <= +.05. Both controls are valid.
- Mixer profile against the pooled base .62: k0 +.31, k3 +.28, k4 +.22. P12 adds mixer k5.
- New base evals:
  - P11: CoffeeSetupMug k5 .20, k8 .28. Pooled CoffeeSetupMug base is now .217 over 8 evals.
  - P12: toaster k5 .36 (pooled toaster .41 over 4), mixer k5 .60.

Plan: one GPU is free. **P13** completes a kettle profile on the fifth task, out of sample for O* ≈ .35.
- Kettle O lowfreq: k3 .75, k5 .39 (P10), k6 .26.
- **Prediction P13** (gain against pooled kettle bases, mean of stoch+det finals at 300k, ratio to kettle k0 from
  P10):
  - (a) Kettle k3 (O .75) ratio >= .5.
  - (b) Kettle k6 (O .26) ratio <= .3.
  - P10's k5 (O .39) then sits just above O*, where the revised reading predicts a ratio >= .5. This sharpens P10:
    graded fit .31, threshold O* ≈ .35 >= .5.
  - Validity: void if kettle k0 gains < +.15.
  - Falsified if (b) > .5, or if (a) < .3.
- Launch: e38-p13 (TurnOnElectricKettle k3 + k6, 1 GPU). Steering = p10 + p11 + p12 + p13 = 4.
[22:13, 12-22] e38-p13 = job 4524844. P13's k choice (k3 / k6) is PENDING as an unstated choice.

[23:11, 12-22] All 4 steering jobs (p10–p13) were preempted and are PENDING (Priority) on kempner_requeue. No new
evals. The kempner fallback is not usable: A100-40GB fits one pi0.5 process, not two (20:23 note). They resume from
checkpoints when nodes free. No action.

[00:10, 12-23] p11, p12 and p13 are running again; p10 is requeued (BeginTime). Only new eval: mixer k5 at 50k .78
(pooled base .62). Mixer k4 was .70 at 50k, so it is too early to read P12(b).

[01:07, 12-23] All 4 jobs are running. 50k evals: kettle k3 .14, k6 .42 (bases .20 / .26). CoffeeSetupMug 600k runs:
k5 .26, k8 .14. Too early to read anything.

[02:00, 12-23] User: the steering budget is now up to 6 jobs (requeue, kempner when needed). The paper is the target
(PAPER-UPGRADE-PLAN-2026-12-23.md). Two new jobs.

**P14, adaptive k where k matters** (hybrid SAC over k in 0..9 and z, b1q recipe, seed 0, 300k; trainer --mode
adaptive, unchanged since exp35). Fixed-k reference gains vs pooled bases: toaster k0 +.45 / k4 +.38 / k6 +.05; mixer
k0 +.31 / k3 +.28 / k4 +.22.
- (a) The k histogram of the final deterministic eval puts >= 60% of decisions on k <= 4 (where exec O >= .4) and
  <= 15% on k >= 7, on both tasks.
- (b) Adaptive final success (mean of stoch+det) is >= fixed-k0 − .10: toaster >= .77, mixer >= .83.
- Falsified if k <= 4 gets < 40% on a task. That would mean adaptive does not find a real timing window.
- Contrast: on LIBERO-PRO / GR00T, where fixed k is flat, the learned k stayed near uniform.

**P15, seed-1 replicate of the toaster window** (toaster k0 and k6, seed 1, b1q, 300k):
- k0 gains >= +.25; k6 gains <= +.10, against the pooled toaster base. Seed 0 was +.45 / +.05.
- Falsified if k6 seed 1 gains >= +.20.

Unstated choices (PENDING): rho = .5 entropy target (trainer default); P15 uses k0 / k6 and skips k4.
[02:02, 12-23] e38-p14 = job 4565215; e38-p15 = job 4565216. Steering = 6 jobs.
[02:05, 12-23] All 6 steering jobs are PENDING (Priority) on kempner_requeue; the queue was just preempted.
- Kempner is not a fallback for these packed jobs: A100-40GB fits 1 pi0.5 process, not 2.
- If they are still pending at the next tick, split P14 into two 1-run jobs on kempner, within the 6-job cap: finished
  jobs free slots, and moving needs a cancel + resubmit of my own pending job.
[02:10, 12-23] User authorized moving / cancelling my own jobs.
- Requeue had 914 pending. Moved P14 and P10 to kempner as e38-p14k (4565750) and e38-p10k (4565763).
- New script scripts/exp38/slurm/train_ngpu.sbatch: run i -> GPU i mod NGPU, so one pi0.5 run per A100-40GB.
- P10 resumes from its checkpoints.
[02:15, 12-23] Moved P13 and P15 to kempner too: e38-p13k 4566200, e38-p15k 4566207.
- Both had started RUNNING on requeue seconds before the cancel. P13 resumes from its last checkpoint, losing under 10k
  steps; P15 had only begun its base eval.
- Steering: p10k, p13k, p14k, p15k on kempner (8 A100s); p11 and p12 on requeue. 6 jobs.

[02:35, 12-23] **Factor probes F1 (noise schedule) and F2 (conditioning)**, per the PAPER-UPGRADE-PLAN §7 factor
table.
- Setup: inference only; the same 30 states and the same lowfreq-z authority protocol as the screen. Toaster and mixer.
  scripts/exp38/control_authority.py gains --num_steps and --no_prompt; rollouts stay at the policy's 10 steps.
- **F1 prediction:**
  - The window sits at a fixed noise level, not a fixed step fraction.
  - With O plotted against t = 1 − k/K, the midpoint (O = .5) for K = 5 / 10 / 20 agrees within ±.10 in t.
  - Falsified if the K=20 and K=5 midpoints differ by more than .15 in t.
- **F2 prediction (diagnostic, not a steering objective):**
  - With an empty prompt, the action spread at k0 (vz(0)) grows by ≥ 1.2×.
  - The midpoint moves by ≥ .5 step EARLIER, as under LIBERO-Plus shift: less certain policy, earlier window.
  - Falsified if the midpoint moves later by ≥ .5 step.
- Runs as an overlap step in e38-p11 (requeue H100, room for 2 more processes): two parallel processes (toaster,
  mixer), each K5 → K20 → no-prompt.
- Outputs: $R/exp38/authority_{K5,K20,noprompt}_<Task>.
[02:20, 12-23] Factor probes: first launch OOMed; relaunched.
- Both parallel probes died with GPU out-of-memory at 02:13 (7.6 GB allocation next to the two P11 training runs). The
  "room for 2 more processes" estimate in the 02:35 entry was wrong.
- Fix: new `--probe_batch` in control_authority.py splits the 64 probe samples into policy calls of 16. Same samples,
  same seeds, results equal up to batching rounding. Default 0 = old behaviour.
- factor_probe.sh now runs one probe process at a time (toaster K5 → K20 → no-prompt, then mixer). Relaunched as overlap
  step 4511080.2 (setsid, so it survives the shell). First logs: logs/exp38/factor_*_oom1.log.
- P11 (e38-p11) was itself requeued and restarted at 02:05; both of its runs resumed (~100k env steps).
[02:20, 12-23] **Kettle (TurnOnElectricKettle) early evals, P10 / P13** (stochastic success, n = 50):

| k | base | ~51k | ~102k |
|---|---|---|---|
| k0 | .18 | .00 | .06 |
| k3 | .20 | .14 | |
| k5 | .26 | .30 | .22 |
| k6 | .26 | .42 | |

- Kettle k0 is collapsing below its base (train_succ 0 at 117k). If k0 is still < +.15 over the pooled base at 300k,
  P10 is VOID by its own rule. A k0 failure here would be the first task where the earliest k loses to a later k on
  pi0.5 RoboCasa: no conclusion before 300k.
- Adaptive (P14) and seed-1 (P15) runs are still in their base evals on kempner.

[02:45, 12-23] **Q5 design: gradient guidance on pi0.5 RoboCasa** (PAPER-UPGRADE-PLAN §7; user: guidance with backprop
through the network). Same checkpoint, tasks and eval scenes (reset seeds 0..49) as the DSRL runs.
- Action convention, checked in the source:
  - pi0.5's 12-d action maps through robocasa's gym wrapper (unmap_action) straight to the PandaOmron controller.
  - Arm: OSC_POSE, input_type delta, input_ref_frame "base", 0.05 m per unit action, inputs clipped to [-1, 1].
  - state.end_effector_position_relative = robosuite's robot0_base_to_eef_pos (eef in the base "center" site frame).
  - So the energy works in the base frame: object position = base_mat^T (obj - base_pos), the same transform as that
    sensor.
- Energy ("reach", as exp19 on LIBERO):
  - Attractor from the integrated eef waypoints of the 5 executed actions to RoboCasa's "obj" (the item to pick).
  - Switched off once obj rises 3 cm.
  - Pick tasks only: toaster (bread from the toaster), CoffeeSetupMug (mug), PickPlaceCounterToStove. Mixer and
    kettle have no "obj" to reach.
- Gradient: OmniGuide's Tweedie estimate a_hat = x_t - t v(x_t), clipped gradient (alpha 1).
  - full_jacobian=1 backpropagates through the action expert. full_jacobian=0 uses the identity, the cheap variant.
- Code:
  - scripts/exp38/robocasa_guidance.py: conditions base / k<j>:lambda / k<a>-<b>:lambda / all:lambda, with x_T paired
    across conditions.
  - RoboCasaVecEnv.where(ids, name): a new worker command; existing commands are unchanged.
  - adsrl_pi0/guidance.py: guided_sample_actions gains a pos_scale kwarg; the default keeps LIBERO's value.
- Gate (running, overlap step in e38-p12, 4 envs):
  - parity: lambda 0 equals the DSRL sampler's unsteered chunk;
  - energy falls with lambda;
  - pos_scale = 0.05 × the least-squares realized / nominal ratio over 48 chunks.
  - Log: logs/exp38/guidance_gate_toaster.log.
- **G1 prediction (written before any RoboCasa guidance run).** Guidance timing on this checkpoint matches pi0.5 LIBERO
  (exp19), the opposite of DSRL on the same task:
  - At equal lambda, single-step k9 moves the executed actions (disp) ≥ 3× as much as k0.
  - k0 success is within ±.06 of base.
  - The best single step is k ≥ 6. k9 is within .06 of all-step guidance.
  - Falsified if the best single step is ≤ 3, or if k0 changes success by more than .10.
- **G2 prediction:** identity vs full Jacobian agree within .06 success at k ≥ 7 (a_hat → x_t as t → 0) and can differ
  at k ≤ 3.
- PENDING (user review):
  - the reach energy and its 3 cm switch-off;
  - alpha 1;
  - the lambda grid, set from the gate's energy / disp table;
  - pick tasks only;
  - reuse of exp19's Guided structure;
  - a measured pos_scale instead of the nominal 0.05.
[02:55, 12-23] **Guidance gate 1, toaster** (4 envs, nominal pos_scale 0.05 in the energy). Log:
logs/exp38/guidance_gate_toaster.log.
- Parity is exact: lambda 0 gives the DSRL sampler's unsteered chunk bit for bit, for both Jacobians.
- Kinematics, over 48 chunks of the unguided policy: the realized eef displacement is 0.225 × the nominal
  0.05 · Σ clip(a). Direction cosine: median .96, mean .85. Mean displacement 1.0 cm per 5-step chunk.
  - pos_scale = 0.01124 (LIBERO: 0.246 × 0.05).
- Energy and action change are tiny at exp19's lambdas. The object is 32–44 cm away; one chunk moves ~1 cm.

  | condition | full Jacobian: disp | applied | identity: disp | applied |
  |---|---|---|---|---|
  | k0:4 | .0010 | .000 | .0012 | .020 |
  | k9:4 | .0013 | .009 | .0030 | .020 |
  | all:4 | .0066 | .042 | .0118 | .204 |
  | all:16 | .0224 | .155 | .0408 | .815 |

- **Finding.** At k0 the backpropagated gradient is zero to 3 decimals (applied .000 vs .020 with the identity). At
  t = 1, pi0.5's clean estimate a_hat = x − v barely depends on x_T, so the gradient through the network vanishes.
  - This is the same property as the near-deterministic DSRL screen, seen through the Jacobian.
  - Next: log ||d a_hat / d x_t|| per k as its own curve (cheap, from the gate).
- lambda has to be ~10–100× larger for a visible change. The executed action is ~.18 units per step. Gate 2 runs
  lambda 64–640 at the measured pos_scale.
[03:05, 12-23] **Guidance gate 2, toaster** (pos_scale 0.01124). Log: logs/exp38/guidance_gate2_toaster.log.
Columns: disp = mean change of the executed actions vs the unguided chunk (action units, typical |a| ≈ .18 per step);
applied = summed norm of the push.

| condition | full Jacobian: disp | applied | identity: disp | applied |
|---|---|---|---|---|
| k0:640 | .0012 | .010 | .0209 | .730 |
| k3:640 | .0117 | .097 | .0274 | .731 |
| k6:640 | .0289 | .203 | .0365 | .732 |
| k9:640 | .0456 | .307 | .1073 | .731 |
| all:64 | .0202 | .139 | .0366 | .731 |
| all:256 | .0618 | .504 | .2810 | 2.906 |

- **Same push, 5× more action change late.** With the identity Jacobian the push is the same at every k (clipped,
  .73). The executed action moves .021 at k0 and .107 at k9: the remaining flow absorbs an early push of x_t.
  - The opposite of DSRL's noise channel, whose authority falls with k (O(k9) = .01).
  - Paper point: WHERE the intervention enters (the noise term vs the state x_t) decides which end of the trajectory
    it controls. Same model, same task.
- With the full Jacobian, the gradient itself is ~0 at k0 and grows with k (applied .010 → .307 at equal lambda): the
  clean estimate stops depending on x_t only near the end.
- **Launched** (overlap steps; no new jobs):
  - Full Jacobian, toaster, in e38-p12 (4 envs): base k9:2560 k0:2560 all:256 k6:2560 k3:2560. A single step gets
    10× the all-step lambda, so the summed lambda·|dt| is equal. Out: $R/exp38/guidance_full_toaster.
  - Identity Jacobian, toaster, in e38-p11 after the factor probes: k9:640 k0:640 all:64. Base is shared: same x_T
    seeding and scenes. Out: $R/exp38/guidance_ident_toaster.
- G1 as written. A sharper sub-prediction:
  - Full Jacobian k0:2560 changes the executed actions by < .01 and success by ≤ .04 vs base.
  - k9:2560 has disp ≥ .1.
- PENDING: equal summed lambda (single step = 10 × all-step); 4 envs (CPU sharing with P12's 14 env workers);
  lambda levels chosen from the gate.
[03:05, 12-23] Tick.
- **e38-p11 was preempted on requeue again** (pending at 02:59). That killed the factor-probe step.
  - Probe status: toaster K5 is complete (30 states); toaster K20 has 3 of 30 states.
  - The identity-guidance chain failed: srun into a pending job.
- **Moved P11 to kempner** as e38-p11k = job 4573009: 2× A100, one run per GPU, resumes from checkpoints.
  - It is pending: nodes down / reserved. Still 6 steering jobs.
- The identity-Jacobian guidance set, then the factor probes, now chain after the full-Jacobian guidance in e38-p12.
  - One GPU process at a time: p12's H100 has 12 GB free with the guidance running. A probe there could OOM the
    training runs.
  - Script: scripts/exp38/slurm/after_factor_guidance.sh.
- **Guidance, toaster, base condition** (no guidance; 50 scenes, x_T seeded per scene and chunk): success .48,
  lifted .96, 18 min with 4 envs. Consistent with the pooled DSRL base, .42 over 4 evals.
  - Lifted .96: the policy nearly always picks the bread up. Failures happen at placing.
  - So the reach energy, which switches off once the bread is lifted, can only change the approach phase. Expect
    small success effects. disp, the energy and time-to-lift are the primary readouts of WHEN guidance acts.
[03:12, 12-23] **"place" energy added** (robocasa_guidance.py --energy place).
- Reach until the bread is lifted, then an attractor to 10 cm above the plate, on for the rest of the episode. Same
  as exp19's place.
- Why: base lifts .96 but succeeds only .48, so placing is where the toaster task fails. Reach-only guidance cannot
  move success.
- Queued on e38-p12 after the identity set and the factor probes: base k9:2560 k0:2560 all:256 k5:2560.
  - Out: $R/exp38/guidance_place_toaster.
  - Chain script: scripts/exp38/slurm/after_chain_place.sh.
- **G3 prediction:**
  - place guidance at k9 (or all steps) changes toaster success by ≥ .08 vs its paired base, in either direction.
  - k0 changes it by ≤ .04.
  - Falsified if k0 moves success more than k9.
- PENDING: PLACE_Z .10 (exp19's), the energy on until the episode ends, plate as the receptacle.

[03:35, 12-23] **Guidance result 1, toaster, reach energy, full Jacobian** (50 paired scenes; same x_T per scene and
chunk; $R/exp38/guidance_full_toaster/episodes.csv). Columns: better / worse = scenes where the condition succeeds and
base fails, and the reverse; sign-test p over those discordant scenes; steps = mean episode length of successful
episodes; chunks = chunks before the bread is lifted.

| condition | success | lifted | disp | better / worse | sign-test p | steps | chunks |
|---|---|---|---|---|---|---|---|
| base | .48 | .96 | 0 | | | 540 | 64.2 |
| k9:2560 (one step, the last) | **.72** | .82 | .053 | 17 / 5 | .017 | 455 | 51.5 |
| k0:2560 (one step, the first) | .46 | .92 | .0014 | 1 / 2 | 1.0 | 541 | 66.4 |

- **One gradient step at the LAST flow step: +.24 success, training-free.** On the same task and checkpoint, DSRL is
  best at k0 (+.45 after 300k env steps) and fails by k6.
  - With the same lambda at the first step there is no effect: the actions change by .0014, and only 3 scenes differ
    from base.
- k9 also succeeds faster (455 vs 540 steps) and reaches the lift sooner (51.5 vs 64.2 chunks).
  - The attractor speeds up the approach. Lifted falls .96 → .82, but success rises. A more direct approach seems to
    give better grasps for placing. Not measured: an interpretation to check with videos if it matters.
- G1 so far: k0 within ±.06 of base HOLDS. k9 vs k0 disp ratio 38× (≥ 3 HOLDS). The best single step and the
  all-step comparison are pending (all:256, k6, k3 running next).
- **Same-task contrast for the paper**, same model / task / scenes:
  - the noise channel (DSRL) controls the start of the flow;
  - the state channel (gradient guidance) controls the end.
  - This explains the paper's "guide late, steer the noise early" rather than just stating it.
- Other evals:
  - P14 adaptive base: toaster .46, mixer .54.
  - P15 seed-1 toaster base: .46 (k0 run) and .26 (k6 run). The .26 is low for this checkpoint: toaster base evals
    now span .26–.48 at n = 50.
    - Gains vs the pooled base are needed, not vs each run's own base.
    - Pooled toaster base over 7 evals (.42 ×4 ≈ .41 mean, .46, .26, .46, plus guidance base .48 with different
      x_T): ~.42.
  - Kettle at ~150k: k0 .10, k3 .24, k5 .30, k6 .30 (pooled base .225).
    - k0 is still the worst. k5 / k6 are only +.07, short of P10's +.08 floor and still noisy. 300k decides.
[03:50, 12-23] **Guidance queue GPU.**
- Guidance is training-free and fast (~16–18 min per condition with 4 envs). The binding limit is the 6-job cap,
  not GPUs: 10 of 16 kempner GPUs are in use.
- So e38-p15k (4566207) was cancelled and resubmitted as e38-p15g = job 4580397.
  - 3× A100: the two P15 runs (toaster k0 / k6, seed 1) resume from checkpoints on GPUs 0 / 1.
  - GPU 2 works through scripts/exp38/guidance_queue.txt: the new GQUEUE option in train_ngpu.sbatch. Done lines are
    marked in guidance_queue.txt.done/. The file is re-read every 5 min, so lines can be added. Log:
    logs/exp38/gqueue.log.
- Queue:
  - CoffeeSetupMug reach;
  - PickPlaceCounterToStove reach;
  - PickPlaceCounterToStove place (receptacle "container", a pan).
  - Each runs base k9:2560 k0:2560 all:256 k5:2560, 7 envs, full Jacobian.
- e38-p11 was moved to kempner as e38-p11k = job 4573009, running since 03:01.
- Moves logged in COORDINATION.txt.
- PENDING:
  - toaster's pos_scale (0.01124) reused for the other tasks: same robot and controller;
  - the task choice (pick tasks with an "obj");
  - the guidance GPU attached to P15's job.

[04:08, 12-23] **Guidance, toaster, reach, full Jacobian: 5 of 6 conditions** (scripts/exp38/guidance_summary.py, new:
a paired summary, stdlib only). Columns: better / worse = scenes where the condition succeeds and base fails, and the
reverse; sign-test p over those discordant scenes; steps = mean episode length of successful episodes; chunks = chunks
before the bread is lifted.

| condition | success | lifted | disp | better / worse | sign-test p | steps | chunks |
|---|---|---|---|---|---|---|---|
| base | .48 | .96 | 0 | | | 540 | 64.2 |
| k9:2560 | **.72** | .82 | .053 | 17 / 5 | .017 | 455 | 51.5 |
| all:256 | .66 | .80 | .048 | 17 / 8 | .11 | 462 | 57.5 |
| k6:2560 | .50 | .74 | .061 | 9 / 8 | 1.0 | 451 | 61.6 |
| k0:2560 | .46 | .92 | .0014 | 1 / 2 | 1.0 | 541 | 66.4 |

- **G1 HOLDS**, with k3 still to come:
  - the best single step is k9 (≥ 6);
  - k9 is within .06 of all-step guidance (.72 vs .66; k9 is higher);
  - k0 is within ±.06 of base.
- **Not predicted: k6 moves the actions as much as k9 (disp .061 vs .053) but gains nothing** (.50, 9 / 8).
  - So action change alone does not explain the gain. The same push size helps at the last step and not 3 steps
    earlier.
  - Possible reason, not tested: after a k6 push, the 3 remaining steps re-denoise the chunk. They keep the approach
    (energy is as low as k9's) but change something else, e.g. rotation or gripper timing; lifted falls to .74.
  - To check: per-dimension disp (position / rotation / gripper) for k6 vs k9 from the gate. Cheap, next.
- Coffee base (gqueue, its own x_T stream): .28, lifted .92. The pooled DSRL base was .215.
[04:20, 12-23] Per-dimension gate (k6 vs k9: which action parts the push changes): the gate now prints disp per action
group (eef position / rotation / gripper / base / mode).
- First try, as an overlap on p15g's GPU 2, failed: CUDA out of memory at load, with 16 GB free next to the coffee
  guidance. Only the gate process died; the coffee guidance and P15 are unaffected.
- Appended to the guidance queue instead. It runs after the two stove lines.

[04:45, 12-23] **Guidance, toaster reach, full Jacobian: complete. Coffee reach: 3 of 5 conditions.** Columns:
better / worse = scenes where the condition succeeds and base fails, and the reverse; sign-test p over those
discordant scenes.

Toaster (PickPlaceToasterToCounter):

| condition | success | lifted | disp | better / worse | sign-test p |
|---|---|---|---|---|---|
| base | .48 | .96 | 0 | | |
| k0:2560 | .46 | .92 | .0014 | 1 / 2 | 1.0 |
| k3:2560 | .66 | .86 | .039 | 11 / 2 | .023 |
| k6:2560 | .50 | .74 | .061 | 9 / 8 | 1.0 |
| k9:2560 | .72 | .82 | .053 | 17 / 5 | .017 |
| all:256 | .66 | .80 | .048 | 17 / 8 | .11 |

CoffeeSetupMug:

| condition | success | lifted | disp | better / worse | sign-test p |
|---|---|---|---|---|---|
| base | .28 | .92 | 0 | | |
| k0:2560 | .28 | .90 | .0013 | 3 / 3 | 1.0 |
| k9:2560 | **.08** | .80 | .032 | 1 / 11 | .006 |

- **Toaster G1 verdict: HOLDS as written**:
  - the best single step is k9 (≥ 6);
  - k9 is within .06 of all-step guidance (.72 vs .66);
  - k0 is within ±.06 of base (−.02).
- But the curve is not monotone: k3 +.18, k6 +.02. At n = 50, a .16 gap between two conditions is about 2 SE of a
  paired difference.
  - So k3 vs k6 is not resolved. The robust facts are k0 = nothing, and late or all = the largest effect.
- **Coffee: late guidance HURTS** (−.20, p = .006). k0 again does nothing.
  - The reach energy pulls the end effector to the mug's body centre. CoffeeSetupMug needs a grasp the attractor
    apparently disrupts: lifted .80.
  - The energy is misaligned with this task. This is not a timing failure.
- **Robust result across both tasks**: one guidance step at k0 changes nothing (disp .0013–.0014; 3 and 6 discordant
  scenes). The same step at k9 changes outcomes strongly, in the direction the energy's alignment dictates.
  - For the paper: the timing claim concerns WHERE guidance has leverage. Whether that leverage helps depends on the
    energy, as with exp24's select results.
- **Ops**: e38-p12 (requeue) was preempted at 04:28 and restarted at 04:32. It killed the identity step; the chained
  factor-probe and place steps then failed to start (srun into a pending job).
  - Identity and place for the toaster moved into the guidance queue on p15g (kempner, not preemptible).
  - The factor probes were relaunched on p12; they resume by state.
  - Lesson: no more chained overlap work on requeue jobs.

[05:20, 12-23] **Coffee guidance, reach, full Jacobian: complete.** Columns: better / worse = scenes where the
condition succeeds and base fails, and the reverse; sign-test p over those discordant scenes.

| condition | success | lifted | disp | better / worse | sign-test p |
|---|---|---|---|---|---|
| base | .28 | .92 | 0 | | |
| k0:2560 | .28 | .90 | .0013 | 3 / 3 | 1.0 |
| k5:2560 | .28 | .86 | .028 | 5 / 5 | 1.0 |
| k9:2560 | .08 | .80 | .032 | 1 / 11 | .006 |
| all:256 | .20 | .82 | .027 | 4 / 8 | .39 |

- The coffee energy is misaligned: the attractor to the mug centre hurts.
- Timing pattern, the same as the toaster:
  - k0 changes almost nothing (disp .0013);
  - the effect, here harmful, is concentrated at the last step.
- PickPlaceCounterToStove reach started on the guidance queue at 05:04.
- **Ops: e38-p12 was preempted a third time** (requeue restarted it at ~04:58, killing the relaunched probes; toaster
  K20 is at 5 of 30 states).
  - Cancelled and resubmitted as e38-p12g = job 4595901 on kempner: 3× A100. Toaster k5 + mixer k5 resume from
    checkpoints on GPUs 0 / 1.
  - GPU 2 runs scripts/exp38/probe_queue.txt: the factor probes, one line per (variant, task), resuming by state.
  - train_ngpu.sbatch's queue worker now accepts "sh <command>" lines and logs to logs/exp38/gqueue_<jobid>.log. The
    running p15g keeps its submitted copy.
  - Pending on resources. Steering = 6 jobs, all on kempner once p12g starts (14 of 16 GPUs).

[05:50, 12-23] **F1 (noise schedule) on the toaster: HOLDS.** Same checkpoint and the same 30 states, z injected at
step k of a K-step sampler; O(k) = vz(k) / vz(0). Source: scripts/exp38/factor_summary.py (new, stdlib only).

| sampler | t where O = .5, executed 5 steps | t where O = .5, whole 50-step chunk | vz(0), executed |
|---|---|---|---|
| K = 5 | .49 | .56 | 0.91 |
| K = 10 (the policy's) | .55 | .61 | 1.30 |
| K = 20 | .56 | .64 | 1.58 |

- Prediction: the midpoints in t agree within ±.10 across K; falsified if K20 − K5 > .15. Observed K20 − K5 = .07
  (executed) and .08 (whole chunk). HOLDS.
- **In step-index terms the window moves with K, in noise level it does not.**
  - Midpoint at step ≈ 2.5 of 5, 4.5 of 10, 8.8 of 20, but at t ≈ .5–.6 for all three.
  - So the window belongs to the noise level t, i.e. to the model and data, not to the discretization.
  - Prescription for the paper: "steer while t > ~.55", not "steer the first k steps".
- Secondary, not predicted: a small drift to later t with more steps (.49 → .56), and the total authority vz(0) grows
  with K (.91 → 1.58).
  - In this sampler z replaces the noise of ONE step, whose share of the remaining stochasticity is larger when the
    steps are coarser. A discretization effect.
- Factor table row "noise schedule": the window is schedule-invariant in t (toaster). The mixer repeat is queued on
  p12g's probe GPU.
- Ops:
  - e38-p12g (4595901) started at 05:15. Toaster k5 resumed at 101,948, mixer k5 at 123,733 / 125,395 env steps.
  - The probe queue finished toaster K20 in 26 min (alone on an A100); toaster no-prompt is running.
- Stove guidance (reach): base .72 / lifted .86; k9 .72 (6 / 6 discordant scenes), disp .066, chunks to lift
  42 → 31. The approach is faster, success unchanged.

[06:18, 12-23] **F2 (conditioning: empty prompt) on the toaster: the first part is FALSIFIED; the shift is
inconclusive.** Same 30 states, K = 10.

| prompt | vz(0), executed | t(O = .5), executed | vz(0), whole chunk | t(O = .5), whole chunk |
|---|---|---|---|---|
| task prompt | 1.30 | .55 | 24.8 | .61 |
| empty prompt | 0.87 | .52 | 18.8 | .59 |

- Predicted vz(0) to grow ≥ 1.2×. It SHRANK to 0.67× (executed) and 0.76× (whole chunk).
- Predicted a shift ≥ .5 step earlier. Observed .3 step (executed) and .2 step (whole chunk) earlier: below the
  threshold, and not the falsifying direction.
- **So removing the instruction does not make pi0.5 more uncertain about its actions. It makes them less variable.**
  - Possible reason, not tested: with an empty prompt the model falls back to a default, image-driven behaviour
    with less spread. Language here adds options rather than resolving them.
- **The window position barely moves** (≤ .03 in t), while the total spread changes by a third.
  - Same message as F1: where the window sits is a property of the noise level. Conditioning scales how much there
    is to steer, not when.
- This differs from LIBERO-Plus, where shifted (harder) conditions moved the window earlier.
  - There the observation changed, not the instruction. Weaker conditioning ≠ harder conditioning.
- Mixer F1 / F2 is running on p12g's probe GPU. It decides whether this is general.

[06:18, 12-23] **Stove guidance (PickPlaceCounterToStove, reach, full Jacobian), 4 of 5 conditions.** Columns:
better / worse = scenes where the condition succeeds and base fails, and the reverse; chunks = chunks before the
object is lifted.

| condition | success | lifted | disp | better / worse | chunks |
|---|---|---|---|---|---|
| base | .72 | .86 | 0 | | 42.4 |
| k0:2560 | .72 | .94 | .0023 | 2 / 2 | 37.0 |
| k9:2560 | .72 | .92 | .066 | 6 / 6 | 31.0 |
| all:256 | .70 | .84 | .056 | 6 / 7 | 40.3 |

- No success change at any step: the energy is neutral for this task, whose base is already high.
- Timing again:
  - k0 barely changes the actions (disp .0023);
  - k9 changes them 29× more and cuts time-to-lift by 27 %.

[06:50, 12-23] **Correction to F1's framing (mine, from 02:35).**
- openpi integrates on a uniform time grid, t = 1 − k/K. So a "fixed noise level" and a "fixed step fraction" are
  the SAME hypothesis here; the 02:35 entry contrasted them wrongly.
- What F1 actually tests is **a fixed noise level (= fixed fraction) vs a fixed step count**.
  - Toaster midpoint at step 2.5 / 4.5 / 8.8 of 5 / 10 / 20: NOT a fixed step count. Roughly a fixed t, drifting a
    little later with K.
  - Separating noise level from step fraction would need a non-uniform time grid. Not planned (scope).
- The 05:50 verdict stands, restated: the window is set by the noise level / fraction of the trajectory, not by a
  number of steps.

**Mixer F1** (OpenStandMixerHead, 29 states; no-prompt 24 of 30 so far):

| sampler | t(O = .5), executed | at step |
|---|---|---|
| K = 5 | .57 | 2.2 of 5 |
| K = 10 | .64 | 3.6 of 10 |
| K = 20 | .70 | 6.0 of 20 |

- K20 − K5 = .13 against the ±.10 prediction and the .15 falsification line: borderline. Neither clean HOLD nor
  falsified.
- Both tasks drift the same way, later t with more steps (toaster +.07, mixer +.13).
  - The fixed-step-count reading is still clearly wrong (2.2 vs 6.0 steps).
  - Likely discretization: with coarse steps, one injection replaces a larger slice of the noise.
- For the paper: "the window is set by the noise level up to a modest discretization drift (≤ .13 in t from 5 to 20
  steps)".

**Stove guidance (reach) complete** (columns: success, better / worse = scenes where the condition succeeds and base
fails and the reverse, sign-test p over those discordant scenes):

| condition | success | better / worse | sign-test p |
|---|---|---|---|
| base | .72 | | |
| k0 | .72 | 2 / 2 | |
| k5 | .84 | 9 / 3 | .15 |
| k9 | .72 | 6 / 6 | |
| all | .70 | 6 / 7 | |

No significant success effect on this task.

**Noise floor of the paired design (new).** The stove base was run twice, in the reach and place runs, with
identical seeds, scenes and x_T. Success differed on 3 of 50 scenes, and only 15 of 50 episodes had identical
lengths.
- Rollouts are not bit-reproducible: batch padding and composition vary with which envs are live, and GPU
  reductions differ.
- So ~3 discordant scenes is the noise floor of a "paired" comparison. Toaster k9 (17 / 5) and coffee k9 (1 / 11) are
  far above it; k0's 1–3 discordant scenes are at it.
- Each run's conditions are compared with that run's own base. The identity-Jacobian toaster run has no base of its
  own: label it "base from the full-Jacobian run".
- Place stove base: .78.

[07:20, 12-23] **Correction to the 06:18 F2 entry (toaster).**
- A larger t at O = .5 means the window ends EARLIER in denoising (t runs 1 → 0). Midpoint step k = K(1 − t).
- Toaster no-prompt: t .546 → .516 = step 4.5 → 4.8, i.e. .3 step LATER, not earlier. Still below the .5-step
  falsification line: inconclusive. The 06:18 text and the 06:20 Where-we-are row are wrong on the direction;
  corrected here and below.

**Mixer F2 (OpenStandMixerHead, 29 states, K = 10):**

| prompt | vz(0), executed | t(O = .5), executed | midpoint step | vz(0), whole chunk | t(O = .5), whole chunk |
|---|---|---|---|---|---|
| task prompt | 3.43 | .64 | 3.6 | 91.2 | .74 |
| empty prompt | 3.53 | .72 | 2.8 | 78.8 | .78 |

- Spread: 1.03× executed, 0.86× whole chunk. The ≥ 1.2× part FAILS again (toaster 0.67×).
- Shift: .8 step EARLIER (executed), .4 step earlier (whole chunk). The shift part HOLDS on the executed chunk.
- **F2 summary over 2 tasks:**
  - Removing the prompt never increases the action spread: 0.67× / 1.03×.
  - The window moves by < 1 step, in a task-dependent direction: toaster .3 later, mixer .8 earlier.
  - Conditioning is a weak lever on the window, weaker than the noise schedule's drift (F1: up to .13 in t ≈ 1.3
    steps at K = 10).
  - For the paper's factor table: "conditioning strength (prompt vs none): window within ±1 step; spread unchanged
    or lower".

**Stove guidance with the place energy** (reach, then 10 cm above the pan; full Jacobian). Columns: better / worse =
scenes where the condition succeeds and base fails, and the reverse; sign-test p over those discordant scenes.

| condition | success | disp | better / worse | sign-test p |
|---|---|---|---|---|
| base | .78 | 0 | | |
| k0 | .70 | .0052 | 2 / 6 | .29 |
| k9 | **.56** | .149 | 4 / 15 | .019 |

- The place attractor hurts at k9 (−.22): it pulls the held object to a hover point above the pan, against the
  policy's own placing motion.
- k0 again acts weakly: 8 discordant scenes, about the noise floor.
- Tally of guidance energies so far:
  - one aligned (toaster reach +.24);
  - two misaligned (coffee reach −.20, stove place −.22);
  - one neutral (stove reach).
  - The k0 null holds in all four. The k9 leverage is large in all four (disp .03–.15).

[07:45, 12-23] **Decomposition of DSRL's control authority: O(k) = t_k² · G(k).** Analysis of the existing authority
CSVs; no new compute.
- In our sampler, DSRL at step k sets x_k = t_k · w + (1 − t_k) · a_hat_{k−1}. The injected variability therefore has
  scale t_k exactly.
- Dividing O(k) by t_k² leaves G(k): the network's gain from a perturbation of x_k to the executed chunk, relative to
  k0.

G(k) = O(k) / t_k², lowfreq z (the DSRL noise), executed 5 steps, K = 10:

| task | G(k0) … G(k9) |
|---|---|
| toaster | 1.00 1.53 1.61 1.60 1.60 1.74 1.81 1.78 1.65 1.38 |
| mixer | 1.00 1.33 1.38 1.31 1.09 0.94 0.90 0.79 0.65 0.52 |
| kettle | 1.00 1.47 1.65 1.52 1.58 1.58 1.62 1.67 1.49 1.25 |
| counter-to-stove | 1.00 1.23 1.41 1.45 1.36 1.40 1.35 1.28 1.09 0.92 |
| coffee | 1.00 1.32 1.30 1.35 1.17 1.30 1.17 1.14 1.08 0.94 |

Full-noise w, executed: G rises from 1 to 1.4 (mixer) and to 2.2–3.2 (other tasks) at k9.

- **The window is mostly the t² law.**
  - O falls 100× from k0 to k9; G stays within 0.5–3.2×.
  - With G ≈ 1.5, t² · G = .5 at t ≈ .58, the observed midpoints (.49–.64).
- This also explains F1's schedule invariance: t_k² depends on t, not on the step count. The small drift with K is
  in G.
- **What is model- and task-specific is G(k).**
  - The mixer's G falls at late k (.52 at k9) and its window is the earliest (t .64).
  - The toaster's G rises (to 1.8) and its window is later (t .55).
- **Paper statement (robotics):** for noise-space steering the authority is (remaining noise)² × network gain. The
  remaining noise sets the window's scale; the policy sets G and so shifts the window by at most ~1 step.
- LIBERO's much later window (midpoint k ≈ 8.4) would need G ≈ 10 at late k. Its O was measured differently (open
  fraction). The uniform O(k) protocol (P-C) can compute G there.
- Guidance's opposite timing in this picture: a guidance push is NOT scaled by t_k, so its leverage is G(k) times the
  gradient size.
  - With backprop the gradient vanishes at k0, so there is no leverage.
  - With the identity Jacobian, the same push still gives 5× less action change at k0 than at k9 (gate 2).
  - So for the gradient's (localized, position-only) direction, the early gain is much smaller than for the smooth,
    lowfreq z directions. Direction-dependent gain: to check with G for random vs gradient directions if needed.
- Caveat: G is a linear-response reading of a nonlinear map: perturbation sizes differ across k.

[07:52, 12-23] **Stove place guidance complete.** Columns: better / worse = scenes where the condition succeeds and
base fails, and the reverse; sign-test p over those discordant scenes.

| condition | success | disp | better / worse | sign-test p |
|---|---|---|---|---|
| base | .78 | 0 | | |
| k0 | .70 | .005 | 2 / 6 | .29 |
| k5 | .46 | .145 | 3 / 19 | .0009 |
| k9 | .56 | .149 | 4 / 15 | .019 |
| all | .56 | .120 | 3 / 14 | .013 |

- The misaligned energy hurts wherever guidance has leverage (k5, k9, all) and not at k0.
- Under this energy k5 hurts as much as k9 or more (−.32): a mid-trajectory push is also effective. The leverage
  window for guidance spans the second half of the trajectory, not only the last step.

**DSRL progress** (stochastic success, n = 50):

| run | env steps | success | reference |
|---|---|---|---|
| kettle k0 | 251k | .18 | pooled base .225 |
| kettle k5 | 253k | .24 | |
| kettle k3 | 202k | .30 | |
| kettle k6 | 202k | .32 | |
| CoffeeSetupMug k5 (P11, to 600k) | 152k | .14 | pooled base .215 |
| CoffeeSetupMug k8 (P11) | 151k | .16 | |
| toaster k5 (P12) | 152k | .54 | pooled base .42; toaster k0 at 150k was .80 |
| mixer k5 (P12) | 151k | .76 | pooled base .62 |
| adaptive toaster (P14) | 52k | .46 | own base .46 |
| adaptive mixer (P14) | 50k | .56 | own base .54 |
| toaster seed 1 k0 (P15) | 53k | .20 | |
| toaster seed 1 k6 (P15) | 52k | .50 | |

- **Kettle: no k learns much.** If k0 stays below +.15 at 300k, P10 is VOID.
  - k3 / k6 +.08 / +.10 at 200k. The kettle looks like TurnOffStove, a task DSRL barely improves at any k.
- CoffeeSetupMug k5 / k8 are at or below base at 150k: the P11 question (catch-up after 300k) is open.
- Toaster k5 +.12 and mixer k5 +.14 at 150k: both below their k0 runs at the same point. Finals at 300k decide P12.
- Adaptive k (P14), eval k histograms at ~65k:
  - toaster puts 12 % of choices at k ≤ 4 and 18 % at k ≥ 7 (mostly k5–6 and k9);
  - mixer puts 75 % at k ≤ 4.
  - P14 needs ≥ 60 % at k ≤ 4. Toaster is far below (falsification line < 40 %), mixer above. Early: the k-policy
    still has high entropy (k_entropy 1.1–1.16). Judge at 300k.
- Seed 1 toaster: k6 is ahead of k0 at 50k (.50 vs .20). Early: in seed 0, k0 also started slowly.

[08:10, 12-23] **Cross-model check of O(k) = (noise weight at k)² · G(k): GR00T vs pi0.5 RoboCasa.**
- GR00T's sampler (adsrl_gr00t/policy.py) re-noises the same way: x_k = (1 − k/4) · w + (k/4) · a_hat. Its noise weight
  at step k is n_k = 1 − k/4.
- The exp35 authority ratios (exp_35 notes, 12-18 01:03; 4 tasks, standardized env units) are converted to
  G = ratio / n_k²:

| GR00T task | G full, k1 / k2 / k3 | G DSRL lowfreq, k1 / k2 / k3 |
|---|---|---|
| OpenDrawer | 1.4 / 2.9 / 8.3 | 1.8 / 3.9 / 10.2 |
| CoffeeSetupMug | 1.5 / 2.8 / 8.5 | 1.8 / 3.6 / 10.2 |
| TurnOnMicrowave | 1.5 / 2.9 / 7.5 | 1.8 / 3.6 / 8.3 |
| PickPlaceDrawerToCounter | 1.6 / 2.7 / 7.0 | 1.4 / 2.4 / 5.6 |

- pi0.5 RoboCasa (K = 10): G stays 0.5–1.8 for DSRL lowfreq at every k (07:45 table). At the comparable noise
  weight .3, i.e. pi0.5 k7: G 0.8–1.8.
- **One law, two regimes:**
  - GR00T amplifies late perturbations ~6–10×. Its authority stays ≥ .35–.64 of k0 at its last step, so DSRL's
    k-curve is flat (exp35).
  - pi0.5 RoboCasa does not amplify (G ≈ 1). Authority follows the bare n_k² law, so DSRL dies by k5–6.
  - The window is n_k² (the sampler) × G(k) (the model). The model-specific late gain decides whether there is a
    window at all.
- Caveat: GR00T has 4 flow steps and pi0.5 10. F1's K = 5 run of pi0.5 RoboCasa is the closer comparison: its O at
  the step with noise weight .2 is .08, so G = 2.0 vs GR00T's ~8 at weight .25.
  - So the difference is not the step count. Units differ (normalized model space vs standardized env units).
    P-C's uniform protocol would remove that caveat.
- **For the paper's §5 (VLA window):** "noise-space steering authority = (remaining noise weight)² × the network's
  gain; pi0.5 has gain ≈ 1, so its window closes at t ≈ .55; GR00T's gain grows ~8× at the end, so its window never
  closes within 4 steps".
  - Testable a priori on a third model (SmolVLA, pi0.5 LIBERO) with the P-C protocol.

[08:40, 12-23] **Per-dimension gate (k6 vs k9), toaster, initial states.** Action change by part:

| condition | position | rotation | gripper | base | mode |
|---|---|---|---|---|---|
| k3:2560 | .035 | .003 | .001 | .0002 | .0006 |
| k6:2560 | .067 | .005 | .001 | .0003 | .0009 |
| k9:2560 | .182 | .005 | .011 | .003 | .005 |
| all:256 | .061 | .002 | .002 | .0004 | .0007 |

- The push is almost purely eef position at every k. The 04:08 guess (k6 changes rotation or gripper timing) is NOT
  supported.
- k6 vs k9 in success (.50 vs .72) stays unexplained; within noise, given k3 = .66.
- pos_scale refit: .226 × 0.05 (was .225). Stable.

[08:40, 12-23] **N1 prediction: the Gaussian null on pi0.5 RoboCasa.**
- On pi0.5 LIBERO / LIBERO-Plus (exp36 W1) the measured windows were within .25 step of the exact Gaussian null: a
  Gaussian with each state's own action covariance under the same steered sampler.
- The 07:45 / 08:10 decomposition says the null's late gain is ~1/lambda (thin directions are amplified late).
  pi0.5 RoboCasa's G ≈ 1 then implies its executed-chunk variance sits in a few directions with std ~1 (as wide as
  the prior).
- New probe mode: control_authority.py --k0_samples 256 saves 256 fresh unsteered chunks per state (the same 30
  states) on 5 tasks. Queued on p12g's probe GPU.
  - Summary: scripts/exp38/null_summary.py. It compares with the measured full-noise authority, the same O
    definition as exp15's null.
- **N1:**
  - (a) the null's median midpoint is within 1 step of the measured one on ≥ 4 of 5 tasks;
  - (b) the exec spectrum is concentrated: top-3 eigenvalues ≥ 50 % of the variance, sqrt(lambda_1) ≥ .5.
  - Falsified if the null predicts windows ≥ 2 steps later than measured on ≥ 3 tasks. Then pi0.5 RoboCasa resolves
    earlier than its covariance explains, a non-Gaussian (e.g. multimodal) effect.

[09:00, 12-23] **P10 finals (kettle, 300k): VOID by its own rule.** Pooled base .225.

| run | stochastic | deterministic | gain (stochastic) |
|---|---|---|---|
| k0 | .20 | .22 | −.025 |
| k5 | .34 | .28 | +.115 |

- The rule voids P10 when k0 gains < +.15.
- Recorded as data: on the kettle, the first pi0.5 RoboCasa task where k5 beats k0.
  - The gains are small. k5 vs k0 is .14 at n = 50, about 1.5 SE.
  - Not a window effect to claim without replication (P13 k3 / k6 still running).
- e38-p10k completed and freed a slot.

[09:00, 12-23] **N1 (Gaussian null on pi0.5 RoboCasa): (b) HOLDS, (a) FAILS; the falsification line is not
crossed.** Columns: midpoints at the step where O = .5.

| task | top-3 eigenvalue share | sqrt(lambda_1) | null midpoint | measured midpoint | median per-state gap |
|---|---|---|---|---|---|
| toaster | .76 | .71 | 6.78 | 4.93 | 1.81 |
| mixer | .74 | 1.22 | 5.81 | 3.59 | 1.99 |
| kettle | .72 | .84 | 6.61 | 4.70 | 1.99 |
| counter-to-stove | .71 | 1.11 | 5.97 | 4.16 | 1.41 |

- (b): the spectrum is concentrated, with top-3 ≥ 71 % and sqrt(lambda_1) .7–1.2. So the null itself already puts the
  window mid-trajectory, at 5.8–6.8 steps, unlike LIBERO's ~8.4.
- (a): the measured window comes ~2 steps EARLIER than the null on every task. Within 1 step: 0 of 4 tasks.
- Falsification line (≥ 2 steps later on ≥ 3 tasks): mixer 2.2 is the only one at or above 2. Not crossed.
- Other non-Gaussian signs:
  - the measured O(k1) is 1.03–1.14 > 1. A perturbation at k1 creates MORE action variance than at k0, which is
    impossible for a Gaussian, where O ≤ 1;
  - the top-PC bimodality coefficient is > .555 on 57–63 % of states on toaster / mixer / kettle (stove 18 %;
    Gaussian = .33). scripts/exp38/modality_check.py, new.
  - But the bimodality does not track the per-state gap (corr −.25 to +.20). So "more multimodal → earlier" is NOT
    shown per state.
- **Reading, as data:**
  - The window's position = the variance law (the Gaussian null from the policy's own spread) PLUS a non-Gaussian
    early commitment of ~2 steps on pi0.5 RoboCasa.
  - pi0.5 LIBERO / LIBERO-Plus: within .25 step of its null. SmolVLA LIBERO-Plus (exp36 W2): .4–1.3 steps earlier
    than its null.
  - For the paper: the null is a good first-order predictor, and the deviation from it is model- and data-dependent,
    up to 2 steps.
- Connects to the user's ambiguity idea (P-E): naturally multimodal action distributions are common here. Designing
  an intentionally ambiguous task stays on the list.

[09:00, 12-23] **Launch: guidance window sweep (P-G), toaster** = e38-gq2, job 4632825.
- 1 A100, scripts/exp38/slurm/queue_worker.sbatch (new: a standalone version of the GQUEUE worker that exits when its
  queue is empty). Queue: scripts/exp38/guidance_queue2.txt.
- Conditions: base, k7-9:853, k5-9:512, k0-4:512, k3-5:853, k8:2560, k7:2560. A window spreads the same summed
  lambda (2560) over its steps.
- **G4 prediction:**
  - late windows (k7-9, k5-9) and the single k7 / k8 each gain ≥ +.10 over base;
  - k0-4 is within ±.06 of base;
  - k3-5 lies between.
  - Falsified if k0-4 gains ≥ +.10, or if k7 and k8 both fail to gain (which would make k9's +.24 a fluke).
- Steering = 6 jobs: p11k, p12g, p13k, p14k, p15g, gq2.

[09:35, 12-23] **N1, coffee, the fifth task:**
- Null midpoint 6.03 vs measured 4.37 (gap 1.66; per state 1.36).
- top-3 share .77, sqrt(lambda_1) 1.09.
- Bimodality > .555 on 53 % of states; corr with the gap +.36.
- N1 over 5 tasks: (a) FAILS on 5 of 5 (gap 1.4–2.2 steps); (b) HOLDS on 5 of 5; the falsification line is not
  crossed (only the mixer ≥ 2).

**Toaster place guidance complete:** base .46; k0 .44; k9 .46 (12 / 12 discordant scenes); all .46. No effect.
- The reach-only k9 run gained +.24. Adding the place attractor removes the gain: its place-phase pull adds large
  action changes (disp .11 vs .053) that undo the approach benefit.
- Energy design matters more than timing for the sign of the effect. Timing decides only whether there is leverage.

**Writing:** report/paper/snippets/vla_window.tex, a draft of the §5.1 / §5.2 additions:
- RoboCasa window;
- O = n_k² G;
- the variance-law first-order statement;
- the opposite timing of guidance.
- Numbers are from these notes; figures TODO. Pending before final: G4 (window sweep), the identity-Jacobian run, A4.

[09:55, 12-23] **P13 finals (kettle k3 / k6, 300k): VOID.** P13 is defined as ratios to k0's gain, and k0 did not
learn. Kettle at 300k, all k (stochastic / deterministic; pooled base .225):

| k | stochastic | deterministic | gain (stochastic) |
|---|---|---|---|
| k0 | .20 | .22 | −.025 |
| k3 | .42 | .40 | +.195 |
| k5 | .34 | .28 | +.115 |
| k6 | .32 | .30 | +.095 |

- k3 > k5 ≈ k6 > k0. Among k ≥ 3 the gain declines with k, like the other tasks, but k0 is an outlier.
- k0's curve collapsed early: .00 at 52k, .06 at 102k, .10 at 152k, .18 / .20 later. Seed 0 only.
- **P16 launched** = e38-p16k, job 4641263: kettle k0 + k3, seed 1, kempner 2× A100. Freed slot from e38-p13k
  (completed).
  - **P16 prediction:**
    - k0's seed-0 failure is a seed fluke: at 300k, seed-1 k0 ≥ k3 − .05.
    - Falsified if k0 is again < base + .05 while k3 ≥ base + .15. Then the kettle is a real exception: early
      steering fails on it.
- **Guidance window sweep (G4), first 3 of 7 conditions** (toaster, own base .52). Columns: better / worse = scenes
  where the condition succeeds and base fails, and the reverse; sign-test p over those discordant scenes.

  | condition | success | better / worse | sign-test p |
  |---|---|---|---|
  | k7-9:853 | .76 | 16 / 4 | .012 |
  | k5-9:512 | .66 | 12 / 5 | .14 |

  - The late-window gain replicates: +.24, the same size as k9 single in the earlier run.
- The identity-Jacobian toaster run started: its own base .50. Its base disp is .0011 although no guidance is
  applied: the guided and unguided paths differ at bf16 rounding in the identity variant.
- Steering = 6 jobs: gq2, p11k, p12g, p14k, p15g, p16k.

[10:21, 12-23] **Guidance window sweep (G4), 4 of 6 conditions; identity-Jacobian partial.**
Task: pi0.5 RoboCasa toaster, "reach" energy, gradient guidance backpropagated through the network, 50 paired
scenes, own base .52.

| condition | success | better / worse | sign-test p |
|---|---|---|---|
| k7-9:853 | .76 | 16 / 4 | .012 |
| k5-9:512 | .66 | 12 / 5 | .14 |
| k0-4:512 | .66 | 11 / 4 | .12 |
| k3-5:853 | .56 | 9 / 7 | .80 |

- G4's falsification clause was "an early window k0-4 gains ≥ +.10". k0-4 gained +.14 (not significant), so the
  clause is crossed in point estimate. G4 is at risk.
  - Two caveats:
    - k0-4 is 5 steps at λ 512 each, and steps k3-4 belong to the middle window. k3 alone gave +.18 in the first run.
    - Its disp (.030) is half the late windows' (.055).
  - Reading kept open until k8:2560 / k7:2560 finish. Then judge G4 as:
    - late ≥ middle (holds: .76 vs .56);
    - the early clause (crossed, n.s.).
- Identity Jacobian (the cheap variant, no backprop through the network), toaster, own base .50:

  | condition | success | better / worse | p |
  |---|---|---|---|
  | k9:640 | .64 | 10 / 3 | .09 |
  | k0:640 | .54 | 7 / 5 | .77 |

  - Same ordering as the full Jacobian: late > early. all:64 is pending.
- P16 (kettle DSRL, seed 1, k0 / k3) is training on 2× A100.

[10:53, 12-23] **G4 complete: FALSIFIED as written.** Guidance window sweep, toaster, reach energy, full Jacobian,
own base .52, total λ 2560 per condition.

| condition | success | gain | better / worse | p |
|---|---|---|---|---|
| k7-9:853 | .76 | +.24 | 16 / 4 | .012 |
| k5-9:512 | .66 | +.14 | 12 / 5 | .14 |
| k0-4:512 | .66 | +.14 | 11 / 4 | .12 |
| k8:2560 | .60 | +.08 | 11 / 7 | .48 |
| k7:2560 | .58 | +.06 | 10 / 7 | .63 |
| k3-5:853 | .56 | +.04 | 9 / 7 | .80 |

- Clauses:
  - late windows ≥ +.10: yes;
  - k7 / k8 single ≥ +.10: no (+.06 / +.08, n.s.);
  - k0-4 within ±.06: no (+.14). This crosses the falsification clause.
- Taken with the first run (k0 −.02, k3 +.18, k6 +.02, k9 +.24, all +.18), the toaster picture is:
  - k0 alone has no leverage. Its gradient through the network is ≈ 0, and this held in all 5 runs that tried k0.
  - From k3 on, most placements gain +.04 to +.24, but no ordering among them is resolved at n = 50. The pairwise SE of
    a difference in gains is ≈ .08.
- So "late beats middle" is not established. "Not at the first step" is.
- **G2 (identity vs full Jacobian agree within .06 at k ≥ 7): FAILS in point estimate, confounded.**
  - Identity k9 gained +.14; full-Jacobian k9 gained +.24.
  - But identity at λ 640 moves the executed actions half as much (disp .024 vs .055), so strength is not matched.
  - Identity all:64 gives .50 (+.00, 5 / 5, disp .020).
  - Recorded as is; no further identity runs. Its cheap per-step cost does not change Q6's answer.
- e38-gq2 finished (queue empty). Steering = 5 jobs.

**Launch: guidance replication on new scenes (G5)** = e38-gq3. Queue scripts/exp38/guidance_queue3.txt.
- New option `--first_scene` (default 0 reproduces the old runs). Scenes 50..149, 100 per condition, toaster, full
  Jacobian, total λ 2560.
- Conditions: base, k0:2560, k9:2560, all:256, k3:2560, k6:2560, k7-9:853.
- Purpose: the n = 50 runs cannot order the steps past k0, so this separates "is every-step guidance needed" (Q6) from
  noise.
- **G5 prediction:**
  - k0 within ±.05 of base;
  - k9 and all:256 each gain ≥ +.08;
  - |k9 − all| ≤ .08: a single late step at matched total strength does as well as every step;
  - k3, k6 and k7-9 gain > 0.
  - Falsified if k0 gains ≥ +.08, or if all:256 beats every single step by ≥ +.10 (every-step guidance would then be
    needed).
- PENDING (user review): the scene range 50..149 and n = 100.
- e38-gq3 = job 4652105 (kempner, 1 GPU, 6 h). Steering = 6 jobs: gq3, p11k, p12g, p14k, p15g, p16k.

[10:53, 12-23] **DSRL progress** (stochastic eval, 50 scenes):
- P14, adaptive (the policy picks k), at ~100k:
  - toaster .62; k_hist 4/79/798/178/464/601/593/226/357/1897, so about 6 % of choices are at k ≤ 1;
  - mixer .66; k_hist spread over all k.
- P15 seed 1, toaster, at 102k: k0 .38, k6 .44. k0 is now learning, unlike its seed-0 counterpart at the same point.
- P12 at 252k: toaster k5 .56, mixer k5 .78.
- P11 (CoffeeSetupMug): k5 .14 at 152k; k8 .24 at 204k.
- P16 (kettle, seed 1): its base evals are .24 / .22, in line with the pooled .225.

[11:25, 12-23] **P12(b) final, mixer k5 (OpenStandMixerHead, DSRL at flow step 5, seed 0, 300k).**
- Stochastic .76, deterministic .74, against the pooled base .62: gain +.14.
- Mixer k0's gain is +.31, so the ratio is .45.
- P12(b) predicted a ratio ≤ .3; the falsification line was > .5. So the prediction **MISSED but was not falsified**.
- The mixer curve:

  | k | exec O lowfreq | ratio |
  |---|---|---|
  | k3 | — | .90 |
  | k4 | .39 | .70 |
  | k5 | .24 | .45 |

  - It declines gradually through O = .24. The steep drop at O* ≈ .35, read post hoc from CoffeeSetupMug and toaster,
    does not hold on the mixer.
- For Q1: one threshold O* does not fit every task. The decline happens across O ≈ .2–.6, with a task-dependent
  slope. To report: the pooled scatter of ratio vs O, without a threshold claim.
- P12(a) (toaster k5) is still running: .56 at 252k, against a predicted ≥ .64 (gain ≥ +.22 over the pooled .42).
- The guidance replication e38-gq3 is on its first condition (base, 100 scenes). Steering = 6 jobs.

[11:56, 12-23] **Progress.**
- **Guidance replication (gq3):** base on scenes 50..149 = .34 (n = 100). This is lower than scenes 0..49 (.52), so
  there is more headroom. The other conditions follow.
- **P12(a), toaster k5 (DSRL at flow step 5), 300k:** stochastic .56; the deterministic eval is pending.
  - Gain over the pooled .42 is +.14. With toaster k0's gain of +.45, the ratio is .31.
  - The prediction was a ratio ≥ .5, falsified below .3. At .31 it is at the line: **MISSED, not falsified**.
  - Both P12 halves land between their predictions and their falsification lines:
    - toaster k5 (O .44): ratio .31;
    - mixer k5 (O .24): ratio .45.
  - That is the opposite of the O ordering. On these two tasks, O does not order learnability across tasks. Within a
    task, it still orders k.
  - This weakens the Q1 claim ("one O* across tasks") further. Keep Q1 to within-task ordering plus the pooled
    scatter.
- **P16, kettle seed 1, at 52k:** k0 .04, k3 .14 (base .22–.24). Seed 0 at 52k was k0 .00, k3 .30. So k0 collapses
  early again. Watch whether it recovers, as seed 0 did by 300k (.20).
- Started an inventory of the authority definitions across models (P-C), to put every model on one protocol.

[12:05, 12-23] **P-C plan: one authority protocol for every model.** The inventory found three definitions in use:
- exp15 pi05_windows.py (pi0.5 / pi0 / SmolVLA on LIBERO, LIBERO-PRO and LIBERO-Plus): open fraction, full noise
  only, exec = 5 steps, although those DSRL runs execute 10 (pi0.5, SmolVLA) or 20 (pi0).
- exp35 authority.py (GR00T): standardized environment units, ratio of state means. Both variants, full and lowfreq.
- exp38 control_authority.py (pi0.5 RoboCasa): V(k) / V(0), exec 5 = the executed part, normalized space, lowfreq and
  full.

**Uniform definition:** V(k) / V(0), where V is the within-x_T variance of the part DSRL executes, in normalized model
space, with the DSRL agent's own noise (lowfreq, 3 modes) and also full noise. Per-state ratios are averaged over
states.

- pi05_windows.py gains:
  - `--w lowfreq` (z ~ N(0, I) through adsrl_pi0.rollout.lowfreq_noise);
  - `--exec_dsrl N`;
  - the saved per-k V.
  - The defaults reproduce the old runs.
- Launcher: scripts/exp38/slurm/uniform_authority.sbatch.
  - pi0.5, lowfreq: L90 #14 / #28 / #77, L10 #8, Plus obj_r324 / goal_c296. These are the settings with DSRL
    k-sweeps.
  - SmolVLA, lowfreq and full: obj_r324 / goal_c296.
  - Submit when e38-p12g ends.
- GR00T: recompute from authority.jsonl without the standardization (sum of the within variance over channels,
  per-state ratio). Executed = the whole chunk, so the feature already matches.
- **U1 prediction** (Q1 under one protocol):
  - within every setting, the DSRL gain ratio gain(k) / gain(k0) is non-increasing in O(k) order (no inversions
    larger than .2);
  - pooled over all (setting, k) points, the Spearman correlation of the ratio with O(k) is ≥ .6;
  - no single O* separates "learns" from "does not" across models: the misclassified points under the best threshold
    are ≥ 2.
  - Falsified if the pooled Spearman < .3.
- **U2 prediction:**
  - under one protocol, SmolVLA's lowfreq O at k6 is below pi0.5 LIBERO-Plus's on the same suites (the old full-noise
    midpoints were 4–5 vs 7–8 steps);
  - pi0.5 RoboCasa sits between the two.
  - Falsified if SmolVLA's O(6) ≥ pi0.5 Plus's on both suites.
- PENDING (user review):
  - state rollouts at query_freq 5 (exp15's states, kept so the states match the old runs) while DSRL executes 10;
  - z ~ N(0, I) rather than the agent's bounded actions.

[12:26, 12-23] **P12 final** (e38-p12g completed):
- Toaster k5 deterministic eval .56 = stochastic .56, so P12(a)'s ratio is .31 (MISSED, not falsified).
- Mixer k5: .76 / .74, ratio .45 (MISSED, not falsified). See 11:25 / 11:56.
- **Guidance replication, k0 on new scenes:** .33 vs base .34 (n = 100, 3 / 4 discordant). Step 0 has no leverage
  here either: 6 of 6 runs.
- **Launched e38-uauth** = job 4667380: kempner_requeue, 1 GPU, 8 h, resume-safe per state. It is the P-C uniform
  authority job (see 12:05). Steering = 6 jobs: gq3, p11k, p14k, p15g, p16k, uauth.

[12:57, 12-23] **Guidance replication (G5), k9 on new scenes:** k9:2560 = .62 vs base .34 (n = 100, 30 / 2 discordant,
sign p < 1e-6). Single-step k9 guidance gains +.28; k0 gains −.01.
- The two G5 clauses checked so far hold.
- all:256 is next and decides the every-step question.
- e38-uauth (4667380) was preempted on kempner_requeue at 12:52 during its first rollouts and is pending again
  (requeue, resume-safe). If it is preempted again before producing states, move it to kempner.

[13:28, 12-23] **G5, every-step guidance vs single steps (toaster reach, full Jacobian, scenes 50..149, total λ 2560
in every condition):**

| condition | success | gain | better / worse | p |
|---|---|---|---|---|
| base | .34 | — | — | — |
| k0:2560 | .33 | −.01 | 3 / 4 | 1.0 |
| k9:2560 | .62 | +.28 | 30 / 2 | < 1e-6 |
| all:256 | .61 | +.27 | 31 / 4 | < 1e-5 |

- G5 clauses so far:
  - k0 within ±.05: holds;
  - k9 and all ≥ +.08: hold;
  - |k9 − all| = .01 ≤ .08: holds.
- **At matched total strength, one gradient step at the last flow step does what ten steps do.** It needs a tenth of
  the backward passes through the network.
- k3, k6 and k7-9 follow.
- Note: all:256 spends 1/10 of its strength at k0, where the gradient is ≈ 0, so its effective strength is ~.9 × k9's.
  The ordering is unchanged.

**DSRL progress:**
- P15 seed 1, toaster, at 150k: k0 .80, k6 .50. Seed 0 at 150k: k0 .80, k6 low. The window replicates.
- P16 seed 1, kettle, at 100k: k0 .14, k3 .34 (seed 0 at 100k: k0 .06).
- P11 and P14 are unchanged since the last tick.

**e38-uauth moved to kempner as e38-uauth2** (job 4680113), after two requeue preemptions in 40 min (logged in
COORDINATION.txt).
- Caveat: the LIBERO state rollouts are not bit-reproducible. The first attempt's pool had 362 chunks (base .33), the
  second 421 (base .17).
- States already saved come from one pool, and resumed states from another. Both are on-policy draws of the
  unsteered policy, so the pooled mean is unbiased, but chunk_index does not identify a state across attempts.

[13:59, 12-23] **G5:** k3:2560 = .53 (+.19, 23 / 4, p .0003; n = 100).
- Ordering so far: k9 .62 ≈ all .61 > k3 .53 >> k0 .33 ≈ base .34.
- k3 trails k9 by .09 (paired: to be checked from the CSV once complete). k6 and k7-9 follow.
- e38-uauth2 is running on kempner (A100): L90 #14 done, now #28 / #77.

[14:29, 12-23] **G5:** k6:2560 = .57 (+.23, 29 / 6, p .0001).
- Ordering: k9 .62 ≈ all .61 > k6 .57 > k3 .53 >> k0 .33 ≈ base .34.
- Past k0 the gain rises gently with k, while the displacement it costs stays similar (.037–.056).
- k7-9 is last.
- **Budget watch:**
  - P14 (adaptive) is at 146k after 12.3 h, about 12k env steps / h. Its 24 h limit ends near 290k, short of 300k.
  - P11 (CoffeeSetupMug 600k) is at 241k after 11.2 h, so it ends near 480k.
  - Both resume from checkpoints. Resubmit each when its job ends; a pending continuation now would exceed the 6-job
    cap.
- e38-uauth2: L90 #14 / #28 / #77 are done, L10 #8 is running.

[15:00, 12-23] **G5 complete: HOLDS on every clause.** Toaster reach, full Jacobian, total λ 2560 per condition.

Replication (scenes 50..149):

| condition | success | vs base: better / worse | p |
|---|---|---|---|
| base | .34 | — | — |
| k0:2560 | .33 | 3 / 4 | 1.0 |
| k3:2560 | .53 | 23 / 4 | .0003 |
| k6:2560 | .57 | 29 / 6 | .0001 |
| k9:2560 | .62 | 30 / 2 | < 1e-6 |
| k7-9:853 | .63 | 34 / 5 | < 1e-5 |
| all:256 | .61 | 31 / 4 | < 1e-5 |

Pooled with the first run (scenes 0..149, n = 150, paired sign tests between conditions):

| comparison | success | better / worse | p |
|---|---|---|---|
| k9 vs all | .65 vs .63 | 15 / 11 | .56 |
| k9 vs k6 | .65 vs .55 | 22 / 6 | .004 |
| k9 vs k3 | .65 vs .57 | 22 / 10 | .05 |
| k6 vs k3 | .55 vs .57 | 15 / 19 | .61 |
| k3 vs k0 | .57 vs .37 | 35 / 5 | < 1e-6 |
| k0 vs base | .37 vs .39 | 4 / 6 | .75 |

- **Q6 answer for pi0.5 OmniGuide-style guidance (a gradient through the network) on this task:**
  - every-step guidance is not necessary;
  - one step at the last flow step equals all 10 steps at matched total strength, with 1/10 of the backward passes;
  - the first step is wasted;
  - the middle steps work but less well than the last (k9 > k6, p .004).
- The window is the reverse of DSRL's: DSRL loses its leverage late, and guidance gains it late.
- G4's early-window surprise (k0-4 +.14) is explained by k3-4 inside that window: k3 alone gives +.20 pooled.

**Launch G6, dose response** (does "one late step = every step" hold across strengths?). The same job script
(queue_worker.sbatch) runs queue scripts/exp38/guidance_queue4.txt: it appends k9:1280, all:128, k9:5120 and all:512
to guidance_rep_toaster. The finished conditions are skipped (resume per condition).
- **G6 prediction:**
  - at each matched total λ (1280, 5120), |k9 − all| ≤ .08;
  - success at 1280 is below 2560 for both;
  - 5120 saturates (within .05 of 2560) or drops, with lifted falling as the push overrides the grasp.
  - Falsified if at either λ the pair differs by ≥ .12 with paired p < .05.
- PENDING (user review): the λ grid ×0.5 / ×2.
- e38-gq4 = job 4696676 (kempner, 1 GPU, 4 h). Steering = 6 jobs: gq4, p11k, p14k, p15g, p16k, uauth2.

[15:31, 12-23] **P-C first numbers: pi0.5 LIBERO under the uniform protocol.**
- Protocol: V(k) / V(0) over DSRL's executed 10 steps, with DSRL's lowfreq z, 40 states (goal_c296: 20 so far).
- Summary script: scripts/exp38/uniform_authority_summary.py (numpy; run in an overlap step). It writes
  uniform_summary_<feature>.json into each root.

| setting | lowfreq midpoint [95 % CI] | full-noise midpoint (exp15 / 36 'action' = executed) |
|---|---|---|
| L90 #14 | 6.47 [5.79, 7.18] | 6.98 |
| L90 #28 | 7.62 [7.17, 8.03] | 7.26 |
| L90 #77 | 8.07 [7.75, 8.27] | 7.93 |
| L10 #8 | 8.14 [7.27, 8.57] | 8.47 |
| Plus obj_r324 | 8.01 [7.23, 8.47] | 7.95 |
| Plus goal_c296 | 6.83 [6.44, 7.30] | 7.24 |

- **The noise parameterization barely matters for pi0.5:** lowfreq and full midpoints agree within .5 step, inside
  the CIs. So the old full-noise windows can stand in for the DSRL-relevant ones on pi0.5 LIBERO.
- **Same architecture, different checkpoint:** pi0.5 LIBERO midpoints are 6.5–8.1, against 2.6–4.0 for pi0.5
  RoboCasa365 (exp38, the same lowfreq exec protocol). For Q2, the checkpoint / training data moves the window by
  ~4 steps, more than the task does within a checkpoint (spread ~1.5 steps).
- **DSRL at k9 vs authority there.** O_lowfreq(9) on the pi0.5 DSRL tasks:

  | task | O(9) | DSRL k9 result |
  |---|---|---|
  | #14 | .15 | .45 vs k0 .74 |
  | #77 | .26 | .74 vs .96 |
  | obj_r324 | .31 | .44 vs .90 |
  | goal_c296 | .12 | .34 vs 1.00 |

  - At O(k6) = .56–.81, k6 ties k0 everywhere.
- Correction to the uauth plan: SmolVLA's DSRL tasks are **goal_c59 and obj_r412**, not c296 / r324.
  - The running job measures SmolVLA on c296 / r324. That serves U2, the same-suite comparison with pi0.5.
  - The launcher now takes PARTS / SMOLVLA_SUITES. Next: PARTS=smolvla SMOLVLA_SUITES="plus:goal_c59 plus:obj_r412",
    for U1 pairing, when a slot frees.

[16:03, 12-23] **P-C: SmolVLA obj_r324, lowfreq, uniform protocol (40 states).**
- Executed 10 steps: midpoint 4.67 [4.56, 4.77], O(6) = .26. pi0.5 on the same suite: 8.01, O(6) = .75.
- U2 holds on the first suite. goal_c296 and the full-noise variant follow.
- The `nan` exec midpoints in the job log are the open fraction's curve_stats on lowfreq z. The within-x_T share of
  the total is < .5 already at k0, so the curve never crosses .5. This is not a bug: the summary uses V(k) / V(0).
- G6 so far: k9:1280 = .56 (+.22 vs base .34; 27 / 5) against k9:2560 .62, so the effect rises with strength.
  all:128 is next.

[16:34, 12-23] **G6:** all:128 = .54 (+.20, 25 / 5) vs k9:1280 = .56. At half strength, one late step again matches
every step (|Δ| = .02). The ×2 pair (k9:5120, all:512) follows.

**DSRL:**
- P16 (kettle seed 1) at 200k: k0 .38, k3 .26 (base .22–.24). k0 recovered and is now ahead, so P16 is trending
  toward "k0's seed-0 failure was a seed fluke".
- P14 adaptive at 150k: toaster .66, mixer .78.
- P11 at 253k: CoffeeSetupMug k5 .18, k8 .20.
- **P14 interim, k choices** (training k_hist over the last log window):
  - toaster at 167k: k ≤ 4 gets 26 %, k ≥ 7 gets 35 % (pk9 .27). Its eval at 100k: k ≤ 4 got 29 %.
  - mixer at 171k: k ≤ 4 gets 76 %, k ≥ 7 gets 14 %.
  - On the toaster, adaptive is on the falsifying side of P14(a): < 40 % on k ≤ 4.
  - One reading: the agent uses late k as an "off switch". At k9 the noise has ~no authority, so it falls back to the
    base policy where its z would hurt. Adaptive success is .66 vs fixed k0's .80 at 150k.
  - To test at the final: the per-state chosen k vs the state's O(k) profile. Not available from the logs; noted for
    the analysis.

[17:05, 12-23] **e38-uauth2 complete (fail=0). U2 HOLDS.** Uniform protocol: V(k) / V(0) over the executed 10 steps,
40 states per setting.

| model, suite | lowfreq (DSRL z) midpoint | O(6) | full-noise midpoint | O(6) |
|---|---|---|---|---|
| SmolVLA goal_c296 | 4.37 [4.18, 4.57] | .24 | 4.92 [4.72, 5.16] | .34 |
| SmolVLA obj_r324 | 4.67 [4.56, 4.77] | .26 | 5.24 [5.14, 5.35] | .37 |
| pi0.5 goal_c296 | 6.75 [6.50, 7.02] | .64 | 7.24 (exp36) | .71 |
| pi0.5 obj_r324 | 8.01 [7.23, 8.47] | .75 | 7.95 (exp36) | .76 |

- On the same states and suites, SmolVLA hands control from the noise to the model ~2.5–3.5 steps earlier than
  pi0.5.
- For SmolVLA, the DSRL parameterization makes the window ~.5 step earlier than full noise: the low modes resolve
  first. For pi0.5 the two agree.
- The old exp36 SmolVLA number (open fraction over the whole 50-step chunk) gives 4.4, close to lowfreq-exec.
- Launched **e38-uauth3** (job 4727063): SmolVLA on its DSRL tasks goal_c59 / obj_r412, lowfreq + full, for the U1
  pairing.
- **G6:** k9:5120 = .53 (+.19, 25 / 6) < k9:2560 .62. Doubling the strength over-pushes: disp .081, lifted .85 vs
  .92. The predicted "saturates or drops" holds for k9. all:512 is last.

[17:40, 12-23] **G6 complete** (toaster, scenes 50..149, base .34; paired tests between conditions):

| total λ | k9 single | all 10 steps | k9 vs all: better / worse | p |
|---|---|---|---|---|
| 1280 | .56 | .54 | 12 / 10 | .83 |
| 2560 | .62 | .61 | 9 / 8 | 1.0 |
| 5120 | .53 | .62 | 13 / 22 | .18 |

- At ×½ and ×1, one late step = every step.
- At ×2 the single step over-pushes: disp .081, lifted .85, success .53, down from .62 (k9 2560 vs 5120: 17 / 8,
  p .11). Every-step guidance holds at .62.
- Prediction "|k9 − all| ≤ .08 at each λ": MISSED at ×2 (.09), but not falsified (< .12 and p > .05).
- Reading: a single step has a lower strength ceiling. Spreading the same total over steps is more forgiving of
  over-strength, while at a tuned strength the late single step is as good.

**Q6 across modalities from the existing exp32 image data** (new stdlib script scripts/exp38/q6_image_table.py;
paired gain over base, 100 items, total size matched; windows only at λ .15).
- t2i rewards (DiT, SD3.5, ADM-u; PickScore / aesthetic / HPS):
  - the best single step is always late (k16–18 of 20);
  - at low strength (.05) it matches or beats all-step on DiT / SD3.5 (PickScore: DiT +1.01 vs +.72, SD3.5 +.93
    vs +.81);
  - at .15 the late 4-step window w16 beats all-step (DiT PickScore +2.17 vs +1.64, SD3.5 +2.18 vs +1.48,
    aesthetic +1.27 / +1.37 vs +.95 / +1.22), and beats the single step (+1.05 / +.94);
  - at .45 single steps collapse (≤ +.08 or negative) while all-step keeps +1.5–2.5. This is the same strength
    ceiling as the robot.
- Inverse problems (sr4, box, deblur; PSNR):
  - every-step guidance is best at .15 (ADM +10.3 to +11.1 dB vs best single step +7.2 to +8.2 at k8; DiT +4.3 to
    +4.7 vs +1.8 to +2.0);
  - the best single step is mid-trajectory (k6–k10), not the last.
  - At .45, ADM's all-step guidance over-pushes (+0.3 to +5.2) while single steps at k14–16 give +5.5 to +9.7.
- **Emerging rule for Q6:**
  - (1) the first steps are never the place to guide;
  - (2) for a low-dimensional "go there" energy (reward, end-effector attractor), a single late step or a late short
    window recovers every-step guidance at tuned strength, with 1/10–1/5 of the backward passes;
  - (3) for a high-dimensional measurement-consistency energy (inverse problems), every-step guidance is needed,
    and the best single step is mid-trajectory;
  - (4) a single step has a lower strength ceiling, and spreading buys robustness to over-strength.
  - Mechanism to state (hypothesis): one step can move x̂0 only as far as the model will carry it. A constraint that
    pins many dimensions has to be re-imposed after each denoising step undoes part of it.

**Launch G7** (does a late window beat both at high strength on the robot, as w16 does on images?): queue
scripts/exp38/guidance_queue5.txt adds k7-9:1707, k8-9:2560 and k5-9:1024 at total λ 5120 on the same scenes.
- **G7 prediction:**
  - at λ 5120, k7-9 ≥ all-step (.62) − .05, and k7-9 > k9 single (.53) by ≥ .05;
  - k8-9 lies between k9 and k7-9.
  - Falsified if k7-9 ≤ .55 (a late window does not rescue the over-push).
- e38-gq5 = job 4735814 (kempner, 1 GPU, 3 h). Steering = 6 jobs: gq5, p11k, p14k, p15g, p16k, uauth3.

[18:10, 12-23] **P-C complete for the LIBERO side (e38-uauth3 done). SmolVLA on its DSRL tasks,** uniform protocol:

| task | lowfreq midpoint | O(3) / O(6) / O(9) | full-noise midpoint |
|---|---|---|---|
| goal_c59 | 4.59 [4.42, 4.76] | .78 / .26 / .01 | 5.24 |
| obj_r412 | 4.81 [4.69, 4.94] | .81 / .30 / .02 | 5.36 |

**U1 (Q1 under one protocol).** results/exp38/u1_points.csv holds 21 (model, task, k) points with sources: pi0.5
RoboCasa 9, pi0.5 LIBERO-Plus 6, SmolVLA LIBERO-Plus 6. Each pairs O_lowfreq_exec(k) with gain(k) / gain(k0).

- Pooled Spearman(O, ratio) = **.80** (pi0.5 .86, SmolVLA .83): ≥ .6, so it HOLDS.
- The best single threshold, O* = .39 ("learns" = ratio ≥ .5), misclassifies 3 points:
  - pi0.5 toaster k5 (O .44, ratio .31);
  - SmolVLA goal_c59 k6 (O .26, ratio .90);
  - SmolVLA obj_r412 k6 (O .30, ratio .72).
  - This is ≥ 2, so the "no single O* across models" clause HOLDS. SmolVLA still learns at O ≈ .3, where pi0.5
    RoboCasa does not.
- Within-setting monotonicity: one inversion > .2. SmolVLA goal_c59 k3 beats k0 (ratio 1.58; .785 vs .615 pooled
  over 200 episodes). That clause FAILS on 1 of 7 settings.
- Not falsified (Spearman ≫ .3).
- **Reading for the paper:**
  - authority orders DSRL learnability across 2 models, 2 benchmarks and 7 tasks (rank correlation .80);
  - the cut point is model-dependent: SmolVLA ~.25, pi0.5 ~.4–.6;
  - so the prescription is "steer where O is high", with each model's own O curve measured, not a universal O*.
- Not in U1:
  - GR00T (flat k-curve; O_dsrl(k3) .35–.64 with ratios ≈ 1, the same direction as SmolVLA's tolerance);
  - pi0.5 LIBERO-90 (the exp15 metric is the mean success over evals, not finals);
  - the kettle (k0 control failed on seed 0).
- e38-p16k was requeued by Slurm at 18:05 (kempner, new node holygpu8a19501). It resumes from its checkpoint.

[18:39, 12-23] **G7: FALSIFIED** (on its line).
- k7-9:1707 (total λ 5120) = .55 (28 / 7 vs base), against the falsification line "k7-9 ≤ .55".
- The late 3-step window over-pushes like the single step: disp .080 vs k9 .081, lifted .83.
- Every-step guidance at the same total λ moves the actions less (disp .069) and keeps .62.
- **Correction to the 17:40 reading:** spreading over three late steps does not buy robustness. What protects
  all-step guidance at high λ is that ~30 % of its budget lands on early steps with ~no leverage (k0 gradient ≈ 0,
  disp at k0 1/30 of k9). So at matched total λ, its effective push is smaller.
- The fair comparison is at matched displacement. By that measure:

  | condition | disp | success |
  |---|---|---|
  | k9:2560 | .048 | .62 |
  | all:512 | .069 | .62 |
  | k9:5120 | .081 | .53 |

  - Success peaks near disp ≈ .05–.07 whichever step delivers it.
- The same caveat applies to the image windows (w16 vs all at matched total size). It is to be checked with
  delta_lat in exp32 before the image claim (4) is written.
- k8-9:2560 and k5-9:1024 follow.

DSRL:
- P15 seed 1 at 200k: toaster k0 .74, k6 .54.
- P16 at 250k: kettle k0 .40, k3 .28.
- P11 at 300k: CoffeeSetupMug k8 .20.

[18:45, 12-23] **Image Q6 at matched displacement.** q6_image_table.py now prints d = the mean latent displacement
from the unsteered sample (λ .15, gain / d):

| setting | best single step (k16–18) | late window w16 | all-step |
|---|---|---|---|
| DiT PickScore | +1.05 / .13 | +2.17 / .09 | +1.64 / .37 |
| SD3.5 PickScore | +.94 / .15 | +2.18 / .10 | +1.48 / .78 |
| DiT aesthetic | +.57 / .13 | +1.27 / .09 | +.95 / .34 |
| SD3.5 aesthetic | +.49 / .15 | +1.37 / .10 | +1.22 / .69 |

- **On images the late window dominates all-step on both axes:** more reward and 4–8× less displacement. So for
  image rewards the 17:40 claim (2) holds at matched displacement too, and more strongly.
  - Here all-step's extra displacement comes from its early pushes. On images an early push changes the composition
    and is amplified; on the robot an early push has no leverage and is wasted.
  - So matched total λ is not matched effect, and it fails in opposite directions in the two modalities.
- **Inverse problems:** all-step (d .55–.73) beats the w4 window (d .60–.82) at similar displacement (ADM sr4
  +10.9 vs +9.4 dB). Claim (3), that inverse problems need every step, holds at matched displacement.
- **Revised claim (4):** single steps have a lower strength ceiling (images at .45, robot at λ 5120). On images a
  short late window spreads the push and fixes that. On the robot, a 3-step late window does not (G7).
  - The robot result is consistent with its last 3 steps having similar leverage, so k7-9 acts like one step.
- For the paper, report the gain vs displacement curve per condition (matched effect) next to the matched-total-λ
  table.

[19:15, 12-23] **G7:** k8-9:2560 (total 5120) = .58, disp .082. It is between k9 (.53) and all (.62), as predicted for
k8-9, but the window rescue failed (k7-9 .55; see 18:39). k5-9:1024 is last.

**Launch M1 (Q7: is the action mode decided earlier than the variance resolves?).** This is the user's idea of
2026-12-23 on real multimodality, done on naturally bimodal states. N1 found top-PC bimodality in 53–63 % of states,
and the measured window 1.4–2.2 steps earlier than the Gaussian null on all 5 tasks.
- control_authority.py gains `--save_raw`: the executed chunks of the whole k-sweep per state, as
  raw_<seed>_<chunk>.npy of shape (K, M·R, 5, 12).
- Job: queue scripts/exp38/mode_queue.txt runs full noise, 5 RoboCasa tasks, 30 states each, M 8 × R 8.
- **Analysis, fixed now:**
  - Per state, cluster the 64 fresh k = 0 executed chunks into 2 modes: 2-means on the top-PC scores, with the bimodal
    / unimodal split by the bimodality coefficient > .555 (as modality_check.py).
  - For each k, the commitment C(k) = mean over the M bases of the fraction of the R branches in the base's majority
    mode, normalized to (C(k) − C(0)) / (1 − C(0)).
  - The mode midpoint is where the normalized C crosses .5. Compare it with the variance midpoint (1 − O crosses .5)
    on the same states.
- **M1 prediction:**
  - on bimodal states, the mode midpoint precedes the variance midpoint by ≥ .5 step on ≥ 4 of 5 tasks: the mode is
    chosen before the within-mode detail resolves;
  - the per-state gap (variance − mode midpoint) correlates positively with the per-state N1 gap (null − measured
    window), Spearman ≥ .2.
  - Falsified if the mode midpoint is at or after the variance midpoint on ≥ 3 tasks.
- PENDING (user review): 2 modes, top-PC clustering, BC > .555.
- e38-mode = job 4755796 (kempner, 1 GPU, 3 h). Steering = 6 jobs: gq5, mode, p11k, p14k, p15g, p16k.

[19:42, 12-23] **G7 complete** (total λ 5120, scenes 50..149, base .34):

| condition | success | disp |
|---|---|---|
| k9 | .53 | .081 |
| k7-9 | .55 | .080 |
| k8-9 | .58 | .082 |
| k5-9 | .58 | .084 |
| all | .62 | .069 |

- Every late window over-pushes about equally (disp ≈ .08).
- Only all-step, which spends budget on the no-leverage early steps, stays lower in displacement and higher in
  success. The robot's success depends on the displacement delivered, not on how many steps deliver it (see 18:39).
- e38-gq5 done.

**M1 partial** (scripts/exp38/mode_commitment.py; full noise, 30 states per task):

| task | states | mode midpoint | variance midpoint | null midpoint | gap (variance − mode), mean / median | Spearman(gap, null gap) |
|---|---|---|---|---|---|---|
| toaster | bimodal (20) | 3.28 | 4.31 | 6.47 | +1.03 / +.56 | +.33 |
| toaster | unimodal (10) | 6.07 | 5.37 | — | −.69 | — |
| mixer | bimodal (20) | 3.32 | 3.37 | 5.59 | +.05 | +.29 |
| mixer | unimodal (9) | 3.86 | 3.55 | — | −.31 | — |

- On the toaster, the mode is decided a step before the variance resolves, on bimodal states only. On unimodal
  states the "mode" split is arbitrary and its midpoint comes late, a built-in control.
- On the mixer, mode and variance resolve together.
- The Spearman correlation with the null gap is +.29 to +.33 on both tasks (≥ .2: that clause holds so far).
- So far 1 of 2 tasks meets the ≥ .5-step clause. Kettle, stove and coffee follow.

[19:50, 12-23] **Launch G8 (Q6 on images: window size × strength).**
- New options in scripts/exp32/run_bench.py: `--windows` (custom windows), `--windows_all_lams` and
  `--windows_only`. The defaults reproduce exp32.
- Rows append to the finished exp32 runs, so the base rows are shared and paired.
- Launcher: scripts/exp38/slurm/q6_images.sbatch.
  - DiT t2i, PickScore and aesthetic: late windows 18-19, 16-19, 12-19 and 8-19 at λ .05 / .15 / .45. k19 and all
    exist.
  - ADM inverse, sr4 and deblur: halves 0-9 / 10-19 and a middle 4-11 at .15.
- **G8 prediction:**
  - DiT: at every λ, the best late window (size 2–8) beats both k19 and all-step on the steered reward, with the
    smallest displacement per unit of gain;
  - at .45, windows of size 4–8 keep a gain ≥ all-step's, while k19 collapses;
  - ADM inverse: the late half 10-19 recovers ≥ 80 % of all-step's PSNR gain, and the early half 0-9 < 50 %.
  - Falsified if at .15 all-step beats every late window on DiT PickScore by ≥ 10 % of its gain, or if ADM's late half
    recovers < 50 %.
- e38-q6img = job 4762645 (kempner, 1 GPU, 5 h). Steering = 6 jobs: mode, q6img, p11k, p14k, p15g, p16k.

[20:14, 12-23] **M1, 4 of 5 tasks** (bimodal states; mode midpoint vs variance midpoint; gap = variance − mode):

| task | bimodal states | mode | variance | gap (mean / median) | Spearman(gap, null gap) |
|---|---|---|---|---|---|
| toaster | 20 | 3.28 | 4.31 | +1.03 / +.56 | +.33 |
| kettle | 18 | 3.41 | 4.36 | +.95 / +.82 | −.07 |
| mixer | 20 | 3.32 | 3.37 | +.05 / +.11 | +.29 |
| stove | 8 | 4.96 | 4.38 | −.58 / −.75 | −.29 |

- Unimodal controls: gap −.3 to −1.05 on all 4 tasks. With no real modes, the split is arbitrary and commits late.
- On toaster and kettle, the mode is chosen ~1 step before the variance resolves. On the mixer they coincide. On
  the stove the mode comes later, but it has few bimodal states (8 of 30, BC share 18 % in N1).
- The correlation with the N1 null gap is mixed in sign. That clause fails so far (2 of 4 ≥ .2).
- Coffee decides the ≥ .5-step clause: 2 of 4 so far, ≥ 4 needed. The prediction cannot hold now; falsification
  needs ≥ 3 tasks at or after.
- Image G8: DiT at item 31 / 100 (~0.7 min / item).

[20:50, 12-23] **M1 complete: MISSED, not falsified.** Coffee (21 bimodal states): mode 3.53, variance 4.02, gap +.49
(median +.06). Over 5 tasks:
- the ≥ .5-step clause holds on 2 (toaster +1.03, kettle +.95);
- coffee +.49 and mixer +.05 are before but small;
- stove −.58 is after (8 states).
- Falsification needed ≥ 3 at or after, and there is 1.
- Spearman with the null gap is ≥ .2 on 2 of 5. That clause fails.
- **Robust part:**
  - On bimodal states the mode midpoint is consistent across tasks: 3.3–3.5 on 4 of 5 (stove 5.0).
  - The variance midpoint varies more (3.4–4.4).
  - Every unimodal control commits after its variance (−.3 to −1.1).
  - So on states with real alternatives, the choice between them is made at k ≈ 3.4 (t ≈ .66). That is no later than
    the variance on 4 of 5 tasks, but not reliably a step earlier.
- **Answer to the user's question (does forced multimodality make the noise matter more, and when):**
  - in bimodal states the noise picks the mode, by step ~3.4 of 10, and DSRL's window ends near there (2.6–4.0);
  - the Gaussian null misses this, which explains its late bias (N1).
  - A designed ambiguous task is not needed for this point: naturally bimodal states are 27–70 % of states.

**P16 final (kettle seed 1, 300k): HOLDS.**
- k0 .40 / .36 (stochastic / deterministic), k3 .26 / .16; base .22–.24.
- The prediction "k0 ≥ k3 − .05" holds.
- Two-seed kettle: k0 .30, k3 .31 (mean of 4 evals each). The kettle is a high-variance task, not an exception to
  early steering. Seed 0's k0 failure was the seed.
- e38-p16k COMPLETED at 20:14.

**GR00T under the uniform definition** (exp35 authority.jsonl recomputed: per-state Σ_c within_c(k) / Σ_c
within_c(0), env units, whole executed chunk = 16 steps):

| k | dsrl O | full O |
|---|---|---|
| k1 | .99–1.03 | .99–1.03 |
| k2 | .71–.87 | .70–.89 |
| k3 | .24–.53 | .26–.53 |

- 4 tasks. The k3 values are PickPlaceDrawerToCounter .24, TurnOnMicrowave .40, OpenDrawer .48, CoffeeSetupMug .53.
- GR00T's DSRL is flat through k3 (exp35), so it learns at O .24–.53. Like SmolVLA, it is tolerant of low O.
- Only pi0.5 RoboCasa needs O ≳ .45.

**Launch G9 (Q5: the selection family on the same energy and task).** robocasa_guidance.py gains `bon<k>:<N>`:
best-of-N noise selection at step k by the reach energy, no gradient. N candidates are re-noised at k (at k0, N fresh
x_T), each sampled to the end, and the lowest-energy chunk is executed. The base chunk is executed when the energy is
off.
- Queue scripts/exp38/guidance_queue6.txt: bon9:8, bon0:8, bon3:8 and bon6:8 on scenes 50..149, paired with G5's
  base and guidance rows.
- **G9 prediction:** selection works early and fades late, the opposite of guidance on the same energy.
  - bon0 ≥ bon9 + .05;
  - bon9 within ±.05 of base: its candidates barely differ at k9;
  - bon0 gains ≥ +.05 over base.
  - Falsified if bon9 ≥ bon0 + .05.
- PENDING (user review): N = 8, the reach energy as the selector.

[21:35, 12-23] **G9 started** (job 4778182, A100-40GB, 21:11). The bon9 condition is stepping envs with no error, so
the untested selector code runs. Results will take several hours (4 conditions × 100 episodes, 9 samples per chunk).

**G8 DiT text-to-image half complete: HOLDS on the steered reward, with one partial clause and a side-effect
caveat.**

Windows (steps of 20):

| window | steps |
|---|---|
| v2 | 18–19 |
| w16 | 16–19 |
| v8 | 12–19 |
| v12 | 8–19 |
| all | 0–19 |

Same total λ in every condition; paired gain over base, n = 100 prompts. Cells give reward gain / CLIP-score change, then
d = latent displacement.

PickScore:

| λ_rel | k19 alone | v2 | w16 | v8 | v12 | all |
|---|---|---|---|---|---|---|
| .05 | +.96 | +1.38 / +.27, d .04 | **+1.40 / +.19, d .04** | +1.16 | +.95 | +.72 / +.22, d .20 |
| .15 | +.27 | +1.58 | **+2.17 / +.57, d .09** | +2.07 | +1.87 | +1.64 / +.69, d .37 |
| .45 | −1.51 | +.25 | +2.02 | +2.70 / +.74, d .26 | **+2.76 / +.67, d .41** | +2.55 / +1.17, d .58 |

Aesthetic:

| λ_rel | w16 | v8 | v12 | all |
|---|---|---|---|---|
| .05 | +.91 / −.80 | — | — | +.37 / −.10 |
| .15 | +1.27 / −.93 | +1.37 / −.97 | — | +.95 / −.27 |
| .45 | +1.00 | +1.58 / −1.58 | +1.75 / −1.55 | +1.55 / −1.08 |

- **Clause 1 (the best late window of size 2–8 beats k19 and all-step at every λ): HOLDS** on both rewards.
  - The margin over all-step is large at .05 / .15 (×1.3–2.5).
  - At .45 it is a tie (v8 +2.70 vs +2.55; aesthetic +1.58 vs +1.55).
  - The late window always moves the latent 2–5× less.
- **Clause 2 (at .45, windows of size 4–8 keep a gain ≥ all-step's): PARTIAL.** Size 8 does (v8), size 4 does not
  (w16 2.02 < 2.55; aesthetic 1.00 < 1.55). k19 alone collapses (−1.51) as predicted.
- **Falsifier (all-step beats every late window by ≥ 10 % at .15): not met.**
- **New regularity: the window needed grows with strength.** The best window holds about .04–.06 λ per step:
  - .05: 1–2 steps;
  - .15: 4 steps;
  - .45: 8–12 steps.
  - Rule: put guidance on the last steps, and widen the window just enough that no step gets more than ≈ .05 √D.
- **Side effect:**
  - On aesthetic, late windows cost more prompt fidelity than all-step: CLIP −.8 to −1.6 vs −.1 to −1.1. The late
    push changes style without the early steps' layout adjustment.
  - On PickScore the CLIP change is similar (+.2 to +.8 vs +.2 to +1.2).
  - Report the side effect with the gain.
- ADM inverse (h0 / h10 / m4) is running: sr4 item 37 / 100.
- `q6_image_table.py` gains `--all_windows`.

[21:55, 12-23] **G8 complete. The ADM inverse clause is FALSIFIED, and the explicit falsifier is met.**

ADM (20 steps, k0 = noise), λ_rel .15, PSNR gain over base (dB), n = 100 images.

| window | sr4 | deblur | d |
|---|---|---|---|
| all 0–19 | +10.89 | +11.08 | .60 |
| h0 0–9 (early half) | +10.18 | +10.07 | .64 |
| h10 10–19 (late half) | +3.19 | +3.17 | .22 |
| **m4 4–11 (middle)** | **+11.30** | **+11.48** | .63 |
| w4 4–7 | +9.38 | +8.58 | — |
| w0 0–3 | −2.17 | −2.17 | 2.06 |

- I predicted the late half would recover ≥ 80 % and the early half < 50 %. It is the reverse:
  - the early half recovers 91–93 %;
  - the late half recovers 29 %, below the 50 % falsifier.
- The middle 8 steps (4–11) match or beat all 20 at the same displacement.
- The first 4 steps alone hurt (d 2.0: an over-push on a near-noise latent).
- **Corrected reading of the image Q6:**
  - Inverse problems do not need every step. They need the early-to-middle steps, where the coarse structure that sr4
    and deblur measure (low frequencies) is decided.
  - Reward guidance (PickScore / aesthetic, which judges detail and style) needs the late steps.
  - So "every step" is not necessary in either case. The window tracks which frequencies the energy constrains.
  - Same pattern as the robot: guidance's leverage sits where the targeted quantity is still being decided.
  - My earlier line 2035 ("claim (3) holds") is superseded.
- STEERING-RESULTS 21:00 rows corrected (marked).
- Steering jobs: 4 (gq6, p11k, p14k, p15g). 2 slots free.

[22:05, 12-23] **Launch G10 (Q6, the frequency explanation of the image window).**
- ADM inverse super-resolution at factors 2 / 8 / 16. sr4 exists.
- Same 100 ImageNet val images, measurement noise σ_y .05, λ_rel .15.
- Windows: 4-step w0 / w4 / w8 / w12 / w16, halves h0 / h10, middle m4, all.
- `run_bench.py` make_operator gains `sr<f>`. sr4 is unchanged.
- Output in `$E32/runs/adm_inverse_freq`, plus base rows.
- Why: G8 put the inverse window at steps 4–11 and the reward window at 16–19. My explanation is that guidance acts
  where the frequencies the energy constrains are still being decided. A coarser measurement (sr16) constrains only
  low frequencies; a finer one (sr2) also constrains mid and high ones.
- **G10 prediction:**
  - the best 4-step window moves later, or stays, as the factor shrinks: best-window start sr16 ≤ sr8 ≤ sr4 (= 4) ≤ sr2;
  - the late-half share h10 / all rises monotonically: sr16 < sr8 < sr4 (.29) < sr2;
  - sr2's h10 share is ≥ .45.
  - **Falsified if** sr2's h10 share ≤ sr16's h10 share, or if sr2's best window starts earlier than sr16's.
- PENDING (user review): factors 2 / 8 / 16 (average pooling, as in DPS's sr4); λ .15 only.

[22:50, 12-23] **G9, first condition.** bon9:8, best of 8 re-noised samples at the last flow step, selected by the
reach energy:
- success .41 vs base .34, 16 better / 9 worse (p .23);
- disp .017: 13× the k0 gradient, a third of the k9 gradient's .048;
- energy .1599 vs .1605: the selection barely lowers the energy it optimizes.

Reading:
- At k9 the 8 candidates still differ (O(9) > 0, and 25 discordant scenes against a rerun floor of ≈ 6 / 100), but
  hardly in the energy's direction.
- Selection can only choose among what the remaining flow produces. The gradient pushes along the energy.
- The ±.05 clause is borderline: +.07, n.s.
- 4796 s per condition, so the remaining bon0 / bon3 / bon6 finish ≈ 01:45.
- G10 (SR frequency) at item 55 / 100.

[23:20, 12-23] **G10 preliminary (86 / 100 images): the frequency explanation FAILS as predicted.** λ .15, dB over base.

| factor | all | h0 (0–9) | h10 (10–19) | h10 share | best 4-window | m4 (4–11) |
|---|---|---|---|---|---|---|
| sr16 | +7.02 | +5.50 | +2.73 | .39 | w8 +5.38 (w4 +5.09) | +6.00 |
| sr8 | +9.10 | +8.17 | +3.00 | .33 | w4 +7.65 | +8.64 |
| sr4 (G8) | +10.89 | +10.18 | +3.19 | .29 | w4 +9.38 | +11.30 |
| sr2 | +11.53 | +10.79 | +3.26 | .28 | w4 +9.97 | +12.38 |

- Both falsifiers are met:
  - sr2's late share (.28) is ≤ sr16's (.39);
  - sr2's best window (w4) starts earlier than sr16's (w8).
- The trend runs the opposite way to my prediction, though weakly.
- **What the data say instead:**
  - The late-half gain is nearly fixed (+2.7 to +3.3 dB) whatever the factor. Late steps make a factor-independent
    cleanup.
  - The factor changes what the early and middle steps can add: +5.5 dB (sr16) to +10.8 dB (sr2).
  - A coarser measurement constrains less, so there is less to gain, and the late share is larger.
  - At every factor the window is early-to-middle: m4 is within 1 dB of all-step, and above it for sr2 / sr4.
- **Displacement explains part of it.** At equal λ, the latent displacement is .64 for h0, .22 for h10 and 2.06 for
  w0.
  - ADM's flow amplifies early pushes; the push on the last steps passes through 1 : 1 (w16 d .15 = λ).
  - pi0.5 is the reverse: early pushes are absorbed, and k0 moves the action 30× less than k9.
  - So "propagation gain" ‖∂x_0 / ∂x_k‖ differs in direction between the two model families. It is a candidate common
    explanation: guide where the flow carries the push to the output, in the energy's direction.
  - The t2i w0 counterexample (d .45, no gain) shows that amplification alone is not enough. The push must survive in
    a reward-relevant direction.
- Final numbers after 100 / 100 (≈ 23:35).
- `q6_image_table.py` now handles windows-only runs.

[23:55, 12-23] **G10 final (100 / 100): FALSIFIED, as in the preliminary.**

| factor | all | h0 | h10 | late share | best 4-window | m4 |
|---|---|---|---|---|---|---|
| sr16 | +7.09 | +5.58 | +2.73 | .385 | w8 | +6.04 |
| sr8 | +9.26 | +8.28 | +3.01 | .325 | w4 | +8.71 |
| sr4 | +10.89 | +10.18 | +3.19 | .29 | w4 | +11.30 |
| sr2 | +11.77 | +11.05 | +3.28 | .28 | w4 | +12.58 |

- The paper keeps the robust part: measurement guidance needs only a middle window (m4 within 1 dB of all-step, above
  it at sr2 / sr4).
- It drops the frequency mechanism.
- G10 job done; slot freed.

**Launch G11 (G8's text-to-image window × strength on a second model family, SD3.5-M rectified flow).**
- Same DrawBench 100 prompts and base rows as exp32 cell I4.
- Windows v2 / w16 / v8 / v12 at λ .05 / .15 / .45; PickScore, aesthetic.
- **G11 prediction (replicating G8):**
  - (a) at .05 and .15, the best late window (size ≤ 8) beats all-step on the steered reward. SD3.5 all-step at .15 is
    PickScore +1.48 (earlier table);
  - (b) the best window size at .45 is ≥ the best size at .05 (the per-step cap);
  - (c) k19 alone at .45 is below the best window.
  - **Falsified if** at .15 all-step beats every late window by ≥ 10 % of its gain on PickScore, or the best size at
    .45 is < the best size at .05.
  - Side effect: report CLIP. SD3.5 all-step at .45 costs CLIP −3.07 on aesthetic.
- PENDING: the same window set as G8.

[00:25, 12-24] **G9 bon0:8: success .11, lifted .37** (base .34 / .90).
- disp .22: 13× bon9, 4.6× the k9 gradient.
- Selected-chunk energy .0477 vs base chunk .0502.
- Episode-level energy is 3× lower than in the bon9 episodes (.050 vs .160): the arm does reach the target point
  but then fails to lift.
- **This falsifies the "bon0 gains ≥ +.05" clause of G9, strongly: −.23.**
- Reading (to be tested):
  - At k0 the 8 fresh draws span different behaviours, and pi0.5's RoboCasa policy is stochastic in the executed
    chunk (disp .22).
  - The position-only reach energy picks, every chunk, the draw that moves most directly to the target point. That
    pulls the gripper onto the object in a non-grasping approach, so the arm reaches but does not lift.
  - Per-chunk tail selection also compounds into off-distribution states.
  - Gradient guidance with the same energy at k9 helps (.62), because it only nudges the end of a chunk already
    chosen by the policy (disp .048).
- **Bug control queued:** `bonr0:8` picks a uniformly random candidate from the same 8 fresh draws (new `pick` option
  in Selected).
  - Expected ≈ base, .34 ± .07.
  - If it also collapses, the k0 path of the selector is broken, not the selection.
  - It runs after bon3 / bon6, ≈ 03:00.
- P14 continuation e38-p14k2 = job 4840504 (afterany:4565750, kempner, 2 GPUs, 5 h).
  - P14 is at 259k / 260k env steps at 22 h; the continuation resumes from checkpoints to 300k and the final evals.
- The P11 continuation (4840525) was submitted and then cancelled, because the 6-job cap counts pending jobs.
  Resubmit it when e38-p11k ends at 03:01 (P11 at 361k / 375k of 600k).

[01:30, 12-24] **G9 bon3:8: success .17, lifted .52, disp .19** (selected-chunk energy .0577 vs base .0601).
- The ordering so far is bon9 .41 > bon3 .17 > bon0 .11, base .34.
- **G9's falsifier (bon9 ≥ bon0 + .05) is met: FALSIFIED, pending the random-pick control (bonr0:8).**
- I checked the sampler's k-path:
  - `steered_sample_actions`: x_init = w at k = 0; re-noise x = t w + (1 − t) â at step k.
  - Batching and repeat order in Selected are aligned per episode.
  - So the candidates are valid policy samples. The control will confirm it empirically.
- Reading if the control holds (≈ base):
  - With this position-only reach energy, selection hurts wherever the candidates differ a lot (k0 / k3: disp .19–.22
    vs .017 at k9). It picks, every chunk, the draw that lunges at the target point, and the arm reaches it without a
    grasping approach (lifted .37 / .52 vs .90).
  - The same energy as a k9 gradient helps (.62). Its push is small and lands on a behaviour the policy already chose.
- **Q5 conclusion forming:** on the same task and energy, the method family decides whether early intervention helps.
  - DSRL, which learns from the task reward, is best at k0.
  - Gradient guidance is best at k9.
  - Selection by a proxy energy is harmful early and near-neutral late.
  - The early-step harm is reward hacking of the proxy. It matches the draft's image finding (Best-of-N at t = 0
    maximizes the proxy).

[02:00, 12-24] **P15 final (toaster seed 1, 300k; e38-p15g COMPLETED 01:5x).** Stochastic / deterministic evals,
n = 50; pooled toaster base .48.

| run | 250k | 300k | gain |
|---|---|---|---|
| k0 | .92 | .88 / .86 | +.40 / +.38 |
| k6 | .60 | .60 / .70 | +.12 / +.22 |

- **k0 ≥ +.25 HOLDS.**
- **k6 ≤ +.10 MISSED** (+.12 stochastic).
- **The falsifier (k6 ≥ +.20) is met on the deterministic eval only** (+.22). Mixed: on seed 1, k6 keeps some
  leverage (seed 0: +.05).
- Robust across both seeds: k0 beats k6 by .18–.28 (seed 0: .40). The ordering of the toaster window replicates;
  the size of k6's residual gain does not.
- Steering jobs: gq6, q6sd35, p11k, p14k (ends 02:05) + p14k2 pending. 5 slots used.

[02:30, 12-24] **G11 complete (SD3.5-M, 100 DrawBench prompts): HOLDS on every clause, and more strongly than DiT.**
Cells give the reward gain over base, then the CLIP change.

PickScore:

| λ | v2 (18–19) | w16 (16–19) | v8 (12–19) | v12 (8–19) | all | k19 |
|---|---|---|---|---|---|---|
| .05 | +1.28 | **+1.33** / +.39 (d .05) | +1.21 | +1.08 | +.81 / +.26 (d .51) | +.88 |
| .15 | +1.75 | **+2.18** / +.46 (d .10) | +2.17 | +1.99 | +1.48 / +.09 (d .78) | +.88 |
| .45 | +1.46 | +2.36 | **+2.81** / +.02 (d .27) | +2.61 | +1.47 / −.24 (d 1.18) | +.08 |

Aesthetic:

| λ | best window | all |
|---|---|---|
| .05 | w16 +.98 / −.37 | +.61 / −.35 |
| .15 | v8 +1.50 / −1.15 | +1.22 / −1.44 |
| .45 | v12 +1.83 / −2.23 | +1.28 / −3.07 |

- **(a) HOLDS:** the best late window (size ≤ 8) beats all-step at .05 and .15 on both rewards, by ×1.2–1.6.
- **(b) HOLDS:** the best size grows with strength: PickScore 4 → 4 → 8, aesthetic 4 → 8 → 12.
- **(c) HOLDS:** k19 alone at .45 gives +.08 against the best window's +2.81.
- **Stronger than DiT:**
  - On SD3.5, all-step guidance saturates: PickScore +1.48 at .15 and +1.47 at .45.
  - The late window keeps rising and almost doubles all-step at .45, with 4.4× less latent displacement.
- **The side effect reverses relative to DiT:** on SD3.5, late windows cost less prompt fidelity than all-step
  (aesthetic CLIP −1.15 vs −1.44 at .15, −2.23 vs −3.07 at .45). So DiT's fidelity cost is model-specific, not a
  property of late windows.
- **Rule for the paper (two families, two rewards):** for reward guidance, guide only the last steps, and widen the
  window with strength so that no step gets more than ≈ .05–.06 √D.
- G11 job done.
- P11 continuation e38-p11k2 = job 4859255 (afterany:4573009, 18 h).
- Steering = p11k, p11k2 (pending), p14k2, gq6. 4 of 6.

**Launch G12: does the inverse-problem window replicate on a second model?**
- Setup: G8's ADM windows (h0 / h10 / m4) on DiT-XL/2 latent inverse, the exp32 dit_inverse run's 100 images, sr4 and
  deblur, λ .15.
- Existing DiT numbers (λ .15):
  - all +4.70 dB, w4 +3.61, w12 / w16 below +2;
  - k19 alone +1.88 (DiT k19 is relatively strong).
- **G12 prediction:**
  - m4 ≥ 90 % of all-step's gain on both tasks;
  - the h10 share is < .5.
  - **Falsified if** m4 < 75 % of all-step, or h10 ≥ h0.
- PENDING: λ .15 only.

[03:00, 12-24] **G9: 4 of 4 selection conditions done** (toaster, scenes 50..149, paired with G5).

| condition | success | lifted | disp | better / worse | p | chunks |
|---|---|---|---|---|---|---|
| base | .34 | .90 | 0 | — | — | 66.9 |
| bon0:8 | .11 | .37 | .223 | 6 / 29 | .0001 | 104 |
| bon3:8 | .17 | .52 | .186 | 5 / 22 | .002 | 97 |
| bon6:8 | .41 | .87 | .074 | 14 / 7 | .19 | 66.7 |
| bon9:8 | .41 | .91 | .017 | 16 / 9 | .23 | 64.1 |
| (gradient k9:2560) | .62 | .92 | .048 | 30 / 2 | <.001 | 45.9 |

- **G9 FALSIFIED, pending the bonr0 control.** The pattern is the reverse of the prediction: selection is
  significantly harmful at k0 / k3 and neutral-to-slightly-positive at k6 / k9.
- The harm tracks candidate diversity (disp .22 / .19 vs .07 / .02).
- The failing episodes run to the time limit (≈ 100 chunks vs 67) without lifting.
- bonr0 (random pick) is running now, ≈ 04:20.

**G12 (DiT latent inverse, λ .15, 100 images):**

| task | all | h0 | h10 | m4 |
|---|---|---|---|---|
| sr4 | +4.70 | +4.53 | +2.17 | +4.21 |
| deblur | +4.70 | +4.50 | +2.15 | +4.21 |

- m4 is 89.5 % of all-step, so the ≥ 90 % clause MISSES narrowly. It is not falsified (≥ 75 %).
- The h10 share (.46) < .5 HOLDS.
- The early half carries the gain on DiT too: h0 is 96 % of all.
- Two families agree that measurement guidance needs the early-to-middle steps, not the late ones and not every
  step:
  - ADM: m4 ≥ all, h10 29 %;
  - DiT: h0 96 %, m4 90 %, h10 46 %.
- DiT's late half recovers more than ADM's (46 % vs 29 %). DiT's single-step k19 is also strong (+1.88 vs ADM +2.10 at
  similar d), so the inverse window is wider on DiT.
- Steering jobs: gq6, p14k2, p11k (ends 03:01) → p11k2. G12 done.

[03:25, 12-24] **Conditioning factor, inverse problems (existing data):** class-conditional ADM (adm) vs unconditional
(admu), sr4 at λ .15.

| windows | adm | admu |
|---|---|---|
| w0 | −2.17 | −2.87 |
| w4 | +9.38 | +9.36 |
| w8 | +7.77 | +7.70 |
| w12 | +3.19 | +3.18 |
| w16 | +2.17 | +2.17 |
| all | +10.89 | +10.27 |

- The class condition does not move the measurement-guidance window at all (identical to ±.07 dB on w4–w16).

**But for reward guidance the existing data differ.** On unconditional ADM, all-step beats the late 4-step window:
- PickScore +4.68 vs +2.66;
- aesthetic +3.40 vs +2.37.

This is the reverse of DiT and SD3.5 (both conditional). Model family (pixel vs latent) and conditioning are
confounded there.

**Launch G13: reward windows on class-conditional ADM vs unconditional ADM.**
- Same pixel model family, same 100 classes, PickScore and aesthetic.
- v2 / w16 / v8 / v12 / all at λ .05 / .15 / .45; w0–w12 at .15.
- adm → new run `runs/adm_t2i`; admu → appended to `runs/admu_t2i`.
- **G13 prediction (conditioning, not pixel space, decides whether late steps suffice):**
  - (a) on conditional ADM, the best late window (size ≤ 8) ≥ all-step on PickScore at .15;
  - (b) on unconditional ADM, all-step beats every late window of size ≤ 12 at .15 by ≥ 10 %.
  - Mechanism: without a condition the reward must also choose the content, which is decided early. With one, only
    detail and style remain.
  - **Falsified if** on conditional ADM all-step beats the best late window by ≥ 10 % (then pixel-space ADM, not the
    unconditional prior, is what needs the early steps).
- PENDING: same windows and strengths as G8 / G11.

[04:30, 12-24] **bonr0:8 control (random pick among the same 8 fresh draws): .36, lifted .91, 12 / 10 vs base (p
.83), disp .158, chunks 65.5. PASSES:** equal to base.
- The k0 collapse (.11) comes from the energy-based choice, not from the selector code or from replacing the policy's
  x_T.
- Executing a fresh sample per chunk moves the chunk by .16 (the policy's natural stochasticity) with no effect on
  success. The energy-selected sample moves .22 and collapses success.

**G9 final verdict: FALSIFIED** (written prediction: selection best early). Q5 same-task triad (toaster, the same reach
energy for selection and guidance, same 100 scenes):

| step | DSRL (task reward, 300k) | selection, best of 8 (proxy energy) | gradient guidance (proxy energy, λ 2560) |
|---|---|---|---|
| k0 | **best** (+.45 / +.40, two seeds) | **−.23** (p < .001) | ±0 (no leverage) |
| k3 | — | −.17 (p .002) | +.19 |
| k6 | +.05 / +.12–.22 | +.07 (n.s.) | +.23 |
| k9 | — | +.07 (n.s.) | **+.28 / +.31** (best, = all-step) |

- **Reading for the paper:**
  - Where the noise still has authority (k0–k3), what is steered there decides the outcome. A learned task reward
    (DSRL) exploits it best. A proxy energy, used for selection, exploits it to the task's detriment (reward hacking:
    the reach proxy is satisfied without grasping).
  - Late, the noise has little authority. Selection is harmless and weak there; the gradient acts on x_t directly and
    keeps leverage.
  - The step that is best depends on the method family and on how well the objective is aligned. This is the robot
    counterpart of the draft's image result (Best-of-N at t = 0 maximizes a hackable warmth reward).
- gq6 finished ("queue empty"). Steering = q6adm, q6admu, p11k2, p14k2. 4 of 6.

[04:50, 12-24] **A4 reconciliation analysis: on RoboCasa, the displacement explains the guidance timing.**
- Over all 14 gradient conditions on the toaster (scenes 50..149; single steps, windows, all-step, three doses),
  success is a quadratic in the executed-action displacement alone:
  success = .33 + 9.71 d − 83.9 d², **R² = .93**, peak at d ≈ .058.
- Residuals are ≤ .05, within the paired noise:
  - k3 −.05 and k6 −.04 (mid steps slightly below the curve);
  - k9 / k7-9 / all +.02.
- So the step matters mainly through how much displacement a given λ buys there (leverage: k0 .0013, k3 .037, k6
  .056, k9 .048 at λ 2560).
- This reconciles A4:
  - The draft's LIBERO OmniGuide protocol calibrates λ_t per step to equal displacement (app:omniguide). That removes
    the leverage differences, so the inverted U at t = 7 reflects only manifold effects at a fixed push.
  - Our RoboCasa runs hold total λ fixed, so k9 wins through leverage.
  - Both say: at equal displacement, intermediate-late steps are about equivalent; at equal strength, take the
    high-leverage late steps.

**Launch G14 (direct test at matched displacement).**
- k3:3400 and k6:2200 (λ scaled to the k9:2560 displacement .048).
- k0:100000 (scaled ×39 by leverage). The gradient is L2-clipped at α = 1 per sample, and |g| at k0 is ≪ 1, so the
  push scales with λ.
- **G14 prediction:**
  - k3:3400 and k6:2200 reach disp .040–.060 and success within ±.07 of the fit (≈ .60), i.e. ≥ .53. Matched
    displacement removes the timing effect among k3–k9.
  - k0:100000: if its disp reaches ≥ .03, success stays ≤ base + .07. At k0 the backprop gradient is degenerate (pi0.5
    ignores x_T), so its direction carries no task information, unlike late steps.
  - **Falsified if** k3 or k6 at matched disp is ≤ .50 (mid steps intrinsically worse), or k0 at disp ≥ .03 reaches
    ≥ .55.
- PENDING: λ scalings from the measured per-step leverage.

[05:30, 12-24] **G14, first 2 of 3 (matched displacement).**
- k3:3400 → disp .045, success .56.
- k6:2200 → disp .050, success .56.
- Fit at those displacements ≈ .60–.61, so the residuals are −.04 / −.05.
- **The "≥ .53, within ±.07 of the fit" clause HOLDS. Not falsified** (> .50).
- Paired against late conditions on the same scenes:

| comparison | success | better / worse | p |
|---|---|---|---|
| k3:3400 vs k9:2560 | .56 vs .62 | 8 / 14 | .29 |
| k6:2200 vs k9:2560 | .56 vs .62 | 6 / 12 | .24 |
| k3:3400 vs k7-9 | .56 vs .63 | 10 / 17 | .25 |

- Matching displacement cuts the mid-vs-late gap from .09 (k3:2560 vs k9, p .05 at n = 150) to .06 (n.s.).
- All 4 mid-step conditions sit .04–.05 below the curve, so a small late-step advantage may remain at equal
  displacement, under the noise at n = 100.
- Reading: leverage (displacement per λ) explains most of the gradient-guidance timing on RoboCasa, and a ≈ .05
  residual favours late steps. On LIBERO, the residual is the draft's t = 7 > t = 9 manifold effect, at
  displacement-matched λ.
- k0:100000 is running.

**P14 final (adaptive k, 300k, seed 0; e38-p14k2 COMPLETED).**

| task | success (stoch / det) | mean | det k_hist: k ≤ 4 | k ≥ 7 |
|---|---|---|---|---|
| toaster | .84 / .74 | .79 | 33 % | 38 % |
| mixer | .92 / .90 | .91 | 77 % | 11 % |

- **(a) HOLDS on the mixer, FALSIFIED on the toaster** (< 40 % on k ≤ 4). The toaster's falsifier clause is met.
- **(b) HOLDS on both:**
  - toaster .79 ≥ .77, vs fixed k0 .93 (seed 0) / .87 (seed 1);
  - mixer .91 ≥ .83, vs fixed k0 .92.
- Reading: adaptive DSRL reaches fixed-k0 performance (mixer) or near it (toaster −.08 to −.14) without being told
  the window.
  - On the toaster it spends 38 % of decisions on k ≥ 7, where the noise has no authority (O(k ≥ 7) < .1). There a
    choice amounts to "execute the base chunk".
  - The adaptive agent uses late k as an abstain option, not as a steering step. The timing window shows in where
    it steers (k ≤ 4 on both tasks: 33 % / 77 %), and k5–6 are rarely used on the mixer.
  - Not a clean confirmation of (a). Report the histogram and the "off switch" reading.
- Steering: gq7, q6adm, p11k2 (3 of 6). q6admu done.

[06:00, 12-24] **G14 complete. k0:100000 → disp .0298, success .54, 26 / 6 vs base (p .0005).**
- This equals k9:1280 at disp .031 (.56) and all:128 at disp .027 (.54).
- Fit at .030 = .55, residual −.01.
- **The k0 clause ("≤ base + .07") FAILS clearly** (+.20).
- The falsifier (disp ≥ .03 and ≥ .55) is missed by .0002 and .01. In substance it is falsified: **k0 sits on the
  same displacement curve as k9.**
- My claim that the k0 gradient is degenerate (carries no task direction) is wrong. It is ≈ 37× smaller per λ, but its
  direction is as useful as k9's.

**Corrected reading, now covering k0 to k9 (15 conditions):**
- For gradient guidance on pi0.5 RoboCasa, success is set by the displacement of the executed action. Which step
  delivers it adds at most ≈ .05 (mid steps, n.s.).
- "Timing" for the gradient family is leverage: the displacement a unit λ buys at step k
  (k0 .0013 / 2560 → k6 .056 / 2560 → k9 .048 / 2560).
- So the practical rule is: put guidance where leverage is high (late), or calibrate λ per step. At a fixed total
  strength the late steps win; at a matched push the steps are equivalent.
- This contrasts with DSRL and selection, whose authority genuinely vanishes late. The noise at k ≥ 7 no longer
  changes the outcome, whatever the strength, because those methods can only re-draw noise.
- The paper snippet sentence "with backpropagation the gradient itself vanishes at k = 0" is corrected to "is ≈ 40×
  smaller per unit strength".
- gq7 done. Steering: q6adm, p11k2 (2 of 6).

**Check on the other tasks before generalizing (existing data, n = 50, scenes 0..49).**
- CoffeeSetupMug (the reach energy is misaligned; it hurts):
  - k9:2560 disp .032 → .08 (1 / 11, p .006);
  - k5:2560 disp .028 → .28 (5 / 5);
  - all disp .027 → .20.
  - At near-equal displacement, the late step hurts and k5 does not. **Here displacement does NOT explain the
    timing.**
- Stove place energy: k5 disp .145 → .46 vs k9 disp .149 → .56. Also not displacement-only.
- So the toaster's "displacement explains it" may hold only where the energy is aligned with the task.

**Launch G15:** coffee k0:61000 (λ scaled ×24 to the k9 displacement ≈ .031) and k5:2800 (disp ≈ .031), scenes 0..49,
paired with the existing coffee rows.
- **G15 prediction:** on a misaligned energy the harm is late-specific. k0:61000 and k5:2800 stay ≥ .20 (base .28),
  against k9's .08 at the same displacement.
- Mechanism: a push made before the remaining flow steps is partly pulled back to an on-manifold action. On the
  toaster that costs nothing, because the aligned push survives; on coffee it filters out the harmful part.
- **Falsified if** k0:61000 or k5:2800 is ≤ .14 at disp ≥ .025 (harm follows displacement whatever the step).
- PENDING: λ from the measured per-step leverage; n = 50 (the existing coffee rows).

[06:35, 12-24] **G15 k0:61000 (coffee): disp .016 (half the target; coffee's k0 leverage is lower than the toaster's),
success .26** (base .28).
- Below the clause's disp ≥ .025, so not decisive.
- Appended k0:120000 to the G15 queue (expected disp ≈ .032).
- k5:2800 is running.

[07:05, 12-24] **G15 complete (coffee, n = 50, scenes 0..49): HOLDS.** At matched displacement the harm is
late-specific.

| condition | disp | success | vs k9:2560 (better / worse, p) | vs base |
|---|---|---|---|---|
| base | 0 | .28 | — | — |
| k9:2560 | .032 | .08 | — | 1 / 11, p .006 |
| k0:120000 | .026 | .24 | 9 / 1, p .02 | 6 / 8 |
| k0:61000 | .016 | .26 | 10 / 1, p .01 | — |
| k5:2800 | .031 | .20 | 7 / 1, p .07 | 3 / 7, n.s. |
| k5:2560 | .028 | .28 | 10 / 0, p .002 | — |
| all:256 | .027 | .20 | 7 / 1, p .07 | — |

- The prediction (k0 / k5 ≥ .20 at matched displacement) HOLDS. The falsifier (≤ .14) is not met.

**Combined reading (toaster G14 + coffee G15):**
- **Aligned energy (toaster):** at matched displacement, every step from k0 to k9 gives the same gain. Timing is
  leverage only.
- **Misaligned energy (coffee):** at matched displacement, early pushes (k0, k5) are harmless and only the last step
  harms (.08 vs .24).
- So the remaining flow steps act as a filter. A push made early is carried through when it agrees with the policy
  (the toaster's reach) and absorbed when it conflicts with the policy's grasp (the coffee mug's centre).
- A push at the last step is executed as is. Late guidance has the most leverage and the least protection.
- **Paper rule:** for a trusted energy, guide late (cheapest per unit effect); for an untrusted or proxy energy, guide
  early with more strength, or not at all. The flow vetoes the off-policy part.
- This also explains the draft's LIBERO drop at t = 9 (no flow left to reconcile the push), matching the draft's
  manifold explanation.
- gq8 done. Steering: q6adm (second pass), p11k2.

**Counterexample already in the data:** stove place energy (misaligned; scenes 0..49):
- k5:2560 disp .145 → .46;
- k9:2560 disp .149 → .56;
- base .78.
- So a mid step is as harmful as the last one there. The flow's filtering would have to act only from very early
  steps, or be task-dependent.

**Launch G16: stove place k0:75000** (λ ×29 by k0 leverage .0052 / 2560 → disp ≈ .15), paired with the existing rows.
- **G16 prediction:** k0 at matched displacement is harmless: ≥ .70 (base .78) against k5 .46 / k9 .56. The filter
  acts at the first flow steps, where all the remaining flow is still ahead.
- **Falsified if** k0:75000 at disp ≥ .10 is ≤ .60 (the harm follows displacement once it is large, and the coffee
  result is specific to that task or its small displacement).
- If disp < .10, the test is undecided and a higher λ is queued.

[07:35, 12-24] **G16 (stove place, k0:75000): disp .111, success .74. HOLDS** (≥ .70).

| comparison | success | better / worse | p |
|---|---|---|---|
| k0:75000 vs base | .74 vs .78 | 2 / 4 | n.s. |
| k0:75000 vs k9:2560 (disp .149) | .74 vs .56 | 13 / 4 | .049 |
| k0:75000 vs k5:2560 (disp .145) | .74 vs .46 | 16 / 2 | .001 |
| k0:75000 vs all:256 | .74 vs .56 | 12 / 3 | .035 |

- On the second misaligned-energy task, a large push at the first flow step is harmless, while the same-size push at
  k5 or k9 hurts.
- Displacement here is .11 vs .145, so not perfectly matched. Even so, the k5 / k9 harm at .145 is −.22 to −.32, and
  k0 at .11 gives −.04.
- **The filter acts from the first steps.** By k5 it is gone on the stove; on coffee, k5 is still protected.
- Updated rule: under a misaligned energy only k0 (and on coffee k5) is safe. The protection shrinks as the remaining
  flow shortens, at a task-dependent rate.

**G13 complete (ADM 256 px pixel model, 100 classes; conditional `adm` vs unconditional `admu`).** Reward gain,
best late windows vs all-step:

PickScore:

| model | λ | v8 (12–19) | v12 (8–19) | w16 | all |
|---|---|---|---|---|---|
| adm | .05 | +3.90 | +3.95 | — | +3.69 |
| adm | .15 | +4.67 | +5.17 | +3.42 | +4.85 |
| adm | .45 | +4.66 | +5.37 | — | +4.73 |
| admu | .05 | +3.16 | +3.35 | — | +3.86 |
| admu | .15 | +4.01 | +4.43 | +2.66 | +4.68 |
| admu | .45 | +4.07 | +4.43 | — | +4.11 |

Aesthetic at .15: adm v12 +3.39 vs all +3.41; admu v12 +3.51 vs all +3.40.

- **(a) conditional: the best late window of size ≤ 8 ≥ all-step at .15: MISSED narrowly** (v8 4.67 vs 4.85, −4 %).
  Size 12 beats all-step at every λ. The falsifier (all-step ≥ 10 % better) is not met.
- **(b) unconditional: all-step beats every late window of size ≤ 12 by ≥ 10 % at .15: FALSIFIED.** v12 is within
  5.6 % on PickScore, above all-step on aesthetic, and above it at .45.
- **Reading:**
  - The 21:00 claim ("unconditional ADM needs every step") came from looking only at 4-step windows, and it is wrong.
  - Pixel-space ADM needs a wider late window (the last 12 of 20 steps) than the latent models (last 4–8, DiT /
    SD3.5), with or without the class condition.
  - Conditioning shifts the balance a little: v12 / all = 1.07 conditional vs .87–.95 unconditional at .05 / .15.
  - So the factor that sets the window size is the model or space (pixel vs latent), more than the conditioning.
- **Side effect:** late windows cost less CLIP than all-step on both ADM variants (aesthetic .15: adm −3.8 vs −6.0).
- Steering: p11k2 only. G13 / G16 done.

**Launch G17: replicate the filter result on new scenes 50..99** (new out dirs `_s50`), to reach n = 100 per task.
- Coffee: base, k9:2560, k0:120000, k5:2800.
- Stove place: base, k9:2560, k0:75000, k5:2560.
- **G17 prediction:**
  - on the new scenes alone, k0 ≥ k9 + .08 on both tasks;
  - pooled over n = 100, k0 vs k9 has p < .01 on each task;
  - k0 stays within .08 of base.
- **Falsified if** on the new scenes k0 ≤ k9 on either task.

[08:40, 12-24] **G17 interim, new scenes 50..99.**

| task | base | k9:2560 | k0 (high λ) | k0 − k9 |
|---|---|---|---|---|
| coffee | .38 | .16 (disp .034) | k0:120000 .24 (disp .025) | +.08 |
| stove place | .72 | .58 (disp .147) | k0:75000 .62 (disp .114) | +.04 |

- Coffee meets k0 ≥ k9 + .08, but k0 is .14 below base, outside "within .08".
- Stove misses the +.08 margin. It is not falsified (k0 > k9 on both tasks).
- The replication is weaker than the first half. Pooled paired stats after k5.
- e38-gq11 hit a NODE_FAIL (holygpu8a19401) at 08:24. Slurm requeued it and it resumed from its CSV (only k5 left).

[09:05, 12-24] **G17 complete. Pooled n = 100 (scenes 0..99), paired.**

| task | condition | success | vs base | vs k9 |
|---|---|---|---|---|
| coffee | base | .33 | — | — |
| coffee | k9:2560 (d .033) | .12 | 3 / 24, p < .0001 | — |
| coffee | k5:2800 (d .031) | .25 | 9 / 17, p .17 | 17 / 4, p .007 |
| coffee | k0:120000 (d .025) | .24 | 8 / 17, p .11 | 16 / 4, p .012 |
| stove place | base | .75 | — | — |
| stove place | k9:2560 (d .148) | .57 | 10 / 28, p .005 | — |
| stove place | k5:2560 (d .155) | .47 | 10 / 38, p .0001 | 6 / 16, p .05 |
| stove place | k0:75000 (d .113) | .68 | 7 / 14, p .19 | 25 / 14, p .11 |

k0 vs k5 on the stove: 30 / 9, p .001.

Verdict on G17:
- **Not falsified:** k0 > k9 on both new halves.
- **Pooled p < .01: MISSED** (coffee .012, stove .11).
- **k0 within .08 of base:** coffee −.09 (just outside), stove −.07 (holds).

Corrected claim (replaces "early pushes are harmless"):
- Under a misaligned energy, an early push of similar size does less than half the damage of a late one:
  - coffee: −.09 at k0 vs −.21 at k9;
  - stove: −.07 at k0 vs −.18 at k9 and −.28 at k5.
- The protection is strongest at k0. It is not monotone in k: on the stove, k5 is worse than k9.
- The paper text uses the pooled n = 100 numbers and the word "less harmful", not "harmless".

[09:40, 12-24] **Robotics status against the plan's questions (PAPER-UPGRADE-PLAN §6):**

| Q | Status |
|---|---|
| Q1 | Done (U1: Spearman .80; no single O*). |
| Q2 | Done (the checkpoint moves the window ~4 steps; within-suite task spread ~1.4 steps). |
| Q3 | P11 running (k5 / k8 to 600k, ~10 h). |
| Q4 | Done (P14 final). |
| Q5 | Done (G9 + G14–G17, same-task triad). |
| Q6 robots | Covered by the RoboCasa window / dose sweeps (G4–G7, G14): one late step ≈ all-step at a tenth of the gradient evaluations, and timing = leverage under an aligned energy. |
| Q7 | Done (M1). |
| Q8 | Report as is. |
| Q6 images | Done (G8, G10–G13). |

- Proteins and motion belong to Matthias (plan §1); DNA has no setup here. So the next own work is paper text, not
  new modalities.
- No new launches. Steering: p11k2 only.

[10:25, 12-24] **P11 interim** (CoffeeSetupMug DSRL, stochastic evals, n = 50; base ≈ .28):

| run | 400k | 450k |
|---|---|---|
| k5 | .40 | .28 |
| k8 | .12 | .20 |

- k5 fluctuates around base +.0 to +.12, and k8 sits at or below base.
- Train steps: k5 473k, k8 493k of 600k. Finals ≈ 17:00.

[11:25, 12-24] **P11 interim + timing fix.**
- New eval: k8 at 502k = .22 (stochastic, n = 50). k5 at 485k (next eval at 500k). k8 stays near base (.28).
- Measured rate is now ~12.5k env steps/h (was ~17k when p11k2 was sized). k5 needs ~115k + 2 evals ≈ 9.7 h; p11k2 has ~9.6 h left (ends ~21:00). k8 (~98k left) fits.
- Submitted e38-p11k3 = job 4935628 (kempner, 2 GPU, 4 h, afterany:4859255, same RUNS/EXTRA/SUFFIX): resumes from the 10k-step checkpoints; a finished run exits at once. Corrected finals ETA: k8 ≈ 20:00, k5 ≈ 21:00-22:00.
- Steering: p11k2 + p11k3 (pending). 2 of 6.

[11:40, 12-24] **Paper text: image_window.tex restructured** (merge-ready): summary table tab:image_window (best window as % of every-step gain: DiT reward last-4 132 %, SD3.5 last-4 147 % / last-8 191 % at λ .45, ADM last-12 107 % cond / 95 % uncond; inverse middle-8 104 % ADM / 89.5 % DiT; ADM late half 28-39 %), then three short paragraphs (rewards, inverse, side effects + prescription).
- Dimensionality claim DROPPED: D = 4096 (DiT) < 65536 (SD3.5 at 512 px) < 196608 (ADM) has the same order as the window widths, so D and latent-vs-pixel are confounded with three models. Recorded as a source comment.
- "No objective needs the first steps" softened to "is best served by the first steps alone" (DiT inverse first half = 96 %).

[12:40, 12-24] **Paper text: vla_window.tex gradient part split and corrected.**
- One 40-line paragraph → "Opposite timing" (leverage + toaster results), a leverage/dose paragraph, "Misaligned energies", "Selection".
- Removed the duplicate coffee claim with old numbers (.28 → .08 at k9, 50 scenes); kept only the pooled n = 100 numbers (.33 → .12).
- "gradient at k0 ~40× smaller" replaced by the measured toaster leverage at λ 2560: 0.0013 vs 0.048 (37×).
- Selection paragraph now states its own scene set (toaster 50..149, unsteered .34) vs .39 on the 150-scene set.
- A4 pending comment replaced by the reconciliation note. P11 (600k) marked pending in the header.
- P11 at 12:24: k5 497k, k8 514k; no new evals since 11:25. p11k3 pending on dependency.

[13:25, 12-24] **P11 interim + CORRECTION of the base used at 10:25 / 11:25.**
- The 10:25 and 11:25 entries compared P11 with "base ≈ .28". That is the unguided coffee rate of the guidance runs (other protocol). The P11 prediction's reference is the pooled DSRL base **.213** (this run's own step-0 base eval: .20). Corrected reading below.
- k5 stochastic curve (n = 50 each): 50k .26, 100k .32, 150k .14, 200k .12, 250k .18, 300k .22, 350k .30, 400k .40, 450k .28, 500k .22. Mean of the last five (300-500k) = .284 → +.07 over .213.
- k8: 350k .30, 400k .12, 450k .20, 500k .22 → at base.
- Against P11's falsifier (k5 final mean ≤ .28 ⇒ limited in level): the interim sits on the boundary; the finals decide. k8 matches (b) so far.
- Steps at 13:24: k5 509k, k8 526k. p11k3 pending (dependency).

[13:40, 12-24] **A6 fixed in the draft** (report/paper/icml2027_draft_2026-12-16.tex, App. "Qualitative Results from SD3.5-Medium"; the file is untracked, so the old text is recorded here): "bounded noise optimization / DSRL (bottom)" → "bounded per-sample optimization of the injected noise (bottom)". Per the 2026-12-16 rule, per-sample noise optimization is never called DSRL.
- PENDING for the user (not edited): §6.1 says the SD3.5 strips (fig:image_strip) show "gradient guidance and DSRL" at t = 0. The strip's bottom row is the noise optimization (exp30), not the GRPO-trained residual CNN. That sentence should name the method shown. The CNN itself is a learned noise policy trained with RL, so calling it DSRL is consistent.

[14:50, 12-24] **Paper figure: DSRL gain vs k with authority O(k)** (fig:dsrl_window_robocasa; replaces the TODO in vla_window.tex).
- Script scripts/exp38/fig_dsrl_window.py (run as an overlap step in p11k2) → report/paper/Figures/michael_figures/23_dsrl_window_robocasa.{pdf,png}.
- Three panels (coffee, toaster, mixer). Gain / gain(k0) from the vetted 300k numbers; O(k) recomputed from authority_<task>/authority.csv (lowfreq z): coffee 1.00 1.07 .84 .66 .42 .33 .19 .10 .04 .01; toaster 1.00 1.24 1.03 .78 .58 .44 .29 .16 .07 .01; mixer 1.00 1.07 .88 .64 .39 .24 .14 .07 .03 .01 (match the notes).
- Visible pattern: on coffee and toaster the gain is gone where O ≈ .3 (k5, k6); the mixer keeps 71 % of its gain at O .39 (k4). The text claims nothing beyond "gain shrinks with k".
- PENDING (user): the caption says 100 episodes per point (stoch + det finals, n = 50 each); confirm that is how the 300k gains were pooled for all three tasks.
- P11 at 14:24: no new evals (k5 521k, k8 539k).
- Resolved (14:55): n = 100 per point is right (stoch + det finals, n = 50 each; tables at 08:25 12-22 and later). Coffee gains use the pooled base .213 (n = 300): .48/.38/.22/.21 − .213 = +.27/+.17/+.01/.00. No pending item.

[15:25, 12-24] P11: k8 550k stoch = .14 (base .213); k5 at 533k (next eval 550k ≈ 17:00). p11k3 pending.

[15:55, 12-24] **Paper: U1 result added to the text and figure.**
- fig_dsrl_window.py now reads results/exp38/u1_points.csv: panels 1-3 gained the P12 points (toaster k5 .31, mixer k5 .45); panel 4 = pooled scatter of the 21 U1 points (marker shape = setting; gray so it does not clash with blue = O / orange = gain), Spearman computed in the script = 0.800 (matches U1).
- vla_window.tex, after the authority paragraph: authority orders learnability (rank correlation .80 over 21 points, 2 models × 2 benchmarks × 7 tasks); the cut point is model-specific (SmolVLA keeps 72-90 % at O .26-.30, pi0.5 keeps 4-45 % at O .24-.33); prescription = measure the model's own O curve, no universal threshold.
- Self-caught overclaim before writing it in: "pi0.5 keeps at most 11 % at O ≈ .3" was false (mixer k5: O .24, ratio .45). Caption fixed too (SmolVLA ran only on LIBERO-Plus).

[16:50, 12-24] **Paper: new appendix snippet report/paper/snippets/vla_setups.tex** (plan deliverable 2: VLA setups + the TD-clip instability report the 12-18 rule requires).
- DSRL-at-k description, SAC settings (from train_adsrl_gr00t.py defaults / exp35 design), eval protocol, a settings table (GR00T / pi0.5 RoboCasa / pi0.5 LIBERO-Plus / SmolVLA LIBERO-Plus: K, chunk (executed), noise bound, TD clip, budget, tasks with gain, seeds), models and tasks, and the divergence paragraph (6 / 8 unclipped GR00T runs diverged, onsets 115k-275k; clip keeps Q ≤ 0 in 8 / 8 and wins 12 / 12 post-onset comparisons).
- Checked against the notes: LIBERO-Plus recipe b 2.5 / qf 10 / 400k / no clip (exp36 P3, SmolVLA setup); RoboCasa b1 + q_bound 1, 300k; GR00T 4 learning tasks (TurnOffStove did not learn); checkpoints = RoboCasa365 foundation-model checkpoints (exp33); cite key wagenmaker2025dsrl (from the draft).
- P11 at 16:26: no new evals (k5 545k, k8 563k).

### 2026-12-24 17:27 — P11 tick
- k5 553k stoch .24 (curve 300k–550k: .22 .30 .40 .28 .22 .24; mean .277, +.06 over pooled base .213). k8 at 575k (last eval 551k .14). Finals due: k8 ~19:30, k5 ~21:00+ (likely in p11k3 = 4935628).
- Reading so far: k5 sits between base and P11(a)'s .35; falsification line (final stoch+det mean ≤ .28) is close. No action.

### 2026-12-24 17:45 — A8: tau_noise per VLA (paper snippet)
- scripts/exp38/tau_noise_vla.py (stdlib) on u1_points.csv: first linear crossing of half the k=0 gain, tau = k/10.
  pi0.5 RoboCasa median .46 (coffee .34, toaster .46, mixer .48); pi0.5 LIBERO-Plus .82 (.79/.85);
  SmolVLA LIBERO-Plus .74 (.68/.80); GR00T > .75 (no decline through k3 of K=4). tau_grad pi0.5 RoboCasa = .9 (G5/G6).
- report/paper/snippets/variance_summary_robot.tex: proposed rows for Fig. variance_summary (c) (old pi0 row kept and
  labelled), caption and one text sentence: robot tau_noise is not a modality constant (.46 to >.75; same
  architecture + schedule .46 vs .82 across benchmarks, with checkpoint / executed horizon / recipe as confounds).
- Caveat: coffee tau depends on P11 (k5 at 600k). Update the row after the P11 verdict.
- PENDING (user): whether to keep the old pi0 "transport DSRL" robot row next to the new rows or drop it.

### 2026-12-24 18:50 — tick + A5 (image DSRL re-noise control, paper snippet)
- P11: no new evals (k5 569k, k8 592k). Finals: k8 ~19:30, k5 in p11k3.
- A5: the re-noise-only control already exists in exp30 prod_dual (method `renoise`, n = 64, same samples as fair DSRL;
  base rows match). Recomputed (stdlib): warmth .24–.26 and class 63.5–68.4 % at every t. So DSRL's class loss at
  t ≤ 4 is caused by the learned noise, and its t12 gain is real (.66 vs .24, class 55.7 vs 65.6 %).
- report/paper/snippets/images_dsrl_control.tex: control sentence + exp37 limitation (amortized PickScore actor never
  beats re-noising on 100 held-out classes, except grad lr3e-5 at t16 +.08 / 6 se; per-sample bon-8 +1.14 at t0,
  nopt +2.39 at t16). No new runs needed for A5.
- Wording note: exp30b's actor is class-conditioned on exp30's 8 source classes and evaluated on new seeds (not new classes).

### 2026-12-24 19:28 — P11 tick
- k8 600k final stoch .18 (n = 50); det eval running. k8 curve 350k–600k: .30 .12 .20 .22 .14 .18 (mean .193 ≈ base .213). P11(b) (k8 ≤ .28) holds on stoch.
- k5 at 581k; its 600k finals likely land after p11k2's 18 h limit (21:01) → in p11k3 (resume from the latest 10k checkpoint).

### 2026-12-24 20:00 — P11(b) verdict: k8 final
- CoffeeSetupMug k8, 600k: stoch .18, det .20 (n = 50 each), mean .19 vs pooled base .213. **P11(b) holds** (≤ .28):
  doubling the budget does not open k8 (O(8) = .04). Curve 350k–600k mean .19.
- k5 at 590k; its finals land in p11k3 (4935628). Tried to shrink p11k3 to 1 GPU (k8 is done): scontrol update rejected
  by the submit plugin; left as is (~2 h of one idle GPU).

### 2026-12-24 21:00 — P11 k5 first final
- k5 602k stoch .26 (n = 50). Its det eval started ~20:56 and will be cut by p11k2's 18 h limit (21:01).
  On resume (p11k3) the run restarts from its last 10k checkpoint (< 600k), trains one chunk past 600k and runs
  stoch + det again: that pair (same agent) is the P11(a) final; the 602k stoch .26 is recorded as an extra point.
- Running read: k5 300k–602k stoch .22 .30 .40 .28 .22 .24 .26 (mean .274); P11(a) (≥ .35) looks unlikely,
  falsification line (≤ .28) likely. Verdict after the p11k3 finals.

### 2026-12-24 23:00 — **P11 VERDICT (Q3: slower vs capped), CoffeeSetupMug seed 0, b1q, 600k**
| k | O(k) | 600k finals | mean | gain vs pooled base .213 | share of k0's 300k gain (+.27) |
|---|---|---|---|---|---|
| 5 | .33 | stoch .40 / det .32 (pre-registered pair, after resume); extra stoch .26 (602k, before the time limit) | .36 (pair); .327 (all three, n = 150) | +.15 / +.11 | ~.55 / ~.42 |
| 8 | .04 | stoch .18 / det .20 | .19 | −.02 | 0 |
- **P11(a) HOLDS, on the line** (pair .36 ≥ .35); **(b) HOLDS** (k8 .19 ≤ .28); **(c) HOLDS** (k5 first ≥ .35 at 400k; ≤ .32 through 300k). Not falsified (k5 > .28 on the pair; .327 on all three).
- Caveat: n = 50 per eval (se ≈ .065); the two stoch evals of nearly the same agent differ by .14, so the pair is on the
  margin. The robust reading uses all three: .33 vs .21 (≈ 2.5 se of the difference), about 40 % of k0's gain.
- Reading: with remaining authority (O .33), DSRL past the window's edge is slower, not zero (H-speed supported on
  coffee); with none (O .04) twice the budget buys nothing. Toaster k6 (O .29) looked level-limited at 250–300k, so
  "slower" is shown on one task only; no new run (robotics wrapped up).
- Paper: vla_window.tex gets one sentence after the k list (uses .33 / n = 150, the conservative number). U1 points and
  the figure stay on the 300k protocol (coffee k5 ratio .04 at 300k), so tau_noise(coffee) = .34 is "at 300k".
- Jobs: e38-p11k3 DONE. No steering jobs running.

### 2026-12-25 00:05 — A9: exp32 method-timing table (paper snippet)
- scripts/exp32/a9_method_timing_table.py (stdlib) on figures/exp32/{dit_t2i,sd35_t2i,adm_inverse,admu_inverse}/summary.csv.
- report/paper/snippets/image_methods_timing.tex: tab:image_methods_timing (8 rows) + paragraph "Selection early,
  gradients late". Checked: best-of-8 peaks at k0 in 10 / 12 cells, flat through k4 on DiT PickScore / HPS (1.17 vs 1.14);
  half-gain step after tau_var in 11 / 12 (DiT HPS miss, as R1 noted); guide1 .15 best k18 on all 6 preference cells,
  k8–10 on inverse; mix beats both components on DiT (all 3 rewards), not SD3.5 PickScore's best single step (.78 vs
  .94 at k18); on inverse sr4 / deblur mix is .4–.6 dB below guide1 alone, box above.
- PENDING (user): table placement (main text §6.1 vs appendix); strength .15 as the reported strength.
- No steering jobs running.

## 2026-12-25 01:15 — A7 done as snippet (noise share, Fig. variance_summary(a))
- No steering jobs in the queue (4 pending jobs are other projects').
- New `report/paper/snippets/variance_share_robot.tex`, from exp34 data only (no runs):
  - R^2_noise (eq. sobol_noise) with c = object-naming prompt, scene image + state fixed, 30 LIBERO-Object states,
    M = 16: pi0.5 .17, SmolVLA .53. Vague/instructed noise variance: pi0.5 1.44, SmolVLA 1.04.
  - Image cross-check (exp34 final, ConvNeXt features): DiT CFG 1/2/4 .69-.76 / .38-.47 / .22-.29; ADM .71-.74.
    The draft's DiT 80% is close to our CFG-1 value.
  - Proposed: keep the draft's 1.3 % / 6.6 % bars (conditioning set unknown to us: PENDING, Matthias's figure),
    add the two "prompt only, scene fixed" bars and one paragraph.
- CORRECTION to exp34 (2026-12-21 07:20 reading, D2): "the scene image and state set the other half" is wrong.
  The image and state are fixed in the decomposition, so the within-prompt half is noise. SmolVLA's noise share
  is .53; its first actions depend less on the named object than pi0.5's. The snippet uses the corrected reading.
- No GR00T value (no decomposition run); not run, to keep scope.
- Next: A4 (the draft's pi0 OmniGuide peak at t = 7 vs our k9) needs the figure-17 source, which is not in our
  tree; logged for the user. Remaining loop work is a consistency pass over all snippets against the draft.

### 2026-12-25 — P17: does "slower, not capped" replicate on a second task and a second seed?
User authorized more compute (2026-12-25) to back the P11 claim. P11 rests on one task, one seed:
CoffeeSetupMug k5 (O .33) reached .327 (n = 150) at 600k vs pooled base .213, ~40 % of k0's 300k gain, while
k8 (O .04) stayed at base. The counter-case in our own data is toaster k6 (O .29), which looked LEVEL-limited:
seed 0 +.05 and seed 1 +.12 / +.22 at 300k, with 250k >= 300k on seed 0.

- **Prediction P17** (b1q, fresh runs, --total_env_steps 600000, suffix _b1q600, finals = mean of the stoch and det
  evals at 600k, n = 50 each):
  - (a) **Second task.** PickPlaceToasterToCounter k6 seed 0 reaches >= .60, i.e. >= 40 % of k0's gain
    (k0 .87, pooled base .42, gain +.45; .42 + .40*.45 = .60). Falsified if <= .50, i.e. no better than its own
    300k level (.47): toaster k6 is capped in level, and P11's reading is task-specific.
  - (b) **Second seed.** CoffeeSetupMug k5 seed 1 reaches >= .30 (seed 0: .327 over three evals, .36 on the
    pre-registered pair; base .213). Falsified if <= .25, which would make P11's seed-0 result seed noise.
  - (c) Neither run reaches its threshold before 400k env steps (seed 0 k5 first passed .35 at 400k).
- H-speed predicts (a) and (b) together. If (b) holds and (a) fails, authority alone does not decide: toaster k6 and
  coffee k5 have almost the same O (.29 vs .33) and would differ in level, so the task sets the ceiling.
- Fresh runs, not extensions: the replay buffer is sized from --total_env_steps (same reason as P11).
- Unstated choices, PENDING: the 40 %-of-k0 threshold in (a), carried over from P11's seed-0 outcome; using seed 0
  for the toaster (its weaker seed) rather than seed 1.
- **Launched** e38-p17 = job 5064061 (kempner, 2 GPU, 16 CPU, 128G, 20 h): RUNS "PickPlaceToasterToCounter|6|0;
  CoffeeSetupMug|5|1", EXTRA "--total_env_steps 600000", SUFFIX _b1q600. ~20 h to 600k; a continuation (afterany,
  chain <= 3) follows if the wall clock runs out. Steering job count 1 of 6.
- **Scope note (user, 2026-12-25):** no DNA / biology work. Proteins and motion stay Matthias's.
- **Scope, firm (user, 2026-12-25):** no biology of any kind — no DNA, no proteins, no human motion, and no reading
  or rewriting those sections of the draft. Our scope is the robotics and image sections only, plus the snippets
  already written. Matthias's figures are missing from our tree; that is his to supply, not ours to reproduce.
  No new modalities. Running work: e38-p17 only.

### 2026-12-25 02:45 — P17 restructured after an EGL crash
- The toaster run of e38-p17 (5064061) died at its base eval: `mujoco.FatalError: Offscreen framebuffer is not
  complete, error 0x8cdd`, worker 0 dead, at env_steps 0. The known EGL failure; likely a race, since both runs
  initialized 8 MuJoCo EGL contexts each at the same moment on one node. The coffee run was unaffected
  (base eval .200, n = 50; 8,067 env steps at 02:38, checkpoint at 01:56).
- train.sbatch's self-requeue only fires when the whole job ends, so the dead run would have idled one of the two
  GPUs for ~20 h. Cancelled 5064061 (my own job) and resubmitted as two independent 1-GPU kempner jobs:
  - **e38-p17cof = 5079152**, CoffeeSetupMug k5 s1, resumes from checkpoint.pt (cost of the restart: ~40 min).
  - **e38-p17toa = 5079192**, PickPlaceToasterToCounter k6 s0, fresh.
  Both RUNNING. Each now self-requeues on its own failure instead of dragging its sibling.
- Base rate recorded for P17(b): coffee seed 1 base eval .200 (n = 50), consistent with the pooled base .213 used
  in the prediction. No threshold change.

### 2026-12-25 05:50 — snippet-vs-draft consistency pass, and 7 figures the draft promises but does not contain
Audit of all 8 snippets in `report/paper/snippets/` against `report/paper/icml2027_draft_2026-12-16.tex`
(labels, cross-references, LaTeX packages, citation keys, shared numbers). Mechanical checks only; no experiment.

**1. One broken cross-reference in our snippets, fixed.** `\cref{app:vla_more}` was used twice and defined nowhere:
- `vla_window.tex` (the LIBERO-Plus sentence after Fig. dsrl_window_robocasa). Retargeted to the new
  `tab:vla_liberoplus_k` in `app:vla_setups`, and the sentence now carries the numbers instead of a bare pointer.
  The old wording ("$\pi_{0.5}$ and SmolVLA keep their gain through $k=6$") was generous to SmolVLA, whose ratios
  at $k=6$ are .90 and .72 against pi0.5's 1.05 and 1.00. Corrected wording: pi0.5 keeps its full gain, SmolVLA
  most of it, both lose it at $k=9$ (.39, .21, .31, -.07).
- `vla_setups.tex` ("the LIBERO DSRL recipe of \cref{app:vla_more}") was a self-reference to the paragraph above
  it; replaced by "the LIBERO DSRL recipe above".
- Added `tab:vla_liberoplus_k` to `vla_setups.tex`: the 12 LIBERO-Plus (model, variant, k) gain ratios with their
  authority O(k), straight from `results/exp38/u1_points.csv`. This is the first place those per-k numbers appear
  in the paper; Fig. dsrl_window_robocasa plots them pooled, Tab. vla_setups only counted tasks with gain.

**2. Everything else checks out.** After the fix: 0 dangling `\cref` in the snippets, 0 duplicate labels between
the snippets and the draft. Every macro the snippets use is covered by a package the draft already loads
(booktabs, cleveref, graphicx, amsmath; `\multirow` had already been removed from `image_stepcount.tex`). The only
citation key any snippet uses, `wagenmaker2025dsrl`, is already cited by the draft.
Shared numbers agree where snippets overlap:
- `image_stepcount.tex`'s K = 20 row reproduces `image_methods_timing.tex` exactly once steps are divided by K:
  DiT half-gain 13.5/20 = .68, best guide step 18/20 = .90 (+1.05); ADM 5.7/20 = .28, 8/20 = .40 (+8.23).
- `images_dsrl_control.tex`'s "Best-of-8 +1.14 at t = 0" is the `image_methods_timing` DiT PickScore value.
- `variance_summary_robot.tex`'s tau_noise values recomputed from `u1_points.csv` by hand: pi0.5 LIBERO-Plus
  .85 / .79 (median .82), SmolVLA .80 / .68 (median .74). Both match the snippet.
- One cosmetic tension, left as is and explained in the text: `image_methods_timing` says Best-of-N is best "at
  t = 0, or flat through t = 4 on DiT", while `image_stepcount`'s best-fraction column reads .20 for DiT at
  K = 20. Same plateau, two ways of reporting it; the stepcount paragraph says so explicitly.

**3. The draft refers to 7 figures that do not exist in it.** Not snippet bugs — defects in the draft itself.
The .tex contains exactly 8 figure environments, all labelled; these 7 `\cref` targets have no `\label` and no
`\includegraphics` anywhere in the file, so the text promises figures that were never made or never pasted in:

| ref | where it is used | whose |
|---|---|---|
| `fig:vla_adaptive_t` | l.444, main text: learned Adaptive-$t$ timestep distribution on LIBERO-90 | ours (exp17) |
| `fig:vla_omniguide_bon` | l.510 main text + l.768 appendix: Best-of-N on pi0.5, OmniGuide attractor, LIBERO-Object | ours (exp19 / exp24) |
| `fig:image_strip` | l.550: SD3.5-Medium strips beside Fig. image_pareto | ours (exp30 / exp31) |
| `fig:vla_dsrl_pi0` | l.762, app:pi0: DSRL on frozen pi0 across timesteps | ours (exp7) |
| `fig:vla_adaptive_t_pi0` | l.764, app:pi0: the same distribution for pi0 | ours (exp7 / exp17) |
| `fig:vla_libero_pro` | l.766, app:pi0: intermediate steering on LIBERO-Pro | ours (exp17) |
| `fig:guidance_strength` | l.692, app:protein_motion: strength sweep on proteins and gait | NOT ours (out of scope) |

Six of the seven are in our sections and plot results we already have. They need no GPU: matplotlib over existing
CSVs, as for Fig. dsrl_window_robocasa. Decision: build them over the next ticks, main-text ones first
(`fig:vla_omniguide_bon`, `fig:vla_adaptive_t`, `fig:image_strip`), each with its source script under
`scripts/exp*/`, and leave `fig:guidance_strength` to Matthias with the rest of the biology.

**4. The draft still cannot be built in this tree, for more reasons than recorded on 12-24.** Missing here:
`icml2027.sty`, `references.bib`, and 14 of the 15 referenced image files — Matthias's 3, Paul's 4, Charles's 3,
and 3 of our own (`17_guidance_omniguide_sg.png`, `22_image_pareto_dit.png`, `rl_sweep_libero.pdf`), which exist
only in the user's real paper repo. `Figures/michael_figures/` here holds only `23_dsrl_window_robocasa`.
This tree is a partial copy, so "the draft does not compile" is about the copy, not about the paper. The 7
dangling refs in item 3, by contrast, are in the .tex itself and would survive the copy.

**P17 progress (same tick).** Both runs healthy, one evaluation each so far, both well below base at 50k of 600k:
- toaster k6 s0 (`e38-p17toa2` 5085191): base .420, stoch eval at 50,233 steps = **.020**; 58,633 steps at 05:45,
  update_s 321, ~31k steps/h -> ~19 h to 600k against 18.0 h of wall clock left. A continuation may be needed.
- coffee k5 s1 (`e38-p17cof` 5079152): base .200, stoch eval at 50,069 = **.000**; 100,227 steps, update_s 307,
  ~33k/h -> ~15 h more against 17.0 h left. Comfortable.
Context for the .000: the P11 reference run (coffee k5 seed 0) read .260 at 50k and then swung between .12 and .40
for the rest of training (base .20), so single n = 50 evaluations on this task carry about +-.06 of binomial noise
on top of real instability. Seed 1 at 0/50 is ~3.5 se below base, lower than anything seed 0 showed, but it is one
point at 8 % of the budget and prediction P17(c) expects nothing before 400k. Not scored; recorded.

### 2026-12-25 06:30 — the draft contradicts our own G9 result; new snippet `selection_proxy_timing.tex`
Found while tracing the source data for the missing `fig:vla_omniguide_bon`. The draft, l.510:
> Early and intermediate branching perform comparably and degrade toward late steps, with no collapse at $t=0$ as
> $N$ grows---consistent with the geometric attractor being aligned with task completion and harder to hack than
> the jerk proxy.
Our G9 measurement (12-24), same model family, same energy family, a different task, says the opposite at $t=0$:
best-of-8 on the OmniGuide attraction energy takes the toaster from .34 to **.11** at k0 and .17 at k3, and is
neutral at k6 / k9. The random-pick control over the same 8 candidates sits at base (.36, p .83), so it is the
energy-based choice, not the selector, and the failing episodes run to the time limit without lifting.

"Harder to hack than the jerk proxy" is therefore too strong as written. The two results reconcile through
ALIGNMENT, not through the energy's geometric form:
- LIBERO-Object (exp19): the base policy's binding failure IS reaching the moved object, so attraction-to-object
  and task success want the same thing; ranking by the proxy is close to ranking by reward.
- Toaster (exp38): the base policy reaches reliably and fails at the grasp and the carry, so the same energy is
  satisfied by behaviour that cannot succeed.
And the timing follows authority, with no sign attached: candidate dispersion is .22 at k0 against .02 at k9, so an
early rank error buys a much larger excursion from the base policy. At k0 a learned task reward (DSRL) gains the
most (+.45 / +.40) and a misaligned proxy loses the most (-.23), on the same task and the same steps.

Prescription, which is stronger than either result alone: **not "select early", but "select early only with an
energy you would be willing to optimize"**; a merely correlated proxy is safer late, or as a gradient (which
perturbs) than as a filter (which replaces).

Written up in `report/paper/snippets/selection_proxy_timing.tex` (table `tab:selection_proxy_timing` + proposed
text + the proposed amendment to l.510). FOR THE USER: the LIBERO-Object numbers behind `fig:vla_omniguide_bon`
are not in this tree, so we cannot re-read them; the amendment keeps that observation and drops only the
"harder to hack" generalization.

**06:25 job check.** All four steering jobs running (4 of 6 allowed), 4 GPUs.
- `e32-a11-768` 5102112: item 25/50 at 28.7 min -> 1.15 min/item, ~57 min total.
- `e32-a11-1024` 5102173: item 11/50 at 26.2 min -> 2.38 min/item, ~2 h total.
  SIZING NOTE: I asked for 12 h on the 1024 cell from a 4x-the-tokens estimate; the measured cost is 2x, not 4x.
  Not resubmitted: the job is on a preemptible partition, where an over-long reservation does not block anyone
  ahead of it, and it is resume-safe, so the churn would buy nothing. Next A11-style request uses 2.5x the 512 cost.
- `e38-p17toa2` 5085191 (toaster k6 s0): 83,096 steps, 32k/h, 16.2 h of work against 17.3 h left. Should finish.
- `e38-p17cof` 5079152 (coffee k5 s1): 112,616 steps, 31k/h. **Second zero evaluation: .000 at 100,227 steps**,
  after .000 at 50,069; base .200. Two 0/50 draws at a true rate of .20 have probability ~2e-10, so this is not
  binomial noise: the seed-1 agent is genuinely at ~0 on the held-out scenes at 100k. The P11 reference run
  (seed 0) read .260 and .320 at the same two points. train_succ is .14 on the training scenes, so the environment
  and base policy are fine; the agent is worse than base where it is scored. Still 500k steps to go, and seed 0
  itself fell to .120 at 200k before returning to .400, so this is not yet a verdict on P17(b) (which is read at
  600k); recorded as the first real divergence between the two seeds.

### 2026-12-25 09:35 — P18 prediction: does the "adaptive timing is a diagnostic" rule survive a non-flat sweep?
The rule I wrote into `vla_adaptive_liberopro.tex` this morning -- *a learned step preference appears only where a
fixed-step sweep already shows one* -- was inferred from LIBERO-PRO alone, where the sweep IS flat and the learned
distribution came out at chance. That is one half of a two-sided claim and, on its own, it is the weak half: a
near-uniform learned distribution is also what a head that simply fails to learn would produce.

The other half is testable with data already on disk. On pi0.5 / RoboCasa365 the fixed-k sweep is steeply NOT flat
(this is Fig. dsrl_window_robocasa: the DSRL gain ratio falls from 1.0 at k0 to about 0 by k9). Adaptive-k runs
exist there (`logs/exp38/*_ka_s0_b1q.log`) and on GR00T N1.5 (`logs/exp35/*_ka_s0_b1q.log`, K = 4, where exp35
found no decline through its last step).

- **Prediction P18** (last recorded eval k histogram of each adaptive run):
  - (a) **pi0.5 / RoboCasa365, steep sweep:** the learned distribution concentrates early, >= 55 % of the mass on
    k <= 3, against the 40 % a uniform policy gives and the 40-54 % measured on LIBERO-PRO.
    **Falsified if <= 45 %**, i.e. indistinguishable from the flat-sweep setting; that would mean the head never
    learns a step preference anywhere, and the LIBERO-PRO result says nothing about windows.
  - (b) **GR00T N1.5 / RoboCasa365, flat sweep through its last step (K = 4):** near-uniform, i.e. the mass on
    k <= 1 stays within 10 points of the 50 % a uniform policy gives. Falsified by concentration outside that band.
  - Together (a) and (b) would make the rule two-sided: the head tracks the sweep where there is one to track, and
    sits at chance where there is not. (a) alone failing is the outcome that matters -- it would retract the
    prescription in `vla_adaptive_liberopro.tex`, which I would then rewrite as "adaptive-t learns nothing here"
    rather than as a diagnostic.
- No new compute: this reads existing logs. Written before looking at the histograms.

### 2026-12-25 09:50 — P18 VERDICT: (a) FALSIFIED. The "diagnostic" prescription is retracted.
Read from the last evaluation k histogram of every adaptive run on disk. No new compute.

**pi0.5 / RoboCasa365 (K = 10, uniform share of k <= 3 is 40 %), both tasks have a steeply declining fixed-k sweep:**

| task | det k histogram (k0..k9) | mass on k <= 3 | stoch |
|---|---|---|---|
| OpenStandMixerHead | 287/561/188/327/101/135/95/21/106/84 | **71.5 %** | 68.6 % |
| PickPlaceToasterToCounter | 134/214/487/377/391/795/637/493/280/1064 | **24.9 %** | 22.9 % |

**P18(a) is FALSIFIED.** It required >= 55 % on both and set <= 45 % as the falsifier. The mixer gives 71.5 %, the
toaster 24.9 % -- not merely below the bar but below uniform, with its heaviest mass at k5 and k9. Two tasks of the
same model on the same benchmark, both with a sweep that declines steeply in k, and their learned distributions
point in opposite directions.

**GR00T N1.5 (K = 4, uniform share of k <= 1 is 50 %):** CoffeeSetupMug 45.1 %, OpenCabinet 48.9 %,
TurnOnMicrowave 42.1 %, OpenDrawer **72.1 %**. P18(b) asked for within 10 points of 50 %: holds in 3 of 4.
OpenDrawer is the exception, and its sweep is also the non-flat one (b1: k0 .78 against k2 collapsing .82 -> .22).
That looks like support for the rule, but after (a) has failed it is a post-hoc rescue on one task, and I am
recording it as such rather than counting it.

**Consequence: the prescription in `vla_adaptive_liberopro.tex` is retracted, as the prediction said it would be.**
I inferred "a learned timing preference appears only where a fixed-step sweep already shows one, so adaptive timing
is a diagnostic for a window" from LIBERO-PRO alone, where the sweep is flat and the head came out at chance. That
was the weak half of a two-sided claim, and the strong half does not hold: where the sweep is steep the head
concentrates early on one task and late on another. A near-uniform learned distribution therefore does not tell us
the window is flat; it is equally consistent with a head that has not learned anything useful about k.

**What survives, and it is still worth saying.** Across every setting measured -- pi0.5 on LIBERO-PRO (6 runs),
pi0.5 on RoboCasa (2), GR00T on RoboCasa (4) -- adaptive k never beats steering the initial noise, and the step
distribution it learns varies between tasks without tracking where the gain actually is. The claim for the paper is
the negative one: **learning the step is not worth the machinery; k = 0 is the default, and the fixed-step sweep,
not the learned distribution, is what identifies a window.** That is weaker than what I wrote at 07:55 and is what
the data support.

### 2026-12-25 10:05 — P17 at a third of budget: seed 1 is tracking well below seed 0 on coffee
Evaluations so far (stochastic agent, n = 50 held-out scenes each), against the P11 reference run (coffee k5
**seed 0**, the run P17(b) is trying to replicate):

| env steps | coffee k5 **seed 1** (P17) | coffee k5 seed 0 (P11 reference) |
|---|---|---|
| 50k | .000 | .260 |
| 100k | .000 | .320 |
| 150k | .140 | .140 |
| 200k | **.000** | .120 |
| base | .200 | pooled .213 |

Seed 1 is at or below seed 0 at every matched point and has now returned to zero after one non-zero reading. Seed 0
also dipped around 150-200k (.140, .120) before climbing to .400 at 400k and finishing at .327 over three evals, so
a dip here is not by itself a verdict -- but seed 0's dip bottomed at .120 and seed 1's at .000, and the gap has
been roughly .2 throughout.
- P17(b) is read at 600k: >= .30 holds, <= .25 falsifies. On the current trajectory the falsifier is the likely
  outcome, which would mean **P11's "slower, not capped" result is seed-dependent on this task** -- the single most
  consequential thing P17 can tell us, and the reason the second seed was run at all.
- Not scored. 400k env steps remain (~12 h) and the reference seed gained .28 over its last 400k.

**Toaster k6 seed 0 (P17a)**: .020 (50k), .220 (104k), **.140 (153k)**; base .420; now at 196k of 600k. Also below
its own 300k level (.47) so far, but the same caveat applies.

**Scheduler.** The three A11b image jobs have been preempted repeatedly on requeue (3 / 7 / 4 restarts). Each
restart costs a model reload and the in-flight item; the resume path otherwise works, and true progress is
115 / 104 / 79 items of 200. I cancelled my own pending 1024 job and moved it to the non-preemptible kempner
partition (5143202), per the user's "occasional move to kempner when we are backlogged"; 512 and 768 stay on
requeue with under 2 h of work each.

### 2026-12-25 11:30 — the authority correlation checked properly (it holds, and is now stated defensibly)
`vla_window.tex` and `variance_summary_robot.tex` both lean on one number: the rank correlation of 0.80 between
authority O(k) and DSRL's gain relative to k = 0, over the 21 points in `results/exp38/u1_points.csv`. It had not
been re-derived in this session, and as written it was a bare point estimate over points that are not independent
(up to 3 k values per run). Recomputed and stress-tested (stdlib):
- Spearman over all 21 points: **0.800**, matching the snippet exactly. Composition also matches the text:
  pi0.5 15 points / SmolVLA 6, LIBERO-Plus 12 / RoboCasa 9, k in {3,4,5,6,8,9}.
- Permutation test treating points as independent: p = 5e-5. This is the optimistic version and should not be the
  one quoted.
- **Clustered bootstrap over the 7 independent (model, task) groups: 95 % CI [0.659, 0.914]**, median 0.820. This
  is the honest interval and it excludes zero comfortably.
- Not an artefact of pooling across settings: within pi0.5 alone rho = 0.858 (n = 15), within SmolVLA 0.829
  (n = 6); within RoboCasa 0.733 (n = 9), within LIBERO-Plus 0.825 (n = 12).
`vla_window.tex` now carries the clustered interval and the within-model / within-benchmark values, which is what a
reviewer would ask for. No number changed; the claim is simply no longer bare.

### 2026-12-25 12:35 — P17 interim: the toaster jumped to .700; coffee seed 1 is still at zero
*(WITHDRAWN 14:45: both P17 runs were launched without the b1q recipe, so neither half replicates P11. See the 14:45 audit below. Kept as written for the record.)*
Not scored (both read at 600k), but the two halves of P17 have clearly separated.

**P17(a), toaster k6 seed 0, 253k of 600k, base .420:**
.020 (50k) -> .220 (104k) -> .140 (153k) -> .280 (203k) -> **.700 (253k)**.
The jump from .280 is 6 binomial standard errors at n = 50, so it is not an evaluation artefact, though a single
stochastic evaluation at n = 50 is still a noisy read of the policy. Against the thresholds: P17(a) wants >= .60 at
600k and is falsified at <= .50. It is above the threshold at 42 % of the budget.
Reference, the earlier 300k toaster k6 runs on the same task: seed 0 reached .480 / .540 / .420 (det .520) and
seed 1 .540 / .600 / .600 (det .700). So this run is tracking the better of the two earlier seeds, and the earlier
seed 0 shows the volatility to expect (.540 -> .420 across one evaluation). 350k env steps remain.

**P17(b), coffee k5 seed 1, 300k of 600k, base .200:**
.000 -> .000 -> .140 -> .000 -> .020 -> **.000 (300k)**. The P11 reference (seed 0) read .220 at 300k and climbed
to .400 by 400k. Six evaluations, five of them at or below .02: this run has not learned.

**What the combination would mean, if both hold at 600k.** It is the reverse of the split P17 was designed around.
(a) holding says the toaster at k6 is NOT level-capped, which was the counter-case to P11 in our own data and the
main reason to doubt "slower, not capped". (b) failing says P11's coffee k5 result does not reproduce across
seeds. Together they would say the phenomenon is real but **unreliable**: DSRL at intermediate k can reach most of
k0's level given enough budget, and can also fail outright on the same task with a different seed. That is a
weaker and more useful claim than either "it works, slowly" or "it is capped", and it is the kind of thing a
practitioner needs to know before choosing to steer late.
Noted now so the reading is on record before the final evaluations, not fitted to them afterwards.

### 2026-12-25 14:45 — P17 INVALID AS A REPLICATION: both runs were launched without the b1q recipe
I went to diagnose why P17(b) (coffee k5 seed 1) is sitting at zero and found the cause in the run's own
configuration, not in the seed. **The two P17 runs are not matched to the runs they were meant to replicate.**

`train_adsrl_gr00t.py` writes `run_info.json` only on a fresh start, and `--resume` hard-fails if the config
differs from the checkpoint's, so `run_info.json` is an exact record of what a run trained with:

| run directory | q_bound | action_magnitude | what it actually is |
|---|---|---|---|
| `CoffeeSetupMug_k5_s0_b1q600` (P11 reference) | 1 | 1.0 | b1q, as named |
| `CoffeeSetupMug_k8_s0_b1q600` | 1 | 1.0 | b1q, as named |
| `PickPlaceToasterToCounter_k6_s0_b1q600` (P17a) | **0** | **2.5** | **trainer defaults: no TD clip, magnitude 2.5** |
| `CoffeeSetupMug_k5_s1_b1q600` (P17b) | **0** | **2.5** | **trainer defaults** |

The 02:45 relaunch (jobs 5079152 / 5079192 -> 5085191) passed `EXTRA` without `--q_bound 1 --action_magnitude 1`.
The directory names carry the `b1q` suffix from the naming convention and are therefore misleading; the names are
left alone because the runs are live, and every reference to them from here on says "unclipped" explicitly.

**Consequence 1 — the 12:35 reading is withdrawn.** P17 as launched does not test seed replication of P11: it
changes the seed AND the recipe at once. Neither half can be scored against the P17 thresholds.

**Consequence 2 — coffee seed 1 did not fail; the unclipped recipe diverged.** Critic health, from the two runs'
`train_log.csv` (mean online Q at the actor's action, and critic loss):

```
  CoffeeSetupMug_k5_s1 (UNCLIPPED)          CoffeeSetupMug_k5_s0_b1q600 (clipped)
  env_steps=3867    q=-8.08   loss=1.8e-2   env_steps=4156    q=-20.5   loss=2.2e-2
  env_steps=45869   q=-28.2   loss=7.2e-3   env_steps=50175   q=-32.7   loss=1.5e-2
  env_steps=96146   q=-48.4   loss=1.9e-2   env_steps=99185   q=-43.0   loss=2.4e-2
  env_steps=145970  q=-43.1   loss=5.2e-2   env_steps=140544  q=-45.9   loss=3.8e-2
  env_steps=195928  q=+3.9e3  loss=3.1e+1   env_steps=188390  q=-46.0   loss=3.6e-2
  env_steps=246302  q=+1.2e?  loss=1.0e+08  ... stays in [-46, -38] through 516,965
  env_steps=296431  q=+2.2e?  loss=6.7e+13
  env_steps=346709  q=+7.2e?  loss=1.2e+17
```
The feasible return range at gamma = 0.999 with rewards in {-1, 0} is [-1000, 0]; the unclipped critic left it
between 146k and 196k env steps and never came back. This is exactly the failure mode `vla_setups.tex` describes,
and it is why the TD-target clip exists. **`vla_setups.tex`'s sentence "This keeps Q <= 0 in all 8 clipped runs"
needs no qualification: this run was not clipped.** (The clip is applied to the TD target only — `target.clamp`
in `adsrl_gr00t/agent.py` — so nothing bounds the online critic when it is off.)

**Consequence 3 — the matched seed-1 answer already exists, and it is not a failure.** `CoffeeSetupMug_k5_s1_b1q`
(q_bound 1, magnitude 1, 300k) ends at stoch .20 / det .22 from base .12, against seed 0's stoch .16 / det .28
from base .20. At the correct recipe, coffee k5 reproduces across seeds; the apparent catastrophic seed failure
was a recipe artefact.

**Consequence 4 — an unplanned but legitimate experiment fell out of the error.** The two live runs are the
*unmodified* DSRL recipe (trainer defaults) at 600k, which is precisely the control the rulebook asks for
("modifications kept only if they beat the unmodified recipe"). Paired against the clipped runs at 300k:

| task, k | unclipped (mag 2.5) | clipped b1q (mag 1), seed 0 | clipped b1q, seed 1 | base |
|---|---|---|---|---|
| Toaster k6 | **.64** at 300k | .42 stoch / .52 det | .60 stoch / .70 det | .42 / .26 |
| Coffee k5 | **.00** (critic diverged) | .16 / .28 | .20 / .22 | .20 / .12 |

So b1q is a **stability fix, not a gain**: it does not beat the unmodified recipe where the unmodified recipe is
stable (toaster), and it is the difference between a usable run and a diverged one where it is not (coffee).
That is a cleaner statement than "we use b1q" and it belongs in the appendix.

**Decision.** Do not cancel either live run: they are now the unclipped 600k arm, they are the only such data we
have, and they cost nothing further. Relabel them everywhere as unclipped. Launch the matched b1q replication
separately (next entry).

### 2026-12-25 14:55 — P19 prediction: the matched b1q replication at 600k (relaunch of what P17 was meant to be)
Two fresh runs with the recipe the P11 references used (`--q_bound 1 --action_magnitude 1`), 600k env steps,
suffix `_b1q600fix` so the directory name states the recipe truthfully:
- **P19(a)** `PickPlaceToasterToCounter_k6_s0_b1q600fix` — the clipped toaster k6 seed 0 at double budget. Its
  300k twin ended at stoch .42 / det .52 from base .42, i.e. no gain at 300k. This is the direct test of the
  H-speed hypothesis ("past the authority edge DSRL is slower, not capped") on the one case in our data where
  late-k steering showed no gain at the standard budget.
- **P19(b)** `CoffeeSetupMug_k5_s1_b1q600fix` — clipped coffee k5 seed 1 at 600k, the matched partner of the
  completed `CoffeeSetupMug_k5_s0_b1q600` (which went .22 at 300k -> .40 at 400k -> .26 stoch / .40 stoch /
  .32 det at 600k, base .20).

**Written before the runs start:**
1. **P19(a) HOLDS** if the final stochastic evaluation at 600k is >= .60 (its own base is .42, and k0 on this task
   reaches .86-.88). **FALSIFIED** if it is <= .50, i.e. still indistinguishable from base after twice the budget.
   Between .50 and .60 is unresolved and reported as such.
2. **P19(b) HOLDS** if the final stochastic evaluation is within .12 of seed 0's .26 at the same mark (i.e. in
   [.14, .38]) — a seed replication, not a level claim. **FALSIFIED** if it is outside that band, and in
   particular if it is <= .04, which would say the matched recipe also fails on this seed.
3. **Mechanism check, scored independently:** mean online Q stays inside [-1000, 0] for the whole of both runs.
   If a clipped run leaves the feasible range, `vla_setups.tex`'s "all 8 clipped runs" sentence is wrong and gets
   qualified. I expect it does not.

What each outcome buys. (a) holding is the strongest single result in the robot section: it converts "late
steering gives less" into "late steering needs more budget for the same level", which is a prescription. (a)
falsified while coffee k5 improved with budget says the ceiling is task-dependent and the H-speed claim must be
stated per task, not per k. (b) is the honest seed check P17 was supposed to be.

**Audit scope.** I checked every run directory of exp35 (52) and exp38 (8 + the live ones) for a name that
disagrees with its own `run_info.json` on recipe, seed or $k$ (`/tmp` script, criterion: `b1q` in the name iff
`q_bound == 1 and action_magnitude == 1.0`). **Exactly two directories are wrong, both of them the 02:45 P17
launches.** No published table is affected: the 21 authority points and every exp35 / exp38 table predate these
two runs. P19 jobs: e38-p19toa 5195557, e38-p19cof 5195568.

### 2026-12-25 15:30 — CORRECTION: the six "missing" figures are not missing, they are in the tree
I went to build `fig:vla_adaptive_t` from scratch and found it already rendered. `report/latex_figures_final/`
holds **25 finished PNGs with a MANIFEST**, and every one of the six dangling `\cref` targets in our sections has
a file there:

| dangling ref | file in `report/latex_figures_final/` |
|---|---|
| `fig:vla_adaptive_t` | `11_rl_adaptive_t_libero.png` |
| `fig:vla_omniguide_bon` | `14_bon_pi05_omniguide.png` |
| `fig:image_strip` | `21_image_strip_sd35.png` |
| `fig:vla_dsrl_pi0` | `07b_rl_pi0_libero.png` |
| `fig:vla_adaptive_t_pi0` | `11b_rl_adaptive_t_pi0_libero.png` |
| `fig:vla_libero_pro` | `23_rl_pi05_libero_pro.png` |

The draft even names five of them, in the trailing plain-text "Figures: ..." paragraphs of Sec. 5.1 and
`app:pi0`. They were never converted into `figure` environments, which is why every `\cref` dangles. So this is
a half-hour of LaTeX, not a figure-building task.

**Two things I wrote yesterday are wrong and are corrected here.**
1. "They need no GPU: matplotlib over existing CSVs ... build them over the next ticks" — unnecessary; the
   figures exist.
2. "14 of the 15 referenced image files exist only in the user's real paper repo" — I checked
   `Figures/michael_figures/` and stopped. `17_guidance_omniguide_sg.png` and `22_image_pareto_dit.png`, which I
   listed as missing, are both in `report/latex_figures_final/`. What is genuinely absent from this tree is
   `icml2027.sty`, `references.bib`, `rl_sweep_libero.pdf`, and the other authors' figures.

**Written: `report/paper/snippets/missing_figures.tex`** — the six `figure` environments, with `\label`s that
match the draft's `\cref`s and the graphics paths in the draft's own convention
(`Figures/michael_figures/<name>.png`, so the files need copying there once). Captions are written **from the
rendered images**, so every number in them is read off the figure rather than recalled.

**What reading the figures actually settled, beyond the LaTeX.**
- `14_bon_pi05_omniguide.png` carries the LIBERO-Object numbers I recorded yesterday as unavailable: base 62 %;
  N = 8 gives 71 / 71 / 67 % at t = 0 / 5 / 9; N = 16 gives 81.1 / 80.0 / 80.0 / 76.2 / 68.8 % at
  t = 0 / 2 / 5 / 7 / 9. The draft's sentence is accurate on its own benchmark, and the contrast with our toaster
  result is now quantitative: at the first step, best-of-8 is **1.15x** the base rate on LIBERO-Object and
  **0.32x** on the toaster, and more search moves the two in opposite directions. `selection_proxy_timing.tex`
  now states both sides with numbers instead of asserting a contradiction.
- `11_rl_adaptive_t_libero.png` (pi0.5, LIBERO-90) puts 50 / 62 / 66 % of the mass on t <= 3, and
  `11b_...pi0_libero.png` (pi0, LIBERO-10) 51 / 59 / 63 %, against 40 % for a uniform selector. So the draft's
  "mass concentrated on early steps" is right on LIBERO-90 and LIBERO-10, and our LIBERO-Pro measurement
  (40 / 45 / 54 % and 43 / 50 / 42 %) is the one case where it does not carry. The amendment the user needs is
  narrower than I first wrote: **l.446's "We observe the same pattern for pi0 and on LIBERO-Pro" is correct for
  pi0 and wrong only for LIBERO-Pro.** (The appendix sentence at l.766 is a different and weaker claim,
  "intermediate steering again shows no consistent advantage over initial steering", which our data supports.)
- `21_image_strip_sd35.png` answers the open question about the strip's labels: each panel is annotated with the
  reward change and the percentage of samples whose subject the held-out ConvNeXt still recognizes.

### 2026-12-25 17:05 — first evaluations of all four live runs (interim, nothing scored)
Both P19 runs have their base evaluation and their 50k mark; both P17 (unclipped) runs are past 400k.

| run | recipe | base | latest |
|---|---|---|---|
| P19(a) toaster k6 s0 | clipped b1q | .32 | **.60** at 53k |
| P19(b) coffee k5 s1 | clipped b1q | .10 | .10 at 53k |
| P17(a) toaster k6 s0 | unclipped | .42 | .72 at 350k, **.72** at 402k |
| P17(b) coffee k5 s1 | unclipped | .20 | .00 at 351k, .02 at 401k (critic diverged at ~170k) |

Two things worth noting now, before they can be fitted to a conclusion:
1. **The clipped toaster run reached .60 at 53k env steps**, which is the P19(a) threshold, at 9 % of its budget.
   The unclipped run needed about 250k to pass .60. If that survives, the clip is not only a stability fix on
   coffee but a large speed-up on toaster, which would change the "stability fix, not a gain" sentence I wrote
   at 14:45 into something stronger. **It is one stochastic evaluation at n = 50 (se ~.07), and both of these
   runs have shown .54 -> .42 swings between consecutive evaluations, so it is not yet evidence of anything.**
   P19(a) is scored at 600k as written.
2. **P19(b) at .10 from base .10 is on track, not failing.** The matched reference (coffee k5 seed 0, clipped)
   read .04 at its 50k mark and ended at .26-.40. Early zeros on this task are normal; the unclipped run's
   problem was never the early evaluations but the critic leaving the feasible range at ~170k.
Base rates differ between runs of the same task (.32 vs .42 on toaster, .10 vs .20 on coffee) because the base
evaluation is itself 50 stochastic episodes; every gain here is read against the run's OWN base.

### 2026-12-25 18:35 — P19 at 100k: the toaster's .60 was noise, the coffee run is clearly learning
| run | base | 53k | 100k |
|---|---|---|---|
| P19(a) toaster k6 s0, clipped | .32 | .60 | **.40** |
| P19(b) coffee k5 s1, clipped | .10 | .10 | **.32** |

**(a): the .60 did not hold.** This is exactly the volatility I flagged at 17:05 ("one stochastic evaluation at
n = 50, se ~.07, and these runs swing .54 -> .42 between consecutive evaluations"), and it is the reason that
entry refused to read anything into it. A .60 -> .40 step is under three standard errors, so the two readings
are not even in conflict; neither is evidence about the 600k level. Nothing changes in the 14:45 conclusion
that the clip is a stability fix -- the speed-up I said "would change that sentence if it survived" did not
survive its next evaluation.
**(b): the coffee run is learning, and faster than its reference.** .10 -> .32 against a base of .10, where the
matched seed-0 run read .20 at 100k and .22 at 150k. The P19(b) band is [.14, .38] at 600k and it is inside it
already. Taken with the critic trace, the diagnosis holds: the earlier zero was the unclipped recipe diverging,
not coffee k5 being unlearnable on this seed.
Still scored at 600k, both of them.

### 2026-12-25 19:45 — inventory of every clipped-recipe pi0.5 / RoboCasa run, and a question for tomorrow
Pulled from `run_info.json` + `eval_summary.csv` of every run with `q_bound == 1`, so the misnamed pair from
the 14:45 audit is excluded automatically. Gain = final stochastic success minus that run's OWN base.

| task | k=0 | k=3 | k=4 | k=5 | k=6 | k=8 |
|---|---|---|---|---|---|---|
| PickPlaceToasterToCounter | +.42 / +.38 / +.42 | -- | +.38 | +.20 | +.00 / +.34 | -- |
| OpenStandMixerHead | +.30 / +.38 | +.32 | +.14 | +.16 | -- | -- |
| CoffeeSetupMug | +.22 | +.20 / +.00 | -- | -.04 / +.08 | -- | -.14 |
| TurnOnElectricKettle | +.02 / +.16 | +.22 / +.04 | -- | +.08 | +.06 | -- |
| TurnOffStove | +.02 | -.06 | -- | +.06 | -- | -.08 |

(Several cells have two entries: two seeds, or the 300k and 600k budgets. All at 300k unless noted; 50 episodes
per evaluation, so each number carries about +-.07.)

Two things this makes plain, neither of them new but both now in one place:
- **TurnOffStove has no steering signal at any k** (every cell within noise of zero), which is why it was
  dropped from the sweep. Any "window" fitted to that row would be fitting noise.
- The three tasks with a real sweep put their half-gain point at roughly k = 3.5 (coffee), k = 3.5 (mixer) and
  k = 5 (toaster) of 10, i.e. chain fractions of about .35, .35 and .50.

**Question for tomorrow, written as a question and not as a finding.** The image side now says the window's
location is a model term plus an OBJECTIVE term spanning 0.305 of the chain (A14, exp32). The robot spread
across these three tasks is about 0.15 of the chain -- the same order. If the robot numbers were solid, the
cross-modality sentence would write itself. **They are not solid enough yet**: one or two seeds per cell, 50
episodes per evaluation, and a k grid of 4-5 points rather than 11, so a half-gain point interpolated from them
has an uncertainty I have not quantified and which may well exceed the .15 spread itself. Before this goes
anywhere near the paper it needs the same treatment the image cells got -- an interval, from resampling
episodes within each evaluation. That is cheap (the per-episode success strings are in `eval_summary.csv`) and
is the first thing to do tomorrow.

### 2026-12-25 20:20 — the robot task spread is NOT resolved; the cross-modality sentence must not be written
I brought forward the measurement I had put off to tomorrow, because the machine was idle and it is stdlib CPU
work. `scripts/exp38/robot_half_gain.py` computes the same statistic the image side uses -- the point at which
half the k = 0 gain is gone -- on the pi0.5 / RoboCasa sweeps, with an interval from resampling the 50 episodes
inside every evaluation (base and final, each run), so the base evaluations' noise is carried too.

| task | runs | gain at k=0 | half-gain k | as k/K | 95 % CI |
|---|---|---|---|---|---|
| CoffeeSetupMug | 6 | +0.22 | 2.8 | **0.28** | [0.14, 0.55] |
| OpenStandMixerHead | 5 | +0.34 | 3.8 | **0.38** | [0.27, 0.48] |
| PickPlaceToasterToCounter | 7 | +0.41 | 5.0 | **0.50** | [0.35, 0.59] |
| TurnOffStove | 4 | +0.02 | -- | -- | no gain at k=0; nothing to locate |
| TurnOnElectricKettle | 6 | +0.09 | -- | -- | never halves over the measured k |

Point estimates spread by 0.22 of the chain, the same order as the image objective term (0.305). **The
intervals overlap, and a direct bootstrap of each pairwise difference confirms it:**
```
   coffee - mixer    -0.082  [-0.277, +0.183]  contains 0
   coffee - toaster  -0.197  [-0.406, +0.072]  contains 0
   mixer  - toaster  -0.117  [-0.252, +0.026]  contains 0
```
**So the robot data does not support a task-dependent window at this precision, and the cross-modality sentence
I was tempted by at 19:45 does not get written.** The ordering coffee < mixer < toaster is consistent across
all three comparisons and the mixer-toaster interval misses zero by 0.026, so the effect is plausibly real --
but "plausibly real and unresolved" is what goes in the log, not the paper.

**What it would take, costed.** The dominant noise is the 50-episode evaluation: each success rate carries
about +-0.07, and the half-gain point is an interpolation through four or five such numbers. Going to 200
episodes per evaluation would halve every interval, which would make mixer-toaster clearly nonzero and probably
coffee-toaster too. That is evaluation-only compute on existing checkpoints -- no retraining -- for the five
tasks x four or five k values x 150 extra episodes. **Worth doing, and it is the cheapest unclaimed result we
have**, but it is a new job to size and schedule rather than something to slip in tonight; the six-job budget
is full with the P19 and P17 runs and A13.

Also worth noting for its own sake: **two of the five tasks have no window because they have no gain.**
TurnOffStove never clears +0.02 at any k and the kettle reaches only +0.09 at k = 0. A "steering window" is
only defined where steering works at all, which is an obvious point that the per-task table makes concrete, and
it is the reason those two tasks are excluded everywhere rather than carried as zeroes.

### 2026-12-25 20:50 — the 200-episode re-evaluation, written and ready; parity first, then the full sweep
Built while the job budget is full, so it can go the moment a slot frees.

**`scripts/exp38/eval_checkpoint.py`** re-evaluates a finished checkpoint at any episode count. It imports
`Runner`, `RoboCasaVecEnv`, `SACAgent`/`HybridSACAgent` and `append_csv` from the trainer and rebuilds policy,
env and agent from the checkpoint's own stored args, so the only thing written fresh is the ~15-line evaluation
loop, copied with its exact seeding (`default_rng([seed, 456, evals_done, mode_index])` and the matching torch
generator). Scene seeds are `range(eval_episodes)` as in training, so 200 episodes is a superset of the
recorded 50. **It reads the run directory and writes only to `--out`.**

**Why a separate file and not a `--eval_only` flag on the trainer.** Five training jobs are live and import
`train_adsrl_gr00t.py`; a requeue would pick up any edit. The project rule is not to change a started run's
source, and an off-by-default flag is still a change. The trainer's own resume check does tolerate options
added later at their defaults, so the flag would probably have been safe -- but "probably safe" is not a reason
to edit a file five running jobs will re-exec, and the import route costs nothing.

**Parity gate before any new number is believed.** `--parity` runs the evaluation and compares the first 50
outcomes, episode by episode, with the string already in `eval_summary.csv`. If the copied loop reproduces the
recorded run exactly, the 200-episode numbers can be trusted; if it does not, nothing from it is used. This is
one ~15-minute single-GPU job and is the next thing to submit.

**Then the sweep, sized.** `scripts/exp38/slurm/eval_checkpoint.sbatch` takes a ";"-separated list of run
directories and spreads them over the job's GPUs round-robin. The three tasks that have a window need 18 runs
(coffee 6, mixer 5, toaster 7). At 200 episodes each evaluation is about 4x the recorded 600-950 s, so roughly
40-60 min per run: **about 15 GPU-hours, which is ~4 h on a 4-GPU job.** That is the whole cost of turning
three overlapping intervals into a resolved task effect, and it needs no retraining.

### 2026-12-25 21:45 -- parity job submitted (eval_checkpoint.py)

`e38-evalparity` 5274817, kempner_requeue, 1 GPU, 45 min. `RUNS=CoffeeSetupMug_k0_s0_b1q` (clipped
recipe, 300k, finished), `EPISODES=50 MODES=stoch PARITY=1`, out
`.../exp38/eval200/parity.csv`. It re-runs the trainer's own evaluation loop from the saved checkpoint
with the trainer's exact seeding (`default_rng([seed, 456, evals_done, mi])`, generator
`seed*1000 + 456 + 10*evals_done + mi`) and compares the 50 per-episode outcomes against the
`successes` string already in that run's `eval_summary.csv`.

**Pre-registered use of the result** (unchanged from 20:50): if the copied loop reproduces the recorded
outcomes exactly, the 200-episode numbers it produces can be trusted and the 18-run sweep goes ahead
(~15 GPU-hours, 4 GPUs, ~4 h). If it does not reproduce them, nothing from `eval_checkpoint.py` is used
and the robot task-spread question stays open with the current 50-episode intervals, which do not
separate the three tasks.

Submission note: the first attempt (5274764) used ";" between `--export` assignments. sbatch splits
`--export` on commas and ";" belongs only inside a single value, so every variable would have been
unset and the script would have died on `set -u`. Cancelled my own pending job within a minute and
resubmitted. Rule to keep: ";" inside a value, "," between assignments.

### 2026-12-25 22:25 -- parity FAILS AS WRITTEN; diagnosed; the bar is replaced (before the retest runs)

`e38-evalparity` 5274817 finished in ~8 min. `CoffeeSetupMug_k0_s0_b1q`, 50 stoch episodes from the
final checkpoint (302,205 env steps):

```
recorded  11101010100011010000001101111000001000011101100010   0.44
re-run    11101010110011100011001100010000100000001111111111   0.52
```

**Identical for the first 9 episodes, then divergent; 34/50 outcomes agree overall.** The two rates
differ by 0.08, z = 0.80 against the two-sample binomial se of 0.100 -- statistically indistinguishable.

**Diagnosis.** The prefix match is the informative part: it shows the scene seeds line up episode by
episode and the policy is the same, so the copied loop is not mis-seeded. What it is not is *bitwise*
reproducible, and the structure of the divergence says why. Episode scenes are seeded independently,
but the policy's action noise comes from ONE torch generator consumed sequentially across the whole
evaluation. Episodes have different lengths, so the first episode whose length changes offsets the
generator stream for every episode after it -- which is exactly the observed pattern (9 clean, then
noise). The flip at episode 10 itself needs only a floating-point difference, and the parity job ran
under `--constraint=cc9.0` while the training run's evaluation ran on whatever GPU that job held.
Cross-GPU bitwise identity of a 400-step MuJoCo rollout driven by a flow-matching policy was never
achievable; my 20:50 bar implicitly assumed it was.

**So the pre-registered rule fires: nothing from `eval_checkpoint.py` is used yet.** I am not going to
argue my way past a bar I wrote. Instead the bar is replaced with one that tests what actually has to
be true, specified here BEFORE the retest runs:

> **Parity v2.** Evaluate the same checkpoint twice in the same job on the same GPU, 50 stoch episodes
> each. **Pass** if the two 50-character outcome strings are identical -- that proves the evaluation
> loop is deterministic given a fixed device, so the only source of difference from the recorded run is
> the device, and a 200-episode run of it is a clean larger sample of the same quantity. **Fail** if
> they differ, which would mean the loop has an uncontrolled source of randomness and no number from it
> can be used at any episode count.

Submitted as `e38-evalparity2` (RUNS lists the run twice; with one GPU the sbatch runs them
sequentially on it). ~20 min.

**What is still true regardless:** the recorded 50-episode numbers in `eval_summary.csv` are untouched
and remain the basis of every published robot number. The 200-episode sweep is an addition that only
happens if parity v2 passes.

**Second, separate finding worth keeping for the paper's methods section.** Because one generator
stream drives the whole evaluation, a single length change decorrelates every later episode. That makes
each 50-episode evaluation a noisier estimate than "50 independent episodes" suggests in the sense that
re-running it on different hardware gives a genuinely different draw -- it does not bias the estimate,
but it is the honest reason two evaluations of the same checkpoint can read 0.44 and 0.52. This is
exactly the noise the 200-episode sweep is meant to cut.

### 2026-12-25 22:55 -- parity v2 PASSES (exactly), 200-episode sweep launched

`e38-evalparity2` 5280756 evaluated `CoffeeSetupMug_k0_s0_b1q` twice on one GPU:

```
repeat 1  11101010100011010000001101111000001000011101100010   0.44
repeat 2  11101010100011010000001101111000001000011101100010   0.44
recorded  11101010100011010000001101111000001000011101100010   0.44
```

The two repeats are identical, which is what parity v2 asked for -- and both are identical to the
**recorded** training-time evaluation, episode for episode. So the re-evaluation loop is not merely
deterministic, it reproduces the original exactly when the hardware matches; the 22:25 failure was the
GPU, as diagnosed, and nothing else. The original bar is satisfied too, on the hardware where it can be.

**The sweep is launched**: `e38-eval200` 5289234, kempner_requeue, 4 GPUs, 5.5 h, `--requeue`.
33 evaluations at 200 episodes (~27 min each, ~15 GPU-hours, ~3.7 h on 4 GPUs), out
`.../exp38/eval200/eval200.csv`.

**Three choices made here, logged because the user did not state them:**

1. **28 runs, not 18.** The filter (q_bound 1, 300k env steps, checkpoint present) selects 28 runs
   across the five tasks (coffee 6, mixer 5, toaster 7, stove 4, kettle 6). My earlier "18" was wrong.
   The two no-gain tasks (TurnOffStove, TurnOnElectricKettle) are included: "these two tasks show no
   window at all" is part of the task-spread claim and deserves the same precision as the rest.
2. **One 200-episode unsteered baseline per task, shared by that task's runs**, instead of one per run.
   Steering is off in the base evaluation, so every run of a task is estimating the SAME quantity;
   pooling into one 200-episode estimate is both cheaper (saves ~6 GPU-hours) and less noisy than 28
   separate 50-episode ones. `robot_half_gain.py` currently uses each run's own base and will be
   adapted to the shared base, with the bootstrap resampling the shared base's 200 episodes once per
   replicate so the base noise is still carried. This is a change in the ESTIMATOR, not in the data;
   the 50-episode result stays in the log for comparison.
3. **The base re-evaluation is an independent draw, not a reproduction.** It covers the same 200 scene
   seeds, but its micro-randomization stream is seeded from the checkpoint's eval counter rather than
   from 0, so it will not match the recorded base episode for episode. That is what we want here --
   a larger sample of the same quantity.

Two small tooling changes, made before launch and both needed for a preemptible 4-GPU job:
`eval_checkpoint.py` now skips (run, mode) pairs already present in `--out`, so a requeued job resumes
instead of redoing ~4 GPU-hours; the sbatch writes the csv header once up front so 4 concurrent
processes cannot race to create it, and accepts `name:modes` entries so the base evaluations ride in
the same job. No run directory is written to by any of this.

### 2026-12-25 23:00 -- P17(b) unclipped coffee hit its wall-time; NOT continued (decision)

`e38-p17cof` 5079152 ended at the 20 h limit with the run at 551,492 of 600,000 env steps. Its last
four evaluations read 0.02 (401k), 0.00 (450k), 0.00 (501k), 0.00 (551k) -- 150k env steps of complete
failure after the critic diverged between 146k and 196k.

**Decision: do not continue it.** The remaining 49k steps cannot change what the run shows, and the
GPU is worth more to the 200-episode sweep. The claim it supports was already written from the
divergence, not from reaching 600k, and it is now stated with the evidence in
`report/paper/snippets/vla_setups.tex`: "it scored 0.00 at every evaluation from 401k to 551k
environment steps". The twin unclipped toaster run (`e38-p17toa2`) is still training and still stable,
which is the other half of the stability-not-gain argument.

### 2026-12-25 23:25 -- `robot_half_gain.py` prepared for the shared base; two analysis fixes

`e38-eval200` is still pending on priority, so this tick went into the analysis that will read it.

**1. `--source eval200` added**, with the shared-base estimator decided at 22:55: one 200-episode base
per task, resampled ONCE per bootstrap replicate so its noise is carried into every k rather than
averaged away. `--source summary` (default) is unchanged and still pairs each run with its own base.
**Parity: the refactor reproduces the recorded 50-episode table exactly** -- coffee +0.22 / 2.8 / 0.28
[0.14, 0.55], mixer +0.34 / 3.8 / 0.38 [0.27, 0.48], toaster +0.41 / 5.0 / 0.50 [0.35, 0.59] -- so the
new source is the only thing that will change the numbers.

**2. The "no window" tasks are now characterized correctly, and this is a real correction.** The script
used to print a half-gain point whenever the k=0 gain was positive by any margin, and I had been
striking those rows out by hand in the tables. It now bootstraps the k=0 gain itself first and says so
when that gain is not separable from zero:

```
TurnOffStove          +0.02   gain at k=0 CI [-0.14, +0.18]  -> no window to locate
TurnOnElectricKettle  +0.09   gain at k=0 CI [-0.03, +0.20]  -> no window to locate
```

The kettle row is the one that matters. I had been reporting it as "has a gain but never halves", which
reads as "the window extends past the measured k". The honest statement is weaker and different:
**steering this task at k=0 may not help at all**, so there is no window to place. The sweep's 200
episodes test exactly that; if the kettle gain survives at 200 episodes it becomes a late-window task,
and if it does not, it joins the stove as a task where the intervention simply does not work.

**3. The pairwise task comparison moved into the script** (`pairwise()`), out of the ad-hoc snippet I
ran at 20:20. It reproduces that snippet: coffee - mixer -0.082 [-0.280, +0.179], coffee - toaster
-0.205 [-0.418, +0.065], mixer - toaster -0.122 [-0.264, +0.035]. All three still contain zero, which
is why the cross-modality sentence is still unwritten and why the sweep is running.

### 2026-12-25 23:58 -- P17(a) unclipped toaster COMPLETED its 600k budget

`e38-p17toa2` 5085191 ended at the wall-time limit having reached 600,025 env steps -- the full budget.
Its last evaluations: 0.72 (501k), 0.84 (550k), **0.78 (600k)**. The critic never left the feasible
range.

So the unclipped pair is now complete and the two halves of it point in opposite directions:

| unclipped run | outcome |
|---|---|
| CoffeeSetupMug k=5 | critic diverged at 146-196k; 0.00 at every evaluation from 401k to 551k |
| PickPlaceToasterToCounter k=6 | stable throughout; 0.64 at 300k, 0.78 at 600k |

This is the cleanest form of the stability argument: the unmodified DSRL recipe is not worse than the
TD-clipped one where it is stable -- on the toaster it is BETTER (0.64 vs the clipped twin's 0.42 at
the matched 300k) -- and it is catastrophic where it is not. The clip buys stability, not performance.
`report/paper/snippets/vla_setups.tex` updated with the completed number and with an explicit note that
only the 300k comparison is matched, since the clipped twin was trained for 300k.

Neither run is continued or relaunched: both have answered their question.

Sweep status: `e38-eval200` 5289234 still pending but now scheduled (`SchedNodeList=holygpu8a15101`);
the ReqNodeNotAvail reason is the cluster's own down-node list, not my exclusions.

### 2026-12-26 00:30 -- sweep resubmitted on a wider GPU constraint

`e38-eval200` 5289234 sat pending 1.5 h: 4 GPUs with `--constraint=cc9.0` (H100/H200) on the
preemptible partition is a narrow target, and the cluster's down-node list made it narrower. Cancelled
my own never-started job and resubmitted as **5312278** with `--constraint="cc9.0|cc8.0"`, which adds
the A100 nodes. Nothing else changed (same 33 evaluations, same RUNS string, 4 GPUs, `--requeue`,
6 h).

**Why the GPU type does not matter here, and where it would.** The parity work established that an
evaluation reproduces exactly on matching hardware and gives a different-but-valid draw on different
hardware. The sweep's purpose is a larger independent sample of each checkpoint's success rate, so a
different draw is exactly what it is collecting; the estimand does not depend on the device. It would
matter if I were trying to reproduce a recorded evaluation episode-for-episode, which is what the
parity job did -- and that one correctly asked for a single GPU and got its answer.

A100-40GB is enough: these checkpoints were TRAINED one-per-GPU on A100-40GB nodes, and evaluation is
the lighter half of that workload (no replay buffer, no critic updates).

### 2026-12-26 01:00 -- preempted on requeue; moved to the non-preemptible partition

`e38-eval200` 5312278 got a node at 00:50, launched its four base evaluations, and was preempted at
00:54. No evaluation had finished, so nothing was written and nothing was lost beyond the four minutes.

**Moved to `kempner` (non-preemptible) as `e38-eval200k` 5319034**, 4 GPUs, 8 h, same 33 evaluations.
The rulebook already says important evaluations belong on a non-preemptible partition and this is one:
it is the evaluation the per-task window claim rests on, each unit of work is ~27 minutes, and a 4-hour
job on a preemptible partition is likely to be interrupted several times. The resume logic I added at
22:55 makes interruption survivable rather than free -- an interrupted evaluation still restarts from
its beginning -- so paying for non-preemptible time is the cheaper option here, not the more cautious
one. `kempner` is all A100-40GB, which the 00:30 entry already established is sufficient.

Requeue remains the right home for the exploratory work; it was the wrong home for this.

### 2026-12-26 04:10 -- first complete task at 200 episodes: the interval does tighten

12 of 33 evaluations done; CoffeeSetupMug is the first task with all 6 runs scored, so it can be read.

| source | gain at k=0 | half-gain k | as k/K | 95% CI | CI width |
|---|---|---|---|---|---|
| 50-episode (recorded) | +0.22 | 2.8 | 0.28 | [0.14, 0.55] | 0.41 |
| **200-episode (shared base)** | +0.20 | **1.9** | **0.19** | **[0.12, 0.30]** | **0.18** |

The interval is 44 % of its former width -- better than the halving I costed the sweep on, because the
shared 200-episode base also removes the per-run base noise. The point estimate moved from 0.28 to 0.19
and the old interval contains the new one, so this is a sharpening, not a disagreement. Gain by k at
200 episodes: k0 +0.20, k3 +0.04, k5 -0.02, k8 -0.11 -- steering this task is worth something only at
the very first flow step, and is actively harmful by k=8.

**What to watch, stated now so it is not a post-hoc story.** The whole point of the sweep is the
between-task comparison. If PickPlaceToasterToCounter holds near its 50-episode 0.50 with a similarly
tightened interval, the coffee-toaster difference would be about -0.31 with a width near 0.25 and would
exclude zero -- which is the sentence the paper needs. If instead the toaster estimate also moves
toward the early end, the tasks converge and the honest conclusion is that the window is at the same
place in all three, with the 50-episode spread having been noise. **Both outcomes are publishable and I
am not committed to either**; the toaster runs are in the queue behind the mixer ones.

Tooling: `robot_half_gain.py --source eval200` now skips a task whose runs are not all scored yet
(`expected_runs()` compares against the matched-recipe filter), printing "incomplete: m of n runs
scored" instead of a curve built from whichever k values happen to have finished. Reading a partial
sweep as if it were finished is the obvious way to fool oneself here.

### 2026-12-26 04:40 -- two tasks complete, and the first between-task difference that excludes zero

17 of 33 evaluations done; OpenStandMixerHead has joined CoffeeSetupMug.

| task | source | gain at k=0 | half-gain k/K | 95% CI |
|---|---|---|---|---|
| CoffeeSetupMug | 50 ep | +0.22 | 0.28 | [0.14, 0.55] |
| CoffeeSetupMug | **200 ep** | +0.20 | **0.19** | **[0.12, 0.30]** |
| OpenStandMixerHead | 50 ep | +0.34 | 0.38 | [0.27, 0.48] |
| OpenStandMixerHead | **200 ep** | +0.24 | **0.44** | **[0.33, 0.49]** |

**CoffeeSetupMug - OpenStandMixerHead = -0.233 [-0.335, -0.086], excludes 0.** At 50 episodes the same
pair was -0.082 [-0.280, +0.183] and contained zero. **This is the first between-task difference in the
robot data that separates**, and it is the thing the sweep was run to find out.

The shapes behind the number are different in the way the statistic claims: coffee falls off a cliff
(k0 +0.20, k3 +0.04, k5 -0.02, k8 -0.11 -- useful at the first flow step and harmful by the eighth)
while the mixer decays slowly (k0 +0.24, k3 +0.19, k4 +0.15, k5 +0.06 -- still positive at the halfway
point of the chain).

**Three cautions, recorded before the remaining tasks land.**

1. **Two of five tasks is not the claim.** The paper's sentence is about the spread across tasks, and
   PickPlaceToasterToCounter -- the one the 50-episode data put latest, at 0.50 -- has not been scored
   yet. Its seven runs are in the queue. The claim is not written until all five are in.
2. **Both point estimates moved, not just the intervals.** Coffee went 0.28 -> 0.19 and the mixer
   0.38 -> 0.44, each within its old interval, and the gap grew from -0.082 to -0.233 as a result. That
   is what re-estimating a noisy quantity with four times the data looks like, and the 200-episode
   numbers are the better ones -- but it does mean the separation comes partly from the estimates
   moving apart and not only from the intervals shrinking. The honest framing is "the 50-episode data
   could not tell these tasks apart and the 200-episode data can", not "the difference grew".
3. **The k grids are not identical across tasks** (coffee 0/3/5/8, mixer 0/3/4/5), so the half-gain
   point is interpolated over different spacings. This was true of the 50-episode reading too and is
   not introduced here, but it belongs in the methods paragraph rather than being discovered by a
   reviewer.

The mixer's gain at k=0 also dropped from +0.34 to +0.24, which matters for a different sentence: the
size of the steering benefit on this task was overstated by the 50-episode evaluation. Any number
quoted from the old evaluations should be re-checked against the sweep before it goes in the paper.

### 2026-12-26 05:15 -- sweep pace, and the duplicate-row failure mode

16 of 33 evaluations in 4.0 h. The per-evaluation cost varies far more than I assumed: 1,185 s to
3,780 s, mean 2,532 s. The spread is the episode length -- a task the policy fails on runs to the step
limit, so the WORST checkpoints are the slowest to evaluate. The mixer (success 0.73-0.92) evaluates in
~25 min; coffee at k=5 and k=8 (success 0.17-0.27) takes 52 min.

Remaining: 17 evaluations, 5 waves, ~3.5 h against 4.0 h of walltime left. It should fit, but if the
remaining tasks run at the slow end it will not. **If it times out I will submit a continuation rather
than anything cleverer**: the job skips evaluations already in the csv, so a continuation costs only the
queue wait, and partitioning the remaining runs across two concurrent jobs risks both starting the same
evaluation (the skip check runs once, at process start).

That risk pointed at a real defect in the loader, now fixed. `load_eval200` appended one entry per csv
row, so a requeued or continued job that re-wrote a row would have counted that run twice -- silently
weighting it double in its k's average -- and a second `base` row for the same run would have aborted
the analysis outright with "more than one base evaluation". It now keeps **one row per (run, mode),
last wins**, which is the correct reading of an append-only csv that a resume can touch twice. The
error message for a genuine ambiguity (base rows from two DIFFERENT runs of a task) is kept, because
that one really is unresolvable. Numbers unchanged on the current data: coffee 0.19 [0.12, 0.30],
mixer 0.44 [0.33, 0.49].

### 2026-12-26 07:20 -- three tasks complete: the window DOES differ by task, but not as an ordering of three

PickPlaceToasterToCounter finished (24 of 33 evaluations done).

| task | 50-ep half-gain k/K | **200-ep** | 95% CI | gain at k=0 |
|---|---|---|---|---|
| CoffeeSetupMug | 0.28 [0.14, 0.55] | **0.19** | [0.12, 0.30] | +0.20 |
| OpenStandMixerHead | 0.38 [0.27, 0.48] | **0.44** | [0.33, 0.49] | +0.24 |
| PickPlaceToasterToCounter | 0.50 [0.35, 0.59] | **0.46** | [0.38, 0.54] | +0.41 |

Pairwise differences:

- coffee - mixer: **-0.236** [-0.333, -0.099] excludes 0
- coffee - toaster: **-0.267** [-0.371, -0.132] excludes 0
- mixer - toaster: -0.032 [-0.147, +0.068] **contains 0**

**The honest shape of this result is two groups, not three points.** CoffeeSetupMug's window closes
early and separates cleanly from both others; the mixer and the toaster are indistinguishable from each
other. The 50-episode reading suggested a graded ordering 0.28 < 0.38 < 0.50 and I was watching for
whether it would survive -- it half did. "Window position varies by task within one policy, by about a
quarter of the chain" is supported. "Tasks order themselves along a continuum" is not, on three tasks.

This is the robot half of the paper's cross-modality claim, and it now matches the image side in kind:
in images the task term was the LARGER of the two in the additive decomposition (spread 0.305 against
the model's 0.224), and here, within a single policy, task moves the window by 0.27 of the chain.

Remaining: TurnOffStove and TurnOnElectricKettle, 9 evaluations, both expected to show no window at all
(their k=0 gains were not separable from zero at 50 episodes). The 200-episode data will say whether
that is a real absence or was noise -- it is the one way the picture could still change, since a kettle
window at the late end would turn the two groups into three points after all.

Continuation queued before the first job runs out: `e38-eval200b` 5367657, `--dependency=afterany:5319034`,
4 GPUs, 4 h, the 10 stove/kettle runs. 9 evaluations remain against 1.8 h of walltime at ~42 min a wave,
so the first job will not finish them; queuing the continuation now removes the queue wait instead of
discovering the shortfall at the timeout. It skips whatever the first job does manage to finish.

### 2026-12-26 07:50 -- TurnOffStove: steering does not help, and now we can say how much it does not help

28 of 33. TurnOffStove is complete and its k=0 gain is **-0.05**, where the 50-episode reading was +0.02.

| source | gain at k=0 | 95% CI | width |
|---|---|---|---|
| 50-episode | +0.02 | [-0.14, +0.18] | 0.32 |
| **200-episode** | **-0.05** | **[-0.11, +0.02]** | **0.13** |

The point estimate changed sign, but that is not the finding -- it was never separable from zero and it
still is not. **The finding is the upper end: the benefit of steering this task is at most +0.02.** The
50-episode interval permitted a gain as large as +0.18, which is a real effect by this paper's
standards; the 200-episode interval rules that out. "We could not detect a benefit" has become "there
is no benefit worth having", which is a claim rather than an absence of one. Gains by step are flat and
tiny throughout (-0.05, -0.01, +0.00, +0.01), so there is no window at any step, not merely no window
early.

**Script change, and why it is not cosmetic.** The analysis used to short-circuit on a non-positive
k=0 gain and print "no positive gain at k=0" with no interval, so a task where steering genuinely HURTS
and a task where it simply does nothing produced the same output line. Those are different claims and
only the interval separates them. The bootstrap now runs regardless of the point estimate's sign and
the line reports either "steering at k=0 HURTS" (upper bound below zero) or "not distinguishable from
0", with the interval either way. TurnOffStove lands in the second case.

Verified unchanged: the 50-episode table is identical to its recorded values (coffee 0.28 [0.14, 0.55],
mixer 0.38 [0.27, 0.48], toaster 0.50 [0.35, 0.59]). The 200-episode pairwise differences moved in the
third decimal (-0.236 -> -0.234, -0.267 -> -0.268) because the bootstrap now draws the k=0 gain on every
replicate and the shared random stream advances differently; the intervals and verdicts are unchanged.

Remaining: TurnOnElectricKettle, 5 evaluations. The first job has ~1.3 h of walltime and may finish
them; the continuation 5367657 is queued behind it either way.

### 2026-12-26 08:55 -- SWEEP COMPLETE (33/33): four behaviours across five tasks

| task | runs | gain at k=0 | half-gain k/K | 95% CI | shape |
|---|---|---|---|---|---|
| CoffeeSetupMug | 6 | +0.20 | **0.19** | [0.12, 0.30] | early window, steep decay |
| OpenStandMixerHead | 5 | +0.24 | **0.44** | [0.33, 0.49] | late window |
| PickPlaceToasterToCounter | 7 | +0.41 | **0.46** | [0.38, 0.54] | late window |
| TurnOffStove | 4 | -0.05 [-0.11, +0.02] | -- | -- | no gain at all |
| TurnOnElectricKettle | 6 | +0.08 [+0.01, +0.15] | -- | -- | real gain, FLAT in k |

Pairwise: coffee - mixer **-0.234** [-0.335, -0.102] and coffee - toaster **-0.269** [-0.372, -0.133]
both exclude zero; mixer - toaster -0.035 [-0.147, +0.062] does not.

**The kettle is the interesting one and it nearly fooled me.** Its gains by step read +0.08, +0.09,
+0.10, +0.12 -- monotonically rising, which would have been a striking result (a task where intervening
LATER is better, the opposite of everything else). It is not significant: k6 - k0 = +0.04 [-0.04,
+0.11]. What IS now significant is the gain itself, +0.08 [+0.01, +0.15], where the 50-episode interval
[-0.03, +0.20] could not separate it from zero. So the honest reading is a fourth behaviour: **a small
but real benefit that does not depend on when you intervene.**

I added the trend test to the "never halves" branch rather than eyeballing the four numbers, and it
reports "RISES / falls / is flat in k" with the interval. Had I read that row by eye I would have
written the rising-window claim; the test is the only reason I did not.

**What the robot side supports, stated at the strength the data allows:**

1. Within ONE policy, the intervention window's position depends on the task, by about a quarter of
   the chain (coffee against both late tasks, both intervals excluding zero).
2. It is not a continuum over these five tasks: two tasks are indistinguishable from each other, one
   has no gain to time, and one has a gain whose timing does not matter.
3. So "steer early" is not a universal prescription even within a single policy and a single
   benchmark. On one task it is right, on two it costs you, on one it is irrelevant and on one there
   is nothing to steer.

That last point is the paper's robot contribution and it is sharper than what we had at 50 episodes,
where no pair separated and the honest summary was "we cannot tell".

The continuation job 5367657 was cancelled: the first job finished all 33 evaluations within its
walltime after all, so the continuation had nothing to do and was holding 4 GPUs to discover that.

### 2026-12-26 09:30 -- robot result written up; both 600k runs given continuations

`report/paper/snippets/vla_task_window.tex` written from the completed sweep: the table, the pairwise
differences, the two no-window tasks with their intervals, the provenance (parity check, shared
baseline, why 200 episodes) and proposed text. Listed in `MERGE.md`. The in-file comments carry the
three things most likely to be lost in a rewrite: two groups and not an ordering, the kettle's rise is
not significant, and the mixer's k=0 gain changed with the re-evaluation so older numbers must be
re-checked.

**Scheduling.** Both clipped 600k runs are at ~550k with 1.2 h of walltime and need ~1.5 h. The toaster
already had a continuation queued (5207365); the coffee run did not, so I queued `e38-p19cof-c2`
5391685 (`afterany:5195568`, 1 GPU, 3 h). Both continuations' `EXTRA` was checked against the runs'
`run_info.json` -- `--q_bound 1 --action_magnitude 1 --total_env_steps 600000` -- because resume hard-fails
on a configuration mismatch, and a hard failure at 09:00 on a dependency is a wasted queue slot rather
than a corrupted run. Finishing these two matters for one specific comparison: the unclipped controls
both reached 600k, so the clipped twins have to reach it as well for the clip's stability argument to
rest on matched budgets rather than on 300k against 600k.

## 2026-12-26 11:40 — clipped-vs-unclipped at a MATCHED 600k budget (COMPLETE)

Both clipped 600k continuations (`e38-p19toa-c2` 5207365, `e38-p19cof-c2` 5391685) finished their full budget
and wrote final stochastic + deterministic evaluations. The matched comparison (pi0.5, RoboCasa, DSRL at step k,
50-episode in-run evaluations, seed as named) is now:

| task | k | unclipped (q_bound 0, action_magnitude 2.5) | clipped b1q (q_bound 1, action_magnitude 1) |
|---|---|---|---|
| PickPlaceToasterToCounter | 6 | **0.78** @ 600,025 steps | 0.58 stoch / 0.56 det @ 603,252 steps |
| CoffeeSetupMug | 5 | **0.00** @ 551,492 (diverged; 0.00 at 401k/450k/501k/551k) | 0.36 stoch / 0.46 det @ 600,277 steps |

The unclipped coffee run's job hit walltime at 551k and was deliberately not continued (09:30 entry): it had
scored 0.00 at four consecutive evaluations, so the extra 50k steps cannot change the reading.
The unclipped runs carry no `det` rows (their eval_det cadence did not land a deterministic pass at the end);
the stochastic column is the matched one.

**Verdict unchanged, now on matched budgets.** The TD-target clip is a stability fix, not a gain: where the
unmodified recipe is stable it still beats its clipped twin at equal budget (0.78 vs 0.58), and where it
diverges the clip is the difference between a usable run and a dead one (0.36 vs 0.00). This is exactly the
rule "a modification is kept only if it beats the unmodified recipe" applied honestly — the clip does NOT beat
it, and the paper reports it as a stability fix with the unclipped divergence shown.

Obsolete claim removed: `report/paper/snippets/vla_setups.tex` said "(the clipped twin was trained for 300k,
so only the 300k comparison is matched)". Replaced with the 600k numbers above and the note that each clipped
twin was continued to 600k and evaluated there.

Queue: both continuations have left the queue. No exp38 jobs remain.

### 2026-12-26 12:10 — W1 PREDICTION: the robot window, noise level vs chain fraction (the discriminating test)

**Project / method / model, stated in full.** Steering-timing project (ICML draft "Intervention Timing in Diffusion
and Flow Models"). Model: pi0.5, RoboCasa365 checkpoint, a flow-matching VLA sampled with K = 10 Euler steps.
Question: when along the denoising chain can an intervention still change what the robot does? The measurement is
the training-free **control authority** O(k) = vz(k)/vz(0): how much of the executed action chunk's variance is
still produced by noise injected at step k (`scripts/exp38/control_authority.py`).

**Why this experiment exists.** The 12-23 05:50 / 06:18 entries (F1, F2) varied the number of sampler steps
K in {5, 10, 20} and concluded "the window belongs to the noise level t, not to the discretization". That
excludes the *step index*, which is a real result, but it does **not** separate the two surviving hypotheses:
with a uniform Euler grid, t = 1 − k/K exactly, so "a fixed noise level" and "a fixed chain fraction" make
*identical* predictions under any change of K. This is the same degeneracy that A10 had on the image side
(10:00 entry in exp_32), where it took a change of the *schedule shape* (A16, the SD3.5 shift) to tell them
apart. Nothing in the robot data has yet done that, so our robot prescription ("steer while t > ~.55") currently
rests on a test that cannot support it.

**The knob.** Replace the uniform Euler grid with a shifted one, the standard flow-matching inference
reparameterization SD3.5 ships by default: with u_j = 1 − j/K, t_j = s·u_j / (1 + (s−1)·u_j). s = 1 is exactly
today's grid; s = 3 spends more steps at high noise. The checkpoint, the states, the injected-noise
parameterization (lowfreq, 3 DCT modes) and the probe are otherwise unchanged; only the sampler's time grid moves.
Rollouts that generate the probe states keep the policy's own uniform K = 10, so every variant sees the same states.

**Falsifiable prediction (written before the code is run).** On PickPlaceToasterToCounter, shift 1 gives
t(O = .5) = .55 (executed chunk, 30 states, F1 table). At s = 3 the same chain fraction f = .45 sits at
t = 3(.55)/(1 + 2(.55)) = **.786**. So:

| hypothesis | predicted t(O = .5) at shift 3 | predicted step of 10 |
|---|---|---|
| H_noise: the window is a noise level | **.55 ± .10** | ~6.0 |
| H_fraction: the window is a chain fraction | **.79 ± .10** | ~4.5 |

The two differ by .24, well outside the ±.13 discretization drift F1/F2 already measured. Decision rule:
- t(O=.5) at s=3 within .10 of .55 and more than .14 from .79 → **H_noise holds, H_fraction falsified**;
- within .10 of .79 and more than .14 from .55 → **H_fraction holds, H_noise falsified**;
- anything else (between, or outside both) → **neither**, and the paper says the window is a noise level only up
  to a schedule-dependent drift, with this number as its size. I will report whichever of the three occurs.

Second task, OpenStandMixerHead, as the replication: shift 1 gives t(O=.5) = .64, so H_fraction predicts
3(.64)/(1+2(.64)) = .84 and H_noise .64.

**What rides on it.** If H_noise holds in the robot modality too, the paper gets one cross-modality statement
("a model's steering window is a noise level; it transfers across discretizations and schedules and must be
measured once per model") resting on the same discriminating test in both modalities, instead of one modality's
test being degenerate. If it fails, the robot prescription becomes "a chain fraction", and the two modalities
genuinely differ — which is also a result, and one we would otherwise have published the wrong way round.

**Cost.** Training-free: ~1 GPU-h per (task, shift). Two tasks, one shift, plus a sampler gate = one 1-GPU job.

### 2026-12-26 12:35 — W1 implemented, gated and submitted

**Code.** Three small, additive changes; the default path is untouched by construction.
- `adsrl_pi0/sampler.py`: new `shifted_times(K, shift)` and a `shift` argument on `steered_sample_actions`
  (also a `Sampler.shift` attribute, static-jitted). **`shift == 1.0` keeps the original `while_loop`
  verbatim**, so every earlier run, every training job and every evaluation is bit-for-bit unaffected; the
  shifted grid is a separate `fori_loop` branch reached only when a caller asks for it.
- `scripts/exp38/control_authority.py`: `--shift`, applied to the probe sampler only and reset afterwards. The
  rollouts that generate the states keep the policy's own uniform K = 10, so the shifted and unshifted probes
  see the SAME 30 states (10 seeds x chunks 0/15/30, the defaults the existing runs used).
- `scripts/exp38/factor_summary.py`: variants now carry their shift, t comes from the grid rather than
  `1 - k/K`, and a verdict line applies the 12:10 decision rule. **Parity check on the refactor**: it
  reproduces the recorded F1 numbers exactly (toaster K10 .546, K5 .493, K20 .563 vs the .55 / .49 / .56 in
  the 12-23 table).

**Gate before the probe** (`scripts/exp38/w1_gate.py`, runs first inside the job; the probes do not start if it
fails): G1 the grid matches the closed form at shift 1 and 3; G2 the new code path at shift 1 + 1e-7 reproduces
the untouched uniform path (max |d| < 1e-4) -- i.e. the arithmetic, not only the default, is the old one;
G3 shift 3 actually changes the sampled chunk (mean |d| > 1e-3, the "knob is not a no-op" check that A16 needed
on the image side); G4 everything finite, steered and unsteered.

**Submitted:** `e38-w1shift` = job **5417429** (kempner_requeue, 1 GPU `cc9.0|cc8.0`, 8 CPUs, 3 h,
TASKS `PickPlaceToasterToCounter;OpenStandMixerHead`, SHIFT 3.0, TAG shift3). Requeue-safe: finished states are
skipped and the gate records a pass file. Steering jobs: 1 of 6.

**Not launched yet, and why.** The expensive half of W1 -- DSRL *training* at shift 3, which asks whether the
learnable window moves with the authority window -- waits for this probe. If authority turns out to follow the
noise level, the DSRL runs have a sharp pre-registered target (k ~ 6 of 10 instead of ~ 4); if it follows the
fraction, they would be testing nothing new. Spending five GPU-days before a one-GPU-hour measurement that
picks the target would be the wrong order.

### 2026-12-26 12:20 — W1 GATE FAILED as written; diagnosed; the bar is replaced BEFORE the retest

Job 5417429 ran the gate and stopped there (as designed: no probe was launched, so no number was produced
under an unvalidated sampler). Result:

```
G1 s=1 / s=3 grids vs closed form: 0.00e+00 PASS
G2 shifted path at shift 1+1e-7 vs uniform path: max |d| = 6.475e-03   FAIL (bar: < 1e-4)
G3 shift 3 vs shift 1 (k=4): mean |d| = 1.478e-02                      PASS
G4 finite, steered and unsteered: True                                 PASS
G4 |a| mean: uniform 0.1066, shift3 steered 0.1069, shift3 unsteered 0.0978
```

**Diagnosis.** G2 compares two *separate jit compilations* (shift is a static argument) of a bf16 VLA forward
run ten times in sequence. Different fusions and layouts in bf16 give relative differences of order 1e-2 per
op, so 6.5e-3 absolute on a chunk whose values are ~0.1 is within what two compilations of the *same*
arithmetic can produce. The bar assumed float32-style reproducibility, which this model does not have.

**I am not relaxing the threshold to make it pass.** A bar that fails is not evidence of correctness at a
looser bar. Instead the bar is replaced with one that tests the property the experiment actually depends on,
and it is written here before it is run:

- **G2 (new): measure the injected noise level directly.** Steering at step k re-noises to
  x_k = t_k w + (1 - t_k) a_hat, and a_hat depends only on the pre-k trajectory, which does not depend on w.
  So with two draws w1, w2 from the same x_T, t_k is recoverable with no reference implementation at all:
      t_hat = <x_k(w1) - x_k(w2), w1 - w2> / ||w1 - w2||^2.
  Requirement: |t_hat - grid[k]| < 1e-3 for k in {2, 4, 6, 8}, at shift 1 (grid = 1 - k/K) and at shift 3
  (grid = .9231, .8182, .6667, .4286). This is immune to compilation noise -- the two samples share one
  compiled function -- and it proves the shifted sampler injects at exactly the intended noise level, which is
  the single property W1 rests on. Failure at either shift means the code is wrong, and the probe does not run.
- **G2b (diagnostic, not a bar): the compilation noise floor.** The same comparison as the old G2 but between
  two shifts that are numerically the same grid (1+1e-7 vs 1+2e-7), hence the same arithmetic in two
  compilations. Reported next to the old G2's 6.475e-3 so the diagnosis is checkable rather than asserted.
- G1, G3, G4 are unchanged and already passed.

**Resubmitted:** `e38-w1shift2` = job **5422329**, same script and settings (kempner_requeue, 1 GPU, 3 h,
toaster + mixer, shift 3). The new G2 runs the trajectory-returning sampler, so it also exercises the shifted
path's `return_trajectory` branch. Steering jobs: 1 of 6.

### 2026-12-26 12:45 — W1 GATE PASSES, and the toaster VERDICT: H_noise holds, H_fraction FALSIFIED

**Gate (job 5422329).** All bars pass, and the new G2 is exact:

```
G2 shift 1.0  k=2/4/6/8: t_hat = .800000 / .600000 / .400000 / .200000, |d| <= 1.1e-07  PASS
G2 shift 3.0  k=2/4/6/8: t_hat = .923077 / .818182 / .666667 / .428571, |d| <= 2.4e-08  PASS
G2b compilation noise floor: grid(1+1e-7) vs grid(1+2e-7) max |d| = 3.906e-03;
    uniform vs grid(1+1e-7) max |d| = 1.323e-02                                      (diagnostic)
G3 shift 3 vs shift 1 (k=4): mean |d| = 1.457e-02   PASS      G4 finite  PASS      GATE PASS
```

The 12:20 diagnosis is confirmed by its own control rather than asserted: **two compilations of the same
grid differ by 3.9e-3**, the same order as the 6.5e-3 the old bar called a failure, while the injected noise
level itself is right to 1e-8 at both shifts. The old bar was measuring bf16 recompilation noise.

**Toaster verdict** (30 states, the same states as every other variant; `factor_summary.py`):

| variant | t(O = .5), executed | t(O = .5), whole chunk | step of 10 at the midpoint |
|---|---|---|---|
| K10 shift 1 (the policy's own grid) | .546 | .607 | 4.5 |
| **K10 shift 3** | **.587** | **.636** | **6.3** |
| H_noise predicted | .546 ± .10 | .607 ± .10 | — |
| H_fraction predicted | .783 ± .10 | .823 ± .10 | 4.5 |

Measured .587 against .546 (|d| = .041, inside the ±.10 band) and .783 (|d| = .196, outside the .14 line).
Both columns agree. By the 12:10 decision rule: **H_noise holds, H_fraction is falsified.**

**What this now licenses, and what it does not.**
- The window moved by **1.8 steps in the index** (4.5 -> 6.3 of 10) while staying within .04 of the same
  noise level. The prescription "steer while t is above about .55" is now supported by a test that could have
  refuted it; "steer the first 45 % of the chain" is refuted by the same test. The robot modality now rests
  on the same discriminating evidence as the image modality (A16), and the earlier K-sweep (F1/F2) is
  correctly described as excluding the step index only.
- The residual drift is **+.041** (executed) / **+.029** (whole chunk), the same direction and about the same
  size as the K = 5 -> 20 drift (+.07 / +.08): coarser spacing at high noise closes the window slightly later
  in t. So the honest statement is "a noise level up to a modest schedule drift (<= .07 in t over a 3x change
  of shift and a 4x change of step count)", not "exactly a noise level".
- It does not yet say the *learnable* window follows: authority is the mechanism, DSRL gain is the outcome.
  That is W2, and it now has a sharp pre-registered target (see the next entry).

Mixer (the replication) is still running: 17 of 30 states at 12:40.

**Replication launched:** `e38-w1shift3` = job **5428753** (kempner_requeue, 1 GPU, 3 h): the same shift-3
probe on the three remaining RoboCasa tasks that have a shift-1 authority profile -- CoffeeSetupMug,
TurnOnElectricKettle, PickPlaceCounterToStove -- so W1 is a five-task result rather than a two-task one. The
gate is skipped (it passed; the pass file is in logs/exp38). Steering jobs: 2 of 6.

W2 (DSRL *training* at shift 3, the outcome test) is deliberately not launched this tick: the mixer
replication lands within the hour, and four 20-hour runs should not start before the cheap replication of the
result they are built on. The trainer also needs its own one-line `--shift` pass-through, which is written
next tick while the mixer finishes.

### 2026-12-26 13:15 — W1 on three more tasks, and the W2 PREDICTION (written before launch)

**W1 so far** (executed chunk; "excluded" = more than .14 from the prediction, the 12:10 rule):

| task | shift 1 | **shift 3** | H_noise | H_fraction | verdict |
|---|---|---|---|---|---|
| PickPlaceToasterToCounter | .546 | **.587** | .546 (d .041) | .783 (d .196) | H_noise; H_fraction falsified |
| CoffeeSetupMug | .633 | **.666** | .633 (d .033) | .838 (d .172) | H_noise; H_fraction falsified |
| OpenStandMixerHead | .643 | **.714** | .643 (d .071) | .844 (d .130) | consistent with H_noise; H_fraction NOT excluded |

The mixer is inside the H_noise band but misses the exclusion margin for H_fraction by .01. Two things are worth
saying about it rather than rounding it up into the other two:
- its window sits at a higher noise level, where the shift map compresses, so the two hypotheses are only .20
  apart there against .24 on the toaster: **the test has less power on that task**, by construction;
- it is also the task with the largest step-count drift (K5 -> K20: +.13 vs the toaster's +.07), and its shift
  drift (+.071) is the same size and direction. One task-specific drift explains both.

Whole-chunk column: toaster .636 vs .607 / .823 (same verdict), mixer .792 vs .741 / .895 (same picture).
Coffee's shift-1 probe predates the `vz_all` column, so it has the executed column only.
Kettle and stove are running in job 5428753.

**W2 prediction (the outcome test).** Authority is the mechanism; the question the paper actually makes a claim
about is whether the *learnable* window -- where DSRL still extracts a gain -- moves with it. Same task
(PickPlaceToasterToCounter), same recipe (b1q: `--q_bound 1 --action_magnitude 1`), seed 0, 300k env steps,
shift 3. The shift-1 reference (200-episode sweep, 08:55 entry): gains +0.41 / +0.27 / +0.16 / +0.12 at
k = 0 / 4 / 5 / 6, i.e. normalized 1.00 / .66 / .39 / .29, half-gain at k ~ 4.6 (t ~ .54).

Reading those SAME ratios at the shift-3 noise levels (t = .818 at k4, .667 at k6, .4286 at k8):

| k at shift 3 | t_k | H_noise: gain / gain(k0) | H_fraction: gain / gain(k0) |
|---|---|---|---|
| 4 | .818 | ~.85 | .66 |
| **6** | **.667** | **~.72** | **.29** |
| **8** | **.4286** | **~.32** | **~.10** |

Runs launched: **k = 0, 6, 8** (k4 is skipped: the two hypotheses are only .19 apart there, so it buys the
least per GPU-day). k0 is the reference gain *under the shifted schedule* and also records what the shifted
sampler does to the unsteered policy.

**Decision rule, fixed now.** On the final 200-episode evaluation, normalized gain at k6:
- > .50 and nearer .72 than .29 -> the learnable window follows the noise level (H_noise);
- < .50 and nearer .29 -> it follows the chain fraction (H_fraction), and authority and learnability come apart;
- otherwise -> neither, reported as the measured ratio with its interval.
k8 is the secondary check (same rule at .32 vs .10, threshold .21).
**Caveat recorded in advance:** if the shift-3 k0 gain comes out below +0.20 (half the shift-1 gain), the
ratio test is weak and I will report absolute gains and say the test was underpowered, not stretch it.

**Code.** `train_adsrl_gr00t.py` gains `--shift` (default 1.0, pi0.5 only; GR00T raises). Default-valued new
options are already handled by the trainer's resume check ("options added after a run started must be at their
default"), so every existing run still resumes.

**W2 submitted:** `e38-w2k0` **5433525**, `e38-w2k6` **5433531**, `e38-w2k8` **5433534** (kempner_requeue,
1 GPU each, 20 h, `RUNS PickPlaceToasterToCounter|k|0`, `EXTRA --q_bound 1 --action_magnitude 1 --shift 3.0`,
`SUFFIX _w2s3`). One run per GPU rather than two, so each gets the full ~17k env steps/h and 300k fits inside
one walltime; if a run lands on a slower GPU it gets one dependent continuation (chain <= 3). Steering jobs:
4 of 6.

### 2026-12-26 13:45 — W1 COMPLETE (5 tasks) with a state bootstrap: the window is a noise level, to within +.05

All five probes finished (job 5428753 done). New stdlib script `scripts/exp38/w1_summary.py` bootstraps the
shift's effect over the states the two probes share (the same states by construction), 2,000 replicates:

| task | states | t(O=.5) own grid | t(O=.5) shifted | **delta** | 95% CI | H_fraction needs |
|---|---|---|---|---|---|---|
| PickPlaceToasterToCounter | 30 | .546 | .587 | **+.041** | [+.013, +.070] | +.237 |
| CoffeeSetupMug | 30 | .633 | .666 | **+.034** | [+.008, +.075] | +.205 |
| OpenStandMixerHead | 29 | .643 | .714 | **+.071** | [+.048, +.098] | +.201 |
| TurnOnElectricKettle | 30 | .561 | .636 | **+.075** | [+.029, +.114] | +.232 |
| PickPlaceCounterToStove | 30 | .604 | .629 | **+.024** | [+.005, +.054] | +.217 |
| **pooled (5 tasks)** | | | | **+.049** | **[+.021, +.082]** | **+.218** |

**Verdict, five tasks of five.** Every task's interval excludes the chain-fraction prediction by a wide
margin (the nearest is the mixer at +.098 against +.201), and the pooled interval misses it by more than
twice its own width. **The steering window of this policy is a noise level, not a position along the chain.**
In step-index terms the window moved by about two of ten steps (toaster 4.5 -> 6.3) while the noise level at
which it closes barely moved.

**And the residual is real, not noise.** Every interval also excludes zero, so the honest claim has two parts:
the window is a noise level *to within about +.05 in t*, and the small drift is systematic -- same sign in all
five tasks, same sign and size as the step-count drift measured in F1/F2 (+.07 / +.13 from K = 5 to 20).
Both are step density, not schedule shape: where the steps are fine, one injected draw replaces a smaller share
of the remaining stochasticity, so authority is lost at a slightly HIGHER t (earlier in the chain). The shift-3
grid is the finer one exactly where these windows sit (spacing .036-.057 near t = .9 against .1 uniform), and
K = 20 is finer than K = 5 everywhere, so both move the crossing up by a few hundredths. The paper should say "a noise level up
to a schedule drift of about .05, against the .22 a chain-fraction reading would require", which is a
quantitative statement rather than an invariance claim that the data do not support.

This also retires the overreach in the 12-23 05:50 entry: F1 excluded the step index, and only the shift test
excludes the chain fraction. The bootstrap above is what makes the mixer's "did not exclude by .01" result at
13:15 moot -- with the interval rather than the point estimate, the mixer excludes H_fraction too.

**Ops.** Steering jobs: 3 of 6 (the three W2 training runs, all started: k0 on holygpu8a19405, k6 on
holygpu8a19203, k8 on holygpu8a19302).

**Paper snippet written:** `report/paper/snippets/vla_noise_schedule.tex` (table `tab:vla_noise_schedule`,
proposed §5 text, four pre-written objections including why the first gate's bar was replaced), listed in
`MERGE.md` as a main-text item. It also carries the warning that the K-sweep must not be cited as evidence for
the noise level, with a pointer to the matching caveat in `image_stepcount.tex`.

### 2026-12-26 13:55 — W2 started, and the shifted sampler does not cost the policy anything

Rate: 8,236 env steps in 0.473 wall-h = **17.4k steps/h**, so 300k lands in ~17.2 h, inside the 20 h walltime;
no continuation needed unless a run is preempted.

**Base policy under the shifted grid** (step-0 evaluation of each run, unsteered, 50 episodes each):

| run | base success |
|---|---|
| k0_s0_w2s3 | 0.46 |
| k6_s0_w2s3 | 0.34 |
| k8_s0_w2s3 | 0.52 |
| **pooled (150 episodes)** | **0.44** |

The shift-1 reference base on the same task is **0.44**. So integrating the same ODE on a 3x-shifted grid
leaves pi0.5's success rate unchanged at 10 steps. Two consequences:
- the pre-registered caveat ("if the shifted schedule guts the base, the ratio test is underpowered") does not
  apply -- headroom is the same, and the W2 comparison is clean;
- it is a small result of its own for the appendix: the schedule reshaping is a genuine change to where the
  model spends its steps (authority at a given index moves by two steps) and yet costs the policy nothing,
  which is why it is a fair knob for this test rather than a handicap.

### 2026-12-26 14:20 — W1 figure, and a wording correction

`report/paper/Figures/michael_figures/24_w1_noise_schedule.{pdf,png}` (`scripts/exp38/fig_w1_shift.py`, rendered
in CPU jobs 5449120 / 5449321 -- no GPU needed, and the loop's rule against chaining overlap work inside requeue
jobs applies to the three training runs). Ten panels: the five tasks x the two readings of the same two probes.
The top row (authority vs noise level) has the two grids on top of each other; the bottom row (vs chain fraction)
separates them by about a fifth of the chain in every task. It is the whole result in one picture.
The first render put the second row's banner on the first row's axis label; the fix places both banners from the
laid-out axes rather than at fixed figure coordinates.

**Correction to the 13:45 entry (and the snippet).** I wrote that "coarser spacing at high noise closes the
window slightly later", which contradicts the same entry's own description of the shifted grid: shift 3 puts MORE
steps at high noise, so it is the FINER grid where these windows sit (spacing .036-.057 near t = .9, against .1
uniform). The mechanism runs the other way and now reads: finer steps mean one injected draw replaces a smaller
share of the remaining stochasticity, so authority is lost at a slightly HIGHER t. That also explains the
step-count drift with the same sign (K = 20 is finer than K = 5 everywhere, +.07 / +.13), which the earlier
wording did not. The numbers are unchanged; only the explanation of their sign was backwards.

### 2026-12-26 14:55 — the other half of the statement: WHICH noise level is per-policy (analysis, no new runs)

W1 says the window is a noise level. The companion question is whether that level is universal, and the data to
answer it already exist: the P-C uniform authority profiles (pi0.5 and SmolVLA on LIBERO / LIBERO-Plus, 40 states
each, with bootstrap intervals) plus today's five RoboCasa profiles. New stdlib script
`scripts/exp38/model_window_table.py`:

| policy / checkpoint | tasks | t* range | mean |
|---|---|---|---|
| pi0.5 RoboCasa365 | 5 | .546 - .643 | **.597** |
| pi0.5 LIBERO / LIBERO-Plus | 6 | .186 - .353 | **.249** |
| SmolVLA LIBERO-Plus | 4 | .519 - .563 | **.539** |

- **Same architecture, two checkpoints: .35 apart.** pi0.5 fine-tuned on RoboCasa365 keeps authority to a much
  higher noise level than the same architecture on LIBERO.
- **Same benchmark, same two tasks, two architectures: ~.3 apart.** On LIBERO-Plus goal_c296 and obj_r324,
  pi0.5 is at .325 / .199 and SmolVLA at .563 / .533. This comparison uses ONE script, one benchmark and one
  control loop, so it is free of the protocol caveat below.
- **Tasks within a checkpoint move it much less**: .04 (SmolVLA), .10 (RoboCasa), .17 (LIBERO).
- GR00T N1.5 is the limiting case, measured by exp35's different diagnostic: .35-.64 of its initial authority
  still present at its last of four steps, i.e. t* < .25, matching its flat DSRL k-curve. Reported in text, not
  in the table.

So the pair of statements for the paper is exactly the image pair (A16 + A17) in the other modality: **the unit
transfers, the threshold does not; measure the policy's own curve once, which costs no training and no reward.**

Caveats written into the snippet rather than left implicit: the LIBERO rows and the RoboCasa rows come from two
scripts (made to share one definition in P-C), and the two benchmarks' control loops execute different chunk
lengths (replan 5 of 50 vs query_freq 10), which is a confound for the RoboCasa-vs-LIBERO contrast but not for
the architecture contrast. Snippet: `report/paper/snippets/vla_model_window.tex`, in MERGE.md. It avoids
`\multirow`, which the draft's preamble does not load (checked).

### 2026-12-26 15:30 — cross-modality synthesis snippet (no new measurement, one common unit)

With W1 done, both modalities have now passed the experiment that identifies the unit (change the schedule's
shape, see whether the window stays put in noise), so every window we have measured can honestly be put on one
scale. `report/paper/snippets/cross_modality_window.tex`: the 18 image cells from `a17_logsnr_recode.py` plus
the three pi0.5 RoboCasa DSRL half-gain points converted the same way (uniform grid, t = 1 - f, logSNR =
2 log(f / (1 - f)); toaster -0.32 [-0.98, +0.32], mixer -0.48 [-1.42, -0.08], coffee -2.90 [-3.98, -1.69]).

What the table says, and what it does not:
- the windows span **about six nats** (+1.59 to -4.57), so there is no modality-independent "steer early" rule;
- the ordering is **by objective more than by model**: inverse problems close latest (-4.5 ADM, -2.6 DiT),
  diffuse aesthetic preference earliest (+1.59), learned preference rewards and robot task success between.
  A14's additive fit already put the objective spread (3.4 nats) above the model spread (2.4);
- the **robot points land inside the image range**, not beside it -- a policy steered toward task success behaves
  like an image model steered toward a learned preference reward;
- but there is **no constant to extract**: one checkpoint and one reward family still spread 2.5 nats across
  three tasks, so the per-policy, per-objective measurement stays the prescription.

Four caveats are written into the snippet, the important one being that the criterion is shared (half of the
k = 0 gain lost) while the measured quantity is not (an image reward vs a success rate), so the table compares
WHERE each halves and never the size of the gains.

**W2 interim, not readable yet:** at ~50k of 300k steps, k0 = .54 and k6 = .44 against the pooled base .44.
The shift-1 toaster k0 run was at .16 at the same point and finished at +0.41 over base, so early points on this
task carry no signal; the decision rule applies to the final 200-episode evaluation only.

### 2026-12-26 16:00 — W2 replication on a second task (prediction before launch), and one test I decided NOT to run

**Why a second task.** W1 was replicated on five tasks; the outcome test should not rest on one. The mixer is
the right second task: its window is mid-chain (half-gain f = .44, t = .56), which is where the shifted grid
separates the hypotheses most. Shift-1 reference (200 episodes): gains +0.24 / +0.19 / +0.15 / +0.06 at
k = 0 / 3 / 4 / 5, normalized 1.00 / .79 / .63 / .25.

| k at shift 3 | t_k | H_noise: gain / gain(k0) | H_fraction: gain / gain(k0) |
|---|---|---|---|
| **6** | **.667** | **~.74** (the shift-1 ratio at t = .667, i.e. k = 3.3) | **~.08** (the shift-1 ratio at k = 6) |

Runs: **OpenStandMixerHead k = 0 and k = 6, shift 3**, same recipe (b1q, seed 0, 300k). Decision rule as for the
toaster: normalized gain at k6 above .50 and nearer .74 -> H_noise; below .50 and nearer .08 -> H_fraction;
otherwise reported as the measured ratio with its interval. Power caveat recorded now: the mixer's k = 0 gain is
+0.24 against the toaster's +0.41, so its ratio is measured on a smaller base and its interval will be wider.

**The test I decided against, with the reason.** The natural companion is the same shift test for *gradient
guidance* rather than DSRL, since the paper claims a prescription across methods. It is cheap (evaluation only,
no training). I am not running it, because on this task family the guidance window sits at the very end of the
chain (k9 is best), and at the end of the chain every grid converges to t -> 0: shift 3 puts its last injection
point at t = .25 against the uniform grid's t = .10, and both hypotheses then predict "the last step". The test
would cost a GPU-day to produce an answer that cannot discriminate. A grid with s < 1 (more steps at low noise)
would restore some power -- s = 1/3 moves the match for t = .10 from step 9 to step ~7.5 -- but 1.5 steps of
separation against adjacent-step success differences is still weak. Recorded so the gap is deliberate rather
than forgotten: **the unit claim is established for noise-space steering (DSRL) and is untested for gradient
guidance**, and the paper should say exactly that.

**Submitted:** `e38-w2mx0` **5465839**, `e38-w2mx6` **5465840** (kempner_requeue, 1 GPU each, 20 h). Steering
jobs: 5 of 6. `e38-w2k0` 5433525 was preempted at ~15:50 and is requeued (BeginTime hold); it resumes from its
checkpoint, which is why these runs are on requeue in the first place.

### 2026-12-26 17:10 — interim, and the one code change the W2 final evaluation needs

**Interim (50-episode in-run evaluations; the decision rule applies to the 200-episode finals only).**

| run | env steps | latest | base |
|---|---|---|---|
| toaster k0 shift3 | 88k | .54 @ 53k | .44 (150 ep) |
| **toaster k6 shift3** | 109k | **.74 @ 101k** | .44 |
| toaster k8 shift3 | 87k | .44 @ 52k | .44 |
| mixer k0 / k6 shift3 | 25k / 24k | (first eval due at 50k) | .60 (100 ep) |

The toaster k6 point is the one the test turns on, and at 101k it is +0.30 over base, which is where H_noise
predicted it would end (~.72 of the k0 gain, i.e. about +0.30) and far from H_fraction's ~+0.12. **Not a
verdict**: it is one 50-episode evaluation at a third of the budget, the shift-1 runs swung by ±0.2 between
adjacent evaluations at this stage, and the normalization needs this run family's own k0 gain, which is not in
yet. Recorded because it is the first evidence either way, not because it settles anything.

**Base success is unchanged by the shifted sampler on both tasks**, which the pre-registered power caveat needed:
toaster .44 (150 ep, shift 3) against .405 (200 ep, shift 1); mixer .60 (100 ep, shift 3) against .665 (200 ep,
shift 1). Both differences are inside the sampling error of the smaller sample.

**Code.** `scripts/exp38/eval_checkpoint.py` now sets `pol.pi.shift` from the stored run args
(`getattr(a, "shift", 1.0)`). The 200-episode finals must be scored on the schedule the run trained with --
including the shared BASE row, which this gets right automatically because the base is sampled with the same
policy object. Runs that predate the option have no `shift` in their checkpoint args and get 1.0, so every
earlier evaluation is unchanged. Doing this now avoids discovering it at the point of writing the final table.

### 2026-12-26 17:50 — interim at ~100k, preemption bookkeeping, and the final-evaluation command written in advance

**Toaster at ~100k of 300k** (50-episode in-run evaluations, base .44):

| run | success | gain | gain / gain(k0) | H_noise predicted | H_fraction predicted |
|---|---|---|---|---|---|
| k0 | .90 | +.46 | 1.00 | — | — |
| k6 | .74 | +.30 | **.65** | ~.72 | ~.29 |
| k8 | .54 | +.10 | **.22** | ~.32 | ~.10 |

Both interim ratios sit nearer the noise-level prediction than the chain-fraction one, k6 clearly so. Still
interim and still 50 episodes; the rule is the 200-episode finals.

**Preemption.** `e38-w2mx6` (mixer k6) has been preempted twice and resumed twice from the same 27,925-step
checkpoint, so it has recomputed ~2 x 6k steps. Not moving it to the non-preemptible partition: it has 20 h of
walltime for ~11 h of work, kempner currently has 41 running against 3 pending so a move would queue behind
them, and re-queuing forfeits a slot that is making progress now. Revisit if it is preempted again before the
next tick or if its step count stops advancing.

**Final evaluation, prepared now so it is not improvised later.** When the five runs finish, one job scores
them at 200 episodes on the schedule they trained with (eval_checkpoint.py now reads `shift` from the stored
args), plus one shared base per task:

```
RUNS "PickPlaceToasterToCounter_k0_s0_w2s3:stoch,det;PickPlaceToasterToCounter_k6_s0_w2s3:stoch,det;
      PickPlaceToasterToCounter_k8_s0_w2s3:stoch,det;PickPlaceToasterToCounter_k0_s0_w2s3:base;
      OpenStandMixerHead_k0_s0_w2s3:stoch,det;OpenStandMixerHead_k6_s0_w2s3:stoch,det;
      OpenStandMixerHead_k0_s0_w2s3:base"
OUT $R/exp38/eval200_w2s3/eval200.csv   EPISODES 200
```
(one line, ";"-separated; the ":modes" suffix is per-entry). The base rows come from the k0 run of each task, so
every run of that task is compared against one base measured on the same sampler -- the same shared-base rule
the shift-1 sweep used, which is what `robot_half_gain.py --source eval200` expects.

### 2026-12-26 21:20 — W2 tick: all five advancing, 200k evals in (interim, not a verdict)

squeue: all five `_w2s3` runs RUNNING, no preemption since 17:50. Steps now / rate / projected finish:

| run | env_steps | ~steps/h | ETA 300k |
|---|---|---|---|
| toaster k6 (5433531) | 236,181 | 28k | ~23:35 |
| toaster k8 (5433534) | 212,798 | 27k | ~00:30 |
| toaster k0 (5433525) | 210,785 | 27k | ~00:40 |
| mixer k0 (5465839) | 149,895 | 31k | ~02:10 |
| mixer k6 (5465840) | 137,999 | 29k | ~02:55 |

New 50-episode in-run evals at the ~200k mark (toaster; shift-3 base = .44):

| k | 100k | 150k | 200k | gain @200k | ratio to k0 |
|---|---|---|---|---|---|
| 0 | .90 | .94 | .82 | +.38 | 1.00 |
| 6 | .74 | .62 | .72 | +.28 | .74 |
| 8 | .54 | .56 | .48 | +.04 | .11 |

The k6 ratio has now read .65, .36, .74 across three successive checks — a 50-episode point has SE ~.07, so a gain ratio built from two of them has an interval wide enough to span both hypotheses (H_noise .72, H_fraction .29). **No verdict is drawn from these.** The pre-registered decision rule is applied only to the 200-episode finals. I note, without weighting it, that the k8 ratio has stayed low at every check (.11-.22), which is what both hypotheses predict for k8 (.32 vs .10) less distinguishably than k6.

Mixer evals unchanged since the last tick (next marks at 150k / 100k are due within the hour).

No action taken. Final-evaluation command stays as written in the 17:50 entry; it is submitted once all five runs reach 300k, as one job, so the queue stays at 5 of 6.

**22:15 tick.** All five still RUNNING, no preemption. Steps: toaster k6 264,566 (ETA ~23:25), k8 243,285, k0 240,903, mixer k0 175,713, k6 166,070. New 50-episode marks: toaster k6 .76 @251k; mixer k0 .86 @151k and mixer k6 .86 @152k. Taking the mixer's own two base draws (.62 for the k0 run, .58 for the k6 run, mean .60), both mixer arms now show the same +.26 gain, i.e. a k6/k0 ratio near 1 against predictions of .74 (H_noise) and .08 (H_fraction). Still a 50-episode number and still not the test; recorded so the finals are not read as a surprise.

**23:11 tick.** All five RUNNING, no preemption. Toaster k6 at 296,939 (finishes within minutes); k0 266,989 and k8 271,027 (~00:10); mixer k0 201,464 and k6 196,240, both advancing at ~26-30k steps/h, so ~02:40-03:05. New 50-episode marks: toaster k0 .84 @252k, k8 .54 @251k, mixer k0 .92 @201k.

**Decision (logged before acting): the final evaluation is split in two jobs, not one.** The three toaster runs finish ~3 h before the two mixer runs. Waiting for a single job would delay the toaster verdict by that much for no scientific gain, and the queue has room (the toaster runs free their slots as they finish, so the eval job never pushes past 6). The two jobs are exactly the halves of the command written at 17:50 — same script, same 200 episodes, same per-run `shift` read from each run's stored args, same shared base per task; nothing else changes, and the pre-registered decision rule is applied per task as written. Toaster job at ~00:10:

```
RUNS "PickPlaceToasterToCounter_k0_s0_w2s3:stoch,det;PickPlaceToasterToCounter_k6_s0_w2s3:stoch,det;
      PickPlaceToasterToCounter_k8_s0_w2s3:stoch,det;PickPlaceToasterToCounter_k0_s0_w2s3:base"
OUT $R/exp38/eval200_w2s3/eval200_toaster.csv   EPISODES 200
```
and the mixer job (k0, k6, base) once those two runs reach 300k.

### 2026-12-26 23:50 — W1-LIBERO: the noise-level test on a SECOND policy (PREDICTION, written before launch)

**Why.** The user asked (23:55) to keep going and for the results to span multiple models and datasets. W1 (noise
level, not chain fraction) is established on ONE checkpoint, pi0.5 RoboCasa365 (5 tasks). The cheapest way to make it
a multi-model claim is the identical test on pi0.5 LIBERO, whose window sits at a very different noise level
(t* .19-.35 vs .55-.64) — so it also tests the claim far from where it was found.

**Design.** P-C's uniform protocol verbatim (`uniform_authority.sbatch`: DSRL's lowfreq z, executed 10 steps, B 8 x
C 16, 40 states, same seeds, the six settings L90 #14 #28 #77, L10 #8, LIBERO-Plus obj_r324, goal_c296), with only the
probe sampler on the shift-3 grid. Rollouts that collect the states stay on the uniform grid (the new `--shift` in
`scripts/exp15/pi05_windows.py` resets `pi0.shift` to 1.0 around `collect_states`; default 1.0 = old behaviour,
nothing that ran before is changed). The shifted path is the same `SteeredPi0` code the W1 gate validated (G2: the
injected noise level measured from samples matched the grid to 2.4e-8); the injection formula does not depend on the
weights, so no new gate. Rollouts are not bit-reproducible (seen in P-C: one rollout of L90 #14 gave .33 vs .17), so
the shift-1 and shift-3 states are compared UNPAIRED (independent bootstraps). Launcher
`scripts/exp38/slurm/w1_libero.sbatch`, analysis `scripts/exp38/w1_libero_summary.py` (separate CPU job).

**Statistic.** The windows here mostly close below t = .25, the last steering step of the shift-3 grid, so a t*
crossing would often be censored. The pre-registered statistic is therefore the authority O at the shifted grid's
steps j = 8 (t = .4286) and j = 9 (t = .25). H_noise: O_3(j) = O_1 at the same noise level. H_fraction: O_3(j) = O_1(j).

| setting | t* (uniform) | j=8: H_noise | H_fraction | j=9: H_noise | H_fraction | t* if H_fraction |
|---|---|---|---|---|---|---|
| L10 #8 | .186 | .79 | .53 | .59 | .33 | .403 |
| L90 #14 | .353 | .60 | .30 | .37 | .15 | .617 |
| L90 #28 | .238 | .77 | .44 | .52 | .20 | .480 |
| L90 #77 | .193 | .84 | .52 | .60 | .26 | .416 |
| Plus goal_c296 | .325 | .68 | .27 | .36 | .11 | .588 |
| Plus obj_r324 | .199 | .78 | .50 | .57 | .31 | .427 |

Prediction: **H_noise on all six**, measured O_3 within ~.10 of the H_noise column, possibly slightly LOW of it
(RoboCasa's +.05 drift = authority lost at slightly higher t, i.e. lower O at a given t).

**Decision rule.** Per setting and step: the measured O_3(j) is nearer one prediction AND its 95 % interval excludes
the other. A setting votes for a hypothesis if both j = 8 and j = 9 do; otherwise "neither". Overall: >= 5 of 6 for
H_noise => "noise level" holds on a second checkpoint; >= 5 of 6 for H_fraction => it does not, and the RoboCasa
result is checkpoint-specific (would have to be stated as such); anything else => mixed, reported per setting.

Cost: inference only, 1 GPU, ~35 s/state x 240 states + rollouts ~3 h. On `kempner` (non-preemptible) because
P-C on requeue was preempted twice in 40 min and a resumed run re-collects states. Queue: 4 W2 runs + this = 5 of 6.
Launched e38-w1lib = job 5577169 (kempner, started 23:53 on holygpu8a19203).
