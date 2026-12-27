# Autonomous loop prompt (steering project, CS 2243 -> ICML-style paper). Updated 2026-12-16.

Start (in tmux, from /n/home12/mgjacob): `claude`, then type
  /loop Follow steering-timing-poc-20261021/adsrl_window/AUTONOMOUS-LOOP.md
(no interval: the loop paces itself).

## Read first (every tick, skim; first tick, read fully)
- report/paper/icml2027_draft_2026-12-16.tex: the current paper ("Intervention Timing in Diffusion and Flow
  Models"). Our base results; build on its claims, find its weak links.
- exp_32_image_benchmarks_2026-12-16.md (image benchmarks), exp_17_libero_pro_2026-12-01.md (bottom: adaptive k on
  LIBERO-PRO), RESEARCH-AGENDA-2026-12-16.md (the user's directions, in priority order), STEERING-RESULTS-2026-12-06.md.

## Each tick
1. Status: `squeue -u mgjacob` (at most once per tick; ticks >= 10 min apart). Check logs of running steering jobs
   (names e17-*, e32-*, e33-* ...). Other jobs of mgjacob (dvlt-*, lvsel-*, ...) belong to other projects: never
   touch, never count them in the budget below.
2. Analyze finished work with its summary script (exp32: scripts/exp32/summarize.py). Record numbers next to the
   written predictions in the exp note; say plainly what held and what did not.
3. Keep exactly 4 GPUs busy with steering work, never more: the GPUs of running + pending steering jobs must sum to
   <= 4 (user 2026-12-16: "do not cross the threshold of using more than 4 gpus at a time, and always try to be using
   4 gpus"). When fewer than 4 are in use, launch the next item from RESEARCH-AGENDA. "4" means RUNNING: if pending
   jobs keep us below 4 running, fix that (user 2026-12-17: "make sure we are hitting our 4 gpu goal").
   Partition: kempner_requeue by DEFAULT (cheap; user 2026-12-17: "Ideally we do most stuff on requeue ... with the
   occasional move to kempner when we are backlogged and when our fairshare recovers"); account kempner_qianqian_lab,
   requeue jobs resume-safe (`--requeue --open-mode=append`). GPU type: never pin a single model (an A100-40GB-only
   request sat pending 4 h, 2026-12-17); use `--gres=gpu:N --constraint="cc9.0|cc8.0"` (H100 / H200 / A100; not RTX
   Blackwell). Prefer 1-GPU jobs over multi-GPU packs when runs are independent: they backfill sooner.
4. Before any new experiment: write its falsifiable prediction in its exp note. One seed first; add seeds only when
   a gap is near seed noise and a claim depends on it (user 2026-12-16: "dont [do] too many reseed experiments").
   No contrived experiments (user 2026-12-17: "don't do stupid experiments which maybe technically favor our
   argument but are useless for the real world ... changing the instruction mid-denoising ... or having the task and
   the steering contradict each other unless there is a safety reason like collision"): steer only toward objectives a
   practitioner would use (task success / reward, safety constraints, real distribution shift, image rewards, inverse
   problems). No prompt swaps, redirect-to-other-object or opposite-verb setups.
   No more toy-task work (robomimic can/square/transport, D3IL Avoid, 2-D toys): robotics = VLAs on LIBERO / LIBERO-PRO.
   Method modifications (user 2026-12-18): a change to a steering method (e.g. DSRL's noise bound, a TD-target clip) is
   kept only if it improves performance at matched budget, applies to every k alike (k0 included, never a k-specific
   fix), and the unmodified recipe's results are reported next to it. If a fix does not improve performance, drop it
   and report the instability itself as the finding ("it's okay if some methods aren't stable").
5. Compute rules: every submission through
   `python3 /n/home12/mgjacob/scheduler-coordination-20261027/submit_guard.py` (explicit --time, --cpus-per-task,
   --justify); no compute on the login node (smoke tests run as jobs); exclude
   holygpu7c2313,holygpu8a19102 and the MIG nodes holygpu8a19505,holygpu8a19506,holygpu8a19601-19606; never cancel
   jobs you did not submit; CPU jobs on kempner_cpu. Large outputs on netscratch (60-day purge), not home.
6. Every few ticks: a dated "where we are" entry in STEERING-RESULTS-2026-12-06.md (solid claims, weak claims,
   what runs, GPU use).
Pacing: while jobs run, wake every 20-30 min. Do not stop the loop while agenda items remain.
