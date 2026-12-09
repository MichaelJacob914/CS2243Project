# Reproducing the critical-window study

Read the [research report](REPORT.md), [design freeze](shared/SPEC.md) and [independent reviews](review/). Run from **this directory** in the repository: the code imports the existing pilot, mixture kernel, sampler, and experiment-14 schedule. Upstream tracked repository revision: 8ed20f9999fa45e846c8bb2b3093688699e82a8b. Keep the companion research tree. The shell examples use the active interpreter as `python`; the two Windows environments used here are specified below.

## Hardware and software

Windows 11 build 26300; AMD Ryzen 7 9800X3D, 8 physical cores / 16 logical processors; 66,189,176,832 bytes of system RAM (61.64 GiB). NVIDIA GeForce RTX 5090, 32,607 MiB total, 30,219 MiB free at initial inspection, Windows driver 617.42 (driver CUDA UMD 13.4). Display processes also use this card.

- **A/B, integration and independent statistics:** system CPython 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, PyTorch 2.15.0+cpu. Independent review used Node 24.14.0 and a separate CPU Python 3.13.12 (NumPy 2.5.4, SciPy 1.18.1 for CPU statistics; the separate actor audit uses PyTorch for weight loading). On this machine the CPU Python is at `C:/Users/Paul Huang/AppData/Local/Programs/Python/Python312/python.exe`.
- **C and device comparison:** `E:/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe`, PyTorch 2.12.1+cu130, actual sm_120 CUDA execution and FP32 parity checked. The CPU *and* GPU smoke tests used this build. No mixed precision, TF32 or compile. All full jobs use CPU, one thread per job. Concurrent four-worker wall times include contention; measure comparisons over balanced step cohorts rather than extrapolating standalone smoke throughput.
- **Agent roles:** role A and B requested GPT-6.2 Astra Medium, C and independent reviewer D Astra High. Three concurrent worker slots; B's dedicated worker followed A, with the lead implementing B's core in parallel. The lead interface did not expose an effective effort readout or switch. The client accepted the explicitly requested worker settings; this is not independent evidence of backend allocation.

## A/B and pilot

~~~powershell
python shared/reproduce_pilot.py
python experiment_a/run.py
python experiment_a/validate.py
python experiment_a/test_a.py
python experiment_b/oracle.py
python experiment_b/verify.py
python experiment_b/sensitivity.py
python experiment_b/check_clipped.py
python experiment_b/optimized.py
python experiment_b/paired_arms.py
python experiment_b/summarize.py
python experiment_b/local_deadlines.py
python experiment_b/cem.py
python experiment_b/cem_summary.py
node review/reference.cjs
node review/crosscheck.cjs
python review/paired_audit.py
python review/mechanism_audit.py
python review/uniform_hits.py
python review/cem_audit.py
~~~

The [new pilot output](results/pilot/) is compared cell-by-cell to the historical CSVs. [A](experiment_a/findings.md) records the run grid, seed, bootstrap and output schemas. [B](experiment_b/findings.md) includes analytic per-task success, paired conditional counts, final per-path indicators and calibration scales. Each packed arm array in a paired NPZ has time on the first axis and bits on the second: `np.unpackbits(array, axis=1)[:, :len(goal)]`. Signs and sides are explicit; paths are independent within each signed task. RMS packing contains only attainable levels (nominal k0). The finite-grid direct execution checks and conditional comparisons use separate banks; do not add them together as independent samples.

## C and review gates

Use the CUDA-capable interpreter for the following block, including the CPU runs. From a clean reproduction directory generate the calibration before inspecting curves. The calibration script verifies an existing [threshold](experiment_c/threshold.json) rather than overwriting it; it creates the file only for a fresh calibration. Prefixes and evaluation banks may be precomputed; there is one fresh training reward per chunk and no labels from distillation. Hyperparameters and seeds live in the [learner](experiment_c/learner.py), [environment](experiment_c/environment.py) and [queue](experiment_c/queue_jobs.py).

~~~powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
python experiment_c/calibrate.py
python experiment_c/verify.py cpu
python experiment_c/verify.py cuda
python experiment_c/train.py --k 2 --seed 2243240 --device cpu --horizon 2048 --smoke
python experiment_c/train.py --k 2 --seed 2243240 --device cuda --horizon 2048 --smoke
python experiment_c/queue_jobs.py nominal strong physical omission matched --workers 4
python experiment_c/analyze.py
python experiment_c/diagnostics.py
python experiment_c/realized.py
python experiment_c/test_learning.py
python experiment_c/audit_replay.py
python experiment_c/account.py
python review/training_audit.py
python review/actors_audit.py --all-completed
python review/resume_check.py
~~~

Each queue stage records its job list/completions. Each run writes checkpoint-level CSVs, resumable optimizer/replay checkpoints and final evaluations on untouched nominal and held-out geometry banks. Rerunning the queue skips already completed jobs and resumes partial ones at the last saved checkpoint. Use a fresh study copy to repeat rather than resume. Do not launch a second queue against a live one. `matched` has no positive-k job when no feasible common RMS scale exists. The longer-horizon pair gets 65,536 chunks and two updates per post-warm chunk, not just more samples. The physical and native arms do not share an oracle ceiling.

[Design](review/design_review.md), [oracle](review/oracle_review.md), and [learner](review/learner_review.md) decisions were recorded before full training. The [statistical review](review/statistical_review.md) and [final scientific review](review/final_review.md) document the independent assessment after training. All 55 planned feasible full jobs completed. The original per-run logs, weights, replay checkpoints, analytic tables and figures are retained in their respective experiment directories.








