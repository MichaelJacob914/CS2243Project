# sequence_dirichlet_fm: when to steer a DNA sequence model

Third new test case of the "when to steer" study: Dirichlet Flow Matching (Stark et al., ICML 2024,
arXiv:2402.05841) on the Fly Brain enhancer benchmark (104k non-coding sequences, 500 bases, 81 cell classes).
Frozen released weights, the paper's own guidance; we change only the steps at which it acts.

## What is where

| | |
|---|---|
| upstream code | `$DATA_ROOT/src/dirichlet-flow-matching` (commit 6f36061), imported, not copied |
| weights | `$DATA_ROOT/dfm/workdir` (from `workdir.zip`; only the `DNA_*` and `cls*` folders are unpacked) |
| data | `$DATA_ROOT/dfm/data/DeepFlyBrain_data.pkl` (the one file we need from the 26 GB Zenodo record 10184648) |
| environment | `$DATA_ROOT/venvs/seq` (python 3.11, torch 2.4.1 + CUDA 12.1; `requirements-lock-seq.txt`) |
| raw outputs | `$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/{stage1,stage2}` |
| summaries | `results/sequence_dirichlet_fm/{windows.json, windows.png, windows_chain.png, sweep.json, sweep.png, sweep_per_class.png}` |

`DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243`.

## Files

- `dfm.py`: wrapper. Upstream network and flow utilities, our Euler loop (follows upstream's
  `dirichlet_flow_inference` step for step; returns the clean estimate of every step, can start from a
  re-noised sequence, steering restricted to a set of steps). Its docstring lists what we read in the code.
- `observables.py`: GC fraction, k-mer divergence, motif score, the frozen clean classifier, Frechet distance.
- `assets.py`: checkpoint names and the common loader.
- `measure_windows.py`: stage 1, decision windows (no steering).
- `sweep_steering.py`: stage 2, seed-matched sweep of the steering window.
- `smoke.py`, `slurm/smoke_cpu.sbatch`, `slurm/calib_cpu.sbatch`: CPU checks at tiny size.
- `slurm/fetch_assets.sbatch`, `slurm/fetch_member.py`, `slurm/install_venv.sbatch`: one-time setup.
- `slurm/stage1_windows.sbatch`, `slurm/stage2_sweep.sbatch`: the GPU jobs.

## Run

```bash
sbatch sequence_dirichlet_fm/slurm/install_venv.sbatch      # once
sbatch sequence_dirichlet_fm/slurm/fetch_assets.sbatch      # once
sbatch sequence_dirichlet_fm/slurm/smoke_cpu.sbatch real    # optional, about 10 minutes on 8 CPUs
sbatch sequence_dirichlet_fm/slurm/stage1_windows.sbatch
sbatch sequence_dirichlet_fm/slurm/stage2_sweep.sbatch      # keeps one file per arm, restarts where it stopped
```

## Where the spec and the released code differ

- 100 "integration steps" are 99 Euler steps on alpha = linspace(1, 8, 100). Time is the Dirichlet
  concentration alpha, not t in [0, 1]; sampling stops at alpha = 8.
- The finished sequence is the argmax of the last step's predicted probabilities, not of the simplex state.
- The Fly Brain generator ships without `hparams.yaml`; its settings are read from the checkpoint. It is the
  class-conditional model (30 % class dropout); its "no class" branch is our unconditional model.
- Classifier-free guidance in every released Fly Brain command is "probability addition"
  p = g p_cond + (1 - g) p_uncond followed by a projection onto the simplex. The paper's table uses g = 3 with
  the classes drawn at their data frequencies; the class study goes up to g = 20.
- No classifier trained on noisy inputs is released, so the repo's classifier guidance toward a class cannot be
  run without training one. The GC goal uses that mechanism with an analytic objective instead.
- Upstream's classifier guidance moves the probabilities by gradient / (alpha - 1): the same strength acts about
  10^4 times harder at step 0 than at step 1. We sweep the strength over six decades and add a variant without
  that factor (`gc_plus_0.10_flat`).
- The Zenodo record is one 26 GB archive of the original study; the benchmark file inside is
  `the_code/General/data/DeepFlyBrain_data.pkl`.
