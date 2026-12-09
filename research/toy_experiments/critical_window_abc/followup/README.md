# Reproduce the D/E/F follow-up

Start with the [follow-up report](REPORT.md) and [prospective protocol](DESIGN.md). This directory reads the [completed A/B/C study](../README.md), especially its [original C checkpoints](../experiment_c/runs/); it does **not** refit or replace them. Run the commands below from this directory. The goal/geometry definition, command adapter and learner come from that original tree.

## Environment and execution order

Full and diagnostic actor fitting: CPython 3.13.12, PyTorch 2.12.1+cu130 on **CPU**, original numerical settings, one thread per worker. On the study workstation the interpreter is at `E:/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe`. The original CPU/GPU benchmark already favored CPU. Analytical and saved-weight analyses can use the original scientific Python environment (NumPy, SciPy, Matplotlib and CPU PyTorch). Use a writable Matplotlib cache. No CUDA job or network service is needed.

D and E used up to two single-thread training workers each. Wall times include local load; compare policy effects on equal labels and equal updates, not tiny wall-clock differences between concurrently collected and archived arms. For a fresh reproduction keep the parent A/B/C study available, start without the follow-up fitted run directories, and retain all seed manifests. With the distributed checkpoints, the queues resume/skip completed runs.

~~~powershell
python proposal_law.py
python f/factorial.py
python d/replay.py --baseline
python d/probes.py --baseline
python recall.py --baseline-only
python critic_search.py
python e/representation.py
python e/anchors.py
python d/controlled.py --workers 2
python e/fit.py
python d/replay.py
python d/probes.py
python d/actor_probe.py
python d/posthoc.py
python d/gradient_by_target.py
python d/analyze.py
python recall.py
python e/analyze_e.py
python e/verify_e.py
python review/base_audit.py
python review/proposal_audit.py
python review/critic_audit.py
python review/actor_diagnostic_audit.py
python review/e_audit.py
python review/factorial_audit.py
python review/d_audit.py
~~~

**Budgets.** D compares four cells × five policy seeds (five original fits reused; 15 new). E compares four cells × five policy seeds (ten original fits reused; ten new). The original five k6 models are shared by D and E, not ten independent replications. Each reward-only fit has 32,768 labeled chunks, including 1,024 unsteered warm starts, and 31,744 updates per learner component. The 25 new primary fits therefore require **819,200 fresh training labels and 793,600 updates per component**. F needs zero new fits. Diagnostic imitation, actor-only optimization, fixed-grid candidate scores, evaluation paths and replay minibatches are separate from these primary budgets. Keeping a corner candidate instead of an actor candidate costs no extra executed reward but does cost an extra proposal.

## Outputs

- [D reproduction details](d/README.md), [D design](d/DESIGN.md), collection/replay counts and archived weights for directed collection, positive replay and their combination are in [d/](d/). [Full D findings](d/findings.md) include the separate [post-hoc entropy protocol](d/POSTHOC.md) and its score/update budget. The final actor's performance on its own previously successful hard contexts is measured in [recall.py](recall.py), against an independent bank from the same task.
- [Proposal law](proposal_law.csv): population success integrated over two independent coordinates and confirmed with direct Monte Carlo on independent seeds. A pure uniform draw is a diagnostic, not the trained actor's behavior distribution.
- [Critic search](critic_search.csv): separate fixed bank 2243711, 512 contexts per signed task. Each final baseline actor supplies one command, alongside 289 fixed grid commands. QA and QW each choose without access to the labels; true reward of all candidates is used only for the diagnostic readout and hindsight ceiling. This diagnostic uses 5,939,200 offline command evaluations, including repeated checks on the common grid across the five critics. The [compressed output](critic_search.npz) stores each prefix's actor reward, QA-pick reward, QW-pick reward, candidate-set feasibility, QA index and QW index, in that order.
- [E reproduction and output schemas](e/README.md) give the selector, anchor/witness checks, 2×2 fit, per-seed curves, common thresholds and both forms of normalized shortfall.
- [F per-seed signed task outcomes](f/by_seed_and_task.csv): 3,840 rows. [F cell summaries](f/cells.csv) give route, landing and joint probabilities, exact ceilings and shortfalls. The second scoring condition holds the actor's obstacle/tolerance input nominal while giving it the actual target, then scores under the actual geometry. [Paired contrasts](f/paired_effects.csv) include all five individual seed effects. Seed 2243701 pairs the paths across all 24 cells.
- [Independent review](review/) contains the pre-training release, independent numerical audits and final assessment, separate from the implementation.




