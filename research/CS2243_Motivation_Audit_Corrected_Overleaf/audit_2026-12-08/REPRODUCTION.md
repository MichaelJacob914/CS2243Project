# Reproducing the audit without training or policy inference

Run from the workspace containing this directory and [CS2243Project](../CS2243Project/). We used Node v24.14.0 (built-ins only) and Windows PowerShell. Inputs are read in place, outputs printed to stdout. No package installation, checkpoint loading, simulator, model inference, or GPU is required. The repository HEAD for tracked robot code was 8ed20f9999fa45e846c8bb2b3093688699e82a8b; the research tree is untracked in this checkout, so that revision **alone is insufficient**. Keep the accompanying data tree. Audited [PDF](../CS2243Project/research/CS2243_Motivation_13_Page_Overleaf/main.pdf) SHA-256: D6DB516E43C905E6695B14AEB841F495B75429F8C1EE8A6484851FC4748D3802.

~~~powershell
node research_audit/timing_check.cjs
node research_audit/control_checks.cjs
node research_audit/geometry_check.js
node research_audit/search_bank.js
powershell -NoProfile -ExecutionPolicy Bypass -File research_audit/robot_check.ps1
~~~

The final command sets execution policy for that child process only. These five commands were run successfully. Use the [claim ledger](CLAIM_VERIFICATION.md) to map output to the manuscript rather than treating every output number as a separate experiment.

| Check | What it computes independently | Main expected result |
|---|---|---|
| [Scalar and A](timing_check.cjs) | Uses archived grids; implements posterior-mean DDIM transport, inverse maps by bisection, normal integration. Aggregates saved predictor rows and compares figure bytes. | Unstandardized physical .02: best k11, .871009 pp gain, only .073178 pp over k0. Equal-variance m²=.3 with fixed endpoints: .104745 → .001767 pp excess as grid goes 8→96. Native safe reversal k8 .66320, k11 .17822. |
| [B/C/D](control_checks.cjs) | Reads the bit-packed paired outcome bank, CSVs, per-seed final and learning-curve records; independently solves nominal B's monotone route equation and Gaussian interval. Recalculates paired learning and continuation contrasts. | Maximum initial landing .23584674; k6 U=.598054. Empirical hard native 3364/16384. U−J=11.6365 pp; zero-minus-retained terminal entropy +18.9148 pp. |
| [Geometry, features and transfer](geometry_check.js) | Integrates smooth analytical suffix derivatives under alternative fixed units; compares to (not a rerun of) archived derivative probes. Reads final task-stratum metrics and trapezoidal areas; aggregates transfer cells. | Original finite-bank condition medians 2.17563→2.02595. Smooth integration under equal units 1.60059→about 1.712. Feature final +.007324 pp, full AUC +.010166 pp. |
| [Full-bank selection](search_bank.js) | Reads NPZ without executing models, restricts to hard contexts and checks row-level success identities, matched indices and rescues. | Each critic 422/2048 per seed. Actor [9,8,1,15,20]; rescues [413,414,421,407,402]; same-index [424,252,472,397,543]. Scores for **all** commands are not stored. |
| [Robotics](robot_check.ps1) | Means from checkpoint curves; sums paired arm contingencies and evaluates the exact binomial tail; counts classified state rows; extracts paired-gain cells. | Transport .831667/.896111/.910556/.908333; search discordance 47/44, p=.834081; windows 44/77 including 19 censored; Exp 28 gains [.010,.075,.145,.185,.170]. |

## Reconstructing the estimands

- **Timing:** For a positive physical shift h with an odd monotone prefix T, the affected original seeds lie between −T⁻¹(h) and 0. Use Φ(T⁻¹(h))−½, not the mass under the corrupted-data marginal. Replacing h by a noise-scaled displacement changes the argmax. See [derivations and controls](timing.md).
- **Joint ceiling:** Conditional on a signed task, compute route feasibility at the best command corner and landing feasibility by interval overlap; multiply the two probabilities only because the independent-coordinate toy permits it. At k6, (.991183+.204925)/2=.598054. On the separate held-out bank, 19615/32768=.598602. The first has no training-seed SE; the second has sampling variation. The raw control script prints a 658-path *opposite-sign* subgroup first, then the 840-path *failed-clearance* subgroup used by the manuscript.
- **Learning:** Average success first across balanced held-out task strata, then across five trained models. Early area is trapezoidal area divided by 16,384 labels, not final success or a raw sum. For paired differences d across five seeds use mean(d) ± 2.77645·sd(d)/√5. Evaluation contexts are shared, not extra independent training replicates. The all-positive two-sided exact sign-flip reference is 2/32=.0625; it need not coincide with a t interval. See [control details](control.md).
- **H1a/H1b:** Median of the per-probe singular-value ratio, not ratio of averaged Jacobians; recalculate each probe after rescaling. Keep tanh logits distinct from native commands. For H1b compare k6 prefix vs k6 raw using paired seed outputs on the same held-out data. See [derivative calculation, banks and feature path](geometry.md).
- **Robots:** Average the last three evals in each 9M curve, not all episodes from a sequence of related policies as independent training runs. In Exp 13, 2·Pr[Binomial(91,.5)≤44]=.834081; this conditions on the pooled discordant pairs, not on a population of trained seeds. See [protocol and archive limits](robotics.md).

Extra archive checks (PowerShell):

~~~powershell
$abc = 'CS2243Project/research/toy_experiments/critical_window_abc'
Import-Csv "$abc/experiment_b/contrasts.csv" | Where-Object { $_.pop -eq 'mix' -and $_.arm -eq 'native' -and $_.against -eq '0' }
Import-Csv "$abc/experiment_b/predictions.csv" | Group-Object predictor,classif | Select-Object Name,Count
$mc = Import-Csv 'CS2243Project/research/notes/data/standardized_empirical_comparisons.csv'
$mc.Count
$mc | Where-Object { $_.ddim_opt_k -ne $_.empirical_opt_k }
~~~

## Document, figures and limits

Inspected all included section sources, compared table entries to recalculations, and extracted the existing PDF with Git for Windows' pdftotext. Thirteen nonempty pages, including the full framework page and the final internal-audit page. All six included experimental PNGs match their originating plotted assets byte-for-byte. Inspected plotting filters/series as well as file identity: e.g., B's middle panel averages *exact* easy/hard strata while its right panel shows the *empirical hard-task* counterfactuals. C's thin lines are seed curves, not episode confidence bands. Read the framework vector labels and traced their different denominators. Did not recompile LaTeX, re-render figures or infer values by pixel digitization.

~~~powershell
$pdf = 'CS2243Project/research/CS2243_Motivation_13_Page_Overleaf/main.pdf'
Get-FileHash $pdf -Algorithm SHA256
$pages = ((& 'C:/Program Files/Git/mingw64/bin/pdftotext.exe' -layout $pdf -) -join [Environment]::NewLine).Split([char]12)
($pages | Where-Object { $_.Trim() }).Count
~~~

**Boundary of direct reproduction.** The analytical calculations are new implementations on saved schedules. Empirical rates use existing outcome arrays, run logs or summaries; they are not new executions of saved networks. Prior reviews' trajectory replays are corroboration, not our replications. Original robot trajectory/episode records needed to rebuild the Exp 13 pairing, Exp 14 bootstrap fits, Exp 15/25 speed curves and Exp 28 per-episode differences were not located for all cited cells. Read the status of each row separately. No new policy calls were made to fill gaps.
