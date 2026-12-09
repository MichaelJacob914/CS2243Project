# E: representation and comparable controllability

The original k0-versus-k2 comparison remains confirmatory. E is exploratory: the original reward curves were already public, but we selected the extension using only prefix displacement and independently estimated route-reversal authority, froze the easy stratum, and calibrated threshold attainability before new reward-only training.

## A more developed prefix, but still close to the initial seed

| Step | RMS difference from initial seed | Safe reversal | Posterior clean-sign agreement | Uniform-success volume, all / hard | Oracle success, all / easy |
|---:|---:|---:|---:|---:|---:|
| 0 | .00000 | 100.00% | 50.15% | 3.236% / 0% | 50.00% / 100.00% |
| 2 | .00606 | 100.00% | 51.82% | 3.256% / .00077% | 50.26% / 100.00% |
| 4 | .01211 | 100.00% | 55.19% | 3.352% / .11380% | 56.77% / 100.00% |
| 5 | .01519 | 100.00% | 57.45% | 3.419% / .24408% | 58.99% / 100.00% |
| 6 | .01843 | 98.49% | 60.04% | 3.419% / .40210% | 59.81% / 99.12% |

All three candidates passed the .95 safe-reversal gate before the k8 onset; k6 won the frozen largest-RMS rule. Shared-coordinate RMS averages over both standardized latent dimensions. At k6 route/endpoint RMS shifts were .01878/.01807. The route's linear slope versus the initial seed was .98208; nonlinear residual RMS after removing that scaling was .00562, versus .00010 at k2. The endpoint remains a scalar multiple of its own seed; the route-prefix Jacobian’s median diagonal entry was .98585, versus .99401 at k2. No discrete extra information becomes available: each prefix remains an invertible deterministic transform of the observed noise. This comparison offers more coordinate change, but still only a small one. Posterior agreement is a distinct change in the frozen policy’s conditional structure, not evidence of an added actor observation.

Successful volume integrates the independent uniform box distribution, not a trained policy’s exploration law. The 65,536-rank calculation gives **.4021%** unconditional hard-target success at k6; the originally reported finite diagnostic-context estimate was about .476%. The distinction matters: among *all* hard contexts about 20.49% are oracle feasible, yet fewer than half a percent of context/random-command pairs succeed. Full-population ceilings differ by 9.81 pp; for the prespecified easy subset they differ by only −0.88 pp, meeting the 2 pp comparability criterion. Training never omits the hard contexts.

Both threshold gates passed before new training. Full/easy targets were 28.986%/57.530%; k0 achieved independent supervised-witness rates 50%/100% for each representation. At k6 the raw/prefix witnesses achieved 56.766%/56.778% full and both 98.761% easy. These fits used privileged targets and contribute **no** labels or weights to reward-only results. [Calibration](thresholds.json) and [reproducibility notes](README.md).


## Crossed result: no supported learnability advantage from these prefix coordinates

Each row below summarizes five paired seeds; “area” is average monitoring-bank success over the first 16,384 labels, while final success is on the independent untouched bank. All policies trained on both target magnitudes.

| Action step and features | Early area, all / easy | Final J, all / easy | Oracle-normalized final gap, all / easy | Mean labels to threshold, all / easy |
|---|---:|---:|---:|---:|
| 0, initial seed | 31.37% / 62.74% | 50.00% / 100.00% | 0 / 0% | 6,963 / 6,963 |
| 0, step-6 prefix | 31.71% / 63.43% | 50.00% / 100.00% | 0 / 0% | 6,554 / 6,554 |
| 6, initial seed | 30.59% / 61.17% | 48.17% / 95.74% | 19.46% / 3.41% | 6,554 / 6,349 |
| 6, step-6 prefix | 30.60% / 61.20% | 48.18% / 95.72% | 19.44% / 3.43% | 6,554 / 6,554 |

**Representation, holding action time fixed.** At k6, replacing the seed with its prefix changed final all-target success by +.007 pp (paired 95% interval −.124 to +.139); the easy-only effect was −.017 pp (−.255 to +.221). The all-target early-area change was +.012 pp (−.037 to +.062) at k6 and +.341 pp (−.121 to +.804) at k0. The feature-by-action-time interaction for early area was −.329 pp (−.835 to +.176). There is no supported favorable representation effect here. This is not a proof of equivalence or an assessment of richer history-dependent features.

**Action time, holding representation fixed.** K6 minus k0 all-target final success was −1.831 pp (−2.082 to −1.580) using seed coordinates and −1.824 pp (−2.070 to −1.577) using prefix coordinates. In the easy, ceiling-matched stratum the corresponding changes were −4.260 pp (−4.909 to −3.612) and −4.277 pp (−4.833 to −3.722). Thus an intermediate deficit remains even when the exact ceiling differs by less than one point. It is not explained by withholding prefix coordinates from the actor. Conversely, not every performance metric shows a deficit: all arms crossed both common thresholds on all five seeds, and the five-seed paired differences in crossing labels did not establish a feature advantage. With raw features k6 crossed the all-target threshold on average 410 labels earlier than k0 (interval −1,106 to +287); that did not prevent worse final success. Crossings are only observed every 1,024 labels.

**Compute.** All ten new fits completed the 32,768-label/31,744-update budget: 327,680 new reward-labeled training chunks and 317,440 updates per component in total. Mean active training seconds at the all-target threshold were 42.94/41.70/40.14/41.76 in table order. Corresponding charged training denoiser-level equivalents were 30.55M/28.64M/20.11M/20.31M: shorter suffixes reduce this cost but do not improve the learned final policy. Absolute wall times depend on concurrent CPU activity and the archived-vs-new campaign. [Individual fits, full-horizon and early area, threshold samples and compute](per_seed.csv), [aggregate means and seed variability](summary.csv), [all paired contrasts](contrasts.csv), [learning curves](learnability.pdf). Across 20 final actors × 32,768 final contexts, [direct replay](verification.csv) yielded no signed-task count differences; maximum FP32-versus-original-sampler coefficient error was 1.59e−7.

**Scope.** The unchanged [original confirmatory k0/k2 comparison](../../experiment_c/findings.md) found the same 50% final success and no supported sample-speed advantage. E tested a larger but still modest deterministic change of coordinates, not new information, a different architecture, or a perception model. Easy and full estimates overlap in tasks and training seeds; the intervals are descriptive and unadjusted.
