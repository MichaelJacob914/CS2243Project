# Checkpoint 2 — A/B numerical validation

**Verdict: accepted for A/B and proceeding to C learner validation.** This approves the finite-grid oracle, not a general assertion of superior intermediate reward or faster learning.

The independent [reference](reference.cjs) uses plain Node, separate mixture-component posterior updates, one-transition-at-a-time backward bisection, numerical integration of the normal density, and direct polygonal segment/slab tests. No project sampler, pilot outputs or implementation functions are used to compute the reference predictions. Published CSVs are read only to compare. A distinct random draw bank was used for direct execution checks.

| Test | Independent result |
| --- | --- |
| Published finite grid: four step counts × three actuators × six goals | 2,952 rows; maximum probability discrepancy 6.83e−12. |
| Bounded command witnesses directly executed, polygonal path vs feasible intervals | 133,632 paired path/configuration executions, **zero** route or endpoint predicate disagreements. Endpoint-product maximum discrepancy 4.89e−15. Draws recur across configurations; these are checks, not independent statistical replicates. |
| K=20 initial max landing; native nominal joint success at 0 / 2 / 6 / 11 | 0.23584674; 50.0000% / 50.2601% / 59.8054% / 28.6707%. |
| Safe reversal at 0 / 8 / 11 / 14 | 100.000% / 66.320% / 17.822% / 0.000%. Sustained .75/.25 first crossings: 8 / 11; covariance-matched Gaussian 7 / 9. |
| A: finite fixed-start cosine branches, including other model/budget/event cells | 1,568 entries; maximum difference 0.000121732, within analytical midpoint probability error 1/(2×4096). Nominal crossings at K=8/20/40/96: (3,4), (8,11), (16,22), (37,51). |
| B: native/kick/two physical/zero/permuted/prior-centered/pass/attainable RMS arms; nominal and transferred geometry | 1,046 individual finite population entries; max error for route, endpoint, or exact product 6.95e−12. Independent reference includes physical output translation in the goal-conditioned control and integration over pass-only, actuator-only and both-feasible route regions; allowing either global action or pass does not make the success probability the product of separate union marginals. |
| Nominal native best over first vs common displacement | +9.8054 pp native vs +0.1416/+0.3338 pp at physical .25/.50; do not round a small positive effect to an exact tie, or call it practically material. |
| Original repository implementation as opposed to second independent code | Inspected B's separate test through the real FP64 DDIM sampler: 2,621,440 path/configuration checks, zero disagreements, maximum coefficient error 4.45e−15. |

**Mechanism.** With unit box radii the feasible sets are Cartesian products and the route and landing seeds independent. Joint oracle success is their product, not the minimum of their probabilities. An initially impossible landing can become reachable only through movement of the landing interval relative to the goal. Permutation demonstrates the difference between marginal reach and original-path identity; it need not leave a finite paired sample exactly unchanged. Preserving a specific prequalified trajectory is a separate conditional question. At .30 the finite final tail and exact clean flow have different bound equality; a strictly squashed actor cannot generically reproduce an isolated boundary action. The native peak at .31/.35 does not license a claim for an initially reachable target. No evidence here identifies a strategic mode transition as necessary.

**Issues.** Major: the goal-recentered policy originally inherited the wrong nominal baseline in the path strata. Lead corrected the translated baseline to `original_landing + goal*(1−J0√a0)`; verified in the main curves and strata. The corresponding conditional deadline was corrected too; independently reaggregating all 124 deadline denominators and indices after the fix gave no disagreement. Minor: report k=11 as the nominal end crossing, not strictly after the crossing. The full CPU/GPU learner gate remains separate.

Reproduce the independent comparisons with `node crosscheck.cjs` from this directory; see [reference numbers](reference.json) and [A/B comparison counts](crosscheck.json). Statistical reaggregation of saved path indicators is a separate test, not another execution benchmark.
