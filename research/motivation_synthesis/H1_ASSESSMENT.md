# H1: distinguish editing the action from observing the latent

**H1a — Reward-aligned intervention geometry.** Holding the task, actuator and its budget fixed, does a small command change task margins more predictably or with better conditioning at an intermediate step? The relevant map is **command → decoded trajectory → signed task margins**. A large margin derivative need not point toward joint success, and good local conditioning need not put the feasible region inside a bounded command box.

**H1b — Representation-based learning efficiency.** Holding *when and how the command acts* fixed, does replacing the controller’s observed seed with prefix coordinates improve its reward-only learning curve? This is an input comparison, not a question about derivatives of the decoder. The draft’s H2 is broader: changing action time can change both the attainable reward and the optimization problem even with identical observations.

### H1a: what the existing directional diagnostic shows

The [saved Jacobian probes](../toy_experiments/critical_window_abc/experiment_c/mechanism_diagnostics.csv) already evaluate the relevant local map, not just latent drift. The [implementation](../toy_experiments/critical_window_abc/experiment_c/diagnostics.py) uses the route clearance and two signed landing margins, normalized by the fixed scales .35 and .10, respectively. It evaluates a route-suffix table slope and analytic landing slope on common uniform commands, before actor squashing. The route margin depends on one command coordinate; the two opposing landing margins depend on the other. The two Jacobian columns are therefore orthogonal **by design**.

| Action step | Route row norm | One landing row norm | Median condition number |
|---:|---:|---:|---:|
| 0 | 1.533 | 2.358 | 2.176 |
| 2 | 1.520 | 2.317 | 2.155 |
| 6 | 1.446 | 2.072 | 2.026 |
| 11 | .934 | 1.478 | 2.239 |

Readout: filter the CSV to terminal budget 32,768 and group by step; the geometric summaries repeat across seeds on the same fixed probes, not five independent Jacobian estimates. Entries are medians over probes; the condition number is the median singular-value ratio on full-rank probes (no observed rank loss). It counts **both** landing rows. These are derivatives with respect to the native bounded command, not positions in physical units or derivatives with respect to the actor’s pre-tanh outputs.

Step 6 has a modestly more balanced local map than step 0 under these margin units, but **both typical sensitivities decrease**. There is no newly discovered steering direction: the axes are specified in the model. Neither these norms nor the increase in attainable success measures predictability across novel contexts. The latter increase can instead arise because the retained center moves a finite command box into reach of new endpoints ([B](../toy_experiments/critical_window_abc/experiment_b/findings.md)). On feasible hard misses, the learned critic gradient’s mean cosine toward a successful command is only +.018 at k6; that is a **critic** diagnostic on a selected stratum, not the margin Jacobian.

**Assessment:** limited descriptive evidence of better relative conditioning at one step in one coordinate system; no general evidence that reward-improving directions are larger, more predictable, or easier for a robot to use. A binary success indicator is locally flat away from its thresholds. Recomputing its derivative, the existing margin Jacobians, or the prefix-to-seed derivative would not resolve the remaining question. We therefore summarized archived probes rather than generating new trajectories. A discriminating robot measurement would compare direction-to-margin predictions on held-out, matched states at a common physical edit budget, separately from the learned selector; no such comparison is claimed here.

### H1b: a controlled negative result, not equivalence

[Follow-up E](../toy_experiments/critical_window_abc/followup/REPORT.md) crossed action step (0/6) with observed features (seed/fixed k6 prefix), holding task features, dimension and reward/update budgets fixed for the actor and noise critic. These are deterministic coordinates of the same draw, not extra information. Step 6 differs more from the seed than step 2 (RMS .01843 vs .00606), but both are close on a unit-variance scale.

At fixed k6 the prefix changed final success by **+.007 pp** (paired 95% interval −.124 to +.139) and early mean success-area by **+.012 pp** (−.037 to +.062). At fixed k0 the early-area interval also spans zero. On easy targets alone k6 lost 4.26 pp of learned success with seed inputs despite a ceiling loss of only .88 pp. Five paired training seeds—not test paths—are the replications. [Paired contrasts](../toy_experiments/critical_window_abc/followup/e/contrasts.csv).

**Assessment:** no supported learning advantage for these raw prefix features. This does not exclude benefits from learned features, a different prefix or a more informative observation in robotics. It does not refute H1a. Nor do faster robot learning curves alone establish H1b: changing action time changes the intervention as well.
