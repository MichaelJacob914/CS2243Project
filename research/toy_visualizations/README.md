# Visual guide to the trajectory toy

[Contact sheet](contact_sheet.png) · [Captions](FIGURE_CAPTIONS.md) · [Evidence and numerical filters](SOURCE_MAP.md) · [Placement guide](INTEGRATION_SUGGESTIONS.md)

1. [Trajectory task](figures/01_trajectory_toy.pdf): what counts as success, and what each coefficient controls.
2. [Critical window](figures/02_critical_window.pdf): one reconstructed path alongside the measured population curve.
3. [Attainable versus learned](figures/03_attainable_vs_learned.pdf): a larger feasible set need not yield a better actor.
4. [Experiment roadmap](figures/04_mechanism_framework.pdf): which experiment answers which question.
5. [Timing counterexample](figures/05_timing_counterexample.pdf): why the nominal ordering need not transfer.

From this directory run `python scripts/render.py` with NumPy, Matplotlib and Pillow. The [editable source](scripts/render.py) locates the original project tables relative to itself and writes PDF, editable-text SVG, PNG and the contact sheet. No policy checkpoint, training, inference or simulation is used.
