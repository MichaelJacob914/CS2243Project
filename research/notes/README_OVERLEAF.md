# CS2243 Gaussian-mixture notes — concise version

- **`main.tex`** is the rewritten, shorter research report (Overleaf main document).
- **`main_detailed.tex`** preserves the previous 26-page report and its full derivations, tables and gallery; change Overleaf's Main document setting to compile it.
- **`EDITORIAL_PLAN.md`** explains what was reorganized and what was preserved.
- **`figures/`** stores static evidence for both versions.
- **`animations/`** contains three explanatory GIFs (not animated in a PDF).
- **`data/`** contains original numerical CSVs. The report's step coordinates come from `data/schedule.csv`.
- **`analysis_scripts/`** and `source_notes/` include reproduction scripts and original technical notes.

Upload the ZIP in Overleaf: New Project → Upload Project. Use pdfLaTeX and compile `main.tex`. Numerical research code originally lives under `research/toy_experiments/mixture/` in the full CS2243Project repository; the notebook/report archive is not a standalone replacement for the whole repository.

The revised report includes **new**, lightweight exact-score Gaussian-mixture experiments with up to 16 modes in 15 active dimensions, plus a controlled 32D ambient Gaussian-background check. See `MULTIMODAL_README.md` for precise definitions, reproduction commands, matched-separation controls, independent scrambled replications, and local-compute recommendations. These experiments remain one-shot nearest-center toy decisions, not learned robot-policy validation.

### Report versions

- `main.tex`: current 9-page concise report, including separability and new multimodal results.
- `main_detailed.tex`: current expanded technical report (29 pages), including the new section.
- `main_prior_concise.tex`, `main_prior_detailed.tex`: unchanged reference versions from before this update.
- `sections/multimodal_separability.tex`: the shared new LaTeX section.
- `MULTIMODAL_README.md`: numerical methods, uncertainty, code, and CPU reproduction.
- `LOCAL_EXTENSION_PROMPT.md`: optional local learned-denoiser extension; not required for the completed exact-score toy.
