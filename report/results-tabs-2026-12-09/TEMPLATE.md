# Template for one results tab (shared by all tab writers)

Audience: the project lead assembling the paper narrative and presentation; readers know diffusion policies and RL
but not our run history. Goal: EVERY final result for ONE base model on ONE task (or suite), cleanly organized,
never mixing two models or two tasks in one table.

Notation (use exactly): K = number of denoising steps of the base policy; k = steering step counted from the noisiest
(k0 = initial noise, the only step DSRL steers; k = K-1 = last step). N = candidates per decision in best-of-N.
Success in % (convert fractions: .932 -> 93.2 %; keep the source's precision; double-check every conversion).
Gain = steered - base, in pp. Regret = pp lost vs the best step at the same N (lower is better).
Family names: "RL on the noise (DSRL)", "Guidance (gradient)", "Best-of-N (select)". Energies: "attractor",
"collision-aware attractor", "MC critic of the frozen policy", "DSRL critic", "hand-written energy".

Structure of each tab file (GitHub-flavoured markdown only: headings, paragraphs, bold, bullet lists, pipe tables;
no HTML, no images, no footnotes):

# <Model> on <task>
**Model card** - a 2-column table (Field | Value): base model and checkpoint; architecture; inputs; action dim and
chunk; K; task (what the robot must do); success definition and horizon; base success (each source/protocol listed
separately, with episodes); who ran the experiments (Charles = exp_0-exp_14 and his report; Michael = exp_15-exp_29;
use what the inventory says).
## Headline results
3-6 bullets, each one bold claim + the numbers + table reference.
## 1. RL on the noise (DSRL)
## 2. Guidance (gradient)
## 3. Best-of-N (select)
## 4. Hybrids and controls   (re-noise only, iterated select, select-then-guide, zero noise, structured noise, etc.)
## 5. Diagnostics            (authority, commitment, windows, headroom, step rules, base-eval variation)
## 6. Figures and videos     (files from report/presentation-assets-2026-12-09/00_INDEX.md that show this model/task)
Empty family -> one line: "Not run on this task." (or why, e.g. "LIBERO saturates").

Every table: a bold caption line just above it, "**Table 3.2 - <what it shows>**", then one plain line with the
protocol: source (exp_N section / Charles report JSON), episodes per cell, seeds, eval type (deterministic /
stochastic; final eval / mean of last 3), env steps. Columns with units in the header ("Success (%)", "Gain (pp)").
Bold the best value in each compared row/column and say in the caption what bold means. After a table, at most two
lines "How to read:" stating the takeaway with numbers.

Content rules:
- Only FINAL results go in sections 1-5. Preliminary numbers that have no final -> include, marked "(prelim.)".
  Superseded, retracted, invalidated, failed or confounded runs -> do NOT put in the main tables; list them in a
  separate file section at the end titled "## Did not hold (for the Did-not-hold tab)" with one bullet each:
  what, number, why it does not hold (quote the note's reason), source.
- Copy numbers exactly from the inventories. Where two inventories (or an inventory and STEERING-RESULTS / Charles's
  HTML) disagree, open the original note in /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_*.md
  (or /n/home12/mgjacob/CS2243Project-charles/report/assets/data/*.json) and use the final value; if unresolved,
  show both with sources.
- Include full k x N grids where they exist; prefer several small tables (one per energy / per policy) over one
  wide mixed table.
- Keep sentences short and plain. No speculation; caveats stated once, next to the number.
