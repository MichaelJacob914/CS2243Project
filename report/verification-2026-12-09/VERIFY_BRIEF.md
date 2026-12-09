# Verification brief (shared by all verifiers) - 2026-12-09

The user: "make sure we have citations for every result we produce, or you should verify them. I don't want
hallucinations." The results doc (Claude Docs, container {"kind":"project","id":"0979feb7-ed2d-4221-a27d-d5dfe843e75f"})
was written by agents from agent-made inventories. Your job: verify EVERY number in your tab(s) against the ORIGINAL
sources, fix what is wrong, remove what has no source, and make every table/claim carry a citation.

## Original sources (the ONLY things that count as evidence)
- Michael's notes: /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/exp_15..exp_29_*.md,
  STEERING-RESULTS-2026-12-06.md, IN_FLIGHT_2026-12-03.md; summaries/CSVs under .../adsrl_window/figures/exp*/;
  raw per-episode CSVs under /n/netscratch/qianqian_lab/Lab/mgjacob/exp*/ (read-only).
- Charles's notes and report: .../adsrl_window/exp_0..exp_14_*.md (also in /n/home12/mgjacob/CS2243Project-charles/),
  /n/home12/mgjacob/CS2243Project-charles/report/index.html, report/README.md, report/windows/,
  report/assets/data/*.json (read-only).
- NOT evidence: report/results-inventory-2026-12-09/*, report/results-tabs-2026-12-09/* (they are what you check),
  the HTML page in report/combined-2026-12-08/, anything you remember.

## Procedure per tab
1. Work from the local markdown copy (report/results-tabs-2026-12-09/tab_<x>.md) to list every table and every number
   in prose/bullets; then check each against the source the table names (open the source; grep for the value and its
   context; confirm it is the same quantity: same task, policy/cell, k, N, energy, metric, seeds, eval type).
2. Classify each number: VERIFIED (appears in the source as stated; unit conversion fraction->% counts as verified),
   DERIVED (simple arithmetic from verified source numbers - recheck the arithmetic; mean/subtraction/sum only),
   MISMATCH (source says something else -> correct it to the source value), NOT FOUND (no source contains it ->
   REMOVE it from the doc; if a whole row/table is unsourced remove it; if a headline depends on it, rewrite or drop
   the headline). Counting from raw episode CSVs with awk is allowed only where the tab already says "derived from
   raw CSV"; recheck such counts; do not add new raw-CSV analyses.
3. Citations: every table must have a protocol/source line naming the exact file(s) and section or JSON key/CSV
   (e.g. "Source: exp_28_robomimic_value_2026-12-07.md, section 'Results', table 2; figures/exp28/can_summary.txt").
   Every number in prose/bullets outside a table must either cite a table in the same tab ("Table 3.2") or carry its
   own source in parentheses. Add or sharpen citations where missing or vague ("exp28" alone is too vague when the
   note has several tables: name the section).
4. Apply fixes to BOTH the local markdown file and the doc tab:
   - Load tools: ToolSearch "select:mcp__claude_ai_Claude_Docs__read,mcp__claude_ai_Claude_Docs__update,mcp__claude_ai_Claude_Docs__guide"
     and read guide topic.index once (reads: outline / view with parentId / search).
   - Text fixes: update(ref={"object":"node","id":"<node>"}, engine="prose", container=C,
     payload={"ops":[{"op":"replace","target":{"kind":"find","text":"<exact current text, long enough to be unique>"},
     "with":{"as":"text","from":{"kind":"inline","content":"<new text>"}}}]}). Several ops per call are fine.
   - Removing a row / block or rewriting a whole block: read it first (view + parentId) and use block ids with
     ifHash + ifRev guards, as the guide says. Never touch tabs other than yours.
5. Write a report: report/verification-2026-12-09/verify_<tab>.md with: counts (verified / derived / fixed /
   removed / citations added), then EVERY fix and removal (old -> new, source and line), then anything you could not
   decide. Be literal; do not summarize away details.

## Rules
- Login node: no Python, no heavy compute; cat/sed/grep/awk/head fine. Modify nothing outside your tab files, your
  doc tab(s) and your report.
- Never "fix" a number toward the inventory; only toward an original source. If two original sources disagree, keep
  both with their sources (that is not a hallucination) and note it.
- Final message: path of your report, the counts, and the 5 most important fixes/removals.
