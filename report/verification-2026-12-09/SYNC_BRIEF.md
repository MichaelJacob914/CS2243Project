# Sync brief: make doc tabs match the verified local markdown (2026-12-09)

The local files in report/results-tabs-2026-12-09/ are the verified versions (audit reports in
report/verification-2026-12-09/verify_*.md). Some doc tabs lag behind them. Make each assigned doc tab's content equal
to its local file, MINUS the file's final "## Did not hold" section (that content lives in the Did not hold tab;
for tab_did_not_hold.md itself, upload everything).

Doc: container C = {"kind":"project","id":"0979feb7-ed2d-4221-a27d-d5dfe843e75f"}. Load tools with ToolSearch
"select:mcp__claude_ai_Claude_Docs__read,mcp__claude_ai_Claude_Docs__update,mcp__claude_ai_Claude_Docs__export,mcp__claude_ai_Claude_Docs__query,mcp__claude_ai_Claude_Docs__guide"
and read guide items ["topic.index","topic.editing","topic.comments"] once.

Per tab:
1. Comments: query the tab's comments. If any block carries a comment thread, do NOT replace or delete that block;
   edit around it with find-based text replacements, and list the thread in your report.
2. Compare: export the tab to markdown, save it under /tmp/sync_<tab>/doc.md, and diff it against the local file
   (minus "Did not hold"). Small differences in escaping/whitespace/table formatting are fine.
3. If the content differences are a handful: fix them with find-based replace ops
   ({"op":"replace","target":{"kind":"find","text":"<exact current text>"},"with":{"as":"text","from":{"kind":"inline","content":"<new>"}}}).
   If they are many (dozens of citations/rows): rebuild the tab: read its outline to get every top-level block id;
   ONE update: replace the first top-level block (ifHash + ifRev from your read) with part 1 of the local markdown,
   and delete all other top-level block ids (several ids + ifRev); then append the remaining parts in order with
   insert {"kind":"root"} side "end". Split parts at "## " headings, roughly 25-30 KB each.
4. Re-export and diff again; report what still differs (should be formatting only).
Rules: touch only your assigned tabs; never edit local files (they are the source of truth) except to save temp
copies under /tmp; no Python on the login node (diff/grep/sed fine). Final message: per tab: method (targeted /
rebuilt), number of changes, remaining diffs, comment threads found.
