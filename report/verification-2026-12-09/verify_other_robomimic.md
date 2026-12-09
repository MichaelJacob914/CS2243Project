# Verification: tab "Other robomimic policies" (2026-12-09)

Local file: report/results-tabs-2026-12-09/tab_other_robomimic.md (backup of the pre-fix copy: /tmp/tab_other_robomimic.orig.md,
diff /tmp/orm_diff.txt). Doc tab: node 0ddd560e-f93f in container 0979feb7-ed2d-4221-a27d-d5dfe843e75f (rev 2 -> 66).
Sources opened: exp_14 (Setup 'Data'), exp_15 (whole), exp_17 (whole), exp_19 (progress log 2026-12-03 22:40), exp_20 (whole),
exp_21 (purge/restore sections), exp_23 (whole), exp_28 (task list), STEERING-RESULTS-2026-12-06.md (sections 1, 5),
IN_FLIGHT_2026-12-03.md, report/presentation-assets-2026-12-09/appendix/michael_exp17_curves.png (viewed),
scripts/exp15/README.md line 53, raw row counts of /n/netscratch/qianqian_lab/Lab/mgjacob/exp20/td20/{a,b}/episodes.csv.

Note: the doc tab has NO "Did not hold" section (the local file does). Did-not-hold fixes below were applied to the local file
only; whoever owns the Did-not-hold tab should mirror fixes F10 and F11.

## Counts

| Class | Count | Notes |
|---|---|---|
| VERIFIED | ~205 numeric values | intro 1; A card 12; A headline 12; Table A.1 18 + adaptive 1; A.2 17 (200 eps, 3 targets, ≤10, 3.5, gate .248, 12 timings); A.3 12; A.4 11; A.5/A.6 3; B card 10; B headline 5; Table B.1 17 + adaptive 4; B.4 4; C 17; D 13; E 3; cross-model 12; Did not hold ~40 |
| DERIVED (arithmetic rechecked) | 8 | 15,800 rows = 8,000 + 7,800 = 79 x 200 (79 = 26 settings x 3 targets + base, exp20 'Sweep'); "largest of five gaps" (0 / 0.8 / 2.9 / 4.6 / 6.1); k0 below base 17 % in 5/5, k8 above in 3/5; C: 85 - 64 = 21; 16-21 pp; E: 16.0 - 8.1 = 7.9 (~8); B: +12 / +2 (also stated in exp17) |
| MISMATCH fixed | 9 | F1-F9 below |
| NOT FOUND removed | 4 | R1-R4 below (task glosses with no source) |
| Wording fixes (non-evidence references) | 9 | "Not stated in the inventories" x8 + "inventory ambiguity A4" (inventories are not evidence) |
| Citations added / sharpened | ~72 | ~63 in both doc and local (incl. 5 new "Model card" source lines and 1 overview-table source note), ~9 local-only in Did not hold |

No number in a table was wrong. All Table A.1, A.3, A.4, B.1, C.4, D.1 values match the sources exactly.

## Fixes (old -> new; both doc and local unless marked)

- F1 Cross-model notes: "the gain of steering at the window step over k0 grows with the gap" -> "... should grow with the gap"
  (exp17 'Re-plan (2026-12-01 late)'). exp17 states it as a prediction, not a finding.
- F2 Cross-model notes: "Only td20 keeps its step effect after the input control." -> "Of the two policies in this tab with an
  input-matched k0 control, only td20 keeps its step effect (Tables A.1, B.1)." Transport td100, Avoid and pi0.5 had no
  input-matched k0 arm (exp17 '2026-12-02 evening': the control was run on td20 and DP transport_mh only), so "only td20"
  over all five gap-study policies was unsupported.
- F3 Cross-model notes: "window statistics pooled over 42-56 DPPO-zoo policies (exp15 section 7, exp17)" -> "pooled over 42
  DPPO-zoo checkpoints (exp15 Setup 'Policies') / 56 policies (exp15 section 7; exp17 'Re-plan')". The 56 are all policies of
  the window study, not 56 DPPO-zoo policies.
- F4 Table A.2 source: "exp20 (job 65936397 + continuation), result as stated in exp23 and STEERING-RESULTS" -> "exp20 'Sweep'
  (td20 run e20-rm-td20-sh 65936397), continued as 66001456 (exp19 progress log 2026-12-03 22:40); result as stated in exp23
  'td20 select' ("Gradient guidance (exp20) is also ≈ 0") and STEERING-RESULTS-2026-12-06 section 1 ("transport / td20: null
  for every setting") and section 5". The 12-04 continuation 66209203 was CANCELLED (exp21 'Asset purge and restore').
- F5 Table A.2 cell: "(stated jointly for transport and td20)" -> adds the exact STEERING-RESULTS section 5 quote "neither family
  moves success (|gain| ≤ .10, se .035, no k structure)" and that it covers both gradient and select.
- F6 Table A.2 how-to-read: "The output files hold 15,800 episode rows = 79 conditions x 200 episodes (derived)" -> "Derived from
  the raw CSVs (row counts rechecked 2026-12-09): exp20/td20/a/episodes.csv 8,000 + exp20/td20/b/episodes.csv 7,800 = 15,800 rows =
  79 conditions (26 settings x 3 targets + base, per exp20 'Sweep') x 200 episodes". Rechecked with wc -l (8,001 and 7,801 lines
  incl. header). Value unchanged.
- F7 C model card "Who ran it": "Matthias ran Tool Hang DSRL with 3 seeds and k0 controls (referenced in exp17...)" -> "Matthias's
  Dec 2 report covers Tool Hang DSRL with 3 seeds, and he runs the Tool Hang k0 controls (k0 actor_noise_critic, k0 kick) (exp17
  '2026-12-02 evening'; no numbers in our files)". exp17 says the controls were being run, not that they finished.
- F8 B model card "Who ran it": "exp17 (seeds 2-5, input-matched k0)" -> "exp17 (seeds 2-5; input-matched k0 seeds 1-3)"
  (exp17: e17-xt-dptm 65750932 "seeds 1-3"; final s1 .68, s2 .64, s3 .52).
- F9 B.6 figure row: "DSRL curves, step 0 vs step 2, 3 seeds (drawn to ~1.15M)" -> "n = 3 seeds per arm; seed mean drawn to ~1.15M
  ("where every seed has reached"), thin seed lines to 2M (checked against the PNG)". A.6 row: "3 seeds, base dotted" -> "n = 3
  seeds per arm (earlier snapshot; the 5-seed final is Table A.1), base dotted (checked against the PNG)". B card base:
  "("base not measured", exp17 figure)" -> "panel title in appendix/michael_exp17_curves.png" (verified in the image).
- F10 (local only, Did not hold) exp20 td20 seed-1 replicate: "never ran (65939024 waited on a calib.json; the 12-04 continuation
  66209203 was cancelled when the asset restore failed). Source: exp20, exp21." -> "never ran: 65939024 (afterok:65936397, exp20
  '[2026-12-03 16:35]') "will not start (afterok unmet)" after 65936397 reached its 5 h limit (exp19 progress log 2026-12-03
  22:40). Source: exp20, exp19." 66209203 was the main sweep's continuation, not the replicate (exp21 line 167-168, 183).
- F11 (local only, Did not hold) seed-1 discrepancy: removed "(inventory ambiguity A4)" (inventory is not evidence); added
  "exp17's 2026-12-02 gap table also lists s1 .51 / .57 as "earlier runs (exp15)"" and sources exp17 2026-12-02 gap table and
  '[2026-12-03] Overnight results'.
- Wording: "Not stated in the inventories." -> "Not stated in the notes." (B, C x2, D x2, E x2); "Layer sizes not stated in the
  inventories." -> "... in the notes." (A).

## Removals (NOT FOUND in any source)

- R1 C card Task: "robomimic tool hang (assemble a frame and hang a tool on it)." -> "robomimic tool hang."
- R2 D card Task: "robomimic square (pick up a square nut and place it on a peg)." -> "robomimic square."
- R3 E card Task: "robomimic lift (lift a cube)." -> "robomimic lift."
- R4 A card Task: "(same task as the robomimic transport tab): hammer out of a container, trash cube cleared from the bin,
  hand-over, place in the bin." -> "(same task as the robomimic transport tab)." (local: "tab_transport.md"). No note describes
  the td20 task this way; the transport tab carries the sourced description (exp13 phases).

## Citations added / sharpened (both doc and local unless marked)

- New source line under every "Model card" heading (A: exp15 Setup + sections 1, 6; exp17 2026-12-02 / Re-plan / 12-03 night;
  exp20 'Code', 'Sweep'; exp21 purge section; exp23 'td20 select'. B: exp15 Setup + section 1; exp14 Setup 'Data'; exp17 Re-plan
  and 12-03 entries; figure panel. C: exp15 Setup + section 1; exp17 '2026-12-02 evening'. D: exp15 Setup + section 1. E: exp15
  Setup + section 3; exp21 purge section). Overview table: note that its sources are in sections A-E.
- Intro: "(exp15)" -> "(exp15 section 1)" for the DP CNN quote.
- A card: checkpoint "(... "DPPO's transport mlp ta8 td20", exp15 section 6; checkpoint "@8000", exp20 'Code')"; success/horizon
  "(exp15 'Results' header)" and "max steps "as in the DSRL configs" (exp20 'Sweep', UNSTATED CHOICES: 300 / 400 / 800 for can /
  square / transport; td20 not listed separately)" (old: "max 800 env steps", no source); base 17 % "(exp15 section 6, "base
  .17")"; base .14 "(exp17 progress log 2026-12-02, gap-study table)"; base 13 % "(exp23 'td20 select': "Base success .13", ...;
  deterministic DDIM base per exp20 'Sweep')"; window "(exp17 'Re-plan (2026-12-01 late)')", "(derived from the gaps listed
  there: 0 / 0.8 / 2.9 / 4.6 / 6.1)", "(exp15 section 6, "rule k8")"; asset note "(exp21 'Asset purge and restore (2026-12-04)')",
  "(exp23 'td20 select', added 2026-12-06)".
- Table A.1 source: "exp15 section 6 (seed 1, "k0 .04, rule k8 .26"); exp17 progress log '[2026-12-03 night] td20 gap study final'
  (s1-s5 state-only k0 and k8, s2-s4 input-matched k0; means .02 / .19 / .06)". Quote "the step itself matters" now carries
  "(exp17 '[2026-12-03] Overnight results', written at 3 of 4 finished seed pairs)". Adaptive 10 % "(exp15 section 6, "adaptive
  .10")". Base comparison bullet: "(derived from Table A.1 and the exp15 base .17). Against exp17's stochastic base .14, s4 k8
  (14 %) ties it."
- A.2 gate bullet "(exp20 'Gate')". Table A.3 source: "exp23 section 'td20 select (job 66586242, completed in 2 h 08 min; added
  2026-12-06)'". exp28 bullet: "(exp28 covers square, can and transport only: exp28 'Data' and exp28b)".
- Table A.4 source: "exp15 section 6 'Other RL methods'"; "offsets 0 / 5 / 10 per scripts/exp15/README.md line 53, "OFF 0 / 5 / 10""
  (old: "per the exp15 README"). A.5: "(exp17 'Re-plan (2026-12-01 late)')", "(exp15 section 6)".
- B card: window "(exp17 'Re-plan (2026-12-01 late)')", "(exp15 section 1 table)"; spread "(exp15 section 1: "~100–1000× less
  spread", "λ1 ≈ 0.001 vs 0.1–0.9")". B headline: "(sections B.4, B.5; exp15 section 1)". Table B.1 source: "exp17 progress log
  '[2026-12-03] Overnight results' (state-only k0 and k2, final 2M) and '[2026-12-03 afternoon]' (input-matched k0 final 2M; means
  .51 / .63 / .61; s4 / s5 at 1.15M)" (old: "exp17 (final 2M, 2026-12-03)"). Adaptive "(exp15 section 1 table, seed 1)". B.5
  "(exp15 section 1)".
- C card success "(exp15 'Results' header)". C headline "(derived: 85 - 64)". Table C.4 source: "exp15 section 1, table row 'DP
  tool_hang (8)' ("CEM k1 .85, k2/k3 .80, k0 .64, k4 .63"); eval size from exp15 'Results' header". "16-21 pp (derived)". C.5
  "exp15 section 1".
- D card spread "(...; exp15 section 1)". Table D.1 source: "exp15 section 1, table row 'DP square_mh (8)' ("DSRL k0 .91 / k2 .89 /
  adaptive .90")". D.4: "table row 'DP square_mh (8)' ("CEM k0 .87, others .68–.81")". D.5 "(exp15 section 1)".
- E card checkpoint "(..., exp15 Setup 'Policies'; restored ..., exp21 'Asset purge and restore (2026-12-04)')". E headline
  "(16.0 - 8.1 = 7.9, derived)" and "(exp15 section 3, "lift 8.1 vs 16.0")". E.2 "(exp20 'Code' lists can, square, transport and
  td20 only; exp23 'Design': "lift is not in GUIDE_TASKS")". E.5 quote "(exp15 section 3)".
- Cross-model: "(exp17 'Re-plan (2026-12-01 late)')", "exp15 section 6: "Adaptive k never beat ...""; see F1-F3.
- Did not hold (local only): every "Source: exp17" sharpened to the dated progress-log entry ('2026-12-02 gap table',
  '[2026-12-03] Overnight results', '[2026-12-03 afternoon]', '[2026-12-03 night]'); step-effect item: "Source: exp15 section 1;
  exp17 '[2026-12-03 afternoon]'; IN_FLIGHT_2026-12-03 'Done'"; base comparison item notes the .14 tie (as in Table A.1 bullet).

## Could not decide / flagged

- scripts/exp15/README.md is not on the brief's evidence list, but the exp15 note delegates to it ("see its README for every
  command"); kept as the cited source for the DPPO block offsets 0 / 5 / 10.
- td20 max episode length: no note states it for td20 (exp20 lists 300 / 400 / 800 for can / square / transport "as in the DSRL
  configs"); cfg/adsrl/transport_td20.yaml says 800, but configs are not evidence, so the tab now says "not listed separately".
- Dataset-name glosses kept: "multi-human" for transport_mh is supported by exp14 Setup 'Data'; "multi-human" (square_mh) and
  "proficient-human" (tool_hang_ph) are robomimic naming conventions with no note stating them.
- "k8 above the base in 3 of 5 seeds" depends on the base: vs exp15 .17 it is s1, s3, s5; vs exp17's stochastic .14 s4 (.14) ties.
  Both are now stated.
- The exp17 curves figure is the 3-seed snapshot (n = 3 per arm in the legend), not the 5-seed td20 final; now labelled.
- The doc's B.1 bullet says "see Did not hold for the seed-1 discrepancy", but the doc tab has no Did-not-hold section (it lives
  in the separate Did-not-hold tab, not in my scope).
- How the td20 guidance sweep finished after the 2026-12-03 purge (66001456 continuation; 66209203 cancelled; checkpoint missing
  on 12-04) is not stated in any note; the raw row counts show all 79 conditions x 200 episodes exist.
