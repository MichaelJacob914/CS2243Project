# Autonomous loop prompt (steering project, CS 2243)

Paste after `/loop ` in the tmux Claude session (no interval, so the loop paces itself):

Steering project (CS 2243, worktree steering-timing-poc-20261021/adsrl_window). Each iteration:
1. Check where things stand: `squeue -u mgjacob` and sacct for the e24/e25 jobs. Read
   STEERING-RESULTS-2026-12-06.md and the newest exp_*.md notes.
2. Analyze every finished batch with its summary script. Record the numbers next to the predictions in the exp
   note and in STEERING-RESULTS. Rebuild the exp24 figures when their inputs change. Say plainly what held and what
   did not.
3. Decide the next step from the evidence. Pick the weakest link in the workshop-paper story (CIs, replication,
   mechanism, a second domain) and the cheapest experiment that settles it. Launch only work that tests a stated,
   falsifiable prediction. Write the prediction in the exp note before launching. DSRL work only when it has a
   principled reason and a written prediction.
4. Compute rules (CLAUDE.md, RULES.md section 4): submit_guard.py for every submission; at most 40 jobs in total;
   packed multi-run CPU jobs (about 28 CPUs) on kempner_cpu or shared; never sprays of 1-CPU jobs; chains of at most 3;
   walltime from measurements. No compute on the login node. Never cancel or touch other agents' jobs. Keep the CPU
   queue busy with useful packed work, not filler.
5. Every few iterations, add a short dated "where we are" entry to STEERING-RESULTS: the claims that are solid, the
   weak ones, and what is running.
Pacing: while jobs run, wake about every 20-30 min. When nothing is running and nothing principled is left to run,
write the status entry and stop the loop.
