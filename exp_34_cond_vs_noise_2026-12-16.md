# exp34: condition-induced vs noise-induced variance, and when each is decided (2026-12-16)

User (2026-12-16 ~14:15): "dont forget about the measuring the class induced variance versus noise induced variance, I
think those experiments will be super informative, particularly in intentionally ambigious settings". Also: prioritize
the pi0.5 adaptive runs (e17-ad-s0), and work fast. Do not ask questions; decide, log the decision, report it.

## Question
In a conditional diffusion model, the output varies because of the condition (class or prompt) and because of the noise.
1. How large is each share?
2. At which denoising steps is each decided?
3. How do both move when the condition is ambiguous: near classes, low CFG, homonym prompts, a vague robot instruction?

The steering link: noise-based steering (best-of-N, DSRL) has authority only where the noise still decides something.
A condition-like steer (gradient toward a target) only works while the condition can still change the outcome. The two
windows predict where each method should act.

## Design, images (`scripts/exp34/cond_vs_noise_images.py`)
- **Groups:** 24 anchor classes, seeded. Each anchor gives:
  - a "near" (ambiguous) group: the anchor plus its 3 nearest classes in the model's own class-embedding table;
  - a "random" group: the anchor plus 3 random classes.
  - Every group shares 8 noises across its classes.
- **decomp:** ConvNeXt-Base penultimate features of the final images. Split into between-class (condition) and within-class (noise) variance. DiT is run at CFG 1, 2 and 4.
- **swap:** class a before step k, class b from step k on; k = 0..20. Read p_a, p_b and a feature position between the two class means. This gives the window in which the condition is decided.
- **branch:** at step k, 4 re-noised branches. rho_noise(k) = 1 - E[Var_branch] / E_c[Var_n], plus top-1 agreement of the branches. This gives the window in which the noise is decided.
- **Models:** DiT-XL/2 (latent, CFG 2) and ADM-256 conditional (pixel, unguided).

## Design, robotics (next)
- pi0.5 on LIBERO-Object; each scene has several candidate objects.
- Per initial state: specific instructions (one per object) and the vague instruction, each with M noises.
- Measures:
  - the action-chunk variance split into prompt and noise parts;
  - a prompt swap at flow step k (cache A before k, cache B after);
  - rollouts recording first_lifted for the outcome-level split.
- Existing data point (exp21 wave 2): with the vague prompt, the base lifts a non-instructed object first in 61 of 200 episodes, so the noise does pick the object.

## Predictions (written before any run)
- C1: the condition share between / total is much larger in random groups than in near groups. Random > .6 at CFG 2.
  Near < .4, i.e. near groups are noise-dominated. Lower CFG lowers the condition share in both.
- C2: the condition is decided early. In swap, the final image follows class a (p_a > p_b) once k >= 6 of 20 for random
  pairs. Near pairs are decided later (k >= 8-10): between near classes the deciding features are finer.
- C3: the noise is resolved at least as early as the condition. rho_noise(k) > .5 by k = 4 (exp32 ADM: tau_var = 2),
  but top-1 agreement in near groups stays below 1 until later than in random groups: noise still flips near-class
  identity in mid steps.
- C4 (steering link): in near groups, the gap between "noise resolved" and "class decided" is where best-of-N at step k
  can still change class identity; in random groups there is no such gap.
- Falsified if near and random groups have the same condition share (|difference| < .1), or swap windows coincide.

## Log
- 14:20 Decisions made without asking (user: decide, do not ask):
  - e17-ad-s0 (pi0.5 adaptive k, LIBERO-PRO) is the robotics priority and stays queued. Slurm refused to move a pending job to kempner ("must request a gpu"), so it stays on requeue. Slurm's estimated start is 20:30 today.
  - GR00T / RoboCasa waits behind it. The env build continues on CPU.
  - exp34 needs no new GPU: it runs as `srun --overlap` steps inside e32-dit-t2i 2903884, whose A100 sits at 41% utilization and 11 of 40 GB. The 4-GPU cap is kept.
  - e32-adm-inv is at 99% utilization, so I left it alone.
- 14:20 DiT smoke started (1 anchor = 1 near + 1 random group) inside 2903884.
  - The first version ran the class swaps 8 samples at a time. They are now batched over all pairs and k.
- Wrote `scripts/exp34/cond_vs_noise_pi05.py`:
  - actions mode: decomp / swap / branch on the first chunk of 100 initial states;
  - rollout mode: vague, instructed, and vague->instr or other->instr swaps at flow steps 2, 4, 6, 8, recording success and first_lifted.
- 14:35 DiT smoke (1 anchor, old unbatched code, 4.4 min/group). Classes 541, 542, 762, 641 (near) and 541, 365, 600, 28 (random). One group each, so this is no evidence yet:
  - **Condition share** (between / total):
    | Group | CFG 1 | CFG 2 | CFG 4 |
    |---|---|---|---|
    | near | .18 | .44 | .63 |
    | random | .32 | .51 | .67 |
    - The direction matches C1: lower for near groups and rises with CFG.
  - **Swap** (feature position, 1 = first class), by k:
    | Group | k8 | k10 | k12 | k14 | k16 |
    |---|---|---|---|---|---|
    | near | .23 | .39 | .61 | .82 | .97 |
    | random | .12 | .25 | .51 | .84 | .99 |
    - The class is decided around k10-14 of 20 in both groups. That is later than C2 predicted (k>=6), and in this group near is not later than random.
  - **rho_noise(k):** ~0 up to k10, then .16/.27 at k12, .42/.51 at k14, .66/.76 at k16, .90/.92 at k18. Under this re-noising, the noise-driven feature variance is resolved over the same k12-18 range in which the class is decided.
- 14:36 Full DiT run launched: 24 anchors = 48 groups, batched swaps, overlap step in 2903884; output in $SCRATCH/exp34/dit.
- 14:45 The first pi0.5 smoke ran out of GPU memory (XLA, 1 GB allocation) inside 2903884: the exp34 DiT run holds 20 GB there, e32-dit-t2i 11 GB, 40 GB in total.
  - Retried with batch 16 as an overlap step in e32-adm-inv 2805579 (20 GB free).
  - Cost: this slows adm-inv while the smoke runs. Accepted, because exp34 is a user priority.
- 15:00 pi0.5 smoke (task 0 init 0: alphabet soup, 6 objects, M=8, 261 s), batch 16 as an overlap step in 2805579:
  - **decomp:** the prompt carries the first chunk. Between-prompt share is 1.006 / 1.135 = .89; noise share .11.
  - **Noise variance of the chunk:**
    - instructed prompt .078;
    - other-object prompts .13-.21;
    - vague prompt .146, about 2x the instructed prompt: with the vague prompt, the noise matters more.
  - **swap** (position between the two prompts' mean chunks, 1 = prompt A), averaged over the 11 pairs:
    | k | 2 | 4 | 6 | 8 | 9 |
    |---|---|---|---|---|---|
    | position | ~.03 | ~.08 | ~.2 | ~.45 | ~.7 |
    - The prompt is decided LATE: the last 2-3 of 10 flow steps carry about half of its effect. This parallels DiT (k10-14 of 20).
  - **branch:** rho with v_noise from 8 noises came out negative up to k7, i.e. branch variance exceeded the 8-noise variance. The cause is small M plus the gripper channel.
    - Fix: rho is now read as 1 - vb(k) / vb(0); the k=0 branches are M x R independent samples.
    - With that estimator (computed): instructed .18/.31/.25/.25/.61/.78 and vague .12/.27/.22/.15/.55/.79 at k 1/2/4/6/8/9. The noise, like the prompt, is mostly resolved in the last 2-3 flow steps.
  - **The intended-object heuristic** (cosine of the first chunk's displacement) is unreliable: with other-object prompts it rarely points at that object.
    - Object identity will be read from rollouts (first_lifted), not the first chunk.
- 15:05 Full actions run: 30 states (tasks 0-9 x inits 0-2), M=16, 2 seeded other objects per state; overlap in 2805579. Output in $SCRATCH/exp34/pi05.

### Predictions for the remaining exp34 parts (written 15:15, before any run)
- **SD3.5 homonyms** (`scripts/exp34/cond_vs_noise_sd35.py`): 16 words, each with an ambiguous prompt and two sense prompts, M=16 noises, CLIP ViT-L/14 sense read-out.
  - H1: the ambiguous prompt gives a mixed sense on most words: the minority sense appears in >= 10% of noises on at least 6 of 16 words. Noise variance of the CLIP embedding is larger under the ambiguous prompt than under either sense prompt on >= 12 of 16 words.
  - H2: the meaning under the ambiguous prompt is committed early. Branch sense agreement is > .9 by k6 of 20, earlier than the DiT class decision (k10-14). Text-to-image layout and semantics are set in the first steps.
  - H3: swap A->B crosses s = .5 between k4 and k10 (A for the first k steps). This is earlier than DiT's class swap, because SD3.5's prompt also sets the layout.
- **pi0.5 rollouts** (vague / instructed / vague->instr / other->instr at flow steps 2, 4, 6, 8):
  - R1: the vague prompt lifts the instructed object first in about 40-60% of episodes (exp21: 139/200 under libero_object_temp; standard LIBERO-Object differs).
  - R2: other->instr swapped at k <= 6 behaves like instr (> 80% instructed first lift). Swapped at k8 it is split. This follows the action-level swap (half of the prompt effect in the last 2-3 steps).
  - R3: vague->instr at k8 reaches the instructed success level within .1. Under the vague prompt the noise picks the object, but the late steps still follow the prompt.
- 15:10 Interim from `scripts/exp34/summarize.py`. DiT: 11 of 48 groups (6 near, 5 random). pi0.5: 6 of 30 states. Mean +- se.
  - **DiT condition share:**
    | Group | CFG 1 | CFG 2 | CFG 4 |
    |---|---|---|---|
    | near | .25 | .54 | .69 |
    | random | .34 | .71 | .82 |
    - C1 holds in direction (near < random, rises with CFG).
    - Its threshold "near < .4 at CFG 2" FAILS (.54).
  - **DiT class decided** (swap position crosses .5): near k = 11.6+-.3, random 12.1+-.4 of 20. The classifier flip (p_a > p_b) is at the same place.
    - C2 FAILS: the decision is late, and near pairs are not later.
  - **DiT noise resolved** (rho crosses .5): near 13.6+-.3, random 12.2+-.8.
    - C3's "noise before class" FAILS: in near groups the noise is resolved slightly AFTER the class decision.
    - Top-1 agreement of branches with the unbranched sample is lower in near groups (.88 vs .95 at k0-k12): the noise flips class identity more often in ambiguous groups.
  - **pi0.5 prompt share** of first-chunk variance: .84+-.02.
    - Noise variance: vague / instructed = 1.39+-.12; other-object .141 vs instructed .095.
    - Prompt decided (swap crossing): k = 8.5 (vague->instr), 8.4 (other->instr), 8.1 (instr->other) of 10.
    - Noise resolved (rho crossing): about k8.5 for both prompts.
    - In pi0.5, both prompt and noise are settled in the last ~2 of 10 flow steps. In DiT they are settled at ~60% of the trajectory.
- 16:10 Launchers for when the e32 slots free (~midnight):
  - `scripts/exp34/slurm/images.sbatch`: ADM 12 anchors = 24 groups, then SD3.5 16 homonyms, then summarize.
  - `scripts/exp34/slurm/pi05_rollout.sbatch`: 10 conditions x 10 tasks x 10 inits x 2 reps, 8 envs.
  - Before then, a rollout smoke runs as an overlap step in 2805579 once the actions run finishes (~18:00): 1 task, 2 envs.
- 17:00 **pi0.5 actions, final** (30 states = LIBERO-Object tasks 0-9 x inits 0-2; M=16; 6 objects per scene):
  - **Prompt share** of first-chunk variance: .83+-.01.
  - **Noise variance:** instructed .119, other-object .139, vague .160. Vague / instructed per state: 1.44+-.09.
  - **Prompt decided** (swap position crosses .5): k = 8.42+-.07 (vague->instr), 8.30+-.06 (other->instr), 8.21+-.06 (instr->other) of 10 flow steps. Position by k (vague->instr): k5 .12, k6 .17, k7 .26, k8 .40, k9 .64.
    - Read: the velocities of the first ~5 flow steps barely depend on the prompt; the late velocities do. If the per-step effect were constant, the position at k5 would be .5; it is .12.
  - **Noise resolved** (rho = 1 - vb(k)/vb(0)):
    | Prompt | k6 | k7 | k8 | k9 |
    |---|---|---|---|---|
    | instructed | .06 | .17 | .36 | .64 |
    | vague | .05 | .22 | .42 | .70 |
    - rho is ~0 through k5 for both. The noise is also resolved only in the last 3 steps.
  - So in pi0.5 the prompt and the noise both act in the same late window (k7-k9). Consistent with exp19 / exp21: late gradient steps are as good as all-step guidance, and k0 does nothing.
- 17:00 Rollout smoke: task 0, inits 0-1, vague + swapO8, 2 envs, overlap step in 2805579.
- 17:05 Rollout smoke OK (4 episodes, ~2 min): vague task 0 lifted soup first in 1 of 2 (the other episode lifted salad dressing first and timed out at 280); swapO8 lifted soup first and succeeded in 2 of 2.
  - Launched the full rollout run as an overlap step in 2805579 with 3 envs (the job has 4 CPUs): 10 conditions x 10 tasks x 10 inits x 2 reps = 2000 episodes.
  - Output: $SCRATCH/exp34/pi05/rollouts.csv. A requeue or restart skips finished (condition, task) pairs.
- 17:25 **DiT final** (24 near + 24 random groups, M=8, R=4; summary in $SCRATCH/exp34/dit/summary.txt):
  - **Condition share:**
    | Group | CFG 1 | CFG 2 | CFG 4 |
    |---|---|---|---|
    | near | .24+-.02 | .53+-.02 | .71+-.02 |
    | random | .31+-.01 | .62+-.02 | .78+-.02 |
    - C1 holds in direction: near < random at every CFG (difference .07-.09, about 3-4 se), and the share rises with CFG.
    - The magnitude threshold fails: near is .53 at CFG 2, not < .4; random is .62, just above .6.
  - **Top-1 = own class:** near .62 / .92 / .97, random .71 / .96 / .99 (CFG 1 / 2 / 4).
  - **Class decided** (swap crossing): near 11.4+-.2, random 11.7+-.2 of 20.
    - C2 FAILS: the class is decided late (at 57-59% of the trajectory), and ambiguous pairs are not later.
  - **Noise resolved** (rho crossing): near 13.9+-.2, random 13.3+-.4.
    - C3's "noise before class" FAILS: the noise is resolved about 2 steps AFTER the class decision, in both kinds of group.
  - **Top-1 agreement of branches**, k10-k16: near .88-.94 vs random .94-.96. The noise flips class identity more often in ambiguous groups, up to ~k14.
  - Reading (DiT): the condition is decided at ~k11.5, while the noise keeps shaping the image until ~k14-k18.
    - For near classes, the noise can still change the class up to ~k14 in about 1 sample in 10.
    - So the window where noise-based steering (best-of-N) can change class identity lies before ~k14. Its effect on identity is small (~5-12% of samples).
- 20:00 **pi0.5 rollouts, interim** (88 of 100 condition x task cells, 20 episodes each). Every chunk: prompt A for flow steps j < k, the real prompt from k on.
  | Condition | Success | Instructed object lifted first |
  |---|---|---|
  | vague | .62 | .63 |
  | instr | 1.00 | 1.00 |
  | swapV2 | .995 | 1.00 |
  | swapV4 | .995 | 1.00 |
  | swapV6 | .995 | 1.00 |
  | swapV8 | .955 | .955 |
  | swapO2 | .985 | .995 |
  | swapO4 | .995 | 1.00 |
  | swapO6 | 1.00 | 1.00 |
  - In the swapO conditions, the prompt-A (wrong) object was lifted first in 0 episodes.
  - **The real prompt is only needed in the last 2 of 10 flow steps:** in closed loop, the object is set by the late flow steps of each chunk.
    - A wrong object's prompt for 6 of 10 steps changes nothing.
    - The vague prompt for 8 of 10 steps loses only .045.
  - R2 holds for k <= 6 (> .8 instructed), and R3 holds (swapV8 .955 vs instr 1.0, within .1). R2 predicted a split outcome at k8; swapO8 is still pending.
  - Vague per task varies widely: t9 .10, t7 .45, t3 .50, t8 .90.
  - This is the outcome-level counterpart of the action-level window (prompt effect ~50% at k8.3) and of exp19 / exp21 (one late guidance step = all steps). In pi0.5 the condition's critical window is the last ~2 flow steps.
- 20:25 **pi0.5 rollouts final** (2000 episodes):
  - swapO6: .995 success, 1.0 instructed first lift.
  - **swapO8: .885 success, .925 instructed first lift, .015 wrong object first.**
  - R2's predicted "split" at k8 FAILS: even with the wrong object's prompt for 8 of 10 flow steps, the real prompt in the last 2 steps wins 92.5% of first lifts.
  - Summary: in pi0.5 the prompt's outcome-level critical window is the last 2 flow steps (k8-k9). The action-level swap curve agrees (position .40 at k8, .64 at k9).
- Next GPU work (slots free when the e32 jobs end ~23:30-00:30):
  - `scripts/exp34/slurm/images.sbatch` (ADM + SD3.5 homonyms);
  - `scripts/exp33/slurm/screen_gr00t.sbatch`.
- [2026-12-17 01:45] SD3.5 interim, 5 of 16 words (bat, crane, mouse, jaguar, seal; the 2903884 overlap step ended
  with its job). e34-images 3062139 continues the rest after the ADM groups.
  - The ambiguous prompt is NEVER mixed:
    - it gives one sense on 16/16 noises for all 5 words (bat, mouse, jaguar, seal: the animal; crane: the machine);
    - noise variance under the ambiguous prompt equals that of the sense it collapses to (e.g. seal .096 vs A .100);
    - branch agreement is 1.00 at every k, trivially, since there is no minority sense.
  - H1 is failing: 0/5 words mixed, and ambiguous noise variance is not above either sense's.
  - Swap A->B (embedding-position crossing): k 8.7 / 9.6 / 8.3 / 3.0 / 9.7 of 20. H3 (k4-k10) holds on 4/5;
    jaguar (animal vs car) is decided by k3.
  - Read so far: SD3.5-M resolves homonyms by the text encoder's prior, not by the noise. In text-to-image, the
    "condition" carries the ambiguity and the noise does not.
  - H2 cannot be tested on these words, because no noise flips the sense.
- [2026-12-17 05:20] ADM-256 (pixel, class-conditional, unguided cfg 0) finished: 12 near + 12 random groups, in
  e34-images 3062139 (A100, 12.2 min/group). Output: $SCRATCH/exp34/adm/summary.txt.

  | | near | random |
  |---|---|---|
  | condition share | .26 +- .02 | .29 +- .02 |
  | top-1 = own class | .56 | .64 |
  | class decided (swap crossing) | k 8.7 +- .4 | k 8.9 +- .4 |
  | noise resolved (rho crossing) | k 12.8 +- .3 | k 13.1 +- .4 |
  | branch top-1 agreement k0 -> k18 | .37 -> .69 | .41 -> .71 |

  - Against the predictions:
    - C1: direction holds (near < random) but the difference is small (1.2 se), and random is far below .6. ADM has no
      CFG and its class signal is weak (top-1 own class .56-.64).
    - C2 FAILS: the class is decided at 44% of the trajectory. That is earlier than DiT (k 11.4-11.7) but after k6, and
      near pairs are not later.
    - C3's "noise before class" FAILS more clearly than on DiT: the noise resolves ~4 steps AFTER the class is decided.
  - Cross-model read (DiT latent + ADM pixel):
    - In both, the class is fixed mid-trajectory and the residual noise variance resolves after it, in the last third.
    - Class similarity (near vs random) does not shift either time.
    - Order of the class decision: ADM (pixel) earlier than DiT (latent, CFG 1-4).
  - Falsification check: near vs random condition share differs by < .1 on BOTH models (ADM .03; DiT .07-.09) and the
    swap windows coincide (crossings within .2-.3 steps). So C1-C4 as a package are FALSIFIED: class similarity in the
    model's embedding table does not change how much or when the condition decides the image.
- [2026-12-17 07:35] SD3.5-M homonyms FINISHED (16 words x 16 noises, e34-images 3062139). Output:
  $SCRATCH/exp34/sd35/summary.txt.

  | word | share | amb: frac sense A | noise var A / B / amb | A->B cross | branch agree k0 / k2 / k4 / k6 |
  |---|---|---|---|---|---|
  | bass | .52 | .44 | .135 / .118 / .269 | 10.7 | .58 / .75 / .91 / .98 |
  | pitcher | .53 | .12 | .222 / .165 / .294 | 9.0 | .64 / .91 / .97 / .98 |
  | spring | .55 | .00 | .140 / .112 / .233 | 5.0 | .98 / 1 / 1 / .92 |
  | kite | .11 | .00 | .243 / .103 / .128 | 7.7 | .95 / .98 / .94 / .94 |
  | 12 others | .26-.63 | 0 or 1 | | 1.2-10.0 | 1.00 |

  - Only 2 of 16 words are genuinely mixed under the ambiguous prompt: bass (44% fish / 56% guitar) and pitcher
    (12% baseball / 88% jug). The other 14 collapse to one sense on every noise (the animal for bat / mouse / jaguar
    / seal / cardinal; the machine for crane / mustang; and so on).
  - H1 FAILS:
    - mixed words: 2 of 16 (predicted >= 6);
    - ambiguous noise variance above both senses: 4 of 16 (bass, bow, pitcher, spring; predicted >= 12).
  - H2 HOLDS on the 2 testable words. Where the noise does pick the meaning, it commits very early: branch sense
    agreement passes .9 by k2 (pitcher) and k4 (bass) of 20, against DiT's class decision at k ~11 and ADM's at ~9.
  - H3 HOLDS on 12 of 16 words: swap A->B crosses between k4 and k10; mean k 6.8, median ~7.9. Outside the range:
    palm 1.2, cardinal 2.1, jaguar 3.0 (decided almost at once) and bass 10.7.
  - Read:
    - In text-to-image, the text encoder resolves most lexical ambiguity before sampling starts. The noise picks the
      meaning only where both senses are visually plausible for the prompt (bass, pitcher).
    - When it does, the commitment is in the first 10-20% of the trajectory. That is earlier than when the prompt can
      still be swapped (~35%) and earlier than the class decision in class-conditional models (45-58%).
    - For steering: the meaning of an ambiguous prompt must be steered in the first few steps; later steering only
      changes appearance.

## GR00T N1.5 prompt swap on RoboCasa365 (2026-12-17 13:20; script scripts/exp33/gr00t_prompt_swap.py)
- Question: when does a second VLA flow head (GR00T N1.5, 4 Euler steps, not pi0.5's 10) commit to the prompt?
  This is the outcome-level counterpart of the pi0.5 rollouts above.
- Design: in every policy call, the vision-language features come from prompt A for flow steps j < k and from the
  real instruction from k on. The image and state are real throughout.
  - Prompts A:
    - "vague" = "Do the task.";
    - "opposite" = the instruction with its verb inverted: Open <-> Close, Turn on <-> Turn off, start <-> stop
      button. Same object, opposite intention.
  - Values of k:
    - k = 0 is the unmodified policy (base);
    - k = 4 runs on prompt A alone.
  - Tasks: OpenDrawer, OpenCabinet, TurnOnMicrowave, TurnOffStove. These have base success .33-.48 at 21 episodes
    (exp33 screen) and an invertible verb.
  - 50 episodes per cell; conditions base, opposite1-4, vague1-4.
  - Env resets seeded per task, so the first scenes are shared across conditions.
  - Per-call noise comes from a seeded torch generator.
  - Output: $R/evals/prompt_swap/<task>/<cond>/stats.json.
- Unstated choices (logged here):
  - the vague prompt wording;
  - the verb-inversion map;
  - the in-process policy, instead of the zmq server (same obs dict);
  - the seeded env reset;
  - noise drawn in fp32 and cast to bf16. Upstream draws in bf16; the distribution is the same, the draws differ.
- Predictions (written before launch):
  - P1: GR00T follows the verb. On every task, opposite4 success < base - .20. If this fails, the opposite swap curve is
    uninformative for that task.
  - P2: late commitment, as in pi0.5 (whose prompt window was the last 2 of 10 flow steps). The opposite swap curve's
    halfway point (success halfway between base and opposite4) is at k >= 3, i.e. sr(opposite2) is closer to base
    than to opposite4, on at least 3 of the 4 tasks where P1 holds.
  - P3: vague4 success lies between opposite4 and base on at least 3 of 4 tasks, with its halfway point also at k >= 3.
  - Base-check: sr(base) is within +-.15 of the 21-episode screen on every task.
- [13:10] First job 3209292 (kempner): OpenDrawer base 0/50, against .43 in the screen.
  - Cause: a bug in my swap sampler. GR00T's `process_backbone_output` overwrites `backbone_features` in place, so at
    k = 0 (prompt A's output is the same object as the real one) vlln + self-attention ran twice. k > 0 cells were
    unaffected: they pass two separate backbone outputs.
  - Fixed: each distinct output is now processed once.
  - The invalid cell was moved to OpenDrawer/INVALID_base_double_vlln. The job was cancelled and resubmitted.
  - The base check (prediction above) now doubles as the parity check of the sampler.
- [13:33] Parity check after the fix: OpenDrawer base sr = .44 (n = 50), against .43 in the 21-episode screen.
  The swap sampler reproduces the policy at k = 0.
- [15:45] USER RULE (2026-12-17): experiments that swap the instruction mid-denoising, or steer against the task
  without a safety reason, are contrived ("dont do bullshit"). The GR00T prompt swap and the pi0.5 swap rollouts are
  such setups.
  - Their results stay recorded as diagnostics only. They are not evidence for intermediate steering in the paper.
  - No further experiments of this kind.
  - The running workers e33-swap (3215359) and e33-swap-b (3252421) are offered to the user for cancellation.
- [16:20] The user approved cancelling: e33-swap 3215359 and e33-swap-b 3252421 were cancelled.
  - Finished cells:
    - OpenDrawer: all 9;
    - OpenCabinet: base .40, opposite4 0, opposite2 0;
    - TurnOffStove: base .42, opposite4 .14, opposite2 .12, opposite3 .04, opposite1 .46, vague2 .22, vague3 .10.
  - Diagnostic only: GR00T commits to the instruction by flow step 2 of 4.
  - Useful by-product: 50-episode base rates for exp35 (OpenDrawer .44, OpenCabinet .40, TurnOffStove .42).

## SmolVLA (agenda item 4, new VLA; 2026-12-21 06:30)
- Script `scripts/exp34/cond_vs_noise_smolvla.py` (helpers moved to `scripts/exp34/cvn_common.py`; the pi0.5 script
  imports them unchanged). It runs the pi0.5 measurement without the prompt swaps (user rule 2026-12-17).
  - Scenes: the 10 LIBERO-Object tasks, unperturbed, via the LIBERO-Plus clone (default camera, default robot).
  - actions: decomp, prompt_stats and branch; 30 states (inits 0-2), M = 16, R = 4.
  - rollouts: vague vs instructed, 10 inits x 2 reps per task.
  - Launcher: `scripts/exp34/slurm/smolvla.sbatch`.
- **Predictions D1-D4** (written before running; pi0.5 numbers from above):
  - D1: SmolVLA's noise is resolved earlier than pi0.5's (pi0.5: rho crosses .5 at ~k8.5; exp36 SmolVLA action-window
    midpoint 4.1-4.3 on LIBERO-Plus). rho(k) = 1 - vb(k) / vb(0) crosses .5 at k in [3, 6] for both prompts.
    Falsified if it crosses at k >= 7.
  - D2: the prompt carries most of the first chunk, as in pi0.5 (.83): between-prompt share > .6.
  - D3: the vague prompt raises the noise variance: vague / instructed > 1.2 (pi0.5 1.44).
  - D4: in rollouts the vague prompt lifts the instructed object first in at most .75 of episodes (pi0.5 .63), and
    its success is at least .2 below the instructed prompt's.
  - Steering link: if D1 holds, noise-based steering on SmolVLA must act in the first ~half of its flow steps, which
    is what exp36's DSRL showed (k6 slower / capped, k9 at base).
- [06:49] SmolVLA run 4088753: the smoke passed (20 s per state); the actions run is at 12 of 30 states. Interim:
  - prompt share of first-chunk variance .48 (pi0.5 .83);
  - noise variance vague / instructed ~1.05 (5.20 vs 4.95, normalized MEAN_STD units, not comparable in absolute
    terms with pi0.5);
  - rho(k), instructed, k0-k9: 0 .04 .06 .10 .23 .32 .49 .65 .81 .94 (vague the same). It crosses .5 at k ~6.0, so D1
    sits at the edge of [3, 6]; later than exp36's action-window midpoint (4.1-4.3, whole 50-step chunk on LIBERO-Plus)
    because here only the executed first 10 steps count.
  - Not judged yet (30 states, then rollouts).
- [07:20] **SmolVLA exp34 results** (job 4088753; actions done, 30 states; rollouts: vague 200 episodes, instr 160 of
  200 so far). pi0.5 values in brackets.
  - Prompt share of first-chunk variance: .47 +- .01 [.83].
  - Noise variance, vague / instructed, per state: 1.04 +- .02 [1.44].
  - Noise resolution rho(k) on the executed chunk, k0-k9: 0 .03 .07 .09 .21 .31 .49 .65 .81 .94 (instructed; vague
    the same within .02). It crosses .5 at k 6.08 (instructed) and 6.00 (vague) [~8.5].
  - Rollouts:

    | prompt | success | instructed object first | other object first | nothing lifted |
    |---|---|---|---|---|
    | vague | .275 [.62] | .325 [.63] | .265 | .41 |
    | instructed | .95 [1.00] | .96 | 0 | .04 |

    Vague success per task: .70 .00 .75 .65 .00 .20 .45 .00 .00 .00.
  - D1 HOLDS at the edge: the crossing is at 6.0-6.1. The predicted range was [3, 6]; the falsification bar, k >= 7, is
    not met. SmolVLA's noise is resolved ~2.5 flow steps earlier than pi0.5's, the same direction and size as the
    exp36 action-window shift (4.1-4.3 vs 7.1-7.6).
  - D2 FAILS: the prompt explains only ~half of SmolVLA's first chunk (vs .83 on pi0.5). The scene image and state set
    the other half.
  - D3 FAILS: the vague prompt does not widen SmolVLA's action distribution (1.04).
  - D4 HOLDS: vague is .675 below instructed in success, and lifts the instructed object first in .325.
  - Reading:
    - Under the vague prompt, SmolVLA mostly does not choose among objects. In 41 % of episodes it lifts nothing,
      in 26.5 % another object, and in 32.5 % the instructed one.
    - The noise distribution is no wider than under the real prompt. So the failure is not "the noise picks the
      object": the vague prompt is out of distribution, and the policy stalls.
    - pi0.5 instead keeps succeeding (.62) and lets the noise choose (vague variance 1.44x).
    - Determinism (item 4): both VLAs are mostly prompt-and-image-determined, with the noise share settled in their
      last ~40 % (SmolVLA) or ~15 % (pi0.5) of flow steps.
