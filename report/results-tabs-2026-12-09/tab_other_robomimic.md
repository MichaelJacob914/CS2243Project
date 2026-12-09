# Other robomimic policies (base models other than the four main DPPO checkpoints)

Every result on a robomimic base policy that is NOT one of the main DPPO checkpoints (can, square, transport td100,
and the Avoid policies). One section per base model; no table mixes two models.

| Section | Base model | Task | K | What was run |
|---|---|---|---|---|
| A | DPPO-zoo diffusion MLP `transport_pre_diffusion_mlp_ta8_td20` ("td20") | transport (two-arm) | 20 | DSRL (5 seeds, input-matched control), guidance, attractor select, DPPO weight fine-tuning, IDQL / DQL |
| B | Diffusion Policy transformer, `transport_mh` | transport (two-arm) | 8 | DSRL (3 seeds, input-matched control), constant-noise CEM |
| C | Diffusion Policy transformer, `tool_hang_ph` | tool hang | 8 | constant-noise CEM |
| D | Diffusion Policy transformer, `square_mh` | square | 8 | DSRL (1 seed), constant-noise CEM |
| E | DPPO diffusion MLP, lift | lift | not stated | decision window only |

Notation as in the other tabs: K = denoising steps of the base policy; k = steering step counted from the noisiest (k0
= initial noise, what DSRL steers); N = candidates per decision. Success in %; gains in pp. The overview table summarizes sections A-E; its sources are given there. All experiments here were run
by Michael (exp15, exp17, exp20, exp23), except the referenced Tool Hang runs by Matthias (no numbers in our files).
Diffusion Policy CNN checkpoints were excluded: "effectively deterministic (per-dim action std ~3e-4 across noises)"
(exp15 section 1).

## A. DPPO-zoo transport "td20" on robomimic transport

**Model card**
Source: exp15 Setup and sections 1 and 6; exp17 progress log (2026-12-02 gap table, 'Re-plan (2026-12-01 late)',
'[2026-12-03 night]'); exp20 'Code', 'Sweep'; exp21 'Asset purge and restore (2026-12-04)'; exp23 'td20 select'. Per-row sources
in parentheses.

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO zoo `transport_pre_diffusion_mlp_ta8_td20`, `state_8000.pt` (`cfg/adsrl/transport_td20.yaml`; "DPPO's transport mlp ta8 td20", exp15 section 6; checkpoint "@8000", exp20 'Code'). A second transport checkpoint, not Charles's td100 one. |
| Architecture | DPPO diffusion MLP trained with 20 denoising steps (td20). Layer sizes not stated in the notes. |
| Inputs | Low-dimensional robomimic state (no images). |
| Action dim and chunk | Two-arm transport action space; chunk of 8 steps (ta8). |
| K | 20. DSRL arms: k0, k8 (the window rule's step), adaptive k. exp20 guidance: every k0-k19. exp23 select: k in {0, 3, 5, 8, 11, 14, 16, 19}. |
| Task | Two-arm transport (same task as tab_transport.md). |
| Success and horizon | DSRL: deterministic eval, 50 episodes per eval (exp15 'Results' header). exp20 / exp23: success = first reward > 0, episode stops; max steps "as in the DSRL configs" (exp20 'Sweep', UNSTATED CHOICES: 300 / 400 / 800 for can / square / transport; td20 not listed separately). |
| Base success, exp15 | 17 % (exp15 section 6, "base .17"; episodes not stated). |
| Base success, exp17 gap study | "base stoch .14" (stochastic; exp17 progress log 2026-12-02, gap-study table; episodes not stated). |
| Base success, exp23 select protocol | 13 % (exp23 'td20 select': "Base success .13", 200 episodes; deterministic DDIM base per exp20 'Sweep'). |
| Window | Gap (null midpoint - window midpoint) 6.1 steps (exp17 'Re-plan (2026-12-01 late)'), the largest of the five policies in the exp17 gap study (derived from the gaps listed there: 0 / 0.8 / 2.9 / 4.6 / 6.1); rule k* = 8 (exp15 section 6, "rule k8"). |
| Who ran it | Michael: exp15 (DSRL seed 1, DPPO blocks, IDQL / DQL), exp17 (DSRL seeds 2-5, input-matched k0), exp20 (guidance), exp23 (select). |
| Asset note | The checkpoint was deleted in the 2026-12-03 netscratch purge and still missing on 12-04 (Drive rate limit; exp21 'Asset purge and restore (2026-12-04)'); the exp23 td20 select job ran on 12-06 (exp23 'td20 select', added 2026-12-06). |

### A. Headline results

- **DSRL at the window step k8 beats k0 in 5 of 5 seeds, but barely moves the policy.** Mean 19 % vs 2 % after 2M env
  steps (base 17 %); an input-matched k0 also collapses (6 %) (Table A.1).
- **Fine-tuning the weights does what noise steering cannot.** DPPO on the late 10-step block reaches 89-93 % on the same
  policy; IDQL and DQL fall to ~0 (Table A.4).
- **Guidance and attractor select are null.** Select gains lie in [-3.5, +10.0] pp with se ~3.5 and no k structure
  (Tables A.2, A.3).

### A.1 RL on the noise (DSRL)

**Table A.1 - DSRL at k0 vs the window step k8, with an input-matched k0 control**
Source: exp15 section 6 (seed 1, "k0 .04, rule k8 .26"); exp17 progress log '[2026-12-03 night] td20 gap study final' (s1-s5 state-only k0 and k8, s2-s4 input-matched k0; means .02 / .19 / .06). 2M env steps, deterministic eval,
50 episodes, single last eval. `xT_inputs=auto`: the k0 actor sees the state only, the k8 actor also sees x_T. The
input-matched k0 actor also sees x_T (`steer.xT_inputs=actor_noise_critic`). Bold = best arm per seed.

| Seed | k0, state only (%) | k8 (%) | k0, input-matched (%) |
|---|---|---|---|
| s1 (exp15) | 4 | **26** | - |
| s2 | 0 | 4 | **6** |
| s3 | 4 | **32** | 4 |
| s4 | 0 | **14** | 8 |
| s5 | 0 | **20** | - |
| Mean | 2 | **19** | 6 (s2-s4) |

How to read: k8 > state-only k0 in 5 of 5 seeds; k8 > input-matched k0 in 2 of 3 matched seeds (s3 32 vs 4, s4 14 vs 8;
s2 4 vs 6). "On td20 the x_T input does not rescue k0: the step itself matters." (exp17 '[2026-12-03] Overnight results', written at 3 of 4 finished seed pairs)
- Adaptive k (seed 1, final eval at 2M): 10 % (exp15 section 6, "adaptive .10").
- k0 ends below the 17 % base in every seed; k8 ends above it in 3 of 5 seeds (s1, s3, s5; derived from Table A.1 and the exp15 base .17). Against exp17's stochastic base .14, s4 k8
  (14 %) ties it.

### A.2 Guidance (gradient)

**Table A.2 - Gradient guidance with the OmniGuide attraction energy**
Source: exp20 'Sweep' (td20 run e20-rm-td20-sh 65936397), continued as 66001456 (exp19 progress log 2026-12-03
22:40); result as stated in exp23 'td20 select' ("Gradient guidance (exp20) is also ≈ 0") and STEERING-RESULTS-2026-12-06
section 1 ("transport / td20: null for every setting") and section 5. 200 episodes per condition,
one seed; settings every single step k0-k19, last 2 / 3 / 5 / 10 steps, k0-9, all; strength matched to a first-chunk
action change of .15 / .4 / .05.

| Setting | Gain (pp) |
|---|---|
| Every setting | "also ~ 0"; abs(gain) <= 10, se 3.5, no k structure (STEERING-RESULTS section 5: "neither family moves success (|gain| ≤ .10, se .035, no k structure)", stated jointly for transport and td20 and for gradient and select) |

How to read: no per-step numbers are stored in the notes. Derived from the raw CSVs (row counts rechecked
2026-12-09): exp20/td20/a/episodes.csv 8,000 + exp20/td20/b/episodes.csv 7,800 = 15,800 rows = 79 conditions (26 settings
x 3 targets + base, per exp20 'Sweep') x 200 episodes, so the sweep finished.
- Gate (exp20 'Gate'): realized / nominal end-effector displacement .248. Cost per sampler call, ms (none / last step / all): CPU batch 1
  11 / 13 / 51, CPU batch 64 42 / 49 / 174; GPU batch 1 19 / 24 / 70, GPU batch 64 22 / 29 / 149.

### A.3 Best-of-N (select)

**Table A.3 - Attractor energy, best cell per N**
Source: exp23 section 'td20 select (job 66586242, completed in 2 h 08 min; added 2026-12-06)'. 200 episodes per cell, one seed, base 13 %, N in {2, 4, 8, 16} x k in
{0, 3, 5, 8, 11, 14, 16, 19}. No full grid is stored in the notes or figure files.

| N | Best k | Best gain (pp) |
|---|---|---|
| 2 | k14 | +4.0 |
| 4 | k5 | +6.5 |
| 8 | k3 | +10.0 |
| 16 | k19 | +8.5 |

How to read: every one of the 32 cells lies in [-3.5, +10.0] pp (se ~3.5); the best k jumps around ("no structure", and
the maximum over 32 cells is inflated by selection). exp23: "a null task for this energy".
- MC-critic select (exp28) was not run on td20 (exp28 covers square, can and transport only: exp28 'Data' and exp28b).

### A.4 Hybrids and controls

**Table A.4 - Other RL on the same frozen policy (weight fine-tuning, not noise steering)**
Source: exp15 section 6 'Other RL methods'. Official DPPO (irom-princeton/dppo @ cc7234a) with a patch that fine-tunes one block of 10
DDPM steps (t = 0 is the last, cleanest step; offsets 0 / 5 / 10 per scripts/exp15/README.md line 53, "OFF 0 / 5 / 10"); IDQL and DQL with original
configs. Final success; seeds and episodes not stated. Base 17 %.

| Method | Success (%) |
|---|---|
| DPPO, late block (t 0-9) | 89-93 |
| DPPO, middle block | ~29 |
| DPPO, early block | ~18 |
| DSRL k0 / k8 / adaptive (seed 1, 2M, for reference) | 4 / 26 / 10 |
| IDQL, DQL | "fell to ~0 by 3-4M env steps" |

How to read: for weight fine-tuning the late block is best, the opposite of noise steering; DPPO "does much better than
DSRL on DPPO's own transport policy".

### A.5 Diagnostics

- Window gap 6.1 steps (exp17 'Re-plan (2026-12-01 late)'); the window rule picks k* = 8 (exp15 section 6).
- The exp17 confound (`xT_inputs=auto`) applies to the state-only k0 and k8 arms; Table A.1 carries the control.

### A.6 Figures and videos

| File | Shows | Tables |
|---|---|---|
| `appendix/michael_exp17_curves.png` (bottom-right panel, "robomimic transport (gap 6.1) (DPPO mlp td20)") | DSRL curves, step 0 vs step 8, n = 3 seeds per arm (earlier snapshot; the 5-seed final is Table A.1), base dotted (checked against the PNG) | A.1 |

No videos.

## B. Diffusion Policy transformer, transport_mh

**Model card**
Source: exp15 Setup 'Policies' and section 1 (K, rule step, spread, CEM; eval sizes in the 'Results' header); exp14 Setup
'Data' ("transport multi-human low-dim"); exp17 'Re-plan (2026-12-01 late)' (gap 2.9) and the 2026-12-03 entries (2M); base:
panel title in `appendix/michael_exp17_curves.png`.

| Field | Value |
|---|---|
| Base model and checkpoint | Diffusion Policy (Chi et al. 2023) low-dim transformer checkpoint for robomimic transport, multi-human demos (`transport_mh`), wrapped as a DPPO model with deterministic DDIM (`scripts/exp15/dp_adapter.py`, `cfg/adsrl/dp_robomimic.yaml`). |
| Architecture | Transformer denoiser (Diffusion Policy). |
| Inputs | Low-dimensional state (no images). |
| Action dim and chunk | Not stated in the notes. |
| K | 8 (deterministic DDIM wrapper). DSRL arms: k0, k2 (rule step), adaptive. |
| Task | Two-arm transport (as in section A). |
| Success and horizon | DSRL: deterministic eval, 50 episodes per eval, 2M env steps. CEM: 100-episode final evals. |
| Base success | Not measured ("base not measured", panel title in `appendix/michael_exp17_curves.png`). |
| Spread | Top action-covariance eigenvalue lambda1 ~ 0.001, 100-1000x below the DPPO-family policies (0.1-0.9) (exp15 section 1: "~100–1000× less spread", "λ1 ≈ 0.001 vs 0.1–0.9"). |
| Window | Gap 2.9 steps (exp17 'Re-plan (2026-12-01 late)'); rule k* = 2 (exp15 section 1 table). |
| Who ran it | Michael: exp15 (seed 1, CEM), exp17 (seeds 2-5; input-matched k0 seeds 1-3). |

### B. Headline results

- **k2 beats state-only k0 by +12 pp, but an input-matched k0 closes the gap to +2 pp.** k2 63 %, state-only k0 51 %,
  input-matched k0 61 % (3-seed means, 2M): "here the input, not the step, carries the gain" (Table B.1).
- **The window rule misses on this policy** (CEM best at k6, rule k2) (sections B.4, B.5; exp15 section 1).

### B.1 RL on the noise (DSRL)

**Table B.1 - DSRL at k0 vs k2, with an input-matched k0 control**
Source: exp17 progress log '[2026-12-03] Overnight results' (state-only k0 and k2, final 2M) and '[2026-12-03 afternoon]'
(input-matched k0 final 2M; means .51 / .63 / .61; s4 / s5 at 1.15M). Deterministic eval, 50 episodes, single last eval. State-only k0 and k2 use
`xT_inputs=auto`; the input-matched k0 actor also sees x_T. Seed means as stated in exp17. Bold = best arm per seed.

| Seed | k0, state only (%) | k2 (%) | k0, input-matched (%) |
|---|---|---|---|
| s1 | 46 | 64 | **68** |
| s2 | 38 | 62 | **64** |
| s3 | **68** | 62 | 52 |
| Mean | 51 | **63** | 61 |
| s4 (prelim., 1.15M) | 54 | **64** | - |
| s5 (prelim., 1.15M) | 44 | **64** | - |

How to read: k2 - k0 is +12 pp against the state-only k0 and +2 pp against the input-matched k0, so most of the apparent
step effect is the extra input.
- Adaptive k (exp15 section 1 table, seed 1): 45 % (exp15 reading: "k2 .57 > k0 .51 > adaptive .45"; see Did not hold for the seed-1
  discrepancy).

### B.2 Guidance (gradient)

Not run on this policy.

### B.3 Best-of-N (select)

Not run on this policy.

### B.4 Hybrids and controls

- Constant-noise CEM (one noise per task injected at step k, k = 0-6, no RL; 100-episode final evals, one seed): success
  "rises to k6 .51 (k2 .44)" (51 % at k6, 44 % at k2; other steps not stated). Source: exp15 section 1.

### B.5 Diagnostics

- The preregistered rule (k* = floor(window midpoint) - 1 = 2) "misses" here (exp15 section 1): low spread means "noise has little to
  steer in most of their states, so the choice of k barely matters".

### B.6 Figures and videos

| File | Shows | Tables |
|---|---|---|
| `appendix/michael_exp17_curves.png` (bottom-middle panel, "robomimic transport_mh (gap 2.9)") | DSRL curves, step 0 vs step 2, n = 3 seeds per arm; seed mean drawn to ~1.15M ("where every seed has reached"), thin seed lines to 2M (checked against the PNG) | B.1 |

No videos.

## C. Diffusion Policy transformer, tool_hang_ph

**Model card**
Source: exp15 Setup 'Policies' and section 1 (K, rule k* = 2, CEM; eval size in the 'Results' header); exp17 '2026-12-02
evening' (Matthias).

| Field | Value |
|---|---|
| Base model and checkpoint | Diffusion Policy (Chi et al. 2023) low-dim transformer for robomimic tool hang, proficient-human demos (`tool_hang_ph`), wrapped with deterministic DDIM. |
| Architecture | Transformer denoiser (Diffusion Policy). |
| Inputs | Low-dimensional state (no images). |
| Action dim and chunk | Not stated in the notes. |
| K | 8. Rule k* = 2. |
| Task | robomimic tool hang. |
| Success and horizon | CEM final evals, 100 episodes (~ +-4.5 pp) (exp15 'Results' header). |
| Base success | Not stated in the notes. |
| Who ran it | Michael (exp15 CEM). Matthias's Dec 2 report covers Tool Hang DSRL with 3 seeds, and he runs the Tool Hang k0 controls (k0 actor_noise_critic, k0 kick) (exp17 '2026-12-02 evening'; no numbers in our files). |

### C. Headline results

- **Constant-noise search at an early-intermediate step beats k0 by 21 pp (derived: 85 - 64):** k1 85 %, k2 / k3 80 %, k0 64 %, k4 63 %; the
  rule (k2) "matches" (Table C.4).

### C.1 RL on the noise (DSRL)

Not in our files (Matthias's 3-seed runs are referenced in exp17 without numbers).

### C.2 Guidance (gradient)

Not run on this policy.

### C.3 Best-of-N (select)

Not run on this policy.

### C.4 Hybrids and controls

**Table C.4 - Constant-noise CEM at step k (one noise per task, no RL)**
Source: exp15 section 1, table row 'DP tool_hang (8)' ("CEM k1 .85, k2/k3 .80, k0 .64, k4 .63"); eval size from exp15 'Results'
header. 100-episode final evals, one seed, deterministic. Only these steps are reported. Bold = best.

| k | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Success (%) | 64 | **85** | 80 | 80 | 63 |

How to read: k1-k3 beat k0 by 16-21 pp (derived); k4 falls back to k0's level.

### C.5 Diagnostics

- Rule k* = 2; exp15 section 1 counts it as a match (best observed k1, with k2 / k3 at 80 %).

### C.6 Figures and videos

None.

## D. Diffusion Policy transformer, square_mh

**Model card**
Source: exp15 Setup 'Policies' and section 1 (K, DSRL arms, eval sizes in the 'Results' header, spread).

| Field | Value |
|---|---|
| Base model and checkpoint | Diffusion Policy (Chi et al. 2023) low-dim transformer for robomimic square, multi-human demos (`square_mh`), wrapped with deterministic DDIM. |
| Architecture | Transformer denoiser (Diffusion Policy). |
| Inputs | Low-dimensional state (no images). |
| Action dim and chunk | Not stated in the notes. |
| K | 8. DSRL arms k0, k2 (rule step), adaptive. |
| Task | robomimic square. |
| Success and horizon | DSRL: deterministic eval, 50 episodes per eval; CEM: 100-episode final evals. |
| Base success | Not stated in the notes. |
| Spread | lambda1 ~ 0.001 (Diffusion Policy transformers; exp15 section 1). |
| Who ran it | Michael (exp15). |

### D. Headline results

- **All steps tie: DSRL k0 91 %, k2 89 %, adaptive 90 % (one seed); CEM is best at k0 (87 %)** (Tables D.1, D.4). The rule
  (k2) misses.

### D.1 RL on the noise (DSRL)

**Table D.1 - DSRL at k0, k2 and adaptive k**
Source: exp15 section 1, table row 'DP square_mh (8)' ("DSRL k0 .91 / k2 .89 / adaptive .90"). One seed, deterministic eval, 50 episodes per eval; env steps not stated. Bold =
best.

| Arm | Success (%) |
|---|---|
| k0 (DSRL) | **91** |
| k2 | 89 |
| Adaptive k | 90 |

How to read: within one eval's noise of each other.

### D.2 Guidance (gradient)

Not run on this policy.

### D.3 Best-of-N (select)

Not run on this policy.

### D.4 Hybrids and controls

- Constant-noise CEM (100-episode final evals, one seed): k0 87 %, other steps 68-81 % (per-step values not stated).
  Source: exp15 section 1, table row 'DP square_mh (8)' ("CEM k0 .87, others .68–.81").

### D.5 Diagnostics

- Rule k* = 2 "misses" (best observed k0), attributed to the low spread of Diffusion Policy transformers (exp15 section 1).

### D.6 Figures and videos

None.

## E. DPPO diffusion MLP, lift

**Model card**
Source: exp15 Setup 'Policies' and section 3; exp21 'Asset purge and restore (2026-12-04)' (lift restored).

| Field | Value |
|---|---|
| Base model and checkpoint | DPPO robomimic pretrained lift policy (DSRL config, Charles's checkpoints, exp15 Setup 'Policies'; restored after the 2026-12-03 purge, exp21 'Asset purge and restore (2026-12-04)'). |
| Architecture | DPPO diffusion MLP. |
| Inputs | Low-dimensional state. |
| Action dim, chunk, K | Not stated in the notes. |
| Task | robomimic lift. |
| Base success | Not stated in the notes. |
| Who ran it | Michael (exp15 windows). |

### E. Headline results

- **The lift policy decides ~8 steps (16.0 - 8.1 = 7.9, derived) before its Gaussian null:** window midpoint 8.1 vs null 16.0 (exp15 section 3, "lift 8.1 vs 16.0").

### E.1 RL on the noise (DSRL)

Not run on this policy.

### E.2 Guidance (gradient)

Not run (exp20 'Code' lists can, square, transport and td20 only; exp23 'Design': "lift is not in GUIDE_TASKS").

### E.3 Best-of-N (select)

Not run (exp23: "lift is not in GUIDE_TASKS ... neither was run").

### E.4 Hybrids and controls

Not run.

### E.5 Diagnostics

- Window midpoint 8.1 vs Gaussian-null midpoint 16.0 (in denoising steps of the window measurement; exp15 does not state K
  for lift). exp15: "DPPO robomimic policies decide 2-8 steps before their null" (exp15 section 3).

### E.6 Figures and videos

None.

## Cross-model notes (bullets only; no mixed tables)

- exp17's cross-policy claim "the gain of steering at the window step over k0 should grow with the gap"
  (exp17 'Re-plan (2026-12-01 late)') uses td20 (gap 6.1:
  k8 19 % vs k0 2 %) and DP transport_mh (gap 2.9: +12 pp state-only, +2 pp input-matched) from this tab, plus robomimic
  transport td100 (gap 4.6), Avoid (0.8) and pi0.5 (0) from other tabs. Of the two policies in this tab with an input-matched k0
  control, only td20 keeps its step effect (Tables A.1, B.1).
- exp15 section 6: "Adaptive k never beat the best fixed k (... DP tasks) and costs 1.4-2x the wall time."
- Not included here (not robomimic or not one base model): DPPO Furniture-Bench policies (exp6), the 2D point-mass toy
  (exp14 Stage 0), and the window statistics pooled over 42 DPPO-zoo checkpoints (exp15 Setup
  'Policies') / 56 policies (exp15 section 7; exp17 'Re-plan').

## Did not hold (for the Did-not-hold tab)

- **td20, exp15 single-seed reading** ("DSRL (final eval at 2M) k0 .04, rule k8 .26"): superseded by 5 seeds (means 2 % vs
  19 %, Table A.1). Source: exp15 section 6; exp17 '[2026-12-03 night] td20 gap study final'.
- **td20, 3-seed interim gap table** (k0 .04 / .00 / .04 vs k8 .26 / .04 / .32, "2 of 3"): superseded by the 5-seed final.
  Source: exp17 2026-12-02.
- **td20 interim values**: input-matched k0 s3 .02 at 1.92M ("job timed out"); state-only s4 .08 and s5 .00 at 1.54M; at
  1.79M (14 h limit) k0 s4 .04, k8 s4 .08, k0 s5 .02. Superseded by the 2M finals. Source: exp17 '[2026-12-03] Overnight results' and
  '[2026-12-03 afternoon]'.
- **"k8 > k0 in 3 of 4 finished seed pairs"** (input-matched, interim): final is 2 of 3 matched seeds. Source: exp17
  '[2026-12-03] Overnight results', '[2026-12-03 night]'.
- **"td20 k0 falls below the base policy in every seed; k8 keeps it in 2"**: written at 3 seeds. At 5 seeds k0 is still
  below 17 % in all 5, and k8 is above it in 3 of 5 (derived; vs exp17's stochastic base .14, s4 k8
  .14 ties). Source: exp17 2026-12-02 gap table, '[2026-12-03 night]'.
- **DP transport_mh, step effect**: "k2 .57 > k0 .51" (exp15) and the 2M state-only result (k2 63 % vs k0 51 %) read as a
  step effect. It does not hold once k0 also sees x_T: input-matched k0 61 %, k2 - k0 = +2 pp ("here the input, not the
  step, carries the gain"). Source: exp15 section 1; exp17 '[2026-12-03 afternoon]'; IN_FLIGHT_2026-12-03 'Done'.
- **DP transport_mh interim gap table** (k0 .51 / .29 / .29 vs k2 .57 / .39 / .37, "3 of 3"; s2 / s3 at 1.02M):
  superseded by the 2M final (k2 ahead in 2 of 3 seeds). Source: exp17 2026-12-02 gap table,
  '[2026-12-03] Overnight results'.
- **DP transport_mh input-matched k0 at 1.66M** (.52 / .44 / .58): superseded by the 2M final (.68 / .64 / .52). Source:
  exp17 '[2026-12-03] Overnight results', '[2026-12-03 afternoon]'.
- **DP transport_mh seed-1 values unresolved**: exp15 gives seed 1 k0 .51 / k2 .57; exp17's 2M final gives s1 k0 .46 / k2
  .64. The notes do not say whether exp15 read an earlier eval; exp17's 2026-12-02 gap table also lists s1 .51 / .57 as
  "earlier runs (exp15)". Table B.1 uses the exp17 final. Source: exp15 section 1, exp17 2026-12-02 gap table and
  '[2026-12-03] Overnight results'.
- **exp20 td20 seed-1 guidance replicate**: never ran: 65939024 (afterok:65936397, exp20 '[2026-12-03 16:35]') "will not start
  (afterok unmet)" after 65936397 reached its 5 h limit (exp19 progress log 2026-12-03 22:40). Table A.2 is one seed.
  Source: exp20, exp19.
