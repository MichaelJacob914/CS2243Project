# Paper upgrade plan (2026-12-23)

Paper: "Intervention Timing in Diffusion and Flow Models". The ICML 2027 draft the user pasted on 2026-12-23 is the
current one; the 12-16 copy in report/paper/ is older.

Scope:
- Our sections are §5 Robotic Policy Steering (VLA parts), §6.1 Image Generation, the robotics / image rows of Fig.
  variance_summary, and appendices B–E.
- Proteins and motion (Matthias), theory (Yukuan) and toys / reachability (Charles, Paul) are not ours.
- Deadline: ICML 2027, assumed ~late January (to be confirmed with the user). Experiments should end by ~2027-01-16
  (month plan).

## 1. Audit: draft claims vs our evidence

| # | Draft location | Claim in the draft | Our evidence | Action |
|---|---|---|---|---|
| A1 | Abstract, §5.1 | "Initial steering generally suffices for RL on aligned robotic rewards" | Holds everywhere: k0 is never beaten by more than noise (pi0 / pi0.5 LIBERO, LIBERO-PRO, LIBERO-Plus, GR00T RoboCasa 5 tasks, SmolVLA, pi0.5 RoboCasa) | keep; broaden the evidence |
| A2 | §5.1 VLAs | Only LIBERO (+LIBERO-Pro in the appendix); "no meaningful difference" between t=0, t=3 and adaptive | Missing: GR00T N1.5 (flat through its last step), SmolVLA (k6 slower, k9 fails), pi0.5 LIBERO-Plus (k9 fails), pi0.5 RoboCasa (gain gone after k≈4–5). The window is MODEL- and CHECKPOINT-specific and tracks noise authority | **new main-text result** (§2 below) |
| A3 | §5.1, App. B | Adaptive t: "mass on early steps, nontrivial mid/late usage" | exp17 LIBERO-PRO: near uniform (42–54 % on k≤3); exp35 GR00T: no stable preference. Every adaptive test so far ran where fixed k is FLAT, so adaptive had nothing to find | run adaptive where k matters: pi0.5 RoboCasa (P-B) |
| A4 | §5.2 | pi0 / pi0.5 OmniGuide: inverted U, peak at t=7, drop at t=9 | exp19 / 21 / 24 (our redirect energy) found k9 best (+.48 vs all-steps +.38), k8–9 best on generic prompts | **reconcile**: different metric / prompt / λ calibration? Check the source of fig 17 before submission |
| A5 | §6.1 | Image "DSRL" (residual CNN, GRPO on warmth) preserves the subject at intermediate t | exp30b (n=64): agrees in direction. exp37 (amortized CNN, PickScore, 900 / 100 classes): never better than the plain re-noising control | add the **re-noise-only control** to the warmth DSRL comparison; report exp37 as a limitation |
| A6 | App. E caption | "bounded Noise Optimization / DSRL" | User rule 2026-12-16: per-sample noise optimization is guidance-like and must NEVER be called DSRL | **fix the caption** (and any similar text) |
| A7 | §6 Fig. variance_summary(a) | R²_noise: pi0 1.3 %, pi0.5 6.6 % | exp34: noise share of first-chunk variance across a scene's prompts ≈ .17 (pi0.5), ≈ .52 (SmolVLA); under a vague prompt the noise variance is ×1.44 (pi0.5) | state the conditioning set used; add SmolVLA / GR00T bars (cheap) |
| A8 | §6 table (c), robot row | τ_var .74, τ_noise .65 (transport DSRL), τ_grad .70 | Many more robot points now. τ from the VLA authority profiles: pi0.5 LIBERO ~.75–.85, SmolVLA ~.4, pi0.5 RoboCasa ~.3–.4, GR00T >.75 | replace one row with a per-model block, or one row per VLA |
| A9 | §6.1 images | Only the warmth reward (hackable, ImageNet) | exp32: DiT 100 classes + SD3.5 DrawBench × {PickScore, HPSv2.1, aesthetic}; DPS inverse problems on DiT / ADM / ADM-uncond. Best-of-N best at k0 and decaying; single-step guidance best late (k16–18), hurts at k≤8 on SD3.5; k0-select + k16-grad mix beats both | **add a standard-benchmark table** to §6.1 or the appendix |
| A10 | §7 Limitations | "some harder robotic RL sweeps use single seeds" | GR00T: 2–3 seeds; pi0.5 RoboCasa mostly seed 0, and seed 1 shrank one effect | seed-1 replicates of the key pi0.5 RoboCasa points (P-D) |
| A11 | §7 Discussion | Noise-steering windows track ρ_f: transport DSRL r=0.95 | The VLA data give ~25 (model, task, k) points of authority O(k) vs DSRL gain | add a cross-VLA correlation (§2) |

## 2. Proposed new main-text result: "the DSRL window follows the model's noise authority"

- **Claim:**
  - Across 4 VLA × benchmark settings, the step where intermediate DSRL stops learning is the step where the injected
    noise loses authority over the executed actions.
  - Authority O(k) is cheap and training-free, and equals 1 − ρ_a(k): the paper's resolved-variance profile with the
    action chunk as f.
  - It varies by model AND checkpoint:

    | Model / benchmark | Where authority goes | DSRL k-curve |
    |---|---|---|
    | GR00T N1.5 (4 steps) | stays high to the last step | flat |
    | pi0.5 LIBERO | resolves at k≈8 of 10 | k0–k6 equal, k9 fails |
    | SmolVLA | resolves at k≈4–6 | k6 slower, k9 fails |
    | pi0.5 RoboCasa365 | resolves at k≈3–4 | gains vanish by k5–6 |

- **Figure:** one panel per setting with O(k) (line) and DSRL gain(k) / gain(k0) (dots); then a pooled scatter of
  gain ratio vs O(k) over all (task, k).
- **Needed for it:**
  1. **One authority protocol for every model** (P-C). The current numbers mix lowfreq-z vs full noise and exec vs
     whole chunk, so they are not comparable across models. Recompute with one script and one definition: exec chunk,
     the DSRL noise parameterization actually used, 30 states. Cheap: ~1 GPU-h per setting.
  2. Finish the running pi0.5 RoboCasa tests (P10–P13), plus seed-1 replicates of the toaster k0 / k4 / k6 points.
  3. An honest statement of the threshold. Post hoc, the gain vanishes below O≈.35 on pi0.5 (RoboCasa and LIBERO-Plus
     obj k9, O .32). SmolVLA obj k6 learned at O≈.28 (full-noise measure). Whether one O* works across models is
     open until the uniform measurement is in.

## 3. Experiment queue (4 GPUs, in priority order)

| ID | What | Why for the paper | Cost |
|---|---|---|---|
| P-A | Finish pi0.5 RoboCasa: P10 kettle k0 / k5, P11 600k CoffeeSetupMug k5 / k8, P12 toaster k5 / mixer k5, P13 kettle k3 / k6 | §2 | running; ends ~12-23 PM to 12-24 |
| P-B | Adaptive t on pi0.5 RoboCasa (toaster, then mixer) | the first test of adaptive where timing matters (A3) | 1 GPU, ~12 h per pair |
| P-C | Uniform authority profiles: pi0.5 LIBERO-Plus (2), SmolVLA (2), GR00T (4), pi0.5 RoboCasa (5) | §2 figure, A8 | ~1 GPU-h each, as overlap steps |
| P-D | Seed 1: toaster k0 / k4 / k6 | robustness of the RoboCasa window (A10) | 2 GPUs × ~12 h |
| P-E | R²_noise / conditional variance on naturally multimodal tasks (user idea 12-23) across pi0.5, SmolVLA, GR00T (+pi0 if its env still works) | A7, and the ambiguity question | inference only, ~1–2 GPU-h per model |
| P-F | (optional) ADM t2i cell | images completeness | 1 GPU, ~1 day |

No new image runs are needed for the paper except P-F; exp32 / exp34 / exp37 are complete and only need figures and
text.

## 4. Writing deliverables (ours)

1. §5.1 rewrite: VLA paragraph with the 4-setting window result and figure (LaTeX snippet:
   report/paper/snippets/vla_window.tex).
2. App.: GR00T / SmolVLA / LIBERO-Plus / RoboCasa setups.
   - Include the TD-clip instability report, which the user rule requires: unmodified DSRL diverged in 6 of 8 GR00T
     runs, and the clip is kept because it won 12 of 12 comparisons.
3. §6.1: the exp32 standard-benchmark table (Best-of-N early, guidance late, mixing) plus the re-noise control for
   warmth DSRL.
4. Fixes A4 (reconcile) and A6 (caption).
5. Update Fig. variance_summary rows (A7, A8).

## 5. Update 2026-12-23 ~02:00 (user)

- Budget: up to 6 steering jobs (requeue by default, kempner when needed). Wrap up robotics first. DNA, human motion
  or other modalities / conditioning may follow.
- Launched:
  - P-B as P14: adaptive k on toaster and mixer, job 4565215.
  - P-D as P15: seed-1 toaster k0 / k6, job 4565216.
  - Predictions are in exp_38 (02:00).
- New question from the user: is guiding at EVERY step necessary, as is common practice, and if not, when and how
  many steps?
  - Evidence so far, at matched total strength:

    | Setting | Every-step guidance vs fewer steps |
    |---|---|
    | Robots (pi0.5 LIBERO, Avoid, robomimic can) | one late step ≈ all steps, at ~1/10 the gradient evaluations |
    | SD3.5 preference rewards (exp32) | the late 4-step window w16 beats all-step on PickScore / aesthetic / HPS |
    | DiT reward | all-step best at high strength (+8.05 at λ .45); w4 best at λ .15 |
    | DPS inverse problems (DiT, ADM) | all-step is best overall: the measurement needs many corrections |
    | Proteins (Matthias) | every-step guidance at the same total strength costs designability (62% vs >85%) |

  - Missing: a clean **window-size × start sweep at matched total strength AND at matched compute**, in every
    modality we own, to state a rule ("w steps starting at t recover X% of all-step guidance").
  - P-G, after robotics wraps:
    - images: DiT reward, SD3.5 reward, ADM DPS inverse; w ∈ {1, 2, 4, 8, 20} × start;
    - robots: pi0.5 LIBERO OmniGuide w ∈ {1, 2, 4, 10} × start;
    - ask Matthias for the same sweep on FrameDiff / GaitDynamics.
    - The design note and predictions get written before launch.

## 6. Measurable questions for our sections (user 2026-12-23: "be thorough and ask a few questions we can measure")

Each question gets a written prediction before its runs (as in exp_38).

| Q | Question | Measurement | Status |
|---|---|---|---|
| Q1 | Does a VLA's noise authority O(k) = 1 − ρ_a(k) predict where noise-based steering (DSRL) stops working? | the same O(k) protocol on every model / benchmark; DSRL gain(k) / gain(k0); pooled correlation and a fitted threshold O* with a bootstrap CI | DSRL data mostly in (GR00T, SmolVLA, pi0.5 LIBERO-Plus, pi0.5 RoboCasa); the uniform O(k) is to do (P-C) |
| Q2 | Is the window a property of the architecture, the checkpoint or the task? | O(k) midpoint across 4 models × 2–5 tasks; pi0.5's LIBERO vs RoboCasa checkpoints are the same architecture; variance of the midpoint by model vs by task | partly: pi0.5 LIBERO ~8.4 vs RoboCasa 2.6–4.0; tasks within RoboCasa spread 2.6–4.0 |
| Q3 | Past the window, is steering only slower or capped? | learning curves to 600k at k5 / k8 (CoffeeSetupMug); steps-to-half-gain vs O | P11 running; toaster k6 already looks capped |
| Q4 | Can an agent find the window itself? | adaptive-k histogram and success where fixed k is NOT flat | P14 running (first test where k matters) |
| Q5 | Do noise-based steering methods share one window? | value-guided selection (critic rerank) vs DSRL k-curves on the same tasks | data in for GR00T, SmolVLA, pi0.5 LIBERO-Plus; selection follows the same authority (shallower) |
| Q6 | Is every-step guidance necessary? If not, how many steps, and where? | window size w × start t at matched total strength AND matched gradient evaluations; images (reward, inverse), pi0.5 OmniGuide; Matthias for protein / motion | partial evidence (§5); clean sweep P-G after robotics |
| Q7 | Does real multimodality make the noise matter more, and does it move the step where the mode is decided? | noise share of action variance, mode entropy and branch agreement by flow step, on naturally multimodal tasks (several valid solutions, normal prompts), across pi0.5, SmolVLA, GR00T (+pi0) | vague-prompt version done for pi0.5 / SmolVLA (×1.44 / ×1.04, no change in timing); natural-multimodality version P-E |
| Q8 | Are intermediate-k DSRL instabilities k-specific? | critic divergence rate and timing by k, unmodified recipe | GR00T: 6 / 8 diverged at every k (not k-specific); report as is |

## 7. User 2026-12-23 ~02:20: guidance in Q5, and explanatory factors

**Q5 extended: gradient guidance with backprop through the network**, on the same VLA tasks as DSRL and selection, so
each (model, task) gets all three method families' k-curves.
- First target: pi0.5 RoboCasa (the toaster / mixer / kettle tasks, where the DSRL window is sharp and early).
  - The energy is an OmniGuide-style attractor to the task object: an end-effector path from the action chunk, then
    distance to the object.
  - It needs a check of RoboCasa's action convention: delta vs absolute end-effector, and frames. Design note first.
- Then GR00T RoboCasa (torch, flow head) if time allows. pi0 / pi0.5 LIBERO guidance already exists (exp19 / 21 /
  24).
- Expected, from the paper's own story: guidance is best LATE (the clean estimate becomes informative), while DSRL /
  selection are best EARLY. If guidance on pi0.5 RoboCasa still works at k6–9, where DSRL fails, that is the
  cleanest same-task demonstration that the two families need opposite timing.

**Explanatory factors.** The goal is to say WHY the window sits where it does. Each factor gets the cheapest
experiment that isolates it. All are inference-only unless marked, to keep the scope bounded.

| Factor | Isolating comparison | Data |
|---|---|---|
| Conditioning | same model with stronger / weaker / no conditioning: DiT CFG 1 / 2 / 4; ADM class vs unconditional; VLA instructed vs vague prompt; pi0.5 RoboCasa O(k) with vs without the language prompt | mostly done; the RoboCasa prompt ablation is new and cheap |
| Noise schedule / steps | same checkpoint sampled with K = 5 / 10 / 20 flow steps (pi0.5), K = 4 / 8 (GR00T): does the window sit at a fixed noise level t or a fixed step fraction? | new, cheap |
| Checkpoint / training data | same architecture, different checkpoint: pi0.5 LIBERO vs pi0.5 RoboCasa365, one O(k) protocol | P-C |
| Task | the same checkpoint across tasks: 5 RoboCasa tasks (midpoint 2.6–4.0); GR00T 5 tasks | mostly done |
| Architecture | pi0.5 vs SmolVLA vs GR00T on comparable benchmarks | DSRL done; uniform O(k) in P-C |
| Modality / dimensionality | ρ curves vs t/T across images (latent 4k-D, pixel 196k-D), actions (50 × 12), proteins and motion (Matthias); within a model, executed sub-chunk (5 steps) vs whole chunk (50) | partly done; sub-chunk comparison is free from the existing authority CSVs |

Scope guard: no new models or benchmarks for robotics beyond the four VLAs. New modalities (DNA, motion conditioning)
only after robotics wraps up.
