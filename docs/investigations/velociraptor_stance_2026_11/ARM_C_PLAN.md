# Velociraptor stance: arm C plan

**Date:** drafted 2026-12-09, after B′ was judged (§5, Results of B′); its decisions settled 2026-12-10, before any
arm C code existed.

**Status:** agreed. On 2026-12-10 the maintainer settled all fifteen decisions in part 10 as this plan recommended,
except that calibration steps C2 and C5 run in a cloud session the maintainer authorized to load their archives (item
15). Telemetry T1-T6 is built. T1-T4 and T6 passed the identity check, and T5, the offline fall-trace tool, its own test
(part 7; part 8, steps 1, 3 and 4). The pad-load term is built, with T7, and off on every committed stage. With it off,
training is unchanged and the digests hold (part 3; part 8, steps 2 and 3). No screen seed has trained. The plan's rules
go into arm C's launch commits as a new §5 subsection, "Arm C", which fixes the base, the change and the whole screen
before any seed trains (§5, For arm C; §6). § numbers name the sections of
`docs/investigations/VELOCIRAPTOR_STANCE_DRIFT_2026_11.md`; "part N" names this plan's.

## 1. Status and what this plan is

**In short.** Arm C screens §6's window-aggregated pad-load term on arm A's recipe. That is the one recipe on which
the pad drift appeared, so it is the only one on which the screen can show whether the term holds the pads. Beside
it, from the same code and under the same rules, arm B's training runs unchanged on new seeds as **B″**. On arm B's
recipe the pads held on four of four seeds without the term, so B″ is the path to certification, and arm A is the
term's comparison.

The other parts of the plan:

- **The broad leg component.** It is left out. No arm seed leaned, and §6's form of it lowers the onset barrier by a
  quarter. A form that keeps the barrier is the alternative (part 3).
- **The 1M early ends.** No change claims to fix them. The screen judges early ends at 2M, on the certification panel
  and on a fresh panel, allowing one per panel as the stance gate's rail does. It bounds them at 1M through the pad
  bar, and it reports and traces every one.
- **The readouts.** The critic probe only reports. The hip, worse-ankle and ankle-split readouts are judged at every
  evaluation from 1M to 2M.
- **The runtime.** Every session runs on a CPU runtime, and the judge checks it.

On the data that exist (3042-3081 only), these rules would pass the four earlier arm B seeds and fail both arm A
seeds and both controls. Several of the rules were chosen knowing that, so only new seeds count, and the fresh panel
is judged.

**Sources.** It merges three independent drafts (evidence-first, mechanism-first and screen-design-first), each
scored by two reviews that re-checked their figures against the doc, the code and the data. The numbers come from
the doc, the judge reports of the six arm archives, the two control seeds' files, and read-only measurements made
on 2026-12-09 outside the repository, which loaded no archive and are not committed. Estimates are marked as
estimates.

**Measured for this plan (2026-12-09, at the branch tip ac7728ad):**

- **The statue on 3082-3121.** `stance_gate_report.py --zero-action --seed 3082`, under task 04770e4f, took 3.5
  minutes on one core:
  - 240 of 240 episodes reached the horizon, and no seed ended early;
  - reward 3722.6 ± 20.7, as §5 records;
  - median pads 0.309 / 0.296 (R / L), with the lighter pad at least 0.263 on every episode;
  - median |R−L| 0.032 (largest 0.108);
  - duty and coverage 1.000 on every episode.

  It clears every offline bar of part 5.
- **The 8,192-step identity check.** It evaluates once, at its end, only when the evaluation frequency is capped at
  the run length. The notebook does that for a node shorter than its cadence (`min(eval_freq, timesteps)`), and PR
  #714's check did it ("Eval num_timesteps=8192"). At the default 100,000 such a run would not evaluate.
- **The publication evaluation.** It (`EVALUATION_SEED = SEED + 3000`) runs only in `evaluate_stage_checkpoints`
  after a stage's budget, so a session stopped by hand never runs it. That training seeds 66-81 have publication
  seeds inside 3042-3081, and 82-121 inside 3082-3121, therefore touches no screen.

## 2. What arm C must answer

| Question | Where it is set | Arm C's answer |
|---|---|---|
| Does a term that reads where the load sits under each foot hold the pads where arm A's reward did not? | §5's decision rule (arm A failed on the pad share with its hip under 2°); §6 | the pad-load term on arm A's recipe, and its mechanism verdict (parts 3, 6) |
| How does it answer the 1M early ends on which both B′ seeds failed? | B′'s Then paragraph; §5, For arm C; §6 | part 5, The early ends |
| The probe's rule and the early-end allowance, fixed before training | §5, For arm C | part 5, The probe and The early ends |
| No readout watches the ankle split | §8 | the logged (commanded) split is judged over 1-2M; achieved angles are logged (T3) |
| T4 against CPU | §8 | every session on CPU, recorded per session and checked (T4) |
| Untraced early ends | §5, §8 | every early end traced with a committed tool (T5) |

Not answered here:

- whether posture and feedback can be separated (§8);
- the late fall cluster at steps 150-250 from 4M, which needs runs past 4M;
- more than two seeds per cell.

**The measured mechanisms, and what arm C does about each.**

| Mechanism | Evidence | Arm C |
|---|---|---|
| The ankle shifts the pad's load through changes the leg term barely prices | One full arm A 2M episode was traced (A s43, mirrored 3069 reset). Over steps 201-1000 its commanded ankle split was −3.01° and its achieved split −0.99°, every achieved leg error stayed under 0.8°, and the right pad carried 0.05 of its foot. Every leg-term variant prices those steps within 1.9 of the statue. Open-loop holds of the 2M action offsets cost 14.1 (A s44) and 24.3 (A s43) per episode against the statue (deterministic, 3042-3049). The live evaluations fell only 3727.9 → 3716.1 and 3727.2 → 3714.9 from 1M to 2M | the pad-load term |
| The narrow leg term pulls back weakly from an established lean | at 7°, 1.1 per episode per degree under arm A against 9.2 under the raptor's original 0.5 / 0.20 (§2) | none: no arm seed leaned (hip pitch DC at most 0.46° to 2M on six seeds; B s44 at most 0.49° to 5.4M) |
| The 1M early ends: a lopsided response to resets that leave the body drifting left | five traced (§5, What the failures are); the reward already prices their onset (part 5) | the screen; no change claims them |

## 3. Base and changes

### Two cells

| Cell | Recipe | Task | Change from its base | What it answers |
|---|---|---|---|---|
| **arm C** | arm A's, 752fd4bd (no mirror-KL), critic phase on | new, computed at its launch commit | the pad-load term | whether the term holds the pads where arm A drifted |
| **B″** | arm B's, 08ac74b7 (mirror-KL), critic phase on | 04770e4f | none | whether arm B's training passes, on new seeds, a screen that reads what certification reads |

**Why arm C runs on arm A's recipe.**

- Arm A is the only recipe on which the pad drift appeared. Neither arm A seed had the lighter pad at 0.15 or more on
  any of its 40 seeds at 2M.
- On arm B's recipe all four seeds held the pads without the term (40, 39, 40 and 40 of 40 at 2M), so no readout
  there could show the term working.
- The term was calibrated under arm A's leg term and against arm A's archives.
- §6 allows either base. The term gives the same charge with the feet swapped, so it can join mirror-KL later.

**Why B″ runs beside it.**

- Arm B kept both pads at the statue's level on all four seeds through 2M, and B s44 kept them to 5.4M (hip at most
  0.49°, ankle L−R at most 0.43°). Arm B's falls mirror with the reset noise.
- Arm B failed the registered screen and B′ only on the readouts arm C changes: the probe and the 1M early ends.
- B″ costs two sessions and no code of its own.
- It is a third screen of arm B's training under rules loosened after seeing arm B, and the record names it so
  (part 9).

**Not chosen:**

- **Arm B plus the term (C-B).** On arm B's recipe the term cannot show it works. A pass would carry into an 11M
  certify run a term whose effect went untested, beside a recipe whose behaviour is known to 5.4M.
- **Arm C alone.** Its base carries arm A's one-sided weakness: A s43 still fell on 3069 at 2M, with the same
  reset-noise margin (0.75) as at 1M.

The maintainer declined both on 2026-12-10 (part 10).

### The pad-load term

**Why not the Compsognathus reading as written.** `support_geom_coverage_weight`
(`compsognathus_longipes/anatomical/env.py:161, 429-456, 524-532`) is a per-step yes/no reading. For each foot it
takes the share of the foot's four support geoms that carry load on at least 5 of the step's 10 substeps, and it has
no load guard. Arm A's drift barely shows in it:

- In the 2M panels, 234 of 240 (A s43) and 240 of 240 (A s44) episodes had the lighter pad under 0.15. Of those, 180
  and 228 still kept a pad duty of 0.5 or more.
- A pad-only coverage reading prices the A s44 and A s43 2M holds only 4 and 21 above the statue, and it charges the
  noisy statue 496-550 per episode.
- A per-step share band charges the noisy statue 514-556 and separates the A s44 2M hold from it by only 36.

Only a force-weighted share over a time window tells the drift from the noise. On the statue, the window share from
the touch sensors equals the gate's floor-truth `support_geom_share` to 3.5e-10.

**Definition** (raptor only, opt-in, off by default). At each control step (0.01 s), for each foot:

- P is the substep mean of the metatarsal pad's touch sensor (`r_foot_touch` / `l_foot_touch`). F is the substep
  mean of pad + d3 + d4 touch.
- Both are smoothed by a moving average, α = dt / τ = 0.02 at τ = 0.5 s. At each reset the averages start from the
  statue's nominal values (F = 73.6 N, half the body weight; P = 0.30 F). Starting from the first reading would charge
  every statue 25-35 per episode during the settle.
- The share is s = P / F when F is above 14.7 N (0.1 BW), and 0 otherwise, so a lifted foot pays in full.
- The charge is d = max(clip((L − s) / L, 0, 1), clip((s − U) / (1 − U), 0, 1)), with L = 0.25 and U = 0.45.
- The reward is −w × the mean of the two feet's d. That is at most w per step and the same with the feet swapped, and
  no step counter enters it.

| Key (`[env]`) | Default | Arm C |
|---|---|---|
| `pad_load_weight` | 0.0 | from the sizing rule (part 4); 1.20 expected (estimate) |
| `pad_load_share_lower` (L) | 0.25 | 0.25 |
| `pad_load_share_upper` (U) | 0.45 | 0.45 |
| `pad_load_window_s` (τ) | 0.5 | 0.5 |
| `pad_load_min_foot_force` | 14.7 | 14.7 (N) |
| `pad_load_nominal_share` | 0.30 | 0.30 |

One `OPT_IN_TASK_KWARGS` entry (velociraptor `base_env.py:144-149`), `("pad_load_weight", 0.0, (all six keys))`, keeps
the six keys out of every task fingerprint while the weight is 0. Locomotion, the behaviours, the walk (3c4857db),
main's stance (9bb2c75d) and the arms' stance (04770e4f) then keep their digests, and only arm C's stance moves.

**Code** (sizes are estimates):

| File | Change | Lines |
|---|---|---|
| velociraptor `base_env.py` | kwargs, checks, the opt-in entry, touch ids resolved in `__init__`, an `_accumulate_substep` override that keeps the two pad touches per substep, the reset, a reward section, the total | 80-100 |
| shared `reward_functions.py` | a pure band helper on `band_excess` | about 25 |
| `diagnostics.py`, `visualization.py` | the `reward_pad_load` key, for `diagnostics.npz` and the reward decomposition's weights (`gate_progress.npz` records `term_pad_load` from the env's info key alone) | 1 each |
| tests | see below | 150-200 |

The tests cover:

- the term off: the reward is bit-identical, no info key is added and the fingerprint is unchanged;
- the substep record holds the step's own five substeps;
- the arithmetic, the load guard and both band edges;
- the same charge with the feet swapped;
- the averages reset to nominal;
- calibration pins at w = 1: the statue under 60 per episode, and an A s44-like hold over 250.

**Built (part 8, step 2, 2026-12-10).** In 7771f5af, with a6d57021 (the pinned key set of a T. rex test) and 165bad68
(review fixes). It is the definition above. What the code settles:

- **Readings.** P reads `r_foot_touch` / `l_foot_touch` at the addresses `_cache_ids` resolved, the leads of the
  per-foot sensor groups. F is `_foot_contact_forces()`, the same values the support terms' foot-force block keeps,
  bit for bit. Both are recorded at each substep, after `mj_step`.
- **Averages.** They move once per control step, at its last substep: x ← x + α(v − x), where v is the step's substep
  mean. The load guard reads the smoothed F.
- **When they run.** On every step while the `[env]` or a live command's stand block pays the term, so a walk's stand
  block that pays it runs them on cruise steps too. This is fixed at construction, because a stop writes its stand
  block's weights over the `[env]`'s for the step (D-D62). A weight that a reward ramp raises above 0 turns them on
  for the env's life. While the term is off nothing is recorded.
- **Outside a step.** A state whose substeps are not the current step's reads the averages one step on, with its
  instantaneous touch standing in for the step's means, and keeps nothing. That is a state before the first step, or
  one posed after a step and released with `_invalidate_substep_aggregates()`, as a posed probe must be. Scoring again
  the state a step left reads that step's averages.
- **Info and total.** While the weight is above 0, `info` gets `r_pad_load_share`, `l_pad_load_share`,
  `pad_load_charge` (the feet's mean charge) and `reward_pad_load`. `reward_pad_load` is the last term in
  `_get_reward_info`'s sum, after the airborne term.
- **Checks.** At construction:
  - the weight is finite and at least 0;
  - 0 < L ≤ U < 1;
  - the guard is finite and at least 0;
  - the nominal share is in [0, 1];
  - τ is finite and at least one control step.
- **Size.** 156 lines in `base_env.py`, 23 in `reward_functions.py`, 5 in `diagnostics.py` and 1 in
  `visualization.py`. The tests are 588 lines in `test_pad_load.py` and 40 in `test_reward_functions.py`, with small
  edits to three others (`test_anatomical_rewards.py`, `test_curriculum_balance_telemetry.py`,
  `test_visualization.py`).

Measured at w = 1 on the stance's `[env]`, deterministic, as charge per episode:

| Hold | 3042-3049 | 3042-3057 |
|---|---|---|
| statue | 17.9 (largest 52.5) | 19.7 (the plan's 20) |
| both ankles 2° toe-ward | 396.6 (the plan's 397) | |
| both ankles 1° heel-ward | 10.7 (the plan's 11) | |
| left ankle 3° toe-ward | 334.0 (least 290.9) | 343.7 |
| right ankle 3° toe-ward | 356.6 (least 288.5) | 359.1 |

The calibration pins hold the statue under 60 and the left-ankle hold over 250, on 3042-3049. No archive loads in a
sandbox (part 10, item 15), so the left-ankle hold stands in for the A s44-like hold:

- It is arm A's side: arm A's left ankle went lower and its right pad unloaded. On 3042-3049 the hold leaves the right
  pad a median 0.071 of its foot's load after step 200, and the left 0.281 (each episode's median of the term's share,
  averaged over the eight seeds). The right-ankle hold is its mirror image.
- 3° is about arm A's largest commanded ankle split from 1M to 2M (3.30° and 2.94°, A s43 and A s44).

Off, the term changes nothing:

- the stance (04770e4f), the walk (3c4857db) and main's stance (9bb2c75d) keep their digests;
- `digest_snapshot` prints the same 753 lines before and after, and with `--exact` the same 36,649;
- training is unchanged (part 8, step 3).

On, a 16,384-step run of arm A's stance with the weight at 1.2 recorded `term_pad_load` at −36.4 and −36.0 per episode
at its two evaluations: a charge of 30.3 and 30.0 per episode. Its `diagnostics.npz` recorded a finite
`reward_pad_load`.

**What it would cost the drifts** (charge per episode at w = 1; open-loop holds of each archive's action offsets on
3042-3049 under one noise stream, the statue on 3042-3057; deterministic / σ 0.08 / σ 0.10):

| Hold | Charge |
|---|---|
| statue | 20 / 68 / 104 |
| A s44 1M | 50 / 107 / 146 |
| A s44 2M | 331 / 340 / 350 |
| A s43 2M | 442 / 428 / 287 |
| control s42 1M | 408 (deterministic) |
| both ankles −2° | 397 (deterministic) |
| −2° lean with 30% heel pulses at 2 or 5 Hz | 82-83 (deterministic); 185 at σ 0.08 (2 Hz) |
| heel-ward +1° | 11 / 27 / 66 |

Arm A's reward prices the same 2M holds at only −14.1 and −24.3 against the statue.

**What it aims at, and what would show it worked.** It aims at a pad that unloads under a steady shift of load, as in
arm A's drift and the control's lean (pads 0.027 / 0.305 on the control s42 1M hold). It would show it worked through
the mechanism verdict on arm C (part 6). The verdict is **held** if, on both seeds:

- at most 4 of the seeds that reached the horizon on 3042-3081 at 2M have the lighter pad below 0.15 at a heading;
  and
- the live ankle split stays within 1.0° at every evaluation from 1M to 2M.

Arm A missed both on both seeds: no seed that reached the horizon cleared the pad bar at 2M, and its splits reached
3.30° and 2.94°. If the term did nothing,
two new arm A seeds would both meet the verdict with a probability of about 0.06-0.1 (estimate: arm A drifted on 2 of
2, under a Jeffreys or uniform prior on its drift rate). Report-only: `term_pad_load` at each evaluation against the
statue's charge, and the live pad shares (T1). A drift the term resists shows as a rising charge before the pads move.

**What would show harm:**

- the heavier pad's median above 0.45 at 2M (heel-ward loading; reported);
- the duty bar failing while the pad share holds (stamping);
- the fall shares rising;
- the critic's explained variance at 1M and 2M below the control's 0.69 (reported).

**A correction to the term's mapping.** The stance's PPO γ is 0.98 (`stance.toml` `[ppo]`), at a 0.01 s control step
(`timestep` 0.002 s × `frame_skip` 5). That is a horizon of about 50 steps (0.5 s), not the 1 s of γ 0.99. With τ =
0.5 s, a step change in a pad's load reaches the critic at about half the discounted value of an immediate charge
(24.7 against 50 per unit charge per step). The sizing per episode does not change. The term's push on the onset of a
drift is about half what its steady price suggests.

### Left out: the leg term's broad component

§6's second change aims at a recall from an established forward lean, and no arm seed leaned. It does not answer
either failure that did appear:

- **The left-right split.** The leg term prices the traced arm A 2M episode within 1.9 of the statue under every
  variant.
- **The 1M early ends.** No leg joint passes 6° before steps 96-267 of the five traced falls. By then the right foot
  has carried under 0.2 of the load for 18-79 steps and the body has rolled −9 to −15°.

§6's form (a) also gives up a quarter of the onset barrier, and of the pull home at step 50 of the traced falls (52-59
against 68-78 per degree). The screen could only show that the component did no harm.

**A correction for §2 and `stance.toml:105-107`.** §2 says "The broad part (arm C, §6) restores the recall", and the
config comment says "(arm C adds one)". Under §6's form the leg term pulls back less than the raptor's original 0.5 /
0.20 term for both hips from 5.5° to 18.9° (3.3 against 9.2 per episode per degree at 7°; 3.0 against 8.9 at 10°). It
restores part of the recall against arm A only.

The forms (both hip pitches moved, §2's method, recomputed exactly; the statue on 3042-3081 with zero action):

| Form | weight, `broad_fraction`, `broad_scale` | 2° costs | Pull at 7° / 10° | Statue |
|---|---|---|---|---|
| raptor original | 0.5 / 0.20 rad, no broad part | 3.75 | 9.2 / 8.9 | — |
| arm A | 1.0, 0, — | 96.4 | 1.1 / about 0 | 3728.36 ± 14.29 |
| (a) §6, the T. rex's | 1.0, 0.25, 6.0 | 73.2 | 3.3 / 3.0 | 3731.70 ± 11.00 |
| (b) arm A plus 0.25 × 6 | 1.25, 0.2, 6.0 | 97.3 | 3.6 / 3.0 | 3978.25 ± 14.40 |
| (c) arm A plus the original | 1.5, 1/3, 4.0 | 100.2 | 10.3 / 8.9 | 4227.89 ± 14.77 |

Form (c) is exactly arm A's 1.0 / 0.05 plus the original 0.5 / 0.20, so its pull is never weaker than either.

**The maintainer left it out (part 10, item 3).** If a later arm adds a broad component, it should take (c), not
(a), beside the term; the mechanism verdict would then read the pair. The code would be:

- five edits in velociraptor `base_env.py`:
  - the constructor kwargs `leg_home_pose_broad_fraction = 0.0` and `leg_home_pose_broad_scale = 6.0` beside line
    234, with the T. rex's names and defaults (its 288-289);
  - the attributes at 288-289;
  - checks after 318-319 as the T. rex's 456-459 (the fraction in [0, 1], the scale above 1);
  - both passed after the `1.0` in the soft-home-pose call at 718-723;
  - an `OPT_IN_TASK_KWARGS` entry. This entry is required: without it the stance moves to 976296cb and the walk to
    74a0c2b5 even with the part off, and main's 9bb2c75d and every raptor behaviour would move too.
- the statue at about 4228. This moves `collapse_peak_floor_reference`, its test pin
  (`test_velociraptor_mongoliensis_stance_gate_config.py:281`) and the stance.toml header's start-budget figures.
- a fall that forfeits more, because the added part pays almost 0.5 per step near home.

## 4. Calibration before training

Arm C's weight comes from a rule fixed here, before any of its inputs is measured.

**Sizing rule.** w is the smallest multiple of 0.05 with 200 · w ≥ 1.2 × max(T, 193), where:

- 200 · w is the price per episode of one pad held at the gate's bar (0.15) at L 0.25;
- T is the largest noise trade C2 measures;
- 193 is §2's larger trade (control s46's 1M policy).

At T ≤ 193 this gives w = 1.20. If that w exceeds 1.5, or fails C1, C3, C4 or C5, arm C does not launch with the term.
The commit then records the measurements, and the maintainer chooses between B″ alone and stopping. Measured under
arm A's term, conditions 2 and 3 leave a window of about w 1.16-1.36 (estimate). The margins 1.2 and 0.8 and the bars
below are this plan's proposals, not calibrated values.

| | What | Where it runs | Bar at the chosen w |
|---|---|---|---|
| C1 | The term's charge on the statue on 3042-3081, 3082-3121 and 7042-7081, deterministic and at σ 0.03, 0.05, 0.08 and 0.10 (one independent noise stream), under arm C's whole `[env]`. Also the statue's full reward under arm C (`zero_action_baseline.py`), which sets `collapse_peak_floor_reference` (about 3704 expected: 3728.4 less about 24; estimate) | sandbox, repo code | at most 30 per episode deterministic, at most 150 at σ 0.10 (w = 1: 20 and 104 on 16 seeds) |
| C2 | The noise trade T of A s43 2M, A s44 2M, control s42 1M and 3M, and control s46 1M. Each rolls at its own action std against the statue under paired noise (§2's protocol), scored under arm C's task with the term off; the term's charge on the same rolls is recorded | a cloud session the maintainer authorized on 2026-12-10 for these archives only (part 10, item 15) | sets w. Arm A's own trade is unmeasured: deterministically its drift costs only 14-24, so it may be a wander across a flat reward rather than a trade, and then the 193 floor sets w |
| C3 | Heel-ward holds at +1° and +2°, and the stamp holds (a −2° ankle lean with 30% heel pulses at 2 and 5 Hz), deterministic and at σ 0.08 and 0.10 | sandbox | heel-ward: w × the term's saving ≤ 0.8 × the loss in the rest of the reward (w = 1: saving 41-44 against a loss of 75-80, a cap near 1.36). Stamps: the stamped lean costs at least 50 per episode over the statue (w = 1: 82-83 against 20) |
| C4 | The start-of-training budget at σ 0.07, 0.10, 0.22, 0.37, 0.5 and 1.0 | sandbox | the stance.toml header's rule: staying up pays at every σ and the penalties stay under about half the alive bonus (w = 1: 0.115 per step at σ 0.10; 0.34 at σ 0.22, where the reward is +2.15 per step with falls counted; 0.08 at σ 1.0) |
| C5 | The term's charge on deterministic rolls of the B′ s50 and s54 2M archives on 3042-3081 (undrifted, arm-B-like policies) | the same session, under the same authorization | within C1's σ 0.10 statue range; above it, the launch waits for review |

**Statue references** (no archive):

- **3082-3121.** Measured on 2026-12-09 (part 1); it clears every bar. The roll is repeated under arm C's task at its
  launch commit. The term does not change the dynamics, and every report rolls the statue on its own panel anyway.
- **Each seed's in-training evaluation panel.** One environment is reset with seed + 1000 and then reset 39 times
  unseeded: panels 1066, 1070, 1074 and 1078. The record is each pad's median, the lighter pad's least value and
  |R−L|, which the judge prints beside T1. On panels 1050 and 1054 the statue's pad medians were 0.293-0.309, its
  lighter pad at least 0.262-0.266, and its |R−L| median 0.030-0.032 (largest 0.090-0.092).

**Pilot.** 300,000 steps on seed 200 (environments 200-203) under arm C's config at its launch commit, outside every
screen block: about 15 minutes on four cores (estimate). It stops the launch only on a crash, a non-finite value, or
an evaluation charge of the term above the σ 0.10 statue's. Its numbers are recorded, and nothing in the screen is
tuned on them.

## 5. The screen

### Seeds

| Use | Training seeds | Environments | In-training evaluation |
|---|---|---|---|
| controls and registered screens | 42-49 | — | — |
| B′ | 50, 54 | 50-57 | — |
| reserved for a certify run | 58, 62 | 58-65 | — |
| **arm C** | **66, 70** | 66-73 | 1066, 1070 |
| **B″** | **74, 78** | 74-81 | 1074, 1078 |
| substitutes, in order, for either cell | 82, 86 | 82-89 | 1082, 1086 |
| the next arm, if any | 90, 94 | 90-97 | — |
| the pilot | 200 | 200-203 | 1200 |

Each seed trains once. A dropped session resumes its `RUN_ID` (`RESUME_STAGE = "stance"`) on a CPU runtime. A session
that died before its first 100k checkpoint relaunches under the same seed and ref as `vr_screenC_s66b`.

A substitute replaces a seed only when that seed's run reads NOT COUNTED on its record (commit, seed, environment
count or hardware), never because of its readouts.

### Commits and launch

Three commits, in the pattern of arms A and B and of B′:

1. **L_B″** holds:
   - the telemetry (part 7);
   - the pad-load term's code, off;
   - the committed fall-trace tool;
   - the judge's arm C mode, without refs;
   - this section of the doc.

   Its `stance.toml` is arm B's, byte for byte, so it trains task 04770e4f with recipe 08ac74b7.
2. **L_C** is L_B″ plus arm C's `stance.toml`:
   - the four `[ppo]` symmetry keys removed, so the recipe is 752fd4bd, confirmed by its digest before commit;
   - the six pad keys at their calibrated values;
   - `collapse_peak_floor_reference` from C1, with its test pin;
   - the measured comments.

   Its task digest is recorded in the doc.
3. **J** adds both full shas to the judge's refs. The doc records J and the judge file's sha256, which the judge
   prints.

Only L_C counts for arm C and only L_B″ for B″. Arm A's and arm B's refs, B′'s 62397966, any earlier arm C commit, a
later commit, and a missing, shortened or `unknown` sha read NOT COUNTED or UNVERIFIED.

```python
REPO_REF = "<L_C, all 40 characters>"     # B″: "<L_B″, all 40 characters>"
SPECIES = "velociraptor_mongoliensis"
EMBODIMENT = "anatomical"
ALGORITHM = "ppo"
BEHAVIOR = "stance"
RUN_KIND = "screen"
CRITIC_PHASE = True
SEED = 66                    # arm C: 66, 70; B″: 74, 78
RUN_ID = "vr_screenC_s66"    # vr_screenC_s70, vr_screenBpp_s74, vr_screenBpp_s78
N_ENVS = 4
TRUNK_FROM = ""
RETRAIN_FROM = ""
QUICK_TEST = False
```

### Runtime and stop

- **Runtime.** Every session of every seed runs on a Colab CPU runtime (no accelerator). The judge reads the
  per-session hardware record (T4):
  - a session on any GPU makes the run NOT COUNTED;
  - a missing record makes it UNVERIFIED.

  The registered arms ran on CPU and B′ on T4s, and that difference crossed B′'s training seeds (§8). CPU ran at
  255-395 steps/s against the T4s' 256-267, and a CPU runtime was available when no L4 was.
- **Batches.** Four sessions, two at a time, with one seed of each cell per batch: {C s66, B″ s74}, then {C s70,
  B″ s78}. A session effect then falls on both cells.
- **Budget.** `[curriculum] timesteps` stays at 11M: a shorter budget would compress the cosine learning rate.
- **Stop.** Stop by hand once `models/stage1_3000000_steps.zip` is in Drive, as §5's Stopping describes. The verdict
  reads the 1M and 2M archives and the live rows to 2M; the 3M archive is rolled only on a panel where the 2M archive
  ended a seed early (reported). A session that ends between 2M and 3M loses nothing judged.
- **Time.** To 3M, at 255-395 steps/s, a session takes about 2.5-3.5 hours with the evaluations (estimate), so the
  two batches take about 5-7 hours.
- **Copy.** Copy the stage directory whole, with `models/`, `diagnostics.npz` and `eval_episodes.csv`, and the run
  directory's `provenance.json`. The B′ copies hold `provenance.json` and a `diagnostics.npz` to about 0.08M only, and
  no `eval_episodes.csv`.

### Live readouts (judged, both cells)

Rows after 2M are not read. A readout reads `not reached` while its data are missing, including fewer than 11
evaluations from 1M to 2M.

| Readout | Reads | Control s42 / s46 | Arm A s43 / s44 | B s43, B s44, B′ s50, B′ s54 | FAIL if |
|---|---|---|---|---|---|
| Hip pitch DC, L/R mean | `gate_progress.npz`, each of the 11 evaluations from 1M to 2M | max 7.93 / 7.55° | max 0.46 / 0.33° | max 0.32-0.37° | any above 2° |
| Worse ankle DC | the same | min −5.46 / −3.40° | min −1.89 / −1.57° | min −0.30 to −0.29° | any below −1° |
| Ankle L−R DC (commanded, `leg_dc_l_minus_r_ankle_deg`) | the same | max abs 4.73 / 3.14° | max abs 3.30 / 2.94°; above 1.0° from 1.3M / 1.1M | max abs 0.21-0.45° | any abs above 1.0° |
| Median CoM fore-aft, truncated training episodes | `train_episodes.csv`, 0.5-1M | 0.084 / 0.092 m | 0.062 / 0.063 | 0.063-0.064 | above 0.075 m |
| Training fall share | `train_episodes.csv`, 0.5-1M and 1-2M | 18.7 / 16.7% and 7.8 / 6.4% | 5.6 / 6.1% and 4.2 / 4.7% | 3.3-11.5% and 1.1-5.3% | above 18.7% or 7.8% |

The hip and worse-ankle bars are the registered ones, now read at every evaluation from 1M to 2M instead of at 1M
only. The ankle-split readout reads a key logged since the registered screen. Its 1.0° bar is set after seeing arms A
and B, at about twice arm B's largest value, and its false-fail rate is unknown: B′ s54 reached +0.65° at 2.1-2.3M,
after the window.

**Reported only:**

- the probe;
- the in-training evaluations' early ends at each evaluation;
- each pad's live share (T1), beside the statue's on the seed's own evaluation panel;
- `term_pad_load` (arm C), beside C1's statue charge;
- training falls by side (T2);
- the achieved leg angles (T3);
- the critic's explained variance at 1M and 2M (the control's 0.69-0.87).

### Offline bars (judged, both cells)

`stance_gate_report.py`, 40 seeds × 6 headings, each report bound to its stage's checkpoint, normalisation and task
by sha256, as in B′.

| Archive | Panel | Lighter metatarsal pad ≥ 0.15 at every heading | Duty ≥ 0.5 and coverage ≥ 0.8 | Early-ended panel seeds |
|---|---|---|---|---|
| 1M | 3042-3081, judged | on at least 36 of 40 seeds; an early-ended seed counts below | on every seed that reached the horizon | judged through the pad bar: with the standing seeds that miss it, more than four fail |
| 2M | 3042-3081 and 3082-3121, both judged | on at least 36 of 40 seeds on each; an early-ended seed counts below | on every seed that reached the horizon | at most one on each panel |
| 1M on 3082-3121 and on 7042-7081; 2M on 7042-7081; 3M where a 2M archive ended a judged seed early | reported | | | |

On the existing reports for 3042-3081:

- **The four arm-B-like seeds.** 39, 39, 38 and 37 seeds clear the pad bar at 1M, with 1, 1, 2 and 3 early ends. At
  2M, 40, 39, 40 and 40 clear it, with 0, 1, 0 and 0 early ends. All four pass.
- **Arm A.** It has 0 and 0 at 2M, and fails.
- **The controls.** They fail at 1M (pad 0.000).

Rolls per seed: six (1M and 2M on three panels), at about 9-10 minutes each on one core.

### The probe (reported only)

The judge prints the onset and the hold of the smoothed gap at margins 0, 0.02 and 0.05, beside the controls' onsets
(s42 / s46: 139264 / 172032 sign-only, 237568 / 278528 at 0.02, 245760 / 401408 at 0.05).

**Why it only reports:**

- Under the sign-only rule it fired before 1M on four of six arm series: A s43, A s44, B s44 and B′ s50. At 0.02 it
  fired on two: A s43's early excursion and B′ s50's hold to 1.5M. None of them leaned: every arm seed's hip pitch DC
  stayed under 0.5° through 2M.
- In both controls, the hip, worse-ankle, CoM and offline pad readouts had already failed by 1M. In a 2M screen the
  probe made the warning earlier but did not change which seeds failed. The 1M-2M posture readouts now cover a lean
  that starts after 1M.

**Not chosen:**

- a margin of 0.05. Only the controls fire at it, but it would be calibrated on the series it judges;
- a probe that fails only together with a physical readout. It adds nothing unless that readout's bar is lower than
  the registered one, which would be a new post-hoc bar.

For arm C, the bank gains one-sided ankle rows (T6). They are reported only, and B″'s mirror critic reads them about
symmetric by construction.

### The early ends (how arm C answers them)

1. **No change in arm C claims to remove them.** A check of the five traced registered falls, made for this plan and
   seen from step 100 at γ 0.98, puts numbers on what the learner sees:
   - the reward gap to the statue while the policy stands is already 31-104;
   - the statue-level reward the fall forfeits is 1-52;
   - the pad term would add 8-14 per unit weight, about 8-43% of the two together at w 1.20 (estimate).

   The undiscounted 646-838 lost steps are not what the learner sees at the onset: it prices the onset more than the
   fall. So the term may speed the outgrowing, but that is untested. B′'s 1M archives had pads at the statue's level
   (0.283 / 0.288 and 0.279 / 0.279) and still ended two and three panel seeds early. The broad component engages
   only once a fall is committed, and it is left out.
2. **What they are, as far as traced.** The five traced ends (A s43 1M and 2M on 3069, B s43 1M on 3069, B s44 1M and
   2M on 3063) are the same slow fall to the left:
   - the reset leaves the body drifting left at 0.031-0.034 m/s, inside the −0.048 to +0.046 m/s spread of spawn
     velocities measured on two in-training panels;
   - the legs respond lopsidedly;
   - the right pad never reloads, where the statue's reloads by step 75-100;
   - by the first step any leg joint passes 6°, the body has rolled −9 to −15°.

   None of B′'s 14 early ends was traced (5 on 3042-3081, 9 on 7042-7081, 6 of the 9 with the left foot light).
3. **They look like a stage of training.**

   | Archive | 1M, 3042-3081 | 2M, 3042-3081 | 1M, 7042-7081 | 2M, 7042-7081 |
   |---|---|---|---|---|
   | A s43 | 1 | 1 | not rolled | not rolled |
   | A s44 | 2 | 0 | not rolled | not rolled |
   | B s43 | 1 | 0 | not rolled | not rolled |
   | B s44 | 1 | 1 (stands on 3063 from 3M) | not rolled | not rolled |
   | B′ s50 | 2 | 0 | 3 | 0 |
   | B′ s54 | 3 | 0 | 6 | 0 |

   The in-training evaluations agree, though not seed for seed:
   - every arm-B-like run ended 1-5 of 40 episodes early at evaluations from 0.2-0.4M on;
   - this went on past 1M: B s43 to 1.6M, B′ s50 to 1.5M, B′ s54 to 1.3M, and B s44 one at each evaluation from 1.5M
     to 1.9M;
   - none ended early at 2M, and B′ s54 had one each at 2.2M and 2.3M.
4. **The rule reads them where certification will.** Each judged panel at 2M allows one early-ended seed, the stance
   gate's own rail (`max_hop_or_fall_episodes = 1`, `stance.toml:544`). At 1M, early-ended seeds count against the
   36-of-40 pad bar on 3042-3081, so more than four early ends, together with any standing seed that misses the pad
   bar, fail the seed. The 1M counts on all three panels are reported beside B′'s and arm A's. The rule counts seeds,
   not episodes: every early end seen so far ended at all six headings at the same length.
5. **Every early end is traced** after the verdict with the committed tool (T5). Its side, its step, its spawn
   velocity (T2) and the light foot's load are recorded beside the verdict.

**What this does not answer:**

- A policy that falls at 1M and has recovered by 2M passes.
- The cause of the 1M weakness stays open. Under 04770e4f every control checkpoint stands on 3063 and 3069, while
  each of the six 1.0 / 0.05 1M archives ended one or both of them early.

**The odds** (Poisson-Gamma, few archives, illustrative; the counts on 3042-3081 come mostly from 3063 and 3069). If a
cell behaves like arm B's four seeds:

- both its seeds meet the 2M rule on both judged panels with a probability of 0.80-0.88 (three models);
- both stay within four early ends at 1M on 3042-3081 with a probability of about 0.89;
- together that is about 0.7-0.8, treating the two as independent (estimate).

At a true rate of one early end per panel at 2M, both seeds pass with a probability of 0.29.

### The fresh panel

- **3042-3081 stays judged.** Certification reads it and every earlier verdict used it. It is known to hold 3063
  and 3069.
- **3082-3121 is judged at 2M.** No trained policy has rolled it. The statue clears every bar on it (part 1), and
  each report rolls its statue alongside. Its 2M rule is the one part of the early-end rule not set knowing its seeds.
- **7042-7081 is reported only.** It has been seen: B′'s 1M archives ended three and six seeds there, and the
  control's handoffs were audited there. It is rolled for continuity with B′.

### The judge (`screen_judge.py --screen arm-c`)

About 200-300 lines plus tests (estimate); B′'s mode cost +183 / −15. The changes:

- **A per-screen spec replaces B′'s booleans.** For each cell it holds:
  - its digests, seeds and substitutes, and `n_envs` 4;
  - its refs and earlier refs (NOT COUNTED);
  - the probe rule (report);
  - the posture window (1M-2M, 11 evaluations) and the split bar (1.0°);
  - the 1M pad-bar rule;
  - the 2M allowance per judged panel;
  - the judged and reported panels;
  - the hardware rule (CPU per session).

  The registered and B′ modes are expressed in the same spec.
- **ARMS rows.** (arm C's task prefix, 752fd4bd) → "arm C". B″ uses arm B's row, told apart by its refs and seeds as
  B′ is.
- **Panels.** `offline()` takes the panel start from each report (3042, 3082 or 7042, 40 seeds each) instead of the
  hard-coded 3042. A report on 3082-3121 is accepted as screen evidence: the stance gate's own report calls that grid
  an audit, which is right for the gate.
- **New readouts and prints.** The posture windows, the split and the mechanism verdict. The report-only prints: each
  early end (seed, length, light foot and its load share, the light pad's duty), T1's pad shares beside the statue's,
  T2's falls by side, `term_pad_load`, and T4's hardware per session.
- **Kept from B′.** The report binding and the print of the judge's own sha256.

The tests:

- synthetic stages and reports at each rule's edge:
  - 1M with 4 and with 5 early ends;
  - 2M with 1 and with 2 early ends on each judged panel;
  - a missing 3082-3121 report, which reads INCOMPLETE;
  - a GPU session (NOT COUNTED) and a resumed session with no hardware record (UNVERIFIED);
  - 10 evaluations from 1M to 2M (not reached);
  - a split of 1.00° (ok) and 1.01° (FAIL);
- the registered and B′ modes printing byte-identical output to 900e5eed's judge on the six arm stage directories;
- those six read under arm C's mode as NOT COUNTED, with arm A failing its 2M pad bar, split and worse ankle and the
  four arm B seeds passing on 3042-3081.

The controls have no 2M report and stay out of that last test.

## 6. Decision rule and Then

**Decision rule.**

- A seed's verdict:
  - FAIL on any failing judged readout;
  - INCOMPLETE while data are missing;
  - NOT COUNTED or UNVERIFIED on its record: commit, seed, environment count or hardware;
  - PASS only with every judged readout ok.
- A cell passes only if both its counted seeds pass.
- Each failing seed's kind is named, in this order of precedence:
  - drift or lean: a 1M-2M posture readout, the CoM, or a pad, duty or coverage bar;
  - training falls: a fall share above its bar;
  - early ends: more than one early-ended seed on a judged panel at 2M, or the 1M pad bar failed only through early
    ends, with every other readout ok.
- **The mechanism verdict** (arm C only): held or not held, as defined in part 3. It is read whatever the cell's
  verdict.
- **If both cells pass,** B″ goes on. This preference is fixed now: its recipe has held the pads on six seeds to 2M
  and on one to 5.4M, and its falls mirror.

**Then.**

- **B″ passes.** Arm B's training goes to a `main` PR, and the PR states its history:
  - it failed the registered screen and B′;
  - it passed B″, whose probe, early-end, posture-window, split and runtime rules were set after both;
  - under those rules its four earlier seeds would also pass on 3042-3081, so the pass is largely a replication on new
    seeds and a fresh panel.

  The PR recaptures what 04770e4f moves (§5's landing-PR paragraph) and decides the walk's stand block. A certify run
  follows on seeds 58 and 62 for 11M on CPU runtimes. It watches the ankles' `action_ac_rms_per_actuator` (control:
  0.011 at 4-5M, 0.17-0.21 at 6M), T1's pad shares against the statue's, and the ankle split. The pad term is not in
  it. If arm C reads held, the record says the term held arm A's pads and is available; adding it to arm B's recipe
  would need its own screen.
- **B″ fails and arm C passes.** Arm C (arm A's recipe plus the term) goes to a `main` PR with the same history and
  caveats, then to the certify run on 58 and 62, watching `term_pad_load` too.
- **B″ fails on drift or lean.** This is the first time, in six arm B seeds, that mirror-KL alone has not held the
  pads.
  - If arm C read held: next is arm B plus the term on seeds 90 and 94, under arm C's rules, in its own commits.
  - If arm C did not: analysis before any arm.
- **Arm C fails on drift and reads not held.** The term does not hold arm A's pads at this weight, and it is withdrawn
  on this branch. The remaining levers are observing the smoothed shares (a policy-interface revision) and the
  separation of posture from feedback that §8 notes was never tested.
- **Arm C reads held but fails on something else.** The term's verdict stands as held; the other failure takes its
  own branch below.
- **Early ends only, in either cell.** The 1M weakness lasted past 2M on new seeds. No further screen of the 1.0 /
  0.05 leg term follows until the falls are explained:
  - trace every early end;
  - test whether the reset's lateral root velocity (T2) predicts them across the 120 panel seeds;
  - compare with the control checkpoints that stand on the same resets;
  - test any change aimed at recovery offline first, by the largest multiple of a seed's own reset noise it survives,
    as §5 measured for B s44.

  The next arm (seeds 90 and 94) then aims at the measured mechanism, for example a reset or push curriculum on
  lateral root velocity, under its own screen. Arm C's 1M counts against B′'s (2 and 3; 3 and 6 on 7042-7081) are
  read first, as a report: a term that raised them is implicated.
- **Training falls above the control's.** Analysis before any arm.
- **INCOMPLETE or NOT COUNTED.** As in B′. A report that does not bind is rolled again, and a NOT COUNTED seed is
  replaced by the next substitute.
- **Neither cell passes.** The verdicts stand as recorded, and no rule of arm C is relaxed and re-judged on these
  seeds. The next arm is chosen by the failure's kind, in its own commit, before it trains. `main` keeps the control
  recipe, whose statue-clone handoffs certify. Whether a trained handoff is wanted is the maintainer's decision (§6,
  Handoff choice).

## 7. Telemetry first

None of this changes training or a digest. Part 8, step 3 checks it bit for bit. Only the hardware record enters a
verdict, as a standing condition. The rest has no bar measured on trained policies, so it is reported.

What the raptor logged before step 1 (the line numbers here and in the table are of 40837eff):

- no pad share anywhere live. The rollout ledger skips feet without a sole (`rollout_ledger.py:136`), and the
  evaluation's floor-truth screen is shut off at seven places in `eval_diagnostics.py` (842, 888, 985, 1056, 1657,
  1749, 2234). None of the eight runs' `gate_progress.npz` (six arm seeds, two controls) has a pad, foot, load or
  `screen_v2` key;
- the ankle split only as a commanded value. The `leg_dc_*` keys are commanded targets for hip pitch, knee and ankle,
  with no hip roll (`eval_diagnostics.py:38, 1316`);
- no fall side;
- no hardware record per session.

| | What | Where | The gap, and the evidence | Arm C | Size (estimate) |
|---|---|---|---|---|---|
| T1 | Each pad's share of its foot's load from the touch sensors: pad / (pad + d3 + d4) | per training episode in `train_episodes.csv` (six columns; `TouchLayout.from_morphology` accepts a sole-less foot whose support geoms carry one touch sensor each); per evaluation in `gate_progress.npz` (median R and L, the lighter pad's median and least value, median abs R−L, on the episodes that stood), published as `_publish_leg_dc` is | Equals floor truth within 0.001 on six statue seeds and four ankle holds. At 1M, arm A's median abs R−L was already 0.077 and 0.125, against 0.033 for the statue and 0.001-0.018 for arm B | reported, beside the statue's on the seed's evaluation panel | 40-60 lines |
| T2 | Fall side and spawn per episode: root roll (mean and last), lateral CoM (mean and last), the spawn's lateral and fore-aft root velocity, the environment's episode index | both episode ledgers | B s43's ten tilt falls at 0.5-1M ended at pitch −0.5° and CoM +0.056 m, not forward, but of unknown side. The traced early ends began from resets drifting left at 0.031-0.034 m/s | reported; the early-end Then reads it | 30-50 lines |
| T3 | Achieved leg-joint offsets from home, L/R mean and L−R, for hip pitch, hip roll, knee and ankle, beside the commanded `leg_dc_*` | `gate_progress.npz` | In the traced arm A 2M episode the commanded ankle split was −3.01° and the achieved −0.99°. The traced falls began with both hip rolls negative | reported | 20-40 lines |
| T4 | Hardware per session: the device PPO ran on, the torch build, CUDA availability, GPU model, CPU model and count, torch threads; and wall time per evaluation | `stage_config.json` `run` block and every `resume_sessions` entry; `gate_progress.npz` | The `gpu` block appears only when CUDA is seen and is re-detected on every save, a resume included (`config.py` around 1415-1422). Resume entries record no hardware (746-782), and PPO's device is unrecorded. The recipe digest hashes only the algorithm's kwargs and the `warmup_` / `ramp_` / `warm_start_` curriculum keys (`config.py` 922, 959-991), so a `run` field enters none | judged: the runtime rule | 20-30 lines |
| T5 | A committed fall-trace tool, with per-step root roll and pitch, lateral CoM and velocity, each foot's load, each pad's share and the leg-joint errors | `environments/shared/scripts/episode_trace_report.py` (extended), offline | The five traced ends came from a scratchpad tool that is not committed (§8), and none of B′'s 14 early ends was traced | every early end traced after the verdict | 60-100 lines |
| T6 | One-sided probe rows: left-only and right-only ankle −0.03 on 3042 and 3043 | `policy_probe.py` `BANK_SPEC` (lines 77-88; a separate environment under the global RNG guard) | The bank moves both ankles together, so it could not see arm A's split (§5) | reported; informative on arm C, about symmetric under B″'s mirror critic. It must land before training, because a bank change drops earlier rows on resume | about 30 lines |
| T7 | `term_pad_load` | `gate_progress.npz`, from the term's `reward_pad_load` info key; `diagnostics.py` and `visualization.py` list the key (with the term). Built with step 2 (part 3) | the term's charge per evaluation | reported (arm C) | 1 line each |

**Built (part 8, step 1, 2026-12-10).** T1-T6 are in, report only, and the digests are unchanged. Step 3's identity
check passed: seed 43 trains bit for bit as before, from scratch and across resumes (part 8). c360d451 and b0a9ee1d
are review fixes to T1-T3. What each item added, and where it differs from its row:

- **T1** (6cfb1aee). `TouchLayout.from_morphology` takes a foot without a sole. The raptor's pad sensor is
  `r_foot_touch` / `l_foot_touch`, on the metatarsus that carries the MTP pad capsule.
  - `train_episodes.csv` gets eight raptor columns, not six: `<r|l>_touch_share_pad`, `_toe_d3`, `_toe_d4` and
    `_digits` (pad + digits = 1). `eval_episodes.csv` gets each model's touch-share columns per episode too, before
    T2's `live_` columns: these eight on the raptor, and the T. rex's ten, with `_toe_d2`.
  - `gate_progress.npz` gets, on both models, `touch_pad_share_r_median`, `_l_median`, `_lighter_median`,
    `_lighter_min`, `_abs_r_minus_l_median` and `_episodes`, over the `truncated` episodes. A foot's median takes the
    episodes measured on that foot (c360d451), and the other keys those measured on both. Unlike `leg_dc_*`, none
    goes to TensorBoard.
  - `progress.json`'s `training_rollouts` now has `touch_shares` for the raptor too: per foot, the mean of its `pad`,
    `toe_d3`, `toe_d4` and `digits` shares over the training episodes that ended in the last 262,144 steps, falls
    included.
  - On the zero-action statue (seeds 3042-3047), the evaluation's six touch shares were within 6.07e-5 of the stance
    report's floor-truth `support_geom_share`.
- **T2** (3e603380). `train_episodes.csv` ends, on every model, with `root_roll_mean_deg`, `root_roll_last_deg`,
  `com_lateral_mean_m`, `com_lateral_last_m`, `spawn_root_vel_fore_aft_mps`, `spawn_root_vel_lateral_mps` and
  `env_episode`, which restarts at 0 in every session.
  - `eval_episodes.csv` gets the six measures behind a `live_` prefix (`live_root_roll_mean_deg` and so on), so none
    takes a recorder-gated body column's name. It has no `env_episode`: `evaluation`, `episode` and `env` name the
    episode.
  - Each sub-env's first episode of every evaluation reads a NaN spawn, because `evaluate_policy` resets before any
    callback sees it.
- **T3** (b5c09c48). `gate_progress.npz` gets `leg_achieved_l_r_mean_<joint>_deg` and
  `leg_achieved_l_minus_r_<joint>_deg` for `hip_pitch`, `hip_roll`, `knee` and `ankle`, the offsets from the `home`
  keyframe. They go to neither TensorBoard nor the ledger.
  - The sagittal joints take `leg_dc_*`'s signs, and the hip roll is signed + abduction. The raptor's hip-roll axes
    both point forward, so both hip rolls 2° below home in MuJoCo's own sign read L−R −4.0° and a mean of 0.
  - The window leaves out each episode's terminal step, which `leg_dc_*` pools.
- **T4** (69fb70c7 and 79db695a; the wall time came with T3, b5c09c48).
  - `stage_config.json` gets `run.hardware` from the session that starts the record, and
    `run.resume_sessions[i].hardware` from each resume into it: `config.session_hardware()`'s `device`,
    `torch_version`, `torch_cuda_version`, `cuda_available`, `gpu_count`, `gpu_names`, `cpu_model`, `cpu_count`,
    `cpu_count_usable`, `torch_num_threads`, `python_version` and `platform`. It is written just before `learn()`. A
    record reads as a GPU session when `cuda_available` is true, `gpu_count` is above 0 or `device` starts `cuda`.
    One whose `cuda_available` is null and whose `device` does not start `cuda` is unverified, not CPU.
  - A same-stage resume into a fresh directory (the CLI's default) starts a new record with its own `run.hardware`.
    The earlier sessions' hardware stays in the stage directory that `run.load_path` names, so the judge must follow
    `run.load_path` back through every such resume. No judge reads the record yet (step 9).
  - `progress.json` gets `sessions_total` and `sessions` (the newest 20), each with `started_at`,
    `start_timesteps`, `latest_timesteps`, `wall_clock_s`, `steps_per_s` and `device`. A resume carries the history
    from the `progress.json` beside the evaluation record it seeds from, or, without one, from the first of its
    directory and the interrupted one that holds a `progress.json` (79db695a). A file from before the history adds
    one entry, with `start_timesteps` and `device` null.
  - `gate_progress.npz` gets `eval_seconds` and `wall_time_s`. They are wall-clock, so no two runs share them, and
    `wall_time_s` restarts with each session.
- **T5** (8f3b4590). The per-step CSV of `episode_trace_report.py` ends with `root_pitch_deg`, `root_roll_deg`,
  `com_fore_aft_m`, `com_lateral_m`, `com_lateral_vel_mps`, `<label>_load_bw`, `<label>_touch_share_pad` and
  `<joint>_error_deg`. `episode_trace.json` adds per episode `spawn_root_vel_fore_aft_mps`,
  `spawn_root_vel_lateral_mps`, `leg_error_onset_step` and `leg_error_onset_joint` (the first step a leg hinge is
  more than 6° from home, and the hinge with the largest error at that step). After `episodes`, the report adds
  `zero_action`, `body_weight_n`, `foot_labels`, `leg_error_joints` and `leg_error_onset_deg`.
  - `--zero-action` traces the statue. It takes no `--model`, `--vecnorm`, `--stochastic`, `--allow-unnormalized` or
    `--allow-legacy-plant`; `--hold` still applies.
  - `com_lateral_vel_mps` differences the CoM over one control step, because MuJoCo fills `subtree_linvel` only for
    a sensor that asks for it and none does. Step 0 is empty: the reset's reading lies a substep short of a control
    step before step 0's. `<joint>_error_deg` keeps MuJoCo's own sign, not T3's. The onset step is 0-based.
  - A test pins every existing column and field, so step 4 of part 8 is done with it. On the raptor statue the spawn
    reads 0.034 and 0.031 m/s to the left on 3063 and 3069, the traced values.
- **T6** (e2c99652 and a2652757). `BANK_SPEC` gains `ankle_left_minus_0.03` and `ankle_right_minus_0.03` on 3042
  and 3043, after the ten rows, kept at step 599. Each moves one member of every sagittal ankle pair and holds the
  other at 0.
  - `policy_probe.npz` gains `bank_ankle_side` (`both`, `left` or `right` per row). TensorBoard (`policy_probe/*`)
    and `progress.json`'s `policy` block gain `value_ankle_left_minus_minus_statue` and
    `value_ankle_right_minus_minus_statue`, after every other scalar: per seed, the critic's value at the one-sided
    row less its value at the statue at step 599, averaged over the seeds.
  - The one-sided rows go through the policy in a second batch, so the mirror-even rows' values and actions are,
    bit for bit, those of a bank without them.
  - On a resume, a file written before these rows keeps its rows when its bank is the new bank's mirror-even rows
    (a2652757); their `bank_value_*` and `bank_action_*` read NaN at the one-sided rows. Any other bank change still
    drops the earlier rows. So a run started before e2c99652 keeps its probe history, without one-sided values.

**T7** came with the term (part 8, step 2; part 3). The evaluation records `term_pad_load` in `gate_progress.npz`
while the weight is above 0. `diagnostics.npz` keeps a `reward_pad_load` series on every run, NaN where the env does
not emit it.

**Later, not in arm C's launch commits:**

- the floor-truth recorder and `screen_v2` for the raptor's evaluations. These reverse the maintainer's decision of
  2026-10-25 and add about 25% to each evaluation episode (zero action, sandbox CPU). Their duty and coverage counts
  would not have flagged arm A at 1M, whereas T1 would have;
- a step-limited stop for screens that leaves the learning rate on 11M and does not hand the stage to the gate. B s44
  ran to 5.4M, and B′ to 2.3-2.4M with `progress.json` still reading `training`;
- automatic per-step traces of early-ended in-training evaluation episodes;
- per-joint narrow and broad leg quality in `info`, if a broad component is built.

**Process, no code:**

- copy each stage directory whole, with the run's `provenance.json`;
- roll the 0.5M and 1.5M archives on 3042-3081 for the pad trend (reported).

## 8. Work order and effort

Efforts are estimates.

| Step | Work | Effort |
|---|---|---|
| 1 | Telemetry T1-T6 and their tests (`test_eval_diagnostics` telemetry rows, the rollout ledger's column tests, the probe bank's tests). Built (part 7) | 2-2.5 days |
| 2 | The pad-load term and its tests. Built (part 3) | 1.5-2 days |
| 3 | Identity and digests (below). Passed 2026-12-10 | 0.5 day; about 4 hours of four-core CPU, the resumes and the four-thread pair included |
| 4 | Commit the fall-trace tool (T5), with a test that its existing fields do not change. Built with step 1 (8f3b4590) | 0.5 day |
| 5 | Calibration in a sandbox: C1, C3 and C4, and the statue references (no archive) | 0.5-1 day; 1-2 hours of CPU |
| 6 | Calibration in the authorized session: C2 and C5, which load archives (part 10, item 15); then the sizing rule | about half a day |
| 7 | Arm C's `stance.toml`, `collapse_peak_floor_reference` from C1 and its pin at `test_velociraptor_mongoliensis_stance_gate_config.py:281` (3728.4 today); the recipe 752fd4bd confirmed; the task recorded | 0.5 day |
| 8 | The pilot (part 4) | a quarter of a day |
| 9 | The judge's arm C mode, its spec refactor and tests, and the regression on the six arm stage directories | 1.5-2 days |
| 10 | The doc: a §5 "Arm C" section (Why, Rules and what is post hoc, Launch, Judging, Then), and the corrections below | 0.5-1 day |
| 11 | Review: methods, every number against its source, the term and telemetry code | 0.5-1 day |
| 12 | Commits L_B″, L_C, then J | — |

Steps 1, 2 and 4 are built (parts 7 and 3). Step 3 passed (below), and passed again with step 2 in place. Step 5,
calibration in a sandbox, is next.

That is about 8-11 working days before launch. After it come two training batches of about 2.5-3.5 hours each, and
24 single-core rolls of 9-10 minutes each (about 4 hours, which can run in parallel), plus 3M rolls where needed.

**Step 3, identity and digests.** Train seed 43 at 62397966 and at L_B″, under arm B's config:

- for 8,192 steps with the evaluation frequency capped at the run length, as the notebook does for a short node and
  as PR #714's check did, so it evaluates once at its end;
- for 106,496 steps with the evaluation at 100k: thirteen PPO updates, and the probe rows across them.

Repeat the 8,192-step run under arm A's config, since arm C trains it. At 229-268 s per 106,496-step run in PR #714's
timing, this takes about 20 minutes. Each pair must give:

- the same policy and optimizer weights and normalisation statistics;
- the same `evaluations.npz`, every existing key of `gate_progress.npz` and `diagnostics.npz`, and the existing
  columns of `train_episodes.csv` and `eval_episodes.csv`;
- the same `policy_probe.npz` apart from `bank_build_seconds`, T6's four new rows and its new `bank_ankle_side` array;
- `digest_snapshot --check` printing the same lines as at 62397966, with task 04770e4f and recipes 08ac74b7 and
  752fd4bd.

If anything differs, the item that moved it leaves the launch commits.

**Result (2026-12-10): passed.** It ran at 79db695a, the last commit of step 1 that changes code; step 1's commits
after it changed only tests, docs and the harness beside this plan. Step 2 changes code, so its pairs were trained
again (With step 2, below). L_B″ does not exist yet, so the check is repeated there if L_B″ carries code beyond
step 2's. The harness is in this directory:

- `identity_train.py` trains seed 43 on a named checkout.
- `identity_compare.py` compares two runs.

Same-stage resumes were added in three kinds. In each, a first session trains with a periodic checkpoint every 8,192
steps, and a second process resumes from its last checkpoint for 8,192 more:

- **in place**, arm B, with an evaluation record;
- **into a fresh directory**, as the CLI's default resume does: arm A with an evaluation record, and arm B with none,
  its first session having never evaluated (79db695a's branch);
- **across the versions**: the new code resumes the old code's first arm A session into a fresh directory, so the probe
  file it continues was written before T6 (a2652757's branch). Its reference is the old code resuming the same
  session.

Each kind above ran twice, its first session training 8,192 steps and then 16,384. A checkpoint is written as its
rollout ends, before that rollout's update. So the one at 8,192 holds the initial weights and an empty optimizer state,
and the one at 16,384 one update and its Adam state (`_n_updates` 10, 13 state entries).

Two more resumed from an older checkpoint, as after an interrupt. Their first session trains 24,576 steps, evaluating
at 8,192, 16,384 and 24,576, with one periodic checkpoint, at 16,384. The second process resumes from it, so every
record holds rows after the resumed step that the resume must drop:

- arm A in place, as the notebook's RESUME cell resumes, on arm C's base recipe;
- arm B into a fresh directory, with an evaluation record.

Together they exercise T4's resume entry and session history, and T6's probe resume with the same bank and with a
bank from before T6.

How it ran:

- **Threads.** Every process ran on one torch and OpenMP thread, except one 8,192-step arm B pair at four. The thread
  count changes the weights: at four threads the same seed gives other weights, so both sides of a pair must run at the
  same count. At four, the new code gives the old code's four-thread weights.
- **Arm A's runs** trained from worktrees carrying 40379991's `stance.toml`.
- **Time.** On four cores:
  - the six fresh runs took 23-28 minutes at once;
  - the in-place resume pair from 8,192 took 33 minutes;
  - the fresh-directory resumes from 8,192 took 18 minutes for the four first sessions at once and 23 for the five
    second sessions;
  - the resumes from 16,384 took 19 minutes for the six first sessions and 18 for the seven second sessions;
  - the resumes from an older checkpoint took 20 minutes for the four first sessions and 17 for the four second
    sessions;
  - the four-thread run took 17 minutes alone, its old-code side having run earlier.

  In each session with more than one candidate, most of the time is the handoff choice at its end. A session with
  one candidate takes half a minute to two and a half: one that never evaluated, or a fresh directory whose one
  evaluation saved no new best model (arm A's from 16,384 and arm B's from an older checkpoint).

| Run | Algorithm, recipe | Policy | Optimizer | VecNormalize |
|---|---|---|---|---|
| 8,192 steps, arm B | `MirrorKLPPO`, 08ac74b7 | 8cdf0d05 | b0975feb | bc68c8b6 |
| 106,496 steps, arm B (13 updates) | `MirrorKLPPO`, 08ac74b7 | 46c2c571 | 278999e7 | f60a315c |
| 8,192 steps, arm A | `PPO`, 752fd4bd | 78a41b6f | d50b0c6d | 9269add2 |
| 16,384 steps, arm B | `MirrorKLPPO`, 08ac74b7 | 09daf759 | 34f39556 | 307c1cfb |
| 16,384 steps, arm A | `PPO`, 752fd4bd | ca55b93c | 6d4f43d3 | 228e5e0c |
| From 8,192, + 8,192: in place, and into a fresh directory without an evaluation record, arm B | `MirrorKLPPO`, 08ac74b7 | 6db7b630 | 2e2dd950 | 6d3db654 |
| From 8,192, + 8,192: into a fresh directory, arm A, on the new code and across the versions | `PPO`, 752fd4bd | 85919816 | 505f7ed2 | 233a166e |
| From 16,384, + 8,192: in place (three evaluations), and into a fresh directory without an evaluation record, arm B | `MirrorKLPPO`, 08ac74b7 | 77d45f78 | f042678f | 4b4f309e |
| From 16,384, + 8,192: into a fresh directory, arm A, on the new code and across the versions | `PPO`, 752fd4bd | ef9e2af0 | 173258f1 | a2c54877 |
| 24,576 steps, arm A | `PPO`, 752fd4bd | 9a248660 | fa5465d1 | b2347e66 |
| 24,576 steps, arm B | `MirrorKLPPO`, 08ac74b7 | e67657d6 | accf28a9 | 3512667d |
| From 16,384 of those, + 8,192, dropping the later rows: in place, arm A | `PPO`, 752fd4bd | bc6407cf | 45291d09 | 3aee4313 |
| From 16,384 of those, + 8,192, dropping the later rows: into a fresh directory, arm B | `MirrorKLPPO`, 08ac74b7 | bc7592d4 | c9548f95 | 58e24ab0 |
| 8,192 steps, arm B, at four threads | `MirrorKLPPO`, 08ac74b7 | b1c0c01f | 915515d6 | 4a6f3d3e |

Neither the evaluation, the periodic checkpoints nor the directory moves the weights:

- the 8,192-step first sessions gave the digests of their arm's 8,192-step run;
- arm B's 16,384-step first sessions gave the same digests whether they evaluated or not;
- arm B's in-place resume and its resume without an evaluation record end on the same digests, from 8,192 and from
  16,384, since their first sessions' checkpoints hold the same weight and optimizer bytes, and their VecNormalize
  files are the same bytes.

There were nineteen comparisons:

- the three fresh pairs and the four-thread pair;
- the three in-place resume pairs, each once, after both sessions;
- for each fresh-directory resume, its first sessions and its second sessions, the cross-version one against the old
  code's resume of the same session.

In each, every field the old code writes is identical apart from the wall-clock, address and provenance fields listed
below, and the new code only adds fields:

- **Weights and statistics.** The final digests match. So do each saved zip's policy, optimizer and
  `pytorch_variables` members, and the VecNormalize sidecars byte for byte.
- **Evaluation and diagnostics.** Every array of `evaluations.npz` and `diagnostics.npz` and every existing key of
  `gate_progress.npz` is identical bit for bit.
- **Ledgers.** Every existing column of each ledger is identical cell for cell, in place, with the new columns after.
- **Probe.** `policy_probe.npz`'s ten old rows are identical at every update, with the four new rows after them.
- **Handoff.** `handoff_choice.json`'s choice and scores are identical.
- **Records.** `progress.json`, and `stage_config.json` with task 04770e4f, are identical key for key apart from the
  fields below.

The differences that remain are ones a rerun of the same code shows, apart from the commit, which names each side's
checkout. `identity_compare.py` lists each with its reason, apart from the run names, which it replaces before
comparing:

- SB3's `start_time`;
- each episode's elapsed `t` in `ep_info_buffer` (its return and length are identical);
- memory addresses in the reprs SB3 keeps beside a pickled class;
- the zips' member write times. With the fields above, they change the zips' file hashes in `handoff_choice.json`
  and in a resume's `stage_config.json`. Each such hash was checked to be the sha256 of the file the field beside it
  names, in the run or in the run a fresh-directory resume resumed from;
- the clock fields of `progress.json`;
- `git_commit`, `duration_seconds` and `resumed_at` in `stage_config.json`, a resume's entry included;
- `bank_build_seconds`;
- the UTC time in the name of an in-place resume's `diagnostics.prior_<UTC>.npz` copy (the two copies are compared);
- the run directories' names, in `progress.json`'s `stage_dir` and in load paths, and in a fresh-directory resume's
  load path the name of the run it resumed from. The comparer replaces each side's names on that side only, so a
  resume from the other side's parent would differ.

The additions are part 7's. A fresh run gains 52 fields: 15 columns of `train_episodes.csv`, 14 of
`eval_episodes.csv`, 16 keys of `gate_progress.npz`, `bank_ankle_side`, five keys of `progress.json` and
`run.hardware`. Ten probe arrays also gain the four new rows, so `identity_compare.py` lists 62 additions. A session
that never evaluates writes no evaluation ledger or gate file, so it gains 22 fields (32 additions). An in-place
resume's entry adds its own `hardware` (63).

Other checks:

- **Resumes, on the new code.**
  - From a checkpoint at the first session's end, in place and into a fresh directory with an evaluation record, the
    resume kept every probe update. The ledgers, evaluation record, diagnostics and gate file continue from the first
    session, and it wrote a two-session `sessions` history. From 16,384 in place, the run holds three evaluations.
  - With no evaluation record, the session history still continues from the interrupted directory's `progress.json`
    (two sessions). The other records start again in the fresh directory, on both codes: the probe holds the resumed
    session's update alone, the evaluation record, diagnostics and gate file its evaluation, and the ledgers its rows.
    That is 62397966's behaviour, unchanged.
  - Arm A's fresh directory from 16,384 and arm B's from an older checkpoint saved no new best model: each one's
    evaluation did not beat the seeded best. So each handoff had one distinct candidate and chose without a selection
    panel, on both codes.
  - Across the versions, the old file's ten rows at each carried update are kept, NaN at the four new rows. Its
    session joins the history with a null `start_timesteps` and `device`; its `started_at` is that file's
    `session_started_at`.
  - From an older checkpoint, in place and into a fresh directory, the resume dropped every record's rows after
    16,384, as the old code does. The first session's evaluation, probe update and evaluation-ledger rows at 24,576,
    and its training-ledger rows past 16,384, gave way to the resumed session's. The session history keeps both
    sessions, the first ending at 24,576.
- **Digest snapshot.** It printed the same 753 lines, with no error, at 62397966 and at 2de686fa (task 04770e4f).
  Under arm A's `stance.toml` it printed the same 753 lines at 62397966 and at 79db695a. They differ from arm B's in
  two lines: arm A's critic-off recipe 637ec12d in place of 18fa72a2, and its stage-config view e9663f55 in place of
  c7bcd716. The snapshot prints the critic-off recipes; the critic-phase recipes 08ac74b7 and 752fd4bd are the runs'
  `stage_config.json` (the table).
- **Independent checks.**
  - A separate re-comparison, written without this harness, found no other difference in any of the nineteen. On
    the resumes, and on the four-thread pair, whose old-code side ran eight and a half hours earlier, it also flags
    what its rules for a fresh run do not cover. Each was checked by hand:
    - the checkpoint hashes are those of the checkpoint each side resumed from;
    - `resumed_at` and the commit differ, as listed above;
    - the two `diagnostics.prior_<UTC>.npz` copies are identical bit for bit;
    - the parent run's name in `run.load_path`, and the run names in the logs: the logs are identical once those
      names are replaced;
    - `steps_per_s` is 8,192 over the session's wall clock;
    - the `start_time` of an in-place run's earlier zips is its first session's;
    - the resume entry's `hardware` is the addition above;
    - the four-thread pair's `progress.json` timestamps are eight and a half hours apart.
  - A third checker recompared the five fresh-directory comparisons from 8,192 byte for byte and found the same. It
    recomputed their policy and optimizer digests from the saved zips, and their VecNormalize digests from the
    sidecars.
  - An audit of `compare_id.py`, this harness's predecessor, on the three fresh pairs found that its blind spots hid
    nothing.
  - Thirteen planted changes were each reported as real by `identity_compare.py`.
    - The first six were also caught by the independent comparer: a ledger cell given one more digit, a gate value
      and a probe value each moved by one ULP, a `progress.json` value, a policy weight and an episode return.
    - Seven test its stricter rules: -0.0 for 0.0 in an array, another NaN payload, an integer written as a float, a
      new column moved in front, a handoff hash of another zip of the run, a resume naming the other side's parent,
      and a zip's member order.

Not covered:

- TensorBoard, the post-training panels and the hyperparameter metrics, which these runs turn off;
- a GPU, and more than one thread beyond the one 8,192-step pair at four;
- other models, stages and algorithms. The new code also writes on the other models and on later stages, but only the
  raptor's stance trained, under PPO and `MirrorKLPPO`, with no load from a parent stage;
- on arm A, a resume without an evaluation record; on arm B, a resume across the versions; across the versions, a
  resume in place or without an evaluation record; and from an older checkpoint, any resume but arm A's in place and
  arm B's into a fresh directory with an evaluation record.

**With step 2 (2026-12-10).** Four of the pairs were trained again with the term off, against the 62397966 runs
above. They ran from worktrees at cf89d0d6 carrying 7771f5af's changes uncommitted: all of them but its new test file,
`test_pad_load.py`, which training does not import. So each run's `stage_config.json` records cf89d0d6. The pairs:

- arm B's 8,192 and 106,496 steps;
- arm A's 8,192;
- the cross-version resume into a fresh directory from 8,192 (arm A, the new code resuming the old code's first
  session).

Arm B's 8,192 was trained once more at 165bad68, the review fixes. Each comparison was identical apart from the fields
listed above, with the table's digests, and the parent session's files were unchanged after it. Each lists one
addition more than at 79db695a: `diagnostics.npz`'s `reward_pad_load`, a NaN series, as for every `REWARD_KEYS` key an
env does not emit. A fresh run therefore lists 63. On four cores the four ran at once in 25-28 minutes, and the rerun
at 165bad68 took 15.

**Tests that fail by design.** They are not read by training.

- At L_B″, the same tests as at arm B's refs today:
  - the raptor stance's none-stage rollout golden;
  - the six lines of `digest_snapshot --check`, and the two tests that read the snapshot;
  - three `test_walk_stand_block.py` tests.
- At L_C, the same tests with arm C's task in place of 04770e4f. The walk's stand-block weight check also finds
  `pad_load_weight` different, 0.0 against 1.2, since `_is_weight` treats `*_weight` names as stand weights. This was
  checked under arm A's stance with the weight at 1.2. None of the term's other five keys differs; arm A's
  `leg_home_pose` keys differ beside it. The check stops at its first difference in constructor order, so until
  `leg_home_pose_weight` matches it reports only that. If the walk's stand block takes the weight, its averages run on
  every step of the walk (part 3).

The landing PR decides whether the walk takes the stance's settings or lists the difference.

**Corrections the commits make to the doc:**

- **§2, and `stance.toml:105-107`.** The broad part restores the recall only partly: under §6's form it pulls back
  less than the raptor's own term from 5.5° to 18.9°, and it lowers the onset barrier to 0.76 of arm A's.
- **§6, Arm C.**
  - The pad-load term is a window-smoothed force share, not the Compsognathus coverage reading.
  - The base is arm A's recipe.
  - The broad component is held.
  - B″ runs beside arm C.
- **§6, Telemetry.**
  - The in-training screen is shut off at seven places in `eval_diagnostics.py`, not one.
  - "Would have flagged the pad lift live at 0.5-1M" holds at 1M for the control, whose 1M certificate fails the duty
    and coverage bars. 0.5M is unverified.
  - For arm A, duty and coverage held at 1M; only the continuous pad share separated it.
- **§8.** The ankle split has been logged live, as a commanded value, since the registered screen. What was missing
  was a rule that read it. The achieved angles were not logged until T3, which records them in `gate_progress.npz`
  (`leg_achieved_*`), report only.

## 9. Risks and what is post-hoc

**Post hoc, and named so in the commit:**

- B″ itself: a third screen of arm B's training;
- the probe made report-only, after it fired without a lean on A s43, B s44 and B′ s50;
- the early-end rule: 2M on two panels with one each, and 1M bounded only by the pad bar. Both were set after B′'s 1M
  counts (2 and 3 on 3042-3081; 3 and 6 on 7042-7081);
- the 1M-2M posture windows and the 1.0° ankle-split bar, set after arms A and B;
- the CPU rule, set after B′'s T4 seeds fell more, a difference confounded with their training seeds;
- the term's constants, calibrated partly on arm A's drifted archives, the failure arm C is judged against;
- leaving out the broad component, after measuring that §6's form lowers the barrier (not after any arm C result).

**Not post hoc:**

- the registered hip, worse-ankle, CoM and fall-share bars;
- the pad (0.15, 36 of 40), duty and coverage bars;
- the seeds of 3082-3121;
- training seeds 66-89.

**What these rules would have said** on 3042-3081:

- arm B's four earlier seeds pass;
- both arm A seeds fail: the 2M pad bar, the split from 1.1-1.3M, and the worse ankle down to −1.89 and −1.57°;
- both controls fail.

If B″ behaves like arm B's four seeds, it passes with a probability of about 0.7-0.8 (estimate), so it is mostly a
replication, and the `main` PR must say so.

**Risks.**

- **Two seeds per cell.** The mechanism verdict compares two seeds with arm A's two, and its false-held rate is about
  0.06-0.1 (estimate).
- **Pad stamping.** Rhythmic heel pulses cut the term's price of a lean 5-14 times on open-loop holds, and the control
  learned a load-bearing 3-4 Hz oscillation. Under σ 0.08 the 2 Hz stamp costs 185 against the statue's 68. The duty
  bar (0.5) is the backstop.
- **Heel-ward loading.** Under noise the term can pay for it. U and the heel-ward cap answer it, measured on open-loop
  holds only.
- **The noise charge.** The term charges the noisy statue 68-104 per episode at w = 1 (about 80-125 at 1.2), which may
  drive the action std down faster.
- **A reward on an unobserved state.** The reward depends on smoothed shares the observation does not carry, though
  the six touch channels are observed, and the critic's explained variance was already 0.69-0.87. The reset of the
  averages to nominal is a short transient after each reset, a weak clock of the kind the stance config avoids.
- **Thin calibration.** It rests on 8-16 seeds, one noise stream and open-loop holds. The statue's lighter pad reaches
  0.263-0.268 on the three panels, close to L 0.25. Arm A's own noise trade is unmeasured until C2.
- **Arm C may fail on early ends whatever the term does.** A s43 still fell on 3069 at 2M. The mechanism verdict is
  read separately for that reason.
- **3082-3121 may hold resets as hard as 3063 and 3069.** A fail there is a result, not an artifact.
- **The 1M weakness passes unexplained.** A certify handoff taken early could carry it; the gate's limits (one early
  end per heading, 0.95 at the horizon) bound what certifies.
- **Later drift.** Drift after 2M is untested beyond B s44's 5.4M, and the certify run's live readouts are the only
  watch to 11M.
- **The split readout reads the commanded value,** which in one traced arm A episode was three times the achieved one.
- **T1's touch share** is verified only on the statue and on static holds, not under a noisy policy or in falls.
- **The in-training evaluation panel differs per seed** (seed + 1000). For the control at 1M it disagreed with the
  judged panel (7 early ends against 1), so its counts are only reported.
- **The telemetry touches the training and evaluation paths.** Step 3 exists to catch a change.
- **Operator error.** A manual stop is open to it: B s44 ran to 5.4M.
- **The walk's stand block** diverges further from the stance at landing.

## 10. Decisions

The maintainer settled all fifteen on 2026-12-10. Each item states the choice made; where alternatives are
named, they were declined.

1. **The base-B cell.** Run B″ (arm B unchanged, seeds 74 and 78) beside arm C. The alternatives are C-B (arm B plus
   the term, which a pass cannot show was needed) and arm C alone.
2. **Arm C's base.** Arm A's recipe, where the drift appeared. Arm B's recipe would make the term's effect untestable.
3. **The broad component.** Leave it out. If it is kept, use form (c) (1.5, 1/3, 4.0) in arm C, not §6's (a), and
   re-derive the statue reference, its pin and the start budget.
4. **The pad term's band.** L 0.25, U 0.45, τ 0.5 s, w from the sizing rule (1.20 expected). The alternative is L
   0.20 with w about 1.5: less noise charge and a negligible heel-ward pull, but no price on the drift until the pad
   is under 0.20.
5. **The probe.** Report only. The alternatives are to fail at 0.02, as B′ did, or at 0.05, which would be calibrated
   on the series it judges.
6. **The 1M early ends.** Count them against the 1M pad bar on 3042-3081, a cap of four. The alternatives are
   report-only, under which any number passes, or B′'s one.
7. **The fresh panel.** Judge 3082-3121 at 2M. The statue clears every bar there.
8. **The runtime.** CPU for every session, checked per session.
9. **The stop.** By hand at 3M, with the verdict reading to 2M. The alternative is 2M, as registered.
10. **If both cells pass.** B″ goes to `main`.
11. **T6, the one-sided probe rows.** Add them to the launch commits, reported only.
12. **The floor-truth recorder and `screen_v2` for the raptor.** Later: they reverse the 2026-10-25 decision.
13. **A step-limited stop.** Later.
14. **The walk's stand block.** List the difference for now, and decide in the landing PR.
15. **Calibration C2 and C5.** They load trained archives outside the roll procedure, so they need the maintainer's
    leave. On 2026-12-10 the maintainer authorized a cloud session to load, for C2 and C5 only, the A s43 and s44 2M
    archives, the control s42 1M and 3M and s46 1M archives, and the B′ s50 and s54 2M archives. Each archive goes
    into its own new directory, and the scripts that load it run with `python -I` from outside it. The alternatives,
    the maintainer's machine or skipping both (so the 193 floor alone would set w), were declined.
