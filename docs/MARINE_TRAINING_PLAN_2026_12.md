# Marine training in the SB3 notebook — plan

**Date**: 2026-12-07; decisions 43–56 added 2026-12-08. **Status**: adopted, implementation in progress. **Baselined
on**: `main` @ 7074709. **Decisions**: D-D81 (this plan) and D-D82 (the behaviour rename, §3), in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2; §2 lists the maintainer's answers they record.
**Companions**: `docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md` (the marine physics review; its item ids S1–S11,
K1–K8 and PR-7 are used below), the marine section of `docs/KNOWN_ISSUES.md`, and `website/docs/aquatic-models.md`.
Statements about current code cite `file:line` at the baseline; read them as anchors, not contracts. Measurements were
made with scratch scripts on 2026-12-06 to 2026-12-08 and are re-measured by the PRs that depend on them; the code,
controllers and results of the hold measurement (§4.7) are kept in
[investigations/swimmer_hold_2026_12/](investigations/swimmer_hold_2026_12/README.md).

*Note 2026-12-10 (decision D-D82):* the behaviours took their role names (R2, §3.1). The recipe labels `stance` and
`walk` are `hold` and `locomote` (`recover` is unchanged); the stage ids `stance`, `locomotion` and `recovery` are
`hold`, `locomote` and `recover`, with their config files, run folders (`01_hold`, `02_recover`, `03_locomote`, or
`02_locomote` with no recover stage) and `ancestors/<id>/` records; and the gate kinds `stance_quality/v1`, `/v2`,
`stance_quality_heading/v1` and `recovery_quality/v1` are `hold_quality/v1`, `/v2`, `hold_quality_heading/v1` and
`recover_quality/v1`. The `command_tracking/v1` profiles `walk` and `follow` keep their names. Where this plan names
the old ones, as today's names or as a plan for R2, it records the names of its date; the old names are refused naming
the new ones, and results saved under them do not resolve. D-D82's amendment of this date records what R2 renamed and
measured; links in dated records to renamed files resolve at `d847cc7`, the tree R2 was applied to, not at
`7074709`, and there are seven of them, not five ([README.md](README.md#conventions)). §4.1's and §6's instructions
still to be carried out use the new names.

*Note 2026-12-10 (decision D-D82, its third change):* the hold reports and their keys took the hold name. The report
schema ids are `mesozoic.hold-gate-report/v7` (`hold_quality/v1` and every probe) and `/v6` (`hold_quality/v2`),
`mesozoic.hold-heading-report/v3` and `mesozoic.hold-heading-probe/v2`; the files `hold_gate_report.*`,
`hold_panel_selected.csv`, `hold_heading_report.*`, `hold_heading_panel_selected.csv`, `hold_gate_probe_*` and
`hold_heading_probe.*`; the `[curriculum]` keys `min_clean_hold_lcb`, `hold_report_episodes` and `hold_probe_*`, values
unchanged. Where this record names the old ones it records the names of its date; the old names are refused naming the
new ones. D-D82's amendment of this date records what R3 renamed and measured, and cites
`curriculum/gate_schema.py:581-587` at `103322e` for §3.1's `:494-498`.

*Physics update, 2026-12-12.* The standalone swimmer and steering pilot now use the added-mass
solver, revised fin coefficients, scaled servos and fixed net weight in §5. The
[recheck](investigations/swimmer_hydrodynamics_2026_12/README.md) repeats the hold and cruise
measurements with the operating model at both timesteps. The original measurements below describe the baseline.

**Training update, 2026-12-12.** Both species now train as free swimmers. This supersedes the fixed-base
`reach` proposal for *Keuppia* in §7 and the order of experimental training in §8. The dry arm trial
remains a scripted reference. The [SB3 notebook](../notebooks/sb3_training.ipynb) offers `hold`,
`locomote`, `follow_direction` and `recover` for both animals. The same
[swimming tasks](../examples/shared/SWIMMING.md) run from `examples.shared.train_marine`, which now
accepts `--output` for checkpoints and reports. These runs are experimental. The manifest, plant
contracts and certification gates remain separate work. The following sections preserve the original
decisions and proposed sequence.

**Notebook update, 2026-12-13.** Both swimmers use the `anatomical` embodiment.
Choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` in the
[shared training workflow](SB3_TRAINING.md) and select **Run all** for training and reports.

**Body update, 2026-12-23.** *Nanaimoteuthis* has a new body, with the proportions of living finned octopuses
(decision D-D88, [review](reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md)). Every measurement of the animal below
belongs to the earlier body, that of commit `5394b859`. The rules of decisions 44 and 51 (the weight) and 54 (the top
speed) stay and give new values. The net weight of 0.05% is 15.5 N on 3,162 kg. Full amplitude swims at 0.343 m/s, and
the command range is 0.16–0.32 m/s. The servo gains are 30,400/1,285 for the flap and 5,080/239 for the feather, with
force limits of 2,040 and 1,640 N·m. The archived hold controller holds 13 of 14 starts at 4 ms and all 14 at 1 ms on
the new body. No controller has held 0.32 m/s on most starts, and no policy has trained on this body.

## 1. The question and the answer

The marine examples (`examples/nanaimoteuthis_haggarti`, the fin-swimming coleoid, and `examples/keuppia_levante`,
the tendon-driven octopus arm) train today only through their command-line tasks
(`python -m examples.shared.train_marine`). The question was whether the SB3 notebook should train them, whether the
behaviours should be standardised across land and sea, and whether a second training notebook is needed.

- **One notebook.** `notebooks/sb3_training.ipynb` trains every model. No marine notebook: the repository already
  retired a second training notebook that drifted (`jax_training.ipynb`, D-D17), a new one would copy the storage,
  provenance and publishing cells and work around the Colab sparse-checkout cone that
  `environments/shared/tests/test_sb3_notebook_pins.py` pins, and the multi-body projects surveyed (Isaac Lab,
  MuJoCo Playground, dm_control, flybody, MarineGym) run one pipeline with per-body configuration.
- **Standardise the contracts, and (D-D82) the names.** Every body's behaviours fit four roles, and after D-D82 the
  roles are the behaviour names users pick (§3).
- **The swimmer holds, slightly heavier than water.** Marine animals do hold posture and station (hovering, trim,
  station-keeping; the tripodfish stands on its fin rays). In this simulator every swimmer body is gravity-compensated
  with no righting moment, mass randomisation is cancelled body by body (a 0.9× and 1.1× mass scale moved the mantle's
  centre of mass 1.78e-13 m and 6.18e-15 m in 10 s), and the water has no current, so an exactly neutral swimmer nearly
  holds by doing nothing (under a complete added-mass model it tilts past 15° on only 2 of 8 starts in 120 s, §4.7) and
  a hold policy would have almost nothing to learn. Made 0.05% heavier than water (decision 44), it sinks out of a ±0.5
  m depth band in about 21 s unless it works its fins, so it gets a `hold` stage before `locomote`, as on land (decision
  45). 0.05% is half the model's limit, not a density: once added mass is complete, its fins hold only about 0.1%, a
  fifth of the 0.5% that an estimate from cirrates' gelatinous tissue and observed drifting suggests; no cirrate's
  density has been measured (§4.7).
- **Timing: staged.** Prepare the notebook and fix the swimmer's physics now, register the swimmer for uncertified
  screens, and certify nothing until added mass (S1) is implemented: a reused ancestor must match the current plant
  exactly, with no legacy allowance (`environments/shared/ancestors.py:107-108`), so a certificate minted before a
  physics fix is lost to it.

## 2. Decisions (the maintainer, 2026-12-07 and 2026-12-08)

Answers to questions put in chat after the research. Where the answer differs from the research's recommendation the
last column says so. D-D81 records 1, 3–8, 12, 14–16, 19, 20, 22, 37, 38, 40, 41 and 43–56, and the roles of 2; D-D82
records 2, 9–11, 13, 17, 18, 20, 21, 23–36, 39 and 42 (20 is in both). Decisions 40–42 were asked after an independent
check of this plan, and 43–56 around a measurement of holding under a complete added-mass model (§4.7). Answer 1 adopted
the research's design for what no question covered (§4–§5).

| # | Question | Decision | |
|---|---|---|---|
| 1 | When to start | Staged, start now (§1, §8) | |
| 2 | Behaviour vocabulary | The role names become the behaviour names (§3) | not the recommendation (internal roles, names unchanged) |
| 3 | The "every model" rules | Scoped to every legged model (§6) | |
| 4 | *Keuppia* | To be promoted into the notebook, after the swimmer (§7) | not the recommendation (stay in `examples/`) |
| 5 | Righting moment (S11) | A sourced value is sought first; the swimmer-physics PR waits on it (§5) | |
| 6 | Added mass (S1/S4) | Implemented before any certification (§5) | |
| 7 | Swim grading | A `swim` profile of `command_tracking/v1` (§4.4) | |
| 8 | Swim action | Four values, one signed amplitude per fin actuator (§4.2); first answered six, changed once the per-actuator assumptions of §4.2 were shown | |
| 9 | Rename depth | Labels and stage ids, with config files, run folders and gate kinds (§3) | |
| 10 | The swimmer's behaviour | `locomote`, as on land; its zero-command episodes reported as "hover". Amended by 45: `hold` and `locomote` | |
| 11 | Old names | Refused with a message naming the new one; no aliases (D-D33, D-D38) | |
| 12 | `train_marine.py --output-dir` | Not added | |
| 13 | Results under old stage ids | Accepted to stop resolving (D-D33's precedent) | |
| 14 | *Keuppia*'s embodiment | `anatomical`: the welded base is a mount | |
| 15 | *Keuppia*'s timing | After the swimmer | |
| 16 | *Keuppia*'s goal command | Both designs measured before choosing (§7) | |
| 17 | When the rename lands | First, right after the decision rows | |
| 18 | Gate profiles | `walk` keeps its name (and so does `follow`, from the rename survey); `swim` is added (a profile names how a body is graded) | |
| 19 | Righting moment if nothing is sourced | The swimmer stays neutrally stable | |
| 20 | How the PRs land | The maintainer reviews and merges the decision rows and the rename PRs R1–R3; the rest merge on green CI | |
| 21 | Legacy numbers | Kept: 1 names `hold` and 2 `locomote`; the loader's "must not rewrite history" message is reworded; the `stage1_` and `stage2_` checkpoint prefixes are unchanged | |
| 22 | The swimmer's stage id | `locomote` with legacy number 2 if the notebook and the command-line curriculum work with a lone stage 2; otherwise id `swim`, label `locomote`. Moot after 45: with `hold` at legacy 1 the id is `locomote` (legacy 2), and PR 4 does not check a lone stage 2 | |
| 23 | `recovery_quality/v1` | Renamed `recover_quality/v1` | |
| 24 | Other names | All renamed: display names (`[stage] name`, the "Walk: …" descriptions, the catalog's labels and definitions), report schema ids and artifact file names, `[curriculum]` keys, and module, class and function names | beyond the recommendation (display names only) |
| 25 | Code identifiers inside fingerprinted code | Renamed everywhere; each plant whose fingerprint moves gets a new revision, and its checkpoints stop loading | not the recommendation (skip fingerprinted code) |
| 26 | Splitting the rename | Four PRs in order: R1 refusals, R2 names and ids, R3 report schemas and config keys, R4 code identifiers | |
| 27 | Old reports and frozen records | Refused, naming the new id; no reader for both ids | |
| 28 | Runs in flight | Sessions are running: R2 merges only once the maintainer says they have finished, and `NEXT_STEPS.md` says to start a new run after the rename | |
| 29 | The two Compsognathus recovery calibrations | Restamped with a recorded reason, not re-measured (D-C2's precedent) | |
| 30 | The `stand` and `hunt` pointers | One hop to today's name, with the history in the message | |
| 31 | Old run folders | The lookup says why a folder named with an old id does not resolve | |
| 32 | Links in dated records to renamed files (four were counted; a check found five, §3.1) | Left as written; with R2, `docs/README.md` gains a convention that links in dated records to files renamed by D-D82 resolve at commit `7074709` | |
| 33 | Active plan documents | A dated note naming D-D82 at the top; only instructions still to be carried out are rewritten | |
| 34 | `results/velociraptor_mongoliensis/anatomical/ppo/stance.gif` | Renamed `hold.gif` | not the recommendation (keep) |
| 35 | Versions of renamed report schemas | The numbering continues (`stance-gate-report/v5` → `hold-gate-report/v6`) | |
| 36 | "heading hold" in the notebook's walk help | Reworded "keeping its heading" | |
| 37 | The righting-moment search | None found: neutral stability (decision 19). The swimmer-physics PR's KNOWN_ISSUES entry cites *Nautilus* as the only measured case and says it does not transfer (§5) | |
| 38 | Pinning neutral stability | A test: a held 10° roll gives at most 1e-9 N·m about the root; restated about the centre of mass by 55 | |
| 39 | Decision records | D-D81 and D-D82 now; each rename PR appends a dated amendment to D-D82, and D-D38 and D-D59 get one for their pointers | |
| 40 | *Keuppia*'s embodiment, asked again once the check found its README titled "tabletop robot", review K6's "a robot design, not tissue" and D-D33 keeping `anatomical` for the non-robot model | `anatomical` kept; the promotion rewords the README and records why (§7) | not the recommendation (`robot`) |
| 41 | Whether the swimmer-physics PR waits for the rename | It lands any time after PR 0; the other PRs follow the rename (decision 17) | |
| 42 | "heading hold" in the eight stage descriptions | Reworded "keeping its heading" too, as in the notebook (decision 36) | |
| 43 | Whether the swimmer can hold while heavier than water | Measured first, under a complete added-mass model (§4.7) | |
| 44 | The swimmer's weight in water | 0.05% heavier (`gravcomp` 0.9995 on every body, 13.9 N): the model's limit with a margin of two in lift, recorded as that, not as a density (§4.7) | |
| 45 | A hold stage for the swimmer | `hold` (legacy number 1) before `locomote` (legacy 2), which warm-starts from it; decision 22's lone stage 2 no longer arises (amends 10) | |
| 46 | The swim action once added mass is complete | Decision 8's four values, free every 0.1 s; its premise that the stroke shape is fixed is dropped, because reshaping the stroke is what holds (§4.2) | |
| 47 | The swimmer's horizontal position | A horizontal offset from spawn (two values, heading frame) joins `finned-swimmer-heading-free/v1` (§4.3) | |
| 48 | What counts as holding | No command; for 120 s, depth within ±0.5 m of spawn, tilt at most 15°, drift at most 5 m (§4.7) | |
| 49 | The hold gate | A new kind, `hold_trim/v1`, for which the statue is the floor (§4.7) | |
| 50 | Physics timestep | Train at 4 ms; a policy certifies only if its gate also passes re-run at 1 ms (§4.7) | |
| 51 | Fixed or randomised weight | Fixed at 0.05% in training and gates; randomising it can come later | |
| 52 | When the weight is set | In the added-mass PR (PR 6), with the scaled servo gains; `hold` is gated `none/v1` until then; PR 6 re-measures the limits of §4.7 before either stage certifies, and so does any later change to the servo gains or force limit (§5) | |
| 53 | `locomote`'s zero-command episodes | Graded by hold's depth band and tilt, with the statue as the floor; the swim bars are calibrated on the scripted controller (§4.4) | |
| 54 | The top swim speed | 0.27 m/s, provisional; PR 6 re-measures the speed range, slow speeds and turns included, and the bars (§4.1) | |
| 55 | Decision 38's test | Restated about the centre of mass, where it holds at any weight (§5) | |
| 56 | Hold's terminations | The swimmer's ±2 m and 60° (§4.5), looser than the gate, as on land | |

## 3. Behaviour roles and names

| Role and name | Contract | Land models | Swimmer | *Keuppia* |
|---|---|---|---|---|
| `hold` | No command: keep the home posture or station for the whole episode | today's `stance` (stance gates on six models, `reward_and_length/v1` on *Brachiosaurus* and *Dibothrosuchus*) | `hold`, `hold_trim/v1`, 0.05% heavier than water (§4.7) | later, if at all: a raised-arm hold needs a 2–3-wide tension action (§7) |
| `recover` | Return to holding or tracking after a calibrated disturbance | today's `recover`/`recovery` (three models) | later, after S1: a disturbance sized by fin authority while cruising, or a sustained current (review item PR-7) | later: its task already has the knock |
| `locomote` | Track a body-relative speed and heading command, including whole-episode zero commands, with a body-quality check | today's `walk`/`locomotion` (`command_tracking/v1`, `walk` profile, gait check) | `locomote`, `command_tracking/v1`, `swim` profile, trim check | none: not a locomotor (one arm moved the freed body at most 0.15 mm in 10 s) |
| `reach` | Move an end-effector to a commanded goal and hold it | — | — | `reach` (§7) |

### 3.1 The rename (D-D82)

The land names become the role names all the way down: recipe labels (`stance` → `hold`, `walk` → `locomote`; `recover`
is unchanged), stage ids (`stance` → `hold`, `locomotion` → `locomote`, `recovery` → `recover`), their config files,
every `warm_start_from`, `extends` and behaviour-recipe `parent`, the species manifest's deliverables, run folders
(`01_hold`, `02_recover`, `03_locomote`, or `02_locomote` where there is no recover stage), `ancestors/<id>/` records
and the recover stage's checkpoint prefix (the hold and locomote checkpoints keep `stage1_` and `stage2_`), the gate
kinds (`stance_quality/v1`, `/v2`, `stance_quality_heading/v1` and `recovery_quality/v1` → `hold_quality/v1`, `/v2`,
`hold_quality_heading/v1` and `recover_quality/v1`), the display names ("heading hold" in the eight "Walk: …"
descriptions reads "keeping its heading", decision 42), the report schema ids (their version numbers continue:
`mesozoic.stance-gate-report/v5` → `mesozoic.hold-gate-report/v6`) and artifact file names, the `[curriculum]` keys, and
module, class and function names. Legacy numbers stay with the stages: 1 is `hold` and 2 is `locomote`
(`LEGACY_STAGE_IDS`, `environments/shared/stage_manifest.py:102`), and the loader's "a legacy claim must not rewrite
history" is reworded for this rename.

Old names are refused with a message naming the new one, never aliased (D-D33's rule): the old labels, stage ids,
gate kinds, keys and schema ids; frozen records and saved reports that declare them; and the retired `stand` and
`hunt`, whose messages give the history in one hop ("'stand' was renamed to 'stance' (decision D-D38) and 'stance'
to 'hold' (decision D-D82); use 'hold'"). Results saved under the old names stop resolving (D-D33's precedent).

Not renamed: "stance" in the gait sense (stance phase, foot, width; `stance_width_*`) and the posture sense, "recovery"
as the measured event (`min_recovery_success_lcb`, `recovery_*_steps`), the gate *profiles* `walk` and `follow` (a
profile says how a body is graded, not what the behaviour is), and every dated record (the decision rows, CHANGELOG,
`docs/investigations/`, `docs/reviews/`, the dated plans, the dated Compsognathus records in
`environments/compsognathus_longipes/`, `website/blog/` and `configs/plant_versions.toml`'s notes). Five relative links
in dated records point to files R2 renames: four under `docs/`
(`docs/investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md:153` and `:1807`,
`docs/investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md:400`,
`docs/reviews/DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md:51`) and
`environments/compsognathus_longipes/TRAINING_RECIPE_REVIEW.md:157`. They stay as written and resolve at commit
`7074709`, which R2 adds to `docs/README.md`'s conventions (decision 32).

**Measured on a renamed scratch copy of `7074709`** (labels, ids, configs and the `stance_quality*` kinds; the
`recovery_quality` kind, display names, schemas, keys and code identifiers were not applied): no plant digest moves
(physics, policy interface, visual and source closure, 0 of 8 each); the 16 hold and locomote task digests are unchanged
because their fingerprint hashes the stage's reference, its legacy number where it has one (`task_fingerprint.py:333`,
`:726`; `stage_manifest.py:190-198`); the 3 recover task digests move, so both Compsognathus recovery calibrations are
restamped; the gate digest of the 6 stages declaring a `stance_quality*` kind moves; every behaviour recipe digest moves
(88) and no behaviour task digest does. A separate slice of the survey measured that renaming `recovery_quality/v1`
moves 3 more gate digests and moves the recover stage-config views and both calibration files again; it also rewrites
both calibrations' `capability_spec.gate_kind` (`recovery_calibration.py:135` accepts only the current literal), which
is recorded with the restamp's reason. R3's `[curriculum]` key renames move the gate digest of every stage that declares
a renamed threshold key, because thresholds are part of it (`curriculum/gate_schema.py:494-498`); R3 measures them. Code
identifiers are different: the plant fingerprint hashes the source of `_get_obs`, `_scale_action`, `_cache_ids`,
`reset`, the heading-free observation functions and the foot-contact observation token by token
(`plant_contract/policy_layer.py:422-441`, `plant_contract/digests.py:138-148`), so renaming a behaviour-sense name used
there gives that plant a new revision and strands its checkpoints (decision 25); which plants is measured in R4. A
gait-sense name such as the T. rex's `_stance_width_target` in `_cache_ids` is never renamed.

**Four PRs, in order** (decision 26): R1 adds the refusal machinery (a table of retired stage ids, renamed gate kinds
and keys, one-hop pointers, the old-folder explanation), tested on synthetic entries, with no committed name moving and
no name in use refused; each later PR enters the old names it retires; R2 renames labels, stage ids, configs, folders,
gate kinds and display names, restamps the calibrations and regenerates the digest snapshot and catalog; R3 renames
report schemas and `[curriculum]` keys, with the artifact file names (grouped with the schema ids, decision 24); R4
renames code identifiers and re-versions any plant whose fingerprint moves. The maintainer reviews R1–R3; R4 merges on
green. R2 merges only once the maintainer says the training sessions running on 2026-12-07 have finished (decision 28).

## 4. The swimmer: *Nanaimoteuthis haggarti* / anatomical, two stages, `hold` and `locomote`

Its stages are `hold` with legacy number 1 and `locomote` with legacy number 2, the numbers the loader requires of those
reserved ids (`stage_manifest.py:527-536`); `locomote` warm-starts from `hold`, as on land (decision 45). With a stage 1
in the ladder, decision 22's lone stage 2, and its fallback id `swim`, no longer arise. `hold` is specified in §4.7;
§4.1–§4.6 describe `locomote` and what the two stages share.

### 4.1 Command

The locomote stage's command distribution, re-measured for this body (and measured again after S1):
`heading_and_speed` mode, cruise 0.27 m/s, `speed_range = [0.135, 0.27]`, about 15% zero-command ("hover")
episodes, initial heading offset ±0.10 rad, no turns, maximum commanded yaw rate 0.03 rad/s, a 2.0 s tracking
window (one stroke), 40 s episodes and 0.1 s decisions (25 physics steps). The command stays planar: the command
segment is the same on every observation schema (`environments/shared/plant_contract/policy_layer.py:223-233`), so
adding depth would re-version every land model. Depth is held through the trim check and a depth observation.

The cruise speed is provisional (decision 54): under a complete added-mass model the published stroke reaches 0.233 m/s
and full amplitude 0.289 m/s, so 0.27 m/s uses 93% of the top speed; PR 6 re-measures the range, slow speeds and turns
included. `hold`'s command is zero throughout. Measured capability (scripted strokes, today's physics, no added mass):
forward speed 0.13–0.27 m/s at stroke amplitude 0.5–1.0, a ceiling near 0.33 m/s and about −0.28 m/s in reverse; heading
1.8°/s by differential feathering and 5.47°/s (0.095 rad/s) nearly in place by counter-stroking; no sideways authority;
roll, depth and pitch controllable only while stroking; speed changes take 5.8–10 s to reach 90%.

### 4.2 Action: `fin-stroke-generator/v1`

Four values in [−1, 1], one per fin actuator. Each scales its actuator's term of the published 2 s stroke
(`examples/nanaimoteuthis_haggarti/strokes.py`: flap 0.76 sin, feather −0.67 cos) by 1.25 × a. Zero is neutral fins: on
today's neutral model an exact hover from rest (from a cruise the body coasts, falling to 10% of cruise speed in about
20 s), and once the 0.05% weight lands (PR 6) a slow sink, nose down, out of the ±0.5 m band in 21–23 s (§4.7); the sign
of flap times the sign of feather sets the thrust direction. The amplitudes are free every 0.1 s (decision 46). Decision
8 took the stroke shape to be fixed, because free phase changes are artifacts of the missing added-mass term: the 315°
phase stroke falls from 0.325 to 0.121 m/s once the fins' added-mass coefficients, which MuJoCo applies only through
velocity terms, are zeroed (measured in the research; review S3 and S9 describe the same exploitation), while amplitude
scaling and counter-stroking hold up. The shape is not fixed: with the stroke phase in the observation, four free
amplitudes reshape the stroke, and under a complete added-mass model that reshaping is what holds (§4.7). The
controllers that hold flip an amplitude's sign on about half of their decisions; with the amplitudes latched for each 2
s stroke, nothing held robustly. One value per actuator keeps the mirror symmetry
(`environments/shared/symmetry.py:1125` requires it), the episode trace
(`environments/shared/reporting/episode_trace.py:272`) and the action labels
(`environments/shared/reporting/training_history.py:1628`) working unchanged. A variant adding a feather bias per fin
(six values), driven by the same scripted controller, gave mixed results over 40 s (worst depth change 0.084 m against
0.102 m, worst tilt 2.6° against 2.4°); it can come later as a new action version if trained policies need trim. An
eight-value variant (a flap and a feather bias per fin) gave no measured gain under a complete added-mass model (§4.7).
The generator lives in the swimmer's action-mapping method, which the plant contract fingerprints.

### 4.3 Observation: `finned-swimmer-heading-free/v1`, root `mantle`

Joint positions and velocities; the mantle's projected gravity, angular velocity, and heading-frame linear velocity and
acceleration; the stroke phase as sin and cos; the depth offset from the spawn depth and the horizontal offset from the
spawn point (two values, heading frame; decision 47); the command, last. No foot-contact segment. A third schema is a
new entry beside the two the plant contract allows today (`environments/shared/heading_observation.py:45-48`); the land
schemas and their functions are not edited.

### 4.4 Gate: `command_tracking/v1`, profile `swim`

The same cruise and stand ("hover") statistics as the walk, with four differences:

- a **trim check** (worst depth change and worst tilt per cruise episode) replaces the gait check, so no profile
  certifies on root velocity alone (the gait check is mandatory today, `command_tracking_gate.py:644`, `:684`);
- **declared timings** under a new protocol name (`command_panel_swim/v1`), because the walk's are module constants
  (`SETTLE_BASE_S = 1.0`, `SPEED_SETTLE_S = 2.0`, `command_tracking_gate.py:257-263`): a scripted swimmer on the
  four-value action first reached tolerance 7.9 s into one episode (seed 3055, a 5.6° start offset), against the 6.3 s
  the walk's formula allows (1 s + 0.098 rad ÷ 0.03 rad/s + 2 s);
- **swimmer-sized yaw-rate tolerances**: the default 0.15 rad/s (`environments/shared/direction_commands.py:173-176`)
  exceeds the swimmer's fastest turn, 0.095 rad/s, so it would pass a swimmer that never turns;
- **hover graded by hold's rules**: a zero-command episode must also keep `hold`'s depth band and tilt (§4.7), because
  heavier than water the statue sinks out of the band 21 s into a 40 s episode (decision 53).

A third profile is more than a table entry: the gate dispatches on two profiles (`command_tracking_gate.py:850`), the
panel attaches the foot-contact recorder and body-shape detection on every panel (`command_tracking_panel.py:313`), and
`Morphology.from_env` refuses a model without foot sensors. The swim profile PR pins every walk verdict and report
byte-identical. Bars start provisional, calibrated on the scripted controller; the statue fails both hover and cruise,
so it is the floor (decision 53). A policy certifies only if its gate also passes when re-run at 1 ms (decision 50,
§4.7).

### 4.5 Episodes and termination

Episodes end when the depth leaves ±2 m of the spawn depth or the tilt passes 60°; both count as falls
(`environments/shared/behavior_evaluation.py:280`). The bounds are the same in both stages, looser than `hold`'s gate,
as on land (decision 56).

### 4.6 Feasibility today

A scratch subclass of `BaseDinoEnv`, with nothing in the base class edited, ran the swimmer through the base class's
reset, step, live command draw and 2 s tracking average. The settle step does nothing because no swimmer geom collides
(`base_env.py:2240`, `:2302`). A scripted feedback controller (reading privileged state) on 20 seeds: 18 of 18 cruise
episodes reached the horizon, in tolerance 100% of the time after a candidate swim settle allowance (4 s + |initial
heading error| ÷ 0.03 rad/s + 2 s), speed ratio after 10 s at least 0.929, worst depth change 0.102 m, worst tilt 2.4°;
both hover episodes held by doing nothing (neutral, on today's model; at the 0.05% weight the statue fails hover, §4.4).
The prototype used a scratch copy of the model with a `home` keyframe and a mantle IMU, zero reset noise, a widened
healthy-height range, a placeholder `midpoint` action mapping and no `plant_versions` entry. 155–163 decisions/s on one
thread (about 1.7 h per million decisions per core). No policy has been trained. Editing `BaseDinoEnv.reset` would
re-version every land model (the home reset is fingerprinted, `policy_layer.py:440-441`): the swimmer is a subclass and
never edits it, nor `_scale_action` or `heading_observation.HEADING_FREE_FUNCTIONS`.

### 4.7 Hold: `hold_trim/v1`, and the swimmer's weight in water

**The stage.** `hold`, legacy number 1: a zero command for 120 s. The swimmer holds if, for the whole episode, the
mantle subtree's centre of mass stays within ±0.5 m of its spawn depth, the tilt (the mantle's up axis from vertical)
stays at or below 15°, and the centre of mass drifts at most 5 m horizontally from spawn (decision 48). The verdict is a
lower confidence bound on the share of episodes held, as on land. The gate kind is new, `hold_trim/v1`, because
`zero_action_baseline` requires the statue to pass a hold gate (`scripts/zero_action_baseline.py:300-301`) and, 0.05%
heavier than water, the statue fails within 21–23 s; for `hold_trim/v1` the statue is the floor (decision 49). The stage
is gated `none/v1` until PR 6 (decision 52).

**The weight.** Every body's `gravcomp` becomes 1 − δ with δ = 0.05% (0.9995), a net weight of 13.9 N on the 2842 kg
animal, fixed in training and gates (decisions 44 and 51). It is the model's limit with a margin of two in lift,
recorded in KNOWN_ISSUES as that and not as a density: no cirrate's density has been measured, and an estimate from
cirrates' gelatinous tissue and observed drifting puts the deficit at 0–1%, near 0.5%. It needs a complete added-mass
model and the scaled servo gains, so it enters with them in PR 6: on today's model the fins hold 0.75%, and with the
shipped gains and complete added mass the same fin patterns push the body down.

**The measurement** (decision 43; 2026-12-07 and 2026-12-08; code, controllers, raw results and reports in
[investigations/swimmer_hold_2026_12/](investigations/swimmer_hold_2026_12/README.md); S7 fins; servo gains scaled by the
hinge-inertia ratio as review S4 prescribes: flap kp 26800, kv 1133, feather kp 5560, kv 262). Two independent
implementations of the complete added-mass force, an exact solve of (M + A)·q̈ = f − c_A at each step and real water
mass with a one-step-lagged correction, reproduce review S2–S4 (added mass +641, +1842, +2877 kg; the S4 straight trial
2.21 m and turns ±13.4°; ideal flow +0.58 m), except S4's turn power (+37–40% against +29–34%) and the upper end of its
flap peak (81% against 77–86%). The controllers were phase-scheduled linear feedback on the full simulator state, found
by CMA-ES and judged on 8 fresh and 6 harder starts for 120 s, at 4 ms, at 1 ms and on the second implementation:

- Doing nothing sinks nose down at any deficit: the statue leaves the ±0.5 m band after 32–38 s at 0.02%, 21–23 s at
  0.05% and 7 s at 0.5%. Exactly neutral, it still tilts past 15° on 2 of 8 starts in 120 s, because nothing rights it.
- With the mantle welded, the best fin pattern lifts 38.6 N, 0.14% of the weight. Today's model lifts 277 N with that
  pattern and 687 N with phase-locked flapping, which lifts 2.4 N here.
- Four free amplitudes held 0.1% within 5 m on 14 of 14 starts at 4 ms and at 1 ms and on 13 of 14 on the second
  implementation; within 2 m on 13 of 14 at 4 ms and at 1 ms but 9 of 14 on the second implementation. 0.15% failed some
  starts and nothing held 0.2%. These controllers flip an amplitude's sign on about half of their decisions and are at
  the 1800 N·m force limit in 98% of physics steps.
- At 0.05%, an eight-value controller held within 2 m on 13 of 14 starts at 4 ms, 14 of 14 at 1 ms and 12 of 14 on the
  second implementation. No four-value controller tuned to 0.05% held better than the 0.1% one did at 0.1%, so the
  margin of two is in lift, not shown by a controller. Each controller did worse away from the deficit it was tuned for,
  below it above all: the 0.1% controller held 0.05% within 2 m on 2 of 8 fresh starts, and 0.02–0.03% on none.
- Four amplitudes latched for each 2 s stroke held 0.03% on 8 of 8 fresh starts at 4 ms (3 of 6 harder ones), still
  slowly sinking, and none at 1 ms.
- Without its horizontal position, the 0.1% controller still held depth and tilt but drifted 6.5–7.6 m (decision 47).
- Cruising at 0.27 m/s carried 0.1–0.5% for 40 s on all 8 fresh starts, but only on 3–6 of 6 harder starts, and at 0.5%
  only on 3 of 8 fresh starts on the second implementation.
- Hovering or slow circling at 0.3–0.5% was not searched; the welded lift and the weak turns (the scripted 12 s turn
  reaches ±9.9° with the S7 fins under complete added mass, against ±19.3° today) make both unlikely.

**The timestep.** Under a chattering action the complete model is not converged at 4 ms: in one 40 s run it ended 2.04 m
from a 0.5 ms reference, against 0.36 m at 2 ms and 0.045 m at 1 ms. The free-amplitude hold controllers kept their
counts at 1 ms, but the latched one lost all 8 fresh starts and the 0.5% cruise controller 2 of 8; a trained policy
could also exploit the error, so training stays at 4 ms and a policy certifies only if its gate also passes when re-run
at 1 ms (decision 50).

These are lower bounds on what a full-state controller can do after small searches (5–12 CMA-ES generations), not
physical limits, and PPO policies see less. PR 6 re-runs them with the repository's added-mass code, at 1 ms and on the
harder starts, before either stage certifies (decision 52). The two implementations, the episode harness, the task
queues and the controllers it can start from are in
[investigations/swimmer_hold_2026_12/](investigations/swimmer_hold_2026_12/README.md), with checks that they reproduce
the saved episodes exactly.

## 5. Physics and packaging before the swimmer is registered or certified

**Before registration (its first plant version), on the `examples/` model:**

- A named `home` keyframe and a mantle IMU (gyro, accelerometer, orientation): the land models' home-keyframe action
  mappings and home reset need one (`policy_layer.py:68-72`, `base_env.py:697-702`), the swimmer's zero action is its
  home pose, and the model has neither (`nkey 0 nsensor 0`).
- Fin fluid coefficients, S7: `fluidcoef=".5 .25 .5 1 0"`, "before any stroke tuning" (KNOWN_ISSUES); speed changes
  under 2%.
- Righting moment, S11: **none sourced, so the swimmer stays neutrally stable** (decisions 5, 19 and 37). The search
  found no published offset between the centres of buoyancy and mass, metacentric height or righting moment for any
  coleoid: not for those without a gas-filled shell (cirrate or incirrate octopods, *Vampyroteuthis*, squids), nor for
  cuttlefish or *Spirula*, whose chambered shells hold gas. Ikegami et al. 2026, which the swimmer's README cites,
  places *Nanaimoteuthis* in Cirrata. The only measured value is *Nautilus*'s centre of buoyancy about 6 mm above its
  centre of gravity (Denton & Gilpin-Brown 1966, *J. Mar. Biol. Ass. UK* 46:723–759, doi:10.1017/S0025315400033440; the
  value as search results quote the abstract; the paper was not read), lift from a gas-filled chambered shell that does
  not transfer to a gelatinous finned octopus; the review's 5 cm stays "an assumption; no source found". Measured on
  today's model: a held 10° roll gives 0 N·m about the root (the 5 cm offset would give −141.8 N·m), and after 60 s of
  straight strokes from level rest the last stroke's mean pitch is −1.99° (−0.36° with the offset), matching the
  review's −1.9°; the pitch swings from about −4.1° to +0.1° within a stroke, so one sample at 60 s reads about −1°. The
  swimmer-physics PR states the limitation in KNOWN_ISSUES and the model's comments and pins it with a test (a held 10°
  roll gives at most 1e-9 N·m about the centre of mass, decisions 38 and 55; about the root, the 0.05% net weight,
  acting 0.26 m behind and 0.005 m above it, gives 3.7 N·m of pitch when level and 0.013 N·m of roll at the held 10°
  roll), so a later offset is a deliberate change. With no righting moment a tilt persists until the policy corrects it,
  so attitude is part of the control task the trim check grades.
- Regenerate `validation.json`, the README table, the aquatic guide and the GIF.

**Before any certification (screens may run earlier):** added mass, S1/S4. MuJoCo leaves out the acceleration term
("disabled due to dependency on qacc", `engine_passive.c`, MuJoCo 3.10.0), and it must never be added as joint armature
(KNOWN_ISSUES). Implementing it slows turns by about 35% and distance by about 8% with the shipped fins and gains
(review S4); with the S7 fins and the scaled gains the scripted 12 s turn falls by about half, from ±19.3° to ±9.9°, and
distance by about 14%, so the speed range (decision 54), the swim bars, the maximum turn rate and `FinHeadingEnv` are
re-baselined with it. With it come the servo gains scaled by the hinge-inertia ratio (review S4) and the 0.05% weight
(decisions 44 and 52), the limits of §4.7 re-measured with the repository's added-mass code at 1 ms and on hard starts,
and the 1 ms re-run of the gates (decision 50). A later change to the servo gains or the 1800 N·m force limit
re-measures the weight: with the shipped gains the lifting fin patterns push the body down, and a controller tuned with
the scaled gains held 0.05% on only 4 of 8 starts.

**Packaging.** The model moves to `environments/nanaimoteuthis_haggarti/anatomical/assets/` with `surfaces.xml` and
`visual/` (3.3 MB), and `strokes.py` to `environments/nanaimoteuthis_haggarti/`; the examples import from there, so
there is one model and one stroke. The water preset `still_seawater.xml` is shared (`examples/shared/`, whose README
tells every aquatic MJCF to include it, `examples/shared/README.md:90`) and only the swimmer includes it today; it moves
under `environments/` with that instruction and the aquatic guide's updated, so there is one preset. `package-data`
(`pyproject.toml:86`) gains the `assets/visual/*` patterns. `environments/` is already in the Colab cone; `examples/`
stays out of it and out of the wheel.

## 6. Rules scoped to legged models

D-D62 (9), (12) and (17), D-D70, D-D74, the rule that every SB3 model carries all 11 behaviour recipes
(`test_behavior_recipes.py:61-74`) and the catalog's rule that every model's success metric is its locomote
deliverable's command-tracking gate, word for word (D-D62 (17), `test_species_catalog.py:753-763`), read "every legged
model". A `legged_model_ids()` helper carries the scope; the swimmer instead has exactly two deliverables, `hold` and
`locomote`. D-D62's "all seven models" predates the eighth, `triceratops_horridus/robot`.

## 7. *Keuppia levante* / anatomical, after the swimmer

*Keuppia* is promoted once the swimmer's PRs have landed, reusing its role, schema and gate work. It registers as
`keuppia_levante/anatomical` (D-D33 allows `anatomical` and `robot`, `environments/shared/model_id.py:34`; the welded
base is a mount, not a different body). Its README is titled "tabletop robot" and review K6 calls its stiffness law "a
robot design, not tissue", while D-D33 keeps `anatomical` for the non-robot model; asked again, the maintainer kept
`anatomical` (decision 40), so the promotion rewords the README and records the reason. Its behaviour is `reach`, from
`TendonReachEnv`'s reach-and-hold task (PPO held 120/120 and 118/120 of the evaluation episodes in the review's runs).
Open before it starts:

- **The goal command.** A reach goal does not fit the shared 3-wide command segment, which is the same on every
  schema. Both options are measured before choosing: a *Keuppia*-only command segment (does every land fingerprint
  stay unchanged?) or a wider shared segment (which re-versions every land model).
- The base has no free joint (160 hinges), so the base-class settle, height label and fall terminations need a
  fixed-base variant.
- A raised-arm `hold` needs a 2–3-wide tension action: the task's single A-versus-B+C action cannot lift, because B's
  and C's pitch moments cancel (review K8), while separate tensions lifted the tip 2–89 mm in a scratch test. Not
  planned.

## 8. PR sequence

| # | PR | Lands by | Size (days, estimates) |
|---|---|---|---|
| 0 | This plan and decision rows D-D81 and D-D82 | maintainer review | 0.5 |
| R1 | Refusals for the old names, no name moving (§3.1) | maintainer review | 1 |
| R2 | Labels, stage ids, configs, folders, gate kinds, display names; calibrations restamped; snapshot and catalog regenerated. Merges once the running sessions have finished | maintainer review | 3–4 |
| R3 | Report schema ids, artifact file names, `[curriculum]` keys | maintainer review | 2–3 |
| R4 | Module, class and function names; any plant whose fingerprint moves re-versioned | green CI | 2–4 |
| 1 | Land-neutral notebook prep: cell 13 `BASELINE_STAGE = CHAIN[0].reference` (`stage_manifest.py:190-198`), with `zero_action_baseline.preflight`'s `stage: int` (`scripts/zero_action_baseline.py:267`) widened to `int \| str` (`build_env` already takes either, `config.py:598`), cell 6 resolves `BEHAVIOR` before the storage cell writes, `behavior_roles.py`, `legged_model_ids()`; land behaviour and fingerprints unchanged | green CI | 1 |
| 2 | Swimmer physics in `examples/` (§5, before registration) | green CI | 1–2 |
| 3 | Plant contract: `finned-swimmer-heading-free/v1` with the horizontal offset (decision 47), `fin-stroke-generator/v1`; `python -m environments.shared.plant_contract --check` unchanged for the eight land models | green CI | 2 |
| 4 | Register the swimmer: move the model and strokes, env subclass, `plant_versions` entry, manifest, `stages.toml` with `hold` and `locomote` nodes gated `none/v1`, notebook dropdowns, per-model test rows, CI paths. Screens start here | green CI | 3–5 |
| 5 | The `swim` profile (§4.4) and `hold_trim/v1` (§4.7) | green CI | 5–8 |
| 6 | Added mass (S1/S4) with the scaled servo gains and the 0.05% weight; the limits of §4.7 re-measured; the gates' 1 ms re-run; re-baselines; certification can start | green CI | 4–6 |
| 7 | Docs and website: aquatic guide, recipes page, a CONTRIBUTING step for swimmers, catalog and model page | green CI | 1–2 |
| 8 | Compute: a quick test, then a 1–3M-decision screen to size the PPO budget | — | compute |

PR 2 touches `examples/`, the marine section of `docs/KNOWN_ISSUES.md` and the aquatic guide, and no renamed name, so it
lands any time after PR 0 (decision 41). PR 1 and PRs 3–8 follow R4, so every line they add uses the new names (decision
17). About 7–10 days (PRs 1–4; 6–8 if PR 2 has landed) to the first screen and 16–24 (PRs 1–6; 15–22 if PR 2 has landed)
to a certifiable `hold` and `locomote` for the swimmer, after the rename. R1–R4's day sizes are this plan's guesses. The
rename survey estimated R1 at 150–300 lines and R2 at 3,000–3,300 changed lines in over 300 files; only its 137 config
and code files (+252 −229) were measured, and its test and doc counts are heuristic. R3 and R4 were not sized.

## 9. Not determined

- PPO's sample budget and reward design for `hold` and `locomote` on the swimmer, and whether PPO, seeing less than the
  full-state controllers of §4.7 and noisier, holds 0.05%; the scripted controller reads privileged state.
- The plant contract and notebook path end to end for a swimmer (the prototype used a placeholder action mapping
  and no `plant_versions` entry).
- Whether the reverse stroke and the counter-stroke turn survive a complete added-mass model, and slow swimming and
  heading commands under the 0.05% weight.
- How the limits of §4.7 move with the added-mass coefficients (Lamb's, which the review calls upper-end values), and
  lift that MuJoCo's quasi-steady fluid forces leave out.
- Whether a policy can hold over a range of weights, which randomising the weight (decision 51) needs: each controller
  of §4.7 did worse away from its own deficit; and whether hovering or slow circling holds 0.3–0.5%, which was not
  searched.
- Colab throughput with more than one environment.
- The swimmer's `recover` design.
- Biology: neither fossil preserves locomotion; fin-swimming and hovering for *Nanaimoteuthis* are inferred from
  living cirrates, and whether *Keuppia* had fins is undetermined.
