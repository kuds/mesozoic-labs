# Marine training in the SB3 notebook — plan

**Date**: 2026-12-07. **Status**: adopted; nothing in it is built yet. **Baselined on**: `main` @ 7074709.
**Decisions**: D-D81 (this plan) and D-D82 (the behaviour rename, §3), in
[BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2; §2 lists the maintainer's answers they record.
**Companions**: `docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md` (the marine physics review; its item ids S1–S11 and
K1–K8 are used below), the marine section of `docs/KNOWN_ISSUES.md`, and `website/docs/aquatic-models.md`. Statements
about current code cite `file:line` at the baseline; read them as anchors, not contracts. Measurements were made with
throwaway scripts on 2026-12-06/07 and are re-measured by the PRs that depend on them.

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
- **The swimmer has no hold step.** Marine animals do hold posture and station (hovering, trim, station-keeping;
  the tripodfish stands on its fin rays), but in this simulator nothing makes holding hard: every swimmer body is
  gravity-compensated with no righting moment, mass randomisation is cancelled body by body (a 0.9× and 1.1× mass
  scale moved the mantle's centre of mass 1.78e-13 m and 6.18e-15 m in 10 s), and the water has no current. A hold
  policy would learn to output zero. The swimmer's zero-command check is the hover share of its `locomote`
  episodes, as the land walk's stand episodes are (D-D62).
- **Timing: staged.** Prepare the notebook and fix the swimmer's physics now, register the swimmer for uncertified
  screens, and certify nothing until added mass (S1) is implemented: a reused ancestor must match the current plant
  exactly, with no legacy allowance (`environments/shared/ancestors.py:107-108`), so a certificate minted before a
  physics fix is lost to it.

## 2. Decisions (the maintainer, 2026-12-07)

Answers to questions put in chat after the research. Where the answer differs from the research's recommendation
the last column says so. D-D81 records 1–8, 12, 14–16, 19, 20, 22, 37 and 38; D-D82 records the rest.

| # | Question | Decision | |
|---|---|---|---|
| 1 | When to start | Staged, start now (§1, §8) | |
| 2 | Behaviour vocabulary | The role names become the behaviour names (§3) | not the recommendation (internal roles, names unchanged) |
| 3 | The "every model" rules | Scoped to every legged model (§6) | |
| 4 | *Keuppia* | Promoted into the notebook (§7) | not the recommendation (stay in `examples/`) |
| 5 | Righting moment (S11) | A sourced value is sought first; the swimmer-physics PR waits on it (§5) | |
| 6 | Added mass (S1/S4) | Implemented before any certification (§5) | |
| 7 | Swim grading | A `swim` profile of `command_tracking/v1` (§4.4) | |
| 8 | Swim action | Four values, one signed amplitude per fin actuator (§4.2); first answered six, changed once the per-actuator assumptions of §4.2 were shown | |
| 9 | Rename depth | Labels and stage ids, with config files, run folders and gate kinds (§3) | |
| 10 | The swimmer's behaviour | `locomote`, as on land; its zero-command episodes reported as "hover" | |
| 11 | Old names | Refused with a message naming the new one; no aliases (D-D33, D-D38) | |
| 12 | `train_marine.py --output-dir` | Not added | |
| 13 | Results under old stage ids | Accepted to stop resolving (D-D33's precedent) | |
| 14 | *Keuppia*'s embodiment | `anatomical`: the welded base is a mount | |
| 15 | *Keuppia*'s timing | After the swimmer | |
| 16 | *Keuppia*'s goal command | Both designs measured before choosing (§7) | |
| 17 | When the rename lands | First, right after the decision rows | |
| 18 | Gate profiles | `walk` and `follow` keep their names; `swim` is added (a profile names how a body is graded) | |
| 19 | Righting moment if nothing is sourced | The swimmer stays neutrally stable | |
| 20 | How the PRs land | The maintainer reviews and merges the decision rows and the rename PRs R1–R3; the rest merge on green CI | |
| 21 | Legacy numbers | Kept: 1 names `hold` and 2 `locomote` | |
| 22 | The swimmer's stage id | `locomote` with legacy number 2 if the notebook and the command-line curriculum work with a lone stage 2 (checked in PR 4); otherwise id `swim`, label `locomote` | |
| 23 | `recovery_quality/v1` | Renamed `recover_quality/v1` | |
| 24 | Other names | All renamed: display names (`[stage] name`, the "Walk: …" descriptions, the catalog's labels and definitions), report schema ids and artifact file names, `[curriculum]` keys, and module, class and function names | not the recommendation (display names only) |
| 25 | Code identifiers inside fingerprinted code | Renamed everywhere; each plant whose fingerprint moves gets a new revision, and its checkpoints stop loading | not the recommendation (skip fingerprinted code) |
| 26 | Splitting the rename | Four PRs in order: R1 refusals, R2 names and ids, R3 report schemas and config keys, R4 code identifiers | |
| 27 | Old reports and frozen records | Refused, naming the new id; no reader for both ids | |
| 28 | Runs in flight | Sessions are running: R2 merges only once the maintainer says they have finished, and `NEXT_STEPS.md` says to start a new run after the rename | |
| 29 | The two Compsognathus recovery calibrations | Restamped with a recorded reason, not re-measured (D-C2's precedent) | |
| 30 | The `stand` and `hunt` pointers | One hop to today's name, with the history in the message | |
| 31 | Old run folders | The lookup says why a folder named with an old id does not resolve | |
| 32 | Four links in dated records to renamed files | Left as written; `docs/README.md` says they resolve at commit `7074709` | |
| 33 | Active plan documents | A dated note naming D-D82 at the top; only instructions still to be carried out are rewritten | |
| 34 | `results/velociraptor_mongoliensis/anatomical/ppo/stance.gif` | Renamed `hold.gif` | not the recommendation (keep) |
| 35 | Versions of renamed report schemas | The numbering continues (`stance-gate-report/v5` → `hold-gate-report/v6`) | |
| 36 | "heading hold" in the notebook's walk help | Reworded "keeping its heading" | |
| 37 | The righting-moment search | None found: neutral stability (decision 19); KNOWN_ISSUES cites *Nautilus* as the only measured case, which does not transfer (§5) | |
| 38 | Pinning neutral stability | A test: a held 10° roll gives at most 1e-9 N·m about the root | |
| 39 | Decision records | D-D81 and D-D82 now; each rename PR appends a dated amendment to D-D82, and D-D38 and D-D59 get one for their pointers | |

## 3. Behaviour roles and names

| Role and name | Contract | Land models | Swimmer | *Keuppia* |
|---|---|---|---|---|
| `hold` | No command: keep the home posture or station for the whole episode | today's `stance` (stance gates) | none (§1) | later, if at all: a raised-arm hold needs a 2–3-wide tension action (K8) |
| `recover` | Return to holding or tracking after a calibrated disturbance | today's `recover`/`recovery` (three models) | later, after S1: a disturbance sized by fin authority while cruising, or a sustained current (PR-7) | later: its task already has the knock |
| `locomote` | Track a body-relative speed and heading command, including whole-episode zero commands, with a body-quality check | today's `walk`/`locomotion` (`command_tracking/v1`, `walk` profile, gait check) | `locomote`, `command_tracking/v1`, `swim` profile, trim check | none: not a locomotor (one arm moved the freed body at most 0.15 mm in 10 s) |
| `reach` | Move an end-effector to a commanded goal and hold it | — | — | `reach` (§7) |

### 3.1 The rename (D-D82)

The land names become the role names all the way down: recipe labels (`stance` → `hold`, `walk` → `locomote`;
`recover` is unchanged), stage ids (`stance` → `hold`, `locomotion` → `locomote`, `recovery` → `recover`), their
config files, every `warm_start_from`, `extends` and behaviour-recipe `parent`, the species manifest's deliverables,
run folders (`01_hold`, `02_recover`, `03_locomote`), `ancestors/<id>/` records and checkpoint prefixes, the gate
kinds (`stance_quality/v1`, `/v2`, `stance_quality_heading/v1` and `recovery_quality/v1` → `hold_quality/v1`, `/v2`,
`hold_quality_heading/v1` and `recover_quality/v1`), the display names, the report schema ids (their version numbers
continue: `mesozoic.stance-gate-report/v5` → `mesozoic.hold-gate-report/v6`) and artifact file names, the
`[curriculum]` keys, and module, class and function names. Legacy numbers stay with the stages: 1 is `hold` and 2 is
`locomote` (`LEGACY_STAGE_IDS`, `environments/shared/stage_manifest.py:102`).

Old names are refused with a message naming the new one, never aliased (D-D33's rule): the old labels, stage ids,
gate kinds, keys and schema ids; frozen records and saved reports that declare them; and the retired `stand` and
`hunt`, whose messages give the history in one hop ("'stand' was renamed to 'stance' (decision D-D38) and 'stance'
to 'hold' (decision D-D82); use 'hold'"). Results saved under the old names stop resolving (D-D33's precedent).

Not renamed: "stance" in the gait sense (stance phase, foot, width; `stance_width_*`) and the posture sense,
"recovery" as the measured event (`min_recovery_success_lcb`, `recovery_*_steps`), the gate *profiles* `walk` and
`follow` (a profile says how a body is graded, not what the behaviour is), and every dated record (the decision rows,
CHANGELOG, `docs/investigations/`, `docs/reviews/`, the dated plans and `configs/plant_versions.toml`'s notes).

**Measured on a renamed scratch copy of `7074709`** (labels, ids, configs and the `stance_quality*` kinds; the
`recovery_quality` kind, display names, schemas, keys and code identifiers were not applied): no plant digest moves
(physics, policy interface, visual and source closure, 0 of 8 each); the 16 hold and locomote task digests are
unchanged because their fingerprint hashes the legacy number (`task_fingerprint.py:333`); the 3 recover task digests
move, so both Compsognathus recovery calibrations are restamped; the gate digest of the 6 stages declaring a
`stance_quality*` kind moves; every behaviour recipe digest moves (88) and no behaviour task digest does. Renaming
`recovery_quality/v1` moves 3 more gate digests. Code identifiers are different: the plant fingerprint hashes the
source of `_get_obs`, `_scale_action`, `_cache_ids`, `reset` and the foot-contact observation token by token
(`plant_contract/policy_layer.py:422-441`, `plant_contract/digests.py:138-148`), so renaming a behaviour-sense name
used there gives that plant a new revision and strands its checkpoints (decision 25); which plants is measured in R4.
A gait-sense name such as the T. rex's `_stance_width_target` in `_cache_ids` is never renamed.

**Four PRs, in order** (decision 26): R1 adds the refusals (a table of retired stage ids, renamed gate kinds and keys,
one-hop pointers, the old-folder explanation) with no committed name moving; R2 renames labels, stage ids, configs,
folders, gate kinds and display names, restamps the calibrations and regenerates the digest snapshot and catalog; R3
renames report schemas, artifact file names and `[curriculum]` keys; R4 renames code identifiers and re-versions any
plant whose fingerprint moves. The maintainer reviews R1–R3; R4 merges on green. R2 merges only once the maintainer
says the training sessions now running have finished (decision 28).

## 4. The swimmer: *Nanaimoteuthis haggarti* / anatomical, one stage, `locomote`

Its stage id is `locomote` with legacy number 2, which the loader requires of that reserved id
(`stage_manifest.py:527-536`), if PR 4 shows the notebook and the command-line curriculum work on a ladder with a
lone stage 2; otherwise the id is `swim` with the label `locomote`, which loads today (decision 22).

### 4.1 Command

The walk's command distribution, re-measured for this body (and measured again after S1):
`heading_and_speed` mode, cruise 0.27 m/s, `speed_range = [0.135, 0.27]`, about 15% zero-command ("hover")
episodes, initial heading offset ±0.10 rad, no turns, maximum commanded yaw rate 0.03 rad/s, a 2.0 s tracking
window (one stroke), 40 s episodes and 0.1 s decisions (25 physics steps). The command stays planar: the command
segment is the same on every observation schema (`environments/shared/plant_contract/policy_layer.py:223-233`), so
adding depth would re-version every land model. Depth is held through the trim check and a depth observation.

Measured capability (scripted strokes, today's physics, no added mass): forward speed 0.13–0.27 m/s at stroke
amplitude 0.5–1.0, a ceiling near 0.33 m/s and about −0.28 m/s in reverse; heading 1.8°/s by differential feathering
and 5.47°/s (0.095 rad/s) nearly in place by counter-stroking; no sideways authority; roll, depth and pitch
controllable only while stroking; speed changes take 5.8–10 s to reach 90%.

### 4.2 Action: `fin-stroke-generator/v1`

Four values in [−1, 1], one per fin actuator. Each scales its actuator's term of the published 2 s stroke
(`examples/nanaimoteuthis_haggarti/strokes.py`: flap 0.76 sin, feather −0.67 cos) by 1.25 × a. Zero is neutral fins
and an exact hover; the sign of flap times the sign of feather sets the thrust direction. The stroke shape is fixed
because free phase changes are artifacts of the missing added-mass term: the 315° phase stroke falls from 0.325 to
0.121 m/s once the fins' velocity-only fluid terms are removed (review S9), while amplitude scaling and
counter-stroking hold up. One value per actuator keeps the mirror symmetry (`environments/shared/symmetry.py:1125`
requires it), the episode trace (`environments/shared/reporting/episode_trace.py:272`) and the action labels
(`environments/shared/reporting/training_history.py:1628`) working unchanged. A variant adding a feather bias per
fin (six values) held no better over 40 s; it can come later as a new action version if trained policies need
trim. The generator lives in the swimmer's action-mapping method, which the plant contract fingerprints.

### 4.3 Observation: `finned-swimmer-heading-free/v1`, root `mantle`

Joint positions and velocities; the mantle's projected gravity, angular velocity, and heading-frame linear velocity
and acceleration; the stroke phase as sin and cos; the depth offset from the spawn depth; the command, last. No
foot-contact segment. A third schema is a new entry beside the two the plant contract allows today
(`environments/shared/heading_observation.py:45-48`); the land schemas and their functions are not edited.

### 4.4 Gate: `command_tracking/v1`, profile `swim`

The same cruise and stand ("hover") statistics as the walk, with three differences:

- a **trim check** (worst depth change and worst tilt per cruise episode) replaces the gait check, so no profile
  certifies on root velocity alone (the gait check is mandatory today, `command_tracking_gate.py:644`, `:684`);
- **declared timings** under a new protocol name (`command_panel_swim/v1`), because the walk's are module constants
  (`SETTLE_BASE_S = 1.0`, `SPEED_SETTLE_S = 2.0`, `command_tracking_gate.py:257-263`): a scripted swimmer first
  reached tolerance 7.8 s into one episode, against the walk's 6.3 s allowance;
- **swimmer-sized yaw-rate tolerances**: the default 0.15 rad/s (`environments/shared/direction_commands.py:173-176`)
  exceeds the swimmer's fastest turn, 0.095 rad/s, so it would pass a swimmer that never turns.

A third profile is more than a table entry: the gate dispatches on two profiles
(`command_tracking_gate.py:850`), the panel attaches the foot-contact recorder and body-shape detection on every
panel (`command_tracking_panel.py:313`), and `Morphology.from_env` refuses a model without foot sensors. The swim
profile PR pins every walk verdict and report byte-identical. Bars start provisional, calibrated on the statue
(which passes hover and fails cruise) and the scripted controller.

### 4.5 Episodes and termination

Episodes end when the depth leaves ±2 m of the spawn depth or the tilt passes 60°; both count as falls
(`environments/shared/behavior_evaluation.py:280`).

### 4.6 Feasibility today

A scratch subclass of `BaseDinoEnv`, with nothing in the base class edited, ran the swimmer through the base
class's reset, step, live command draw and 2 s tracking average. The settle step does nothing because no swimmer
geom collides (`base_env.py:2240`, `:2302`). A scripted feedback controller (reading privileged state) on 20 seeds:
18 of 18 cruise episodes reached the horizon, in tolerance 100% of the time after the settle allowance, speed ratio
at least 0.929, worst depth change 0.102 m, worst tilt 2.4°; both hover episodes held by doing nothing. 155–163
decisions/s on one thread (about 1.7 h per million decisions per core). No policy has been trained. Editing
`BaseDinoEnv.reset` would re-version every land model (the home reset is fingerprinted, `policy_layer.py:440-441`):
the swimmer is a subclass and never edits it, nor `_scale_action` or `heading_observation.HEADING_FREE_FUNCTIONS`.

## 5. Physics and packaging before the swimmer is registered or certified

**Before registration (its first plant version), on the `examples/` model:**

- A named `home` keyframe and a mantle IMU (gyro, accelerometer, orientation): the plant contract requires the
  keyframe (`policy_layer.py:70-72`) and the model has neither (`nkey 0 nsensor 0`).
- Fin fluid coefficients, S7: `fluidcoef=".5 .25 .5 1 0"`, "before any stroke tuning" (KNOWN_ISSUES); speed changes
  under 2%.
- Righting moment, S11: **none sourced, so the swimmer stays neutrally stable** (decisions 5, 19 and 37). The search
  found no published offset between the centres of buoyancy and mass, metacentric height or righting moment for any
  coleoid without a gas-filled shell (cirrate or incirrate octopods, *Vampyroteuthis*, squids, cuttlefish, *Spirula*;
  Ikegami et al. 2026, which the swimmer's README cites, places *Nanaimoteuthis* in Cirrata). The only measured value
  is *Nautilus*'s centre of buoyancy about 6 mm above its centre of gravity (Denton & Gilpin-Brown 1966, *J. Mar.
  Biol. Ass. UK* 46:723–759, doi:10.1017/S0025315400033440; read from the abstract only), lift from a gas-filled
  chambered shell that does not transfer to a gelatinous finned octopus; the review's 5 cm stays "an assumption; no
  source found". Measured on today's model: a held 10° roll gives 0 N·m about the root (the 5 cm offset would give
  −141.8 N·m), and after 60 s of straight strokes from level rest the last stroke's mean pitch is −1.99° (−0.36°
  with the offset). The swimmer-physics PR states the limitation in KNOWN_ISSUES and the model's comments and pins
  it with a test (a held 10° roll gives at most 1e-9 N·m, decision 38), so a later offset is a deliberate change.
  With no righting moment a tilt persists until the policy corrects it, so attitude is part of the control task the
  trim check grades.
- Regenerate `validation.json`, the README table, the aquatic guide and the GIF.

**Before any certification (screens may run earlier):** added mass, S1/S4. MuJoCo leaves out the acceleration
term ("disabled due to dependency on qacc", `engine_passive.c`, MuJoCo 3.10.0), and it must never be added as joint
armature (KNOWN_ISSUES). Implementing it slows turns by about 35% and distance by about 8%, so the swim bars, the
maximum turn rate and `FinHeadingEnv` are re-baselined with it.

**Packaging.** The model moves to `environments/nanaimoteuthis_haggarti/anatomical/assets/` with `surfaces.xml`,
the `still_seawater.xml` include and `visual/` (3.3 MB), and `strokes.py` to `environments/nanaimoteuthis_haggarti/`;
the examples import from there, so there is one model and one stroke. `package-data` (`pyproject.toml:86`) gains
the `assets/visual/*` patterns. `environments/` is already in the Colab cone; `examples/` stays out of it and out of
the wheel.

## 6. Rules scoped to legged models

D-D62 (9), (12) and (17), D-D70, D-D74, the rule that every SB3 model carries all 11 behaviour recipes
(`test_behavior_recipes.py:61-74`) and the catalog's rule that every model has a walk deliverable
(`test_species_catalog.py:756-763`) read "every legged model". A `legged_model_ids()` helper carries the scope; the
swimmer instead has exactly one `locomote` deliverable. D-D62's "all seven models" predates the eighth,
`triceratops_horridus/robot`.

## 7. *Keuppia levante* / anatomical, after the swimmer

*Keuppia* is promoted once the swimmer's PRs have landed, reusing its role, schema and gate work. It registers as
`keuppia_levante/anatomical` (D-D33 allows `anatomical` and `robot`, `environments/shared/model_id.py:34`; the welded
base is a mount, not a different body). Its behaviour is `reach`, from `TendonReachEnv`'s reach-and-hold task
(PPO held 120/120 and 118/120 of the evaluation episodes in the review's runs). Open before it starts:

- **The goal command.** A reach goal does not fit the shared 3-wide command segment, which is the same on every
  schema. Both options are measured before choosing: a *Keuppia*-only command segment (does every land fingerprint
  stay unchanged?) or a wider shared segment (which re-versions every land model).
- The base has no free joint (160 hinges), so the base-class settle, height label and fall terminations need a
  fixed-base variant.
- A raised-arm `hold` needs a 2–3-wide tension action (K8); not planned.

## 8. PR sequence

| # | PR | Lands by | Size (days, estimates) |
|---|---|---|---|
| 0 | This plan and decision rows D-D81 and D-D82 | maintainer review | 0.5 |
| R1 | Refusals for the old names, no name moving (§3.1) | maintainer review | 1 |
| R2 | Labels, stage ids, configs, folders, gate kinds, display names; calibrations restamped; snapshot and catalog regenerated. Merges once the running sessions have finished | maintainer review | 3–4 |
| R3 | Report schema ids, artifact file names, `[curriculum]` keys | maintainer review | 2–3 |
| R4 | Module, class and function names; any plant whose fingerprint moves re-versioned | green CI | 2–4 |
| 1 | Land-neutral notebook prep: cell 13 `BASELINE_STAGE = CHAIN[0].reference` (`stage_manifest.py:190-198`; `zero_action_baseline.preflight` takes `int \| str`), cell 6 resolves `BEHAVIOR` before the storage cell writes, `behavior_roles.py`, `legged_model_ids()`; land behaviour and fingerprints unchanged | green CI | 1 |
| 2 | Swimmer physics in `examples/` (§5, before registration) | green CI | 1–2 |
| 3 | Plant contract: `finned-swimmer-heading-free/v1`, `fin-stroke-generator/v1`; `python -m environments.shared.plant_contract --check` unchanged for the eight land models | green CI | 2 |
| 4 | Register the swimmer: move the model and strokes, env subclass, `plant_versions` entry, manifest, `stages.toml` with one `locomote` node gated `none/v1`, notebook dropdowns, per-model test rows, CI paths, and a guard for the command-line curriculum on a manifest with no legacy-numbered stages (today an `IndexError`, `train_base.py:3281-3282`). Screens start here | green CI | 3–5 |
| 5 | The `swim` profile (§4.4) | green CI | 4–6 |
| 6 | Added mass (S1/S4) and re-baselines; certification can start | green CI | 3–5 |
| 7 | Docs and website: aquatic guide, recipes page, a CONTRIBUTING step for swimmers, catalog and model page | green CI | 1–2 |
| 8 | Compute: a quick test, then a 1–3M-decision screen to size the PPO budget | — | compute |

PR 2 touches only `examples/` and no renamed name, so it can land any time after PR 0. PR 1 and PR 3 onward follow R4,
so every line they add uses the new names (decision 17). About 10–14 days to the first screen and 15–23 to a certifiable
`locomote` for the swimmer, after the rename (whose sizes are estimates from its survey: R2 alone is about 3,000 changed
lines in about 225 files; R3 and R4 were not measured).

## 9. Not determined

- PPO's sample budget and reward design for `locomote` on the swimmer; the scripted controller reads privileged
  state.
- The plant contract and notebook path end to end for a swimmer (the prototype used a placeholder action mapping
  and no `plant_versions` entry).
- Publishing, verification, catalog renderers and the website for a model whose only stage has no legacy number.
- Whether the reverse stroke and the counter-stroke turn survive a complete added-mass model.
- The gap between the marine report's −1.02° pitch at 60 s and the review's −1.9°.
- Colab throughput with more than one environment.
- The swimmer's `recover` design.
- Biology: neither fossil preserves locomotion; fin-swimming and hovering for *Nanaimoteuthis* are inferred from
  living cirrates, and whether *Keuppia* had fins is undetermined.
