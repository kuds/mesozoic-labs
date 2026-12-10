# Compsognathus push-recovery calibration

This extension makes the anatomical and robot models runnable through the
SB3 notebook's opt-in recover stage. It calibrates finite horizontal pushes
and a physical recovery judge separately for the two plants. It does not
establish that a trained policy has learned recovery, and it makes no hardware
claim. The robot's head and tail remain fixed and unpowered.

## Current profiles: anatomical physics r4, robot physics r2

The prey removal (`configs/plant_versions.toml` note 24, decision D-D59) left both plants' dynamics
bit-identical, but it took the prey placement draws and the state-inert height-jitter draw out of
the reset. The push schedule is drawn after them, so every seeded push schedule moved, and the
profiles recorded `recovery_env_kwargs` that named the removed target and height-jitter arguments.
A restamp cannot cover that (the task and the draw stream changed), so both profiles were
**re-measured** with the same script, rule and seed blocks:

```bash
python -m environments.shared.scripts.calibrate_recovery --species compsognathus_longipes \
  --embodiment anatomical --output recovery_anatomical.json --screen-workers 2
python -m environments.shared.scripts.calibrate_recovery --species compsognathus_longipes \
  --embodiment robot --output recovery_robot.json --screen-workers 2
```

Each profile was then assembled from its measurement (see "Assembling the profile" below);
`python -m environments.shared.scripts.assemble_recovery_profile --check` re-assembles both
committed profiles from the measurements they name, byte for byte.

The quiet nulls and their safe sets are unchanged (the quiet episodes are unpushed, and their reset
states are the same), and so is the selected multiple on both models: 1.2 times capture velocity,
1.187 N for 0.20 s on the anatomical pelvis and 2.352 N on the robot's core.

| Fixed-command panel | Anatomical r4 (r3) | Robot r2 (r1) |
|---|---:|---:|
| Selection at 1.2, zero-command successes / full horizon (of 32) | 6 / 15 (4 / 16) | 11 / 17 (12 / 21) |
| Held-out zero-command successes / full horizon (of 40) | 4 / 12 (6 / 17) | 14 / 22 (7 / 20) |
| Held-out fixed-brace successes / full horizon (of 40) | 4 / 12 (6 / 18) | 21 / 39 (15 / 40) |
| Stress (1.25 x, 1.9 s) zero-command / fixed-brace successes (of 40) | 0 / 0 (0 / 0) | 3 / 4 (1 / 1) |

The re-measured profiles carried no `restamp_history` until the D-D82 restamp (below): the robot's Phase C
restamp and D-D33 identity migration (below) describe its earlier profile. Their `calibration_id`s end in `-2026-11-v4`
(anatomical) and `-2026-11-v2` (robot), and their measurements are
[data/recovery_calibration_anatomical_r4.json.gz](data/recovery_calibration_anatomical_r4.json.gz) and
[data/recovery_calibration_robot_r2.json.gz](data/recovery_calibration_robot_r2.json.gz), each with its
uncompressed digest in `provenance.measurement_uncompressed_sha256`; their recorded source hashes
(`provenance.source_sha256`) are those of the files measured, and each edit of a recorded source since is
explained, with why the measured task is unchanged, by the test that pins it
(`environments/shared/tests/test_assemble_recovery_profile.py`), D-D82's rename of `stance.toml` to
`hold.toml` and its edits of comment, docstring and string tokens among them (below). The profile bytes
changed, so every recover-gate freeze made before this revision is refused by the frozen identity check.

## Anatomical physics r3

Changing the feet, body mass distribution and ankle stiffness changed the response to a horizontal push.
The r3 calibration used eight quiet starts to establish its standing reference, 32 independent starts per
candidate to select the disturbance, and 40 held-out starts per controller. The first qualifying pulse was
1.2 times the capture velocity, or 1.187 N for 0.20 s. In the held-out panel, both the zero-command and fixed-brace
controllers recovered on 6/40 episodes. They completed the episode on 17/40 and 18/40, respectively. At 1.5 times
capture velocity, both recovered on 0/40. These are fixed-controller results. The physical model also has a
separate [static equilibrium audit](ANATOMY_AND_BALANCE.md#static-balance-on-a-level-floor).
[Full r3 recovery evidence](data/recovery_calibration_anatomical_r3.json.gz) · [Current anatomical profile](../../configs/compsognathus_longipes/anatomical/recovery_calibration.json)

The historical calibration records below refer to the earlier anatomy and the Rev B robot.

## What is implemented

- Both environments expose the shared deterministic push scheduler. Pushes
  remain disabled in the hold and locomote stages.
- Each manifest inserts semantic `recover` after `hold`; legacy stages 1,
  2, and 3 retain their meanings. The recover stage remains a non-advancing pilot.
- The recover stage mirrors the hold stage's environment except for five disturbance
  settings. PPO uses the revised small-update recipe, a 3M-step experimental
  allowance, entropy decay to zero over 2M steps, and 100k-step transition
  warm-up. SAC retains its configured optimizer and notebook transition behavior.
- The notebook supports PPO and SAC checkpoint inference, freezes the null
  comparisons before the recover stage trains, and saves per-episode and per-shove
  CSV evidence for the nulls and the evaluated policy.
- Each model uses its own calibration JSON,
  `configs/<species>/<embodiment>/recovery_calibration.json`. The frozen evaluation
  identity includes the measured height reference, safe set, control clock,
  and profile hash. A changed plant, task, or profile requires recalibration;
  missing or inconsistent evidence refuses a verdict.

### Interface-only restamp (Phase C)

One exception to "a changed plant requires recalibration" was recorded in
both calibration files, and the robot's carried it until its physics r2
re-measurement (above). The Phase C interface revision
(`BEHAVIOR_RECIPES_PLAN.md` §4.6, `plant_versions.toml` note 12) appended a
3-dim body-relative command segment to every species observation and moved
each plant's `policy_interface_sha256`, and with it every stage's
`task_sha256` — but nothing the calibration measured: the fixed-command
nulls never read the observation, and the seeded reset draw stream is
byte-identical (pinned by
`environments/shared/tests/fixtures/phase_c_reset_golden.json`, captured at
the pre-bump commit and replayed by `test_phase_c_interface.py`). The two
profiles were therefore **restamped**, not re-measured, by
`environments/shared/scripts/restamp_recovery_calibration.py`: it rewrites
`plant_identity` and `task_sha256` and appends a `restamp_history` entry
(`restamped_at_commit`, the previous policy-interface revision and hash, the
previous task hash, and the reason — the Phase C justification by default;
a later interface-only revision that reuses the tool passes its own
`--reason`). The tool refuses a changed `recovery_env_kwargs` or a changed
`physics_sha256` — either needs a real recalibration — and a second run is
a byte no-op. Because the profile bytes
changed, `profile_sha256` moved: every compsognathus recovery freeze
(`gate_resolution.json`) made before this revision is refused by the frozen
identity check and must be re-frozen from the restamped profile.

### Physics r2 re-measurement (anatomical, D-D26)

Anatomical physics r2 (`plant_versions.toml` note 15) moved the plant, which
is exactly what a restamp refuses, so the anatomical profile was
**re-measured**: the same script, rule and seed blocks on the r2 model, with
the stance `[env]` that now carries the stance-quality reward terms (rewards
do not change the fixed-command trajectories the calibration rolls). The
re-measured profile records no `restamp_history`, and its
`calibration_id` ends in `-v2`. The r2 feet widen the home contact AABB
margin from 0.0196 m to 0.0293 m, so every multiple pushes 1.5 times harder
than on r1, and the toe armature (note 15 e) lets the zero-command null ride
out more of each push: of the 32 selection episodes it succeeds on 32, 20, 6
and 2 at 1.1, 1.2, 1.3 and 1.4, so the selection rule now picks 1.30 (r1:
1.32), a 1.250 N pulse (r1: 0.848 N); without the armature it picked 1.20
(28, 13, 5 and 2). The script, as it was then, measured both models in one run, and the robot
reproduced its profile exactly: the same selection, safe set, height
reference and every episode and shove row, but for 81 of its 45,121 recorded
values, episode reward sums that differ in the last bit because the original
run used numpy 2.3.5 (the unchanged code reproduces this run's bits on this
machine). Every anatomical recovery freeze made before the re-measurement is
refused by the frozen identity check, as after the restamp. The recovery task
inherits the stance-quality terms through `extends`, and they fit this
schedule: zero action under it (seeds 7042–7081, 25/40 full horizon, as in
the held-out null) keeps 0.971 of the quiet statue's per-step reward on the
same seeds, and the terms take 0.104 of the 0.134 per step it loses (flatness
0.039, coverage 0.038, bilateral 0.015, alive 0.006, width 0.005), for the
pads and digits a push rocks off the floor
(`configs/compsognathus_longipes/anatomical/recovery.toml`). The recorded source hashes
(`provenance.source_sha256`) matched the committed files.

### Identity migration (D-D33)

Decision D-D33 renamed the species to `compsognathus_longipes` and made the
two models its `anatomical` and `robot` embodiments, which moved no physics
digest and no recovery `[env]`. Both profiles were therefore migrated in
place, identity only, by
`python -m environments.shared.scripts.restamp_recovery_calibration --migrate-identity`:
schema v2 with `species` and `embodiment`, the current plant identity and
task hashes, and the renamed `calibration_id`
(`compsognathus_longipes-anatomical-fixed-command-recovery-2026-10-v2` and
`compsognathus_longipes-robot-fixed-command-recovery-2026-09-v1`), with the
recorded schema, species and `calibration_id` kept in `restamp_history`. The
tool refuses a changed physics digest or a changed recovery `[env]`, and a
second run is a byte no-op. `provenance.measurement_artifact` points to the
measurement at its current path, whose recorded content, source paths and
source hashes are those of the layout before D-D33. The profile bytes
changed, so every recovery freeze made before the migration is refused.

### Restamp (D-D82)

Decision D-D82 renamed the stage `recovery` to `recover` (`recover.toml`) and its gate kind
`recovery_quality/v1` to `recover_quality/v1`. That moved both profiles' `task_sha256` (the recover stage's
id enters its task fingerprint) and the gate kind their `capability_spec` records. It moved no physics digest
and no push schedule. Both profiles were therefore **restamped**, not re-measured (decision 29 of the marine
plan, D-C2's precedent):

1. `capability_spec.gate_kind` was rewritten to `recover_quality/v1`.
2. `python -m environments.shared.scripts.restamp_recovery_calibration --reason "…"` was run, which moved
   `task_sha256` and recorded the reason in `restamp_history`: the stage id moved the task digest with the
   task otherwise unchanged, and the gate kind is the same gate under its new name, thresholds unchanged.

The quiet nulls, safe sets, selected multiple and every measured number are unchanged. The same change
renamed the recorded `configs/compsognathus_longipes/<embodiment>/stance.toml` to `hold.toml` (its
`[stage] name` and `gate_kind` renamed, its `[env]` unchanged) and edited comment, docstring and string
tokens of recorded sources; the measured task is unchanged, and the test that pins them explains each one.
The profile bytes changed, so every recover-gate freeze made before the restamp is refused.

## Disturbance definition

The existing shared scheduler derives a nominal capture-velocity scale:

\[
v_c=r\sqrt{g/h},\qquad J=\alpha m v_c,\qquad F=J/T.
\]

Here `m` is the root subtree mass, `h` is its home-keyframe center-of-mass
height, and `r` is the minimum side margin to the axis-aligned bounding box
of home floor contacts. This is an approximate inverted-pendulum scaling;
it is not an exact convex-hull margin or a guaranteed recoverability limit.
The same multiple can have different measured difficulty on the two models.
The capture-point assumptions and the distinction between ankle, momentum,
and stepping responses are discussed in [Stephens (2007), Eq. 4](https://www.cs.cmu.edu/~bstephe1/papers/humanoids07.pdf).

The force acts at a massive body's center of mass, which need not be the
whole animal's center of mass. The anatomical model uses its pelvis. The
robot's free-root pelvis is a massless frame, so the scheduler uses the
heaviest massive body rigidly welded to it: the core, at a nominal height
of 0.288 m. The previous massless-root inertial point was 0.15 m higher and
produced an artificial tipping lever. The robot was recalibrated after this
correction. Massive-root species, including Tyrannosaurus rex, retain their
previous target and trajectories. Contact and position-servo forces act during
the pulse, so `J/m` is a nominal free-body velocity increment, not the
measured velocity after a shove. See the [MuJoCo applied-force documentation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html).

Both plants use a 0.02-second control step. The 0.20-second force pulse is
exactly ten control steps, avoiding rounding-induced impulse errors. Pushes
are horizontal with seeded random directions and a 2.0-second interval with
requested 0.25-second jitter (quantized to 12 steps, or 0.24 seconds).
Dynamics tests verify the force at every physics substep,
its integrated impulse, and clearing outside the scheduled window.

## Calibration and qualification are separate

The calibration script first measures quiet fixed-command trajectories,
then screens push strengths using a separate seed block. It freezes a
selected setting before evaluating fresh held-out seeds. Publication seeds
3042–3081 are reserved for the later trained-policy gate. Pairing initial
states and disturbances across controllers reduces uncontrolled variation;
separating selection from evaluation prevents choosing a setting on its own
reported holdout. This follows the experiment-design principles in
[Patterson et al. (2024), sections 4.2 and 4.4](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf).

Zero action commands the authored home pose through position servos. It is
a fixed-command **PD control baseline**, not an unpowered robot. A second
fixed brace tests whether a modest static pose change explains the result.
These controls calibrate task difficulty and a feasible reference posture;
they do not replace an evaluation of a learned hold or recover policy.

The initial safe-set thresholds combine measured quiet variation with
explicit engineering tolerance floors. They are provisional physical
acceptance criteria, not estimates of a learned policy's capability. The
full profile, quiet quantiles, force sweep, selected-controller outcomes,
and holdout measurements are recorded with the executable calibration.

## Measured physical calibration (history: anatomical r2, robot r1)

This section is history: it records the anatomical physics r2 and robot
physics r1 calibration, which no committed profile uses; the current
profiles are at the top. The completed run
contains **1,056 episodes, 625,106 control steps, and 5,351 judged
shoves** across quiet measurements, strength selection, and
held-out nominal/stress panels (the anatomical column on physics r2; the r1
run's values follow in parentheses). Each selected strength was screened on
32 seeds before the separate 40-seed holdout was evaluated.

| Quantity | Anatomical Compsognathus | Robot Compsognathus |
|---|---:|---:|
| Simulated mass | 1.0000 kg | 1.5856 kg |
| Home subtree COM height | 0.22841 m (0.22835) | 0.19633 m |
| Home contact AABB margin | 0.02935 m (0.01960) | 0.03497 m |
| Selected capture-velocity multiple | 1.30 (1.32) | 1.20 |
| Push force, for 0.20 s | 1.25012 N (0.84809) | 2.35151 N |
| Nominal impulse | 0.25002 N s (0.16962) | 0.47030 N s |
| Force application body | Pelvis | Core |
| Measured root-height reference | 0.24447 m (0.24447) | 0.21806 m |
| Selection zero-command episode successes | 6/32 (13/32) | 12/32 |
| Held-out zero-command episode successes | 15/40 (27/40) | 7/40 |
| Held-out small fixed-brace episode successes | 15/40 (31/40) | 15/40 |
| Held-out zero-command full-horizon survival | 25/40 (28/40) | 20/40 |
| Held-out small fixed-brace full-horizon survival | 25/40 (32/40) | 40/40 |
| Stress zero-command / fixed-brace successes | 0/40 / 0/40 (1/40 / 3/40) | 1/40 / 1/40 |

The calibration brace commands +0.005 at both hip-pitch actuators and
−0.005 at both ankle-pitch actuators, with all other actions zero. It is a
predefined small static offset, separate from the stance-derived brace that
will be frozen from the user's actual checkpoint. The stress panel uses
1.25 times the selected force and a 1.9-second interval. The brace is
defined in action, not in joint angle, so on the anatomical policy interface
r3 (`home-keyframe-residual-softcubic/v1`, D-D26) its ±0.005 is shaped to
b = 0.1 × 0.005 + 0.9 × 0.005³ ≈ 0.0005 before the span: it moves the hip
pitch targets 0.35 mrad and the ankle targets 0.33 mrad from home, a tenth
of the 3.5 and 3.3 mrad it moved them on r1's linear residual (the action
that would reproduce r1's offset is about 0.049). The anatomical fixed-brace
null of the re-measured profile is therefore nearly the zero-command null
(held out it succeeds on 15 and reaches the horizon on 25 of 40, as the
zero-command null does), and its r1 and r2 brace rows above are not the same
controller; the robot keeps the linear residual and its brace. The brace
stays defined in action because selection reads only the zero-command null
and a joint-space brace would change the shared calibration script and the
robot's provenance.

Both quiet controllers survived all eight seeds per model and occupied the
safe set throughout the measured post-settle samples. The selected safe-set
tolerances are height error ≤0.005 m, tilt ≤0.08 rad, and planar speed
≤0.08 m/s. All three came from the declared engineering floors rather than
the smaller measured quiet p99.9 variation. The height reference is a
settled root position, distinct from the subtree COM used for force scaling.

The anatomical holdout was easier than its selection panel, so the selected
force is not a precise estimate of a 50% failure threshold. Its fixed-command
baselines remain strong; beating both frozen nulls is essential to show a
control benefit. The robot's small brace survived every nominal episode but
recovered every shove in only 15 of 40, demonstrating why survival alone
does not qualify recovery. Neither result measures a learned policy.

Seed blocks are disjoint: quiet 1042–1049, selection 2042–2073, nominal
holdout 7042–7081, and stress 8042–8081. The future learned-stance brace uses
6042–6045; publication seeds 3042–3081 were not used in physical calibration.

## Pre-registered pilot targets

An episode succeeds only if it reaches the full horizon and every judged
shove recovers: re-enter the physical safe set within 40 control steps
(0.8 seconds) after pulse end and remain there for 20 consecutive steps
(0.4 seconds). A full-horizon episode without any judged shove cannot
qualify. The safe set checks root height relative to a fixed measured
reference, tilt, and planar speed. Per-step bilateral force is not required;
foot support is still measured and body-floor contact terminates an episode.

The initial targets are explicit engineering choices for a pilot:

| Criterion | Target |
|---|---:|
| Registered policy/null panel | 40 episodes, seeds 3042–3081 |
| One-sided 95% lower bound on episode success | At least 0.50 |
| One-sided 95% lower bound on paired success improvement over each required null | At least 0.10 |

The first condition requires at least 26 successes out of 40; the paired
condition can demand more, depending on which episodes the null succeeds on.
These targets have not been demonstrated by a trained Compsognathus policy.
They are not copied from Tyrannosaurus rex's measured 0.30/0.20 thresholds.
Both zero command and the frozen hold-derived brace are required paired
comparisons for Compsognathus. A fixed pose that merely beats zero command
cannot pass by matching the brace; the policy must improve on both.
The historical Tyrannosaurus rex gate retains its original single-null rule.

## Running the pilot

1. Use this revision in a fresh SB3 notebook runtime and set
   `SPECIES = "compsognathus_longipes"` and `EMBODIMENT` to `anatomical` or
   `robot`.
2. Train or load a passing hold policy first. Preserve its policy and matching
   VecNormalize checkpoint. Balance unit tests alone do not satisfy this step.
   Newly exposed, implicitly disabled push defaults preserve the exact task
   identity of existing Compsognathus quiet-stage checkpoints; changed task
   settings still refuse same-stage resume.
   Brace extraction requires the source policy to survive each two-second
   quiet reference rollout and occupy the safe set for at least 95% of
   samples after the one-second settling period. A mismatch stops before
   the recover stage trains and requires revisiting the reference calibration.
3. Set `BEHAVIOR = "recover"` in the SB3 notebook's configuration cell
   (`"stand"` before decision D-D35 of 2026-10-16, which gave the recover stage
   its own label; `"hold"` trains the hold alone, and `"stance"`, its label
   until decision D-D82, and `"stand"`, until decision D-D38 of 2026-10-18, are
   refused naming `"hold"`). The chain loop trains hold → recover (a certified
   hold in `RUN_DIR` or `TRUNK_FROM` is reused rather than retrained), freezes
   the same-task null panels before the recover stage trains, trains from the
   hold handoff, rolls the selected recover checkpoint over that frozen panel,
   and enforces the recover verdict (decision D-A11).
4. Inspect the gate verdict, episode/shove CSVs, and video together. A short
   smoke run may fail; it is not a qualification experiment. Repeat full runs
   with additional training seeds and evaluate different shove magnitudes
   and timing before claiming robustness outside the declared schedule.

The recover stage's results join the run bundle. The locomote stage still
starts from the hold; this pilot does not automatically replace its starting
checkpoint. If the hold policy cannot occupy the measured reference posture,
revisit the calibration before training the recover stage, and freeze a new
experiment rather than changing the judge after seeing the recover stage's
results.

## Reproduction and validation

The calibration script and measurements live in
`environments/shared/scripts/calibrate_recovery.py` and
`data/recovery_calibration_anatomical_r4.json.gz` and
`data/recovery_calibration_robot_r2.json.gz` (the earlier measurements,
`data/recovery_calibration_anatomical_r3.json.gz` and
`data/recovery_calibration_v1.json`, stay as recorded).
The runtime profiles are in `configs/compsognathus_longipes/anatomical/recovery_calibration.json`
and `configs/compsognathus_longipes/robot/recovery_calibration.json`.

From the repository root, with the training dependencies installed:

```bash
python -m environments.shared.scripts.calibrate_recovery \
  --species compsognathus_longipes --embodiment anatomical \
  --output /tmp/recovery_calibration_anatomical.json
```

The tool measures one model per run (`--embodiment robot` for the robot) and
serves any model whose stage graph has a recover stage. The committed
`data/recovery_calibration_v1.json` holds both models' rows from one run of
the tool as it was before decision D-D33, and stays as recorded.

The artifact records dependency versions and hashes of the calibration and
physics sources, with all episode and shove rows. Its working-tree head
identifies the parent commit; source hashes identify the measured uncommitted
implementation included in this change. A zero-second recorded re-entry
delay means the first judged sample after the pulse already met the safe
set, not instantaneous physical recovery.

Validation includes actual force/impulse tests, default-behavior regressions,
PPO/SAC hold-to-recover updates and checkpoint reloads, notebook execution,
and refusal of missing, stale, tampered, or undersized calibration evidence.
Full training and trained-policy qualification remain future experiments.

### Assembling the profile

`environments/shared/scripts/assemble_recovery_profile.py` turns a measurement
into the runtime profile, by the rule both current profiles (and the anatomical
r3 one) were built with: the quiet calibration's height reference and safe set;
the selected multiple, which must be the first one meeting the selection rule
and must already be the recover stage's `perturbation_capture_velocity_multiple`;
the push and control step of the zero-command held-out panel at that multiple;
the recover stage's committed `[env]` block and pre-registered
`capability_spec`; the current plant identity and recover task fingerprint
(the measurement's recorded MJCF hash must equal the file's); and the seed
ranges, nominal recovery and dwell times and the measurement's uncompressed
digest in `provenance`. Its module docstring lists every field.

```bash
python -m environments.shared.scripts.assemble_recovery_profile \
  --species compsognathus_longipes --embodiment anatomical \
  --measurement /tmp/recovery_calibration_anatomical.json \
  --artifact recovery_calibration_anatomical_r5.json.gz \
  --calibration-id compsognathus_longipes-anatomical-fixed-command-recovery-<yyyy-mm>-v5
python -m environments.shared.scripts.assemble_recovery_profile --check
```

The first command keeps the measurement as
`data/recovery_calibration_anatomical_r5.json.gz` (gzip, mtime 0; an existing
file of that name with other content is refused) and replaces the committed
profile, without a `restamp_history`. Name a new `--artifact` and a new
`--calibration-id` for every measurement: earlier measurements stay as
recorded, and the frozen identity check refuses every recover-gate freeze made
from the old profile, whose bytes changed. `--check` exits non-zero when a
committed profile no longer re-assembles from its measurement: wherever
`load_recovery_calibration` would refuse it (a changed plant, task or
recover `[env]`), and wherever it was edited by hand.

This check is stricter than the loader in one place: it compares the
measurement's recorded MJCF bytes, while a restamp accepts any revision whose
`physics_sha256` is unchanged. A restamp that changes the MJCF's bytes but not
its physics therefore needs a re-measurement (or a change to the check) before
`--check` passes again.
