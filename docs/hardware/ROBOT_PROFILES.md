# Add engineering reports for a robot

The shared SB3 trainer and continuous replay read one
`configs/<species>/robot/hardware.toml` per robot. Start with the
[Compsognathus servo profile](../../configs/compsognathus_longipes/robot/hardware.toml)
for a biped or the [Triceratops profile](../../configs/triceratops_horridus/robot/hardware.toml)
for a linkage example. These files supply reporting assumptions. The
environment still controls motor limits, joint travel, gains, damping and
spring stiffness. Changing a reference has no effect on actions, physics,
rewards, checkpoint ranking or certification.

## Check a profile before training

Run from the repository root or an installed wheel.

```bash
python -m environments.shared.scripts.validate_robot_hardware \
  --species triceratops_horridus --embodiment robot
```

Use `--profile path/to/proposed.toml` to test a candidate without replacing
the installed file. The command compiles the selected environment, checks
bindings and geometry and prints JSON. A zero exit means the declarations
match the model. Inspect the missing reference lists and exclusions before
using a value. The preflight does not test bench data or certify a build.

On the revision 2 Triceratops, expect 12 mapped drives, four unmodeled servo
axes and 14 estimated part loads, all without verified structural limits.
On revision 2 Compsognathus, expect 12 drives, no part mappings and no
continuous torque ratings. A 12 V servo rating does not establish the
continuous allowance at the configured 11.5 V supply.

## Onboard another model

1. Register its **robot** embodiment, MJCF, environment, foot support and
   stage configuration using the [model naming](../SPECIES_NAMING.md) and
   [plant identity](../PLANT_CONTRACT.md) conventions. For example, a future
   T. rex robot would use `configs/tyrannosaurus_rex/robot/`. The existing
   anatomical model is a separate plant. Adding a hardware file alone
   cannot register a robot.
2. Add `hardware.toml` beside `stages.toml`. Keep it out of the stage list.
   Match the integer physics revision in `configs/plant_versions.toml`.
   Choose a hardware revision identifying the actual build. Change it
   when motors, transmissions, mounting or other build assumptions change.
3. Map each simulated actuator by its exact name. Each supported actuator
   acts directly on a named hinge with MuJoCo gear 1 and no joint-level
   actuator-force clamp. The reporter cannot infer joint torque for tendon
   drives or other transmissions without another tested conversion.
4. Run preflight, a short robot stage in the SB3 notebook and a replay
   using the same model and task. Check the digest, affected drives,
   joint rows, exclusions and part coverage in the
   [training artifacts](../TRAINING_ARTIFACT_PRESENTATION.md#robot-drive-loads).
   The [two-drive fixture](../../environments/shared/tests/test_curriculum_robot_onboarding.py)
   exercises these interfaces with unfamiliar actuator names and order.

### Minimal example for a test model

These values are illustrative. Use the exact actuator and joint
names from the robot. A source, scenario and evidence status are required
even when no continuous or peak allowance is known.

```toml
schema = "mesozoic.robot-hardware/v1"
species = "fixture_biped"
embodiment = "robot"
physics_revision = 1
hardware_revision = "fixture-v1"
load_frame = "joint_output"
excluded_parts = ["plate"]

[rails]
main = 12.0

[components.servo]
rail = "main"
source = "Synthetic fixture"
status = "reference_only"
scenario = "test"

[drives]
eta = { joint = "pivot_a", component = "servo", limb = "l" }
zeta = { joint = "pivot_b", component = "servo", limb = "r", efficiency = 0.8 }

[spring_groups]
ankle = ["ferrule", "bridge"]
```

## Interpret the fields

- **Coverage.** Name intentional actuator gaps in `excluded_actuators`.
  Raw torque can still be measured there. Use `unmodeled_servo_saturation`
  for passive axes whose real servo loads are absent from simulation.
  List uninstrumented parts under `excluded_parts`. Unknown values are
  omitted. A missing limit never means zero load or unlimited capacity.
- **Drives.** Reuse component definitions by key. Set `limb` only when a
  foot label describes that drive. Optional `drive_turns_per_joint_turn`
  and `efficiency` both default to 1. The ratio starts at the geared
  module output. Never apply the internal gearbox a second time.
- **References.** Mark design assumptions `provisional` and nominal
  specifications `reference_only`. Use the field units shown in the
  shipped files. `continuous_output_nm` supports RMS comparisons.
  `motoring_rpm_nm` lists increasing speeds from zero with available
  geared output torque. No curve is extrapolated to braking or beyond
  its speed range. A bare `peak_output_nm` provides no timed margin.
  Put `joint_peak_envelope` on the individual drive binding. Each entry requires `duration_s`,
  `max_speed_rad_s`, `positive_nm` and `negative_nm`, the last two
  positive magnitudes at the joint. The full trace must fit an entry.
- **Power.** A rail gives the scenario voltage. An optional component
  `reference` table describes a phase RMS torque constant, line-to-line
  resistance and rated voltage and speed. Its copper estimate excludes
  other losses. Use `power_path = "discharge_only"` for reverse-blocking
  supplies. Use `"bidirectional"` only with a verified return path.
  Leave it absent when unknown. Installed temperature and pack estimates
  require independent [bench evidence](../reviews/ROBOT_BENCH.md).
- **Springs.** Each group names passive hinge springs. Replay with
  `--stiffness-scale 0.8 --spring-group ankle` changes only the disposable
  trial environment. The default group is `ankle`.
- **Parts.** Declare a source and geometry revision under `[mechanisms]`.
  Use `[[mechanisms.linkages]]` for a square 1:1 pushrod mechanism and
  `[[mechanisms.hinges]]` for a single hinge with measured post-constraint
  reactions. Other mechanisms need a reviewed calculation and tests.
  See [force and moment definitions](../reviews/ROBOT_PART_LOADS.md).
  Each `[[mechanisms.allowables]]` needs the exact part, geometry revision,
  load frame, load kind, unit (N or N·m), a positive limit and a source.
  Only a matching row with `verified = true` supplies peak headroom,
  computed as one minus the absolute peak divided by the limit. It says
  nothing about fatigue life.

## Changes, failures and calibration

The trainer takes one profile snapshot per stage. The replay takes one for
all scenarios. `hardware_digest` hashes the resolved contents, so whitespace
and comments have no effect. The digest identifies a snapshot in
`robot_hardware.json`. A resume with different hardware starts a separate
comparison in history. Earlier rows retain their original evidence.
Check that the installation matches before attaching this digest to
a measured bench bundle. A mismatched bundle leaves calibrated channels
unavailable.

Missing or invalid configurations warn during advisory evaluation.
Compatible raw measurements continue. A failed part calculation leaves
other probes running. An explicitly requested calibration or spring replay
requires a compatible profile. To troubleshoot, run preflight on the exact
file and inspect the first mismatch before comparing estimates.
