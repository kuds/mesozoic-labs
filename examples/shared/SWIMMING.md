# Training the free swimmers

[*Nanaimoteuthis haggarti*](../nanaimoteuthis_haggarti/README.md) and
[*Keuppia levante*](../keuppia_levante/OPEN_WATER.md) both swim in still seawater.
Each has a free mantle, flexible appendages, a small net weight and a model of the
water accelerated with the body. Forces act on the animal through its own actuators.
The screens below are experiments. A pass does not confer curriculum certification.

For a managed cloud run with the same defaults, see
[Google Cloud Batch](../../deploy/batch/README.md#run-a-swimmer).

## Run a screen

1. In section 2 of the [SB3 notebook](../../notebooks/sb3_training.ipynb),
   choose `nanaimoteuthis_haggarti` or `keuppia_levante` for `SPECIES` and `anatomical`
   for `EMBODIMENT`. Set `BEHAVIOR` to `hold`, `locomote`, `follow_direction` or `recover`.
2. Check `SEED` and `USE_GOOGLE_DRIVE`. Keep `MODE = "train"` and `ALGORITHM = "ppo"`.
   Set `TOTAL_TIMESTEPS = 5120` for one PPO update. Leaving it blank requests
   **11,000,000 steps** for Hold, which can take hours, or 5,120 steps for the
   other behaviors. Each [training step](../../docs/SB3_TRAINING.md#advanced-settings) is one
   control decision. To evaluate a trusted checkpoint without training, set
   `CHECKPOINT_PATH` to its absolute path and `TOTAL_TIMESTEPS` to zero.
   `CHECKPOINT_EVERY` defaults to 16,384 training steps. Set it to zero to
   skip intermediate saves. `EVAL_WORKERS` controls parallel evaluation starts.
3. Select **Runtime → Run all**. The notebook displays the report and saves the run under
   `logs/marine/<species>/<behavior>/`. With Drive enabled, the logs are in
   `MyDrive/mesozoic-labs/logs/`.

To reopen saved results without training or evaluating again, select the same model and
behavior, set `MODE = "view"` and paste the absolute path of the timestamped run directory
into `REPORT_DIR`. Select **Run all**.

Run the same session from the repository root with the training extra installed.
This example trains one PPO update and screens the policy on a right turn while
ascending and a left turn while descending.

```bash
python -m pip install -c constraints.txt -e ".[train]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m environments.shared.train --species keuppia_levante --embodiment anatomical run \
    --behavior follow_direction --total-timesteps 5120 --seed 42 \
    --eval-seeds "9001 8006" --eval-workers 2 --record-forces
```

`run` uses the notebook's directory layout. Append `--mode preflight` to check
the settings and model without training. To choose a fresh output directory
yourself, invoke the swimmer trainer directly.

```bash
python -m examples.shared.train_marine keuppia_levante \
    --behavior follow_direction --timesteps 5120 --seed 42 \
    --eval-seeds 9001 8006 --workers 2 --record-forces \
    --output /tmp/keuppia-turns
```

The command line and notebook use the same defaults for both swimmers.
Hold uses the species' TOML budget of 11,000,000 steps. The other three
behaviors use one PPO rollout of 5,120 decisions (51.2 simulated seconds).
PPO rounds training and save thresholds up to whole rollouts. The default
16,384-step interval first saves at 20,480 steps if training continues.
Screens use two evaluation workers and record forces by default. Use
`--checkpoint-every 0` for a final screen only or `--no-record-forces` to skip
force measurements. To run the starts in sequence, use `--eval-workers 1` with
`run` or `--workers 1` with the direct trainer. The separate
command-line heading pilot still defaults to 4,096 steps with force recording off.

Substitute `nanaimoteuthis_haggarti` for the fin swimmer. To test both ascent
and descent on each turn direction, use `--eval-seeds "9001 8006 1 2"` with
`run`. Omit the quotes with the direct trainer. Seed 1 adds a right dive and
seed 2 a left climb.

To evaluate a trusted checkpoint on the same behavior without training, use
`--checkpoint-path /path/to/model.zip --total-timesteps 0` with `run` or
`--checkpoint /path/to/model.zip --timesteps 0` with the direct trainer.
For additional training, supply a positive number of new decisions. The
trainer and notebook preflight require the archive’s
`marine_species` and `marine_behavior` tags and a complete `marine.plant/v1`
fingerprint. To use an archive that predates these records, open the original
revision or start a fresh run.

A Hold checkpoint can initialize another behavior of the same animal. Hold never
varied its three command inputs, so for `locomote` and `follow_direction` the
warm start zeroes the weights and optimizer moments that read them. The new
policy starts with Hold's actions under every command. Older
horizontal-only `follow_direction` checkpoints used a different command layout.
Start a new 3D run from Hold or from scratch. Training uses 2 ms physics steps.
Every screen reloads a checkpoint and compares its deterministic actions with
neutral controls on matched starts at 2 ms and 1 ms.
The observations and subsequent policy actions depend on each integration.

Each checkpoint records the fingerprint of the plant it trained on, and
`settings.json` and `screen.json` record it too. The fingerprint digests the
compiled 2 ms operating arrays, including every `opt` field, masses, inertias, buoyancy,
`geom_fluid`, actuator gains, biases and ranges, joint and DOF parameters,
tendons and sites such as *Keuppia*'s jet lines. Each float is rounded to 12
significant digits, and roundoff residues below 1e-12 of an array's largest
entry count as zero, so Colab and a local machine agree. For `geom_fluid` the
largest entry is taken per column, so *Keuppia*'s arm virtual inertias of about
1e-12 m⁵ still count beside coefficients of order one. It also digests the
code outside the compiled model: the added-mass solver, the map from an action
to the controls and that map's constants. The code is compared token by token,
so a change to comments, docstrings or formatting does not count. Continuing,
warm-starting or screening a checkpoint whose fingerprint differs stops with
the names of the changed arrays or code. Pass `--allow-plant-change`, or set
`ADVANCED = {"allow_plant_change": True}` in the notebook, to accept the change.
The override still requires a valid source fingerprint. It does not help with
*Nanaimoteuthis* checkpoints from before 2026-12-23, because 96 of their 124
inputs described arms in other places and in another order. Every `screen.json`
records the screened plant's fingerprint and the checkpoint's plant digest,
so an allowed change stays visible. The raw `hydrodynamics.py` hash and git commit
in the record are provenance only.

The neutral controls give the same result at every screen of a run. The first
screen stores each start's pair and its traces in `zero_cache/` in the run
directory, and later screens copy them. A run that continues or evaluates a
checkpoint also reads the cache of the run that saved it. An entry is used only
while the species, behavior, start, timesteps, decision interval, command
schema, force recording, plant fingerprint, MuJoCo and NumPy versions, machine
type, Python and C library versions and the bytes of every source file that
defines the rollout are unchanged. Otherwise the pair is simulated again. The
key omits the BLAS kernel OpenBLAS selects for each CPU, which can move the last
bits. After a Colab session resumes on a different CPU, a copied pair can differ
from a fresh one: by at most 2.3e-14 relative, with the same verdicts, in the
fin swimmer's pairs measured.
The key records those files as the screening process imported them. If the
checkout changes during a run, its later screens simulate the neutral pairs
again and store none. Deleting `zero_cache/` is always safe.

## What counts as success

Limits apply to the whole animal's center of mass and the tilt of the mantle.
The vertical reference is the initial height, except during a commanded climb
or dive. These are provisional engineering targets.

| Species | Vertical error | Horizontal drift at station | Tilt | Moving command |
| --- | ---: | ---: | ---: | ---: |
| *Nanaimoteuthis* | ±0.5 m | 5 m | 15° | 0.16–0.32 m/s |
| *Keuppia* | ±0.05 m | 0.2 m | 15° | 0.02–0.04 m/s |

*Nanaimoteuthis* got a [new body](../../docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md)
on 2026-12-23, and its commanded speeds rose with it from 0.135–0.27 m/s. The upper
limit is 93% of its speed at full fin amplitude, as before. No policy has trained on
this body yet, and no controller has held 0.32 m/s on most starts.

- **`hold`** keeps station with no requested heading for 10 s. Any excursion
  outside the station limits fails the trial, even if the swimmer later returns.
- **`locomote`** swims for 40 s. The bearing starts within ±0.10 rad of the
  initial heading. About 15% of starts request zero speed instead. Those must
  meet the station limits for the full 40 s. Use seed 4 to include a hover.
- **`follow_direction`** swims for 40 s along a fixed 3D direction. A start
  draws a bearing 5–12° left or right and an independent elevation 5–12° up
  or down. Seed 9001 requests a right turn and ascent. Seed 8006 requests a
  left turn and descent. At speed `v` and elevation `a`, the target horizontal
  speed is `v cos(a)` and the target vertical speed is `v sin(a)`. The depth
  limit applies to the difference from the requested height change
  `t × v sin(a)` at time `t`.
- **`recover`** keeps station for 40 s with a vertical push on the mantle
  from 2 to 3 s. The seeded upward or downward force equals body mass times
  0.18 m/s² for the fin swimmer or 0.018 m/s² for *Keuppia*. The station limits
  apply through 2 s and again from 10 s to the end. The intervening grace period
  allows the animal to return under its own power.

The Recover report distinguishes staying in bounds throughout the push and grace
period (`held`) from leaving and returning by 10 s (`returned`). It also records
an earlier station violation, an incomplete window or a miss at 10 s. Peak depth
error uses completed decisions after 2 s through 10 s. Return time runs from the
end of the push to the first sample that stays in bounds through 10 s, with zero
for an earlier return. A later miss still fails the full trial. The same measures
appear in `episodes.csv` and `pairs.csv` for the policy and neutral controller.

Moving trials must keep depth and tilt within limits throughout. At each decision
from second 10 onward the heading must be within 3° of the command, speed along
the requested bearing within 20% of target speed and lateral speed within 20% of
target speed in either direction. For 3D commands, the speed along the
direction includes the vertical component. The absolute error in vertical
speed must also stay within 5% of the requested total speed. Speeds come from
center-of-mass displacements over the trailing two seconds.
The heading error is target minus actual bearing,
positive to the left. On a zero command the heading error is masked.

Each decision lasts 10 ms (100 Hz). A tilt above 60°, a vertical error beyond four
times the depth limit or a physics failure always stops the episode early. A
smaller miss leaves time to practice corrections. A good return can accompany a
failed screen.

## Commands and measurements

For 3D direction following, the final three policy inputs are normalized
horizontal forward speed, vertical speed divided by cruise speed and normalized
yaw rate. Positive vertical speed means upward. The vertical position observation
measures error relative to the moving target height. Other behaviors keep the
shared direction controller's forward speed, lateral speed and yaw rate inputs.
A turn uses a yaw-rate command capped at 0.03 rad/s. The preceding inputs
contain joint state, gravity, angular velocity, linear velocity and acceleration,
phase and position offsets.
The four outputs control independent fin amplitudes for *Nanaimoteuthis* and a
bounded three-axis jet plus differential tendon pull for *Keuppia*.
The fin policy chooses amplitudes every 10 ms. Stroke phase advances every 2 ms
(1 ms for reference trials). Changing amplitudes can still produce jumps at
decision boundaries. Older policies that held each hinge target for 100 ms
have a different control fingerprint. Use their original revision for replay.
Training requires a checkpoint recorded at the current control rate, even
with a plant override. Both species can earn up to 10 points per simulated
second. A hard stop costs 5 points and a physics fault costs 10 once.

For a repeatable simulator probe, pin a moving task's speed and relative bearing
at reset. A positive speed up to the species maximum and a bearing within ±15°
are accepted. For `follow_direction`, set `target_elevation_deg` within ±15°
to pin the climb or dive angle. Use 0 for a level swim. In `locomote`, passing
only a speed of zero requests a hover.

```python
from examples.shared.swimming import SwimmingEnv

with SwimmingEnv("keuppia_levante", "follow_direction") as env:
    obs, info = env.reset(
        seed=42,
        options={"target_speed_m_s": 0.03, "target_heading_deg": -6, "target_elevation_deg": 8},
    )
    print(info["heading_error_deg"], info["target_vertical_speed_m_s"], obs[-3:])
```

Start with `reports/summary.md` and `reports/report.png`. Compare `reports/pairs.csv`
against `reports/episodes.csv` to distinguish timestep sensitivity, first misses
and physics faults. Use `evaluation/policy-<seed>.png` for the motion, and
`reports/learning.png` for PPO updates when present. The fin Hold screen also has
[fin and stroke diagnostics](../nanaimoteuthis_haggarti/README.md#swimmer-reports).

On 3D runs, the motion chart compares each swimmer's horizontal and vertical
speeds and X, Y and Z displacements with dotted targets. The episode table
includes the mean absolute error in each speed component and the mean magnitude
of the 3D velocity error during scoring. A blank error means the trial ended
before scoring began. During training, `learning.csv` records those velocity
errors and the count of completed, scored decisions per rollout. `progress.json`
shows the latest update. `reports/latest_samples.csv` includes each target and
measurement at every completed decision. Rebuilding a direction report requires
the 3D command schema and all command components.

Report generation checks the saved decision clock, scoring schedule, limits,
peaks and first miss against each trial's samples. Only checkpoints evaluated
on the same species, task, plant, commands and starts can be compared.
`reports/checkpoints.csv` records both the evaluated plant (`plant_sha256`)
and the checkpoint's source plant (`checkpoint_plant_sha256`). A physics fault
in either controller excludes the checkpoint. Policy and neutral fault counts
are separate, and their sum appears as `physics_failures`. Ranking favors more
paired policy passes, then longer worst and mean times to the first miss.
Each start uses the earlier miss across the two timesteps. A pass contributes
the full horizon. Exact ties favor the earlier checkpoint.

After Hold selection, the trainer compares the selected policy and neutral
controls for 20 seconds on the same starts at both timesteps. See
`reports/hold_gate_probe_endurance.txt` and its JSON companion for peak
excursions and horizontal displacement since second 4. This separate
diagnostic cannot affect the 10-second ranking or certify a policy.

With `--record-forces`, water forces average the fluid and acceleration reaction
on the whole swimmer over each completed decision. Forward is along the requested
direction, including its elevation, or the initial heading at station. Buoyancy,
weight, jet thrust and any recovery push are separate. Forces are sampled before
integration. To check a small lift margin, compare both timesteps and the change
in whole-body momentum. The [force tests](../../environments/shared/tests/test_swimmer_forces.py)
bound the mismatch over a two-second maneuver for each animal.

Positive actuator work sums `max(0, force × actuator velocity) × timestep`
for each actuator before combining them. Mean positive power divides by elapsed time. This measures mechanical work on the animal and
excludes jet pumping losses and the energy carried off by the water.

### Actuator saturation

Saturation is diagnostic and never changes a reward or a screen verdict.
The CLI, notebook and reports use the same [measurements](swim_saturation.py).
For each share in `reports/episodes.csv`, replace `_share` with `_count` to
find the numerator. Reset poses and interrupted decisions do not contribute.

| Episode field | What counts | Denominator |
| --- | --- | --- |
| `<action>_saturated_share` | Absolute policy command of at least 0.99 | Completed decisions |
| `<joint>_force_cap_share` | Fin servo torque at or above 99.9% of the limit in magnitude | Physics substeps in completed decisions |
| `<joint>_force_cap_decision_share` | At least one substep at the servo cap | Completed decisions |
| `<motor>_force_command_saturated_share` | Absolute force command at or above 99.9% of that component's limit | Completed decisions |
| `jet_budget_saturated_share` | Resultant thrust at or above 99.9% of the shared 0.015 N budget | Completed decisions |
| `jet_clipped_share` | Requested thrust exceeded the budget and had to be rescaled | Completed decisions |

For *Nanaimoteuthis*, Hold records the servo measurements automatically. Use
`--record-forces` on the other tasks. At 2 ms (500 Hz), a servo that reaches
the cap on five substeps of one decision and none of the next contributes
5/10 substeps at cap and 1/2 decisions with a cap. At 1 ms (1,000 Hz), each
decision spans 10 substeps. Use `physics_substeps` and `decisions` for these
two denominators.

For *Keuppia*, the three tendon commands have individual 0.16 N limits.
All three jet components share one thrust budget. A request of
`[0.8, 0.8, 0, 0]` exhausts that budget without saturating either component.
The episode table includes mean and peak resultant thrust in newtons and as
fractions of the budget. `latest_samples.csv` records each force command in
newtons, resultant thrust, budget fraction and clipping flags for each
completed decision. Reports reconstruct commanded forces by applying
the plant's control map to the recorded actions without stepping the model.
If the saved control fingerprint is missing or differs, the report flags
these force metrics as unavailable.

`summary.json` ranks the latest policy's measured shares under `saturation`.
Means give each measured episode equal weight. `by_timestep` pools the counts
within each integration rate. The notebook and Markdown show the top three
nonzero shares per group and the combined jet budget. The episode ledger in
`training.csv` also measures completed decisions. `learning.csv` uses
all attempted decisions in each PPO rollout for the command measurements,
including any attempt interrupted by a physics fault.

Run `python -m examples.shared.swim_plant_report` to probe both plants in
still water for 5 s. This holds all four fin amplitudes at 0.8 or the forward
jet at 0.8 with arm bend oscillating at 1 Hz. The probe measures the actual
float32 commands and reports interrupted attempts separately from elapsed
time in completed decisions.

### Buoyancy and drag sensitivity

Run `python -m examples.shared.swim_sensitivity > sensitivity.csv` from a full
checkout. Each row uses the Hold environment for five seconds from reset 9001.
The probe pairs zero action with the same scripted actions as the saturation
probe at both 2 ms and 1 ms. It reports the first Hold limit crossed and
the last valid state. Intentional travel can cross the drift limit.

Each fresh model varies one assumption. The reference is `weight` ×1. Other
multipliers change the fraction of weight left in water to 0%, 0.025% or 0.1%.
Keuppia also gets a 0.5% stress case below its jet-only hover ceiling. The
drag cases scale the blunt and slender coefficients on the hull, arms or
fin blades by ±20%, keeping lift, angular drag and added mass fixed. These
are exploratory ranges. Neither swimmer has measured values for these inputs.

On 2026-12-23, reducing then increasing blade drag gave the new body of
*Nanaimoteuthis* 986 and 910 mm of horizontal displacement at 2 ms
(986 and 909 mm at 1 ms). Its earlier body gave 836 and 767 mm. Changing
arm drag gave *Keuppia* 192 and 173 mm at both resolutions. At 0.5% net
weight, *Keuppia* crossed the depth limit under zero action after 2.2 s and
the tilt limit with scripted thrust after 2.4 s. All 76 trials finished
without a physics fault. A single five-second start cannot establish
station keeping over the full trial.

The [short Hold experiments](../../docs/investigations/swimmer_hydrodynamics_2026_12/HOLD_PILOTS.md)
compare the two fin clocks and three Keuppia models after eight PPO updates.
Those runs used the earlier body of *Nanaimoteuthis*.
