# Nanaimoteuthis haggarti in open water

This 8 m MuJoCo reference swims mantle-first from rest using four hinge actuators on two fins.
Both fins flap through the same angle. Rotating each blade about its second axis changes how it
meets the water during the stroke. Equal blade rotations propel the animal straight. Reducing
pitch amplitude on the inside fin to one quarter steers the animal toward that side.

Only lower jaws of this animal have been found. Its body follows living finned octopuses, enlarged
to 8 m, and was rebuilt on 2026-12-23. The [proportions review](../../docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md)
says what is known, what was wrong before and what changed. No policy has trained on this body yet.

[Animal profile](https://mesozoiclabs.com/animals/nanaimoteuthis_haggarti) · [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models)

[Compare the earlier and the present body](../../docs/media/nanaimoteuthis_haggarti-comparison.webp)

![Four synchronized fin trials with measured center-of-mass paths](swim.gif)

## How far does it swim?

Each trial begins in the same neutral pose at zero velocity and runs for six two-second strokes
in still water. One stroke period ramps the commands up smoothly. Forward and lateral distances
are whole-animal center-of-mass displacements projected onto the **starting** heading and its left
axis. Yaw is the change in mantle heading. The replay combines tracking cameras with a fixed map,
so sideways translation can be distinguished from a change of orientation.

| Script | Forward (m) | Lateral (m) | Yaw (degrees) | Peak vertical excursion (m) |
| --- | ---: | ---: | ---: | ---: |
| Fins held neutral | 0.000 | 0.000 | 0.00 | 0.166 |
| Straight | 2.542 | 0.000 | 0.00 | 0.130 |
| Left | 2.141 | +0.405 | +11.03 | 0.130 |
| Right | 2.141 | −0.405 | −11.03 | 0.130 |

The straight trial averaged 0.212 m/s including startup. Each turn continued through the second
half (another 5.52°). Repeating at 1 ms instead of 4 ms gave 2.538 m straight and ±11.05° of yaw.
With the fins still, the animal sinks 0.166 m. Two extra trials cancel the net weight to check
for spurious propulsion. With still fins it stays at rest. With straight strokes and fluid forces
disabled the center of mass moves at most 0.62 mm (0.15 mm at 1 ms).
[Machine-readable checks and input hashes](validation.json)

Contacts are switched off for every part, so the zero contacts in the record prove nothing. The hulls
of neighboring arms overlap at their bases by up to 0.12 m. With the fins working against each other
for 40 s, the outer sections of neighboring arms run up to 0.07 m into each other.

A straight stroke of the same amplitude, repeated for 40 s without feedback, tips the nose down and
leaves ±0.5 m of depth after 25 s, because the fins sit 0.10 m above the axis of the body. A
controller for longer swims has to correct the pitch.

The benchmark requires 2.28–2.76 m straight travel with positive second-half progress, less than
0.4 m of cross-track and vertical excursion and less than 10° of heading error. Each turn must
advance over 1.8 m, shift over 0.31 m toward the intended side and turn 8.9–13.4° with continued
yaw in the second half. The upper bound catches the excessive turn with the water inertia
missing. The swimmer must sink 0.13–0.20 m at rest and each neutral control must stay within
1 mm of its starting center of mass.

## Body and water assumptions

The taxonomy and size estimates come from fossil lower jaws. The study estimated a maximum total
length of 6.6–18.6 m using the proportions of living relatives. Eight meters is a design choice.
[Ikegami et al., 2026](https://doi.org/10.1126/science.aea6285)

No other part of the body is known, so mantle, head, arms, web and fins follow living finned octopuses of
the *Cirrothauma magna* type. That is a choice as well. The fossils also allow the shorter-webbed, more
muscular build of *Cirroctopus*. The neutral model spans 7.98 m along its swimming axis, from the mantle tip
to the farthest trailing arm tip, and 8.00 m with its arms laid straight. The colors, the stiffness of the
arms and the 3,162 kg model mass are reconstruction parameters.

- The mantle has a free joint. Each fin has flap and pitch actuators. Eight tapered arms trail
  behind the head in four mirrored pairs, numbered from the top. Each arm has four sections. The
  first is fixed to the mantle, and springs at three two-axis bending joints hold the rest in the
  closed pose of a gliding animal. The XML defines the hinge limits and a neutrally buoyant
  reference. [physics.py](physics.py) sets the operating fin coefficients, servo gains and net weight.
- Each fin is one rigid blade. In living finned octopuses the inner half is stiff and the outer half
  bends.
- The web between the arms is only drawn, like the suckers, cirri, eyes and funnel. It has no mass and
  feels no water. With its web the animal would weigh about 4.2 t instead of 3.2 t, and the drag and the
  inertia of the web are missing. Living animals also open the arms and the web into an umbrella. This
  model cannot.
- The [water preset](../shared/still_seawater.xml) assumes uniform still seawater. The load is
  0.05% of weight in air (15.5 N downward), chosen from simulated lift capacity. Fossils do
  not constrain this value, and no published density of a living finned octopus was found.
  Buoyancy acts at each link's center of mass. With no passive righting torque the animal must
  actively correct roll and pitch.
- MuJoCo 3.10's [ellipsoid fluid model](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)
  supplies drag, lift and the velocity terms of added mass. At each step the solver projects
  the acceleration reaction from each moving ellipsoid into the joints, including the bias
  from changing frames, then refactors the inertia matrix. The swimmer's physical mass, gravity
  and center of mass are unchanged. The solver targets this fully submerged model and its
  pinned engine version. Wakes, free surfaces and interactions between arms remain unresolved.
  [Physics review](../../docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md)
- [training.py](training.py) steers the fixed forward stroke through an unseen yaw push. Its
  zero steering command swims straight. For station keeping, the four-amplitude study instead
  sets all four amplitudes to zero for its inactive control. See the
  [hold and cruise recheck](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md).
- The ordinary flapping gait is inspired by observations of living finned octopuses. These runs
  demonstrate motion in this simulator; the animal's actual stroke and speed are unknown.
  [In situ observations of cirrates](https://doi.org/10.1007/s002270050152)
- The 2 s stroke is probably far too fast for this size. Small living finned octopuses take 3 to 9 s
  for a stroke when they cruise. The value chosen for an animal of 8 m is 12 s, and 7 to 25 s would be
  defensible. [Films and publications](../../docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md#sources)

## Reproduce

### Inspect or rebuild the anatomy

The viewer loads the checked-in [surface definitions](surfaces.xml) with the model. The mantle,
head, arms, web and mouth are one closed surface. The fins blend onto the mantle at their bases.
The web follows both neighboring arms as they bend and lies in 22 folds around the closed arms. A
view into the arm crown shows the mouth as a dark pit and, on each arm, a single row of 73 suckers
flanked by 59 pairs of long, thread-like cirri. The depth of the web, the number of suckers and the
outline of the fins are estimates from living finned octopuses. The colors are chosen. The
[proportions review](../../docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md#evidence) gives the sources.

As on the project's anatomical *T. rex* and *Velociraptor*, the visible skin has bone weights
across moving joints. A script in this repository makes the swimmer's skin. The *T. rex* wears one
sculpted in Blender, from the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins).
The swimmer's 36 underlying ellipsoids supply its mass and fluid forces.
The [surface generator](build_surfaces.py) reads the arms, the fin hinges and the mantle tip from
the model and the rest from tables of evidence, shapes the tissues in the neutral bind pose and
writes native MuJoCo skins and textures. To regenerate those assets, install the authoring
dependencies and run the following commands from the repository root. The
[validation record](validation.json) hashes the assets, so regenerate it afterwards.

```bash
python -m pip install -e '.[test,viz]'
python -m examples.nanaimoteuthis_haggarti.build_surfaces
python -m examples.nanaimoteuthis_haggarti.validate --output examples/nanaimoteuthis_haggarti/validation.json
```

The pictures show the skin too, so draw them again after such a change. The following command makes the
comparison linked above, both figures of the proportions review and the website's close-up of the arm crown.
It takes the earlier body from commit `5394b859`, which a shallow clone has to fetch first.

```bash
MUJOCO_GL=egl python -m examples.nanaimoteuthis_haggarti.render_review
```

### Use the hydrodynamics in a controller

Use the same model and solver for integration and for reading acceleration at a decision boundary.
Plain XML loading and native MuJoCo stepping alone omit the water acceleration reaction. The
`home` keyframe and the mantle gyro, accelerometer and orientation support reset and diagnostics.
The solver is for still water. While the density is positive it refuses a nonzero `opt.wind`,
since a current would need the water-relative velocity and, if it varies, the (ρV + Λ)·dw/dt
force on the displaced and added water mass. It fixes its geoms and their added-mass weights
when built, so it refuses a later change to `geom_fluid[:, 0]`, `geom_fluid[:, 6:12]` or a body
mass to or from zero. Build a new solver after such an edit. Density, drag and lift may change.

```python
import mujoco
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass
from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

model = load_swimmer()
data = mujoco.MjData(model)
solver = AddedMass(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
for _ in range(round(2 / model.opt.timestep)):
    set_fin_controls(model, data, "straight")
    solver.step(data)
solver.forward(data)
print(data.sensor("mantle_accel").data)
```

### Run the swim trials

From the repository root with the project installed, run:

```bash
python -m examples.nanaimoteuthis_haggarti.validate --output /tmp/swim.json --trajectory /tmp/swim.npz
python -m examples.nanaimoteuthis_haggarti.validate --timestep-factor 0.25 --output /tmp/swim-1ms.json
```

The first command saves the time series of poses for all four in-water trials. Both commands
return a nonzero status if any check fails. To confirm that the committed
[`validation.json`](validation.json) still describes the checkout, run the validator with
`--check`. It repeats the 4 ms trials and lists every field that differs. Input hashes, flags and
counts must be equal. Floats must agree within 1e-9 relative plus 1e-9 absolute, because the
metrics that symmetry makes zero are roundoff near 1e-16. The open-water test applies the same
rule. The record hashes `physics.py`, `../shared/hydrodynamics.py`, `strokes.py`, `model.xml`,
`../shared/still_seawater.xml` and the visual assets. Regenerate it with `--output` after any edit
to them, even one that changes no metric. For offscreen GIF rendering, install the project's
viz extra and select a working MuJoCo OpenGL backend (for example EGL on Linux):

```bash
MUJOCO_GL=egl python -m examples.nanaimoteuthis_haggarti.render --trajectory /tmp/swim.npz --output swim.gif
```

To inspect individual joints and surfaces, open `examples/nanaimoteuthis_haggarti/model.xml`
in the MuJoCo viewer. The [shared measurements](../shared/README.md) can be reused for another
swimmer with a different body or stroke program.

### Diagnose motion and replay a failure

Run these commands from a checkout. The [hold and cruise study](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md)
tuned its two controllers for the earlier body. On the present body the hold controller still works.
The cruise controller passes no start. On most of them the animal now swims too fast, and it leaves
the depth or tilt limits. The panel below replays a hold start that passes, a hold start that fails
at 4 ms and passes at 1 ms, and a cruise start that is too fast and tilts too far at both timesteps.

Each run uses the same starting state and controller at 4 ms and 1 ms. The controller reacts to
each trajectory independently. One pair of runs cannot tell a timestep effect from the closed
loop's sensitivity to roundoff. A
[perturbed ensemble](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md#roundoff-and-the-timestep-2026-12-14)
can. For hold 8002 on this body it shows that the miss at 4 ms is
[roundoff](../../docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md#hold-and-cruise-panels).
Omit `--plot` to collect just the JSON without Matplotlib. To hold the inputs fixed,
[replay each recorded fin target](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md#separate-feedback-from-the-timestep)
at both timesteps with feedback disabled.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python docs/investigations/swimmer_hydrodynamics_2026_12/recheck.py \
    --case hold:9007 --case hold:8002 --case cruise:8005 \
    --workers 3 --trace-dir /tmp/swimmer-panel --plot
```

The heading pilot also supports recording. With the project's `train` extra installed, choose a
fresh output directory. Failed training episodes go under `training/`. Every evaluation goes under
`policy/` or `scripted/`, numbered from 0001 in report order. The usual final JSON report stays
on stdout. Add `--plot-failures` to draw a PNG for each miss. Omit both flags to disable recording.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior heading_pilot --seed 0 \
    --timesteps 4096 --motion-dir /tmp/swimmer-pilot --plot-failures > /tmp/swimmer-report.json
python -m examples.nanaimoteuthis_haggarti.replay_heading /tmp/swimmer-pilot/policy/0001.json \
    --output /tmp/heading-comparison
```

The second command needs only the simulator and Matplotlib. It replays the recorded start, goal,
disturbance and **same steering actions** at both timesteps, then writes two JSON traces and a
comparison plot. This isolates the response to a fixed action sequence. It cannot predict which
actions a policy would have chosen at the finer timestep. If the original simulation stopped early
and the failure does not recur, the replay reports that the actions ran out.

#### Reading a trace

- Each `swimmer-motion/v1` file holds the timestep, command, joint names, torque limits, actions,
  samples and first occurrence of each failure. The panel records the seed and controller. The
  pilot records the actual reset options, including the signed disturbance, and the training seed
  when collected by the training command.
- `samples[0]` is the initial pose. Its force, commanded angle and interval speed fields are zero
  placeholders. Action *k* starts at sample *k* and ends at *k* + 1. The scripted Hold and cruise
  study sets targets from the starting stroke phase every 0.1 s. The pilot updates targets at every physics step
  within a 0.2 s steering interval. The closing row records the last target and torque applied,
  the resulting angles and the phase at that boundary.
- Forward and leftward displacement use the initial bearing. Vertical change is positive upward.
  Speed is forward displacement over one decision interval. Heading is absolute. Tilt uses the
  mantle's up axis, so opposite signs of roll and pitch cannot cancel.
- Arrays follow `joints` order. `left_minus_right_rad` compares the actual flap and pitch angles.
  Peak absolute torque and the fraction at either torque limit include **every** physics step of
  the interval. The heatmaps average the study's ten decisions per second for readability.
- A dotted red line marks the first failure. The cruise speed test uses the whole 10–40 s window.
  The pilot judges heading error and yaw rate over its final second. A physics fault preserves
  the valid history and records the offending step separately, including MuJoCo warning names.

### Train the swimmer to hold station

[FinHoldEnv](hold.py) is a standalone Gymnasium screen for the first stage of the
[marine training plan](../../docs/MARINE_TRAINING_PLAN_2026_12.md#47-hold-hold_trimv1-and-the-swimmers-weight-in-water).
The [PPO runner](../shared/train_marine.py) uses the same added-mass solver as the scripted studies. It runs
from a checkout with the project's `train` extra installed. Nobody has shown yet that a policy can learn
to hold station with the body of 2026-12-23.

In the [SB3 notebook](../../notebooks/sb3_training.ipynb), select
`SPECIES = "nanaimoteuthis_haggarti"`, `EMBODIMENT = "anatomical"` and `BEHAVIOR = "hold"`.
For one PPO update, set `TOTAL_TIMESTEPS = 5120` and select **Run all**.
Leaving the budget blank or omitting `--timesteps` from the Hold command below
requests 11,000,000 steps and can take hours.
The [shared swimming guide](../shared/SWIMMING.md) explains how to train either animal on
cruise, directional and recovery commands. These experiments are outside the certified curriculum.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior hold \
    --output /tmp/hold-first --timesteps 5120 --seed 42 --workers 2 --eval-seeds 9001 8006
```

The first run checks training and evaluation. PPO updates every 5,120 decisions
(51.2 simulated seconds) and rounds requests up to a full rollout. Training uses
2 ms physics steps. Evaluation reloads the
saved checkpoint, applies deterministic actions and compares it against neutral fins on the
same starts at 2 ms and 1 ms. Each simulation feeds its own observations back into the policy.
`--workers` parallelizes evaluation starts only. Choose a fresh output directory for each run.

Use only a trusted Hold checkpoint. To evaluate it on the full panel without further training,
run the following command.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior hold \
    --checkpoint /tmp/hold-first/hold.zip --timesteps 0 --output /tmp/hold-panel --workers 3 \
    --eval-seeds 9001 9002 9003 9004 9005 9006 9007 9008 8001 8002 8003 8004 8005 8006
```

To continue training, supply the checkpoint and a positive number of additional decisions.
The saved weights, optimizer and step count carry over. The environment resets and sampling
restarts from the supplied seed. Pick a new seed to draw different starts.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior hold \
    --checkpoint /tmp/hold-first/hold.zip --timesteps 10240 --seed 43 --output /tmp/hold-next
```

#### The task

The zero command means stay near the spawn position for 10 seconds. Every 10 ms the policy sets
four signed amplitudes in [−1, 1], in left flap, left pitch, right flap, right pitch order. The
two-second stroke maps them to hinge targets with scales of 0.95 sin(phase) for flap and
−0.8375 cos(phase) for pitch. Each amplitude lasts one decision. Targets follow the phase at the start of
each physics step. The recorded target is the last one applied. Zero leaves the fins neutral and
the slightly heavy swimmer sinks. Zero steering in the older heading pilot drives a forward stroke.

The 124 observation values are 52 hinge angles, 52 hinge rates, projected gravity, mantle gyro,
linear velocity and acceleration in the current heading frame, stroke sine and cosine, vertical
offset, horizontal offset in the current heading frame, and a final three-value zero command.
The two seed groups match the frozen judge's starts. Seeds 8001–8999 draw larger initial
perturbations. Automatic resets draw a new seed that is recorded for replay.

Every sample must stay within 0.5 m vertically and 5 m horizontally of the initial whole-body
center of mass, with mantle tilt at most 15°. A miss remains a failure after recovery. Exceeding
2 m vertically or 60° of tilt ends the episode early, as does a physics fault. The provisional
reward pays up to 10 points per simulated second. Depth, tilt and drift account for 45%, 30% and 15%.
Each contribution halves at half the respective limit. Staying within all three adds the last 10%. A fall costs 5 and a physics
fault returns −10. The success criteria use the entire trajectory regardless of reward.

#### Reading the result

- `hold.zip` contains the PPO checkpoint. `training.json` gives the decision counts and
  `episodes.monitor.csv` records completed training episodes. `training/` contains failed
  training traces. An unfinished final rollout episode has no verdict.
- `screen.json` reports each evaluation and counts the starts held at each timestep and the
  same starts held at **both**. A small screen cannot certify the policy.
- `evaluation/` contains both timestep traces and a paired plot for each controller and start.
  Use [fixed-target replay](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md#separate-feedback-from-the-timestep)
  for complete traces and for early terminations with at least one completed decision.
  A partial replay cannot pass.

### Swimmer reports

The Hold command above writes a `reports/` directory automatically. For a longer
session the following example evaluates the same two starts at each checkpoint.
Each evaluation runs the saved policy and neutral fins at both timesteps.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior hold \
    --output /tmp/hold-study --timesteps 65536 --seed 42 --workers 2 \
    --checkpoint-every 16384 --eval-seeds 9001 8006 --record-forces
```

The default save interval is 16,384 **additional** decisions.
Use `--checkpoint-every 0` for a final screen only. Each scheduled save follows the
first completed PPO update at or beyond that point. If it coincides with the final
update, only the final model is saved. Intermediate archives are named
`checkpoints/hold-<total decisions>.zip` and their screens live in the matching
directory without the extension. Each screen records the archive's SHA-256
and the [plant fingerprint](../shared/SWIMMING.md#run-a-screen). A checkpoint
must record its species, behavior and plant fingerprint. To accept a change
between two recorded plants, pass `--allow-plant-change`. That does not make a
checkpoint from before 2026-12-23 usable. The 96 arm values in its observation
belonged to arms in other places and in another order.
To resume after interruption, use the latest complete archive with `--checkpoint`,
a fresh output directory and an additional training budget. Checkpoint evaluation
preserves the trainer's random generators.

| File | How to use it |
| --- | --- |
| `settings.json` | Check the starting step, seed, parent checkpoint and plant hashes, PPO settings, timesteps, the net weight fraction that species applies, the plant fingerprint and package versions, even before the first evaluation. |
| `progress.json` | Inspect the latest update, current state, decision counts, training throughput and latest archive. Throughput excludes checkpoint evaluation. |
| `learning.csv` | Compare reward components, exploration by joint, PPO clipping, approximate KL divergence, explained variance and losses across updates. Saved on the first update, each checkpoint and training end. |
| `zero_cache/` | Neutral-fin pairs that later screens, and runs continuing a checkpoint, copy instead of simulating again. Safe to delete. |
| `training.csv` | Inspect each completed exploratory episode, including successful episodes without a raw trace. Pair its episode number with the corresponding Monitor row for return and length. |
| `reports/report.png`, `reports/learning.png` | Compare checkpoints, fin loading and PPO updates. Refreshed at intermediate and final screens. The learning plot requires PPO update records. |
| `reports/checkpoints.csv` | Compare policy and neutral pass counts, physics faults and policy time to first violation on matched starts. Refreshed after every screen. |
| `reports/summary.md`, `reports/summary.json` | Read the final results by task, phase and timestep, including first failures and the leading checkpoint for further testing. |
| `reports/episodes.csv` | Compare recorded episodes, failure and re-entry times, signed offsets, peak excursions, fin tracking and any force data. Evaluation reward columns sum each contribution across decisions. |
| `reports/strokes.csv` | Inspect each two-second stroke in evaluation or standalone traces. Displacements are signed changes during the stroke. A final fragment has `complete_stroke=False`. |
| `reports/pairs.csv` | Compare Hold at 2 ms and 1 ms. The earlier pilot pairs by recorded start, goal and disturbance. Incomplete or ambiguous pairings remain in the episode table. |
| `reports/hold_gate_probe_endurance.txt`, `.json` | Inspect the selected policy and neutral fins in a separate 20-second trial at both timesteps. This diagnostic does not change selection. |

**Selection.** Each start contributes one pass only if the policy holds for 10 seconds
at both timesteps. Any physics fault in a policy or neutral trial excludes that
checkpoint. The tables show these fault counts separately. Rank eligible checkpoints by
paired passes, then worst hold time, then mean hold time. For each start use the earlier
first violation across timesteps, or 10 seconds if both pass. Exact ties favor the
earlier checkpoint. A leading checkpoint can have zero passes. Selection is for
continued testing only. Use separate unseen starts for any later certification.

**Diagnosing a miss.** Compare training and deterministic play separately. In
`learning.csv`, `action_clip_fraction` counts samples outside the action space and
`clip_fraction` measures PPO's probability ratio clipping. In the episode report,
`action_bound_fraction` counts applied commands at a bound and
`any_limit_fraction` counts physics steps when a servo reached its torque limit.
Hold always records each joint's share of physics substeps at the torque
limit (`<joint>_force_cap_share`) and the share of completed decisions with at
least one such substep (`<joint>_force_cap_decision_share`). The
[shared saturation table](../shared/SWIMMING.md#actuator-saturation) gives
the counts, denominators and thresholds for both swimmers.
Check both flaps and both pitch joints. A high limit fraction alone does not
establish why a trial failed. The recorded successful scripted Hold also uses
large torques. Compare signed drift and depth in the strokes preceding the miss.

#### Rebuild reports from saved traces

These commands read JSON and CSV data without loading a policy. Use a fresh report
directory. Add `--no-plot` to omit training charts. Combine Hold sessions only on
distinct decision counts with identical evaluation seeds and the same evaluated plant.
Each comparison checks both controllers' raw traces against the screen, including
decision times, first limit crossings and the full 10 s required for a pass.
`checkpoints.csv` identifies both the plant used in evaluation and the plant recorded
in the source checkpoint. A training directory
with only `learning.csv` can already produce the update chart. Older runs may have
only the failed training traces and no PPO history. The report leaves unmeasured
quantities blank.

```bash
python -m examples.nanaimoteuthis_haggarti.report /tmp/hold-first /tmp/hold-next \
    --output /tmp/hold-comparison
python -m examples.nanaimoteuthis_haggarti.report /tmp/swimmer-panel \
    --output /tmp/scripted-comparison
```

The heading pilot writes reports when `--motion-dir` is supplied. The report
command also accepts individual trace files and recorded replay directories.
Cruise reports signed speed error over seconds 10–40, and counts complete strokes
within ±5% of the command. Heading reports angular error, absolute yaw rate and
time in tolerance. Settling is the start of the final uninterrupted in-band run,
with at least one full stroke for cruise or one second for heading. These
diagnostics leave the original trial criteria unchanged. Cruise and steering are
separate tasks pending the shared Locomote stage.

#### Water forces and actuator work

A 12 s check from rest at the original 10 Hz isolates the stroke clock. At decision `k`, set all four
amplitudes to `0.8 × r² × (3 − 2r)` with `r = min(1, k / 20)`. Compare
`fin_targets` at each substep with repeating its first row for the entire decision.

| Step | Target timing | Forward (m) | Mean positive power (kW) | Each flap at torque cap |
| --- | --- | ---: | ---: | ---: |
| 4 ms | Held angle | 2.535 | 2.643 | 20.20% |
| 4 ms | Advancing phase | 2.527 | 1.874 | 0% |
| 1 ms | Held angle | 2.533 | 2.688 | 20.34% |
| 1 ms | Advancing phase | 2.523 | 1.871 | 0% |

These values describe the scripted motion. A policy can also change the amplitude abruptly.

Hold evaluations record forces by default. Use `--no-record-forces` to skip
this measurement. Training rollouts always skip it. Add `--record-forces` to
the heading pilot, to the scripted panel with `--trace-dir`, or to either replay
tool. For old traces, replay the recorded inputs to collect the forces. The
heatmaps and actuator limits alone cannot recover them.

- `water_vertical_N` is positive upward and `water_forward_N` is positive along
  the initial bearing. They include MuJoCo's fluid force and the accelerating
  water's reaction across the **whole swimmer**. The separate reaction columns
  are already included. Individual fin lift, thrust and drag are unresolved.
- Weight and buoyancy are positive magnitudes. `net_vertical_N` adds buoyancy
  and subtracts weight from the vertical water force. These are means of the
  forces evaluated before each integration step. Implicit damping can make them
  differ from a force estimated by finite differences of saved velocities.
- Work is the sum of actuator torque times angular speed times timestep. Positive
  work counts only positive contributions from each actuator at each step. Power
  divides positive work by the measured duration. Complete forward cruise trials
  also give joules per meter of net forward travel. These describe mechanical
  work at the joints and exclude metabolic and electrical losses.
