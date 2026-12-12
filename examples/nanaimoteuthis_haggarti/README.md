# Nanaimoteuthis haggarti in open water

This 8 m MuJoCo reference swims mantle-first from rest using four hinge actuators on two fins.
Both fins flap through the same angle. Rotating each blade about its second axis changes how it
meets the water during the stroke. Equal blade rotations propel the animal straight. Reducing
pitch amplitude on the inside fin to one quarter steers the animal toward that side.

[Animal profile](https://mesozoiclabs.com/animals/nanaimoteuthis_haggarti) · [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models)

[Compare the earlier and revised MuJoCo surfaces](../../docs/media/nanaimoteuthis_haggarti-comparison.webp)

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
| Straight | 2.117 | 0.000 | 0.00 | 0.095 |
| Left | 1.790 | +0.323 | +9.90 | 0.102 |
| Right | 1.790 | −0.323 | −9.90 | 0.102 |

The straight trial averaged 0.176 m/s including startup. Each turn continued through the second
half (another 4.66°). Repeating at 1 ms instead of 4 ms gave 2.115 m straight and ±9.92° of yaw.
With the fins still, the animal sinks 0.166 m. Two extra trials cancel the net weight to check
for spurious propulsion. With still fins it stays at rest. With straight strokes and fluid forces
disabled the center of mass moves at most 0.54 mm (0.14 mm at 1 ms). All six trials had zero
contacts. [Machine-readable checks and input hashes](validation.json)

The benchmark requires 1.9–2.3 m straight travel with positive second-half progress, less than
0.4 m of cross-track and vertical excursion and less than 10° of heading error. Each turn must
advance over 1.5 m, shift over 0.25 m toward the intended side and turn 8–12° with continued
yaw in the second half. The upper bound catches the excessive turn with the water inertia
missing. The swimmer must sink 0.13–0.20 m at rest and each neutral control must stay within
1 mm of its starting center of mass.

## Body and water assumptions

The taxonomy and size estimates come from fossil lower jaws. The study estimated a maximum total
length of 6.6–18.6 m using the proportions of living relatives. Eight metres is a design choice.
The neutral model spans 8.00 m along its swimming axis, from the mantle tip to the farthest trailing arm tip. Fins, arm poses, colors, stiffness, and the 2,842 kg
model mass are reconstruction parameters. [Ikegami et al., 2026](https://doi.org/10.1126/science.aea6285)

- The mantle has a free joint. Each fin has flap and pitch actuators. Eight tapered arms have
  four sections each. The first is fixed to the mantle, splayed 15° or 35°, and springs at three
  two-axis bending joints hold the rest of the arm in a crown. The XML defines the hinge limits
  and the neutral reference for historical experiments. [physics.py](physics.py) sets the
  operating fin coefficients, servo gains and net weight.
- The [water preset](../shared/still_seawater.xml) assumes uniform still seawater. The load is
  0.05% of weight in air (13.9 N downward), chosen from simulated lift capacity. Fossils do
  not constrain this value. Buoyancy acts at each link's center of mass. With no passive
  righting torque the animal must actively correct roll and pitch.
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

## Reproduce

### Inspect or rebuild the anatomy

The viewer loads the checked-in [surface definitions](surfaces.xml) with the model. The mantle
and head share a continuous surface. The fins blend onto the mantle at their bases. The web
between each pair of arms follows both arms as they bend. A view into the arm crown shows the
oral disk, beak tips and a single series of recessed suckers flanked by paired cirri. This
arrangement draws on living finned octopuses. The web depth, sucker count, fin outline and skin
pigmentation are illustrative. [Living cirrate anatomy](https://doi.org/10.1016/j.dsr.2022.103706)

As on the project's anatomical *T. rex* and *Velociraptor*, the visible skin has bone weights
across moving joints. The swimmer's 36 underlying ellipsoids supply its mass and fluid forces.
The [surface generator](build_surfaces.py) samples the neutral bind pose, shapes the tissues and
writes native MuJoCo skins and textures. To regenerate those assets, install the authoring
dependencies and run the following commands from the repository root.

```bash
python -m pip install -e '.[test,viz]'
python -m examples.nanaimoteuthis_haggarti.build_surfaces
```

### Use the hydrodynamics in a controller

Use the same model and solver for integration and for reading acceleration at a decision boundary.
Plain XML loading and native MuJoCo stepping alone omit the water acceleration reaction. The
`home` keyframe and the mantle gyro, accelerometer and orientation support reset and diagnostics.

```python
import mujoco
from examples.nanaimoteuthis_haggarti.physics import AddedMass, load_swimmer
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
return a nonzero status if any check fails. For offscreen GIF rendering, install the project's
viz extra and select a working MuJoCo OpenGL backend (for example EGL on Linux):

```bash
MUJOCO_GL=egl python -m examples.nanaimoteuthis_haggarti.render --trajectory /tmp/swim.npz --output swim.gif
```

To inspect individual joints and surfaces, open `examples/nanaimoteuthis_haggarti/model.xml`
in the MuJoCo viewer. The [shared measurements](../shared/README.md) can be reused for another
swimmer with a different body or stroke program.

### Diagnose motion and replay a failure

Run these commands from a checkout. The [hold and cruise study](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md)
has a small replay panel with a passing control and three timestep-sensitive cases. Each run uses
the same starting state and controller at 4 ms and 1 ms. The controller reacts to each trajectory
independently. Omit `--plot` to collect just the JSON without Matplotlib. To hold the inputs
fixed, [replay each recorded fin target](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md#separate-feedback-from-the-timestep)
at both timesteps with feedback disabled.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python docs/investigations/swimmer_hydrodynamics_2026_12/recheck.py \
    --case hold:9001 --case hold:9004 --case hold:8006 --case cruise:8005 \
    --workers 3 --trace-dir /tmp/swimmer-panel --plot
```

The heading pilot also supports recording. With the project's `train` extra installed, choose a
fresh output directory. Failed training episodes go under `training/`. Every evaluation goes under
`policy/` or `scripted/`, numbered from 0001 in report order. The usual final JSON report stays
on stdout. Add `--plot-failures` to draw a PNG for each miss. Omit both flags to disable recording.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --seed 0 \
    --motion-dir /tmp/swimmer-pilot --plot-failures > /tmp/swimmer-report.json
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
  placeholders. Action *k* starts at sample *k* and ends at *k* + 1. Hold and cruise set targets
  from the starting stroke phase every 0.1 s. The pilot updates targets at every physics step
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
The [PPO runner](train_hold.py) uses the same added-mass solver as the scripted studies. It runs
from a checkout with the project's `train` extra installed. Shared curriculum registration,
notebook integration and certification are separate work.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.nanaimoteuthis_haggarti.train_hold \
    --output /tmp/hold-first --timesteps 4096 --seed 42 --workers 2 --eval-seeds 9001 8006
```

The first run is a small training and evaluation check. PPO updates every 512 decisions and
rounds requests up to a full rollout. The training timestep is 4 ms. Evaluation reloads the
saved checkpoint, applies deterministic actions and compares it against neutral fins on the
same starts at 4 ms and 1 ms. Each simulation feeds its own observations back into the policy.
`--workers` parallelizes evaluation starts only. Choose a fresh output directory for each run.

Use only a trusted Hold checkpoint. To evaluate it on the full panel without further training,
run the following command.

```bash
python -m examples.nanaimoteuthis_haggarti.train_hold \
    --checkpoint /tmp/hold-first/hold.zip --timesteps 0 --output /tmp/hold-panel --workers 3 \
    --eval-seeds 9001 9002 9003 9004 9005 9006 9007 9008 8001 8002 8003 8004 8005 8006
```

To continue training, supply the checkpoint and a positive number of additional decisions.
The saved weights, optimizer and step count carry over. The environment resets and sampling
restarts from the supplied seed. Pick a new seed to draw different starts.

```bash
python -m examples.nanaimoteuthis_haggarti.train_hold \
    --checkpoint /tmp/hold-first/hold.zip --timesteps 8192 --seed 43 --output /tmp/hold-next
```

#### The task

The zero command means stay near the spawn position for 120 seconds. Every 0.1 s the policy sets
four signed amplitudes in [−1, 1], in left flap, left pitch, right flap, right pitch order. The
two-second stroke maps them to hinge targets with scales of 0.95 sin(phase) for flap and
−0.8375 cos(phase) for pitch. Each target lasts one decision. Zero leaves the fins neutral and
the slightly heavy swimmer sinks. Zero steering in the older heading pilot drives a forward stroke.

The 124 observation values are 52 hinge angles, 52 hinge rates, projected gravity, mantle gyro,
linear velocity and acceleration in the current heading frame, stroke sine and cosine, vertical
offset, horizontal offset in the current heading frame, and a final three-value zero command.
The two seed groups match the frozen judge's starts. Seeds 8001–8999 draw larger initial
perturbations. Automatic resets draw a new seed that is recorded for replay.

Every sample must stay within 0.5 m vertically and 5 m horizontally of the initial whole-body
center of mass, with mantle tilt at most 15°. A miss remains a failure after recovery. Exceeding
2 m vertically or 60° of tilt ends the episode early, as does a physics fault. The provisional
reward weights depth, tilt and drift by 0.45, 0.30 and 0.15. Each contribution halves at half
the respective limit. Being within all three limits adds 0.10. A fall costs 5 and a physics
fault returns −10. The success criteria use the entire trajectory regardless of reward.

#### Reading the result

- `hold.zip` contains the PPO checkpoint. `training.json` gives the decision counts and
  `episodes.monitor.csv` records completed training episodes. `training/` contains failed
  training traces. An unfinished final rollout episode has no verdict.
- `screen.json` reports each evaluation and counts the starts held at each timestep and the
  same starts held at **both**. A small screen cannot certify the policy.
- `evaluation/` contains both timestep traces and a paired plot for each controller and start.
  Use [fixed-target replay](../../docs/investigations/swimmer_hydrodynamics_2026_12/README.md#separate-feedback-from-the-timestep)
  for complete 1,201-sample traces. Early terminations retain only the available history.
