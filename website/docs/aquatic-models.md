---
title: Aquatic models
description: Train two free-swimming cephalopods in MuJoCo, inspect their reports and reproduce the scripted fin and arm trials.
---

# Aquatic models

*Nanaimoteuthis* swims with paired fins. *Keuppia* uses a simulated mantle jet and a tendon-driven arm. Both train as free bodies in still seawater. [Train either animal](#train-the-preliminary-control-tasks) to hold station, swim, follow a direction or recover after a disturbance.

The scripted replays below show how the fins and tendons work. The dry *Keuppia* trial isolates the arm mechanism. The [open-water model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/keuppia_levante/OPEN_WATER.md) removes the mount and the deck for training.

| Model | What the trial measures | Watch |
| --- | --- | --- |
| *Nanaimoteuthis haggarti*, 7.98 m in the neutral pose | Whole-animal travel and change of heading over six fin strokes | [Swim replay and animal profile](/animals/nanaimoteuthis_haggarti#replay) |
| *Keuppia levante*, 31.6 cm from back of mantle to forward arm tip | Movement and return of one tendon-driven arm on a fixed body | [Arm replay and animal profile](/animals/keuppia_levante#replay) |

## Reproduce the trials

From the repository root, install the core dependencies and run both validators. They print JSON measurements and exit with a nonzero status if a check fails. The swimmer also saves the four in-water pose traces for replay.

```bash
python -m pip install -c constraints.txt -e .
python -m examples.nanaimoteuthis_haggarti.validate --output swim.json --trajectory swim.npz
python -m examples.keuppia_levante.validate --json arm.json
```

To render your own GIFs, install the visualization dependencies. These commands use EGL for offscreen rendering on Linux. On a desktop with a working MuJoCo OpenGL backend, you can omit `MUJOCO_GL=egl`.

```bash
python -m pip install -c constraints.txt -e ".[viz]"
MUJOCO_GL=egl python -m examples.nanaimoteuthis_haggarti.render --trajectory swim.npz --output swim.gif
MUJOCO_GL=egl python -m examples.keuppia_levante.render --output arm.gif
```

## How the giant swimmer turns

Four actuators flap and pitch the two fins. The eight arms trail passively. Equal strokes on both sides drive the free body forward, mantle first. To turn, the controller reduces the pitch amplitude of the inside fin to one quarter while keeping the flap angles equal. Each 12-second trial begins at rest. Forward and left are relative to the mantle's **starting** heading. Distances track the whole animal's center of mass, while yaw measures the change in mantle heading.

| Command | Forward | Left | Yaw | Maximum vertical excursion |
| --- | ---: | ---: | ---: | ---: |
| Hold fins neutral | 0.000 m | 0.000 m | 0.00° | 0.166 m |
| Straight | 2.542 m | 0.000 m | 0.00° | 0.130 m |
| Left turn | 2.141 m | +0.405 m | +11.03° | 0.130 m |
| Right turn | 2.141 m | −0.405 m | −11.03° | 0.130 m |

The swimmer sinks with still fins. Two more trials use neutral buoyancy. With still fins the animal stays at rest. With straight strokes and water forces disabled its center of mass shifts at most 0.62 mm. Contacts are switched off for every part of this model, so neighboring arms can pass through each other. Rerun the validator with `--timestep-factor 0.25` for the 1 ms check. Straight travel then measures 2.538 m and the two turns reach ±11.05°. [Recorded swim validation and input hashes](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/validation.json)

Ikegami and colleagues identified *Nanaimoteuthis* as a long-bodied finned octopus from the shape of its fossil lower jaws. They used the proportions of living relatives to estimate total length. No other part of the body has been found. The length of 8 m is a choice within the published estimate. The mantle, head, fins, arms and web follow living finned octopuses, which glide with the arms together and the web folded around them. The model keeps that pose. The visible web, the central row of suckers and the paired filaments called *cirri* have no mass and feel no water. Without the web the model weighs 3.2 t, and the estimate for the whole animal is 4.2 t. The two-second stroke is a choice too, and probably far too fast. Small living finned octopuses take 3 to 9 seconds for a stroke when they cruise, and an animal of this size would probably be slower still. [Proportions review](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md) · [Ikegami et al., *Science* (2026)](https://doi.org/10.1126/science.aea6285)

## How the small arm curls

The *Keuppia* holotype preserves a 112 mm mantle and eight arms roughly 202 mm long. Its arms bear two rows of circular suckers that decrease in size toward the tips. In the model, the rims and recessed centers of those suckers follow the bending arms. Skin color and eye detail are reconstruction choices. Three simulated cables run through guides spaced around the forward arm and anchor about 16 cm along it. An off-center pull bends that arm while the other seven arms respond passively to gravity and the deck. [Fuchs, Bracchi and Weis, *Palaeontology* (2009)](https://doi.org/10.1111/j.1475-4983.2008.00828.x)

During the six-second dry trial a 0.32 N pull shortened one cable by **2.23 mm** and moved the unloaded tip **107.4 mm**. A pull on the opposite pair followed by release brought the tip within **1.26 mm** of its starting point. MuJoCo's default soft contacts let the loaded arm creep across the deck, so that figure is the 6-second reading of a tip still moving about 1 mm/s. With near-rigid Coulomb friction the arm stops about 3.2 mm from its start and stays there. This measures a fixed-base mechanism. Testing a physical arm would also require characterizing cable stretch, friction and actuator response. [Recorded arm validation](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/keuppia_levante/validation.json)

## Add another marine animal

Keep the body, buoyancy assumptions, collision geometry, actuator commands and acceptance thresholds with the animal. Use specimen measurements to set the model scale and identify which soft tissues come from a living analogue. Attach arm surfaces and their suckers to the moving segments. Keep the contact and fluid-force geometry explicit so a change to the visible skin can be checked against the same scripted motion.

Choose the scene and measurements for the behavior you want to test.

| Behavior | Scene | Measurements |
| --- | --- | --- |
| Dry crawling | Gravity, a load-bearing surface and arm contact geoms | Forward travel, arm-ground forces, slip |
| Seafloor crawling | Submerged body with buoyancy and fluid forces, plus a colliding seabed | Travel, depth, arm-seabed forces, slip |
| Open-water swimming | Free body in the water preset with clearance from terrain | Center-of-mass travel, heading, vertical excursion, contacts |
| Crossing a shoreline | A water surface and a model that varies buoyancy and fluid forces with the immersed part of each link | Depth, submerged volume and load transferred to land |

For fully submerged models, include `../shared/still_seawater.xml` from an MJCF in `examples/<species>/`. The preset applies a uniform density of 1,025 kg/m³, dynamic viscosity of 0.00105 Pa·s and zero current throughout the scene. *Nanaimoteuthis* offsets 99.95% of each link's weight at its center of mass. This leaves 15.5 N of net weight and no passive righting torque. The load is a design choice based on the fins' lift capacity. For a species with known displaced volume and center of buoyancy, apply the buoyant force there. The uniform medium is suitable for comparing prescribed strokes. Resolving fin wakes or flow at the surface calls for a different fluid model.

MuJoCo 3.10's ellipsoid model supplies the velocity-dependent terms of added mass. The [swimmer solver](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/shared/hydrodynamics.py) also accounts for the water that accelerates with each moving segment, including roughly 295 kg broadside on each 77 kg fin. It recomputes the water inertia and the forces from the moving frames at every physics step. Load this swimmer with `model = load_swimmer()` and use `solver = AddedMass(model)`, `solver.step(data)` and `solver.forward(data)` for the complete calculation. The XML alone retains the neutral reference. [Cephalopod physics review](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) · [Shared water preset and measurements](https://github.com/mesozoic-labs/mesozoic-labs/tree/main/examples/shared#add-another-fully-submerged-animal) · [MuJoCo fluid forces](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)

A new swimmer can pass its compiled MJCF, body name and controller to `examples.shared.open_water.sample_swimmer(model, root_body, control, seconds)`. Pass `step=solver.step` when using the added-mass solver. The body must contain the moving animal as its subtree and face along local +X. The controller receives `(model, data)` and sets actuator commands each physics step. The returned trace contains poses for replay, and `trace.metrics()` reports displacement, turn angle, depth change and peak simultaneous contacts. Record a neutral control and a fluid-off run alongside the commanded motions. Set tolerances for the new body size and stroke period.

## Train the preliminary control tasks

1. Open the [SB3 notebook](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb). In section 2, set `SPECIES` to `nanaimoteuthis_haggarti` or `keuppia_levante` and `EMBODIMENT` to `anatomical`.
2. Choose a `BEHAVIOR` from the table below and check `SEED` and `USE_GOOGLE_DRIVE`. Keep `MODE` on `train` and `ALGORITHM` on `ppo`. Set `TOTAL_TIMESTEPS = 5120` for one PPO update. A blank budget requests **11,000,000 steps** for Hold, which can take hours, or 5,120 steps for other behaviors. At 100 decisions per second, each rollout covers 51.2 simulated seconds. The [training guide](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/SB3_TRAINING.md) covers custom budgets and checkpoint evaluation.
3. Select **Runtime → Run all** to train and display the report. These results are experimental.

The body of *Nanaimoteuthis* was rebuilt on 23 December 2026. No policy has been trained on it yet, and nobody has shown that one can learn these tasks with it. The trainer refuses checkpoints made with the earlier body.

To reopen a completed run, set `MODE = "view"`, paste its absolute directory path into `REPORT_DIR` and select **Run all** again.

| Behavior | What to inspect |
| --- | --- |
| `hold` | How long the animal stays near its starting position and depth without tipping |
| `locomote` | How closely swimming speed matches cruise and hover commands |
| `follow_direction` | How closely the animal tracks a 3D velocity, including an ascent or dive |
| `recover` | Whether the animal regains control after a disturbance |

Hold ranks 10-second trials. A separate 20-second endurance check compares
the selected policy with neutral controls. The other three tasks run for
40 seconds. Each `follow_direction` episode requests a fixed bearing, elevation and speed.
The episode plots compare the requested and measured paths in X, Y and Z.
Use a new policy or a Hold checkpoint of the same species when moving from
the earlier horizontal-only follow task.

To try one PPO update locally, run these examples from the repository root. Use fresh output directories. The command line uses the same default budgets as the notebook.

```bash
python -m pip install -c constraints.txt -e ".[train]"
python -m examples.shared.train_marine keuppia_levante --behavior hold --timesteps 5120 --output /tmp/keuppia-hold
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior follow_direction --timesteps 5120 --output /tmp/fin-direction
```

Each run compares the policy and neutral controls on the same starts at 2 ms and 1 ms. Begin with `reports/summary.md` and `reports/report.png`. Check `reports/pairs.csv` for timestep disagreements and `reports/episodes.csv` for the first limit each trial crossed. Evaluations measure whole-body water forces and mechanical work by default. For *Keuppia*, work measures what the jet and tendons transfer to the body. It excludes energy carried away by expelled water. See the [swimming task definitions](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/shared/SWIMMING.md) for the criteria.

To check the saved *Keuppia* policy on two more starts, load its checkpoint with zero additional decisions. Only load checkpoints you trust.

```bash
python -m examples.shared.train_marine keuppia_levante --behavior hold \
    --checkpoint /tmp/keuppia-hold/hold.zip --timesteps 0 --eval-seeds 9002 8007 \
    --record-forces --output /tmp/keuppia-check
```

### Reproduce the fin steering pilot

The earlier *Nanaimoteuthis* pilot uses a single steering action. Its fins keep driving forward even at zero steering. The pilot tests a turn against a one-second yaw disturbance on 60 combinations of target, starting bearing and disturbance. Its scripted controller passed all 60 cases with the present body. The [original PPO study](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md#14-ppo-with-the-distilled-tasks) used an earlier model.

```bash
python -m examples.shared.train_marine nanaimoteuthis_haggarti --behavior heading_pilot --seed 0 --timesteps 65536
```
