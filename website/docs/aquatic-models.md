---
title: Aquatic models
description: Run the scripted Nanaimoteuthis fin and Keuppia tendon trials in MuJoCo, and reuse the water model for another animal.
---

# Aquatic models

Two marine cephalopods answer different engineering questions. Can a pair of fins propel and steer an 8 m animal through still water? Can tendons curl and release a life-size octopus arm on a tabletop? Both experiments run directly in MuJoCo with scripted actuators. You can inspect the models and reproduce the measurements before developing a learning task.

| Model | What the trial measures | Watch |
| --- | --- | --- |
| *Nanaimoteuthis haggarti*, 8.00 m in the neutral pose | Whole-animal travel and change of heading over six fin strokes | [Swim replay and animal profile](/animals/nanaimoteuthis_haggarti#replay) |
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
| Hold fins neutral | 0.000 m | 0.000 m | 0.00° | 0.000 m |
| Straight | 2.406 m | 0.000 m | 0.00° | 0.097 m |
| Left turn | 1.797 m | +0.983 m | +20.53° | 0.091 m |
| Right turn | 1.797 m | −0.983 m | −20.53° | 0.091 m |

A fifth trial repeats the straight strokes with water forces disabled. Its center of mass shifts at most 0.64 mm. All five trials recorded zero contacts. To check numerical sensitivity, rerun the validator with `--timestep-factor 0.5`. At half the original 4 ms timestep, straight travel was 2.399 m and the two turns reached ±20.52°. [Recorded swim validation and input hashes](https://github.com/kuds/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/validation.json)

Ikegami and colleagues identified *Nanaimoteuthis* as a long-bodied finned octopus from the shape of its fossil lower jaws. They used the proportions of living relatives to estimate total length. The 8 m span, fin contours, arm poses and stroke timing are choices for this reconstruction. The visible arm web, central row of suckers and paired filaments called *cirri* draw on living finned octopuses. The fossil jaws leave the exact appearance of these tissues and the skin color open. [Living cirrate anatomy](https://doi.org/10.1016/j.dsr.2022.103706) · [Ikegami et al., *Science* (2026)](https://doi.org/10.1126/science.aea6285)

## How the small arm curls

The *Keuppia* holotype preserves a 112 mm mantle and eight arms roughly 202 mm long. Its arms bear two rows of circular suckers that decrease in size toward the tips. In the model, the rims and recessed centers of those suckers follow the bending arms. Skin color and eye detail are reconstruction choices. Three simulated cables run through guides spaced around the forward arm and anchor about 16 cm along it. An off-center pull bends that arm while the other seven arms respond passively to gravity and the deck. [Fuchs, Bracchi and Weis, *Palaeontology* (2009)](https://doi.org/10.1111/j.1475-4983.2008.00828.x)

During the six-second dry trial a 0.32 N pull shortened one cable by **2.23 mm** and moved the unloaded tip **107.4 mm**. A pull on the opposite pair followed by release brought the tip within **1.26 mm** of its starting point. This measures a fixed-base mechanism. Testing a physical arm would also require characterizing cable stretch, friction and actuator response. [Recorded arm validation](https://github.com/kuds/mesozoic-labs/blob/main/examples/keuppia_levante/validation.json)

## Add another marine animal

Keep the body, buoyancy assumptions, collision geometry, actuator commands and acceptance thresholds with the animal. Use specimen measurements to set the model scale and identify which soft tissues come from a living analogue. Attach arm surfaces and their suckers to the moving segments. Keep the contact and fluid-force geometry explicit so a change to the visible skin can be checked against the same scripted motion.

Choose the scene and measurements for the behavior you want to test.

| Behavior | Scene | Measurements |
| --- | --- | --- |
| Dry crawling | Gravity, a load-bearing surface and arm contact geoms | Forward travel, arm-ground forces, slip |
| Seafloor crawling | Submerged body with buoyancy and fluid forces, plus a colliding seabed | Travel, depth, arm-seabed forces, slip |
| Open-water swimming | Free body in the water preset with clearance from terrain | Center-of-mass travel, heading, vertical excursion, contacts |
| Crossing a shoreline | A water surface and a model that varies buoyancy and fluid forces with the immersed part of each link | Depth, submerged volume and load transferred to land |

For fully submerged models, include `../shared/still_seawater.xml` from an MJCF in `examples/<species>/`. The preset applies a uniform density of 1,025 kg/m³, dynamic viscosity of 0.00105 Pa·s and zero current throughout the scene. *Nanaimoteuthis* uses MuJoCo's ellipsoid fluid forces on selected geoms and applies gravity compensation to each link as a neutral-buoyancy approximation. That approximation omits a restoring torque from an offset center of buoyancy. For a species with known displaced volume and center of buoyancy, apply the buoyant force there. The uniform medium is suitable for comparing prescribed strokes. Resolving fin wakes or flow at the surface calls for a different fluid model. [Shared water preset and measurements](https://github.com/kuds/mesozoic-labs/tree/main/examples/shared#add-another-fully-submerged-animal) · [MuJoCo fluid forces](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)

A new swimmer can pass its compiled MJCF, body name and controller to `examples.shared.open_water.sample_swimmer(model, root_body, control, seconds)`. The body must contain the moving animal as its subtree and face along local +X. The controller receives `(model, data)` and sets actuator commands each physics step. The returned trace contains poses for replay, and `trace.metrics()` reports displacement, turn angle, depth change and peak simultaneous contacts. Record a neutral control and a fluid-off run alongside the commanded motions. Set tolerances for the new body size and stroke period.

### Training a swimming policy

The cephalopod trials use prescribed commands. To train a swimmer, wrap the free-body model in a Gymnasium environment with a reset pose and actions mapped to the fin actuators. Supply body-frame velocity, depth error, angular velocity, joint state and the requested heading or turn rate. Start with repeated straight swims, then vary the heading command. Score forward progress, heading and depth tracking over each rollout, and compare the policy with the scripted baseline from the same starting poses. A crawling policy would instead need a load-bearing surface and observations of arm contact. The site's [training recipes](/docs/training/recipes) describe the registered land environments.
