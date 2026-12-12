---
title: Aquatic models
description: Run the scripted Nanaimoteuthis fin and Keuppia tendon trials in MuJoCo, and reuse the water model for another animal.
---

# Aquatic models

Two marine cephalopods answer different engineering questions. Can a pair of fins propel and steer an 8 m animal through still water? Can tendons curl and release a life-size octopus arm on a tabletop? Both experiments include a scripted MuJoCo reference and a focused Gymnasium task. You can reproduce the reference motion and then train a policy on fin steering or tabletop arm positioning.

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
| Hold fins neutral | 0.000 m | 0.000 m | 0.00° | 0.166 m |
| Straight | 2.117 m | 0.000 m | 0.00° | 0.095 m |
| Left turn | 1.790 m | +0.323 m | +9.90° | 0.102 m |
| Right turn | 1.790 m | −0.323 m | −9.90° | 0.102 m |

The swimmer sinks with still fins. Two more trials use neutral buoyancy. With still fins the animal stays at rest. With straight strokes and water forces disabled its center of mass shifts at most 0.54 mm. All six trials recorded zero contacts. Rerun the validator with `--timestep-factor 0.25` for the 1 ms check. Straight travel then measures 2.115 m and the two turns reach ±9.92°. [Recorded swim validation and input hashes](https://github.com/kuds/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/validation.json)

Ikegami and colleagues identified *Nanaimoteuthis* as a long-bodied finned octopus from the shape of its fossil lower jaws. They used the proportions of living relatives to estimate total length. The 8 m span, fin contours, arm poses and stroke timing are choices for this reconstruction. The visible arm web, central row of suckers and paired filaments called *cirri* draw on living finned octopuses. The fossil jaws leave the exact appearance of these tissues and the skin color open. [Living cirrate anatomy](https://doi.org/10.1016/j.dsr.2022.103706) · [Ikegami et al., *Science* (2026)](https://doi.org/10.1126/science.aea6285)

## How the small arm curls

The *Keuppia* holotype preserves a 112 mm mantle and eight arms roughly 202 mm long. Its arms bear two rows of circular suckers that decrease in size toward the tips. In the model, the rims and recessed centers of those suckers follow the bending arms. Skin color and eye detail are reconstruction choices. Three simulated cables run through guides spaced around the forward arm and anchor about 16 cm along it. An off-center pull bends that arm while the other seven arms respond passively to gravity and the deck. [Fuchs, Bracchi and Weis, *Palaeontology* (2009)](https://doi.org/10.1111/j.1475-4983.2008.00828.x)

During the six-second dry trial a 0.32 N pull shortened one cable by **2.23 mm** and moved the unloaded tip **107.4 mm**. A pull on the opposite pair followed by release brought the tip within **1.26 mm** of its starting point. MuJoCo's default soft contacts let the loaded arm creep across the deck, so that figure is the 6-second reading of a tip still moving about 1 mm/s. With near-rigid Coulomb friction the arm stops about 3.2 mm from its start and stays there. This measures a fixed-base mechanism. Testing a physical arm would also require characterizing cable stretch, friction and actuator response. [Recorded arm validation](https://github.com/kuds/mesozoic-labs/blob/main/examples/keuppia_levante/validation.json)

## Add another marine animal

Keep the body, buoyancy assumptions, collision geometry, actuator commands and acceptance thresholds with the animal. Use specimen measurements to set the model scale and identify which soft tissues come from a living analogue. Attach arm surfaces and their suckers to the moving segments. Keep the contact and fluid-force geometry explicit so a change to the visible skin can be checked against the same scripted motion.

Choose the scene and measurements for the behavior you want to test.

| Behavior | Scene | Measurements |
| --- | --- | --- |
| Dry crawling | Gravity, a load-bearing surface and arm contact geoms | Forward travel, arm-ground forces, slip |
| Seafloor crawling | Submerged body with buoyancy and fluid forces, plus a colliding seabed | Travel, depth, arm-seabed forces, slip |
| Open-water swimming | Free body in the water preset with clearance from terrain | Center-of-mass travel, heading, vertical excursion, contacts |
| Crossing a shoreline | A water surface and a model that varies buoyancy and fluid forces with the immersed part of each link | Depth, submerged volume and load transferred to land |

For fully submerged models, include `../shared/still_seawater.xml` from an MJCF in `examples/<species>/`. The preset applies a uniform density of 1,025 kg/m³, dynamic viscosity of 0.00105 Pa·s and zero current throughout the scene. *Nanaimoteuthis* offsets 99.95% of each link's weight at its center of mass. This leaves 13.9 N of net weight and no passive righting torque. The load is a design choice based on the fins' lift capacity. For a species with known displaced volume and center of buoyancy, apply the buoyant force there. The uniform medium is suitable for comparing prescribed strokes. Resolving fin wakes or flow at the surface calls for a different fluid model.

MuJoCo 3.10's ellipsoid model supplies the velocity-dependent terms of added mass. The [swimmer solver](https://github.com/kuds/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/physics.py) also accounts for the water that accelerates with each moving segment, including roughly 400 kg broadside on each 80 kg fin. It recomputes the water inertia and the forces from the moving frames at every physics step. Load this swimmer with `model = load_swimmer()` and use `solver = AddedMass(model)`, `solver.step(data)` and `solver.forward(data)` for the complete calculation. The XML alone retains the neutral reference. [Cephalopod physics review](https://github.com/kuds/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) · [Shared water preset and measurements](https://github.com/kuds/mesozoic-labs/tree/main/examples/shared#add-another-fully-submerged-animal) · [MuJoCo fluid forces](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)

A new swimmer can pass its compiled MJCF, body name and controller to `examples.shared.open_water.sample_swimmer(model, root_body, control, seconds)`. Pass `step=solver.step` when using the added-mass solver. The body must contain the moving animal as its subtree and face along local +X. The controller receives `(model, data)` and sets actuator commands each physics step. The returned trace contains poses for replay, and `trace.metrics()` reports displacement, turn angle, depth change and peak simultaneous contacts. Record a neutral control and a fluid-off run alongside the commanded motions. Set tolerances for the new body size and stroke period.

## Train the preliminary control tasks

Two standalone Gymnasium tasks in the source checkout build on these models. The SB3 species dropdown covers only the registered land environments.

- `FinHeadingEnv` starts the giant at rest on a random bearing within ±4° and steers toward a target also within ±4°. The action reduces the inside fin's pitch amplitude. An unseen yaw couple of up to ±200 N·m pushes the animal for one second, starting between 4 and 8.5 seconds. The animal has 12 seconds to advance at least 1 m along its starting heading while staying within 0.4 m of its starting depth. Over the final second, mean absolute heading error must be at most 0.5° and mean absolute yaw rate at most 0.3°/s.
- `TendonReachEnv` pulls line A, or lines B and C together, at up to 0.22 N per line to move Keuppia's tip to a lateral target within ±30 mm. Each episode sets the animal down at a random offset within ±25 mm along the same axis, so the settled tip starts that far from the targets' origin. At a random time between 0.8 and 1.3 seconds, a knock moves the animal at once to a new random place within the same ±25 mm, drawn independently of the start. The arm moves with the crown and keeps its shape, and the knock shows only in the error and tip speed it causes. `knock_y_m` is where the animal ends up, so pinning it equal to `start_y_m` gives an episode with no knock. Over the final second of the 3-second episode the tip must average within 5 mm of the target, and its lateral speed, averaged over that second, must not exceed 0.5 mm/s.

Each task observes its target and the current error, and the random start shows only in that error. Still water and the flat deck treat every start alike, so a fixed command schedule makes the same move from each start. On the swimmer such a schedule can hold a target only from a band of starts at most twice the hold tolerance wide, at most an eighth of the starts. On the tabletop the knock overrides the start, and the same holds for the place it lands: a fixed schedule holds a target only for knocks to a band of places at most 10 mm wide, a fifth of the range. The dynamics are deterministic, though, so without a disturbance a policy could read the error once at the start and then play a fixed move. The couple and the knock prevent that: a move fixed at reset to reach the target undisturbed, even one chosen for the first error, misses once the disturbance shifts the result by more than about the tolerance, and one aimed off the target holds only the disturbances that bring it back within the tolerance. The tasks require a response after the disturbance. They do not establish continuous feedback because the disturbance ends before scoring.

The tabletop task changes two settings of the reference model. It raises `impratio` to 1000, so the deck holds the arm like dry Coulomb friction instead of letting it creep. It also freezes the seven passive arms, which never touch the active arm. The active arm's motion is unchanged, and the task runs 1.7 to 2.3 times as many decisions per second as the reference model. Friction holds the arm wherever it stops, so no single tension maps to one position, and the tip starts to slide only near 0.04 N. The scripted controller aims at the target measured from the arm's own rest position, which moves with the animal. It estimates that position from the observed line lengths, to about 1 mm rms, so it follows the animal after a knock. At full action the B and C pair moves the tip about 22% farther than line A (69 against 56 mm), because of how the lines are routed near the tip. The target, start and knock bounds keep the largest move, 55 mm, within line A's reach.

Full steering now turns the swimmer about 9.9° in 12 seconds. The scripted controller uses 4 × error − 0.8 × yaw rate (in degrees and degrees per second), clipped to the action bounds. It can stop the largest turn of 8° against the strongest opposing push. Zero steering still drives the fins forward. Station keeping and speed tracking are separate [controller experiments](https://github.com/kuds/mesozoic-labs/tree/main/docs/investigations/swimmer_hydrodynamics_2026_12).

Install the training dependencies from the repository root with `python -m pip install -c constraints.txt -e ".[train]"`. The following commands train PPO for 16,384 decisions on the tabletop and 65,536 on the swimmer. These are example budgets. They then score the policy and the scripted feedback controller on six signed targets, at a third, two thirds and nine tenths of each bound, each from five starts at 0, ±0.45 and ±0.9 of the start bound (30 pairs), under each of the task's evaluation disturbances, and print JSON. The swimmer runs each pair under the strongest couple each way, both at the latest onset of 8.5 seconds (60 episodes). With straight strokes the two pushes leave the final-second bearings about 2.4° apart, more than twice the hold tolerance. Nothing observed before 8.5 seconds tells them apart. A swimmer policy that ignores the error can hold each target from at most one start under each couple (12 of 60), and one that reads nothing after 8.5 seconds can hold at most one of each pair of couples: half the evaluation. The tabletop runs each pair under four knocks at the latest time, 1.3 seconds, to −22.5, −7.5, 7.5 and 22.5 mm (120 episodes). The knock overrides the start, so a tabletop policy that reads nothing after 1.3 seconds can hold each target and start under at most one knock, 30 of 120; the knock shows in the tip speed as well as the error, so ignoring only the error is not enough. Doing nothing already holds 30.

```bash
python -m examples.shared.train_marine keuppia_levante --seed 0
python -m examples.shared.train_marine nanaimoteuthis_haggarti --seed 0 --timesteps 65536
```

The script runs PyTorch on one thread. With the revised hydrodynamics the scripted feedback controller passed 60 of 60 evaluation cases. The [original PPO study](https://github.com/kuds/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md#14-ppo-with-the-distilled-tasks) used the previous swimmer. Its PPO results and training budget still need to be rechecked on the revised model.

To train with your own settings, construct an environment directly. Run this in `python` or a notebook started at the repository root, because `examples` is part of the source checkout and is not installed:

```python
from stable_baselines3 import PPO

from examples.keuppia_levante.training import TendonReachEnv
from examples.shared.train_marine import evaluate

policy = PPO("MlpPolicy", TendonReachEnv(), device="cpu").learn(16_384)
rows = evaluate(TendonReachEnv(), lambda obs: policy.predict(obs, deterministic=True)[0])
print(sum(row["is_success"] for row in rows), "of", len(rows), "episodes held their target")
```
