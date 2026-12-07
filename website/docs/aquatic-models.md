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
| Hold fins neutral | 0.000 m | 0.000 m | 0.00° | 0.000 m |
| Straight | 2.406 m | 0.000 m | 0.00° | 0.097 m |
| Left turn | 1.797 m | +0.983 m | +20.53° | 0.091 m |
| Right turn | 1.797 m | −0.983 m | −20.53° | 0.091 m |

A fifth trial repeats the straight strokes with water forces disabled. Its center of mass shifts at most 0.64 mm. All five trials recorded zero contacts. To check numerical sensitivity, rerun the validator with `--timestep-factor 0.5`. At half the original 4 ms timestep, straight travel was 2.399 m and the two turns reached ±20.52°. [Recorded swim validation and input hashes](https://github.com/kuds/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/validation.json)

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

For fully submerged models, include `../shared/still_seawater.xml` from an MJCF in `examples/<species>/`. The preset applies a uniform density of 1,025 kg/m³, dynamic viscosity of 0.00105 Pa·s and zero current throughout the scene. *Nanaimoteuthis* uses MuJoCo's ellipsoid fluid forces on selected geoms and applies gravity compensation to each link as a neutral-buoyancy approximation. That approximation omits a restoring torque from an offset center of buoyancy, so a roll or pitch offset persists and turns forward strokes into a climb or dive. For a species with known displaced volume and center of buoyancy, apply the buoyant force there. The uniform medium is suitable for comparing prescribed strokes. Resolving fin wakes or flow at the surface calls for a different fluid model.

MuJoCo 3.10's ellipsoid model applies only the velocity-dependent half of potential-flow added mass. The engine disables the acceleration reaction, so every link accelerates with its dry inertia. For *Nanaimoteuthis* the omitted inertia is about 2,900 kg in heave for the whole animal (dry mass 2,842 kg) and about 400 kg broadside on each 80 kg fin. The retained half supplies about a third of the fins' thrust. Adding the missing term consistently shortens the straight trial to about 2.2 m and the scripted turns to about ±13°. Before trusting accelerations, turn rates or servo tuning for a new swimmer, compare `model.opt.density * model.geom_fluid[:, 6:12]` (each geom's added mass and inertia) with its body masses. [Cephalopod physics review](https://github.com/kuds/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) · [Shared water preset and measurements](https://github.com/kuds/mesozoic-labs/tree/main/examples/shared#add-another-fully-submerged-animal) · [MuJoCo fluid forces](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html)

A new swimmer can pass its compiled MJCF, body name and controller to `examples.shared.open_water.sample_swimmer(model, root_body, control, seconds)`. The body must contain the moving animal as its subtree and face along local +X. The controller receives `(model, data)` and sets actuator commands each physics step. The returned trace contains poses for replay, and `trace.metrics()` reports displacement, turn angle, depth change and peak simultaneous contacts. Record a neutral control and a fluid-off run alongside the commanded motions. Set tolerances for the new body size and stroke period.

## Train the preliminary control tasks

Two standalone Gymnasium tasks in the source checkout build on these models. The SB3 species dropdown covers only the registered land environments.

- `FinHeadingEnv` starts the giant at rest on a random bearing within ±8° and steers it toward a target bearing, also within ±8° of the same fixed direction, so a turn can reach 16°. Each action shrinks one inside fin's pitch command, as the scripted turns do. Partway through, an unseen yaw couple pushes the animal off course for one second. Its size, up to 450 N·m either way, and its onset, between 4 and 8.5 seconds, are drawn at reset. It stands for a brief sideways load, such as an eddy or a bump against the arm crown, and is about 1.3 times the fins' full steering moment. Uncorrected, it turns the animal up to about 3°. Within 12 seconds the animal must hold the target to a mean error of 1° over the final second while turning no faster than 0.5°/s on average, swim at least 1 m forward along its starting bearing and stay within 0.4 m of its starting depth.
- `TendonReachEnv` pulls line A, or lines B and C together, at up to 0.22 N per line to move Keuppia's tip to a lateral target within ±30 mm. Each episode sets the animal down at a random offset within ±25 mm along the same axis, so the settled tip starts that far from the targets' origin. At a random time between 0.8 and 1.3 seconds, a knock moves the animal at once to a new random place within the same ±25 mm, drawn independently of the start. The arm moves with the crown and keeps its shape, and the knock shows only in the error and tip speed it causes. `knock_y_m` is where the animal ends up, so pinning it equal to `start_y_m` gives an episode with no knock. Over the final second of the 3-second episode the tip must average within 5 mm of the target, and its lateral speed, averaged over that second, must not exceed 0.5 mm/s.

Each task observes its target and the current error, and the random start shows only in that error. Still water and the flat deck treat every start alike, so a fixed command schedule makes the same move from each start. On the swimmer such a schedule can hold a target only from a band of starts at most twice the hold tolerance wide, at most an eighth of the starts. On the tabletop the knock overrides the start, and the same holds for the place it lands: a fixed schedule holds a target only for knocks to a band of places at most 10 mm wide, a fifth of the range. The dynamics are deterministic, though, so without a disturbance a policy could read the error once at the start and then play a fixed move. The couple and the knock prevent that: a move fixed at reset to reach the target undisturbed, even one chosen for the first error, misses once the disturbance shifts the result by more than about the tolerance, and one aimed off the target holds only the disturbances that bring it back within the tolerance. Replaying the scripted controller's commands recorded for the same first error with no disturbance held 36–39% of random swimmer episodes and 18–21% of random tabletop episodes. The best fixed schedule for each move holds about 40% of swimmer episodes and about 20% of tabletop ones (at most 20% in expectation). The tasks need feedback after the disturbance, not continuous feedback, because one more reading after it is enough. A swimmer policy that read the heading and yaw rate again at 9 seconds, inferred the couple and then played commands simulated from that estimate held all 40 random episodes tested, and 39 of them reading at 8.6 seconds. A tabletop policy that did nothing until 1.4 seconds, read the error once and then played the scripted controller's commands simulated from that state held all 1,400. The knock overrides the start, so the tabletop no longer needs the error read at reset.

The tabletop task changes two settings of the reference model. It raises `impratio` to 1000, so the deck holds the arm like dry Coulomb friction instead of letting it creep. It also freezes the seven passive arms, which never touch the active arm. The active arm's motion is unchanged, and the task runs 1.7 to 2.3 times as many decisions per second as the reference model. Friction holds the arm wherever it stops, so no single tension maps to one position, and the tip starts to slide only near 0.04 N. The scripted controller aims at the target measured from the arm's own rest position, which moves with the animal. It estimates that position from the observed line lengths, to about 1 mm rms, so it follows the animal after a knock. At full action the B and C pair moves the tip about 22% farther than line A (69 against 56 mm), because of how the lines are routed near the tip. The target, start and knock bounds keep the largest move, 55 mm, within line A's reach.

The swimmer's turning partly relies on the added-mass simplification described above. Holding a full action for 12 seconds turns this model about 20°, and about 13° once the missing term is added. The scripted controller, 3 × error − 0.75 × yaw rate (in degrees and degrees per second), can turn about 19° and still stop within the episode. The largest turn, 16°, needs about 19° against the strongest couple, so it sits at the edge of reach. With the missing term added it would be out of reach. The earlier gains, error/2 − rate/4, eased off about 3° before the target and ended that turn still turning about 0.5°/s.

Install the training dependencies from the repository root with `python -m pip install -c constraints.txt -e ".[train]"`. The following commands train PPO for 16,384 decisions on the tabletop and 65,536 on the swimmer, which needs the larger budget to recover from a late couple in time. They then score the policy and the scripted feedback controller on six signed targets, at a third, two thirds and nine tenths of each bound, each from five starts at 0, ±0.45 and ±0.9 of the start bound (30 pairs), under each of the task's evaluation disturbances, and print JSON. The swimmer runs each pair under the strongest couple each way, both at the latest onset of 8.5 seconds (60 episodes). Under the same commands the two couples leave the final bearing 5.1–5.8° apart, more than twice the hold tolerance, and nothing observed before 8.5 seconds tells them apart. A swimmer policy that ignores the error can hold each target from at most one start under each couple (12 of 60), and one that reads nothing after 8.5 seconds can hold at most one of each pair of couples: half the evaluation. The tabletop runs each pair under four knocks at the latest time, 1.3 seconds, to −22.5, −7.5, 7.5 and 22.5 mm (120 episodes). The knock overrides the start, so a tabletop policy that reads nothing after 1.3 seconds can hold each target and start under at most one knock, 30 of 120; the knock shows in the tip speed as well as the error, so ignoring only the error is not enough. Doing nothing already holds 30. On one core, scoring a controller takes about 45 seconds on the swimmer and 14 on the tabletop.

```bash
python -m examples.shared.train_marine keuppia_levante --seed 0
python -m examples.shared.train_marine nanaimoteuthis_haggarti --seed 0 --timesteps 65536
```

The script runs PyTorch on one thread, so a seed gives the same JSON on a machine whatever its core count. In the [cephalopod physics review](https://github.com/kuds/mesozoic-labs/blob/main/docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md#14-ppo-with-the-distilled-tasks)'s runs, on a shared four-core machine, a run took about 2 minutes for the tabletop and 15 minutes for the swimmer. The tabletop policies held 120 and 118 of the 120 episodes, so they used what they observed after the knock; seed 1's two misses held within 3.6 mm but were still moving 0.65 and 0.76 mm/s. At 16,384 decisions the swimmer policies held 0 and 3 of 60: they had not learned to recover from the late couple, and ended up to 2.5° off or still turning up to 1.0°/s. At 65,536 decisions both swimmer seeds held all 60, within 0.29° and turning at most 0.34°/s.

To train with your own settings, construct an environment directly. Run this in `python` or a notebook started at the repository root, because `examples` is part of the source checkout and is not installed:

```python
from stable_baselines3 import PPO

from examples.keuppia_levante.training import TendonReachEnv
from examples.shared.train_marine import evaluate

policy = PPO("MlpPolicy", TendonReachEnv(), device="cpu").learn(16_384)
rows = evaluate(TendonReachEnv(), lambda obs: policy.predict(obs, deterministic=True)[0])
print(sum(row["is_success"] for row in rows), "of", len(rows), "episodes held their target")
```
