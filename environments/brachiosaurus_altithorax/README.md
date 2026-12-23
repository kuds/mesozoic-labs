# Brachiosaurus altithorax

A sauropod-inspired quadruped with a long, articulated neck, a tapering tail and shoulders that stand higher than its
hips. It is built for learning to stand and to walk. Its level-ground reference walk has four beats, with at least two
feet carrying weight throughout the measured strides.

## Models

| | Anatomical |
|---|---|
| Species / embodiment | `brachiosaurus_altithorax` / `anatomical` |
| Gymnasium ID | `MesozoicLabs/BrachiosaurusAltithorax-Anatomical-v0` |
| Environment | [`BrachiosaurusAltithoraxAnatomicalEnv`](anatomical/env.py) |
| MuJoCo model | [`brachiosaurus_altithorax_anatomical.xml`](anatomical/assets/brachiosaurus_altithorax_anatomical.xml) |
| Stage configs | [`configs/brachiosaurus_altithorax/anatomical/stages.toml`](../../configs/brachiosaurus_altithorax/anatomical/stages.toml) |
| Catalog entry | [Brachiosaurus altithorax (Anatomical)](../../docs/SPECIES_CATALOG.md#brachiosaurus_altithorax-anatomical) |
| Model page | [mesozoiclabs.com/docs/models/brachiosaurus_altithorax/anatomical](https://mesozoiclabs.com/docs/models/brachiosaurus_altithorax/anatomical) |

The catalog lists the compiled model specifications, stage budgets, gates and published results.

## Anatomical review

- **Size.** In the standing display pose the skin spans 5.36 m horizontally, 0.83 m across and 3.10 m vertically.
  The shoulder and hip joints sit 1.12 m and 1.01 m above the ground at home. The model humerus and femur measure 0.540 m
  and 0.535 m between joints, about one quarter the lengths of the type specimen’s bones. Riggs measured 2.04 m
  and 2.03 m on FMNH P 25107. Taylor restored the weathered end of the humerus to an estimated complete length
  of 2.16 m. The simulator uses a separately assigned mass of 175.3 kg. Loads and speeds apply at model scale.
  [Riggs (1904), p. 241](https://archive.org/details/riggs1904-brachiosaurus-altithorax-good-scan) ·
  [Taylor (2009)](https://doi.org/10.1671/039.029.0309)
- **Forelimb.** The 0.540, 0.360 and 0.150 m segments approximate the proportions of the humerus, radius and
  first metacarpal from the Potter Creek specimen (2.06, 1.34 and 0.57 m, table 10). Its assignment to this species
  is tentative. [D’Emic and Carrano (2020)](https://doi.org/10.1002/ar.24198)
- **Joints.** Position servos drive four neck pitch joints, neck yaw and head pitch. In each limb, servos drive
  shoulder or hip pitch and roll, elbow or knee flexion, wrist or ankle flexion, and the toe joint. The elbows and
  hind knees fold in opposite directions. Four servos drive pitch at the first three tail joints and yaw at the base.
  The final joint is a passive spring.
- **Feet.** The compact forefoot carries weight through a near-vertical metacarpus. The longer hindfoot has an
  inclined metatarsus, a fleshy heel and three claws on the inner digits. On level ground each foot stands on one
  smooth sole ellipsoid, sized differently for forefoot and hindfoot. The claws and sculpted soft tissue are visual
  only. The contact forces describe the whole foot. The hind pad follows comparative sauropod biomechanics.
  [Jannel et al. (2022)](https://doi.org/10.1126/sciadv.abm8280)
- **Neck and tail.** The holotype lacks a skull and neck and preserves only the base of the tail. The tall head
  carriage, available joint motion and distal tail are reconstructions. In simulation the neck holds the head up
  under the neutral command, and the snout lowers and recovers under a browsing command.
- **Skin.** The scale texture draws on the rounded to polygonal scales preserved in other sauropods, including
  *Haestasaurus*. The body-wide distribution of scales, shading and skin coloration are artistic choices.
  [Pittman et al. (2022)](https://doi.org/10.1038/s42003-022-03062-z)
- **Known limits.** The reference walk covers one slow speed on flat ground. The command panel checks
  motion and footfalls separately from the training return. Published training results come from earlier
  versions of the model.

The full review, with measurements, sources, standing balance, the walking trials and browsing, is
[docs/reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md](../../docs/reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md).

From the repository root, run `python -m environments.brachiosaurus_altithorax.scripts.measure_anatomy` to
measure the visible home pose, the joint spans and the forelimb load during a 20 s stand.

## Reference walk

A scripted controller ([`scripts/reference_walk.py`](scripts/reference_walk.py)) shows that the model can walk under
its own servos. It asks for a lateral-sequence walk with diagonal couplets (left hind, left fore, right hind, right
fore). Sauropod trackways motivate this choice. Their trackmakers are of uncertain species. Joint servos, gravity
and floor contact determine the resulting motion. [Lallensack and Falkingham (2022)](https://doi.org/10.1016/j.cub.2022.02.012)

Run the controller from the repository root.

```bash
python -m environments.brachiosaurus_altithorax.scripts.reference_walk
python -m environments.brachiosaurus_altithorax.scripts.reference_walk --seed 3 --reset-noise 0.05
```

The walk runs nine strides and measures the six after startup. It prints a JSON report: touchdown order, forward
speed, stride period and length, duty factor, swing clearance and loaded elbow and knee flexion per foot, the fewest
feet loaded at once, airborne substeps, contact slip, and the torso's bob, pitch and roll. The first command starts
from a noise-free reset; `--seed` and `--reset-noise` start from a perturbed pose.
[`tests/test_reference_walk.py`](tests/test_reference_walk.py) checks the walk,
[`tests/test_com_stance_quality.py`](tests/test_com_stance_quality.py) checks standing balance, and the
[walking replay](https://mesozoiclabs.com/videos/brachiosaurus_altithorax_anatomical_reference_walk.mp4) shows the
noise-free run with its measured contacts.

## Run the model

From the repository root:

```bash
pip install -e .              # the environments: MuJoCo, Gymnasium and NumPy
pip install -e ".[train]"     # adds Stable-Baselines3 and PyTorch, for training
pip install -e ".[test]"      # adds pytest, for the tests

python -m environments.brachiosaurus_altithorax.scripts.view_model --embodiment anatomical
python -m environments.brachiosaurus_altithorax.scripts.test_env --embodiment anatomical
pytest environments/brachiosaurus_altithorax/tests
```

`view_model` prints the model's bodies, joints and actuators and opens MuJoCo's interactive viewer. It needs a
display; on macOS, run it with `mjpython` instead of `python`. `test_env` is a smoke test: it resets and steps the
environment and checks the reward components, determinism and observation bounds over short random rollouts.
`--render`, `--episodes` and `--steps` adjust it.

## Training

Every model trains from the repository root through one command:

```bash
python -m environments.shared.train --species brachiosaurus_altithorax --embodiment anatomical curriculum --algorithm ppo
```

It trains hold, then locomote, each warm-started from its parent in `stages.toml` and run with the budget of its
stage config. The food reach that followed the locomote stage was removed with every hunt node (decision D-D59). To
reuse the certified hold of an earlier run and train only what is missing:

```bash
python -m environments.shared.train --species brachiosaurus_altithorax --embodiment anatomical \
    curriculum --algorithm ppo --trunk-from <earlier_run_dir> --output-dir <new_run_dir>
```

In [`notebooks/sb3_training.ipynb`](../../notebooks/sb3_training.ipynb), set `SPECIES = "brachiosaurus_altithorax"`,
`EMBODIMENT = "anatomical"` and `BEHAVIOR` to `"hold"` or `"locomote"`. The
[behavior recipes guide](https://mesozoiclabs.com/docs/training/recipes) covers stopping at a behavior, retraining a
stage and the notebook settings; the [quick start](https://mesozoiclabs.com/docs/getting-started/quick-start) shows
how to evaluate a checkpoint.

Species notes:

- **Published clips.** The published training clips predate physics revision 6, so a policy for the current model
  must be trained and evaluated again. The 2026-07-18 result summary they came with was deleted with the hunt nodes
  (decision D-D59; `results/README.md`). Checkpoints from policy interface r11 or earlier fail the plant
  check and cannot seed a warm start or `--trunk-from`: r11 declared the model SB3-only (note 23), and r12 removed the
  food and made the observation heading-free (`configs/plant_versions.toml`).
- **Reference walk speed.** The reference walk (about 0.35 m/s) sits just below the locomote stage's commanded cruise
  range (0.375-0.75 m/s). At a command it matches it passes the whole locomote gate since decision D-D64 (it failed
  the tracking bars when they were scored per step), but on the committed panel it clears the cruise bars only at the
  slowest commands. It shows what the plant can do mechanically, not a gait that passes the committed gate.

## Task and rewards

The trained tasks are the hold and locomote stages; the food reach, the hunt that followed the locomote stage, was
removed by decision D-D59. Its reward terms, its `food_reached` termination and its constructor arguments (with the
replay-camera widening they switched on) are gone from the code, and the model declares no success key. The food
target and its observation channels went with it in policy interface r12 (physics r7), so the scene holds only the
animal and the floor. Under the hold stage the forward and heading terms measure along the heading the animal spawns
with. The head-tip site and its position sensor stay.

**The hold stage tests support at six headings.** Each leg must carry at least 12% of the measured
leg load over the scored window. The ellipsoid soles are checked for excess tilt.
Each heading needs 38 of 40 complete episodes. At least 37 of the same 40 seeds must be clean
at every heading. See the [calibration and controls](../../docs/investigations/QUADRUPED_HOLD_2026_12.md)
before using a hold checkpoint for locomotion.

**The locomote stage follows a live command** (decision D-D62); the hold stage runs no command. Each locomote episode
draws one request at reset and holds it for the whole 10 s episode: a forward cruise at 0.375-0.75 m/s along a heading
up to 0.26 rad (15 degrees) off the spawn heading, or, in about 15% of episodes, an exactly zero command, which asks
the animal to stand still. The command is the observation's last three values. A Gaussian term pays tracking the
commanded velocity and yaw rate (weight 2.5); it subsumes the forward, heading and sideways terms, which the locomote
stage sets to 0, and the terms that read a forward direction measure along the commanded heading. On a zero command a
stand block (`stand_weights_from_hold`, 9 weights) pays the hold stage's reward weights, so zero means stand still,
not march in place. The commanded speeds ramp from 0.25 of their end values to the full range over the first 2M
training steps. The standing-idle penalty is not paid on a zero command. After training the locomote stage is judged
on its `command_tracking/v1` panel: the cruise family's survival and success bounds, the stand family's hold and the
quadruped gait clause (pair alternation, limb duty, the flight cap) and the lead-swap bar. The bars are provisional,
and no controller has yet passed the committed panel. The reference walk's hind-pair alternation is close to
its bar (decision D-D62 (16)). The tracking term and the
gate score a moving command on the trailing mean of the last 1.40 s, one stride of the reference walk (`[commands]
tracking_window_s`, decision D-D64): at a command it matches the reference walk reads tracking quality 0.98 (0.34 a
step on its own) and is in tolerance on every step after the settle.

The observation reads no world heading: it uses the torso's projected gravity and its velocity in a gravity-aligned
heading frame, beside the joint positions and velocities, the torso gyro and accelerometer, one touch channel per foot
and the command. Before that revision it read the world-frame torso quaternion and velocity and the food direction and
distance. Actions are offsets from the MJCF `home` controls: zero holds the standing pose, and -1 and +1 reach each
actuator's limits. The docstring of [`base_env.py`](base_env.py) gives both layouts.

The main reward groups:

- **Survival and posture:** an alive bonus, a fall penalty, and penalties on tilt and nosedive with a torso-height
  term.
- **Command tracking** (locomote): the Gaussian of the velocity and yaw-rate errors against the command.
- **Progress:** forward velocity and heading along the spawn heading (the commanded heading on the locomote stage),
  with penalties on backward, sideways and drifting motion, spin, speed above a threshold and standing idle; the
  locomote stage sets the forward, heading and sideways weights to 0.
- **Gait quality** includes penalties on torso and tail-tip angular velocity and on jerky actions.
  The diagonal touchdown history can stay high while standing. It remains available for diagnostics
  with `gait_symmetry_weight = 0.0`. The command panel checks actual footfalls on the floor.
- **Effort:** an energy penalty on actuator use.

The weights are the `BrachiosaurusAltithoraxEnv` constructor defaults in `base_env.py`, where most terms are off,
overridden by the `[env]` table of each stage TOML in
[`configs/brachiosaurus_altithorax/anatomical/`](../../configs/brachiosaurus_altithorax/anatomical/). An episode ends
when the torso height leaves its healthy range or the torso tilts too far, or when the torso, belly, head or distal
tail touches the floor. The thresholds are in `base_env.py`.

## Files

| Path | Contents |
|---|---|
| [`base_env.py`](base_env.py) | `BrachiosaurusAltithoraxEnv`, the species base: task, observation, action mapping, rewards and termination |
| [`anatomical/env.py`](anatomical/env.py) | `BrachiosaurusAltithoraxAnatomicalEnv`, the registered model, with its foot contact geoms |
| [`anatomical/assets/`](anatomical/assets/) | The MJCF model and its skin texture |
| [`data/`](data/) | The review's figure |
| [`scripts/`](scripts/) | The viewer (`view_model.py`), the smoke test (`test_env.py`), the reference walk (`reference_walk.py`) and the surface generator (`axial_surface.py`) that rebuilds the meshes, articulated skin and texture |
| [`tests/`](tests/) | Environment, reward, actuator-bound, static-balance, stance-quality and reference-walk tests |

## Further reading

- [Anatomical review](../../docs/reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md): proportions, feet, standing balance,
  the reference walk's measurements, browsing and limits.
- [Gait audit, 2026-09](../../docs/investigations/GAIT_AUDIT_2026_09.md): replays of the July walker, a neck-pumping
  bound on an earlier plant, and why the earlier locomotion reward paid a standing statue.
- [Stance-hack audit, 2026-10](../../docs/investigations/STANCE_HACK_AUDIT_2026_10.md), §3.6: the zero-action statue on
  an earlier plant.
- [Training review](../../docs/investigations/TRAINING_REVIEW.md): the first Brachiosaurus runs (February–March 2026),
  with a stage-2 review.
- [Direction following and terrain](../../docs/TRAIN_DIRECTION_AND_TERRAIN.md): the pilot behaviors in
  `configs/brachiosaurus_altithorax/anatomical/behaviors/`, trained by
  `python -m environments.shared.train_behaviors`.
- [Plant revisions](../../configs/plant_versions.toml): what changed in each physics, policy-interface and visual
  revision of the model, tracked under the [plant contract](../../docs/PLANT_CONTRACT.md).
