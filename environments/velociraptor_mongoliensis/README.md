# Velociraptor mongoliensis

A life-size reconstruction of *Velociraptor mongoliensis*, a small feathered theropod. It walks on two weight-bearing
toes per foot and carries a raised sickle claw on each foot. The model is for learning to stand and to walk. It is a
research abstraction built on measured bones, not a validated model of how the animal moved.

## Models

| | Anatomical |
|---|---|
| Species / embodiment | `velociraptor_mongoliensis` / `anatomical` |
| Gymnasium ID | `MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0` |
| Environment | [`VelociraptorMongoliensisAnatomicalEnv`](anatomical/env.py) |
| MuJoCo model | [`velociraptor_mongoliensis_anatomical.xml`](anatomical/assets/velociraptor_mongoliensis_anatomical.xml) |
| Stage configs | [`configs/velociraptor_mongoliensis/anatomical/stages.toml`](../../configs/velociraptor_mongoliensis/anatomical/stages.toml) |
| Catalog entry | [Velociraptor mongoliensis (Anatomical)](../../docs/SPECIES_CATALOG.md#velociraptor_mongoliensis-anatomical) |
| Model page | [mesozoiclabs.com/docs/models/velociraptor_mongoliensis/anatomical](https://mesozoiclabs.com/docs/models/velociraptor_mongoliensis/anatomical) |

Dimensions, stage budgets, gates and published results are generated in the catalog entry; this page does not repeat
them.

## Anatomical review

- **Proportions.** The body has the evidence-based proportions of an adult the size of IGM 100/986 at life size, set in a
  crouched, bird-like leg posture under a level trunk. The leg bones are those of that specimen, with the lengths that
  its published photographs show, which are shorter than the printed ones. The skull follows MPC-D 100/25, an animal with
  a femur of nearly the same length. Parts that neither preserves are estimated from other specimens and from close
  relatives. The mass of 15 kg is chosen inside the range of the published estimates, and its split among the parts
  follows the reconstructed outline.
  [`tests/test_adult_proportions.py`](tests/test_adult_proportions.py) holds the model to these proportions.
- **Joints.** Position servos drive neck pitch and yaw, head pitch, each leg's hip pitch, hip roll, knee and ankle,
  each sickle claw, and four tail joints. The home keyframe is the standing equilibrium: the leg springs rest there and
  the home controls carry the body's weight, so zero action holds the stance.
- **Feet.** Each foot stands on a rounded pad under the metatarsophalangeal (MTP) joint and on digits III and IV,
  which are passive sprung hinges. Digit II rides raised on its own sprung hinge. Its claw is a force-limited servo
  and, like digit II's other bones, does not collide. The pad, digit III and digit IV each have a touch sensor and
  their own observation channel. The friction cone is elliptic, as on every species.
- **Tail, neck and arms.** Spring preloads carry the weight of the five-segment tail, and its distal end is rigid. The
  neck and skull are separate bodies; the skull collides with the floor and the neck does not. The feathered arms are
  welded to the trunk and do not collide.
- **Known limits.** The ankle bends only fore and aft, and the toes do not flex joint by joint. In the reference walk
  the feet land farther apart across than they step forward, unlike the narrow trackways of related animals. The
  plumage, color and soft-tissue outlines are reconstruction choices.

The full review, with the evidence, the previous and the revised body side by side, standing balance, walking
measurements, limits and sources, is
[docs/reviews/VELOCIRAPTOR_ADULT_PROPORTIONS_2026_12.md](../../docs/reviews/VELOCIRAPTOR_ADULT_PROPORTIONS_2026_12.md).
No policy has trained on this body yet. Every checkpoint of physics r6 / policy interface r16 or earlier is refused, so
Hold trains first. The [November review](../../docs/reviews/VELOCIRAPTOR_ANATOMICAL_REFERENCE.md) describes the previous
body.

## Reference walk

A scripted controller ([`scripts/reference_walk.py`](scripts/reference_walk.py)) shows that the model can stand and
walk under its own servos. It sends normalized actions through the ordinary Gym step, uses the measured pelvis motion
for feedback, plans alternate footholds and shifts support to the stance leg. MuJoCo computes the root motion, the
passive toes and every ground contact. Run it from the repository root:

```bash
python -m environments.velociraptor_mongoliensis.scripts.audit_motion --mode stand
python -m environments.velociraptor_mongoliensis.scripts.audit_motion --mode walk --seconds 35
```

`--mode stand` holds the home controls on level ground. `--mode walk` walks slowly straight ahead. Each command prints
a JSON report: touchdowns, stance duty, stride, swing clearance and contact slip per foot, the share of floor load on
the pad, digit III and digit IV, and the motion of the pelvis, head and tail. The stand report also gives how far the
center of mass lies inside the loaded contacts. `--seeds` and `--noise` repeat a trial from perturbed starts, and
`--skin-clearance` measures the rendered foot surface against the floor. The review names the runs behind its
tables, and [`data/reference_validation.json`](data/reference_validation.json) holds the measured data of the current
body. After a change of a mass, a length, the stance, a foot, a spring or a gain,
[`scripts/solve_preloads.py`](scripts/solve_preloads.py) computes the servo set points and spring preloads that hold the
home pose.
[`tests/test_reference_walk.py`](tests/test_reference_walk.py) checks the walk,
[`tests/test_com_stance_quality.py`](tests/test_com_stance_quality.py) checks standing balance, and the
[walking replay](https://mesozoiclabs.com/videos/velociraptor_mongoliensis_anatomical_reference_walk.mp4) shows the walk
with its measured foot contacts.

## Run the model

From the repository root:

```bash
pip install -e .              # the environments: MuJoCo, Gymnasium and NumPy
pip install -e ".[train]"     # adds Stable-Baselines3 and PyTorch, for training
pip install -e ".[test]"      # adds pytest, for the tests

python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical
python -m environments.velociraptor_mongoliensis.scripts.test_actuators --embodiment anatomical
python -m environments.velociraptor_mongoliensis.scripts.test_env --embodiment anatomical
pytest environments/velociraptor_mongoliensis/tests
```

`view_model` prints the model's bodies, joints and actuators and opens MuJoCo's interactive viewer, and
`test_actuators` opens the viewer with every actuator sweeping through its range. Both need a display; on macOS, run
them with `mjpython` instead of `python`. `test_env` is a smoke test: it resets and steps the environment and checks
the reward components, determinism and observation bounds over short random rollouts. `--render`, `--episodes` and
`--steps` adjust it.

## Training

Every model trains from the repository root through one command:

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical curriculum --algorithm ppo
```

It trains hold, then locomote, each warm-started from its parent in `stages.toml` and run with the budget of its
stage config. The strike that followed the locomote stage was removed with every hunt node (decision D-D59). To
reuse the certified hold of an earlier run and train only what is missing, name that run. Its hold must have trained on
this body (physics r7), and no such run exists yet:

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
    curriculum --algorithm ppo --trunk-from <earlier_run_dir> --output-dir <new_run_dir>
```

In [`notebooks/sb3_training.ipynb`](../../notebooks/sb3_training.ipynb), set `SPECIES = "velociraptor_mongoliensis"`,
`EMBODIMENT = "anatomical"` and `BEHAVIOR` to `"hold"`, `"recover"`, `"locomote"` or `"follow_direction"`. The
[behavior recipes guide](https://mesozoiclabs.com/docs/training/recipes) covers stopping at a behavior, retraining a
stage and the notebook settings; the [quick start](https://mesozoiclabs.com/docs/getting-started/quick-start) shows
how to evaluate a checkpoint.

Species notes:

- **Hold.** The hold passes on a hold-quality check of the floor forces under each foot, rolled at six headings
  after the stage ends, not on reward. The catalog entry lists its bars.
- **Mirror-symmetric hold (2026-12-14).** The hold trains with mirror-symmetric PPO, the mirror-KL part of the T. rex's
  hold recipe: the four `[ppo]` symmetry keys with the committed map
  `configs/velociraptor_mongoliensis/anatomical/mirror_map.json`, and the leg home-pose term at weight 1.0 and tolerance
  0.05. Launch hold-certification seeds with the notebook's `CRITIC_PHASE = False`, the same on both seeds (the first
  seed certified that way on 2026-12-16, on physics r6; decision D-D83), and the
  locomote session that follows with `CRITIC_PHASE = False` (the locomote recipe declares no critic phase, and the
  switch would re-phase the critic on the warm start); the
  [mirror-symmetry page](https://mesozoiclabs.com/docs/training/mirror-symmetry) has the evidence. Regenerate the map
  after any change to the MJCF or the policy interface (`python -m environments.shared.symmetry --write --species
  velociraptor_mongoliensis --embodiment anatomical`).
- **Measured constants.** Several hold constants are measured on the zero-action model: the settled pitch that the
  posture term centers on (`natural_pitch`), the settled tail and neck poses, and the starting action noise.
  `log_std_init = -2.30` in `hold.toml` gives σ 0.10, the edge of what the standing model survives: it holds 40/40
  episodes up to σ 0.10 and 38/40 at σ 0.11 (`tests/test_anatomical_noise_tolerance.py`). Re-measure them after any
  change to the MJCF.

## Task and rewards

The stages are Hold, Recover from pushes, Locomote and Follow Direction. The strike, the hunt that followed the
locomote stage, was removed by decision D-D59. Its reward terms, its `strike_success` termination and its constructor
arguments are gone from the code, and the model declares no success key. The prey sphere, its observation channels and
the claws' prey-only collision went with it in policy interface r15 and physics r6, so the scene holds only the animal
and the floor. The new body of physics r7 then retired every checkpoint of policy interface r16 or earlier. Under the
hold stage the forward and heading terms measure along the heading the animal spawns with.

**The locomote stage follows a live command** (decision D-D62); the hold stage runs no command. Each locomote episode
draws one request at reset and holds it for the whole 10 s episode: a forward cruise at 0.94-1.88 m/s along a heading
up to 0.26 rad (15 degrees) off the spawn heading, or, in about 15% of episodes, an exactly zero command, which asks
the animal to stand still. The command is the observation's last three values. A Gaussian term pays tracking the
commanded velocity and yaw rate (weight 2.5); it subsumes the forward, heading and sideways terms, which the locomote
stage sets to 0, and the terms that read a forward direction measure along the commanded heading. On a zero command a
stand block (`stand_weights_from_hold`, 17 weights) pays the hold stage's reward weights. A successful stand must also
travel at most 0.08 m net, support itself on both feet for at least 98% of steps and average at most 0.25 touchdowns
per foot per second after the first second. The commanded speeds ramp from 0.25 of their end values to the full range
over the first 2M training steps. After training the locomote stage is judged on its `command_tracking/v1` panel: the
cruise family's survival and success bounds, the stand family's hold and the biped gait clause, with no flight cap
since its cruise reaches Froude 0.82. The bars are provisional, and no controller has yet passed the committed panel
(decision D-D62 (16)). The tracking term and the gate score a moving command on the trailing mean of the last 0.63 s,
one stride of the reference walk (`[commands] tracking_window_s`, decision D-D64); at its own 0.230 m/s the reference
walk passes every bar on all 20 cruise episodes (quality 0.979, 0.760 a step on its own; at that command, inside the
velocity tolerance, even the model standing still on its zero action reads in tolerance). No gait has been measured in
the commanded 0.94-1.88 m/s range (the reference walk runs at 0.230 m/s), and with no flight cap the staggered-hop
risk of decision D-D61 (7) stays open (D-D62 (12)).

The observation reads no world heading: it uses projected gravity and the root velocity in a gravity-aligned heading
frame, beside the joint state, the pelvis gyro and accelerometer, one channel per foot touch sensor and the command.
Actions are offsets from the MJCF `home` keyframe: zero holds the standing pose, and -1 and +1 reach each actuator's
limits. The docstring of [`base_env.py`](base_env.py) gives both layouts.

The main reward groups:

- **Survival and posture:** an alive bonus, a posture term centered on the settled pitch, an optional nosedive
  penalty, and a fall penalty.
- **Command tracking** (locomote): the Gaussian of the velocity and yaw-rate errors against the command.
- **Progress:** forward velocity along the spawn heading (the commanded heading on the locomote stage), with optional
  backward, drift, sideways, spin and speed penalties; the locomote stage sets the forward, heading and sideways
  weights to 0.
- **Hold quality** (the hold stage, and the locomote stage's zero command): support under both feet, the home leg,
  tail and neck poses, and penalties on floor impacts, airborne physics substeps, action jerk and commands held at
  their limits.
- **Effort:** energy, action smoothness and tail stability.

The weights are the `VelociraptorMongoliensisEnv` constructor defaults in `base_env.py`, overridden by the `[env]`
table of each stage TOML in
[`configs/velociraptor_mongoliensis/anatomical/`](../../configs/velociraptor_mongoliensis/anatomical/). An episode
ends on a fall or launch, excessive tilt or a nosedive, the head tip or skull dropping too low, or the trunk, skull or
distal tail touching the floor. The thresholds are in `base_env.py`.

### Testing changes to Hold and Locomote

See the [three-species comparison](../../docs/reviews/THEROPOD_HOLD_LOCOMOTE.md) for stop thresholds,
tracking windows and checkpoint compatibility across the anatomical models.

Hold and zero-command Locomote lower the impact threshold from 3 to 2 body weights during the settling
window (steps 10 through 99 at 100 Hz). This preserves the reset grace period and the 0.5-point cap. The reward
uses summed foot touch. Certification checks ground contact independently. The new task identities require fresh
runs for comparisons. Preserve old checkpoints with the configuration and normalizer that produced them.

Run the transition diagnostic with a scripted control or a trusted policy and its adjacent VecNormalize sidecar.
It requests walking at 0 s, stopping at 3.5 s and resuming at 6.5 s in the same episode. The report includes
unreached phases after a fall. The official panel still issues one request per episode.

```bash
python -m environments.velociraptor_mongoliensis.scripts.walk_stop_walk --mode switch --speed 0.235 --seeds 16042 16043 16044
python -m environments.velociraptor_mongoliensis.scripts.walk_stop_walk --checkpoint path/to/stage2_final.zip --speed 0.94
```

For a paired PPO experiment, use fresh output paths. Each invocation trains a 4,096-step Hold parent and
loads that parent into both 16,384-step Locomote trials. Both final policies are evaluated using the baseline
reward at the start and end of the speed ramp. The same stands repeat across speed bands. Count them once.
These small panels and short runs measure initial learning only. They skip parent certification.

```bash
python -m environments.velociraptor_mongoliensis.scripts.compare_progress --seed 61 --output /tmp/raptor-61
python -m environments.velociraptor_mongoliensis.scripts.compare_progress --seed 62 --output /tmp/raptor-62
```

The experimental arm sets `[env] tracking_progress_fraction = 0.10` in memory. On a moving request of speed
`u`, it replaces 10% of the Gaussian bonus with `0.25 × max(0, 1 − |v − u| / u)`, where `v` is mean speed along
the requested heading over the last 0.63 s of this event. This keeps the maximum at 2.5 and leaves the stop
reward and tracking metrics unchanged. The default fraction is zero. Compare speed, support, foot slip,
alternation, flight, survival and the transition report before adopting a change. A higher return by itself
does not establish that the animal walks.

## Files

| Path | Contents |
|---|---|
| [`base_env.py`](base_env.py) | `VelociraptorMongoliensisEnv`, the species base: task, observation, action mapping, rewards and termination |
| [`anatomical/env.py`](anatomical/env.py) | `VelociraptorMongoliensisAnatomicalEnv`, the registered model |
| [`anatomical/assets/`](anatomical/assets/) | The MJCF model |
| [`data/`](data/) | The reference trials' measured data and views of the model |
| [`scripts/`](scripts/) | The viewer (`view_model.py`), the actuator sweep (`test_actuators.py`), the smoke test (`test_env.py`), the reference walk and motion audit (`reference_walk.py`, `audit_motion.py`), the walk, stop and restart trial (`walk_stop_walk.py`), the paired reward experiment (`compare_progress.py`), the solver of the home pose's preloads (`solve_preloads.py`), an actuator saturation report (`actuator_saturation_report.py`), the builder of the rendered surface (`build_integument.py`, `hide_surface.py`) and the film and figures of the review (`render_review.py`) |
| [`tests/`](tests/) | Proportion, environment, reward, actuator-bound, preload, static-balance, mirror-symmetry, noise-tolerance, stance-quality, viewer, motion-audit, reference-walk and walk-stop-walk tests |

## Further reading

- [Adult proportions](../../docs/reviews/VELOCIRAPTOR_ADULT_PROPORTIONS_2026_12.md): the evidence for the current body,
  what changed, standing balance and the reference walk's measurements.
- [November review](../../docs/reviews/VELOCIRAPTOR_ANATOMICAL_REFERENCE.md): the previous body.
- [Plant review](../../docs/reviews/VELOCIRAPTOR_PLANT_REVIEW.md): the anatomy and mechanics findings on the earlier
  model, with a status note on which are closed.
- [Stage 1 basin investigation](../../docs/investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md): why actions
  are offsets from the home keyframe and the posture term is centered on the natural lean.
- [Heading-free observations](../../docs/HEADING_INVARIANCE_DESIGN_2026_10.md): the design of the observation and of
  the six-heading hold check.
- [Direction following and terrain](../../docs/TRAIN_DIRECTION_AND_TERRAIN.md): the pilot behaviors in
  `configs/velociraptor_mongoliensis/anatomical/behaviors/`, trained by
  `python -m environments.shared.train_behaviors`.
- [Plant revisions](../../configs/plant_versions.toml): what changed in each physics, policy-interface and visual
  revision of the model, tracked under the [plant contract](../../docs/PLANT_CONTRACT.md).
