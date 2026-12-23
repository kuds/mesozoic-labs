# Tyrannosaurus rex

An adult *Tyrannosaurus rex* the size of FMNH PR 2081 ("Sue") at 21% scale: a heavy biped with a broad skull,
two-fingered arms and a long counterbalancing tail. It stands on a plantar pad and three forward toes per foot. The
model is for learning to stand, to recover from pushes and to walk. It is a research abstraction, not a validated
account of the animal's mechanics.

## Models

| | Anatomical |
|---|---|
| Species / embodiment | `tyrannosaurus_rex` / `anatomical` |
| Gymnasium ID | `MesozoicLabs/TyrannosaurusRex-Anatomical-v0` |
| Environment | [`TyrannosaurusRexAnatomicalEnv`](anatomical/env.py) |
| MuJoCo model | [`tyrannosaurus_rex_anatomical.xml`](anatomical/assets/tyrannosaurus_rex_anatomical.xml) |
| Stage configs | [`configs/tyrannosaurus_rex/anatomical/stages.toml`](../../configs/tyrannosaurus_rex/anatomical/stages.toml) |
| Catalog entry | [Tyrannosaurus rex (Anatomical)](../../docs/SPECIES_CATALOG.md#tyrannosaurus_rex-anatomical) |
| Model page | [mesozoiclabs.com/docs/models/tyrannosaurus_rex/anatomical](https://mesozoiclabs.com/docs/models/tyrannosaurus_rex/anatomical) |

Dimensions, stage budgets, gates and published results are generated in the catalog entry; this page does not repeat
them.

Recovery certification requires [a measured reference from a certified Hold policy](RECOVERY_CALIBRATION.md).
The posture limits from physics r7 are retired.

## Anatomical review

- **Proportions.** Every joint center, mass, center of mass and inertia is that of a 9.2-tonne adult times the scale.
  The hips stand 0.625 m up, 0.25 of the snout-to-tail length, and the visible animal is 2.56 m long. The
  [measurements and their sources](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/tyrannosaurus_rex/sculpt/adult.json) are kept with the art, and
  [`tests/test_adult_proportions.py`](tests/test_adult_proportions.py) holds the joint centers, the total mass and the
  center of mass to them. One thing departs from the adult: each foot stands 12 mm further out than in its narrow
  walking track, which keeps the inner toes of the two feet apart once the animal has settled.
- **Joints.** Position servos drive neck pitch and yaw, head pitch, each leg's hip pitch, hip roll, knee and ankle,
  and four tail joints. The three forward toes of each foot are passive sprung hinges. The hip-roll servos are stiff
  enough that the two legs together resist the body's sideways sway. The jaw does not open.
- **Feet.** Each foot rests on a rigid plantar pad and three hinged forward digits, each with its own touch volume.
  Digit III is the longest. The small raised hallux and the claw sheaths are visual only. The friction cone is
  elliptic, so the pads grip the same way at every heading.
- **Tail, head and arms.** Spring preloads carry the weight of the tail, neck and head with their servos near zero. The
  three proximal bodies of the tail articulate and the distal pair moves together. The arms are fixed to the trunk.
- **Known limits.** The reference walk sets its feet 0.17 m apart, side to side, wider than the nearly in-line steps of
  tyrannosaurid trackways. In that walk the pelvis rolls up to 7 degrees each way, and the outer toe carries more than
  the middle one. From 40 noisy starts it falls once in 20 s. With zero action the model falls under the standard push
  schedule on 38 of 40 starts.

The review of the current body, with the evidence, the choices made and the measurements, is
[docs/reviews/TREX_ADULT_PROPORTIONS_2026_12.md](../../docs/reviews/TREX_ADULT_PROPORTIONS_2026_12.md). The
[November review](../../docs/reviews/TREX_ANATOMICAL_REVIEW_2026_11.md) describes the earlier, longer-legged body.

## Reference walk

A scripted controller ([`scripts/reference_walk.py`](scripts/reference_walk.py)) shows that the model can stand and
walk under its own servos. It sends the same normalized joint commands a policy uses, places each swing foot with
inverse kinematics in a private workspace, and uses the measured foot load and body motion to shift weight. MuJoCo
computes the root motion, the passive toes and every ground contact. Run it from the repository root:

```bash
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode stand --seconds 20 --warmup 9
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode walk --seconds 30 --warmup 4
```

`--mode stand` holds the home controls on level ground. `--mode walk` walks straight ahead. Each command prints a JSON
report: touchdowns, stance duty, stride, swing clearance and contact slip per foot, the share of floor load on the pad
and toes, and the motion of the pelvis, head and tail. The stand report also gives how far the center of mass lies
inside the loaded contacts. `--noise` and `--seeds` repeat a trial from perturbed starts, `--actuators` adds force and
joint-limit margins, and `--trace FILE.npz` saves the first seed's poses, foot forces and clearances. The walk moves
at 0.586 m/s, the speed estimated for a life-size adult scaled to this model at the same Froude number. In code,
`ReferenceWalk.brake(strides)` slows it to a stand that many strides after the start. The review of the current body
gives the exact runs behind its tables. The November review gives the command that replays archived PPO walking
checkpoints on the physics r11 model ([`scripts/replay_walk.py`](scripts/replay_walk.py),
which runs in a checkout of `3368abe` or earlier: the current environment refuses the archived configs' bite and prey
arguments and observes 59 values, not their 63). [`tests/test_reference_walk.py`](tests/test_reference_walk.py)
checks the walk, [`tests/test_com_stance_quality.py`](tests/test_com_stance_quality.py) checks standing balance, and
the [walking replay](https://mesozoiclabs.com/videos/tyrannosaurus_rex_anatomical_reference_walk.mp4) shows a noisy
walking trial with a close-up of the feet and their measured loads.

## Run the model

From the repository root:

```bash
pip install -e .              # the environments: MuJoCo, Gymnasium and NumPy
pip install -e ".[train]"     # adds Stable-Baselines3 and PyTorch, for training
pip install -e ".[test]"      # adds pytest, for the tests

python -m environments.tyrannosaurus_rex.scripts.view_model --embodiment anatomical
python -m environments.tyrannosaurus_rex.scripts.test_actuators --embodiment anatomical
python -m environments.tyrannosaurus_rex.scripts.test_env --embodiment anatomical
pytest environments/tyrannosaurus_rex/tests
```

`view_model` prints the model's bodies, joints and actuators and opens MuJoCo's interactive viewer, and
`test_actuators` opens the viewer with every actuator sweeping through its range. Both need a display; on macOS, run
them with `mjpython` instead of `python`. `test_env` is a smoke test: it resets and steps the environment and checks
the reward components, determinism and observation bounds over short random rollouts. `--render`, `--episodes` and
`--steps` adjust it.

### Demonstration skins

A skin made in Blender can replace the model's own for the viewer and for videos. Physics, training and the plant
fingerprints do not change. The Blender exporter writes a skin pack, a folder with a `skin.json`:

```bash
python -m environments.tyrannosaurus_rex.scripts.view_model --embodiment anatomical --skin path/to/demo_skin

# Film the scripted reference walk
pip install -e ".[viz]"
python -m environments.tyrannosaurus_rex.scripts.audit_motion --mode walk --seconds 8 --trace walk.npz
python -m environments.shared.scripts.demo_skin render --species tyrannosaurus_rex --embodiment anatomical \
    --skin path/to/demo_skin --trace walk.npz --output walk.mp4
```

Without `--trace`, `render` writes a PNG of the standing pose. On Linux without a display, put `MUJOCO_GL=egl` or
`MUJOCO_GL=osmesa` before the `render` command. If the skeleton has changed since the skin was made, loading stops and
names the bodies that moved. A pack made before physics r13 is refused this way: export it again on the current
skeleton. `demo_skin rig` exports the skeleton and current skin that the Blender starter file is built from. Its
`--trace walk.npz` adds the recorded walk, so Blender can play and render it too.

The model's own skin is a lighter copy of the adult sculpted in Blender.
[`tools/export_training_skin.py`](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/tools/export_training_skin.py) makes it: it scales the sculpt, moves
it onto this skeleton and thins it out. The Blender scene is in the skins repository, whose
[guide](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/README.md) explains how to change it and export this skin. After any change to a leg,
trunk or tail measurement, export the skin again.

## Training

Every model trains from the repository root through one command:

```bash
python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical curriculum --algorithm ppo
```

It trains hold, then locomote, each warm-started from its parent in `stages.toml` and run with the budget of its
stage config. The bite task that followed the locomote stage was removed with every hunt node (decision D-D59). To
reuse the certified hold of an earlier run and train only what is missing:

```bash
python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical \
    curriculum --algorithm ppo --trunk-from <earlier_run_dir> --output-dir <new_run_dir>
```

In [`notebooks/sb3_training.ipynb`](../../notebooks/sb3_training.ipynb), set `SPECIES = "tyrannosaurus_rex"`,
`EMBODIMENT = "anatomical"` and `BEHAVIOR` to `"hold"`, `"recover"` or `"locomote"`. The
[behavior recipes guide](https://mesozoiclabs.com/docs/training/recipes) covers stopping at a behavior, retraining a
stage and the notebook settings; the [quick start](https://mesozoiclabs.com/docs/getting-started/quick-start) shows
how to evaluate a checkpoint.

Species notes:

- **Recover stage.** `recover` trains the certified hold against scheduled pushes sized from the plant itself. It
  is a published behavior, judged after the stage against a frozen recover gate (`recover.toml`). Nothing
  warm-starts from it, so `curriculum` skips it. Train it on its own from the hold's handoff checkpoint (the one its
  `gate_verdict.json` names); the load is refused unless that checkpoint is a hold checkpoint. It trains with PPO
  only. In the notebook, `BEHAVIOR = "recover"` trains recover on a certified hold it reuses (from the run or through
  `TRUNK_FROM`); with none to reuse the session stops before it writes anything (one behavior a session, D-D79).

  ```bash
  python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical \
      train --stage recover --algorithm ppo --load <hold_checkpoint>.zip --load-mode initialize_next_stage
  ```

- **Hold** uses MST-1 Arm M and [mirror-symmetric PPO](https://mesozoiclabs.com/docs/training/mirror-symmetry).
  Lean, stagger and foot pressure depend on physical state from the first step. Width has zero reward weight.
  The six-heading judge still checks the landing, including the change in spacing at step 200.
- **Recover** keeps the settled width target at step 140, its 0.1 weight, the timed stance terms and the
  scheduled pushes. Both stages default to the critic clock off. Explicitly opting in through the notebook
  enables the clock for Recover alone on this chain.

## Task and rewards

The trained tasks are the hold, recover (from pushes) and locomote stages; the bite, the hunt that followed the
locomote stage, was removed by decision D-D59. Its reward terms, its `bite_success` termination and its constructor
arguments are gone from the code, and the model declares no success key. The scene holds no prey: the prey sphere and
the head-contact box the bite read were removed with it in physics r12 and policy interface r17, and checkpoints of
policy interface r16 or earlier no longer load. Under the hold and recover stages the forward, drift and heading terms
measure from the spawn: the pelvis's starting position and the unit forward of its starting orientation.

**The locomote stage follows a live command** (decision D-D62); the hold and recover stages run no command. Each
locomote episode draws one request at reset and holds it for the whole 10 s episode: a forward cruise at 0.445-0.89
m/s along a heading up to 0.26 rad (15 degrees) off the spawn heading, or, in about 15% of episodes, an exactly zero
command, which asks the animal to stand still. The command is the observation's last three values. A Gaussian term
pays tracking the commanded velocity and yaw rate (weight 2.5); it subsumes the forward, heading and sideways terms,
which the locomote stage sets to 0, and the terms that read a forward direction measure along the commanded heading.
On a zero command the stand block uses Hold weights plus the 0.1 width bonus from Recover. Lean, foot
stagger, center of pressure and stance width start after step 200. Locomote still uses filtered action costs,
one-sided height credit and its own fall penalty. The commanded speeds ramp from 25% to 100% of their
target values over the first 2M training steps.
After training the locomote stage is judged on its `command_tracking/v1` panel: the cruise family's survival
and success bounds, the stand family's hold and the biped gait clause with its flight cap (Froude 0.13 at cruise). The
bars are provisional, and no controller has yet passed the committed panel (decision D-D62 (16)). The reference walk
sways within its stride, so the tracking term and the gate score a moving command on the trailing mean of the last
0.92 s, about one stride (`[commands] tracking_window_s`, decision D-D64). At a command it matches (0.586 m/s) the
reference walk then reads tracking quality 0.88 (0.31 a step on its own), clears the in-tolerance fraction and the
speed ratio, and fails `heading_settle` on 20 of 20, on its scripted start: a centred stride mean of its speed reaches
the speed tolerance at about 2.2 s, so the gate's trailing window first reads in tolerance at 2.6 to 2.7 s, after the
1.92 s allowance. A quicker start passes every episode.

In Hold, both feet leaving the ground for even one physics substep after settling fails that episode.
For a Locomote stop, the gate also checks displacement (≤0.07 m), bilateral support (≥98%) and
touchdowns (≤0.125 per foot per second) after the first second. The
[T. rex RL review](../../docs/investigations/trex_rl/README.md) gives the matched controls,
reward scales and an optional moving-command experiment. The default tracking reward stays Gaussian.

The observation reads no world heading: it uses projected gravity and the root velocity in a gravity-aligned heading
frame, beside the joint state, the pelvis gyro and accelerometer, one load channel per foot (pad and toes) and the
command, last. Actions are offsets from the MJCF `home`
controls: zero holds the standing pose, and -1 and +1 reach each actuator's limits. The docstring of
[`base_env.py`](base_env.py) gives both layouts.

The main reward groups:

- **Survival and posture:** an alive bonus, posture, nosedive and height terms, head clearance and neck posture, and a
  fall penalty.
- **Command tracking** (locomote): the Gaussian of the velocity and yaw-rate errors against the command.
- **Progress:** forward velocity along the spawn's forward direction (the commanded heading on the locomote
  stage), with optional backward, drift, sideways, spin and speed penalties; the locomote stage sets the forward,
  heading and sideways weights to 0.
- **Hold quality** (hold and recover stages, and the locomote stage's zero command): support and load balance between
  the feet, the home leg and tail poses, flat soles, sideways lean, foot stagger, each foot's center of pressure,
  and penalties on floor impacts and airborne physics substeps. Recover and Locomote's stand block also
  reward maintaining the settled stance width.
- **Effort:** energy, smoothness, jerk and actuator saturation, and tail stability.

The weights are the `TyrannosaurusRexEnv` constructor defaults in `base_env.py`, where most hold terms are off,
overridden by the `[env]` table of each stage TOML in
[`configs/tyrannosaurus_rex/anatomical/`](../../configs/tyrannosaurus_rex/anatomical/); the recover stage inherits the
hold stage's `[env]`. An episode ends on a fall or launch, excessive tilt or a nosedive, the snout tip or skull
dropping too low, or the head, torso or tail touching the floor. The thresholds are in `base_env.py`.

## Files

| Path | Contents |
|---|---|
| [`base_env.py`](base_env.py) | `TyrannosaurusRexEnv`, the species base: task, observation, action mapping, rewards and termination |
| [`anatomical/env.py`](anatomical/env.py) | `TyrannosaurusRexAnatomicalEnv`, the registered model |
| [`anatomical/assets/`](anatomical/assets/) | The MJCF model and its visible skin (`skins/`) |
| [`data/`](data/) | The November review's measurements (`anatomical_review.json`), taken on physics r11 |
| [`scripts/`](scripts/) | The viewer (`view_model.py`), the actuator sweep (`test_actuators.py`), the smoke test (`test_env.py`), the reference walk and motion audit (`reference_walk.py`, `audit_motion.py`), the review's film and figures (`render_review.py`), and the PPO transfer replay (`replay_walk.py`) |
| [`tests/`](tests/) | Adult-proportion, environment, reward, actuator-bound, static-balance, lean and settled-leg, stance-stagger, center-of-pressure, stance-quality and reference-walk tests |

## Further reading

- [Adult proportions review](../../docs/reviews/TREX_ADULT_PROPORTIONS_2026_12.md): the evidence for the current body,
  its balance and the reference walk.
- [November review](../../docs/reviews/TREX_ANATOMICAL_REVIEW_2026_11.md): the earlier body on physics r11 and the
  transfer of archived PPO checkpoints.
- [Stance-hack audit, 2026-10](../../docs/investigations/STANCE_HACK_AUDIT_2026_10.md): why the hold is judged on
  floor forces; §9 and §10 cover the first hold runs it judged and the center-of-pressure bar.
- [T. rex stance record](../../docs/investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md): the symmetry, foot and
  tail work behind the current hold recipe.
- [Recovery stage, first runs](../../docs/investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md) and the
  [stance and recovery split](../../docs/STAGE1_SPLIT_PLAN.md): the push schedule and the recover gate.
- [Direction following and terrain](../../docs/TRAIN_DIRECTION_AND_TERRAIN.md): the pilot behaviors in
  `configs/tyrannosaurus_rex/anatomical/behaviors/`, trained by `python -m environments.shared.train_behaviors`.
- [Plant revisions](../../configs/plant_versions.toml): what changed in each physics, policy-interface and visual
  revision of the model, tracked under the [plant contract](../../docs/PLANT_CONTRACT.md).
