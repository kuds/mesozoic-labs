# Triceratops horridus

Two Triceratops models train through Gymnasium. The anatomical environment uses a life-size adult of 5,936 kg with
[evidence-based proportions](../../docs/reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md).
Its 26 motors apply joint torques. The 15.5 kg robot stands 60 cm tall at the frill and uses twelve
leg servos, passive ankles and rounded capsule soles. The robot model derives from the adopted hardware design.
[Build history](../../docs/hardware/README.md)

## Models

| | Anatomical | Robot |
|---|---|---|
| Species / embodiment | `triceratops_horridus` / `anatomical` | `triceratops_horridus` / `robot` |
| Gymnasium ID | `MesozoicLabs/TriceratopsHorridus-Anatomical-v0` | `MesozoicLabs/TriceratopsHorridus-Robot-v0` |
| Environment | [`TriceratopsHorridusAnatomicalEnv`](anatomical/env.py) | [`TriceratopsHorridusRobotEnv`](robot/env.py) |
| MuJoCo model | [`triceratops_horridus_anatomical.xml`](anatomical/assets/triceratops_horridus_anatomical.xml) | [`triceratops_horridus_robot.xml`](robot/assets/triceratops_horridus_robot.xml) |
| Stage configs | [`configs/triceratops_horridus/anatomical/stages.toml`](../../configs/triceratops_horridus/anatomical/stages.toml) | [`configs/triceratops_horridus/robot/stages.toml`](../../configs/triceratops_horridus/robot/stages.toml) |
| Catalog entry | [Triceratops horridus (Anatomical)](../../docs/SPECIES_CATALOG.md#triceratops_horridus-anatomical) | [Triceratops horridus (Robot)](../../docs/SPECIES_CATALOG.md#triceratops_horridus-robot) |
| Model page | [mesozoiclabs.com/docs/models/triceratops_horridus/anatomical](https://mesozoiclabs.com/docs/models/triceratops_horridus/anatomical) | [mesozoiclabs.com/docs/models/triceratops_horridus/robot](https://mesozoiclabs.com/docs/models/triceratops_horridus/robot) |

Dimensions, stage budgets, gates and published results are generated in the catalog entry; this page does not repeat
them.

## Anatomical review of the adult

- **Proportions.** The adult has the size of the Smithsonian mount USNM 4842, a composite of about ten animals. The
  museum's 15% enlargement of its skull is undone. The hips stand 2.06 m and the shoulders 1.27 m above the ground, and
  the animal measures 6.80 m from beak to tail tip. The joint centers, the leg angles, the soles and the outline follow
  the evidence, and [`tests/test_adult_proportions.py`](tests/test_adult_proportions.py) holds the model to it. The total
  mass is kept from the previous body, and the densities are chosen. The bent foreleg and the tilt of the head are
  chosen between published views that disagree.
- **Joints.** Torque motors drive the neck, the skull, the jaw, three joints along the tail and four in each leg. Springs
  in the joints hold the standing animal when the motors give no torque.
- **Feet.** Each foot rests on three pads with one touch sensor. No joint turns a foot sideways. The friction cone is
  pyramidal, so a diagonal heading can change how far the feet drift.
- **Contact.** An episode ends when any contact shape except the twelve pads under the feet touches the ground. The
  shapes follow the visible animal from the beak to the tip of the tail. The toes have none, so a tilted foot can push
  them into the ground. The logs name the head and the tail (`head_contact`, `tail_contact`) and call every other part
  `body_contact`.
- **Known limits.** The scripted walk moves at 0.24 m/s. For a natural walk the evidence assumes about 0.6 m/s, which
  nobody has tried on this model. At rest the beak is 0.50 m and the tail 0.77 m above the ground.

The review of the present body (physics r2), with the evidence, the choices made, the measurements and the sources, is
[docs/reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md](../../docs/reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md).
The [December 10 review](../../docs/reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md) describes the previous body
(physics r1), which had longer forelegs and a larger head.

## Adult training

No policy has trained on the present body, and nobody has shown that one can be trained. Checkpoints from physics r1 are
refused. Start with a fresh Hold run, then train Recover and Locomote from it.

In the [SB3 notebook](../../notebooks/sb3_training.ipynb), choose `SPECIES = "triceratops_horridus"`,
`EMBODIMENT = "anatomical"` and `BEHAVIOR = "hold"`. A later locomote session can reuse a certified hold.
The adult now uses the [same six-heading test](../../docs/investigations/ADULT_TRICERATOPS_HOLD_2026_12.md)
as the other legged models. Its three pads per foot, torque controls and
pyramidal friction cone distinguish it from the robot. The CLI selects
the same adult explicitly.

```bash
python -m environments.shared.train --species triceratops_horridus --embodiment anatomical train --stage 1 --algorithm ppo
```

On the previous body (physics r1), before the six-heading check, a CPU notebook trial trained the adult hold stage with
one environment and seed 42. With `RUN_KIND = "screen"`, the manual hold node ran 4,096 steps under PPO and 11,024 under
SAC. Both saved policies reloaded with their matched observation normalization. On the 40-seed hold panel, the selected
PPO checkpoint passed 40/40 episodes. The SAC checkpoint stayed upright for ten seconds in all 40, but moved too far to
pass any. That body also passed the panel with zero torque. These results describe the earlier 0° panel. At zero torque
the present body passes the six-heading panel on 40 of 40 seeds.

No checkpoint of the present body exists yet. Once one does, repeat selection
and certification before you use it as a certified parent. Keep
`models/handoff_choice.json`, the checkpoint and its matching normalization
file, `hold_heading_report.json` and `hold_heading_panel_selected.csv` together.

The published adult replay and measurements come from the [scripted reference controller](../../examples/triceratops_horridus/README.md).

## Robot derivation

The 15.5 kg simulation uses the [repacked fore128 design](https://github.com/mesozoic-labs/mesozoic-labs/pull/733).
Both battery packs sit 59 mm below the torso origin, under the computer. The IMU sits on the midline.
The trunk includes 2.047 kg of estimated build mass, distributed over a box that cannot contact the floor.
This allowance and the motor inertias still need measurements on the real assembly.

The build generates this version at runtime. To reproduce it, first work in a separate checkout of
`2ef9868ab952935c36499d0f967bd3e542924b4a` with NumPy and MuJoCo 3.10.0 installed.

```bash
python - <<'PYTHON'
from pathlib import Path
from hardware.triceratops_build.validation60.expression import GAITS, NOMINAL, expressive_xml

Path("/tmp/fore128-r2.xml").write_bytes(expressive_xml(NOMINAL, GAITS["stand"]).encode())
PYTHON
```

Then run this command in the training checkout.

```bash
python -m environments.triceratops_horridus.scripts.derive_robot_model --source /tmp/fore128-r2.xml --check
```

The [generator](scripts/derive_robot_model.py) verifies the input hash and reproduces the asset and
[provenance](data/robot_model_provenance.json). It renames the torso and legs for the shared schema,
retains the jaw and eyelid masses at neutral, and folds the neck and tail servos into springs and dampers.
The springs reproduce servo torque only below saturation. Active gestures are outside these two stages.
The powered home pose settles for 3 s at zero command. Control runs at 50 Hz with 1 ms physics steps,
a 4 Hz filter and the same ±0.15 rad roll and ±0.40 rad pitch and flexion ranges.

The leg position gain starts at 150 N·m/rad. During a guided cruise it increases linearly with stride
amplitude to 235 N·m/rad, preserving the sampled gain tolerances and torque limits. Damping stays at
5 N·m·s/rad.

## Run the model

From the repository root:

```bash
pip install -e .              # the environments: MuJoCo, Gymnasium and NumPy
pip install -e ".[train]"     # adds Stable-Baselines3 and PyTorch, for training
pip install -e ".[test]"      # adds pytest, for the tests

python -m environments.triceratops_horridus.scripts.view_model --embodiment robot
pytest environments/triceratops_horridus/tests
```

`view_model` opens MuJoCo's interactive viewer. It needs a display; on macOS, run it with `mjpython` instead of
`python`.

## Training

### Train the 60 cm robot in Colab

See [the local hold and locomote trials](ROBOT_PILOT.md) for the measured results and limits.

Open the [SB3 training notebook](../../notebooks/sb3_training.ipynb). In section 1 use the same revision
for `REPO_REF` as the notebook. Save the printed commit ID and use it in later sessions so the
controller, task settings and gate checks stay consistent.
Locally the notebook uses the checkout. The registered 15.5 kg fore128 model uses 59 observations and
12 leg actions. **Start a new hold on physics revision 2.** Checkpoints and normalization statistics from
the 12.75 kg revision or the hardware study are incompatible. The policy uses simulation measurements
unavailable on the physical robot.

**1. Certify the hold.** Start a fresh runtime. Edit these fields in section 2 and leave the other defaults.

```python
SPECIES = "triceratops_horridus"
EMBODIMENT = "robot"
ALGORITHM = "ppo"
BEHAVIOR = "hold"
N_ENVS = 4
SEED = 42
RUN_KIND = "certify"
USE_GOOGLE_DRIVE = True
RUN_ID = ""
TRUNK_FROM = ""
```

Run the remaining cells in order. Section 3 should print `TriceratopsHorridusRobotEnv` and chain `hold`.
Record the new run ID from the Drive directory. Section 4 checks the zero-action baseline. Section 6
trains for up to 11 million steps and judges the selected checkpoint on six headings. Check for
`hold: gate PASSED` and `Result bundle verified: complete`. Keep the full run directory, including
`01_hold/gate_verdict.json`, the selected model and its matching normalization statistics.
Only a certified run can supply the parent. Quick tests and screens stay in separate run trees.

**2. Check exploration noise.** Before the first locomote run, use a separate CPU runtime. Run section 1
with the saved commit, then run this cell with the hold run ID. The scan writes a report outside the
certified run and leaves the training settings unchanged.

```python
import subprocess
import sys
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
hold_id = "REPLACE_WITH_HOLD_RUN_ID"
root = Path("/content/drive/MyDrive/mesozoic-labs/logs/triceratops_horridus/robot")
subprocess.run(
    [
        sys.executable,
        "-m",
        "environments.shared.scripts.warm_start_noise_scan",
        "--species",
        "triceratops_horridus",
        "--embodiment",
        "robot",
        "--stage-dir",
        root / "ppo" / hold_id / "01_hold",
        "--out-dir",
        root / "reports" / "ppo" / f"{hold_id}.probes" / "noise_scan",
    ],
    cwd=repo_root,
    check=True,
)
```

Read `warm_start_noise_scan.txt` for falls under the parent's learned noise and the largest tested
`log_std` at which every episode reached its horizon. The scan measures survival as the speed ramp starts.
The JSON report records the four +0.70 pitch offsets in `warm_start_policy.initial_action_bias`.

**3. Certify locomote.** In a fresh training runtime use the same commit and settings, changing
`BEHAVIOR = "locomote"` and `TRUNK_FROM = "REPLACE_WITH_HOLD_RUN_ID"`. Leave `RUN_ID = ""` for a new run.
Check for `hold -> locomote` and `Reusing certified hold` from the intended run. The 10-million-step stage
tracks cruise and stop commands. Check `02_locomote/gate_verdict.json` for a passed `command_tracking/v1`
gate and verify the complete bundle. A failed gate stops the chain.

If Colab interrupts training, reopen the same commit and settings with that run's `RUN_ID`. In section 2
choose `MODE = "resume"`, set `STAGE_OVERRIDE` to the interrupted stage (`"hold"` or `"locomote"`)
and select **Run all**.

### Optional exploratory runs with the pilot budgets

To reproduce the short **training budgets** with normal checkpoint selection and gates, use the sessions
above with fresh run IDs, `N_ENVS = 4`, `RUN_KIND = "certify"` and `RUN_LABEL = "fore128-pilot-8192-16384"`.
In section 2, set `TOTAL_TIMESTEPS` to `8192` for hold and `16384` for locomote.

These budgets give two and four PPO rollouts respectively. Both finish before the first periodic backup
at the default interval. Use `CHECKPOINT_EVERY` to request more frequent backups.
Locomote stays in the 100,000-step warm-up and reaches only 25.375% of the final commanded speeds. Selection and
certification still test the full 0.1375–0.275 m/s cruise range. The pilot scripts score final checkpoints.
The notebook can select another checkpoint in `models/handoff_choice.json`, so results can differ.
Use the short hold's exact run ID as `TRUNK_FROM` only if it passes. A passing short run enters the
certification tree. Keep its label visible and use an explicit full-length parent for full-length runs.

### Train from the repository root

```bash
python -m environments.shared.train --species triceratops_horridus --embodiment robot curriculum --algorithm ppo
```

The CLI uses the same [stage definitions](../../configs/triceratops_horridus/robot/stages.toml).

### Robot training details

- **The features.** Both stages turn on the shared opt-in features (decisions D32, D33, D37, D38), as the build
  trains its robot: a servo delay of 0-20 ms drawn per training episode and a fixed 10 ms in every other environment;
  per-episode friction (0.6-1.0 on the floor and the soles), per-body mass (x0.9-1.1), servo gain (x0.9-1.1) and force
  limit (x0.85-1.0) randomisation in every environment, with a whole-robot mass factor (x0.9-1.1) and a 0-1 kg
  payload in training only; and per-segment sensor noise on every step observation, in training and evaluation. The
  ground is flat (the build's D28).
- **Hold.** The six-heading gate (`hold_quality_heading/v1`) requires at least 37 of 40 reset seeds
  to pass at all six headings. Its sixteen criteria include a 0.8 mm limit on window displacement, 17%
  minimum foot load share and 98% four-foot support. The original thresholds and their revision 1
  measurements are documented in [hold.toml](../../configs/triceratops_horridus/robot/hold.toml).
  Revision 2 retains those limits. A new 40-episode zero-action measurement supplies the collapse
  detector's reward reference of 1499.8. The hold reward floor remains 900.
- **Locomote.** The shared `command_tracking/v1` walk gate checks tracking, survival and quadruped
  footfall quality across 20 cruises and five whole-episode stands. A policy that holds still on a
  cruise fails the speed check. See [the pilots](ROBOT_PILOT.md) for the revision-specific results.
- **Runtime estimates.** The historical training times below were measured on revision 1. Allow for
  changes in rollout speed and checkpoint evaluation on the heavier robot.
- **Training speed and environments (D55, D61).** Keep the notebook's `N_ENVS = 4`, which steps every environment in one
  process. An 11M-step hold run then projects to about 16-24 h on Colab, plus about 0.8 h for the certificate and the
  bundle (the T. rex's figure) and, before them, about 0.75-1.7 h for the handoff choice (decision D-D80, an estimate,
  below): inside one Colab session of about 24 h when scaled by main's T. rex hold runs, at or past the cap when
  scaled by its Compsognathus robot hold run. So one session may be enough; be ready to finish the hold run in a
  second (below). These are projections, not a measured hold run:
  - **How they were made.** The hold stage was timed twice through main's trainer with the notebook's settings (one
    process, `N_ENVS = 4`, an evaluation of 40 episodes every 100,000 steps) over 106,496 steps on a 4-CPU 2.3 GHz
    Xeon sandbox (29 Nov 2026): 517 and 525 environment steps/s between evaluations and 82 s an evaluation (measured),
    so an 11M hold run with its 110 evaluations projects to 8.3-8.4 h there. A sandbox's speed is not Colab's, so
    main's Colab hold runs of two models at 4 environments (the T. rex's two and the Compsognathus robot's one) were
    timed on the same sandbox, each at its own commit and at the cadence it trained at (an evaluation every 50,000
    steps), and the hold run is scaled by them. The T. rex's two 12M hold runs took 23h07m and 23h29m on a Colab L4 in
    November, 1.87-2.03 times their projected time on the sandbox: this hold run projects to about 15.6-17.0 h on
    Colab, 5 h or more inside one session with the handoff choice, the certificate and the bundle. The Compsognathus
    robot's 11M hold run took 19h31m in September, 2.63-2.84 times its projected time on the sandbox: this hold run
    projects to about 21.9-23.8 h, about 24-26 h with the handoff choice, the certificate and the bundle, at or past
    the cap. The factor between Colab and the sandbox depends on the model, and the projections come from about 1% of
    a hold run.
  - **The handoff choice (D-D80).** After the final save, still in the training session, each distinct candidate
    (`robust_best_model`, `best_model`, the final pair: two or three policies) is rolled on a 40-seed six-heading
    selection grid from seed 2042, and the one the hold's gate ranks first is recorded in `models/handoff_choice.json`
    and certified. The robot declares no statue-relative bar, so no statue grid is rolled. A grid of 1000-step
    episodes takes about 12 min on the sandbox (a robot episode takes about 1.7 times a T. rex's, whose grid takes
    about 7), so two or three grids take about 24-36 min there and, at the factors above, about 0.75-1.7 h on Colab:
    an estimate, from the episode times, not a timed choice.
  - **If the session cap stops the hold run**, finish it in a second session. In section 2 set
    `MODE = "resume"`, `RUN_ID` to the original run and `STAGE_OVERRIDE = "hold"`. Section 5 continues
    from the newest intact periodic checkpoint. Section 6 then judges the hold. A cap that stops the session after the final save, during
    the handoff choice or the certificate, is finished by the same steps: the resume cell finds the intact final pair
    and trains nothing, and the chain loop judges the hold, making the choice first.
  - **Eight environments do not help in the notebook.** In one process they project to 8.3 h on the sandbox, the same
    as four. They would shorten the hold run only in subprocess environments, on a runtime with 8 or more CPUs, and the
    notebook does not use them (it passes no `use_subproc`): that needs a change to the notebook, which this model does
    not make. The 110 evaluations run one environment at any count.
  - **The route is the notebook as it is** (D61, which amends D55; design record §11): `N_ENVS = 4` in one process,
    with the resume in a second session if the cap stops the hold run. This README does not ask for 8, and the notebook
    is not changed.
- **PPO.** The build's PPO (rate 3e-4 to 3e-5, 1024 steps per environment, minibatch 2048, 5 epochs, no entropy
  bonus, [256, 256] networks, initial log std -1.6) with SB3's default Tanh activation, a declared deviation from the
  build's ELU (D43). At 4 environments an update takes 4 x 1024 = 4096 samples, half the build's 8 x 1024 (two
  minibatches an epoch, not four), a declared deviation that is not pinned; at 8 it is the build's. So a first
  main-pipeline run at 4 is not a like-for-like comparison with the build's runs. The locomote stage's stage-entry
  warm-up adds an entropy bonus of 0.005 for its first 100k steps.

## Task and rewards

The hold stage holds the home pose for 20 s. **The locomote stage follows a live command** (decision D-D62): each
episode draws one request at reset and holds it for the whole 20 s episode, a forward cruise at 0.1375-0.275 m/s along a
heading up to 0.26 rad (15 degrees) off the spawn heading, or, in about 15% of episodes, an exactly zero command,
which asks the robot to stand still. 0.275 m/s is the fastest walk. It replaces the 0.15 m/s cap of D51, which was set
for heat: the earlier build's policies ran their worst drive at 0.83-0.95 of its rating at 0.25 m/s. With the
present guide alone, the hottest drive averages 0.70 of a provisional rating over a cruise in simulation, and 0.81 in the worst of 31. Main's reward still has no heat cost. A Gaussian term
pays tracking the commanded velocity and yaw rate (weight 2.5) on the trailing mean of the last 0.90 s at a moving
command (one full stride of the guided gait); it subsumes the forward, heading,
sideways and drift terms, which the locomote stage sets to 0. On a zero command a stand block pays the hold stage's
position hold (drift 0.5) and, since the second hold round (D67), its smoothness and spin weights (1.0 and 0.2,
against the cruise steps' 0.02).
There is no course
and no arrival bonus (D50): nothing ends an episode but a fall.

The observation is main's `quadrupedal-heading-free/v1` (59 values): the joint positions and velocities, the torso's
projected gravity, the IMU gyro, the torso's velocity in a gravity-aligned heading frame, the IMU accelerometer, one
load per foot and the command. No channel reads the world heading. **Fifteen of the 59 inputs are not on the core
robot**: the 11 the build's D46 leaves out (the body velocity (3), the four foot loads and the four passive ankle
angles) and the four ankle speeds main's schema adds, which the build never observed. They stay in main's fixed schema,
a recorded simulation-only deviation from the build that no owner decision covers, the implementer's choice (design
record §8.4); an own-sensors schema is a follow-up.

**Zero action holds the powered home pose in both stages, even on a cruise request.**
The [hold configuration](../../configs/triceratops_horridus/robot/hold.toml) enables `build_reference`
and limits each correction to ±0.002 rad. The [locomote configuration](../../configs/triceratops_horridus/robot/locomote.toml)
sets `reference_drive = 0.50`. On a cruise, the [leg controller](robot/reference.py) divides the mean of the
four clipped pitch outputs by 0.50 and clamps the result to [0, 1]. This scales a scripted walk that follows
the commanded speed and yaw rate. The remaining pitch differences and the roll and
flexion outputs trim the targets by up to ±0.020 rad for pitch and flexion and ±0.008 rad for roll.
Standing limits the trims to ±0.002 rad.

The scripted walk is a heavy four-beat gait for up to 0.275 m/s: hind left, fore left, hind right, fore right, 0.90 s a
stride. It accelerates from rest at 0.30 m/s². A foot on the ground stays where it landed while the walk changes speed or
turn, so the feet scrub less against each other. On a stop command it brakes, squares its feet under the hips and is
still in about a second. Stride timing wanders by about 4% so steps don't repeat exactly, with the same sequence every episode.
On this stage the servo targets move in 1 ms increments between the 50 Hz updates, so the legs don't step from
target to target. The robot model here has no head or tail servos, so the walk moves the legs only.

PPO adds 0.70 to each pitch output bias once on entry to locomote. This starts the actor just above full stride
while preserving the hold's learned corrections. Started at 0.50, training noise could only shorten the stride, and
[policies learned to take short steps](ROBOT_PILOT.md#what-short-training-changes). A resume keeps the saved bias. The combined targets pass
through the filter and servo delay. For replay, load the stage configuration and matched checkpoint pair.
A bare `TriceratopsHorridusRobotEnv()` leaves both settings off.

The main reward groups: an alive bonus and a fall penalty; posture (tilt) and a torso-height term around the standing
height; the position hold (the hold stage and the stand block); spin, energy and smoothness penalties; and, on the
locomote stage, the command tracking. An episode ends when the torso height leaves 0.19-0.6 m, the torso tilts past 35
degrees, or anything but a sole touches the floor. The weights are the `TriceratopsHorridusEnv` constructor defaults
in [`base_env.py`](base_env.py), overridden by each stage TOML's `[env]`.

## Behaviour recipes

The model ships all 11 behaviour recipes of every model (D42), each one of main's own command tasks, ported as
decision D53 words it, at the locomote stage's command scaling and with terrain scaled to the robot. The two flat follow recipes cruise at
0.275 m/s and the nine terrain recipes at 0.15 m/s. They are inert:
they run only when someone starts them, and no committed locomote stage can parent them, since every locomote stage
now follows a command (D-D62 (17)). Behaviour training would draw the delay and the whole-robot factors like a stage's
training (the trainer marks its environment).

## Files

| Path | Contents |
|---|---|
| [`base_env.py`](base_env.py) | `TriceratopsHorridusEnv`, the species base: task, observation, action mapping, rewards and termination |
| [`anatomical/env.py`](anatomical/env.py) | `TriceratopsHorridusAnatomicalEnv`, the registered adult |
| [`anatomical/assets/`](anatomical/assets/) | The adult's MJCF model and its skin texture |
| [`robot/env.py`](robot/env.py) | `TriceratopsHorridusRobotEnv`, the registered model: its action filter and foot registry |
| [`robot/reference.py`](robot/reference.py) | Home and walking targets for the robot stages, with bounded policy corrections |
| [`robot/assets/`](robot/assets/) | The derived MJCF model |
| [`data/robot_model_provenance.json`](data/robot_model_provenance.json) | The asset's source, by commit and sha256, and every rename |
| [`scripts/`](scripts/) | The derivation (`derive_robot_model.py`) and the viewer (`view_model.py`), each run as a module |
| [`tests/`](tests/) | The adult's proportion tests (`test_adult_proportions.py`) and environment tests (`test_anatomical_env.py`). The robot's asset, interface, task, gates and live-reader tests (`test_robot_env.py`), feature tests (`test_robot_features.py`) and scripted-walk tests (`test_robot_reference.py`) |

## Further reading

- The port's design record: [`docs/TRICERATOPS_ROBOT_PORT_2026_11.md`](../../docs/TRICERATOPS_ROBOT_PORT_2026_11.md).
- The build: [`hardware/triceratops_build/`](https://github.com/mesozoic-labs/triceratops-robot/tree/main/hardware/triceratops_build) in the robot's own
  repository. The commits cited here (2ef9868a for the model; 8198001c for its training environment, `rl/trike_env.py`
  and `rl/train.py`) are on the old build branch of this repository.
- [`docs/hardware/README.md`](../../docs/hardware/README.md): the hardware designs and what adopting this one means.
