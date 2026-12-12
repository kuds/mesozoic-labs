# Triceratops horridus

Two Triceratops models train through Gymnasium. The anatomical environment uses the 5,936 kg adult from the
[specimen and locomotion review](../../docs/reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md).
Its 26 motors apply joint torques. The 12.75 kg robot stands 60 cm tall at the frill and uses twelve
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

## Adult training

In the [SB3 notebook](../../notebooks/sb3_training.ipynb), choose `SPECIES = "triceratops_horridus"`,
`EMBODIMENT = "anatomical"` and `BEHAVIOR = "hold"`. A later locomote session can reuse a certified hold.
The CLI selects the same adult explicitly.

```bash
python -m environments.shared.train --species triceratops_horridus --embodiment anatomical train --stage 1 --algorithm ppo
```

A CPU notebook check trained the adult hold stage with one environment and seed 42. With
`RUN_KIND = "screen"`, the manual hold node ran 4,096 steps under PPO and 11,024 under SAC.
Both saved policies reloaded with their matched observation normalization. On the 40-seed
hold panel, the selected PPO checkpoint passed 40/40 episodes. The SAC checkpoint stayed
upright for ten seconds in all 40, but moved too far to pass any. The adult also passed the
panel with zero torque. The short runs verify the training path and measure the hold stage only.

The published adult replay and measurements come from the [scripted reference controller](../../examples/triceratops_horridus/README.md).

## Robot derivation

- **Source.** The build's model `hardware/triceratops_build/sim/generated/trike60_C_closed_capsule_fore128.xml` at
  build commit f6deec9f9be1566e2c5de8e0932bc4d9d99ea2fd (option C of the build's D2, the capsule sole of D19 and the
  128 mm upper foreleg of D25). [`scripts/derive_robot_model.py`](scripts/derive_robot_model.py) refuses any other
  file (by sha256) and writes the asset and [`data/robot_model_provenance.json`](data/robot_model_provenance.json):

  ```bash
  git show f6deec9f9be1566e2c5de8e0932bc4d9d99ea2fd:hardware/triceratops_build/sim/generated/trike60_C_closed_capsule_fore128.xml > /tmp/fore128.xml
  python -m environments.triceratops_horridus.scripts.derive_robot_model --source /tmp/fore128.xml --check
  ```

  `--check` reproduces the committed asset byte for byte on MuJoCo 3.10.0.
- **Edits.** The leg prefixes become `fl_`, `fr_`, `rl_`, `rr_`, the free root body `chassis` becomes `torso` (the
  quadrupedal observation's root), the four head and tail servos fold into their joint springs (so the action space is
  the 12 leg drives), the leg control ranges become the build environment's reach (roll 0.15 rad, pitch and flexion
  0.40 rad about neutral) and the one keyframe, `home`, is the model settled at zero control, facing world +x.
  Nothing else changes;
  [`configs/plant_versions.toml`](../../configs/plant_versions.toml) note 25 lists every edit.
- **Physics.** A 1 ms implicitfast step with 50 Hz control (20 physics steps per action), servos at kp 598.5 N m/rad
  behind the build's 4 Hz first-order action filter. The plant is not mirror-symmetric (its IMU and a parts reserve
  sit off the midline), so it has no mirror map.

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

Open the [SB3 training notebook](../../notebooks/sb3_training.ipynb). In section 1 set
`REPO_REF = "codex/triceratops-robot-sb3"` **before running setup**. Save the printed commit ID and use
it as `REPO_REF` in the later sessions so the controller, task settings and gate checks stay consistent.
Locally the notebook uses the checkout. The registered 12.75 kg fore128 model uses 59 observations and
12 leg actions. Its policy relies on simulator measurements unavailable on the physical robot.

**1. Certify the hold.** Start a fresh runtime. Edit these fields in section 2 and leave the other defaults.

```python
SPECIES = "triceratops_horridus"
EMBODIMENT = "robot"
ALGORITHM = "ppo"
BEHAVIOR = "hold"
N_ENVS = 4
SEED = 42
RUN_KIND = "certify"
QUICK_TEST = False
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
The JSON report records the four +0.50 pitch offsets in `warm_start_policy.initial_action_bias`.

**3. Certify locomote.** In a fresh training runtime use the same commit and settings, changing
`BEHAVIOR = "locomote"` and `TRUNK_FROM = "REPLACE_WITH_HOLD_RUN_ID"`. Leave `RUN_ID = ""` for a new run.
Check for `hold -> locomote` and `Reusing certified hold` from the intended run. The 10-million-step stage
tracks cruise and stop commands. Check `02_locomote/gate_verdict.json` for a passed `command_tracking/v1`
gate and verify the complete bundle. A failed gate stops the chain.

If Colab interrupts training, reopen the same commit and settings with that run's `RUN_ID`. In section 5
set `RESUME_STAGE` to the interrupted node (`"hold"` or `"locomote"`) and continue through section 6.

### Optional exploratory runs with the pilot budgets

To reproduce the short **training budgets** with normal checkpoint selection and gates, use the sessions
above with fresh run IDs, `N_ENVS = 4`, `QUICK_TEST = False` and `RUN_LABEL = "fore128-pilot-8192-16384"`.
Insert this cell immediately after section 3 in both training sessions. Rerun it each time section 3 runs.

```python
assert (SPECIES, EMBODIMENT, ALGORITHM) == ("triceratops_horridus", "robot", "ppo")
STAGE_CONFIGS[1]["curriculum_kwargs"]["timesteps"] = 8_192
STAGE_CONFIGS[2]["curriculum_kwargs"]["timesteps"] = 16_384
```

These budgets give two and four PPO rollouts respectively. Both finish before the first periodic backup.
Locomote stays in the 100,000-step warm-up and reaches only 25.375% of the final commanded speeds. Selection and
certification still test the full 0.075–0.15 m/s cruise range. The pilot scripts score final checkpoints.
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
- **The hold gate.** The hold is judged by main's six-heading certificate, `hold_quality_heading/v1`, the kind
  decision D52 takes when a four-foot check passes. The check ran on the statue (zero action) with the feature block
  on, at all six headings, on the 40 seeds from 3042 and the 80 from 3082: every required v2 statistic was finite on
  four feet (the sole measures and the foot centre-of-pressure reach are undefined on a capsule sole, and none is
  declared), each seed drew the same plant at every heading, and the statue was clean on every episode (40 of 40 seeds
  clean at every heading, 80 of 80 out of sample), clearing D40's reward rail (900, against its 1500) and full-horizon
  rail (95%, against its 100%). Five bars are copied from the three biped certificates and five measured on this
  statue; [`hold.toml`](../../configs/triceratops_horridus/robot/hold.toml) gives each with the statue's value.
  Every bar is provisional (D40). The owner reviewed them, with the statue's values, before the first hold run (D54),
  approved those twelve (the ten bars and the two rails) as written and added four optional guards at the T. rex's
  values (D60): one leg touching another on at most 2% of the window's substeps, touch reading a load the floor does not
  carry on at most 5% of its steps, at most 2% of its floor load on parts that are not a leg, and a heading change of at
  most 25 degrees over the episode. The statue reads 0, 0, 0 and 0.59 degrees on them, 0.66 out of sample (simulation,
  zero action, worst heading: `stance_gate_report.py --zero-action` at the six headings, seeds 3042-3081 and 3082-3161,
  28 Nov 2026, re-run at the final bars on 29 Nov 2026; design record §8, "Built in commit 5"). The four are set above
  the statue's values; no scripted cheat stance has been tried on four feet, so they are not shown to refuse one. No
  statue-relative reward rail is added (D60). The first hold run is judged on these bars, fixed before it, and is
  published as the notebook's chain publishes it. A run that fails its provisional bars can be re-judged under revised
  bars without training again (D54); whether it is, is part of D40's revision. A certified one keeps its verdict, and a
  revision trains it again. The window drift bar of 0.8 mm, which D60 calls the tightest, is kept; if a hold that
  looks sound fails on it, it is revised after that run (D60).
- **The second hold round (the build's D67, 3 Dec 2026).** The first round (seeds 42 and 43 at `main` 3b6b4576)
  failed its certificate on both seeds: the judged policies stepped in place (the build's F32). The hold stage now
  weights command jitter and body rotation more heavily, `smoothness_weight` 1.0 and `spin_penalty_weight` 0.2 (0.02
  each before), with nothing else in its task or training recipe changed, and it keeps every 100,000-step checkpoint
  (`checkpoint_archive_every_timesteps = 100000`), not only the newest five. It is judged on D60's sixteen bars,
  unchanged. The statue reads 1499.99 under the new weights (1500.00 before; `zero_action_baseline.py --stage 1
  --episodes 40 --seed 3042`), so the 900 rail and the 1500.0 collapse reference stand. The locomote stage's stand
  block pays the two new weights on a zero command, as D-D62's rule has it; its cruise steps keep 0.02. A hold trained
  before the change has another task fingerprint and is not resumed under it, nor re-judged under it: a re-judgment of
  the first round's runs under revised bars (D54) runs on a checkout of 3b6b4576 with those bars, never on a later
  `main`.
- **The locomote gate.** The locomote stage is judged by main's shared `command_tracking/v1` walk profile with the
  quadruped gait clause and the lead-swap bar (D52). Its thresholds are provisional. Check the run's
  `gate_verdict.json` for its result. D40's walking reward of 2000 and episode of 550 steps are reported separately. The original
  zero-action baseline without a gait reference scored 1689.2 +/- 656.4 per 1000-step episode on the 40
  locomote seeds from 3042. It reached the horizon every time (D-D62 (12)). Its 20 certification cruises
  averaged 1503.3 and its 5 stands averaged 3994.7. Its cruise speed ratio of zero failed the cruise gate.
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
  - **If the session cap stops the hold run**, finish it in a second session with the notebook's resume (section 5,
    "Resume an Interrupted Node": `RUN_ID` set to the run, `RESUME_STAGE = "hold"`). It continues from the newest
    100,000-step checkpoint and then judges the hold. A cap that stops the session after the final save, during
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
episode draws one request at reset and holds it for the whole 20 s episode, a forward cruise at 0.075-0.15 m/s along a
heading up to 0.26 rad (15 degrees) off the spawn heading, or, in about 15% of episodes, an exactly zero command,
which asks the robot to stand still. 0.15 m/s is the fastest command and `speed_scale` 0.225 caps every request (D51):
the build's policies ran their worst drive at 0.70-0.83 of its rating at 0.15 m/s, against 0.83-0.95 at 0.25 m/s, and
main's reward has no heat cost. So the pipeline does not train the adopted design's 0.25 m/s walk. A Gaussian term
pays tracking the commanded velocity and yaw rate (weight 2.5) on the trailing mean of the last 1.10 s at a moving
command (the stride of the bipeds' Froude rule at this robot's leg length, D-D64); it subsumes the forward, heading,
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
four clipped pitch outputs by 0.50 and clamps the result to [0, 1]. This scales a scripted walking pattern
based on elapsed time and commanded speed and yaw rate. The remaining pitch differences and the roll and
flexion outputs trim the targets by up to ±0.020 rad for pitch and flexion and ±0.008 rad for roll.
Stop commands suppress the stride and limit the trims to ±0.002 rad.

PPO adds 0.50 to each pitch output bias once on entry to locomote. This starts the actor near full stride
while preserving the hold's learned corrections. A resume keeps the saved bias. The combined targets pass
through the filter and servo delay. For replay, load the stage configuration and matched checkpoint pair.
A bare `TriceratopsHorridusRobotEnv()` leaves both settings off.

The main reward groups: an alive bonus and a fall penalty; posture (tilt) and a torso-height term around the standing
height; the position hold (the hold stage and the stand block); spin, energy and smoothness penalties; and, on the
locomote stage, the command tracking. An episode ends when the torso height leaves 0.19-0.6 m, the torso tilts past 35
degrees, or anything but a sole touches the floor. The weights are the `TriceratopsHorridusEnv` constructor defaults
in [`base_env.py`](base_env.py), overridden by each stage TOML's `[env]`.

## Behaviour recipes

The model ships all 11 behaviour recipes of every model (D42), each one of main's own command tasks, ported as
decision D53 words it, at the locomote stage's command contract and with terrain scaled to the robot. They are inert:
they run only when someone starts them, and no committed locomote stage can parent them, since every locomote stage
now follows a command (D-D62 (17)). Behaviour training would draw the delay and the whole-robot factors like a stage's
training (the trainer marks its environment).

## Files

| Path | Contents |
|---|---|
| [`base_env.py`](base_env.py) | `TriceratopsHorridusEnv`, the species base: task, observation, action mapping, rewards and termination |
| [`robot/env.py`](robot/env.py) | `TriceratopsHorridusRobotEnv`, the registered model: its action filter and foot registry |
| [`robot/reference.py`](robot/reference.py) | Home and walking targets for the robot stages, with bounded policy corrections |
| [`robot/assets/`](robot/assets/) | The derived MJCF model |
| [`data/robot_model_provenance.json`](data/robot_model_provenance.json) | The asset's source, by commit and sha256, and every rename |
| [`scripts/`](scripts/) | The derivation (`derive_robot_model.py`) and the viewer (`view_model.py`), each run as a module |
| [`tests/`](tests/) | The asset, interface, task, gates and live-reader tests (`test_robot_env.py`) and the feature tests (`test_robot_features.py`) |

## Further reading

- The port's design record: [`docs/TRICERATOPS_ROBOT_PORT_2026_11.md`](../../docs/TRICERATOPS_ROBOT_PORT_2026_11.md).
- The build: `hardware/triceratops_build/` on the robot's build branch, cited by commit (f6deec9f for the model;
  8198001c for its training environment, `rl/trike_env.py` and `rl/train.py`).
- [`docs/hardware/README.md`](../../docs/hardware/README.md): the hardware designs and what adopting this one means.
