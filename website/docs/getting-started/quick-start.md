---
sidebar_position: 2
---

# Quick Start

Try a scripted cephalopod experiment or train a land animal or swimmer.

## Try a scripted cephalopod trial

From a local checkout, install the core dependencies and run either experiment.

```bash
python -m pip install -c constraints.txt -e .
python -m examples.nanaimoteuthis_haggarti.validate
python -m examples.keuppia_levante.validate
```

The *Nanaimoteuthis* trial tests fin propulsion and turning in still water. The *Keuppia* trial measures a single tendon-driven arm on a dry deck. Both print their measurements and pass/fail checks. [Watch the replays and reproduce the results](/docs/aquatic-models).

## Train a model in Google Colab

Open the [SB3 training notebook](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb) and run section 1 to install dependencies. In section 2, **Configuration**, select `SPECIES`, `EMBODIMENT` and `BEHAVIOR`, then run the configuration cell. Every species has an `anatomical` model. Compsognathus and Triceratops also have `robot` models.

| Try | `SPECIES` | `EMBODIMENT` | `BEHAVIOR` |
| --- | --- | --- | --- |
| Standing balance | `velociraptor_mongoliensis` | `anatomical` | `hold` |
| Robot balance | `triceratops_horridus` | `robot` | `hold` |
| Holding depth | `nanaimoteuthis_haggarti` | `anatomical` | `hold` |
| Changing direction on land | `velociraptor_mongoliensis` | `anatomical` | `follow_direction` |
| Turning and diving in water | `keuppia_levante` | `anatomical` | `follow_direction` |

For a [swimmer](/docs/aquatic-models#train-the-preliminary-control-tasks), run the next two marine cells and stop at the reports. The default of 512 decisions trains one PPO update.

For a land model, continue to section 3. Start with `hold` before training `locomote` on a certified Hold checkpoint in a later session. Use a passed locomote checkpoint for `follow_direction`. See [Behavior Recipes](/docs/training/recipes) for recovery, command tracking and checkpoint reuse.

## Train a land animal locally

```bash
# Clone and setup
git clone https://github.com/kuds/mesozoic-labs.git
cd mesozoic-labs

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the package with training dependencies
pip install -e ".[train]"
```

### View the Model

From the repository root, on a machine with a display (on macOS, use `mjpython` instead of `python`):

```bash
python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical
```

### Train with Curriculum Learning

Every registered training model trains from the repository root through the shared CLI,
`python -m environments.shared.train --species <species> --embodiment <embodiment>`,
which takes both flags and the canonical IDs only. The `curriculum` command
runs the model's advancing stages (hold,
locomote) in manifest order in a single call. Each node loads its
own hyperparameters from its TOML config, warm-starts from its declared
`warm_start_from` parent's handoff checkpoint, and writes a `gate_verdict.json`
beside that handoff; a node whose parent has no certified checkpoint stops the
run. Hold and locomote are each published on their own — see
[Behavior Recipes](/docs/training/recipes).

```bash
# The advancing stages in manifest order — one command
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo

# Reuse an earlier run's certified hold; train locomote in a fresh directory
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --trunk-from logs/<earlier_run> --output-dir logs/<new_run>

# Or control nodes by hand; each command reads its current budget from TOML and
# writes into its --output-dir (without one:
# logs/<species>/<embodiment>/<stage_dir>_<timestamp>/ under the repository root).
# A later node enters from its declared parent's handoff under initialize_next_stage.
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage 1 --algorithm ppo --output-dir logs/<run>/01_hold
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage 2 --algorithm ppo --output-dir logs/<run>/02_locomote \
  --load logs/<run>/01_hold/models/<handoff>.zip \
  --load-mode initialize_next_stage
```

`--label TEXT` tags a run (train or curriculum). Stage directories inside a run
are named `{position:02d}_{id}` (`01_hold`, `02_locomote`);
the locomote stage, the six-heading hold and the recover stage hand on the pair their
`models/handoff_choice.json` chose (`<handoff>` above), and the other hold stages hand on
`robust_best_model`, else `best_model`
([Behavior Recipes](/docs/training/recipes)), each with its `_vecnorm.pkl`
sidecar. The default `--load-mode resume_same_stage`
requires an exact task match, so a parent's checkpoint must be loaded with
`--load-mode initialize_next_stage`, which in turn refuses a checkpoint whose
recorded stage is not the node's declared parent. A stage directory that
already holds `stage_config.json` or `gate_verdict.json` is refused unless the
load is `--load <checkpoint> --load-mode resume_same_stage` and the directory
holds no `gate_verdict.json` (a judged node is never trained further in place),
so a new attempt is a new run directory. Such a resume is itself refused when it
cannot continue the recorded stage: a SAC or curated-checkpoint load over the
stage's records, a checkpoint trained on another task, another
`hyperparameters_sha256` or `--label`, or, on the locomote stage, another `--seed`
(decision D-D62; the recipes page lists the refusals). Hand-chained `train` runs are
unjudged — `train` writes no `gate_verdict.json` — so they cannot serve as a
later run's `--trunk-from` until re-judged with
`python -m environments.shared.scripts.backfill_gate_verdict <stage_dir>`. The curriculum walks
to its `--target` (a recipe label, a deliverable's stage id or a legacy
number; default the last advancing stage), so `curriculum --target locomote`
certifies a locomote-only run on the command line as `BEHAVIOR = "locomote"` does in
the notebook. Use `curriculum --target follow` to continue into changing planar commands.

Pass `--timesteps` only when you intentionally want to override the stage
config. The generated [model pages](/docs/models/velociraptor_mongoliensis/anatomical) show the current
budgets for every model and stage.

### Evaluate a Trained Policy

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  eval logs/<stage_dir>/models/stage1_final.zip --algorithm ppo --no-render
```

`--no-render` scores the episodes without a window; drop it to watch them on a machine with a display.

### Override Hyperparameters

```bash
# Try a different learning rate without editing the TOML files
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage 1 --override ppo.learning_rate=1e-3 env.alive_bonus=3.0
```

### Run Tests

pytest comes with the test extra:

```bash
pip install -e ".[test]"
pytest environments/velociraptor_mongoliensis/tests
```

## Basic Training Loop (Python)

```python
import gymnasium as gym

# Registers every model of the species manifest in the MesozoicLabs namespace
import environments  # noqa: F401

env = gym.make("MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0")

obs, info = env.reset(seed=42)
for step in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```
