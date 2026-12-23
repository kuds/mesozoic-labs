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

Open the [SB3 training notebook](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb). In section 2, choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` from one row below. Every species has an `anatomical` model. Compsognathus and Triceratops also have `robot` models.

| Try | `SPECIES` | `EMBODIMENT` | `BEHAVIOR` |
| --- | --- | --- | --- |
| Standing balance | `velociraptor_mongoliensis` | `anatomical` | `hold` |
| Robot balance | `triceratops_horridus` | `robot` | `hold` |
| Holding depth | `nanaimoteuthis_haggarti` | `anatomical` | `hold` |
| Changing direction on land | `velociraptor_mongoliensis` | `anatomical` | `follow_direction` |
| Turning and diving in water | `keuppia_levante` | `anatomical` | `follow_direction` |

With `TOTAL_TIMESTEPS` blank, a full Hold run requests **11,000,000 steps** for every species and embodiment and can take hours. Other behaviors use each stage's configured budget on land and 5,120 steps for swimmers in Colab.

For a short check on a [swimmer](/docs/aquatic-models#train-the-preliminary-control-tasks), set `TOTAL_TIMESTEPS = 5120`. For a land animal, leave the budget blank and choose `RUN_KIND = "quick_test"`. Then select **Runtime → Run all**. The notebook installs dependencies, trains the model and displays a report.

For a land model, start with `hold`. In a later session, train `locomote` using the certified Hold checkpoint. Use a passed Locomote checkpoint for `follow_direction`. See [Behavior Recipes](/docs/training/recipes) for recovery, command tracking and checkpoint reuse.

## Train a land animal locally

Follow the [installation guide](installation.md#local-install), then install
the training dependencies in the same environment.

```bash
python -m pip install -c constraints.txt -e ".[train]"
```

### View the Model

Open the viewer from the repository root on a computer with a display.
On macOS, use `mjpython` in place of `python`.

```bash
python -m environments.velociraptor_mongoliensis.scripts.view_model --embodiment anatomical
```

### Train with Curriculum Learning

Start with a Velociraptor learning to hold its stance. A full run can take hours.

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --target hold
```

Omit `--target hold` to train Hold and then Locomote. Use `--target follow`
to add changes of speed and heading. Each stage writes `gate_verdict.json`.
The next stage starts only if its parent passes.

The [model page](/docs/models/velociraptor_mongoliensis/anatomical) lists the
training budget and pass criteria for each stage. To reuse a certified
checkpoint with `--trunk-from`, resume a run or train a single stage by hand,
see [Behavior Recipes](/docs/training/recipes#on-the-command-line).

### Evaluate a Trained Policy

Set `CHECKPOINT` to the path of your saved policy ZIP file. Keep its
`_vecnorm.pkl` normalization file in the same directory.

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  eval "$CHECKPOINT" --algorithm ppo --no-render
```

Omit `--no-render` to watch the evaluation on a computer with a display.

### Override Hyperparameters

```bash
# Change the learning rate and survival reward without editing the TOML files
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage 1 --override ppo.learning_rate=1e-3 env.alive_bonus=3.0
```

### Run Tests

Install the test dependencies and run the Velociraptor suite.

```bash
python -m pip install -c constraints.txt -e ".[test]"
python -m pytest environments/velociraptor_mongoliensis/tests
```

## Run a Gymnasium simulation in Python {#basic-training-loop-python}

This example samples random controls to exercise the environment. It runs without a trained policy.

```python
import gymnasium as gym

import environments  # Registers the MesozoicLabs environments

with gym.make("MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0") as env:
    obs, info = env.reset(seed=42)
    for step in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
```
