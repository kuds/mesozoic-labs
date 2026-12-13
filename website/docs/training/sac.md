---
sidebar_position: 2
---

# SAC Training

Soft Actor-Critic (SAC) is an off-policy algorithm that optimizes a stochastic policy with entropy regularization.

## Overview

SAC is known for:

- Sample efficiency
- Automatic temperature tuning
- Stable exploration

## Basic Usage

```python
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

def make_env():
    env = VelociraptorMongoliensisAnatomicalEnv(forward_vel_weight=1.0, alive_bonus=0.1)
    return Monitor(env)

vec_env = DummyVecEnv([make_env])
vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

model = SAC("MlpPolicy", vec_env, learning_rate=3e-4, buffer_size=1_000_000)
# Illustrative standalone run, not a committed curriculum-stage budget.
model.learn(total_timesteps=10_000, progress_bar=True)
model.save("velociraptor_mongoliensis_anatomical_sac")
```

Or use the shared training CLI from the repository root:

```bash
# Single stage; the current budget comes from its TOML config
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage 1 --algorithm sac

# The advancing stages in manifest order (per-stage hyperparameters applied automatically)
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm sac

# Reuse an earlier SAC run's certified hold; train locomote in a fresh directory
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm sac --trunk-from logs/<earlier_run> --output-dir logs/<new_run>
```

## SAC Hyperparameters

Use the `[sac]` table in each model's
[stage configuration](hyperparameters.md#config-files) for the learning rate,
replay buffer size and update schedule. Follow Direction inherits this table
from Locomote. See [SAC parameters](hyperparameters.md#sac-parameters) for
the individual fields.

## Curriculum and Recipes

The default `curriculum --algorithm sac` run trains Hold and then Locomote.
Add `--target follow` for Follow Direction. For the separate Recover branch,
both Compsognathus models support SAC and T. rex requires PPO.

Reuse a certified SAC checkpoint from the same species and embodiment with
`--trunk-from`. Each stage needs its parent's checkpoint and VecNormalize
statistics. See [Behavior Recipes](recipes.md#on-the-command-line) for
target selection, training a single stage and reusing earlier runs.

Every stage holds the statistics of the observation's last three inputs, the
command, at mean 0 / variance 1 while it trains, so the policy reads the raw
command and every VecNormalize sidecar carries that identity (decision D-D60;
[Hyperparameters](hyperparameters.md#commands)). The replay buffer still
stores raw observations, terminal ones included, and normalizes them when it
samples. A hold stage, whose command is always zero, trains exactly as it would
without holding those statistics.

## Published Results

The [generated model pages](/docs/models/velociraptor_mongoliensis/anatomical)
list current training budgets and gates. When a run summary is available,
check its model revision, verification status and evaluation conditions
before comparing algorithms. See [how results are published](recipes.md#publication-per-deliverable).
