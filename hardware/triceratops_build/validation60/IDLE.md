# Expressive standing in simulation

**Start with the [basic hold](HOLD.md).** Establish repeatable four-foot support before adding gestures or walking.
In this optional experiment, the standing servos held all four feet down through a 16-second gesture sequence.
The short PPO pilot increased chassis drift on all five matched starts. Keep zero leg action as the reference.

![Four moments from one simulated hold showing quiet stance, a curious look, browsing and alertness](idle.png)

## Controls

[TrikeEnvConfig](../rl/trike_env.py) accepts three values for `expression_mode`.

| Mode | Behavior at reset |
|---|---|
| `off` | Default. Preserves the original model and run-record format. |
| `neutral` | Holds the seven accessory servos at their trimmed positions on the nominal 15.5 kg model. |
| `auto` | Uses the same model and schedules idle at 0 s, curious at 2 s, graze at 6 s, alert at 10 s and idle at 13 s. The cycle repeats every 16 s. |

Both opt-in modes require `trike60_C_closed_capsule_fore128`. The policy still sends 12 leg actions at 50 Hz.
Zero actions command the neutral stance with the motors engaged. [Behavior](behavior.py) drives neck and tail pitch
and yaw, the jaw and both eyelids. It blends interruptions from the current target, limits command rates and
shares the leg delay. During motion, the gaze follows requested turns and chewing subsides.

After reset, call `env.set_expression("curious")` to override the schedule. The available cues are `idle`, `curious`,
`graze`, `alert`, `neutral` and `auto`. Each request lasts until another cue or reset. Read the active cue from
`info["expression"]` after each step. The [standing preset](expressive_hold.json) requests zero speed and uses
57 observations, omitting ankle angles, simulated linear velocity and foot loads.

## Measurements

Each row summarizes five 16-second holds. All completed with four feet above 5 N after 0.5 s of settling.
Drift is the largest horizontal chassis displacement from the settled position. Values below are the worst
across the five starts in each row.

| Experiment | Leg action | Lowest foot load | Peak tilt | Maximum drift |
|---|---|---:|---:|---:|
| [Neutral accessories](results/idle_check.csv) | Zero | 26.23 N | 0.151° | 0.646 mm |
| [Scheduled gestures](results/idle_check.csv) | Zero | 26.23 N | 0.151° | 0.646 mm |
| [Automatic gestures](results/hold_pilot.csv) | Zero | 28.61 N | 0.133° | 0.566 mm |
| [Automatic gestures](results/hold_pilot.csv) | PPO at 8,192 steps | 27.82 N | 0.174° | 0.696 mm |

The first pair uses nominal seed 600 and randomized seeds 601–604. The check sends each scheduled cue explicitly.
Tail pitch reached 59.7% of the [provisional servo RMS limit](EXPRESSION.md) during the gesture trials.
The second pair uses seeds 801–805 and a fixed 10 ms delay. One training seed checks the training and evaluation
path. Physical stability and servo temperatures remain unverified.

## Reproduce from the repository root

Use Python 3.12 with the [RL dependencies](../rl/requirements-colab.txt) and pytest. The replay also needs
Pillow, DejaVu Sans regular and bold, EGL, FFmpeg with libx264 and the [skin assets](EXPRESSION.md).
In shallow checkouts, fetch the skin revision with
`git fetch origin 40eb88fe869a47b7d39301950f62a261711564f3` if needed.
The paired check regenerates `results/idle_check.csv`.

```sh
python -m pytest hardware/triceratops_build/rl/tests/test_expression_control.py
python -m hardware.triceratops_build.validation60.idle_check
python -m hardware.triceratops_build.validation60.idle_replay /tmp/triceratops-idle.mp4
```

For the PPO smoke test use a fresh output directory. The comparison loads the checkpoint and normalization
statistics from that local run.

```sh
python hardware/triceratops_build/rl/train.py \
  --model trike60_C_closed_capsule_fore128 \
  --env-config hardware/triceratops_build/validation60/expressive_hold.json \
  --out /tmp/triceratops-idle-pilot --total-steps 8192 --seed 71 \
  --n-envs 2 --n-steps 512 --batch-size 256 --checkpoint-every 4096 \
  --eval-every 4096 --eval-commands 0 --eval-seconds 16 \
  --log-every 1024 --log-std-init -3.5
python -m hardware.triceratops_build.validation60.policy_hold /tmp/triceratops-idle-pilot \
  > /tmp/hold_pilot.csv
```
