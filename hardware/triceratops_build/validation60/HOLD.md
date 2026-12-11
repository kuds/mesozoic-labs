# Basic powered hold for the 60 cm Triceratops

Run this first. The robot starts upright on a level floor and holds its home pose with the head, jaw,
eyelids and tail parked. No checkpoint is needed. This is a simulation of the 15.5 kg fore128 candidate.
It does not stand up from the ground or recover from a fall.

![Simulated hold during the first 10 N push, showing all four foot loads, tilt and drift](hold.png)

See the [initial PPO study](HOLD_TRAINING.md) for matched trials of trained corrections and the powered baseline.

## Run from the repository root

Use Python 3.12, NumPy, MuJoCo 3.10.0 and Gymnasium. The [build environment](../rl/requirements-colab.txt)
pins compatible versions. The first command runs a quiet 30-second hold. The second runs all 63 trials.
Either command exits with a nonzero status if any trial fails.

```sh
python -m hardware.triceratops_build.validation60.hold_check
python -m hardware.triceratops_build.validation60.hold_check --suite --workers 3 --csv /tmp/hold.csv
python -m pytest -q hardware/triceratops_build/rl/tests/test_basic_hold.py
```

To replay the four 10 N pushes, use the [rendering dependencies and skin assets](IDLE.md#reproduce-from-the-repository-root).

```sh
python -m hardware.triceratops_build.validation60.hold_replay /tmp/triceratops-hold.mp4
```

## Use the behavior

[BasicHold](../rl/hold.py) commands zero residuals on all 12 legs at 50 Hz. The simulated position servos
remain powered, with stiffness 150 N·m/rad and damping 5 N·m·s/rad. The floating base is free. The same
[model](expression.py) supports [optional gestures](IDLE.md), disabled for this comparison.

```python
from hardware.triceratops_build.rl.hold import BasicHold, hold_env

env = hold_env(seconds=30)
try:
    env.reset(seed=600)
    hold = BasicHold(env)
    hold.enter()
    while hold.active:
        obs, reward, terminated, truncated, info = hold.step()
        # info["hold_settled"] reports quiet motion on this control tick.
finally:
    env.close()
```

Enter after a stationary reset. The quiet indicator uses only joint velocities, gravity direction and
the gyro. It requires 0.4 s with each joint below 0.35 rad/s, angular speed below 0.16 rad/s and the
downward component of unit gravity above 0.99. Mean tilt over that window must be below 2°. A large
motion clears the window. The indicator can stay true through a small nudge. It cannot detect a missing
foot contact by itself. The independent [simulation check](hold_check.py) measures ground support every
millisecond. No corrective steps, root constraints or external support are used.

## Results

The [recorded trials](results/hold.csv) use one nominal start and 20 matched randomized starts for each
condition. Seed 600 starts with the soles at floor height and 10 ms delay. Seeds 601–620 vary the body
masses, friction, gains, force limits, leg angles and delay with the build's default distributions.
Sampled mass spanned 14.55–16.31 kg and delay spanned 0–10 ms. The pushes act at the chassis center of
mass for 100 ms each, in the forward, backward, left and right directions at 2, 4, 6 and 8 seconds.

| Condition | Passed | Lightest foot | Peak tilt | Peak drift | Longest recovery |
|---|---:|---:|---:|---:|---:|
| 30 s quiet | 21/21 | 25.59 N | 0.287° | 0.857 mm | — |
| 12 s with 10 N pushes | 21/21 | 23.50 N | 0.287° | 0.819 mm | 0.002 s |
| 12 s with 20 N pushes | 21/21 | 18.69 N | 0.287° | 1.783 mm | 0.485 s |

Each column reports the worst value in that group. Recovery starts at release and ends when the chassis
stays within 0.5 mm of its pre-push position, below 2 mm/s linear speed and below 1°/s angular speed
through the next pulse or end. Small deflections can stay inside the position tolerance for the whole push.

The proposed regression limits for this task require a complete episode, a quiet indication by 1 s and
again at the end, and recovery within 1 s of each release. From 0.5 s onward every foot must carry over
5 N, tilt must stay below 2°, horizontal chassis displacement from the 0.5 s reference below 3 mm, and
each leg's RMS torque below its assumed continuous rating. No leg may reach 99.9% of its force clamp
at any time. These are engineering checks for this scenario. A separate 150 N stress test correctly fails
with only two feet loaded at its worst, even though the robot finishes upright.

**Startup matters.** Quiet motion was detected within 0.46 s. The highest leg RMS torque stayed below 58.3%
of the [assumed continuous allowance](DRIVES.md). The nominal start peaked at 43.3 N on one foot. With
2 mm simulated reset clearance and leg angle variation that peak reached 277.5 N. The startup transient
is reported separately from steady support. Physical testing needs supported load transfer, measured
pad compliance, actuator temperatures and a power-loss test. Simulation cannot verify these.

The next comparison is a slow start, several four-beat strides and a return to this hold in one episode.
Keep the head parked until that transition is repeatable, then compare each gesture on the same starts.
