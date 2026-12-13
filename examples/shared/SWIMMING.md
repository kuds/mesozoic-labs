# Training the free swimmers

[*Nanaimoteuthis haggarti*](../nanaimoteuthis_haggarti/README.md) and
[*Keuppia levante*](../keuppia_levante/OPEN_WATER.md) both swim in still seawater.
Each has a free mantle, flexible appendages, a small net weight and a model of the
water accelerated with the body. Forces act on the animal through its own actuators.
The screens below are experiments. A pass does not confer curriculum certification.

## Run a screen

1. Run section 1 of the [SB3 notebook](../../notebooks/sb3_training.ipynb).
2. In section 2, **Configuration**, choose `nanaimoteuthis_haggarti` or `keuppia_levante`
   for `SPECIES`. Both swimmers have only the `anatomical` embodiment. Set `BEHAVIOR`
   to `hold`, `locomote`, `follow_direction` or `recover`. Check `SEED` and
   `USE_GOOGLE_DRIVE` on that same form, then run the configuration cell.
3. Run the next two marine cells. The first defaults to `MARINE_MODE = "train"`
   and `MARINE_DECISIONS = 512` for one PPO update. The second displays the
   reports. Stop there. Sections 3–9 train and evaluate land models.

The launch cell prints a new directory under `logs/marine/<species>/<behavior>/`.
In Colab with Drive enabled, the logs are under `MyDrive/mesozoic-labs/logs/`.
To reopen a completed run, select the same model and behavior in section 2.
Set `MARINE_MODE = "view"` in the launch cell, paste the absolute path of the
run directory into `MARINE_VIEW` and run both marine cells. This displays the
saved results without starting training.

For the same experiment from the repository root, install the training extra and
start in a fresh output directory. This example trains one PPO update and screens
the resulting policy on a left and a right turn.

```bash
python -m pip install -c constraints.txt -e ".[train]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.shared.train_marine keuppia_levante \
    --behavior follow_direction --timesteps 512 --seed 42 \
    --eval-seeds 9001 8006 --workers 2 --record-forces \
    --output /tmp/keuppia-turns
```

Substitute `nanaimoteuthis_haggarti` for the fin swimmer. Supply a trusted
`--checkpoint` and set `--timesteps 0` to evaluate the same behavior without
training. For additional training, supply a positive number of new decisions.
A Hold checkpoint can initialize another behavior of the same animal. Training
uses 4 ms physics steps. Every screen reloads a checkpoint and compares its
deterministic actions with neutral controls on matched starts at 4 ms and 1 ms.
The observations and subsequent policy actions depend on each integration.

## What counts as success

Limits apply to the whole animal's center of mass relative to its initial position
and the mantle's up axis relative to vertical. The shorter animal has smaller
station limits. These are provisional engineering targets.

| Species | Depth change | Horizontal drift at station | Tilt | Moving command |
| --- | ---: | ---: | ---: | ---: |
| *Nanaimoteuthis* | ±0.5 m | 5 m | 15° | 0.135–0.27 m/s |
| *Keuppia* | ±0.05 m | 0.2 m | 15° | 0.02–0.04 m/s |

- **`hold`** keeps station with no requested heading for 120 s. Any excursion
  outside the station limits fails the trial, even if the swimmer later returns.
- **`locomote`** swims for 40 s. The bearing starts within ±0.10 rad of the
  initial heading. About 15% of starts request zero speed instead. Those must
  meet the station limits for the full 40 s. Use seed 4 to include a hover.
- **`follow_direction`** swims for 40 s on a bearing 5–12° left or right of
  the initial heading. The target stays fixed in the world as the animal turns.
  Seed 9001 requests a right turn and seed 8006 a left turn.
- **`recover`** keeps station for 40 s with a vertical push on the mantle
  from 2 to 3 s. The seeded upward or downward force equals body mass times
  0.18 m/s² for the fin swimmer or 0.018 m/s² for *Keuppia*. The station limits
  apply through 2 s and again from 10 s to the end. The intervening grace period
  allows the animal to return under its own power.

Moving trials must keep depth and tilt within limits throughout. At each decision
from second 10 onward the heading must be within 3° of the command, speed along
the requested bearing within 20% of target speed and lateral speed within 20% of
target speed in either direction. Speeds come from center-of-mass displacements
over the trailing two seconds. The heading error is target minus actual bearing,
positive to the left. On a zero command the heading error is masked.

Each decision lasts 0.1 s. A tilt above 60°, a vertical displacement beyond four
times the depth limit or a physics failure always stops the episode early. A
smaller miss leaves time to practice corrections. A good return can accompany a
failed screen.

## Commands and measurements

The last three policy inputs are the shared direction controller's normalized
forward speed, lateral speed and yaw rate. A turn uses a yaw-rate command capped
at 0.03 rad/s. Both animals can steer towards a requested bearing while swimming
forward. The preceding inputs contain joint state, gravity, angular velocity,
linear velocity and acceleration, phase and displacement from the start.
The four outputs control independent fin amplitudes for *Nanaimoteuthis* and a
bounded three-axis jet plus differential tendon pull for *Keuppia*.

For a repeatable simulator probe, pin a moving task's speed and relative bearing
at reset. A positive speed up to the species maximum and a bearing within ±15°
are accepted. In `locomote`, passing only a speed of zero requests a hover.

```python
from examples.shared.swimming import SwimmingEnv

with SwimmingEnv("keuppia_levante", "follow_direction") as env:
    obs, info = env.reset(seed=42, options={"target_speed_m_s": 0.03, "target_heading_deg": -6})
    print(info["heading_error_deg"], obs[-3:])
```

Start with `reports/summary.md` and `reports/report.png`. Compare `reports/pairs.csv`
against `reports/episodes.csv` to distinguish timestep sensitivity, first misses
and physics faults. Use `evaluation/policy-<seed>.png` for the motion, and
`reports/learning.png` for PPO updates when present. The fin Hold screen also has
[fin and stroke diagnostics](../nanaimoteuthis_haggarti/README.md#swimmer-reports).

With `--record-forces`, water forces average the fluid and acceleration reaction
on the whole swimmer over each completed decision. Forward is along the requested
bearing or the initial heading at station. Buoyancy, weight and any recovery push
are separate. Positive actuator work sums positive force times actuator velocity
times timestep per actuator. This measures mechanical work on the animal and
excludes jet pumping losses and the energy carried off by the water.
