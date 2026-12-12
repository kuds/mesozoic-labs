# Stage 2 · walking on flat ground

**The 15.5 kg build can walk with a gait guide.** Both trained policies with revised timing tracked all
20 moving requests. Each kept a clean four-beat rhythm for 16 of them. The guide alone managed 17.
PPO reduced average speed error slightly. There is no evidence yet that it improves the footfall
pattern. When given direct leg control for the same short training budget, PPO stayed near the start.

This is the repacked 128 mm foreleg [hardware study](README.md). The registered SB3 notebook robot on
main is a separate 12.75 kg simulator with 59 observations and spring-held accessories. These checkpoints
and measurements belong to the build experiment. They cannot be used as notebook parents or certificates.

## One request per episode

The build branch calls the [recipe](../../../configs/triceratops_horridus/robot/locomotion.toml)
`locomotion`. It matches the single-request command distribution of the robot's
[locomote stage on main](https://github.com/kuds/mesozoic-labs/blob/d3ff4fbd/configs/triceratops_horridus/robot/locomote.toml).
Each episode asks for either a 20 s stand (15%) or 20 s at a fixed 0.075–0.15 m/s with an initial heading
offset up to ±0.26 rad. The controller can correct yaw to stay on that heading. There is no mid-episode stop,
new direction, terrain, push or expressive gesture. A smooth one-second onset eases the guide into motion.

[Locomote](locomote.py) reuses the shared command controller, tracking window and Gaussian tracking reward.
The velocity and yaw-rate errors are averaged over 1.10 s while walking. Standing uses instantaneous
tracking and the [hold costs](HOLD_TRAINING.md). Other shaping and termination rules come from the build
environment. The 50 Hz controller observes 56 sensors/history channels, speed and three body-frame commands.
The [transfer](locomote_transfer.py) copies both networks, exploration scale and 56 input statistics from
the matching 32,768-step hold. The old speed channel was always zero. All four command columns start with
zero weight and unit normalization. Adam and reward statistics restart. The optional hold actor costs end here.

Each of the six runs trained for 40,960 steps. The two worlds used 1,024 steps per rollout, five epochs,
batches of 512 and a 0.0001 learning rate. The first update used clip 0.02 and entropy weight 0.005.
The requested speed range ramps from a quarter to full scale over 8,192 steps, on future resets only.
Training added 0–1 kg payload, 0.9–1.1 overall mass scaling and 0–20 ms delay to the randomized build.
These are shorter schedules than the notebook uses.

## What the controller supplied

* **Direct** gives PPO all 12 leg targets. The maximum offsets are 0.15 rad in roll and 0.40 rad in pitch
  and flexion. Whole-episode stands use the hold limits of 0.03 and 0.06 rad respectively.
* **Guided** generates leg targets from inverse kinematics and elapsed time, with a 1.10 s stride.
  PPO can adjust them by the smaller hold limits. The guide alone is the same controller with zero corrections.
* **Revised** increases walking position gain from 150 to 285 N m/rad, retains damping and servo limits,
  shifts foot placement forward 3 mm, sets duty to 79% and lift to 27 mm, and adds a 5 mm third harmonic
  to the lateral sway to reduce front-foot lifts during hind swing. Stands keep the original gain.
  All variants retain the 4 Hz filter, servo delay and free chassis. The seven accessory axes stay parked.

## Paired results

Each row uses the same [25 diagnostic cases](locomote_eval.py) at 10 ms delay. Twenty walks combine
straight ahead and ±0.13 or ±0.26 rad with 0.075, 0.1125 and 0.15 m/s, repeating the midpoint on fresh
seeds. Five more episodes stay still. The [200 trials](results/locomote.csv) all reached 20 seconds.
Every stand met the tracking tolerances and the lightest foot carried at least 29.55 N after settling.

| Controller | PPO seed | Speed MAE, mm/s | Walking tracking | Clean walks /20 | Reached torque cap | Clipped target |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 171 | 112.54 | 0% | 0 | 0 | 0 |
| Direct | 271 | 112.53 | 0% | 0 | 0 | 0 |
| Guided | none | 3.41 | 100% | 0 | 4 | 16 |
| Guided | 171 | 3.49 | 100% | 0 | 4 | 17 |
| Guided | 271 | 3.42 | 100% | 0 | 4 | 16 |
| Revised | none | 1.98 | 100% | 17 | 9 | 15 |
| Revised | 171 | 1.87 | 100% | 16 | 11 | 15 |
| Revised | 271 | 1.62 | 100% | 16 | 9 | 15 |

Speed MAE is the mean absolute error of cruise velocity projected on the requested heading after 2 s.
Walking tracking counts eligible samples after settling, initial heading allowance and window fill.
A clean walk requires at least eight complete swings, ≥30 ms unloaded below 5 N, ≥2 mm sole clearance
and distinct landings ≥30 ms apart throughout in left hind, left fore, right hind, right fore order.
The independent 2 N touchdown counter can still record shorter repeat touches. No trial had measured
flight after settling. This diagnostic is separate from the registered robot's floor-contact gate.

**The drive caps matter.** In the revised set, all 15 walks at 0.075 m/s had clean order and none reached
a torque cap, though 12 clipped targets. At 0.15 m/s all 15 reached a cap and only eight kept clean order.
A target clip means the requested leg offset exceeded its action range. The torque ratio uses the *limited*
force, so 1.0 hides any excess demand. Lower RMS torque cannot establish peak reserve. Check gains, shocks,
actual mass and temperatures under support before hardware trials. Keep the top speed in simulation.

## Reproduction

Use the [build environment](HOLD_TRAINING.md#reproduction) and trusted local checkpoints. Use new output
directories. From the repository root run the following commands.

```sh
python -m hardware.triceratops_build.validation60.train_hold --out /tmp/trike-hold-training --arms both --seeds 71 72 --jobs 2
trainer=hardware.triceratops_build.validation60.train_locomote
for mode in direct guided refined
do
  option=""
  if [ "$mode" != direct ]; then
    option="--$mode"
    python -m "$trainer" --out "/tmp/locomote-$mode-baseline" --baseline "$option"
  fi
  python -m "$trainer" --out "/tmp/locomote-$mode-171" --hold /tmp/trike-hold-training/both-71 --seed 171 $option
  python -m "$trainer" --out "/tmp/locomote-$mode-271" --hold /tmp/trike-hold-training/both-72 --seed 271 $option
done
python hardware/triceratops_build/validation60/aggregate_locomote.py /tmp --zip /tmp/locomote.zip
python -m hardware.triceratops_build.validation60.locomote_replay /tmp/locomote.mp4 --refined --run-dir /tmp/locomote-refined-171
```

The [summary](results/locomote_training.csv) records trial metrics, training counts and checkpoint hashes.
For the [replay](locomote_replay.py) install the [rendering dependencies](IDLE.md#reproduce-from-the-repository-root).
Case 1201 requests 0.1125 m/s. The revised 171 policy travels 2.190 m, cruises at 0.11337 m/s, keeps
four beats and reaches a torque limit.
