# Initial hold training for the 60 cm Triceratops

The target is a quiet, four-foot stance from an upright start on a level surface. The
[powered hold](HOLD.md) supplies the reference. It uses the same free chassis, position servos,
neutral head and tail trim, and nominal 15.5 kg model as the trained policies. Nothing here
establishes hardware temperatures, stability on rough terrain, recovery from a fall or walking ability.

## What changed

[TrikeEnv](../rl/trike_env.py) now supports four optional hold costs. The
[neutral preset](neutral_hold.json) applies them after 0.5 seconds at rest. Travel or turn commands
disable the costs immediately. After stopping, the controller waits another 0.5 seconds before taking a
new position reference. Every hold weight defaults to zero. The existing gait and gesture presets keep
their original rewards.

| Cost | Per 20 ms control step in the preset |
|---|---|
| Support | Average each foot's normal load over the 20 physics steps. For the weakest of these averages as a fraction of current body weight, subtract `0.10 × max(0, 1 − share / 0.10)²`. A fully unloaded foot costs 0.10. Unequal front and rear loads are fine. |
| Drift | Allow the first 1 mm of horizontal chassis displacement. The cost rises quadratically to 0.05 at 4 mm and stays capped. |
| Rotation | Subtract 0.20 times squared chassis angular speed in rad/s, covering pitch, roll and yaw. |
| Leg torque | Subtract 0.02 times the mean squared fraction of each drive's assumed continuous torque. This cost fades as the existing late heat penalty ramps in. The short pilot never reaches that ramp. |

The policy sees 57 sensor and command channels. It has no foot load, passive ankle or simulator
linear-velocity inputs. The simulator supplies the extra measurements to the reward and the independent
evaluator. Twelve leg actions at 50 Hz adjust the home targets by at most 0.03 rad in roll and 0.06 rad
in pitch and flexion. The 4 Hz action filter and servo delay remain active. Accessories stay parked.

### PPO options

[PR #728](https://github.com/kuds/mesozoic-labs/pull/728) inspired two optional costs on the actor.
They are added to the PPO minibatch loss before gradient clipping, separately from the simulation reward.
The [implementation](../rl/hold_ppo.py) uses the pre-clip mean leg command μ on normalized observations.

* `--home-pull-coef 80` multiplies the mean squared value of μ, encouraging a return to the home command.
* `--gain-penalty-coef 8` multiplies a stochastic estimate of the squared sensitivity of μ to its inputs.
  Each sample uses a standard normal probe w and the squared norm of the Jacobian product Jᵀw. The
  probes use a separate random stream to keep exploration comparable.

Both default to zero. Enabling either requires a straight, zero-speed-only training task.
Resume a checkpoint with the same coefficients. A resumed session seeds a fresh probe stream.
Use stock PPO with the matching frozen observation normalizer for evaluation.

## Experiment

Each variant ran twice with training seeds 71 and 72. Each run used 32,768 environment steps,
two environments, 512 steps per environment per rollout, five PPO epochs, batches of 256 and
two 128-unit ELU layers per network. The initial log standard deviation was −2.5. The learning rate
declined from 0.0001 to 0.00003. The two starts share one environment seed because the vectorized
trainer adds the environment index to the training seed. These comparisons are exploratory.

Each episode lasts eight seconds. The existing terrain ramp controls the stages at reset. Sensor noise
and a 0–10 ms delay apply throughout.

1. Start with nominal physics and the soles at floor height through step 8,192.
2. Randomize friction, mass, gains, force limits and initial leg angles, with 2 mm sole clearance.
3. After step 16,384, ramp up one 100 ms sideways push between seconds two and six in 70% of
   episodes. At step 24,576 the upper impulse reaches mass × 0.125 m/s, about 19.4 N for the nominal body.

The [evaluator](hold_eval.py) loads the final checkpoint and normalization statistics, checks the
policy interface and disables training pushes. Each policy faces the same 18 trials of 12 seconds
each. They combine nominal seed 600 and five randomized starts (901–905) with quiet, 10 N and
20 N conditions. Each push trial applies four separate 100 ms pulses, one in each horizontal direction.
The [original pass criteria](HOLD.md#results) apply, including all four feet above 5 N at every
millisecond after 0.5 s. A repeat touchdown requires at least 10 ms at or below 2 N before landing.
This distinguishes short contact rebounds from taps. Training returns are not compared across rewards.

## Results

**Keep the powered hold as the default.** The two actor penalties together produced the quietest
learned stance. They reduced mean peak drift at rest by 27% versus standard PPO. The baseline with
zero corrections still drifted slightly less. Under 20 N pushes, the policy with all four reward terms
alone had the smallest mean peak displacement but also the longest worst-case recovery. No variant
showed a clear overall advantage over simply holding the home targets.

| Controller | Passed | Quiet drift | 10 N drift | 20 N drift | Slowest recovery | Highest leg RMS |
|---|---:|---:|---:|---:|---:|---:|
| Powered hold, zero corrections | 18/18 | 0.268 mm | 0.514 mm | 1.611 mm | 0.482 s | 55.4% |
| Original PPO reward | 36/36 | 0.378 mm | 0.538 mm | 1.540 mm | 0.575 s | 58.6% |
| Support only | 36/36 | 0.378 mm | 0.538 mm | 1.540 mm | 0.575 s | 58.6% |
| All four hold costs | 36/36 | 0.379 mm | 0.539 mm | 1.530 mm | 0.587 s | 58.0% |
| All four plus home pull | 36/36 | 0.298 mm | 0.517 mm | 1.590 mm | 0.526 s | 56.8% |
| All four plus gain penalty | 36/36 | 0.300 mm | 0.518 mm | 1.585 mm | 0.531 s | 56.7% |
| All four plus both actor penalties | 36/36 | 0.277 mm | 0.515 mm | 1.605 mm | 0.507 s | 56.1% |

Drift is the mean of per-trial peak horizontal displacements from the 0.5 s position. Leg RMS is the
largest single-joint RMS fraction of the assumed continuous torque across all trials for that row.
No trial recorded a repeat landing after settling. See the [234 trial records](results/hold_training.csv)
and [12 training summaries](results/hold_optimizer.csv). Each training run completed 80 full episodes.
The evaluation starts repeat across variants. The counts measure repeatability on this panel.

**When the support term matters.** In the main runs it never activated. Each support-only policy matched
the corresponding original policy byte for byte, verified by the SHA-256 of the checkpoint's policy.pth.
The 1 mm drift allowance also left very little signal during training. The measurable change in quiet
drift came primarily from regularizing the actor.

A [second experiment](results/hold_stress_optimizer.csv) compared the original and support-only rewards
with larger training pushes. Every eligible episode received a pulse, ramping to at most 0.26 m/s of
equivalent free-body velocity change (about 40 N at nominal mass). Each support-only run registered a
penalty in four of its 32 rollouts. The [evaluation](results/hold_stress_training.csv) used the same
0, 10 and 20 N panel. Both variants passed 36/36 and had the same mean peak drift to 0.001 mm
(0.386, 0.544 and 1.541 mm respectively). The 40 N training ceiling is not an evaluated recovery rating.

All 16 runs together used 524,288 simulated environment steps. These are short training comparisons.
The support term is useful for flagging sustained unloading, as checked with a deliberately biased
stance in [the tests](../rl/tests/test_hold_reward.py). This experiment provides little evidence that
it improves a stance already maintaining four-foot support. The [locomote pilot](LOCOMOTE.md) uses the two
combined-cost checkpoints as parents for fixed-request walking.

## Reproduction

From the repository root use the [pinned build packages](../rl/requirements-colab.txt).
The pilot used Python 3.12.14, MuJoCo 3.10.0, NumPy 2.5.5, Gymnasium 1.4.0,
Stable-Baselines3 2.9.2 and PyTorch 2.15.0+cpu. Use a fresh output directory for each invocation.
Reduce `--jobs` to run fewer experiments concurrently. All individual records, monitors, training logs,
checkpoints and evaluation CSVs stay under the output directory.

```sh
python -m hardware.triceratops_build.validation60.train_hold --out /tmp/trike-hold-training --jobs 4
python -m hardware.triceratops_build.validation60.train_hold --out /tmp/trike-hold-stress --jobs 3 --stress --arms original support
```

For a single variant append `--arms both --seeds 71` to the first command. To evaluate or render
a trusted local checkpoint, keep the run record, policy and its matching VecNormalize file together.
The video uses the [rendering dependencies](IDLE.md#reproduce-from-the-repository-root) and the nominal 10 N trial.

```sh
python -m hardware.triceratops_build.validation60.hold_eval --run-dir /tmp/trike-hold-training/both-71 --out /tmp/hold-eval.csv
python -m hardware.triceratops_build.validation60.hold_replay /tmp/trike-trained-hold.mp4 --run-dir /tmp/trike-hold-training/both-71
python -m pytest -q hardware/triceratops_build/rl/tests/test_hold*.py
```
