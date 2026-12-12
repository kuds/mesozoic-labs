# Triceratops robot · hold and locomote pilots

Follow the [notebook setup](README.md#train-the-60-cm-robot-in-colab) to train the 15.5 kg revision 2
robot. This port of [the hardware study](https://github.com/kuds/mesozoic-labs/pull/733) keeps the 59-input,
12-action interface. Begin with a new hold. Save its normalization statistics and policy together.

## What PPO controls

The twelve leg servos still receive position targets through the same action filter and delay.
The hold policy can correct the powered home pose by 2 mrad per axis. During locomote its four
pitch outputs jointly control stride amplitude. The remaining differences trim individual legs.
On transfer the actor starts with an added 0.50 pitch bias for each leg. This puts the nominal gait
within reach of the inherited policy immediately. A zero action produces no steps. A stationary
request suppresses the guide even with a positive drive. The [controller](robot/reference.py)
calculates nominal leg trajectories for a 1.10 s stride. PPO does not have to discover footfall order.

Each 20-second episode contains one fixed heading and speed, or a stationary request. The test
uses the normal command distribution with cruise speeds between 0.075 and 0.15 m/s and an initial
heading offset of up to 0.26 rad. The live controller corrects deviations. Command changes,
expressive cues and following a sequence of directions are outside this experiment.

## Earlier 12.75 kg robot (revision 1)

The results below came from [#734](https://github.com/kuds/mesozoic-labs/pull/734).
Use commit `64e46dac` to reproduce these runs.

[Measurements and checkpoint hashes](data/robot_ppo_pilot.json)

| Hold PPO seed and budget | Clean over all headings | Clean episodes | Lower bound | Worst window displacement |
|---|---:|---:|---:|---:|
| 42, 8,192 steps | 40/40 | 240/240 | 0.928 | 0.198 mm |
| 43, 8,192 steps | 40/40 | 240/240 | 0.928 | 0.203 mm |

Both policies maintained four-foot support throughout the scoring window. The lightest foot carried
at least 21.5% of the floor load, above the 17% requirement. The displacement limit was 0.8 mm.

The hold test uses 40 reset seeds, each turned to −90°, −45°, 0°, 45°, 90° and 180°. For the gate,
a seed counts only if it is clean in all six orientations. The one-sided 95% lower bound on that
fraction must reach 0.80. This statistic describes reset robustness within a trained policy. It cannot
estimate how often a new training run will succeed.

| Locomote controller | Successful cruises | Successful stands | Mean absolute speed error |
|---|---:|---:|---:|
| Fixed 0.50 pitch drive and no learned corrections | 20/20 | 5/5 | 4.24 mm/s |
| PPO seed 42, 16,384 steps | 20/20 | 5/5 | 3.47 mm/s |
| PPO seed 43, 16,384 steps | 20/20 | 5/5 | 3.63 mm/s |

For each trained policy the cruise survival and success lower bounds were 0.861, over the respective
0.80 and 0.60 requirements. Every cruise met the tracking tolerances after settling and had zero
measured flight. All 40 cruises had a fore and hind pair alternation score of 1.0. Mean stance slip
was about 16 mm/s. Speed error compares mean velocity along the requested heading to requested speed.
These tests support assisted walking. The guide accounts for most of the performance.

### Additional checks on revision 1

* A separate seed 42 hold trained for 98,304 steps produced 40/40 clean trials on seeds 4042–4081 at
  0°. This is a single-heading diagnostic.
* A separate 98,304-step locomote run initialized from the **8,192-step** seed 42 hold passed all
  20 cruise and five stand cases on a fresh panel beginning at 4042. Mean speed error was 3.39 mm/s.
* The warm-start noise scan on the original seed 42 hold reached the horizon in 12/12 trials. We
  used three seeds (3042, 3043, 3052) and one stream at each of mean, inherited noise, log standard
  deviation −1.6 and −1.0. The small scan cannot establish a safe noise ceiling.

## Scope and reproduction

These local CPU tests used the notebook's shared trainer, four environments, MuJoCo 3.10.0,
Gymnasium 1.3.0 and SB3 2.9.0. The first hold and locomote runs used two and four PPO updates.
The walking runs started from the saved hold pairs while the hold evaluations were running.
We evaluated the trained final pairs with the registered scoring functions and checked report
binding against each selected checkpoint. These are local experiments without published notebook
certificates. The normal notebook selects among candidate checkpoints and requires a certified parent.

The standard 11-million-step hold and 10-million-step locomote budgets are unchanged. Even the longer
revision 1 pilots finish inside the 100,000-step warm-up of locomote. The 2-million-step speed ramp starts at
25% of the target range in training. Evaluation uses the full range. Full-length training, Colab
runtime and actual hardware performance remain unverified.

From the repository root, install the training packages with the repository constraints. Use only
trusted checkpoints. The hold and walking gates take substantially longer than the short training runs.

```sh
python -m pip install -c constraints.txt -e ".[train]"
for seed in 42 43
do
  python -m environments.triceratops_horridus.scripts.hold_pilot --seed "$seed" --out "/tmp/hold-$seed" &&
  python -m environments.triceratops_horridus.scripts.locomote_pilot --seed "$seed" --hold "/tmp/hold-$seed" --out "/tmp/walk-$seed"
done
python -m environments.triceratops_horridus.scripts.locomote_pilot --guide --out /tmp/guide
python -m environments.triceratops_horridus.scripts.locomote_pilot --seed 42 --hold /tmp/hold-42 --steps 98304 --panel-seed 4042 --out /tmp/extra-walk
python -m environments.shared.scripts.warm_start_noise_scan --species triceratops_horridus --embodiment robot --model /tmp/hold-42/models/stage1_final.zip --vecnorm /tmp/hold-42/models/stage1_final_vecnorm.pkl --out-dir /tmp/scan --seeds 3042,3043,3052 --streams 1 --log-std -1.6 -1.0
```
