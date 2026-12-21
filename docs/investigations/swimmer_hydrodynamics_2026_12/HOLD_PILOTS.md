# Short Hold experiments for both swimmers

**No policy held station for 120 seconds.** All 15 local PPO pilots completed
4,096 decisions without a physics fault. All 80 evaluation trials were also
fault-free. Depth was the first limit crossed in every fin trial. In Keuppia
the limiting factor depended on both the model and the training seed.

## Seconds until the first Hold limit crossing

For each reset, take the earlier crossing at 4 ms and 1 ms. Average those times
over resets 9001 and 8006. The median is across the three training seeds.
The last column counts training seed and reset combinations that lasted longer
than zero action on the same model and reset.

| Model | Zero | Seed 101 | Seed 102 | Seed 103 | Median | Beat zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nanaimoteuthis, phase advances each substep | 19.90 | 20.35 | 21.60 | 21.70 | 21.60 | 6/6 |
| Nanaimoteuthis, angle held for 100 ms | 19.90 | 24.30 | 20.70 | 20.20 | 20.70 | 6/6 |
| Keuppia, current model | 7.10 | 5.70 | 11.05 | 5.90 | 5.90 | 2/6 |
| Keuppia, normalized lift | 7.15 | 6.95 | 11.65 | 6.25 | 6.95 | 3/6 |
| Keuppia, single nozzle | 7.10 | 7.90 | 5.60 | 7.60 | 7.60 | 4/6 |

Both timesteps identified the same first limit in all 40 pairs and the same
time in 36. The largest difference was 0.4 s. Keuppia's native model and
normalized lift each hit tilt first in four of six policy pairs. The other
two hit depth with native lift and drift with normalized lift. The single
nozzle hit depth first in four pairs and tilt first in two.

**Interpretation.** The [fixed fin stroke](../../../examples/nanaimoteuthis_haggarti/README.md#water-forces-and-actuator-work)
used less positive power with advancing phase. Learned commands differed.
Across the six trained trials at 4 ms per timing, median positive actuator
power was 51.2 W with advancing phase and 18.8 W with held angles. These means
cover each episode until termination, including time after the first miss.
They cannot establish an energy saving for learned policies. Zero fin
amplitudes still let the servos correct initial joint offsets.

Keep testing depth control in the fin swimmer. For Keuppia, retain the native
model pending independent lift and thrust measurements. Switching to one
nozzle helped seeds 101 and 103 and hurt 102. Two starts and eight PPO updates
per policy give too little evidence to choose a force law or predict a full run.

## Reproduce the comparison

Run from the repository root with the training dependencies. The [script](compare_hold.py)
uses the shared PPO settings, Hold environments, paired evaluator and report
measurements. Each variant trains from scratch at 4 ms with the same three seeds.
Only the final policy is evaluated, deterministically, with the usual early stops.
Zero action runs once per variant and reset at each timestep. The 120 s Hold
limits are 15° tilt for both, 0.5 m depth and 5 m drift for Nanaimoteuthis,
and 0.05 m depth and 0.2 m drift for Keuppia.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m docs.investigations.swimmer_hydrodynamics_2026_12.compare_hold --workers 4 > /tmp/hold-pilots.csv
```

[Trial data](hold_pilots.csv) includes peak excursions, work rate, reward and
first misses. Training fault counts repeat across a policy's rows. The local
CPU run used Python 3.12, MuJoCo 3.10.0, NumPy 2.3.5, Gymnasium 1.3.0,
PyTorch 2.13.0 and Stable-Baselines3 2.9.0. No weights are saved.
