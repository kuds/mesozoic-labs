# Short running demonstration

11 December 2026 · Follow-up to the [60 cm build review](README.md) · Simulation only

**Keep the 10 X4 and 2 X6 configuration for the first prototype.** For an occasional showpiece, model a
single run from a powered stand. I selected seven strides with a 1.28 s ramp at each end. This preserves
repeated flight, stays inside the modeled torque clamps in the nominal case and limits forward travel.
The 4.80 s movement includes 2.24 s at full command. Timing is a proposed demonstration profile.

| Phase | Duration | Result in the nominal 15.50 kg model |
|---|---:|---|
| Accelerate | 1.28 s | Front hip gearbox load estimate peaked at 26.69 N·m against 30 N·m catalog peak |
| Running trot | 2.24 s | 0.490 m/s, 1.10 m, 14 flight intervals of at least 20 ms, longest 34 ms |
| Decelerate | 1.28 s | Chassis moved a further 0.354 m after the slowdown request, including command delay |
| Settle | 1.50 s | All four feet carried at least 30 N each throughout the last 0.75 s |

The chassis advanced **1.62 m** from launch through settling and deviated at most 34 mm sideways. Its
nominal 1.20 m body adds to the space it occupies. These distances exclude any allowance for a failed
stop, lateral sweep, barriers or people. The slowdown follows a planned trajectory. It does not establish
emergency stopping distance. Halving the simulation step gave 0.488 m/s, 14 flights and 1.61 m of travel.

## Why the duration matters

| Full command | Movement including ramps | Travel | Maximum estimated heat in one winding set | Highest joint RMS over 30 s |
|---|---:|---:|---:|---:|
| 2.24 s | 4.80 s | 1.62 m | 47.3 J | 75.3% |
| 3.20 s | 5.76 s | 2.09 m | 56.9 J | 76.3% |
| 4.80 s | 7.36 s | 2.88 m | 73.0 J | 78.0% |

The shortest run reduces estimated heat in the most loaded motor by 35% compared with the longest.
All three durations produced the same peak gearbox estimate during acceleration and the same 444 N peak
sole load. Reducing the ramps to 0.64 s caused torque clipping and a 104% gear estimate. The contact timing
matters too. A 1.36 s ramp produced a 127% gear estimate. Changing the ramps requires a new test.

During the seven full strides the rear hip pitch drive needed 7.47 N·m RMS, 99.6% of the assumed continuous
rating. Over launch through settling, the worst ratio was 84.9% at a rear knee. Holding for the remainder of
a simulated 30 s window reduced it to 75.3%. Each ratio is calculated per joint, then the largest is reported.
The model continues under power after the run. The 30 s observation is **not a repeat interval**. A physical
test must measure hot starts, battery voltage, stop behavior and thermal recovery in the final enclosure.

## Motor comparison and remaining risks

The [61 logged trials](results/bursts.csv) include six duration comparisons, six other ramp times, nine
sensitivity cases and 20 paired calibration and gyro patterns on each build. Both builds returned to four-foot
support. The operating limits still matter even when simulation stays upright.

| Twenty steered bursts per build | 10 X4 + 2 X6 | 6 X4 + 6 X6 |
|---|---:|---:|
| Mass | 15.50 kg | 17.34 kg |
| Mean speed range during full strides | 0.482–0.491 m/s | 0.454–0.477 m/s |
| Maximum sideways deviation | 46 mm | 48 mm |
| Highest per-joint RMS ratio during full strides | 103.4% | 84.4% |
| Highest per-joint RMS ratio over 30 s | 89.5% | 66.4% |
| Trials reaching software torque cap | 1 of 20, for 1 ms | 0 of 20 |
| Trials exceeding estimated gear limit | 0 of 20 | 4 of 20, all at front hip pitch |
| Highest sole load | 487 N | 589 N |

The four additional X6s reduce sustained load but shift more stress to the front at landing. Keep the option
open if the original motors fail mounted thermal tests. No build is ready for a public running demonstration.

**Resolve the X4 inertia discrepancy first.** With the higher inertia interpretation and nominal calibration,
the lighter build reached 4.38 times the estimated gear limit and 1,301 N on a sole, with 272 ms of torque
clipping. The simulated drive cannot enforce a real combined torque-speed envelope or model gear failure,
so those numbers flag a failed scenario. Test one of each motor on a guarded dynamometer and both a rear leg
and a front elbow with independent crank support. Verify bus clamping, hard stops, landing loads, temperatures
and planned and fault stops under an overhead catch. See [drive and power checks](DRIVES.md).

## Reproduction and measurement

Run from the build directory using the [same environment as the main study](README.md#reproduction).

```sh
python validation60/burst.py --jobs 4 --out /tmp/bursts.csv
python validation60/replay.py --burst /tmp/Triceratops-burst.mp4
python -m pytest validation60/test_burst.py
```

[burst.py](burst.py) uses the existing harmonic gait in [trials.py](trials.py). The full-command window here
starts immediately after the ramp, including the first stride. The prior longer tests allow extra time to
reach steady motion. The 20 steering cases use seeds 201–210 and 301–310, fixed ±0.5° joint errors and the
same noisy gyro correction as before. The duration comparisons use nominal calibration without steering.
The replay shows the nominal sequence in real time, then 0.96 s of that run at quarter speed.

* The controller holds for 0.5 s before launching, plus modeled command delay. The nominal 20 ms delay
  applies to the slowdown too. Position is measured in the initial floor frame. The stance check requires
  more than 5 N at every foot and less than 1 mm planar drift throughout the last 0.75 s of settling.
* For each leg drive integrate squared shaft torque divided by squared continuous allowance from launch
  through the 1.5 s settling tail. The maximum is `equiv_s`, equivalent seconds of loading at the assumed
  continuous rating. The square root of each integral divided by elapsed time gives its RMS fraction.
  `cycle30_fraction` includes separately integrated standing torque to 30 s from launch. No second run occurs.
* Copper energy uses the [cold resistance and torque constants](DRIVES.md) and includes movement and settling.
  It excludes the subsequent extended hold. The calculation does not predict temperature or battery runtime.
  `clip_ms` measures time when any leg reaches its software torque cap. `clamp_share` retains the main study's
  separate 99%-of-cap proximity measure. Gear and speed checks cover entry, all full strides, exit and settling.
