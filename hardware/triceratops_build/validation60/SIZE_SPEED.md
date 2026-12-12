# Would a bigger Triceratops move faster?

11 December 2026 · Simulation and published robot specifications

**Keep the 60 cm frame for the next prototype.** Size explains part of the difference from modern robot
dogs. The current forelegs are short, the pitch drives turn slowly and the scripted walk gives each foot
little time to return. The 0.259 m/s walk and 0.490 m/s burst are demonstrated simulation points. Finding
the fastest safe gait would require further control development and measured actuator limits.

## Size compared at the joints

| Robot | Mass | Overall dimensions, length × height | Useful speed comparison |
|---|---:|---:|---|
| Triceratops, revised | 15.5 kg assumed | 1.20 × 0.60 m to the frill | Four-beat walk 0.259 m/s, short running trot 0.490 m/s in simulation |
| [Unitree Go2 Air](https://www.unitree.com/go2) | About 15 kg with battery | 0.70 × 0.40 m standing | Listed speed range up to 2.5 m/s |
| [Boston Dynamics Spot Gamma](https://dev.bostondynamics.com/docs/concepts/about_spot#robot-specifications) | 32.5 kg net | 1.10 × 0.84 m standing | Listed maximum 1.6 m/s |

These manufacturers give maximum speeds. A normal walk, a diagonal trot and an all-out run have different
contact patterns. The earlier simulations used forward speed targets chosen for the demo. The project's
[PR #728 locomotion configuration](https://github.com/kuds/mesozoic-labs/blob/b69c4c043100799dd957b6c85650d016fa992d43/configs/triceratops_horridus/robot/locomote.toml)
trains at 0.075–0.15 m/s. The motion trials here use an independent scripted controller.

* The 60 cm Triceratops has shoulder pivots 28 cm and rear hips 32 cm above the floor in the neutral drawing.
  The two link lengths sum to 31.2 cm in front and 37.2 cm at the rear, measured to the ankle. The
  [Go2 model](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/go2_description/urdf/go2_description.urdf)
  has two 21.3 cm links to each foot center. That gives it about 37% more front and 15% more rear link length.
  These sums describe reach, not actual standing height. Foot shapes and joint travel matter.
* The Go2 model specifies 30.1 rad/s (287 rpm) at the pitch axis and 15.7 rad/s (150 rpm) at the knee.
  Our [36:1 X4](DRIVES.md) is limited to 83 rpm on the intended battery. The Go2's hip speed allowance is
  3.46 times as high. Catalog and model limits cannot predict simultaneous torque and speed or directly
  translate into ground speed.
* The diagram uses the [Go2 from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)
  posed with the hip pivots at 32 cm to compare leg geometry. The drawings are orthographic at a common scale.
  Only the Triceratops was simulated for locomotion. The long torso and extremities also affect turning and
  pitch response. See the [original form-factor analysis](../design/FORM_FACTOR_STUDY_50_80CM.md).

## Speed and leg timing

Speed equals distance per stride times strides per second. The brisk walk commands support for 72% of a
0.72 s stride, leaving 0.202 s for the foot to return. The diagonal trot gives it 0.272 s. A faster four-beat
walk at the same timing demands a quicker forward swing. The trot changes foot path and controller gains too.

| 60 cm profile | Requested m/s | Simulated m/s | Peak shoulder pitch rpm | Estimated peak gear load |
|---|---:|---:|---:|---:|
| Four-beat walk | 0.25 | 0.259 | 73.8 | 90% |
| Four-beat walk | 0.30 | 0.308 | **87.2** | **109%** |
| Diagonal trot | 0.30 | 0.296 | 78.2 | 88% |
| Four-beat walk | 0.40 | 0.398 | **115.0** | **160%** |

The simulator checks shaft speed after the run. Speeds above 83 rpm invalidate the hardware case. The
0.30 m/s trot uses 82% of the limiting joint's assumed continuous torque, above the provisional 80% design
target. At 1 m/s the walk and trot trajectories asked the feet to go outside their geometric reach. The
third profile, a faster diagonal gait, fell. These results apply to the tested trajectories only.

## Changing size with the same leg drives

For equal gait phase, joint targets stay the same. For a height ratio s, ideal stride scales with s,
cadence scales with 1/√s and speed scales with √s. Growing from 60 to 80 cm therefore suggests a 15.5%
increase in speed if the gait tracks perfectly. The gravitational moment for an equivalent posture scales
with mass times length. The estimated 80 cm model needs about 67% more static torque by that rule.

| Frill height | Estimated mass | Measured trot speed | Worst steady RMS / continuous | Estimated gear peak / catalog |
|---|---:|---:|---:|---:|
| 50 cm | 14.21 kg | 0.229 m/s | 67% | 74% |
| 60 cm | 15.50 kg | 0.248 m/s | 78% | 82% |
| 70 cm | 17.31 kg | 0.263 m/s | 94% | 91% |
| 80 cm | 19.36 kg | 0.263 m/s | **107%** | **110%** |

Even holding mass at 15.50 kg, the 80 cm trot reached 0.275 m/s at 99% RMS. With the estimated part
masses, the 80 cm burst reached 0.549 m/s but used 153% of continuous torque and lost most regular flight.
The four-beat walk failed at 75 and 80 cm, moving backward. These larger models would need separate tuning.
The earlier build study also found the battery bay too small at 50 cm.

## What to change first

1. Keep the 60 cm envelope. Tune the transition from four-beat walk to a grounded diagonal trot, with more
   swing time, shallower lift and measured velocity limits. Test forward speed tracking, braking and side drift.
2. For a much faster goal, compare a longer front link and a faster, lower-inertia pitch actuator at the same
   mass. Preserve output torque under load, shorten the heavy moving parts and check the sweep and landing
   loads. A lower reduction alone cuts output torque for the same motor.
3. Add closed-loop balance and foot placement using the IMU and joint or foot load estimates. Retest thermal
   margins and braking on an instrumented supported leg before increasing speed on a complete machine.

## Reproduce

Run from the hardware build with the [validation environment](README.md#reproduction).

```sh
python validation60/size_speed.py --out /tmp/size-speed.csv --jobs 4
python -m pytest validation60/test_size_speed.py
```

The [86 rows](results/size-speed.csv) contain 30 speed requests, including six rejected before simulation,
and 56 size comparisons. The size series has seven heights, two mass assumptions and four motions.
The 60 cm reference is repeated. The [script](size_speed.py) scales geometry with the project's
[builder](../sim/build_scaled_trike.py). The ledger series uses its part mass ratios, keeping the additional
2.75 kg of hardware and allowances fixed. The fixed-mass series changes only geometry and timing. In both
series drive limits, reflected inertia, gains, springs and nominal contact properties stay fixed. Stride periods
are rounded to 10 ms. The burst uses four stride periods per ramp and seven full strides. Geometry includes
scaled placeholders for the motors and electronics. This does not test component fit at other sizes.

The CSV status records only the selected numerical limits. A clean row cannot establish good contact quality,
adequate thermal margin, a safe operating speed or stability under disturbance. RMS compares a steady window
to the assumed continuous rating. Gear estimates include starts and stops. See [methods](README.md#methods-and-limits)
and the [separate duty-cycle analysis](BURST.md).
