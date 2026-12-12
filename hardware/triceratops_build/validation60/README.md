# Triceratops 60 cm motion and build review

11 December 2026 · MuJoCo simulation and engineering estimates · No hardware measured

**Keep the 60 cm frill height, 1.20 m neutral length and 128 mm upper forelegs.** The revised model can hold a
powered stance, walk on four beats and turn both ways. The first hardware goal should be a supported stand,
then a slow walk and gentle turns. Test the brisk walk and trot under restraint only after resolving startup
loads. **Keep running disabled on hardware.** There is too little torque margin and too much uncertainty about
landing loads, motor inertia and cooling.

Start with the [basic powered hold](HOLD.md). It parks all seven expressive joints and tests the
same stance under quiet conditions and short pushes. The [walking pilot](LOCOMOTE.md) compares direct PPO
with corrections to a four-beat gait. The [optional gesture trial](IDLE.md) compares
head and tail movement with that neutral baseline before adding gestures to a walking policy.

The [expressive motion study](EXPRESSION.md) adds scripted head, jaw, eyelid and tail motion, a gentler arc
and a 0.168 m/s four-beat walk. It also evaluates [camera placement](VISIBILITY.md) and finish mass.

**For an occasional burst**, see the [short demonstration study](BURST.md). A separate 61 trials test the
entire launch, run, stop and powered stance. The proposed 4.80 s maneuver includes 2.24 s at full command.

The [robot dog comparison](SIZE_SPEED.md) examines leg length, drive speed and 50–80 cm variants.

Use the [mechanical layout](LAYOUT.md) for dimensions, interferences and remaining CAD work. The
[drive and power review](DRIVES.md) has motor data, source links, thermal assumptions and bench checks.

![Proposed frame and battery positions at zero joint angles](plan.png)

## What changed

The source is the [adopted build at 24e79822](https://github.com/kuds/mesozoic-labs/tree/24e7982250b295fb9f54025e4cc5384035e289c6/hardware/triceratops_build).
Its [original MJCF](../sim/generated/trike60_C_closed_capsule_fore128.xml) stays intact. The [earlier review](https://github.com/kuds/mesozoic-labs/blob/40eb88fe869a47b7d39301950f62a261711564f3/docs/reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md)
identified tapping during hold and uncertainties about build mass and rated loads. This study adds two candidate
assemblies, an independent 100 Hz trajectory controller and repeatable tests. The project training and hardware
decisions are unchanged.

* **Original.** Ten of twelve drive housings intersect other modeled solids in the neutral drawing. The original
  12.75 kg XML with the new brisk walk reached 0.268 m/s but spun an X4 at 86.8 rpm, above the 83 rpm cap.
  With the running trajectory it managed 0.444 m/s with only 5 ms maximum flight and repeated contact chatter.
  The original geometry matched to the candidate mass and controls produced nearly the same speeds as the
  revised layout. Changing the layout primarily addresses physical fit.
* **First prototype, 10 X4 and 2 X6.** The two X6s drive the front elbows. Move the roll motors toward the ends
  and the pitch motors inward. Move both 6S packs 27 mm forward and 24.5 mm lower, increase their separation
  from 1 to 10 mm, and separate the power and compute shelves. Add space and mass for the battery management
  system, Hall sensor and mounts. [Layout checks](results/clearances.txt) found no motor housing intrusion over
  0.1 mm in the revised samples. The minimum sampled pack-to-motor distance grew from 8.45 to 36.20 mm.
  The model weighs 13.45 kg, with 2.05 kg of distributed trunk allowance bringing the study mass to 15.50 kg.
  This allowance needs replacing with actual parts, masses and positions.
* **Alternative, 6 X4 and 6 X6.** Replace the rear hip pitch and knee drives with X6s. The mounts and crossmember
  have to change again. The four larger drives add 1.84 kg and about $636 at the [project prices](../sim/data/drives.json),
  excluding mounting changes. This leaves 3.5 mm between the closest motors and puts 48.3% of standing weight on
  the front feet, below the 50–60% goal. The 17.34 kg model ran at 0.484 m/s and its limiting joint shifted to
  a front hip at 81% of assumed continuous torque. This option merits a bench comparison if running is essential.

## What moved on level ground

The [190 primary trials](results/trials.csv) combine 19 [cases](results/settings.json) and ten motions. These
results are for the nominal 15.5 kg case, without gyro correction. Speeds follow the body heading. The two-sided
turn rows show the larger load and speed values. Load is the highest joint RMS torque divided by its own
continuous allowance. The gear column estimates peak gear load including start and stop, as a fraction of the
catalog peak. See the limits below.

| Motion | Result | Load | Peak X4 / X6 rpm | Gear | Interpretation |
|---|---:|---:|---:|---:|---|
| Stand | Four feet loaded | 49% | 2.8 / 2.2 | 13% | Holds from upright with power |
| Slow walk | 0.092 m/s | 56% | 38.7 / 30.7 | 59% | At least three loaded feet 97.7% of steady time |
| Brisk walk | 0.259 m/s | 65% | 73.8 / 50.7 | 90% | Met the 0.25–0.27 m/s goal on four beats |
| Pivots | ±11.7°/s | 62% | 29.0 / 38.0 | 38% | Chassis center moved up to 81 mm from the pivot start |
| Moving turns | ±8.5°/s | 67% | 34.6 / 38.5 | 52% | 0.074 m/s, about 0.50 m turn radius |
| Trot | 0.248 m/s | 78% | 66.8 / 52.7 | 82% | Alternating diagonal pairs |
| Fast gait | 0.475 m/s | 77% | 73.4 / 59.5 | **113%** | No steady flight, front pitch gear load flagged |
| Running trot | 0.492 m/s | **99.6%** | 55.4 / 41.0 | 88% | 88 flight intervals in 44 strides |

**Standing.** After ten seconds the frill reached 598.6 mm and the center of mass sat 18.3 mm forward of the
chassis origin, 288.6 mm above the floor. The front pair bore 53.3% and the lightest foot 23.4%. A diagonal
±0.5° flexion calibration error reduced the lightest share to 17.5%, versus under 0.4% in the original stiff
model. A matched original layout with softer controls reached 17.3%. Lower hold stiffness is important.
With leg torque removed, the chassis dropped **90.7 mm** in two seconds even with simulated damping and
joint stops. See the [20 standing checks](support.csv). The [hold trials](HOLD.md) add short chassis pushes.
Rising from the floor and self-righting remain untested.

**Walking.** All 19 nominal brisk strides kept at least three feet above 5 N during the steady interval. The left
hind knee reached its 18.9 N·m joint clamp 1.31 s into startup. Peak sole load reached 412 N across the full
trial versus 90 N in steady walking. Try gentler weight transfer and measured sole compliance before increasing
speed. At the upper X4 inertia estimate, even a slow walk exceeded the gear estimate during startup. In the
16.5 kg high-friction case changing only the modeled contact time constant to 16 ms reduced estimated peak
gear load from 45.0 to 24.5 N·m. A real pad needs impact testing.

**Running.** I used recurring contact-free intervals of at least 20 ms during forward travel to distinguish
flight from single-step chatter. The running trot spent 21.25% of steady time airborne, with flights up to 33 ms
and a peak sole load of 442 N. Halving the simulation step from 1 to 0.5 ms gave 0.490 m/s and the same 88
flights. The rear hip needed **7.47 N·m RMS against an assumed 7.50 N·m**. The upper inertia estimate raised
that load fraction to 153% and left only two qualifying flights. The larger rear drive variant reached 155% in
its high-inertia case with calibration error. Neither establishes a reliable 0.50–0.60 m/s gait.

## How sensitive are the results?

Across the 19 primary cases, the continuous estimate was exceeded in 0 slow walks, 6 brisk walks, 5 trots
and 9 runs. The peak gear estimate was exceeded in 5 slow walks, 7 brisk walks, 4 trots and 9 runs.
Two heavy fast-gait cases exceeded 83 rpm, reaching up to 96.7 rpm. These cases deliberately stress different
variables. Their counts are not estimates of failure probability.

[Paired calibration trials](results/calibration/trials.csv) use the same ten patterns of fixed ±0.5° encoder
offsets on all twelve joints for both assemblies. Each cell shows the worst sustained load in ten trials and
the number of peak gear warnings. These trials use the intermediate inertia estimate.

| Motion | 15.50 kg load | Gear warnings | 17.34 kg load | Gear warnings |
|---|---:|---:|---:|---:|
| Slow walk | 68.1% | 0 | 63.7% | 0 |
| Brisk walk | 79.9% | 2 | 71.8% | 5 |
| Left pivot | 68.6% | 0 | 51.4% | 0 |
| Right arc | 72.0% | 0 | 56.8% | 0 |
| Trot | 88.5% | 0 | 79.5% | 0 |
| Running trot | **102.3%** | 0 | 85.6% | 0 |

[Gyro feedback](results/steered/trials.csv) repeated the four straight motions on the same patterns. It
integrates yaw rate with simulated noise of 0.02 rad/s standard deviation, 0.001 rad/s bias, 20 ms command
delay and a correction capped at ±0.15 rad/s. On the first build, worst absolute lateral displacement over
the steady interval fell from 6.7 to 2.7 cm walking slowly, 70 to 11 cm trotting, and 2.42 to 0.32 m running.
Running exceeded continuous torque in 7/10 patterns without steering and 9/10 with steering. The heavier build
stayed below continuous estimates in all ten steered runs but reached 99% of the estimated gear limit. Heading
correction cannot control absolute path error or stabilize a fall.

## What the research branch adds

[PR #728](https://github.com/kuds/mesozoic-labs/pull/728) and
[claude/practical-bell-2xiyi0](https://github.com/kuds/mesozoic-labs/tree/b69c4c043100799dd957b6c85650d016fa992d43)
both resolved to `b69c4c04`. Its [research record, section 12](https://github.com/kuds/mesozoic-labs/blob/b69c4c043100799dd957b6c85650d016fa992d43/docs/TRICERATOPS_ROBOT_PORT_2026_11.md)
reports the older training recipe tapped its feet and failed on seeds 42–44. A gain penalty of 8 and home pull
of 80 improved the hold on exploratory seeds 42 and 43. They were used for tuning. The document lists 45 and
46 as future confirmation seeds. Its [locomotion configuration](https://github.com/kuds/mesozoic-labs/blob/b69c4c043100799dd957b6c85650d016fa992d43/configs/triceratops_horridus/robot/locomote.toml)
requests 0.075–0.15 m/s with a 600 s switch interval in 20 s episodes. It provides no evidence of trained turns
or running.

* I reran the PR's [fixed home command](hold_reference.json) at one heading on seeds 3042–3081. All 40 were
  clean, with 0.196 mm worst window drift, minimum foot share 21.5% and maximum settling force 1.068 body
  weights. This reference passes without a learned policy. Active balance remains unproven.
* In a [separate one-seed comparison](pr_motion.json), the PR's filtered 50 Hz action path achieved 0.094 and
  0.239 m/s on the two walks. At least one target clipped on 44% of pivot commands, 19% on arcs and 20% on
  the trot. Reducing sway to 15 mm and yaw rate to 0.14 rad/s produced ±8°/s pivots without clipping. Centering
  the trot produced 0.251 m/s. The running trajectory reached just 0.341 m/s. These scripted commands do not
  certify PPO or transfer the 100 Hz controller's results to that environment.

## Methods and limits

[Analytical inverse kinematics](gait.py) drives the joint servos of a free chassis. All motion comes from
foot contact. The [trial code](trials.py) starts upright, ramps amplitude over 1.5 s after a short hold, measures
whole strides for about 14 s from t = 3 s and includes a 3 s stop and settle window. Ground truth measures
motion. Only the optional steering experiment uses inertial feedback. A fall is flagged at chassis height
under 200 mm, tilt beyond about 45°, nonfinite pose or a simulation reset. In all **390 logged motion trials**
the chassis stayed upright with no detected body-floor or self-contact and no commanded range violations.
Some parts have disabled or simplified collision geometry. The [housing sweep](layout_check.py) is a separate
sampled check. No terrain, moving facial features, actuator outages in motion, fatigue or thermal equilibrium
was tested. The simulations are exploratory and include trajectories selected using these models.

The motion study clamps torque at 70% of listed peak. It screens speed and heating after simulation. The
7.5/12 N·m drive allowances assume 90% efficiency at the elbows and knees. The X6 continuous allowance
is provisional. The nominal X4 reflected inertia is 12 times the source XML's 0.00324 kg·m², bracketed by
3.28 and 32.8 times. X6 uses 5.9 times 0.004304 kg·m². Nominal dry friction is 0.6 N·m, floor friction 0.85
and MuJoCo friction impedance ratio 10. The gear warning uses the maximum absolute actuator torque less
reflected inertia times observed acceleration, divided by joint-equivalent catalog peak. A single impact sample
can trigger it. Neither this estimate nor the RMS fraction models a real gearbox rating or full torque-speed
curve. The motor data sources and competing inertia interpretations are in [DRIVES.md](DRIVES.md).

## Before a hardware trial

1. Confirm the exact X6 and measure both types on a protected rig. Record torque versus speed at 42–49.2 V,
   inertia, backlash, encoder zeros, current, thermal equilibrium and braking. Use 80% of measured continuous
   torque as an initial design goal. Re-run the simulations with measured parameters.
2. Build one instrumented rear leg and test a front elbow. Support the crank between independent bearings.
   At the assumed worst crank angle the X6 could impose 2.20 kN against its 2.0 kN radial limit. Validate
   actual loads, bracket stiffness, fasteners, limits and landing fatigue.
3. Extend the pack cradle for tolerances, protect it with a skid and separate it thermally from the Jetson.
   The matched 6S pair in series is 146.5 Wh nominal. Fit the contactor, radio, watchdog, cable bends and
   cooling ducts in detailed CAD. Check DC protection and regenerative clamping below the 55 V drive limit.
4. Use an overhead catch and guards. Verify power-loss behavior, lost commands and stopping before an
   untethered trial. Measure four foot loads with the full shell and batteries installed. Progress from
   supported stance to slow steps to turns. Retain a separate release decision for each faster gait.

## Reproduction

From `hardware/triceratops_build` with Python 3.12, MuJoCo 3.10.0, NumPy 2.3.5, SciPy 1.17.0 and pytest, run

```sh
python validation60/trials.py --jobs 4 --out /tmp/check
python validation60/trials.py --jobs 3 --out /tmp/check/calibration --cases design hind_X6 --calibration --motions walk brisk left arc_right trot run
python validation60/trials.py --jobs 3 --out /tmp/check/steered --cases design hind_X6 --calibration --motions walk brisk trot run --steer
python validation60/trials.py --cases design hind_X6 --motions stand --xml --out /tmp/check/mjcf
python validation60/support.py > /tmp/check/support.csv
python validation60/layout_check.py --steps 9
python -m pytest validation60
```

The exported XMLs contain the stand gains. Motion-specific gains, ramping and trajectories live in the Python
code. The original XML hash and parameters are included with each CSV in `settings.json`. For the optional
drawing and replay, use Matplotlib, Pillow, DejaVu Sans, FFmpeg with libx264 and an EGL-capable host.

```sh
python validation60/plan.py
python validation60/replay.py /tmp/Triceratops-60cm.mp4
```

For the two independent PR checks, use a separate checkout of `b69c4c043100799dd957b6c85650d016fa992d43`
with its environment dependencies including Gymnasium. Set `REVIEW` to the absolute path of this directory
and run from the PR checkout root.

```sh
PYTHONPATH=. python "$REVIEW/hold_reference.py"
PYTHONPATH=. python "$REVIEW/pr_motion.py"
```
