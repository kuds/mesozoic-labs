# Triceratops at 60 cm • expressive motion study

**Give the animal time to notice something before it moves.** Keep the 60 cm frill, 128 mm upper forelegs,
ten X4s and two front X6s. Start with a deliberate amble, let the head lead the turn, then use a quicker
four-beat walk when the animal has somewhere to go. In simulation this last walk was 83% faster than the
amble. It leaves more room for load variation than the 0.259 m/s experiment.

The **31.6 s real-time replay** shows four separate trials on level ground. Each starts from the same stance.
The cuts do not demonstrate switching between gaits in motion. The [interactive size study](SIZE_SPEED.md)
and [brief running trial](BURST.md) cover the higher-speed alternatives. Keep running experimental.

## What to look for

| Replay time | Behavior | Nominal result at 15.50 kg | Three or more feet loaded | Highest leg RMS as share of assumed continuous torque |
|---|---|---:|---:|---:|
| 0–6.92 s | Raise the head, look 21° right, blink, dip the beak and chew twice | 11° jaw opening | 100% | 46% |
| 6.92–13.72 s | Amble with a glance to one side and a delayed tail sweep | 0.092 m/s | 98.0% | 56% |
| 13.72–21.64 s | Head leads a left arc, tail follows the weight shift | 0.059 m/s at 6.7°/s | 97.3% | 60% |
| 21.64–31.60 s | Shorten the stride period, keep the same foot order, slow to a stand | 0.168 m/s | 100% | 65% |

Speeds, loaded fractions and leg RMS use the steady interval. A loaded foot carries over 5 N. We also checked
entry and stopping for falls, overtravel, saturation and loss of contact. None occurred in those four nominal
trials. The quick walk briefly depended on a single loaded foot during transition. Its 100% statistic applies
to cruise. The standing trial kept every foot above 35 N from 0.40 s through the end, including the head dip.
The brief initialization at time zero precedes the gestures.

## What the anatomy supports

The project's [adult reconstruction](https://github.com/kuds/mesozoic-labs/blob/40eb88fe869a47b7d39301950f62a261711564f3/docs/reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md#L41-L56)
puts the shoulders below the hips and carries a large head on a short neck. The robot keeps its shoulder
and hip pivots at 280 and 320 mm. The [adult walk](https://github.com/kuds/mesozoic-labs/blob/40eb88fe869a47b7d39301950f62a261711564f3/examples/triceratops_horridus/reference_walk.py#L1-L15)
uses a repeating left hind → left fore → right hind → right fore sequence. We checked for this order using
actual returns above 5 N after at least 30 ms unloaded, counting four per cycle from any starting foot.
The [reference authors](https://github.com/kuds/mesozoic-labs/blob/40eb88fe869a47b7d39301950f62a261711564f3/docs/reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md#L101-L118)
explain the uncertainties. Tracks help constrain where the feet go. The timing, glance, blink, chewing,
tail gestures and colors are artistic choices.

[The replay](expressive_replay.py) puts the project's [adult hide, digits and skull](https://github.com/kuds/mesozoic-labs/tree/40eb88fe869a47b7d39301950f62a261711564f3/environments/triceratops_horridus/anatomical/assets)
over simulated joint positions. [The visual model](hide.py) adapts the contours to the compact chassis,
uses one tail base, and enlarges the eyes slightly for legibility. This surface is decorative. Its toes,
frill, horns, jaw and lids have no effect on the solved contacts. Apparent skin clearance, fabric folds and
the fit around the moving legs still need CAD and physical mock-ups. The hardware model's sole and shell
proxies determine contact. The gaze is scripted. The [camera study](VISIBILITY.md) found the cradle blocked
the original central ray in all 856 moving poses. Try an under-neck, chassis-fixed window with the camera
case centered at (366, 0, −95) mm. Check both lenses, impact guard, cabling, skin and viewing height first.

## Speed gained without bigger drives

[The experiment](expression.py) compares each animated motion with the same 19-axis model holding the seven
expressive axes at neutral commands with gravity offsets. The base build and training settings stay intact.
The 0.168 m/s gait uses a 0.90 s cycle, 74% commanded stance, 27 mm foot lift, 33 mm sway and an 8 mm
footprint offset. Its forward request is 0.150 m/s. The measured result includes tracking error and slip.
It covers about 151 mm per cycle versus 129 mm in the 1.40 s amble. With expression held neutral its mean
was 0.168006 m/s. With gestures enabled it was 0.167985 m/s. The leg motor demand and slip can still change.

* Advancing the leg and accompanying body rhythm by 60 ms relative to the start ramp removed a 5 ms loss
  of contact in calibration case 203. The six development cases include nominal and five patterns of ±0.5°
  leg offsets. Ten further patterns (301–310) were held out during timing selection. **All 16 quick walks**
  completed six steady cycles with the intended order, no airborne interval and no saturation through stop.
  They reached 0.162–0.171 m/s with at least 98.35% three-foot support in cruise. Peak X4 and X6 speeds
  in the nominal trial were 51.1 and 41.7 rpm, below the project's 83 and 107.8 rpm screens.
* The original arc showed one extra right-front loading per cycle. Reducing requested yaw from 0.15 to
  0.12 rad/s and speed from 0.070 to 0.055 m/s while adding 6 mm sway restored the sequence nominally.
  With offset pattern 204 the new turn still showed extra load events. The amble also missed the exact
  sequence with pattern 27 and softer contact. Instrument real foot loads before tuning further.
* At 0.259 m/s the nominal brisk walk reached a leg software torque limit and lost contact for 9 ms during
  transition. Peak sole force was 412 N compared with 226 N on the new quick walk. The stress case combining
  16.5 kg, high reflected inertia, grip, offsets and delay reached **146% of the gearbox load estimate** on
  the quick walk and 151% on the amble. All trials stayed upright, including the overload cases.
  Halving the integration step raised the nominal quick-walk gearbox estimate from 58% to 73% of the
  assumed peak. Confirm inertia and contact compliance with the [drive bench tests](DRIVES.md).

## Spend the shell mass near its pivots

The jaw and two eyelids now have experimental hinges. They use 28 g and 1.5 g each, taken from the existing
hollow skull mass. The motors were already in the ledger. The simulation includes the existing neck spring
and estimated joint damping and inertia. No new actuator purchases are assumed. The proposed
[low battery tray and split shelves](LAYOUT.md) stay in place.

| Additional finish mass moved out of the trunk allowance | Tail pitch RMS, quick walk | Share of 0.28 N·m estimate | Neck pitch RMS |
|---|---:|---:|---:|
| Baseline | 0.153 N·m | 55% | 0.097 N·m |
| 50 g on face, 25 g at 200 mm aft of pivot | 0.203 N·m | 73% | 0.166 N·m |
| 100 g on face, 75 g at 200 mm | 0.302 N·m | **108%** | 0.235 N·m |
| Same 100 g and 75 g, tail mass moved to 60 mm | 0.199 N·m | **71%** | 0.235 N·m |

All rows keep total mass at 15.50 kg. Face mass acts 150 mm forward of the head pivot, tail mass 45 mm
below its pivot. These are sensitivity probes. Prefer a hollow flexible tip, put dense fittings near the
tail bearing and keep the speaker and power hardware on the torso. Weigh the finished moving shell and measure
its balance point before selecting a larger servo. Check jaw stops, cable loops, pinch gaps and servo temperatures
on a separate supported head and tail rig.

| Actuator | Supply | Stall torque | No-load rpm | Provisional sustained torque | Largest baseline RMS across the four scenes |
|---|---:|---:|---:|---:|---:|
| [XC430-W240](https://emanual.robotis.com/docs/en/dxl/x/xc430-w240/) • neck and jaw | 11.1 V | 1.70 N·m | 65 | 0.340 N·m | 0.097 N·m |
| [XL430-W250](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/) • tail | 11.1 V | 1.40 N·m | 57 | 0.280 N·m | 0.153 N·m |
| [XL330-M288](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/) • lids | 5 V | 0.52 N·m | 103 | 0.104 N·m | 0.00162 N·m |

ROBOTIS US gives a 20% stall heuristic for the [XC430](https://robotis.us/products/dynamixel-xc430-w240-t),
[XL430](https://robotis.us/products/dynamixel-xl430-w250-t) and [XL330](https://robotis.us/products/dynamixel-xl330-m288-t).
We apply it to the manual values at the simulated voltages. The new models cap torque at 70% of stall.
Servo RMS includes the entire trial. For motoring, the largest simultaneous sum of fractions of stall torque
and no-load speed was 0.630 across the four nominal scenes, during a blink. Braking uses the larger individual
fraction. These are approximate screens. Driver response, supply sag, continuous ratings and thermal margins
still need measurement.

## Reproduce the study

The [112 paired runs](results/expression.csv) cover seven scripts × eight conditions × two expression states.
The [30 follow-up runs](results/expression_sensitivity.csv) cover additional calibration patterns, a 0.5 ms step,
softer contact and three trim arrangements. The [servo results](results/servos.csv) and
[follow-up measurements](results/servos_sensitivity.csv) give per-axis extrema and loads.

Run from the build directory using the [review dependencies](README.md), Pillow, DejaVu Sans, EGL and ffmpeg.
The renderer reads the two reference assets bundled with the standalone archive or loads them via Git at
`40eb88fe`. The motion tests have no dependency on the visual assets.

```bash
python validation60/expression.py --out /tmp/triceratops-expression --jobs 3
python validation60/expression.py --out /tmp/triceratops-expression --jobs 3 --sensitivity
python validation60/visibility.py
python validation60/expressive_replay.py /tmp/Triceratops-expressive.mp4
python -m pytest validation60/test_expression.py
```
