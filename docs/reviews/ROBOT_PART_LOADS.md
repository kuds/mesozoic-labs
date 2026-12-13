# Reading simulated foreleg loads

The `ROBOT_PART_LOADS/v1` source in `eval_robot_parts.csv` covers both forelegs
of the Triceratops robot. Each estimated peak is a screening quantity. No
reviewed structural allowable or fatigue curve is available. The standard
report therefore leaves `allowable`, `allowable_source` and `margin` empty.
Compsognathus has no mapped load path in this version.

## Which foreleg

`fore128-r2/2ef9868a` identifies physics revision 2, the D25 128 mm upper
foreleg, [source build and port edits](../../environments/triceratops_horridus/data/robot_model_provenance.json)
and [compiled geometry inputs](../../environments/triceratops_horridus/robot/assets/triceratops_horridus_robot.xml#L189-L217).
The build's left and right forelegs map to `fl` and `fr`. Each has X4 roll
and pitch drives and an X6 elbow (`flexion`). The [bench plan at b7ab3263](https://github.com/kuds/mesozoic-labs/blob/b7ab32632bc9542ecabfa4f1e5d33f5b1e4b76e8/hardware/triceratops_build/bench/BENCH_PLAN_FORELEG.md)
uses the same three drive roles and a nominal 1:1 linkage. Its sizing example
uses a 12.69 kg build. [Revision 2](../../configs/plant_versions.toml#L1241-L1248)
ports a 15.50 kg build. The report recomputes loads from each episode.

## How to interpret each load

All channels use the same forward pass within a physics step. The nominal
rate is 1 kHz. The assumed linkage transfers the **delivered joint torque**.
Its geometry is fixed to the rendered bodies in the simulator, so pin reactions
and bracket deflection require an estimate.

* **Pushrod** (`ideal_1:1`). The two pin centers lie 28 mm from the crank
  centers and the rod is perpendicular to the crank at zero flexion. The
  code checks this geometry on the compiled model. With angle *q* from
  actuator length on the unit-gear hinge, the effective arm is
  `0.028 × cos(q)` m. The axial load equals delivered torque divided by
  that arm. No extra 0.90 factor is applied. A cosine at or below 0.0001
  suppresses the estimate. At the −47° stop the remaining transmission
  angle is 43°. The [build review, section 6](TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md#L420-L427)
  uses 42 N·m to illustrate about 2.2 kN there. Revision 2 caps nominal
  elbow torque at 37.8 N·m, which would give about 1.98 kN at the same pose.
  Neither figure sets a pushrod allowable.
* **X6 bearing** (`overhang_1.7x_scenario`). This sensitivity case multiplies
  rod load by the review's assumed 1.7 overhang factor. Actual bearing
  spacing, reaction distribution and ratings still need confirmation.
* **Offset motor mount** (`rod_only_77mm`). The rod plane is 46.75 mm
  outboard and the bracket midplane 30.25 mm inboard in the upper link
  frame, on each mirrored leg. Their separation times the axial load
  gives the rod contribution to bending about the motor axis's intersection
  with that midplane. This omits housing inertia, other load paths and
  local stress concentration.
* **X4 bearings and outputs** (`net_radial`, `net_bending`). The IMU's
  post-constraint pass supplies the net wrench on the child subtree in
  world axes. Shift its moment to the hinge anchor using
  `M_anchor = M_com + (root_com − anchor) × force`. Take the magnitudes
  perpendicular to the hinge axis for radial force and bending moment.
  Shaft torque and axial force are excluded. The reaction is for the
  whole hinge. Bearing-by-bearing load sharing is unknown.

## Peaks and cycle counts

`peak_load` is the largest absolute sample in the row's `unit`, in N or N·m.
`peak_time_s` starts at zero. Startup and settled peaks split at the control
step specified by the stage. Empty windows have no peak. An incompatible
revision, missing wrench pass or undefined linkage sample leaves the affected
episode channel unavailable.

`cycle_count` is an open-history rainflow count over a single episode.
The rod and its derived loads retain sign through reversals. The shoulder
channels count fluctuations of resultant magnitude and miss changes of
direction at constant magnitude. Equal consecutive values collapse and
residual ranges contribute half cycles. `range_counts_json` contains counts
in eight equal bins from zero to `max_cycle_range`, with the upper edge
included only for the last bin. A constant load gives zero cycles and an
empty list. Each row has its own bin width. Keep the widths when comparing
episodes. Estimating service life requires material, section geometry,
stress direction, load-life data and a validated duty cycle.

A caller supplying `PeakAllowable` to the reducer must provide one verified,
sourced, finite positive symmetric peak limit matching part, geometry revision,
frame, loading mode and unit. The signed reserve is `1 − peak_load / limit`.
A negative result reports an exceedance under those assumptions. A motor's
torque cap cannot provide an allowable bending moment.
