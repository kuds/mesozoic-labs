# Triceratops 60 cm packaging review

11 December 2026 · [Build model](../sim/generated/trike60_C_closed_capsule_fore128.xml) at `24e79822`

**Keep the 60 cm frill height, 1.20 m neutral length and leg geometry.** The original layout has major interferences.
Both revised layouts clear the twelve leg motor housings in the sampled poses. **Neither is ready for fabrication.**
The housing checks leave the joints, bearings, structure, guards, cooling and terminal access to prove in CAD and on the bench.

## What changed and what fits

| MuJoCo geometry, before any mass allowance | Original | Repacked, 10 X4 and 2 X6 | Repacked with four more X6s at the rear |
|---|---:|---:|---:|
| Model mass, kg | 12.751 | 13.453 | 15.293 |
| Center of mass forward of mid-wheelbase, mm | 24.26 | 20.87 | −9.39 |
| Center of mass above floor, mm | 285.95 | 286.44 | 286.35 |
| Front share from static moment balance | 54.7% | 54.0% | 48.2% |
| Motor housings penetrated at neutral, out of 12 | 10 | 0 | 0 |
| Smallest drive-to-drive gap within a leg, sampled, mm | 6.00 | 14.00 | 3.50 |
| Smallest pack-to-drive gap at neutral, mm | 8.45 | 44.72 | 30.74 |
| Smallest pack-to-drive gap, sampled, mm | 8.45 | 36.20 | 30.64 |
| Pack-to-pack gap, nominal, mm | 1.00 | 10.00 | 10.00 |

Neutral means zero joint angles. The static estimate assumes ground reactions at x = ±260 mm, giving front share
0.5 + x<sub>COM</sub>/520 in mm. It cannot resolve diagonal imbalance. Verify four individual scale readings with the
actual shell and packs installed. The [motion trials](trials.py) can add mass at the chassis, which changes these
values. A heavier hind drive set shifts the center of mass aft by 30 mm here. Sliding the packs forward 30 mm
would recover only 2 mm at 15.3 kg and would interfere with the new electronics.

### Mechanical layout

The original pelvic crossmember enters the rear roll motors by 41.1 mm and the hind struts enter the knee motors
by 38.7 mm. The simulation disabled contacts or used proxy shapes for many of these parts. A successful gait
alone cannot establish buildability.

* [repack](layout.py) moves the roll housings 72 mm toward their respective ends along their axes. It moves the
  pitch housings 46 mm inboard at neutral, shortens the rails, and puts both crossmembers at x = ±211 mm.
  Four 46 g longitudinal supports and four 42 g end plates carry the roll drive envelopes. The rear struts shift
  46 mm outboard, clear of the knee motors by 4.3 mm. Two 25 g hubs span the offset. The four axles now reach
  through their output crank envelopes. These mounting masses are estimates. Redesigned existing parts retain
  their previous masses.
* The ToF modules and ray origins move down 45 mm, the rear rib edges rise above the inboard cranks, and the
  camera rib moves forward. Check field of view, flexing wires and impact protection. The tail pivot moves
  135 mm aft to clear the roll supports. Its moving horizontal length falls from 388 to 253 mm, keeping the tip at
  x = −648 mm. At ±24° yaw with zero pitch its lateral tip travel from center falls from 158 to 103 mm.
  Neutral simulated tail pitch gravity load drops from 0.210 to 0.150 N·m. **The yaw case still needs a bridge
  between the rear supports, both tail axes need bearings and couplings, and the moving shell needs a cavity for
  the pitch servo.** The neck and jaw also need real mounts, travel stops and a harness.
* **A straight motor swap fails.** Enlarging only the two rear pitch and two knee cylinders from Ø55 × 61 to
  Ø80 × 67.5 mm at fixed centers produces 4.44 mm pelvic crossmember and 3.25 mm yoke and hub interference at
  each rear pitch station. Also enlarging the front pitch drives cuts 8.77 mm into the front rib and 3.25 mm
  into the yoke. The fit probes keep the old masses.
* [upgrade_hind](layout.py) instead uses six X6s total, retaining the two fore elbows. It moves each rear pitch
  cylinder 3.25 mm further inboard, uses box yokes, moves the rear roll motors another 2 mm aft and rear struts
  another 3 mm out, changes the rear supports and lifts the seams again. The pelvic crossmember moves to
  x = −197 mm and its envelope radius falls from 13.6 to 12 mm. The changed support sections need a strength
  and stiffness review. The four 0.82 kg drives add 1.84 kg with unchanged mounting mass assumptions.
  Visual and collision cylinders retain their original station identifiers. Use the matching drive settings in
  [trials.py](trials.py) for dynamics.

**Open load paths.** The simulation joins the parts rigidly or by ideal hinges. End-plate joints, hubs, crank
bores, standoffs and other intended connections overlap in these simplified shapes. The rear knee drive still
needs a mounting interface across the strut gap. The front pitch output needs an adapter. Design forked hip
supports and straddle-mounted cranks with independent bearings. Check the frame in torsion and size stops for
loss of power. The 3 mm crank-to-housing gaps leave little space for tolerance, fasteners, real rod ends and
deflection. Include guards and a load-bearing belly skid. See the [load and power review](DRIVES.md).

### Battery and electronics

Positions below are chassis coordinates in mm, positive forward, left and up. The chassis datum is 320 mm above
the floor at neutral. The complete list is in [layout.py](layout.py).

| Component | Center (x, y, z) | Packaging consequence |
|---|---|---|
| Two 6S packs, series pair | −133, ±26, −59 | On the lower rear shelf, 3.5 mm above the tray for pads. Nominal 14 mm below the NVMe tray. |
| Jetson and NVMe | −130, 0, 0 and −130, 0, −20.5 | Shelf above packs. Add heat separation, airflow and vibration mounts. |
| Orion Jr 2 | 40, 0, 37 | Added 181.36 × 101.85 × 38.1 mm box, 210 g bare. Only 5.95 mm to modeled USB cable. |
| Hall sensor and tap harness | −47.25, 0, −27 | Added 90 g and 24 × 36 × 20 mm local allowance. Actual cable routing unresolved. |
| Power board and converters | 142, 0, −65 and 142, 0, −27 | Forward shelf. Keep hot clamps and high-current returns clear of packs and signal wiring. |
| Safety equipment placeholder | 30, 0, −58 | Separate layout needed for the real components below. |
| Teensy carriers and IMU | 35, 0, −4 and −36, 0, −5 | 21.5 mm from controller to safety box. IMU moves with its simulated site, clear of the blower. Recalibrate sensor offsets. |

The [pack listing](https://www.buddyrc.com/products/gens-ace-3300mah-22-2v-60c-6s1p-lipo-battery-pack-ec5-plug-1)
gives 138 ±5 × 42 ±2 × 43 ±2 mm. At maximum size, fixed centers leave 8 mm between packs, 2.5 mm above the tray
and only 2.25 mm to the Hall allowance. They extend 2.5 mm beyond the rear edge of the tray. Extend the protected
cradle in CAD, include restraint, insulation and a clear removal path, and check usable space with actual leads,
padding and swelling allowances. Do not count these distances as thermal qualification.

The [Pilz 751105](https://www.pilz.com/eshop/p/751105) alone is 120 × 100 × 22.5 mm. The shared
121 × 100 × 45 mm placeholder lacks transverse margin even before the contactor, radio and watchdog. A separate
probe replaced that placeholder with a 140 × 110 × 30 mm relay space centered at (20, 0, −63) and found 6 mm
minimum neutral clearance to the tray. **The other devices and their terminal access remain unplaced.** Verify
the relay mounting orientation, terminal access, cable bend radii, [Orion dimensions](https://www.orionbms.com/downloads/documents/orionjr2_specifications.pdf)
and heat paths with the complete BOM.

## Reproduce

From this directory with Python, MuJoCo 3.10.0, NumPy, SciPy and pytest installed, run

```sh
python layout_check.py --steps 9
python -m pytest -q test_layout.py
```

[layout_check.py](layout_check.py) uses [the build's checker](../sim/check_packaging60.py) for box gaps and
MuJoCo signed distances. It tests both revised layouts on a 9 × 9 × 9 grid per leg across roll, pitch and flexion,
including a moving pushrod probe. It sweeps head and tail separately against the chassis. The report lists joint
interfaces for the new parts so their assumed connections can be reviewed. No drive housing penetration deeper
than 0.1 mm appeared in either revised grid. The sampled minima may miss intermediate poses. Limb-cover capsules,
floor proxies, fasteners, connectors and manufacturing variation are outside the housing result. There is no
simultaneous sweep of different legs, head or tail. The [known foot conflicts at combined joint extremes](../design/PACKAGING_PUSHROD_60CM.md)
remain possible because the leg axes and travel ranges are unchanged.
