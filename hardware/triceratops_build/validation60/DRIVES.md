# Triceratops 60 cm drive and power checks

11 December 2026 • Hardware model `trike60_C_closed_capsule_fore128.xml` • Design review only

**Keep the ten X4s and two X6s as the first configuration to test. Hold the fleet order.**
The main uncertainties are mounted continuous torque, reflected inertia, the X6 version, and shock loads
through the unbraked gearsets and output bearings. These are relevant even when the scripted gait stays upright.
Review the [motion trials](trials.py) alongside the [build's parts list](../design/PARTS_60CM.md).

## Limits for the joint measurements

| Joint pair | Motor | Peak used by the controller, N·m | RMS screen, N·m | Speed screen, rpm |
|---|---|---:|---:|---:|
| Front and rear roll and pitch | X4-36-L | 21.0 | 7.50 | 83 |
| Rear knee | X4-36-L | 18.9 | 6.75 | 83 |
| Front elbow | X6-60 | 37.8 | 10.80 provisional | 107.8 |

These are the project's limits from [drives.json](../sim/data/drives.json). Its peak factor is 0.70.
The 1:1 flexion linkages use an assumed 0.90 torque efficiency, with unchanged speed. RMS screens
approximate winding heating. They omit speed-dependent losses, local air temperature and mounting.
An actuator at its software limit has no control reserve even when the motor has a higher catalog peak.
Any measured overspeed in a trial invalidates the corresponding hardware claim.

**Manufacturer checks.** I opened the following sources on 11 December. The archive links download ZIPs.

* [X4 RMD-X4-P36-36-E-L](https://www.myactuator.com/_files/archives/cab28a_8106ede9e38f497b8c12545bab3f95d5.zip?dn=RMD-X4-P36-36-E-L%20261019.zip).
  Parameter sheet note 2 explicitly limits the 24 V drive to **83 rpm above 24 V**. Specification V1.0,
  pp. 9–11 defines 30 N·m peak at 10 rpm and reports 90-minute equilibrium at 8.5, 8, 8.5 and 7.5 N·m
  for 0, 10, 30 and 83 rpm, respectively. Final motor temperatures were 94–98 °C from 26–27 °C.
  At 10.5 N·m the motor reached 100 °C in 5–13 minutes. The 24 V curve shows 21.23 N·m at 71 rpm,
  18.47 at 79 and 15.87 at 83. I found no equivalent 42–49.2 V curve. A separate speed check and
  torque clamp cannot guarantee simultaneous torque and speed availability.
* [X6 RMD-X6-P20-60-E](https://www.myactuator.com/_files/archives/cab28a_4231acdf891b41f3a56bb690f4c1d312.zip?dn=RMD-X6-P20-60%20260920.zip),
  p. 22 gives 0.82 kg, 60 N·m peak, 20 N·m rated at 153 rpm and 176 rpm unloaded at 48 V.
  The project uses 0.70 × 176 × 42/48 = 107.8 rpm. Its stall table only covers 5–15 s.
  The [US listing](https://myactuator.us/products/rmd-x-series/rmd-x6-p20-60) says 0.78 kg and
  50 N·m peak. Get the complete SKU and drawing in writing. The model borrows 12 N·m at rest from
  the [X6-50-L](https://www.myactuator.com/_files/archives/cab28a_395a011ea54e461ea4697ffc610bb76a.zip?dn=RMD-X6-P20-50-E-L%20%20260924.zip).
  That sibling has **45 N·m peak**, 50 stall, and 90-minute values of 12/13/12/9 N·m at
  0/10/30/153 rpm. Substituting it would reduce the front joint peak screen to 28.35 N·m.
  Re-run with its own mass, mounting, inertia and limits before considering that change.
* **Inertia.** The X4 sheet and [2026 catalog, p. 3](https://www.myactuator.com/_files/archives/cab28a_0316582549cf4af7942242e05309227c.zip?dn=%28X-V4.1%29%20Protocol%20and%20manual%20of%20V4-261103.zip)
  agree at 0.82 kg·cm². The [US X4 page](https://myactuator.us/products/rmd-x-series/rmd-x4-p36-36-e-l)
  gives 0.082. If rotor-side, multiplying by 36² gives 0.1063 or 0.0106 kg·m² at the output,
  versus 0.00324 in the XML. The X6 sheet's 0.66 kg·cm² would give 0.0254 kg·m² at 19.612:1.
  The sheets leave the reference shaft unclear. A sensitivity multiplier of 12 on the X4 represents
  an intermediate scenario. The manufacturer's backdrive figures are 0.2 and 1.6 N·m respectively,
  which also makes uniform simulated dry friction an approximation.
* **Geometry.** Importing each STEP above with CadQuery 2.7 and measuring the assembly bounding box
  gives 55 × 55 × 61 and 80 × 67.5 × 80 mm. Allow ±0.1 mm on diameter and ±0.5 on length, then provide
  cable, tool and strain-relief space. With a 28 mm crank at 43°, the 42 N·m X6 drive limit gives
  42/(0.028 sin 43°) = **2.20 kN**, above its listed 2.0 kN radial load. The X4 at 21 N·m gives
  1.10 kN against 1.3 kN. Neither sheet gives an overhung moment rating. Use an independently supported
  shaft with the crank between bearings, dual-sided hip support and mechanical stops. Check fatigue,
  deflection and impacts with the real [linkage](../design/PACKAGING_PUSHROD_60CM.md).

## Power and component placement

* A matched series pair of [Gens ace GEA336S60E5GT](https://www.buddyrc.com/products/gens-ace-3300mah-22-2v-60c-6s1p-lipo-battery-pack-ec5-plug-1)
  packs provides 44.4 V nominal × **3.3 Ah** = 146.5 Wh. The reseller lists 506 ±20 g and 138 × 42 × 43 mm
  each. At an assumed 75% usable, 110 Wh supports 55 minutes at 120 W or 44 at 150 W. These are
  examples pending measured total input including controls and cooling. Measure minimum cell voltage
  under load at the end of discharge. The advertised 60C figure cannot qualify wiring or connectors.
* For each simulation sample the estimated positive power at the gearbox outputs is
  Σ max(0, τ × ω / η) over 12 joints, using joint torque in N·m and speed in rad/s. Average that
  sum over the steady interval. This counts simultaneous positive work without credit for braking.
  For a cold copper-loss estimate use Σ 3R(τᵣₘₛ / (η Kt))² with η as above, line resistance divided by
  two for the Y windings and RMS phase-current constants. X4 uses 0.20 Ω and 1.8 N·m/A, X6 0.205 Ω and
  2.1 N·m/A. Both are estimates. Gear friction, iron and switching losses, winding temperature,
  possible sharing of recovered energy on the bus and non-leg loads prevent direct conversion of
  their sum to runtime. All 12 drives simultaneously holding their controller limits would dissipate roughly
  **1.31 kW** in cold copper alone, equivalent to 31 A at 42 V before other losses. This stress case
  excludes motion and heating. Size DC-rated trunk and branch protection to the weakest cable and
  connector, prospective fault current, inrush and measured pulses. Do not assume a 100 A main fuse
  protects the proposed harness.
* The ideal-diode supply isolates the packs from regeneration. Both drives specify **55 V maximum**.
  The [earlier review, §5](https://github.com/kuds/mesozoic-labs/blob/40eb88fe869a47b7d39301950f62a261711564f3/docs/reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md)
  estimates a 4 J, 550 W event. With only 13 mF starting at 49.2 V, √(49.2² + 2×4/0.013) =
  **55.10 V** before tolerances. Keep precharge and active dissipation on the drive side, including
  during disconnect. At the proposed 52.5 V clamp, 550 W would require about 10.5 A. Verify
  response time, repeated pulse energy, local inductive overshoot and overvoltage shutdown on a rig.
* Keep the packs secured low, protected from puncture, with a thermal barrier, separate airflow from
  hot electronics, pack-face sensors and an accessible removal path. The earlier review's 34–53 W
  trunk estimate needs about **6–9.3 CFM delivered** for a 10 °C air rise at 1.2 kg/m³ and
  1005 J/(kg·K). Check flow through the actual vents, local hot spots and fan failure.
  Conduct drive heat to aluminium mounts and test with covers installed.
* [Orion Jr 2 specifications, p. 2](https://www.orionbms.com/downloads/documents/orionjr2_specifications.pdf)
  confirm 1–16 cells, 60 V max, 181.4 × 101.9 × 38.1 mm and **210 g bare**, plus separate harness
  and Hall sensor. Outputs sink at most 175 mA. Use a suitable interface to independent shutoff
  hardware. The [wiring manual, pp. 4, 25–29](https://www.orionbms.com/manuals/pdf/jr2_wiring_manual.pdf)
  requires disconnecting voltage taps before battery wiring changes. Keep the pair together in
  service, prohibit live swaps and confirm the tap group boundary before designing a removable series
  link. Opening a disconnect within a group can drive current through the BMS.
* The [Pilz 751105](https://www.pilz.com/eshop/p/751105) alone measures 120 × 100 × 22.5 mm and
  weighs 235 g. The original shared 121 × 100 × 45 mm block leaves zero transverse allowance.
  Require independent fit checks for terminals, contactor, watchdog, radio and their cable bends.

## Secondary actuators and bench release

The [XC430 neck and beak](https://emanual.robotis.com/docs/en/dxl/x/xc430-w240/) and
[XL430 tail](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/) are TTL models. Prefer an
11.1 V regulated servo rail with transient control since 12 V is the XL430 upper limit.
At 11.1 V, stall torques are 1.7 and 1.4 N·m, and five simultaneous stalled servos would draw
6.5 A. Separate the [XL330 eyelids](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/)
on 5 V, allowing for 2 × 1.47 A stalled. Recheck the XML's 12 V assumptions.
A static MuJoCo check of the original XML with level chassis, zero velocity and the specified neck
spring gives at most **0.151 N·m neck pitch and 0.213 N·m tail pitch**. The repacked model's
shorter tail reduces that static pitch maximum to **0.155 N·m**. For each assembly I swept 21
equally spaced angles per axis over pitch × yaw and took max |qfrc_bias − qfrc_passive| after
`mj_forward`. The [expressive motion follow-up](EXPRESSION.md) applies the more conservative ROBOTIS
estimate of 20% of stall at the intended rail voltages. It models a moving jaw, eyelids, neck and tail,
and tests sensitivity to added shell mass. The linkages, bearings and hard stops still require bench checks.

1. On a guarded current-limited dynamometer identify one of each drive, calibrate torque and encoder
   zeros, and measure friction, backlash, latency and inertia with known loads in both directions.
   Verify gain scaling at low energy. In the [V4.4 CAN manual](https://www.myactuator.com/_files/archives/cab28a_0316582549cf4af7942242e05309227c.zip?dn=%28X-V4.1%29%20Protocol%20and%20manual%20of%20V4-261103.zip)
   §4.1 gives conflicting Kp maxima 500 and 1000. Kd is 5 there and 50 in the revision log.
2. Replay the worst accepted torque-speed traces, including starts and stops, from 42 to 49.2 V.
   For continuous duty run to thermal equilibrium on the intended mounts and covers at maximum
   expected ambient. Require no clipping, excursions above the speed limits or thermal derating.
   Target RMS at most 80% of **measured** continuous torque with all temperatures below approved limits.
3. Re-run the simulations with measured parameters, then use an instrumented supported leg and
   overhead catch for whole-body tests. Verify battery cutoff, lost-command stop, power loss,
   regenerative braking, failure of a contactor and deliberate restart. An unpowered joint cannot
   be relied on to hold the robot up. Keep running disabled pending separate landing and fatigue tests.
