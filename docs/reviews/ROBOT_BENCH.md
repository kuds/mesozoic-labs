# Robot electrical and thermal evidence

Use the **reference** fields to compare simulated loads today. Use the
**calibrated** fields only after checking a measured bench bundle for the
installed hardware. Neither path changes actions, rewards, gates or the
physics model. This repository supplies no installed-hardware calibration.

## Published evidence and approximations

### Triceratops drives

The [parts list](../hardware/PARTS_AND_COSTS.md) identifies ten
[MyActuator X4-P36-36-E-L](https://www.myactuator.com/x4-36-l-details)
and two [X6-P20-60-E](https://www.myactuator.com/x6-60details) units.
The vendor [download page](https://www.myactuator.com/downloads-xseries)
provides unusually useful load tests.

| Source and conditions | Measurements | Interpretation |
| --- | --- | --- |
| [X4 V4.1 archive](https://www.myactuator.com/_files/archives/cab28a_8106ede9e38f497b8c12545bab3f95d5.zip?dn=RMD-X4-P36-36-E-L%20261019.zip), bilingual specification v1.0, pp. 9–10 | At 83 rpm and 10.01 N·m the dynamometer recorded 23.79 V and 5.698 A input, 135.55 W in and 87.04 W out. | About 48.5 W total loss at this point. The 10.5 N·m rating uses reversing 90° swings with 5 s holds. |
| X4, p. 11, stationary | At 8.5 N·m over 90 min the motor rose from 27 to 98 °C and the board from 27 to 90 °C. At 10.5 and 21 N·m the motor reached 100 °C in 551 and 44 s, respectively. | At 21 N·m the board reached just 56 °C. Sensor location matters. These times apply to the recorded starts and loads. |
| X4, p. 11, 83 rpm | At 7.5 N·m the motor rose from 26 to 96 °C in 90 min. At 10.5 and 15 N·m it reached 100 °C in 326 and 58 s. | Speed and test fixture matter even at equal torque. |
| X4, p. 12, three repetitions per current | Mean torque at +5, +10, +15 and +20 A **peak** was 6.57, 12.90, 20.20 and 26.09 N·m. At −15 A it was −20.03 N·m. | Keep peak and RMS conventions distinct. |
| [X6 V4 archive](https://www.myactuator.com/_files/archives/cab28a_4231acdf891b41f3a56bb690f4c1d312.zip?dn=RMD-X6-P20-60%20260920.zip), X6-60 Motor Parameter 260903, p. 22 | At stall the 30, 40, 50 and 60 N·m points used 12.7, 17.7, 22.6 and 28.3 A RMS. Reported rises were 17, 29, 37 and 24 °C over 15, 10, 8 and 5 s. | Each point has a different duration. These are short tests. |

The motor temperature column does not identify a case or winding probe.
The tables lack cooling histories, the robot's installed heat paths and
synchronized braking measurements. In particular, **100 °C is an observed
endpoint**. The software never uses it as a temperature limit.

An independent [arm calibration](https://github.com/li21rich/humanoid_embedded_control/blob/12ef3a0b63e814a9e22629a736b3701c62df26be/src/wisco_ethercat_ros2_hw/config/calib/arm01/2026-12-01_v26.yaml#L38-L45)
fitted effective output constants of 2.140 and 2.223 N·m/A RMS for the
X6-60, and 1.782 and 1.830 for two related X4-36 drives. These were
[slow sweeps fitted jointly with gravity parameters](https://github.com/li21rich/humanoid_embedded_control/blob/12ef3a0b63e814a9e22629a736b3701c62df26be/src/wisco_ethercat_ros2_hw/arm_stack/calib/gravity.py#L1-L33).
The X4 is an earlier variant. The [loaded arm runs](https://github.com/li21rich/humanoid_embedded_control/blob/12ef3a0b63e814a9e22629a736b3701c62df26be/records/arm01/torque_summaries_20261130.txt#L109-L119)
report drive-derived torque peaks, with no independent heat trace.

For the revision 2 Triceratops reference screen, use the published module
constants 1.8 and 2.1 N·m/A and line resistances 0.40 and 0.41 Ω for
X4 and X6 respectively. X4 explicitly specifies RMS. For X6 we infer
RMS from 20 N·m at 9.5 A. The simple X6 estimate at 30 N·m is 14.29 A,
about 12.5% above the stall measurement. This discrepancy is one example,
not an error bound.

- At each substep, estimate phase RMS magnitude as the absolute delivered
  joint torque divided by the external transmission factor and module
  torque constant. Use the same symmetric factor as the RMS load screen,
  0.9 on flexion and 1 elsewhere. Do not apply the internal gearbox twice.
- Report the quadratic mean over time as `reference_phase_rms_a`. Assuming
  balanced Y windings and a fixed line-to-line resistance, mean copper
  dissipation is `1.5 × R_line × reference_phase_rms_a²`. Report
  `reference_copper_mean_w` and its time integral `reference_copper_energy_j`.
  The estimate neglects changing resistance, idle current, friction,
  electronics, rotor dynamics and speed-dependent losses. It cannot
  establish total loss, battery current or temperature.
- Both product sheets restrict speed to rated speed above rated voltage.
  With the report's 48 V scenario, count `reference_above_rated_speed_ms`
  above 83 rpm in either direction on the 24 V X4, even during braking or
  at zero torque. This is independent of the older motoring curve.
  The 48 V X6 has no such flag at 48 V. A fully charged 12S supply could
  exceed 48 V, in which case the X6's 153 rpm restriction also matters.
  Supply voltage is an assumption here.

### Battery sensitivity

Two [Gens ace G-Tech 6S 3300 mAh 60C packs](https://genstattu.com/gens-ace-g-tech-3300mah-6s-60c-22-2v-lipo-battery-pack-with-ec5-plug/)
in series give nominal 44.4 V and 146.5 Wh. Two useful comparisons follow.

- [Gerd Giese's 60C discharge tests](https://www.elektromodellflug.de/gallery/gensace-2600-4000-60c.gif)
  measured 4.57 and 3.05 mΩ per cell on older Gens ace 2.6 and 4.0 Ah packs.
  Assuming resistance varies inversely with capacity, scaling to 3.3 Ah
  and averaging gives about 44 mΩ across 12 cells, excluding wiring.
- [Konuk's 6S 3.3 Ah pulse study](https://digitalcommons.odu.edu/mae_etds/310/),
  figures 4.9–4.13, used a different PULSE 45C pack. At 80% charge the
  plots suggest roughly 4.0 V open circuit and 3.5 mΩ immediate resistance
  per cell, or about 48 V and 42 mΩ for 12 cells. The slower voltage drop
  develops over seconds. At a hypothetical 20 A, the immediate drop in
  these two comparisons is roughly 0.84–0.88 V.

These are sensitivity examples. Neither measures the chosen pack's
regeneration response. No pack coefficients are enabled from these tests.
The [Triceratops design review](TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md)
describes ideal diodes blocking reverse power. Use `discharge_only` for
that path. A negative net drive load after simultaneous demand is a
potential bus energy surplus. Do not credit the battery with this energy.
The static model cannot predict where the surplus goes.

### Compsognathus servos

Feetech specifies [ST-3215-C018](https://www.feetechrc.com/525603.html)
and [ST-3250-C001](https://www.feetechrc.com/562636.html) at 12 V.
The respective [3215](https://www.feetechrc.com/Data/feetechrc/upload/file/20260622/6391772519923113075854851.pdf)
and [3250](https://www.feetechrc.com/Data/feetechrc/upload/file/20260622/6391772424007467984928587.pdf)
specifications list no-load currents of 0.18 and 0.28 A, rated currents
of 0.90 and 1.40 A, and locked currents of 2.70 and 4.20 A. The simulated
11.5 V rail and the controller inside the servo complicate conversion to
winding current. The servo temperature register has no established
relationship to the winding limit.

[Kotov, HardwareX, Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13087586/#tbl4)
and [raw logs](https://doi.org/10.5281/zenodo.19261714) give useful
effective-play examples. Unloaded to loaded, STS3215 changed from 0.62°
to 1.30° and STS3250 from 0.13° to 0.33°. These include compliance.
[Additional arm traces](https://github.com/robomotic/ElRobotSysId/tree/92bd17027e070cbf8f51eadbe382fc879bc264fa/data/sysid_runs)
have current and voltage, but the [load signal is PWM duty](https://github.com/robomotic/ElRobotSysId/blob/92bd17027e070cbf8f51eadbe382fc879bc264fa/docs/SERVO_MODEL.md).
Neither dataset confirms both exact variants with measured joint torque
and a complete thermal cycle.

An independent [biped study using the same servo mix](https://github.com/tomwhipple/biped-robot/blob/8bd43e96e0b547c4f7717206bced96c7a56bda3b/docs/design-v6/2026-11-25-servo-thermal.md)
reports 40.4 hours of logging and approximate board temperature time
constants of 8 minutes for STS3215 and 14 minutes for STS3250. They
suggest why a 60 s replay can miss later heating. The mounting and
controller differ and ambient temperature was inferred. They cannot
establish either robot's winding response.

## Validate an installed configuration

Use a JSON object with schema `mesozoic.robot-bench/v1`. The
[generated test fixture](../../environments/shared/tests/robot_bench_fixture.py)
shows the full structure with synthetic signals. Keep it out of hardware
runs. Provide independently measured observations with documented units,
sensor positions, tolerances chosen before validation, and source identifiers.

Before fitting measurements, check the installed hardware against the
profile for the selected robot. Run the following for Triceratops.

```bash
python -m environments.shared.scripts.validate_robot_hardware \
  --species triceratops_horridus --embodiment robot
```

For a new or older measured bundle, review the actuator mappings, gear
ratios, power path, mounting and test conditions. Only if they match,
put the reported `hardware_digest` in the top level of the bench JSON.
A free-text `hardware_id` alone cannot bind a measurement to these
assumptions. If the setup differs, use the corresponding hardware profile
and measurements. The importer rejects a missing or mismatched digest.
Previous run archives remain readable without any edits.

| Fields | Contract |
| --- | --- |
| `evidence`, `load_frame`, `species`, `embodiment`, `physics_revision` | `bench`, `joint_output`, the model's species ID, `robot` and the supported integer revision. |
| `hardware_digest`, optional `hardware_revision` | Digest of the resolved hardware profile including the `sha256:` prefix. The revision, if supplied, must match the profile too. |
| `hardware_id`, `ambient_c`, `soc`, `excluded_loads` | Installed configuration ID, common ambient °C, starting charge fraction and nonempty list of loads outside the bus estimate such as compute and unmodeled neck or tail drives. |
| `groups` | List of records with distinct `id`, `component`, unique `actuators` from the rating profile, `mount`, `enclosure`, `source`, `tolerances`, optional `limits_c`, `fit` and `validation`. Separate different transmissions, installations and thermal paths. |
| Powered trials in each split | Unique `id`, `kind`, `dt_s`, `ambient_c` and N simultaneous samples each of `torque_nm`, `speed_rad_s`, `voltage_v`, `phase_a` (RMS magnitude), `bus_a` (signed, positive discharge) and `loss_w` over that installed drive and transmission. Include loaded stationary `hold`, positive-power `acceleration` and negative-power `braking`. |
| Optional temperature channels | For each measured `case_c` or `winding_c` channel include N+1 temperatures at interval boundaries, including the initial sample. Include heating from ambient at hold, repeated `motion` and `cooling` with zero `loss_w` in both splits. Cooling needs no electrical traces. Use a common interval per sensor. |
| Error and limit records | Positive absolute error tolerances keyed by `phase_a`, `bus_a`, `loss_w` and each provided temperature field. Supply sourced limits in `limits_c.case` and/or `limits_c.winding`. |
| Optional `battery` | `power_path`, `id`, `source`, `tolerance_v`, `fit`, `validation`. Each trial has `id`, `dt_s`, `ambient_c`, `soc`, aligned `bus_a` and `voltage_v`. For `discharge_only` include idle and discharge in each split. Use `bidirectional` only for a verified reversible path with discharge and regeneration pulses in both splits. Use the simulation physics interval and the same electrical boundary as the drives. |

Use a single rail and transmission per calibration group. When a component
specifies a mount, the group must use that exact mount label. The configured
rail voltage must lie inside the voltage range shared by the fit and
validation trials. The drive-only estimate uses that rail voltage. A shared
battery estimate requires one common drive rail and a `power_path`
matching the profile. Omit the battery when the common bus is unknown.
Drive measurements can still support independent estimates.

Use different runs for fitting and checking. The validator checks identifiers
and duplicated traces within each group. The operator remains responsible
for provenance, independence, sensor synchronization, adequate excitation
and matching the physical installation. The software cannot verify a label.

```bash
python -m environments.shared.scripts.validate_robot_calibration \
  --species triceratops_horridus --embodiment robot \
  --bench measurements/bench.json --out-dir scratch/calibration
```

Inspect `robot_calibration_report.json` for the hardware digest, fitted constants,
validation errors by trial kind and supported ranges. Pass the **raw** JSON to
replay with `--bench`, or set `MESOZOIC_ROBOT_BENCH` to its path before
training. The file is checked once per stage or replay. A failed check stops
the offline command. Training retains mechanical reports and records the
rejection. Stage snapshots in `robot_calibration.json` retain profiles keyed by
ID across resumes. Each ID hashes the calibration schema, hardware digest
and raw observations together. Saved coefficients and synthetic fixtures
cannot activate a calibration.

### Model boundaries

1. Fit phase current proportional to absolute output torque. Fit loss as a
   nonnegative combination of idle, squared torque, squared speed and
   separate positive and negative mechanical power magnitudes. Supply at
   least five independent load combinations. Reject excessive error on
   any held-out powered channel. Support uses the intersection of fit and
   validation ranges for signed torque, speed, power and voltage. These
   are separate ranges. Interior combinations can still be poorly sampled.
2. Sum signed electrical watts across **simultaneous** drives, including
   regeneration. Solve `V = Voc − R I`, `P = V I` on the high-voltage branch.
   Recheck all drives at this voltage. Missing drives or an unsupported
   battery, duration, current or voltage suppress the entire bus estimate.
   Independent drive estimates can remain at the midpoint of their own
   voltage range, labeled `voltage_basis=reference`. The static pack model
   omits polarization, aging and charge evolution. Net energy covers only
   the listed actuators. No runtime or state-of-charge forecast is implied.
3. Fit a separate first-order thermal response per measured channel to
   measured losses. Validate complete held-out traces using **predicted**
   losses. Keep the entire episode continuous. Start each worker, episode
   and replay trial from ambient independently. Average losses over complete
   sensor intervals and reject partial tails. Check duration, loss and
   temperature rise against the common envelope. Time to limit uses the
   observed duty and exact interval crossing. The separate constant-loss
   projection starts cold at the episode mean loss. Cooldown starts at the
   final temperature and assumes power off down to 1 °C above ambient.
   Leave unsupported projections blank. The reported uncertainty is the
   largest held-out absolute error, with no statistical coverage guarantee.
