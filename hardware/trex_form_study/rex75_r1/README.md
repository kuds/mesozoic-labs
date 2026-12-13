# Mesozoic Labs · 75 cm T. rex · R1

**Recommendation — detail and test one supported leg before committing to a complete robot.** The revised geometry clears the original hip and knee conflicts. Its slow and brisk profiles pass the short, nominal-inertia simulation checks. A different plausible interpretation of the X4 data changes that verdict. Resolve the motor measurements first.

Start with [the two-page brief](Rex75-brief.pdf). From this directory, run `python unpack.py` with Python 3.12, then open `viewer.html` in a browser or `rex75.step` in a CAD viewer. This also extracts the MuJoCo model `rex75.xml` and the two archived inputs. The [compressed snapshots](snapshots/) preserve the original file bytes and need no external downloads. The STEP contains stock and installed-component envelopes at the archived home pose. Leave machining and purchasing on hold. No hardware or physical walking result is claimed.

## Revision relative to 75-M-H-10

The target is the 750 mm crown-height Hybrid with the original posture, link lengths, 6S power arrangement, 10 X4-36 leg motors, two X6-60 hip-pitch motors and the existing neck and tail drives. The choice to keep those motors isolates packaging, inertia and control effects. Both legs change together.

| Assembly | R1 change | Tradeoff or unfinished detail |
|---|---|---|
| Pelvis and hip | Inward roll outputs use 5 mm flanges, integral webs through 30 × 72 mm windows, roll case supports and outboard pitch brackets. Add a yaw anchor and pitch spacer. Move the battery and cassette 4 mm aft. | Verify actual drive faces, bolt circles, 1 mm pitch spacer, out-of-plane web loading, access to the central gap and cassette removal. |
| Knee | Translate each 360 g X4 by 61.65 mm onto the knee axis. Replace the drawn pushrod with a direct 1:1 output and an opposite idler. Brace the femur and separate the tibia rails. | The idler stock is only 3.25 mm across. Design its bearing pocket, pivot and retention. Verify motor output bending and impact loads. |
| Hock and ankle | Add cross ties and mounting ears, recess the metatarsus ends by 4 mm at the ankle and provide 8 mm extra land at the hock. Route rods outside the rails at ±56 mm using 55 mm cranks. Add foot horns and bases. | A fixed yoke must bridge the remaining gap at the universal joint. Detail pin hardware, shaft support, rod ends and full fastener access. |
| Gait | Raise commanded swing by 10 mm for slow walking and 6 mm for brisk. Scale tail yaw commands and feedforward torque to 65% for both. | These profiles use different transitions. No switch between them was tested on a running robot. |
| Exterior | Retain the archived meshes for comparison and retain their mass. | The old leg covers cross the new plates. Redraw fairings around the routed rods before an enclosed build. |

The revised mass estimate is **15.340 kg**, up 0.485 kg or 3.3%. The archived rigid-body model’s home center of mass falls from 435.9 to 427.6 mm above the floor. With other coordinates held fixed, the left hip pitch diagonal of the home mass matrix rises from 0.2078 to 0.2334 kg·m². That is a 12.3% increase. The left knee value rises from 0.0553 to 0.0596 kg·m². These figures refer to the original model convention before the walking harness installs the differential.

The build script updates rigid-body centers of mass and full inertial tensors using the parallel axis theorem. It uses gross 6061-T6 stock at 2,700 kg/m³, the archived rod linear density, a retained 65 g allowance for undrawn pelvis fittings after adding supports, and the original 6% integration reserve convention. Replacing older empirical plate mass rules with modeled stock can hide extra mounting mass. The estimate excludes any additional bearing carriers and redesigned covers beyond these allowances. See [revision.json](revision.json) and [leg_stock.csv](leg_stock.csv). Stock rows are envelope sizes in millimeters. They exclude bores, machining, fasteners and some retained parts.

## What the tests support

The comparison uses MuJoCo 3.10, the archived Stage 2 servo model, and the newer motor and hinge telemetry. Each selected 4 ms case uses R2 controller fits 42 and 43 and seeds 3042 and 3043. Results are from the 10 s judged walking window of 18.386 s slow and 20.596 s brisk episodes. Load statistics use the full recorded interval. The added delay is on top of the servo lag and update model. The 4 ms samples include development runs. They do not estimate reliability.

| 4 ms added delay, nominal inertia | Slow | Brisk |
|---|---:|---:|
| Stage 1 and contact-timed toe checks passed | 4/4 | 4/4 |
| Walking speed | 0.255–0.256 m/s | 0.367–0.369 m/s |
| Contact-timed toe clearance, 20.07 mm required | 21.4–23.1 mm | 22.4–23.6 mm |
| Lateral drift magnitude over 10 s | 104–131 mm | 32–79 mm |
| Largest five-second leg RMS / planning value | 78.6% | 92.7% |
| Largest one-second leg RMS / planning value | 81.1% | 99.1% |
| Peak knee torque | 11.33 N·m | 11.37 N·m |
| Tail clipping per episode | 0 ms | 0–2 ms |
| Peak floor reaction / body weight | 1.41–1.45 | 1.45–1.69 |

Right hip pitch is the most heavily loaded leg motor over five seconds in both profiles. No leg actuator clipped in these eight trials. The brisk neck drive clipped for up to 20 ms. No hinge stops were struck. The archived screen applies its 1.6-body-weight ground-force limit only at nominal speed. Two brisk trials exceeded that value.

**What the command changes bought.** The archived slow model passed Stage 1 at nominal inertia, but contact-timed toe clearance was only 14.2–14.6 mm. R1 with unchanged commands measured 12.4–13.0 mm and failed the duty and toe criteria. The original brisk tail clipped for 336–414 ms and untrimmed R1 clipped for 438–570 ms. Raising the feet and reducing tail swing restored clearance and nearly eliminated clipping, with higher peak knee demand. These direct before/after baselines use seed 3042 only.

**Where it failed.** The nominal reflected X4 inertia is 0.00324 kg·m². At the higher 0.106 kg·m² interpretation on all ten X4s, all four selected slow trials stayed upright but exceeded the knee's 5.985 N·m sustained planning allowance by 28–36% over five seconds. The knee reached its 21 N·m peak cap. All four brisk trials fell after 10.59–10.95 s. A separate nominal-inertia slow test on seed 3044 passed both fits at 0 and 6 ms of added delay and fell in both at 8 ms. The test grid cannot establish a safe latency threshold. See [slow](profile.csv), [brisk](profile_brisk.csv) and [delay](profile_delay.csv) records.

## Mechanism and clearance

- **Static CAD.** The [STEP report](cad.json) checks the 102 reimported solids across 5,151 pairs at home. No intersection exceeded 0.5 mm³. The largest rounding residual was 0.0143 mm³ or less. The STEP covers both legs, ankle horns and bases, roll motors and pelvis structure. It omits most feet, torso equipment and shells.
- **Motion.** The hip check sampled 3,445 configurations, including separate yaw sweeps. The knee check sampled 441 positions over ±1.1 rad. The smallest non-mating separation was 2.0 mm in each screen. A separate 50 Hz check of 7,800 frames from the eight nominal-inertia 4 ms profile runs found at least 3.25 mm at the knee, 1.85 mm in the ankle group, 6.0 mm between legs and only 0.88 mm at a rod/crank pin. Minimum height of added foot hardware and rods was 15.66 mm. Two high-inertia brisk falls brought envelopes below the floor. These parts have no active floor contact in the simulation. [The checks](profile_checks.json) describe the pairs and exclusions. Sampling cannot certify continuous clearance or adequate tolerance.
- **Rigid rods.** If the archived capsule endpoints represent pins, between 1,918 and 2,482 of 9,194 samples per leg in the two original nominal-inertia slow replays could not close both rods. R1 uses pin-to-pin lengths of 233.09 and 177.83 mm. The rigid links closed in all 155,944 leg samples from the eight selected nominal 4 ms runs. The proposed ±0.50 rad pitch and ±0.25 rad roll design box closed at all 20,301 grid points. The full ±0.8/±0.4 rad archive sweep still fails at 207 of 13,041 points. The narrower limits are proposals only. The walking simulation keeps the archived ranges.
- **Model fidelity.** The walking plant uses ideal ankle lengths in angular coordinates, pitch plus or minus roll. R1 models crank and rod masses at their neutral locations on the shank. The viewer and STEP show this neutral linkage stock at the home body pose. The separate pins and bearings are not modeled. The separate [kinematics calculation](profile_ankle.json) solves moving pins, crank angles and the nonlinear Jacobian. The maximum crank-angle discrepancy against the ideal map was 1.59° or less across the eight nominal runs. A coupled dynamic model still needs to include the actual transmissions, backlash, friction and moving-link inertia.
- **First structural screen.** [The load calculation](profile_ankle_loads.csv) converts the simulated joint torque to shaft torque using the instantaneous inverse-transpose Jacobian. It assumes the same joint loads and no losses. Across those eight runs the largest corrected ankle torque was 12.34 N·m and the largest absolute axial force was 225.2 N. A straight, solid, pin-ended 6 mm aluminum rod with E = 69 GPa has an ideal Euler buckling load of about 797 N at 233 mm and 1,370 N at 178 mm. Threads, eccentricity, impact, fatigue and attachment flexibility reduce practical capacity. The 3 × 12 mm crank reaches roughly 171 MPa gross in-plane bending before a bore or stress concentration. Test a wider root. Increasing local depth from 12 to 18 mm would reduce that simple estimate to 76 MPa under the same load. That alternate root has not been fitted or simulated.

## Next hardware decisions

1. Confirm whether the vendor inertia refers to the rotor or gearbox output. Measure output torque, acceleration, current, friction and command delay on one X4 at the operating voltage. Check the X6 hip’s continuous duty and case temperature. Refit the model to the measured data.
2. Detail the yoke, knee idler, crank root, rod ends and hip fittings against vendor drawings. Verify the rod/crank clearance at worst tolerance. Check the slotted pelvis and bearing loads before powering a restrained leg.
3. Use a low-energy, supported single-leg fixture with mechanical travel limits and an emergency stop. Compare measured crank angles and torque to the slow profile. Check thermal soak, repeated load reversals and ground clearance. Update the dynamic linkage and controller before any free-standing test.
4. Rerun the study’s full purchase criteria, including latency, both hard floors, disturbances and turns. Brisk straight-line success alone does not clear the buying decision.

## Files and reproduction

The R1 study lives in `hardware/trex_form_study/rex75_r1` on its own hardware branch. It changes no registered training environment. Scripts use Python 3.12. The read-only viewer and CAD snapshots need only the standard library for extraction. The full simulation depends on the archived source revision described in [WALK.md](WALK.md).

### Local checks

From the study directory in a clean checkout, use an isolated Python environment.

```bash
python unpack.py
python -m pip install numpy==2.3.5 scipy==1.17.0 mujoco==3.10.0
python verify.py -v
```

The checks cover model identity, mass and knee alignment, the 56 trial records and their 1,568 component rows, ankle travel, and separation and axial loads in two short examples. The example files contain seconds 10–11 of controller fit 42, seed 3042, with nominal inertia and 4 ms added delay at 500 Hz. One second is too short for five-second RMS, so the example load output leaves those fields blank. Full runs regenerate the complete traces. The original study remains untouched.

### Rebuild and inspect

The following commands rebuild the model and viewer and run standalone diagnostics. The CAD export needs CadQuery 2.7.0. Its output can contain a new STEP timestamp, so regenerating it also updates `cad.json`. The extraction script refuses to overwrite differing local files.

```bash
python build.py
python viewer.py
python ankle.py examples/*.npz --output example_ankle.json
python loads.py examples/*.npz --output example_loads.csv
python checks.py examples/*.npz --output example_checks.json
python -m pip install cadquery==2.7.0
python cad.py
```

After following [the walking setup](WALK.md#reproduce), run `python run_profile.py repeat_r1` to repeat the 22 selected-profile and sensitivity trials. A new output folder keeps the checked-in files intact. The full set of 56 trials also includes 34 paired and tuning cases. Each episode has 14 actuator and 14 joint records in the matching loads CSV.
