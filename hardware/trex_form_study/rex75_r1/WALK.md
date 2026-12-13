# Paired 75 cm walking tests

The selected R1 gait settings are in `profile*.csv`. Run `python run_profile.py repeat_r1` after the setup below to reproduce them in a new directory. The default paired runs below use the archived commands for comparison.

These tests ask whether changing the mass distribution and mechanical envelopes preserves walking under the archived controller. Simulated success here is evidence for further prototyping. It cannot establish physical strength, temperature, production readiness or a probability of walking on hardware.

## What changed

The 15.340 kg revision gained about 485 g over the 14.855 kg original. Both designs stayed upright in six of the eight matching unadjusted trials. Four original and two revised trials met all Stage 1 movement criteria. No unadjusted trial satisfied both Stage 1 and the additional contact-timed clearance check. The `walk.csv` table separates those measures.

- At nominal actuator inertia, the revised slow walk missed duty cycle and clearance. Raising the swing target by 10 mm brought both fits into range at 4 ms on seed 3042. The measured contact-timed clearances rose from 12.4–13.0 to 22.1–22.2 mm. Peak knee load rose from 9.2–9.6 to 11.2–11.3 N·m. Tail clipping remained, with 98–108 ms total over each 18.4 s trial. The robot drifted 11–12 cm sideways over the 10 s walking window.
- On seed 3043, both adjusted fits met the movement criteria and the extra toe test at 0 and 4 ms. Both fell about five seconds into the 8 ms trials. This points to controller sensitivity even when five-second drive loads are below the planning allowance.
- Raising X4 inertia changes the trade-off. Both slower adjusted trials stayed upright at 4 ms but exceeded knee load and ground-force limits. Peak ground force reached 1.85 and 3.35 times body weight. Worst five-second knee RMS increased from 114–115% of plan without the trim to 129–134% with it.
- The revised brisk walk with nominal inertia met Stage 1 in both trials, but contact-timed clearance was only 17.1–18.6 mm. The tail clipped for 438–570 ms in each 20.6 s episode. With high X4 inertia, both revised brisk trials fell within 11.4 s.

The archived ankle transmission is an ideal sum and difference of pitch and roll. Hardware envelopes do not make contact with one another in these simulations. The controller still uses the ideal linkage and the archived usable ranges. Offline sweeps of physical geometry are separate. A viable next control iteration would identify actuator inertia and response delay, then regenerate feedforward and swing targets for the measured plant before increasing speed.

## Reproduce

The R1 checkout supplies the model and telemetry. The T. rex controller and sizing records live in the archived study at `082555fa9922b3d5883be4af30dfded72e8d4fdb`. Start in `hardware/trex_form_study/rex75_r1` using Python 3.12 in an isolated environment. The following commands create a separate read-only study checkout beside the current repository. If an archived checkout already exists, set STUDY to its `hardware/trex_form_study` directory instead.

```bash
repo=$(git rev-parse --show-toplevel)
archive="$repo/../mesozoic-trex-archive"
git fetch origin claude/mesozoic-trex-stage2-refine-4jffre
git worktree add --detach "$archive" 082555fa9922b3d5883be4af30dfded72e8d4fdb
export STUDY="$archive/hardware/trex_form_study"
python -m pip install numpy==2.3.5 scipy==1.17.0 mujoco==3.10.0 gymnasium==1.4.0
python unpack.py
python references.py
python walk.py --out repeat.csv
```

The reference generator builds two periodic gaits and three transitions in a temporary folder. It verifies all five SHA-256 digests against the archived records before installing them under `input/75-M-H-10`. Set REGEN to select another input root for both generation and replay. The saved results used telemetry at `bcfd524420c0364d42f10666eed327e9bd48c48c`. The current branch defaults to its own telemetry. To reproduce the recorded dependency exactly, point MAIN at a separate checkout of that commit. One nominal-inertia replay of each selected gait at the branch base `23ee36107506c311354a0060d30d70225b7e89ec` matched the original episode and all 28 component rows for fit 42 and seed 3042.

`python walk.py --out repeat.csv` replays the paired tests. It writes the episode table, `repeat_loads.csv` (14 actuator and 14 hinge rows per episode) and `repeat_inputs.json` (SHA-256 manifest). Differences in CPU, math libraries or package versions can change trajectories. The default output name is `walk.csv` and a repeated run will replace it. All simulations run headlessly with up to two single-threaded workers. Use `--jobs 1` for sequential runs.

The runner checks the archived XML against its sizing record, the source ledger and gains against hashes, and each array against its reference or transition record. It compares joint, body and actuator order, joint axes, actuator assignments and home configuration before processing the modified XML. The local XML has a separate hash. Only the in-memory model source and identity change for that build. Both plants retain the study's actuation, ankle differential, IMU location, nominal ranges, reference timing and floor. Each uses its own compiled masses and inertias. The archived model and gains stay untouched.

## Test conditions

- Pair rows by gait, scenario, delay, control fit, initial seed and optional lift. The defaults use fits 42 and 43 of the R2 estimated-state tracker, one initial seed (3042), the archived hard floor, 4 ms of added command delay and both straight walks. The fixed delay is additional to the actuator model's own lag. The two fits share the same initial seed. These few runs cannot estimate reliability.
- The nominal gait accelerates from stance and stops. The brisk gait accelerates from stance through the slower walk to the target and ends in motion. The comparison uses the original Stage 1 motions. The selected profiles adjust these in memory. They omit the later expressive gait, turns, shoves, carpet, full training panels and procurement criteria.
- `N` applies the archived Stage 2 nominal servo assumptions including friction, gear play, voltage drop and lag. `X4high` substitutes 0.106 kg·m² of reflected inertia for 0.00324 on all ten X4-36 motors. Damping follows the archived gain rule. This represents the high interpretation of an uncertain motor specification. It changes all ten drives together.
- Other options include `--delays 0 4 6 8 10`, `--seeds 3042 3043`, `--models refined`, `--gaits nominal`, `--fits 43`, and `--settings base N X4mid X4high G5`. The Cartesian product runs. `base` is the original simple actuator model. `X4mid` uses 0.039 kg·m² and `G5` tests the proposed leg gain caps. See `designlab/stage2/servo.py` for other named settings.
- `--poses /path/to/poses` also saves one compressed NPZ per run with the initial configuration and all subsequent generalized positions (`qpos`), the 0.002 s interval (`dt`) and XML hash. The delivered torques `torque_nm[k]` and actuator speeds `speed_rad_s[k]` apply to `qpos[k]`, with columns named in `actuator`. Each file includes one final configuration without a corresponding subsequent interval. Recording ends at the detector’s fall threshold. Reconstruct poses with the same XML.

## Reading the tables

`fell` uses the archived termination test. `stage1_failed_terms` lists unmet Stage 1 criteria for each episode. A blank means all of those criteria passed for that one trial. A fall yields only `survived` as its failed term. `mean_forward_m_s` and `lateral_drift_m` include transients. `walk_speed_m_s`, `walk_drift_m`, duty and foot metrics use the judged 10 s window before the nominal stop or at the end of brisk walking. Incomplete trials have blank walking metrics. The reference runs 5% faster than the required minimum speed. Each foot should be loaded for 55–65% of that window. The nominal peak ground force limit is 1.6 times body weight.

`toe_clearance_mm` uses the Stage 1 minimum over the middle half of planned swing. `toe_own_swing_mm` starts the timing from each foot's detected lift-off using the Stage 2 reading over the same window. A clearance of at least 4% of hip height (20.07 mm) is required here. The second reading is diagnostic only and may reveal loss of clearance even if Stage 1 succeeds.

The load table comes from the previous audit's `Capture` and `audit` routines, included in `walk_capture.py`. It samples every 2 ms, checks clipped demand against delivered torque, uses signed speed-dependent bounds, and compares delivered RMS to each drive's unverified sustained allowance. `knee_5s`, `leg_5s` and `all_5s` give the highest ratio across complete overlapping five-second windows and across the indicated drives. A value above 1 exceeds the planning allowance. The one-second ratios work the same way. Full-episode and peak-speed ratios have separate columns. Nominal knee allowance is 5.985 N·m. Clipping measures time when demand and delivered torque differ. Near-limit exposure counts at least 99% of the active directional cap. Stop strikes count simulated hinge-limit reactions. Radial and bending peaks are ideal hinge estimates. There are no bearing, impact or fatigue allowables here.

## Swing-foot adjustment

`swing.py` tests an extra vertical command during both walks. During each swing it raises the foot target, blending from zero to full height over the first 30% of swing and back to zero over the last 30% with a quintic smoothstep. At each reference frame the six leg joints are adjusted with the foot Jacobian to request vertical travel with zero change to foot attitude and horizontal position, to first order. The tracker receives the adjusted positions and finite-difference changes to velocity and acceleration. The lift calculation keeps the balance targets, feedforward torques, clock, contacts and gains unchanged. The tail option separately scales yaw position, velocity, acceleration and feedforward torque about home on every segment. This tests a controller adjustment, without regenerating the gait or proving that the revised linkage follows it.

The 10 mm option was selected from 3, 6, 10 and 14 mm exploratory trims on an earlier mass layout. It was the smallest of those four to clear the contact-timed threshold and duty-cycle screen with both controller fits on that layout. The tuned check in `swing.csv` uses the same seed and fits on the final model, with both nominal and high X4 inertia. The follow-up check uses a second initial seed (3043), held out from selecting that trim, with 0, 4 and 8 ms of added delay. Keep the controller and trim fixed when comparing those rows. A stronger test needs additional seeds, other floors, a measured drive model and checks of full foot travel. The two commands below reproduce both adjusted tables.

```bash
python walk.py --models refined --gaits nominal --settings N X4high --lift-mm 10 --out swing.csv
python walk.py --models refined --gaits nominal --settings N --seeds 3043 --delays 0 4 8 --lift-mm 10 --out holdout.csv
```

## Additional comparisons

The G5 setting caps leg position gains at 500 N·m/rad and damping at 5 N·m·s/rad. At 4 ms both trials stayed up but exceeded the duty and floor-force criteria. Both fell at 8 ms. The 0.80 and 0.70 tail settings were intermediate comparisons. The final 0.65 setting uses the same yaw scale for both profiles. The brisk trim applies through the whole start and transition sequence. Use one profile per replay.

```bash
python walk.py --models refined --gaits nominal --settings G5 --delays 4 8 --seeds 3043 --lift-mm 10 --out gain_cap.csv
python walk.py --models refined --gaits nominal --settings N --lift-mm 10 --tail-scale 0.80 --out tail.csv
python walk.py --models refined --gaits brisk --settings N --lift-mm 6 --tail-scale 0.70 --out brisk.csv
```

The command-line runner saves a separate `_loads.csv` and `_inputs.json` next to each episode CSV. The optional `tail_scale` column is absent for the original scale of 1.0. The files `ankle_archived.json`, `ankle_results.json`, `ankle_loads.csv` and `checks.json` are diagnostics for the initial paired and lift-only tests. Their inputs can be saved with `--poses` on the three walk, swing and holdout commands. Use original and revised pose files separately. The corresponding selected-profile diagnostics have the `profile_` prefix.
