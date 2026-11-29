# Pre-registration: one run on the robot's own sensors (D46)

27 Nov 2026. **Simulation only, except where marked desk:** L3's winding temperatures (a thermal model run on
simulated torques), the foot cells' price and lead time (a parts-list estimate) and the odds table are desk
estimates. Nothing is measured: nothing is built. Written before the run, and before any own-sensors policy exists:
nothing from it informed what follows. The measures, the lines, the readings and the follow-ups are fixed here;
anything changed after a result will be labelled "changed after a result", with its first wording kept.

**This is not a judged verdict.** No owner-chosen rule decides anything here. The run is one seed, and two seeds (or
two controllers) are needed before anything is called a result. What follows fixes in advance how the one seed will
be read: as no sign of a cost, a sign of a cost, or inconclusive. Each reading names the next step to put to the
owner.

**Disclosure.** The lines below were set after the four fore128 runs had been measured (`REPORT_FORELEG_D22.md`). Each
of L1-L7 is that measure's worst fore128 seed plus a tolerance. L8's line is one sweep grid step inside the earliest
fore128 break (a break at 40 ms, so the line is a break at 30 ms or less), and F1 and F2 are run 3's rules
(`PREREG_RUN3.md:63-64`). They are this pre-registration's own lines; the owner set no rule for this run. For heat
and falls the tolerance is borrowed from D24: the owner set it for another comparison, the D22 leg lengths' four-seed
averages against each other, as run 3's seed scatter (`DECISION_LOG.md`, D24). Here it is applied to one new seed
against the worst of the four fore128 seeds. For L1 and L5-L7 the four seeds' own standard deviation is used.

## The question (D46)

The trained policies read 11 of their 68 inputs from signals the robot will not have (DECISION_LOG.md, D46):
- `foot_load_over_weight` (4): the core build has no foot load cells (`sim/build_model60.py:12`). Four cells with
  their per-leg links cost +$254, with a 21-23 week lead (parts-list estimate of 18 Nov 2026,
  `budget/size_budget_out.txt:108`, dated in D46, `DECISION_LOG.md` (D46); desk);
- `ankle_pitch_pos` (4): the passive ankles have no encoder (the parts list has an ankle hub and no sensor there,
  `design/PARTS_60CM.md`);
- `base_lin_vel_body_PRIVILEGED` (3): the simulator's true body velocity, which no sensor gives
  (`rl/trike_env.py:127`).

The owner chose to train without them first and to decide on foot sensors afterwards (D46, 27 Nov 2026). This run
asks whether the D22 128 mm policy walks as well without the three, on the measures the robot's flat-floor demo needs.

## What is trained

- **Code:** the reviewed commit that `runs/trike60-ownsensors_STEPS.md` names, run from the training notebook at that
  commit on Colab. The tools at that commit measure it.
- **Model:** `sim/generated/trike60_C_closed_capsule_fore128.xml` (12.751 kg), the adopted design (D25, D41).
- **Setup:** the four fore128 runs' settings, with the three inputs off. Those runs are `trike60-fore128-s0` to `-s3`,
  at commit f84a6919 (`runs/trike60-d22_STEPS.md`).
  - Preset: `configs/run3_terrain_ownsensors.json`, which is `configs/run3_terrain.json` plus
    `obs_foot_loads`, `obs_ankle_angles` and `obs_privileged_lin_vel` all false. Notebook ENV_PRESET
    `run3_terrain_ownsensors`; the notebook refuses it with any model but fore128.
  - 10,000,000 steps, 8 envs, and train.py's defaults: PPO with n_steps 1024, batch 2048, 5 epochs, learning rate
    3e-4 to 3e-5, gamma 0.99, GAE 0.95, clip 0.2, entropy 0, log std -1.6, ELU networks of 256 and 256.
  - Schedules: penalty scale 0.1 to 1 over 2 M steps; late costs from 1 M to 3 M; terrain from 1 M to 4 M.
  - Evaluations every 250,000 steps.
  - A test checks that train.py with the notebook's arguments and this preset reproduces the fore128-s0 run record's
    settings exactly, except the three inputs (`tests/test_obs_own_sensors.py`,
    `test_ownsensors_preset_is_the_d22_fore128_setup_with_three_inputs_off`). The record is
    `analysis/results/d22/run_record_fore128-s0.json`.
  - The only other config keys are those added since f84a6919, at their off defaults: the steering run's heat-peak
    cost and its whole-robot mass and payload draws.
- **The environment is otherwise the D22 runs' own.** On the test's D22 rollout (fore128 model, run 3's preset,
  randomisation, noise, terrain and a push), f84a6919's `trike_env.py` and aa150f89's match bit for bit in
  observations, rewards and endings. Their infos match too, except one key added since: `r_heat_peak`, which is
  always 0 here. This was compared step by step on 27 Nov 2026.
- **Seed:** SEED 0, run as `trike60-ownsensors-s0`. With fewer inputs, the network's first layer and so all its
  initial weights differ from fore128-s0's, and the episodes part after the first actions. So this is not a paired
  comparison with seed 0. It is read against all four fore128 seeds.
- **Stop rules (the D22 runs'):**
  - A stopped session resumes under the same RUN_ID.
  - A run that cannot resume is restarted once under a new RUN_ID with the same seed. The restart is reported and
    its first files are kept.
  - If the restart also fails, nothing is read.
  - The run is never extended or shortened.
- **What is read:** the final pair (10,002,432 steps, or after a resume the last pair train.py writes, between
  10,000,000 and 10,008,184 steps), never a checkpoint chosen among others.

### The observation: 57 floats

**Kept** (the robot's own sensors):
- 12 leg joint angles and 12 joint speeds (the drives' encoders);
- gravity in the body frame and the gyro (the IMU);
- the heading error from the gyro-integrated heading estimate, which drifts (no magnetometer, `rl/trike_env.py:120`);
- the filtered and raw previous actions;
- the commanded speed.

**Removed:** exactly the 11 channels above. Their noise is still drawn, so the random stream does not shift. A test
checks two things side by side, with the same seeds and actions. First, every other channel equals the full
observation's, bit for bit. Second, every reward term and info is identical.

**What else reads those channels.**
- Rewards and endings read the simulator's state, not the observation, so all are unchanged:
  - contact, air time and slip read `data.sensordata`;
  - speeds read the chassis displacement;
  - endings read tilt, height and body contact.
- The analysis tools read the simulator too: the gait report, the sweep, `foot_loads.py`, `demo_course.py` and
  `gait_metrics.py`.
- Telemetry reads the observation only through VecNormalize, whatever its width: the periodic checks normalise the
  whole vector (`rl/telemetry/checks.py:56-58`), and the training-health log summarises its variances as min, median
  and max (`rl/telemetry/health.py:151-153`). Nothing there breaks, and no file in `rl/`, `walk/` or `sim/` indexes
  observation channels by number. But this run's `obs_var` summary covers 57 channels, not 68, so it is not compared
  with the fore128 runs' logs.
- The model-based trot (`walk/walk60.py:224`) reads `foot_load_over_weight` from the observation, to gate its stance
  legs. It needs the default, and it is not part of this run.

**The critic.** train.py uses SB3's `PPO("MlpPolicy")`, with separate policy and value networks on the same
observation (`rl/train.py:736`, `:745`).
- The build has no asymmetric actor-critic (a critic with privileged inputs), and none is built for this run. So the
  critic loses the three inputs too.
- A real robot needs only the actor to go without them. This run is therefore harder to train than a deployed
  policy requires.
- A shortfall here may come from training, not from what the actor can sense. Follow-up (c) below is for that case.

## How it is measured

Measured with the tools at the run commit: in the tree if `rl/` has not changed since that commit, otherwise
through a `TRIKE_ENV_DIR` export of it, as for the D22 runs. The tools and settings are the D22 runs'
(`PREREG_FORELEG_D22.md`, "How it is measured"):
- **The gait report** (`analytics/gait_report.py`).
  - Target case: 0.25 m/s, randomised, 10 ms delay, 5 episodes on seeds 100000-100004, 20 s, deterministic, read
    from 2 s.
  - Also its 0.15 m/s and nominal cases.
- **The robustness sweep** (`robustness/sweep.py`).
  - Nominal model, observation noise on, 8 episodes per point on seeds 200000-200007.
  - The families: delay at 0.25 and 0.15 m/s; friction; mass and payload; force limit and kp; sideways pushes both
    ways; steps and ramps.
- **The demo course** (`demo_course.py --ckpt-dir`), default loop: 90 s walking at 0.25 m/s and 30 s standing, for one
  pack.
  - Run in a 35 C room (D48), with method A: drives fitted at the 25 C rating room, then run in the warmer room
    (`analysis/thermal_ambient.py`).
  - The run commit must contain `demo_course.py --room-c`. That option is being added in the D48 batch and is
    uncommitted at aa150f89. If the run commit lacks it, the 35 C figure is taken on the same checkpoint with the first
    commit that has it, and this is disclosed.
  - The 25 C figure is reported too.
- **`analysis/foot_loads.py`** (reported only).
- **The fore128 references:** the stored outputs of the four runs.
  - `analytics/results/fore128-s*/gait_report.json`;
  - `robustness/results/fore128-s*/sweep_fore128-s*.json.gz`;
  - `analysis/results/d22/judge_d22.json`;
  - for 35 C, method A in `analysis/results/heat35/thermal_ambient_2026-11-27.json` (desk; the D48 batch's output,
    uncommitted at aa150f89).
- If the sweep has the 16-19 ms delay points by then (step sheet, part 2), they are run on this policy too, and
  reported only.

## Measures and lines (fixed now)

"Clearly worse" means beyond the line. Each of L1-L7 is the worst of the four fore128 seeds plus a tolerance: for heat
and falls D24's, borrowed (see the disclosure above), otherwise the four seeds' sample standard deviation (SD). L8's
line is one sweep grid step inside the earliest fore128 break; F1 and F2 are run 3's rules. Fields are read from the
tools' JSON, not the rounded Markdown.

| # | Measure | Field | fore128 s0 / s1 / s2 / s3 | Line: clearly worse if | Basis |
|---|---|---|---|---|---|
| F1 | Flat walking (must pass) | gait report `cases.target_0.25.summary.speed.forward_speed_mps`, `falls` | 0.235 / 0.244 / 0.242 / 0.240 m/s; 0 falls of 5 each | speed under 0.225 m/s, or any fall | `PREREG_RUN3.md:63` (written for run 3: the same setup on the 188 mm leg) |
| F2 | Drive heat (must pass) | the largest `drives.per_joint[*].rms_over_continuous.mean`, target case (H_all) | 0.828 / 0.888 / 0.931 / 0.945 | any drive at or over 1.0 of its continuous rating | `PREREG_RUN3.md:64` |
| L1 | Speed at the 0.25 m/s command | as F1 | worst 0.2348, SD 0.0039 m/s | under 0.231 m/s | worst - SD |
| L2 | Worst-drive heat margin | H_all, as F2 | worst 0.945 | over 0.980 | D24's +0.035 (DECISION_LOG.md, D24), borrowed: written for the D22 four-seed averages (run 3's seed scatter), used here for one seed against the worst fore128 seed |
| L3 | Heat in a 35 C room (D48). Desk estimate on simulated torques | demo course, hottest winding peak, 8 min time constant, method A: a first-order thermal model of each drive, in open air with no shell, run on the policy's simulated torques | 76.3 / 74.4 / 93.3 / 98.3 C (desk) | over 104.3 C | D24's 0.035, borrowed as for L2, turned into degrees: in the same thermal model a steady load of 0.85 of rating settles at 87.1 C in a 35 C room and 1.00 at 113.0 C. That is 6.0 C per 0.035 near the rating (`results/heat35/thermal_ambient_2026-11-27.md:75`, desk). The fore128 values and this conversion are the D48 batch's heat35 tables, uncommitted and not yet checked at aa150f89 (see the note below the table) |
| L4 | Falls, N | D22's N: falls at run 3's judged sweep points (2 and 3 cm steps, 5 and 8 deg ramps, friction 0.3, pushes of -1.25, -1.0, +1.0 and +1.25 m/s; 8 episodes each) plus the gait report's target, 0.15 m/s and nominal cases (5 each) | 14 / 24 / 9 / 27 | over 34 | D24's +7, borrowed as for L2 (written for the D22 four-seed averages) |
| L5 | Pushes inside the training range, both ways | sweep falls at -0.75, -0.5, -0.4, -0.3, +0.3, +0.4, +0.5 and +0.75 m/s (free-body dv; 64 episodes) | 0 / 0 / 0 / 2 | over 3 of 64 | worst + SD (1.0) |
| L6 | Heading drift | gait report target case, \|`heading_change_deg_worst`\| | 9.2 / 10.0 / 11.2 / 18.1 deg | over 22.2 deg | worst + SD (4.06) |
| L7 | Sideways drift | gait report target case, \|`sideways_drift_m`\| (mean of the 5 episodes) | 0.419 / 0.305 / 0.483 / 0.483 m | over 0.567 m | worst + SD (0.084) |
| L8 | Delay robustness | the sweep's delay families at 0.25 and 0.15 m/s; its own break rule: a fall, or a speed more than 20 % below the nominal point's | 0.25 m/s: first break at 40 ms on s0 and s3, none to 60 ms on s1 and s2; 0.15 m/s: none to 60 ms on any | a break at 30 ms or less at either command | every fore128 seed walked to 30 ms without a break at both commands |

Sources for the fore128 values:
- F1, F2 and N: `REPORT_FORELEG_D22.md:135-139` and `analysis/results/d22/judge_d22.json`.
- L3: `results/heat35/thermal_ambient_2026-11-27.md:14` (desk). These tables, and `analysis/thermal_ambient.py` that
  writes them, are the D48 batch's output: uncommitted at aa150f89, with their own independent check pending. L3's
  four values and its conversion are rechecked against them once that batch is checked and committed. If they change
  before this run is measured, L3 takes the checked values and the change is disclosed here; a change after a result
  is labelled "changed after a result".
- L5 and L8: the stored sweeps, as tabulated in `REPORT_FORELEG_D22_APPENDIX.md:182-190` (0.25 m/s) and `:196-204` (0.15 m/s) for L8, and `:269-285` for L5; the break
  rows are the two delay rows of each run's "Where it breaks" table:
  `robustness/results/fore128-s0/summary_fore128-s0.md:23-24`, `fore128-s1/summary_fore128-s1.md:22-23`,
  `fore128-s2/summary_fore128-s2.md:22-23` and `fore128-s3/summary_fore128-s3.md:23-24`.
- L6 and L7: `REPORT_FORELEG_D22_APPENDIX.md:67-69` (unrounded in each `gait_report.json`).

Pushes in the sweep are sideways only: + is to the left, - to the right. Each side is also reported on its own, at
+1.0 and +1.25 m/s against -1.0 and -1.25 m/s. Fore128's falls of 16 on the left were 6 / 15 / 8 / 11, and on the
right 8 / 9 / 1 / 16.

## Readings (fixed now; not verdicts)

- **No sign of a cost:** F1 and F2 pass, and no line is crossed. The policy walks without the three inputs as well
  as the four seeds that had them, as far as one seed can show.
- **A sign of a cost:** F1 or F2 fails, or two or more lines are crossed.
- **Inconclusive:** F1 and F2 pass and exactly one line is crossed.

A run that does better than the four seeds on a measure is reported as such. Being better crosses no line.

### What each reading means for D46's later decision (foot load cells)

One run removes three inputs, and foot load cells would restore one of them. So no single reading of this run favours
buying the cells on its own. The follow-ups are fixed here so that their reading is fixed too. Each is a proposal to
the owner, at about 5 Colab hours per run.

- **No sign of a cost:** this run gives no case for the foot load cells.
  - Next: (a) a second seed of the same run (SEED 1), because two seeds are needed before it counts.
  - The cells may still be wanted for another reason this run does not test. The model-based trot, the build's
    second controller, gates its stance legs on the foot loads (`walk/walk60.py:224`).
- **A sign of a cost:** this favours the foot-cell question but does not decide it.
  - Next: (a), and (b) a run with the foot loads restored: `obs_foot_loads` on, the other two off, SEED 0,
    otherwise this run's settings.
  - **Foot load cells are favoured** when (b) passes F1 and F2 and crosses none of the lines that this run crossed.
  - If (b) still crosses them, the cost comes from the body velocity or the ankle angles, which the cells would not
    fix. Then the candidates are (c) an asymmetric critic (a train.py change, not built), a velocity estimator, or
    ankle encoders (unpriced).
- **Inconclusive:** (a) first. Then the same reading again, taking each measure's worse value of the two seeds,
  and the follow-ups above as that reading says.

**The cells' lead time** is 21-23 weeks (parts-list estimate of 18 Nov 2026, `budget/size_budget_out.txt:108`;
desk): about five months from an order to the cells' arrival. The one-foreleg bench's B9 tests the same cell earlier
(`bench/BENCH_PLAN_FORELEG.md:43`, `:67`). This is lead-time arithmetic, not a plan, and nothing is ordered.

## What one seed can and cannot conclude (desk estimate, before the run)

This is desk arithmetic on the four fore128 seeds' values in the table above. The method, in full, so that it can be
redone from this page:
- **Each measure's chance for one new seed** to land beyond its line (L1-L4, L6 and L7, F1's speed under 0.225 m/s
  and F2's 1.0) comes from a Student's t prediction with 3 degrees of freedom. It is centred on the four seeds' mean,
  with scale SD x sqrt(1 + 1/4). The unrounded seed values are those of the tools' JSON (speed 0.234773, 0.243824,
  0.241865, 0.239869 m/s; H_all 0.827586, 0.887707, 0.930910, 0.945385; 35 C 76.3082, 74.3768, 93.2673, 98.2779 C;
  heading 9.2428, 10.0301, 11.1547, 18.1073 deg; drift 0.4187, 0.3050, 0.4828, 0.4834 m), with L1's line at 0.2309
  m/s and L6's at 22.17 deg.
- L5 and L8, counts and a category, are given a rough 0.10 each.
- **F1/L1 and F2/L2 are the same measure at two lines.** F1's speed failure lies inside L1's line, and F2's inside
  L2's. So within "F1 and F2 pass", L1 and L2 are taken at their chances given that F1 and F2 pass:
  (P(L1) - P(F1)) / (1 - P(F1)), and the same for L2 with F2.
- The other measures are treated as independent of each other and of these. The reading's three chances then follow
  from the count of lines crossed, times the chance that F1 and F2 both pass; "a sign of a cost" also takes the
  chance that F1 or F2 fails.
- F1's falls are left out: no fore128 target episode fell, 0 of 20.
- For the "worse" rows, heat (H_all, F2 and L3) and falls (L4) are shifted up by that many of their own SDs; the
  other measures are not shifted.

The script was a scratch file and is not committed. Treating F1/L1 and F2/L2 as independent too, instead of nested,
would give 0.39 / 0.34 / 0.27 in the first row. On the assumptions above:

| Truth | No sign of a cost | Inconclusive | A sign of a cost |
|---|---|---|---|
| Removing the inputs changes nothing | 0.44 | 0.33 | 0.24 |
| Heat and falls truly one SD worse (about +0.053 of rating, +8 falls) | 0.22 | 0.31 | 0.48 |
| Two SD worse | 0.04 | 0.14 | 0.82 |

- So even with no real change, one seed gives "a sign of a cost" about a quarter of the time, mostly because the
  fore128 seeds' heat already sits close to 1.0. A run with no real change fails F2 about 9 % of the time.
- A sign of a cost leads to two cheap runs, not to a purchase. Missing a real cost would only show on hardware, with
  a 21-23 week lead behind it. So the design accepts false signs rather than missing a real cost.
- These figures are rough. Heat and the 35 C figure move together, as do falls and pushes. Four seeds give a poor
  estimate of a spread.
- "No sign of a cost" does not mean the inputs are worthless. It means one seed without them did not land outside
  four seeds with them.

## Reported, not part of the reading

- Everything else the three tools give, against the four fore128 seeds:
  - the 0.15 m/s and nominal cases;
  - foot slip, gait pattern and stride, time at the torque limit, power and runtime per pack;
  - run 3's T1-T5 values;
  - every sweep point (heat at 15 and 20 ms delay: fore128 0.87-1.02 and 1.07-1.20 of rating at 0.25 m/s,
    `REPORT_FORELEG_D22_APPENDIX.md:186-187`).
- The demo course at 25 C, its standing segment, and the time to 90 C and 100 C at 35 C.
- The 35 C figure is shown beside bench B3's line, "Winding ≤ 90 °C at 35 °C" (`bench/BENCH_PLAN_FORELEG.md:61`).
  B3 was written for a measured winding on the 75 cm T20 foreleg, over a 30-minute loop with the shell on: another
  case. Two of the four fore128 seeds are already over it (93.3 and 98.3 C), so it is not a line here.
- The training curves, `eval_during_training.jsonl` and `train_health.jsonl` (action noise at 3 M steps, as the
  steering rule reads it).

## Not covered

- **Fore-aft pushes.** They are neither trained (the preset pushes sideways) nor measured (`sweep.py` pushes
  sideways only).
- **Turning.** This is the straight task, as for the D22 runs.
- **Real sensor behaviour.** The IMU's latency and its bias under foot impacts, encoder quantisation, and the drive
  model's idealisations (no joint friction, ideal position servos) are not modelled. The noise is white Gaussian
  (`rl/README.md`, observation noise).
- **The model-based trot without foot loads.**
- **An asymmetric critic.**

## Expected cost

- **Training:** 4.5-5.1 hours on Colab (8 vCPUs, High-RAM). The four fore128 runs, s0 to s3, took 5.13, 4.51, 5.07
  and 4.85 h, at 542, 617, 548 and 573 env steps per second (`analysis/results/d22/run_record_fore128-s*.json`,
  `sessions[0]`, `wall_s` and `env_steps_per_s`; simulation runs on Colab). Installs and the final test add a few
  minutes. Fewer inputs change the simulation not at all, and the policy's own cost little.
- **Measuring here:** about 20-30 minutes. Each fore128 sweep took 710-903 s on 2 workers (`episodes_run` 565,
  `wall_s`, in each `sweep_fore128-s*.json.gz`), and the gait report and the demo course take a few minutes more.

## Addendum, 28 Nov 2026: three hardware readings (H1-H3), added before the run

**Written 28 Nov 2026, before the run and before any own-sensors policy exists, after the owner's decision to iterate
on the adopted 60 cm build (D59).** It follows the next no-spend step of `design/CANDIDATES_2026_11_28.md` (section 4):
the owner's next training runs on the adopted model are read with the candidate experiments' heat, speed and clash
checks. **No line above is changed.** F1, F2, L1-L8, the three readings (no sign of a cost, inconclusive, a sign of a
cost), the follow-ups and the odds table stand as written. H1-H3 are reported beside them, for the hardware question
(can the adopted build, on today's drives, run this policy?). They are readings, not verdicts on the run, and they do
not enter its reading.

**The addendum's own status.** It was drafted on 28 Nov 2026 in work-in-progress commits that were not reviewed
(391e9a75 and the snapshots after it), and it was changed in review on 29 Nov 2026, before the run. It is fixed from the reviewed commit
that follows them: from then on no line of it is edited, and any change is a new dated line at its end.

One line above points at the step sheet's part 2: the 16-19 ms delay points, under "How it is measured". That part
left the sheet on 28 Nov 2026. The lead runs the check separately on the local copies of the seven policies (F29), with
no owner step. The line itself stands: if the sweep has those points when this run is measured, they are run on this
policy too, and reported only.

**The tool.** `rl/analysis/hardware_readings.py` computes each reading exactly as E1, E2(a) and E3 computed it, through
the frozen `sim/candidate_checks.py` (it refuses to run if that file's sha256 is not `008aa308debdf1b6`). One reading
goes further than its experiment: H2 also reads the four hip roll drives, which E2(a) left out (prereg item 13: a
reduction does not change their speed), because `design/CANDIDATES_2026_11_28.md` section 4 asks for the speed check
on every drive; on the eight hip pitch and knee drives it gives E2(a)'s figures. The tool loads the policy only
through the sweep's loaders and records its own sha256, the zip's, the VecNormalize pickle's, the run record's and the
model's, the env file it ran and its sha256, the torch and stable-baselines3 versions, the seeds and the commit. It
reads the commit, the tree's state and these sha256 before anything runs and again at the end, and flags any
difference. It refuses a run record that names another model, or statistics whose width is not the record's env's (57
here). On the final pair (section "What is trained"), from a scratch working directory, with `<repo>` the checkout:

    python <repo>/hardware/triceratops_build/rl/analysis/hardware_readings.py \
      --zip <copy>/checkpoints/trike60_10002432_steps.zip \
      --vecnormalize <copy>/checkpoints/trike60_vecnormalize_10002432_steps.pkl \
      --run-record <copy>/run_record.json --label trike60-ownsensors-s0 --out <out>

`<copy>` is the folder the step sheet's section 5 copies the final pair and `run_record.json` into; after a resume the
step count is the last pair's. The tool should be in the run commit. If it is not, the readings are taken with the
first commit that holds it, and that is disclosed (as for `--room-c` above).

**The env H1-H3 are read on.** Whichever commit the tool comes from, H1-H3 are read on the run commit's env, as
"How it is measured" fixes for every measure: in the tree if `rl/` has not changed since the run commit, otherwise
with `TRIKE_ENV_DIR` naming a `git archive` export of the run commit's `rl/`. If the tool is not in the run commit, `rl/`
has changed, so the export is used. Only the env comes from the export: the measuring code (the tool, the frozen
`sim/candidate_checks.py`, `demo_course.py` and the thermal model) is the tool's commit's, as E1-E3 read the fore128
policies with the code of their own commit, and the models are the tree's `sim/generated` (as the D22 tools read
them). The tool honours `TRIKE_ENV_DIR` on either command line (`--zip` as above, or `--ckpt-dir`), records the file
each module was loaded from with its sha256, and refuses to run if another env was already loaded or any measuring
code came from outside the tool's tree; it is run in a fresh process.

It takes about 7-8 minutes of one process (433-442 s per policy in this session's container). On fore128-s0 and
fore128-s3 its figures equal E1's, E2(a)'s and E3's, 421 of 421 compared figures for each: 401 against the committed
results (`sim/results/candidates_2026-11-28/` E1, E2 and E3, and the committed demo course in
`rl/analysis/results/d22/demo/`), and 20 against E1's and E3's logs in the session's scratch folder (the hip rolls'
16 speed figures against E1's raw episode logs, E3's 710000 course's three segment torque lists, and one check that
every logged pose, speed histogram and torque split equals E1's raw logs bit for bit and each episode's record equals
E1's committed one). Scratch check, 28 Nov 2026; run again on fore128-s0 on 29 Nov 2026 with the tool as changed in
review, twice: sha256 `635b599f718a423a` (clean tree at 8db79996, 435 s), and after a second round of review sha256
`0726b33c438e5bf3` (8db79996 with that round's changes not yet committed, 426 s). Each gave the same 421 of 421, with
the state read at the start equal to the state at the end.

### The readings

Evidence labels as above: DESK (the thermal model, geometry and arithmetic) on SIMULATION (MuJoCo episodes).

- **H1, heat in a 35 C room (E3's per-policy heat rule; DESK on SIMULATED torques).** The demo course on two courses,
  seed0 700000 and 710000 (`demo_course.py`'s default loop, for one pack). C1 is the hottest winding over the demo
  (method A, 8 min time constant), against 90 C. C2 is the worst drive's loop RMS over its continuous rating (X4-36-L
  7.5 N m, X6-60 12 N m, drive side), against 0.80. E3's rule is met when both hold on both courses; a course with a
  fallen segment does not meet it. The worse of the two courses is given. The 700000 course is the one L3 reads; H1
  takes its C1 through `candidate_checks.policy_heat`, as E3 did, and L3 is still read from `demo_course.py` as
  written above.
- **H2, drive speed at today's drives (E2(a)'s speed check at r = 1.0, every leg drive; DESK on SIMULATION logs).**
  Each drive's 99th-percentile and peak speed against 83 rpm and 91.3 rpm (1.1 x 83). The 83 rpm line is applied to
  the X6-60 fore elbows too, stricter than their own 108 rpm, as in E2 (prereg item 6). The speeds come from 1 ms
  logs: walking at 0.25 m/s and standing, weighted 0.75 / 0.25 as the loop, the four episodes of a seed block pooled.
  Each of the two blocks is read (seeds 700000-700003 and 710000-710003). Walking at 0.15 m/s is reported beside.
- **H3, clash logging (E1; SIMULATION logs, DESK geometry).** The 16 leg joint angles every 10 ms over E1's 56
  episodes: walking at 0.25 and 0.15 m/s, standing, and sideways pushes of 0.5 and 1.0 m/s each way at the 0.25 m/s
  command, on both seed blocks. Reported: the least clearance of clash #9 (either side) and #10, capped at 50 mm as in
  E1; the share of poses under 0 mm and under 5 mm; and each of the 17 candidate stops' clip share and least clearance
  after it. The two coupled limits are reported too. E1's ACCEPTABLE (least >= 5 mm and at most 1 % clipped) is read
  on this one controller. One policy cannot make a clash REACHED: E1 needs two of five controllers. The
  containing-capsule lower bound beyond the cap is beside it (supporting, as E1 added it after a result).
- **Episodes that end "unstable_simulation"** (a non-finite state or MuJoCo's huge-acceleration warning) are handled
  as the experiments handled them: in H1 and H3 such an ending counts as a fall and is flagged, with the count given
  (E1, E3; a pose with a non-finite angle is dropped and counted); in H2 a seed block holding one is not read, and it
  says so (E2(a) took no speed from such a block).

### The fore128 values beside each reading

From the stored results in `sim/results/candidates_2026-11-28/` (E1, E2, E3). The hip rolls' speeds are not in
E2(a)'s files (it kept the reduced drives only). They were re-read on 28 Nov 2026 from E1's raw episode logs in the
session's scratch folder, with the tool's own function. The same figures (read again on 29 Nov 2026 with the tool as
changed in review, sha256 `0726b33c438e5bf3`, equal field for field), every drive's on both blocks, and the script are committed as `sim/results/candidates_2026-11-28/h2_every_drive/fore128_speeds_every_drive.json` and `.py` (DESK on
SIMULATION logs, supporting; the sha256 of each raw log read is recorded there). Each row's evidence label is given in
the row.

| Reading | fore128-s0 | fore128-s1 | fore128-s2 | fore128-s3 | Worst of the four |
|---|---|---|---|---|---|
| H1 C1, C, courses 700000 / 710000 (DESK) | 76.31 / 74.91 | 74.38 / 76.41 | 93.27 / 91.04 | 98.28 / 97.34 | 98.28 (s3, 700000) |
| H1 C2, courses 700000 / 710000 (DESK) | 0.7613 / 0.7500 | 0.7459 / 0.7620 | 0.8812 / 0.8671 | 0.9137 / 0.9085 | 0.9137 (s3, 700000) |
| H1 deciding drive (DESK) | left hind pitch | left fore pitch | left fore pitch | left hind pitch | - |
| H1 E3's rule on both courses (DESK) | met | met | not met | not met | 2 of 4 met |
| H1 loop walking speed, m/s, 700000 / 710000 (SIMULATION) | 0.2352 / 0.2342 | 0.2428 / 0.2431 | 0.2413 / 0.2429 | 0.2399 / 0.2405 | - |
| H2 fastest drive, p99 rpm, blocks A / B (DESK on SIMULATION logs) | 45.3 / 45.1 (left fore elbow) | 49.2 / 49.8 (left fore elbow) | 50.6 / 50.7 (left fore hip pitch) | 71.7 / 71.7 (left fore elbow) | 71.7 (s3) |
| H2 fastest drive, peak rpm, blocks A / B (DESK on SIMULATION logs) | 72.19 / 70.28 (left fore elbow) | 73.74 / 71.70 (left fore elbow) | 62.38 / 63.46 (left fore hip pitch) | 96.60 / 94.90 (left fore elbow, over 91.3) | 96.60 (s3, block A) |
| H2 hip rolls, largest p99 / peak, rpm (DESK on SIMULATION logs) | 8.3 / 11.14 | 9.6 / 14.53 | 11.5 / 13.09 | 11.1 / 20.28 | 11.5 / 20.28 |
| H2 every drive under both lines on both blocks (DESK on SIMULATION logs) | yes | yes | yes | no (left fore elbow, peak) | 3 of 4 |
| H3 least clearance #9 / #10, mm (capped at 50; SIMULATION logs, DESK geometry) | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 |
| H3 poses under 0 mm / under 5 mm, #9 and #10 (SIMULATION logs, DESK geometry) | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % |
| H3 lower bound beyond the cap, #9 / #10, mm (DESK geometry; supporting) | 160.69 / 103.04 | 174.48 / 89.01 | 179.17 / 89.42 | 177.09 / 80.74 | 160.69 / 80.74 |
| H3 clip share: hind inward roll stops -17 / -16 / -14 deg (#10); #9 coupled limit (SIMULATION logs, DESK geometry) | 0 % | 0 % | 0 % | 0 % | 0 % |
| H3 clip share: hind pitch >= -30 deg; flexion >= -30 deg (#9) (SIMULATION logs, DESK geometry) | 0 % | 0 % | 0 % | 0 % | 0 % |
| H3 clip share: fore pitch <= +20 deg (#9) (SIMULATION logs, DESK geometry) | 0.54 % | 7.49 % | 2.45 % | 1.48 % | 7.49 % (s1) |
| H3 clip share: flexion >= -20 deg (#9) (SIMULATION logs, DESK geometry) | 8.52 % | 5.40 % | 0.03 % | 8.04 % | 8.52 % (s0) |
| H3 falls in the 56 episodes (all at 1.0 m/s pushes; SIMULATION) | 0 | 5 | 0 | 9 | 9 (s3) |

The other stops' clip shares are in `E1/e1_stops.csv`; H1's per-drive figures in `E3/e3_per_drive.csv`.

### The heat loop's walking speed

The demo course this run is read on walks its 90 s segment at a 0.25 m/s command (E3's loop, `demo_course.py`'s
default), then stands for 30 s. This run trains commands of 0-0.27 m/s, as the D22 runs did (`trike_env.py`
`speed_range`), so 0.25 m/s is inside its training range. The four fore128 policies walked the loop at 0.234-0.243
m/s (table above). Main's pipeline trains 0.075-0.15 m/s, with no heat cost, and does not train the 0.25 m/s walk
(D51). A main-pipeline policy would therefore be read on a slower loop than E3's. The tool reads E3's loop only, so
such figures would be a new reading, not comparable with the ones here.

### The follow-up runs

The follow-ups fixed above, (a) the second seed of this run (SEED 1) and (b) the run with the foot loads restored, are
each read with H1-H3 by the same tool, on their final pairs, as this run is: reported only, beside their own readings
and never part of them. Once (a) has run, each H1-H3 figure is given for both own-sensors seeds, with the worse of the
two beside it (the higher C1, C2, p99 and peak, the smaller clearance, the larger share under 0 and 5 mm, clip share and
fall count) and the fore128 worst of four beside that. (b) has a different observation, so its figures are given in a
column of their own, not pooled into the worse of the own-sensors seeds.

### What each reading means for the hardware question (readings, not verdicts on the run)

- **H1.** Today the adopted build's heat case rests on two of four policies, about 5 % under the 0.80 line (F31,
  D59), and those policies read 11 inputs the robot will not have (D46).
  - If this seed meets E3's rule on both courses, a policy on the robot's own sensors meets it too.
  - If it does not, it sits with fore128-s2 and -s3 on this reading. One seed cannot say the missing inputs cost
    heat; L2, L3 and the reading above say what the run shows on that.
  - This run carries no heat-peak cost, so it is not one of the heat-trained policies that D59 names as the reason
    to revisit 50 cm.
  - C2 at the fore elbows rests on the X6's 12 N m stand-in rating (`design/CANDIDATES_2026_11_28.md`, E3-R2).
- **H2.** Whether today's drives keep up with this gait unreduced, at the X4's 83 rpm above 24 V, the line applied
  to every drive.
  - If every drive is under both lines, the tool's "largest r" column (min(83 / p99, 91.3 / peak), supporting)
    bounds any hip-pitch or knee reduction on the desk (E2(a)'s route).
  - A drive over a line at r = 1.0, as fore128-s3's left fore elbow (96.60 rpm peak), asks for more speed than the
    line allows even with no reduction. A reduction multiplies the drive's speed by r, so it would make that worse.
- **H3.** Whether this gait comes near clash #9 or #10, and how much of its motion each candidate stop would change.
  - If its poses stay at the cap and the -16 / -14 deg hind roll stops and the #9 coupled limit clip nothing, E1's
    stop findings hold for one more controller, as candidates for the owner's CAD.
  - A clip share over 1 % on one of them means that stop would change this gait.
  - It adds a controller to E1's five, not a verdict.
