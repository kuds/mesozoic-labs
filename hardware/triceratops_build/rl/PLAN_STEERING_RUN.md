# Plan: the first steering run, on the 128 mm foreleg, with the heat margin (D20, D25, D26)

26 Nov 2026. A plan, not a result. Simulation only. The pass and fail rules come in a separate pre-registration,
committed and independently reviewed before any judged run.

## Why

- **D20:** the robot follows speed and heading commands that can change at any time, including turning on the spot.
  The command interface, its reward and its measures are built and reviewed (`PLAN_STEERING_AND_TELEMETRY.md`,
  `steer_eval.py`). No steering policy has been trained yet.
- **D25:** the build model is now `sim/generated/trike60_C_closed_capsule_fore128.xml`.
- **D26:** the foreleg comparison found 128 mm's worst drive at 0.83-0.95 of its continuous rating at 0.25 m/s on flat
  ground, and over the rating on long climbs, with the whole robot 10 % heavier, at servo delays of 20 ms or more,
  and in a demo with no standing breaks (`analysis/REPORT_FORELEG_D22.md`, F20). The steering run is to carry:
  - a stronger heat cost;
  - training on longer climbs, whole-body mass changes and wider delays;
  - a heat rule that must pass.

## The owner's choices (26 Nov 2026)

- **D28, terrain:** flat for now. Steering trains on flat ground with pushes and the slippery-floor end. The owner
  added the same day that the 60 cm robot will be demoed on flat ground only; uneven terrain may come later but is not
  important now. So this run's rules judge flat-ground walking, turning and heat. Steps, ramps and the longer climbs
  D26 named are measured and reported, not trained or judged.
- **D29, heat cost:** price the hottest drive. Keep today's average, and add a cost on the hottest drive's running
  heat above a margin.
- **D30, runs:** two dev runs of about 3 M steps, then two judged seeds of 10 M steps.

## What has to be built first

1. **Terrain:** none in this run (D28). The training config turns it off; pushes and the slippery-floor end stay.
2. **A heat cost that sees the hottest drive (D29).** Today's cost (`w_heat` 0.3) is the mean of (torque / continuous
   rating)² over all 12 drives. One drive at its rating therefore costs a twelfth of what it would alone, and that
   one drive is what fails F2.
3. **The wider training ranges:**
   - a whole-body mass factor drawn per episode, on top of today's per-body draws;
   - servo delays to 20 ms;
   - a payload on the chassis.

   Longer climbs wait for terrain (D28).
4. **A steering preset** (`configs/`), the notebook's menu entry, tests, and the regression digest kept for the
   straight task.

Each piece has its own tests and its own independent review before any run relies on it.

**Status, 27 Nov 2026:** built (925550e0), independently reviewed, fixed (09da2491), re-checked independently and
fixed again before any run (`rl/README.md`, "The steering run's training additions"):
- the whole-robot factors had reset every episode to the model's spring pose (no leg noise, soles at 0 mm): fixed;
- the evaluations and analysis tools had inherited the whole-robot draws, so the target case would have measured a
  robot about 4 % heavier on average: they now draw the per-body factors only, as for F20, and the heavy robots
  are the sweep's stress points;
- the heat average: the first version started at 0 at each reset (it priced 0.85-1.0 of rating at 38-61 %); the
  second, bias-corrected from 2 s, front-loaded the cost onto the first second after 2 s (the re-check). It now
  starts at 2 s from the margin, which weights every step alike and, on gaits well over the margin, prices
  0.80-0.82 of F2's own price (more than F2 near or under the margin: 1.26 on the coolest group); chosen
  from seven candidates measured on the D22 policies (`rl/analysis/steer_heat_average.py`);
- the dev-run weights are 1 and 2. The README's rule (a gait with exploration noise earns 0.3 per step more than
  standing) is applied at the noise when the cost reaches full weight, 3 M steps: 0.123-0.128 in the D22 runs on
  the same schedules (their train_health logs; the straight task with terrain, 0-10 ms delays and no heat-peak
  cost, so a guide only). There weight 1 keeps +0.52-0.57, weight 2 is on the line (+0.27-0.31) and weight 3 does
  not (+0.01-0.09). Earlier picks, both before any run: 1 and 3, then 0.5 and 1
  on an assumed noise. The judged weight is picked by the rule in `runs/trike60-steer1-dev_STEPS.md` section 5 (speed, falls, H, and each run's 3 M noise against 0.124 for weight 2 and 0.158 for weight 1);
- the notebook refuses a steer1 preset on any model but the 128 mm one.

## The runs

- **Dev runs** (proposed): two trainings on Colab, heat weights 1 and 2 (`steer1_dev_heat1`, `steer1_dev_heat2`),
  the same seed. They check that the steering task learns on the 128 mm model and set the heat cost's weight before
  the rules are written, by a rule fixed before the runs (`runs/trike60-steer1-dev_STEPS.md`, section 5). They are
  not judged. **Length (D31, 27 Nov 2026): the 10 M schedule, read at 5 M.** The
  review found that at about 3 M steps the heat cost reaches full weight only at the last step: train.py's late ramp
  runs from 1 M to 3 M and the push and friction ramp from 1 M to 4 M, and the learning rate follows TOTAL_STEPS, so
  a 3 M run also anneals faster than a judged 10 M run. With TOTAL_STEPS 10 M, the 5 M save has had 2 M steps at full
  heat weight and 1 M at full pushes and friction, on a judged run's schedule. Steps: `runs/trike60-steer1-dev_STEPS.md` (FINAL, code commit 37d390ca).
- **Judged runs:** the pre-registered seeds at 10 M steps each, run as run 3 was. Each takes about 4.5-5 h on Colab
  High-RAM CPU (the 128 mm foreleg runs took 4.5-5.1 h; all eight foreleg runs 3.6-5.1 h).
- **Measurement:** the gait report, the sweep and the foot loads as for D22, plus `steer_eval.py`'s courses and the
  demo course with turns. Randomised measurements draw the per-body factors only, so the target case is comparable
  with F20; the whole robot x1.1, the payloads and the 20 ms delay are the sweep's points.

## Rules to pre-register (a sketch, to be fixed after the dev runs)

- **Walking:** F1 and F2 as before, on a straight request.
- **Steering:** speed and turn-rate tracking error, heading error a set time after each change, turning on the spot.
- **Heat (D26):**
  - the worst drive under a margin below its rating (for example 0.85) in the target case;
  - under its rating at a set of stress points: the whole robot 10 % heavier, 20 ms delay, and the demo course with
    turns. A long climb is measured and reported, not judged, since this run does not train on terrain (D28).
- **Seeds:** two judged seeds (D30).

**Note, 27 Nov 2026 (D48: heat rules assume a 35 C room).** The owner decided that every heat rule in degrees not
yet judged is checked at 35 C. This plan is not a pre-registration. What D48 means for the rules above (desk
figures from the build's thermal model on simulated
torques, open air, no shell, nothing measured; every 35 C figure below is method A: each drive fitted at the 25 C
rating room, then run in the warmer room. `analysis/thermal_ambient.py`, tables in
`analysis/results/heat35/thermal_ambient_2026-11-27.md`, written up in `analysis/REPORT_HEAT_35C.md`):
- **The rules above are ratios, not degrees** (lines 85-88), so D48 does not change them as written. In degrees they
  shift with the room. A drive held at 0.85 of its continuous rating settles at 87.1-87.5 C in a 35 C room
  (75.1-75.5 C at 25 C); held at 1.0, at 112.9-113.7 C (100.0-100.7 C at 25 C). In a 35 C room a steady load of
  0.866-0.870 of rating settles at 90 C, and 0.927-0.931 at 100 C. The bench's 90 C at 35 C (B3,
  `../bench/BENCH_PLAN_FORELEG.md:61`) was written for a measured winding on the 75 cm T20 foreleg, shell on, over a
  30 min loop with held poses; the model is open air. So the 0.85 margin and B3's 90 C are close only in this
  open-air model and only for a steady load. "Under its rating" at the stress points allows a winding to settle near
  113 C in a 35 C room. The pre-registration should say which room each ratio rule stands for.
- **The demo course is the stress point measured in degrees.** `demo_course.py --room-c 35` now runs it in a 35 C
  room (added 27 Nov 2026; left out, the room is 25 C as before, and the twelve stored D22 demo courses' temperatures
  are reproduced exactly). Under D48 a demo-course heat rule in degrees is written for 35 C, with the 25 C run
  reported beside it. For scale, the D22 128 mm policies' stored demo courses in a 35 C room, method A: hottest
  winding 76.3, 74.4, 93.3 and 98.3 C (seeds 0-3, 8 min time constant). Two of the four are over 90 C, the figure B3
  sets for its own case; none reaches 100 C. Walked with no breaks, the demo's walking segment would settle the
  worst drive in a 35 C room, method A, at 89.7, 86.6, 112.5 and 114.2 C.
- `demo_course.py` walks straight segments only; "the demo course with turns" needs a turning segment first.

**Note, 28 Nov 2026 (D59; the candidate experiments, F31): the hardware readings H1-H3.** The owner decided to
iterate on the adopted 60 cm build (D59). The candidates report's next no-spend step is to fix the judge for this run
before it runs (`../design/CANDIDATES_2026_11_28.md`, section 4).
- **The judged steering pre-registration must carry H1-H3.** Every judged seed is read with
  `analysis/hardware_readings.py`, with the worst of the seeds beside each reading and the four fore128 policies'
  values beside that (as in `analysis/PREREG_OWNSENSORS.md`, addendum of 28 Nov 2026). The tool computes each
  reading exactly as the candidate experiments did, through the frozen `sim/candidate_checks.py`:
  - **H1, E3's per-policy heat rule in a 35 C room, on two demo courses** (seed0 700000 and 710000): the hottest
    winding at most 90 C, and the worst drive's loop RMS at most 0.80 of its continuous rating, on both courses
    (DESK on SIMULATED torques);
  - **H2, E2(a)'s speed check on every leg drive at today's drives** (no reduction, r = 1.0): p99 at most 83 rpm and
    peak at most 91.3 rpm, on both seed blocks (DESK on SIMULATION logs);
  - **H3, E1's clash logging**: the least clearance of clash #9 and #10, the share of poses under 0 and 5 mm, and
    each candidate stop's clip share, the #9 and #10 coupled limits included (SIMULATION logs, DESK geometry).
- **It must also state the heat loop's walking speed.** The tool's demo course walks at a 0.25 m/s command (E3's
  loop), inside this run's requests (`cmd_speed_range` 0.1-0.27 m/s). Main's pipeline trains 0.075-0.15 m/s with no
  heat cost (D51), so a main-pipeline policy would be read on a slower loop, not comparable with these figures.
- **What the pre-registration fixes.** Whether any of H1-H3 becomes a rule of the run, and at what line, is for that
  pre-registration to fix before the judged runs. The heat rules sketched above (ratios in the target case and at
  the stress points) are separate, and this note does not change them.
- **The two dev runs are read with the tool too: reported, not judged.** Each is read on the pair the dev sheet reads
  (the 5 M save, D31). The judged pre-registration is written after those readings are seen, and it says so. The
  dev-run sheet (`runs/trike60-steer1-dev_STEPS.md`, FINAL) is not changed. The lead reads the checkpoints from the
  owner's Drive copies, so the owner has no extra step.
- **Each run is read on its own commit's env.** `rl/trike_env.py` has changed since the dev runs' commit 37d390ca
  (d21c64ca, 9c364512), so the dev runs are read with `TRIKE_ENV_DIR` naming a `git archive` export of 37d390ca's
  `rl/`, as the D22 runs were measured, with `environments/shared/` exported beside it (the steering env imports the
  repository's shared command code); the judged runs the same way whenever `rl/` has changed since their commit. On
  29 Nov 2026 the tool's command line ran that way (`--ckpt-dir`, `TRIKE_ENV_DIR` naming the export) on an untrained
  policy with the dev preset, built in 37d390ca's env: a scratch check with full-length episodes and courses, no
  figure used. The env and the shared command code were the export's, and every measuring module the tree's. An
  earlier check that day had imported the env before the command line ran, which hid a fault fixed on 29 Nov 2026:
  on `--ckpt-dir` the tool imported the export's demo course.
  Only the env comes from the export, on either command line: the tool keeps its own commit's measuring code (the
  frozen checks, the demo course, the gait report helpers, the thermal model) and the tree's models, records the file
  each module was loaded from with its sha256, and refuses to run if another env was already loaded or any measuring
  code came from outside the tree.
- **A steering policy runs the tool's straight episodes and courses.** Given a speed alone, the steering env holds the
  reset heading at that speed (`trike_env.py` reset, step 7). A test runs the tool on an untrained policy with this
  run's dev preset (`tests/test_hardware_readings.py`).

## Not in this run

- Real-robot sensing (no simulator-only velocity): the run after (D20).
- Measured masses and drives: the bench.

## Cost and time

- **Session work:** building and reviewing the four pieces above is about 1-2 days.
- **Colab:** two dev runs, read at 5 M steps (2.3-2.6 h in at the 128 mm foreleg runs' 542-617 steps per second;
  4.5-5.1 h if left to finish), then the judged runs at 4.5-5.1 h each, run in parallel as before.
