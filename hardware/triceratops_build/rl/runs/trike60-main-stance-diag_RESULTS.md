# Triceratops 60 cm: the stance diagnostic's results (1 Dec 2026). Report only.

Simulation. Run on the owner's go (1 Dec 2026) exactly as the FINAL sheet says
(runs/trike60-main-stance-diag_STEPS.md, at 9ec297fd). Nothing was trained, nothing certified, no bar or verdict
changed: both runs' FAIL verdicts stand.

## Answer first

- **Under the rule as written:** seed 43 passed every check and answered S to all three questions; seed 42 stopped
  at check V1. With one seed through the checks, **no reading about the cause** (sheet 3.3).
- **Under a changed rule, on your decision (changed after a result, below):** seed 42 read with a 5 % V1 tolerance.
  Its answers: (a) R, (b) S, (c) R. The two seeds agree on one question only, **(b): with the policy's mean pose
  held from the first step, the stepping stops on both checkpoints.** By the sheet's 3.2 (b), the stepping is motion
  around a pose that needs none of it: the policy is close to a still solution it does not find, which points to
  training that prices or removes the faster action content (next steps 4 and 5 of the verdict note). On (a) and (c)
  the seeds differ (seed 42 R, seed 43 S), so no reading: in seed 42 filtering at 2.5 Hz or turning the noise off
  only reduces the stepping, in seed 43 it stops it.
- **Stopping the stepping did not make the robot pass.** No probe panel of either seed has more than 3 clean episodes
  of 40. Where the stepping stopped, the window displacement (0.8 mm), the settle peak force (1.23 body weights)
  and, in seed 42, the lightest foot's load share (0.17) still fail. Shown, not read (sheet 3.1).
- Two things the figures show, not readings: seed 42 steps on a diagonal pair (front right 11.0 and rear left 13.8
  touchdowns a second, the other two 2.7), seed 43 on all four feet (4.1-6.5); and seed 42's held pose stands still
  (displacement 0.17 mm, within the bar) but loads its lightest foot with only 8.5 % of the weight.

## What ran

- Commit 9ec297fd (the FINAL sheet; tools as rehearsed at 2349805b but for the runner's resolved path), in a
  throwaway clone in the container's scratch area, deleted afterwards. Container: 4 CPUs, mujoco 3.10.0,
  stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.15.0 (CPU), numpy 2.5.5.
- Times (UTC, 1 Dec 2026): files fetched and checked 13:54-13:55; statue 13:56-13:59; seed 42 13:59-14:20; seed 43
  14:20-14:41 (run.log).
- The working copy that commits was not used by any process that opened a checkpoint: no changed file and HEAD
  9ec297fd at 13:55:25 (before), 14:41:09 (after the rollouts) and 14:42:32 (before this write-up).

## The checks (section 5), with their outputs

- **V0**: the eight files fetched from Drive, each against the run's artifact_manifest.json (the copies of 30 Nov
  2026) and, for the four model files, handoff_choice.json: "V0: 8 files, 0 differ" (v0.txt).
- **V5**: every job has a line in jobs.txt; probes, trace and spectra exit 0; the four certificates exit 1, each
  report ending "GATE: FAIL"; no Python error in any log (checks.txt).
- **V1** (the run's certificate CSV against the one re-rolled here, 240 rows, 17 fields; stamps first: "9 equal",
  same task 1c41ef61):
  - seed 42: "1572 values differ"; every heading 0/40 clean in both; 0 degree medians: touchdown rate 7.608 / 7.576
    (0.42 %), all-feet support 0.3186 / 0.3176 (0.32 %), window displacement 0.06622 / 0.06407 m (3.25 %, OUTSIDE
    2 %), settle peak force 2.976 / 2.976 (0.00 %). "reproduced closely: no", exit 1. **Seed 42's readings stop.**
  - seed 43: "1528 values differ"; every heading 0/40 clean in both; 0 degree medians: touchdown rate 5.751 / 5.751,
    support 0.5215 / 0.5215, displacement 0.04971 / 0.04922 m (0.99 %), settle peak 2.572 / 2.572. "reproduced
    closely: yes", exit 3: its probes are compared with the local control only.
  - What differs: the settle (steps 0-23) is the same in both to about 1e-6 body weights, and the episode lengths,
    settle airborne steps and touchdowns, saturation and the three guards are equal in every row; the window figures
    drift apart after it. That is the floating-point drift the sheet foresaw between Colab's machine and this one
    (v1_detail.txt).
- **V2**: the control panel against the local certificate's 0 degree rows: "17 fields, 40 rows: all equal", both
  checkpoints.
- **V3**: the statue 40/40 clean, task 1c41ef61.
- **V4**: the noise-off copy differs in line 35 only; its report names task 35ba9ec4... and gate 182fd039...;
  compare --other-task: "2550 values differ" (seed 42) and "2412 values differ" (seed 43), "the setting took effect",
  exit 0.
- The summary's identity checks for seed 43: 7/7.

## Seed 43 (the 600,000-step checkpoint), heading 0, 40 episodes from seed 3042

From stance_probe_summary.py (summary_seed43.txt); classes by the sheet's 3.1, against the control:

| Panel | Class | Full horizon | Clean | Touchdowns / foot / s | All-feet support | Window displacement | Settle peak (BW) | Turn (deg) |
|---|---|---|---|---|---|---|---|---|
| control | - | 40 | 0 | 5.751 | 0.5215 | 49.2 mm | 2.572 | 11.24 |
| filter 25 Hz (mild) | R | 40 | 0 | 2.862 | 0.7449 | 26.5 mm | 2.345 | 5.81 |
| filter 2.5 Hz | S | 40 | 0 | 0 | 1.000 | 2.18 mm | 1.588 | 0.48 |
| filter 1.0 Hz | S | 40 | 3 | 0 | 1.000 | 1.20 mm | 1.309 | 0.49 |
| hold after settle | S | 40 | 0 | 0.0128 | 1.000 | 1.02 mm | 2.572 | 0.71 |
| hold after settle, ramped | S | 40 | 0 | 0.0320 | 0.9913 | 2.72 mm | 2.572 | 0.76 |
| hold from reset | S | 40 | 0 | 0 | 1.000 | 1.75 mm | 1.007 | 0.14 |
| statue (zero action) | S | 40 | 40 | 0 | 1.000 | 0.105 mm | 1.007 | 0.14 |
| noise off (certificate, 0 degree cell) | S | 40 | 0 | 0 | 1.000 | 12.1 mm | 2.002 | 1.65 |

- Answers (sheet 3.2): **(a) S** (2.5 Hz S, 1.0 Hz S); **(b) S** (hold from reset); **(c) S** (the noise-off cell).
  The three hold variants agree (all S). The mild 25 Hz cut halves the touchdowns (R).
- Touchdowns per foot in the control (median, a second): front right 6.38, front left 5.87, rear right 6.48, rear
  left 4.07: all four feet step, not the front pair alone.
- The noise-off certificate, all six headings: 0/40 seeds clean at every heading (another task digest: not a verdict).
- The control's command: AC rms 0.092, effective frequency 18 Hz.

What else still fails where the stepping stopped (episodes of 40, criterion_failures; shown, not read):
- filter 2.5 Hz: window displacement 39, settle peak 40. Filter 1.0 Hz: displacement 30, settle peak 29.
- hold from reset: displacement 40 (median 1.75 mm against the 0.8 mm bar; nothing else fails).
- holds after settle: displacement 28 and 38, settle peak 40 (the policy's own steps 0-23), support 18 (ramped).
- noise off: displacement 35, settle peak 40, settle airborne 2.

(d), which legs and joints carry the rhythm (episode_trace_report.py on seeds 3042-3045, stance_trace_spectra.py;
spectra_seed43.txt): the share of each joint's command fluctuation between 15 and 25 Hz is 0.34-0.80 (mean of four
episodes), most joints 0.6-0.8, against about 0.40 for a command with no rhythm. Every leg carries it: the front legs
a little more (front left 0.278 and front right 0.274 of the band's power, rear left 0.234, rear right 0.214). One
joint, the front right flexion, peaks near 11 Hz instead (share 0.335). Peak frequencies of the other joints'
commands mostly lie between 17 and 25 Hz.

## What this means, and what it does not

- For seed 43 alone (the rule as written): each of three different changes stops the stepping: removing the command's faster content,
  removing the policy's feedback (its mean pose held), and removing the sensor noise. By the sheet's 3.2 each S
  points somewhere (faster action content; a pose that needs none of the motion; the noise or unfamiliar steadier
  inputs), and they do not exclude one another. With one seed, the sheet gives no reading about the cause (3.3).
- The sheet's limits (3.5) hold: heading 0 only, medians of 40 episodes, the filters also add lag and cut slow content
  partly, the noise-off run cannot separate "noise drives the steps" from "the policy acts differently on steadier
  inputs", and all of it is simulation.
- No panel made the robot pass: even with the stepping gone, the body still moves more than 0.8 mm over the window,
  and the settle peak force is above its bar where the policy acts during the settle.

## Seed 42: read under a changed rule

**Changed after a result** (1 Dec 2026, on the owner's decision, after V1 and before any seed 42 probe row was read).
The rule as written (sheet section 5, V1): "every 0 degree median within 2 % of the run's", else stop that
checkpoint's readings. Changed to 5 % for seed 42. Reason: only the window displacement median missed 2 % (3.25 %,
64.07 mm here against 66.22 mm on Colab); every heading's clean count was equal; the two figures the classes use,
touchdowns and support, agreed within 0.42 % and 0.32 %; the settle was the same to about 1e-6. Under the rule as
written, the reading is the one above: seed 43's answers alone, no reading about the cause.

Seed 42 (the 800,000-step checkpoint), heading 0, 40 episodes from seed 3042, its probes compared with the local
control (stance_probe_summary.py; summary_seed42.txt; identity checks 7/7):

| Panel | Class | Full horizon | Clean | Touchdowns / foot / s | All-feet support | Window displacement | Settle peak (BW) | Turn (deg) |
|---|---|---|---|---|---|---|---|---|
| control | - | 40 | 0 | 7.576 | 0.3176 | 64.1 mm | 2.976 | 34.35 |
| filter 25 Hz (mild) | U | 40 | 0 | 4.297 | 0.5241 | 39.1 mm | 2.368 | 1.41 |
| filter 2.5 Hz | R | 40 | 0 | 0.544 | 0.9196 | 5.63 mm | 1.719 | 1.35 |
| filter 1.0 Hz | S | 40 | 0 | 0.0512 | 0.9939 | 2.67 mm | 1.404 | 0.64 |
| hold after settle | S | 40 | 0 | 0.0256 | 0.999 | 1.15 mm | 2.976 | 0.57 |
| hold after settle, ramped | L | 40 | 0 | 0.0384 | 0.9708 | 2.22 mm | 2.976 | 0.59 |
| hold from reset | S | 40 | 0 | 0 | 1.000 | 0.172 mm | 1.006 | 0.12 |
| statue (zero action) | S | 40 | 40 | 0 | 1.000 | 0.105 mm | 1.007 | 0.14 |
| noise off (certificate, 0 degree cell) | R | 40 | 0 | 3.669 | 0.7106 | 9.69 mm | 2.343 | 2.19 |

- Answers: (a) R (2.5 Hz R, 1.0 Hz S); (b) S (hold from reset; the ramped after-settle hold alone reads L, put down to
  its ramp as 3.2 (b) says); (c) R. The noise-off certificate, all six headings: 0/40 seeds clean at every heading.
- The two seeds (stance_probe_summary.py combine; combine.txt): "(a) R / S -> differs between the seeds: no reading
  about the cause"; "(b) S / S -> both S: read as 3.2 (b) S says"; "(c) R / S -> differs between the seeds: no
  reading about the cause".
- Bars still failing (episodes of 40; criterion_failures, criteria_seed42.txt): hold from reset fails only the
  lightest foot's load share (40, median 0.085 against 0.17); filter 1.0 Hz: displacement 39, load share 40, settle
  peak 35, support 11, touchdowns 4; noise off: support, touchdowns, displacement, load share and settle peak 40 each.
- (d): the 15-25 Hz share of each joint's command fluctuation is 0.55-0.87 (most 0.6-0.87, against about 0.40 for a
  command with no rhythm), and the peaks lie mostly at 17-25 Hz; the band's power is spread over the legs (rear right
  0.288, rear left 0.263, front right 0.248, front left 0.202). The control's command: AC rms 0.122, effective
  frequency 18.6 Hz (spectra_seed42.txt).

## Files

rl/analysis/results/stance_diag_2026-12-01/: v0.txt, checks.txt, v1_detail.txt, jobs_seed42.txt, jobs_seed43.txt,
run.log, summary_seed42 and summary_seed43 (.txt and .json), combine.txt, criteria_seed42.txt and criteria_seed43.txt,
spectra_seed42 and spectra_seed43 (.txt and .json), statue.json, and the working copy's three records. The checkpoints, the full panels and traces stay in the container's scratch area
(stance_diag/), never committed.
