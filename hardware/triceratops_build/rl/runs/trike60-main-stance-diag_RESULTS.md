# Triceratops 60 cm: the stance diagnostic's results (1 Dec 2026). Report only.

Simulation: "the robot" below is the simulated robot. Run on your go (1 Dec 2026) as the FINAL sheet says
(runs/trike60-main-stance-diag_STEPS.md, at 9ec297fd), with one change after a result, on your decision: seed 42 read
under a 5 % V1 tolerance (see "Seed 42: read under a changed rule"). Nothing was trained, nothing certified, no bar or
verdict changed: both runs' FAIL verdicts stand.

## Answer first

- **Under the rule as written:** seed 43 passed every check and answered S to all three questions; seed 42 stopped
  at check V1. With one seed through the checks, **no reading about the cause** is given (sheet 3.3).
- **Under the changed rule (your decision, labelled below):** seed 42 read with a 5 % V1 tolerance. Its answers:
  (a) R, (b) S, (c) R. The two seeds agree on one question only, **(b): with the policy's mean pose held from the
  first step, the stepping stops on both checkpoints.** By the sheet's 3.2 (b), the stepping is motion around a pose
  that needs none of it: the policy is close to a still solution it does not find ("still" meaning without stepping:
  a class says nothing about the other bars, and neither held pose meets every bar, see below). That points to
  training that prices or removes the faster action content (next steps 4 and 5 of the verdict note). On (a) and (c)
  the seeds differ, so no reading: in seed 42 the 2.5 Hz filter reduces the stepping and the 1.0 Hz filter stops it
  (R by the pair rule of 3.2 a), and turning the noise off reduces it; in seed 43 each of these stops it.
- **No policy panel passes.** No policy panel of either seed has more than 3 clean episodes of 40 (the statue, the
  reference, is 40/40). Where the stepping stopped, each panel still fails at least one of: the window displacement
  (0.8 mm), the settle peak force (1.23 body weights, wherever the policy acts during the settle) and, in seed 42, the
  lightest foot's load share (0.17). Seed 42's hold from reset fails the load share only (median 0.085), seed 43's
  the displacement only (median 1.75 mm). Shown, not read (sheet 3.1).
- Two things the figures show, not readings: seed 42 steps mostly on a diagonal pair (front right 11.0 and rear left
  13.8 touchdowns a second; the other two feet 2.7, still about ten times the 0.25 bar), seed 43 on all four feet
  (4.1-6.5 each); and seed 42's held pose stands still (displacement 0.17 mm, within its bar) but loads its lightest
  foot with only 8.5 % of the weight.

## What ran

- Commit 9ec297fd (the FINAL sheet; the tools as rehearsed at 2349805b but for the runner's resolved path and one
  docstring line of stance_probe_summary.py), in a throwaway clone in the container's scratch area, deleted
  afterwards. Container: 4 CPUs, mujoco 3.10.0, stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.15.0 (CPU), numpy
  2.5.5.
- Times (UTC, 1 Dec 2026): files fetched and checked 13:55 (written 13:55:15, v0.txt 13:55:16); statue 13:56-13:59;
  seed 42 13:59-14:20; seed 43 14:20-14:41 (run.log); seed 43's summary 14:41; seed 42's summary 14:43:49.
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
    2 %), settle peak force 2.976 / 2.976 (0.00 %). "reproduced closely: no", exit 1. **Under the rule as written,
    seed 42's readings stop** (read under a changed rule, on your decision: see "Seed 42: read under a changed rule").
  - seed 43: "1528 values differ"; every heading 0/40 clean in both; 0 degree medians: touchdown rate 5.751 / 5.751,
    support 0.5215 / 0.5215, displacement 0.04971 / 0.04922 m (0.99 %), settle peak 2.572 / 2.572. "reproduced
    closely: yes", exit 3: its probes are compared with the local control only.
  - What differs: the settle (steps 0-23) is the same in both to about 1e-6 body weights, and the episode lengths,
    settle airborne steps and touchdowns, saturation and three of the four guards (contact between legs, phantom
    support, non-foot load) are equal in every row; the fourth guard, the turn, differs in every row (up to 7.2
    degrees in seed 42, 1.5 in seed 43), and the window figures drift apart after the settle. That fits the floating-point drift the sheet allowed for between Colab's machine and this
    one (section 5, V1); this run does not show it is the cause (v1_detail.txt).
- **V2**: the control panel against the local certificate's 0 degree rows: "17 fields, 40 rows: all equal", both
  checkpoints.
- **V3**: the statue 40/40 clean, task 1c41ef61.
- **V4**: the noise-off copy differs in line 35 only; its report names task 35ba9ec4... and gate 182fd039...;
  compare --other-task: "2550 values differ" (seed 42) and "2412 values differ" (seed 43), "the setting took effect",
  exit 0.
- The summary's identity checks: 7/7 for each seed.

Classes in the tables below (sheet 3.1): S stepping stops (touchdowns at most 0.25 a foot a second and support at
least 0.98); L little stepping, low support; R touchdowns at most half the control's; W worse; U none of these (fewer
touchdowns but not halved counts as U); F falls. A class reads only how many episodes reach the horizon, the
touchdowns and the support.

## Seed 43 (the 600,000-step checkpoint), heading 0, 40 episodes from seed 3042

From stance_probe_summary.py (summary_seed43.txt), against the local control:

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

- Answers (sheet 3.2): (a) S (2.5 Hz S, 1.0 Hz S); (b) S (hold from reset; all three holds S); (c) S.
- Touchdowns per foot (median, a second; front right, front left, rear right, rear left): control 6.38, 5.87, 6.48,
  4.07; filter 25 Hz 3.05, 2.56, 3.02, 2.59; the ramped hold 0.05 each; every other probe panel 0. Shown, not read.
- The noise-off certificate, all six headings: 0/40 seeds clean at every heading (another task digest: not a verdict).
- The control's command: AC rms 0.092, effective frequency 18 Hz.
- Bars still failing (episodes of 40; criteria_seed43.txt): filter 2.5 Hz: displacement 39, settle peak 40.
  Filter 1.0 Hz: displacement 30, settle peak 29. Hold from reset: displacement 40, nothing else. Holds after settle:
  displacement 28 and 38, settle peak 40, settle airborne 6 each (the policy's own steps 0-23), support 18 (ramped).
  Noise off: displacement 35, settle peak 40, settle airborne 2. Shown, not read.
- (d) (episode_trace_report.py on seeds 3042-3045, stance_trace_spectra.py; spectra_seed43.txt): the share of each
  joint's command fluctuation between 15 and 25 Hz is 0.34-0.80 (mean of four episodes), most joints 0.6-0.8, against
  about 0.40 for a command with no rhythm. The front legs carry 0.55 of the band's power (front left 0.278, front
  right 0.274, rear left 0.234, rear right 0.214). That does not match the feet that touch down most: rear right
  touches down most (6.48) and carries the least. Front right flexion peaks near 11 Hz in all four episodes (share
  0.335) and rear right flexion at 11.8-18.3 Hz; the other joints' peaks mostly lie between 17 and 25 Hz. Shown, not
  read.

Under the rule as written, this is the whole reading: seed 43's answers S, S, S, and no reading about the cause.

## Seed 42: read under a changed rule

**Changed after a result** (1 Dec 2026, on your decision). The decision was taken after V1, with seed 43's answers
(S, S, S) already reported to you (commit 2f539cd4, 14:43:18 UTC, which also records seed 42's probes as unread), and
before any seed 42 probe row was read (its summary ran at 14:43:49 UTC). The rule as written (sheet section 5, V1):
"the 0 degree medians of touchdown rate, all-feet support, window displacement and settle peak force each within 2 %
of the run's", else stop that checkpoint's readings. Changed to 5 % for seed 42. Reason: only the window
displacement median missed 2 % (3.25 %, 64.07 mm here against 66.22 mm on Colab); the two figures the classes use,
touchdowns and support, agreed within 0.42 % and 0.32 %; the settle was the same to about 1e-6. Against it: per
episode, seed 42 drifted more than seed 43 (largest differences 23.8 mm of window displacement against 13.7 mm; 0.51
touchdowns a foot a second, in 40 of 240 rows, against 0.19 in 32; 7.2 degrees of turn against 1.5; 1.14 body
weights of window peak force against 0.42; v1_detail.txt), and the clean counts were 0/40 at every heading in both,
which says little about reproduction. Under the rule as written, the reading is seed 43's answers alone, with no
reading about the cause (above).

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
- Touchdowns per foot (median, a second; front right, front left, rear right, rear left): control 10.96, 2.69, 2.69,
  13.78; filter 25 Hz 7.53, 0.77, 0.20, 8.73; filter 2.5 Hz 1.08, 0, 0, 1.10; filter 1.0 Hz 0.08, 0, 0, 0.13; holds
  after settle 0.05, 0, 0, 0.05; hold from reset 0. What stepping is left stays mostly on the diagonal pair (front
  left still 0.77 under the 25 Hz filter; only the diagonal pair under the 2.5 and 1.0 Hz filters and the holds after
  settle). Shown, not read.
- Bars still failing (episodes of 40; criteria_seed42.txt): hold from reset: the lightest foot's load share only (40,
  median 0.085 against 0.17). Filter 1.0 Hz: displacement 39, load share 40, settle peak 35, support 11, touchdowns
  4. Filter 2.5 Hz: support 38, touchdowns 35, displacement 40, load share 40, settle peak 40. Holds after settle:
  displacement 29 and 34, load share 40, settle peak 40, settle airborne 14 (the policy's own steps 0-23), support 23
  (ramped). Noise off: support, touchdowns, displacement, load share and settle peak 40 each, settle airborne 3. The
  load share fails in every seed 42 panel, the control included. Shown, not read.
- (d) (spectra_seed42.txt): the 15-25 Hz share of each joint's command fluctuation is 0.55-0.87 (most 0.6-0.87,
  against about 0.40 for a command with no rhythm), and the peaks lie mostly at 17-25 Hz. The hind legs carry a little
  more of the band (0.55 against 0.45: rear right 0.288, rear left 0.263, front right 0.248, front left 0.202), and it
  does not follow the feet that touch down most: rear right carries the most but touches down least (2.7 a second);
  the stepping pair, front right and rear left, carry 0.51 together. The control's command: AC rms 0.122, effective
  frequency 18.6 Hz. Shown, not read.

## What this does not show (the sheet's 3.5, for both seeds)

- The probes are rolled at heading 0 only (the noise-off certificate excepted); the certificate needs all six. 40
  episodes a panel, read on medians: enough to see a class, not to give a bound.
- The 2.5 and 1.0 Hz filters cut everything above about 1-2.5 Hz more and more, not the 18-20 Hz rhythm alone (the
  2.5 Hz filter alone still passes about a third at 6-7 Hz): an S or R says content above the cutoff carries the
  stepping, not which band. A filter also adds lag; it cannot separate "needs bandwidth" from "cannot take lag".
- The held pose is the mean command; on this robot the command maps to servo targets in a straight line, and no
  actuator saturated in either run, so the mean command gives the mean target.
- The after-settle holds carry the policy's own steps 0-23 in their settle bars, and the ramped one blends from one
  instant of the policy's command (3.2 b).
- The action figures of a probe describe the command after the probe's change, not the policy's raw output.
- The policy and its observation scaling were learned with the noise on: (c) cannot separate "the noise drives the
  steps" from "the policy acts differently on steadier inputs", and it shows what the noise does, not what a policy
  trained without it would do.
- The positive control of the sheet's section 8 was open loop; a trained policy can react to a filter or a hold. Its
  held pose was about the home pose.
- (d) uses four episodes and the command only, with no foot data in the trace.
- All of it is simulation: nothing here says how the physical robot would stand.

## Files

rl/analysis/results/stance_diag_2026-12-01/: v0.txt, checks.txt, v1_detail.txt, jobs_seed42.txt, jobs_seed43.txt,
run.log, summary_seed42 and summary_seed43 (.txt and .json), combine.txt, criteria_seed42.txt and criteria_seed43.txt
(the latter regenerated after the independent check, which found its noise-off reasons split without stripping:
that line now reads displacement 35, settle peak 40, settle airborne 2 in place of 35, 35 + 5, 2, and every other line
now also shows the lightest foot's load-share median; the counts in this note are unchanged), spectra_seed42 and spectra_seed43 (.txt and .json), statue.json, and the
working copy's three records. The checkpoints, the full panels and traces stay in the container's scratch area
(stance_diag/), never committed.

This note was checked independently after it was written (figures against the files; the sheet's rules and labels;
27 findings, none high), fixed, checked again (5 low findings, every figure confirmed) and fixed (1 Dec 2026).
