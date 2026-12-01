# Triceratops 60 cm: the stance diagnostic's results (1 Dec 2026). Report only.

Simulation. Run on the owner's go (1 Dec 2026) exactly as the FINAL sheet says
(runs/trike60-main-stance-diag_STEPS.md, at 9ec297fd). Nothing was trained, nothing certified, no bar or verdict
changed: both runs' FAIL verdicts stand.

## Answer first

- **Seed 43 passed every check.** Its answers: (a) S, (b) S, (c) S. The stepping stops when the policy's command is
  filtered at 2.5 Hz or 1.0 Hz, when its mean pose is held from the first step, and when the evaluation sensor noise
  is off. Under the sheet's 3.3, with only one checkpoint through the checks, **no reading about the cause is given**:
  these are one seed's answers.
- **Seed 42 stopped at check V1**, as the sheet's rule says. Its local certificate matched the run's own on every
  figure but one: the 0 degree median window displacement, 64.07 mm here against 66.22 mm on Colab, 3.25 % apart, where
  the sheet allowed 2 %. Its probe results were rolled but **have not been read**. Whether to read them under a wider
  tolerance is your decision (below).
- **Stopping the stepping did not make the robot pass.** In every seed 43 probe panel where the stepping stopped, the
  episodes still failed other bars, mostly the window displacement (0.8 mm) and the settle peak force (1.23 body
  weights). A figure shown, not read (sheet 3.1).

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

- For seed 43 alone: each of three different changes stops the stepping: removing the command's faster content,
  removing the policy's feedback (its mean pose held), and removing the sensor noise. By the sheet's 3.2 each S
  points somewhere (faster action content; a pose that needs none of the motion; the noise or unfamiliar steadier
  inputs), and they do not exclude one another. With one seed, the sheet gives no reading about the cause (3.3).
- The sheet's limits (3.5) hold: heading 0 only, medians of 40 episodes, the filters also add lag and cut slow content
  partly, the noise-off run cannot separate "noise drives the steps" from "the policy acts differently on steadier
  inputs", and all of it is simulation.
- No panel made the robot pass: even with the stepping gone, the body still moves more than 0.8 mm over the window,
  and the settle peak force is above its bar where the policy acts during the settle.

## Seed 42: your decision

Under the sheet as written, seed 42's readings stop at V1 (above), so this diagnostic has one seed and gives no
reading about the cause. The sheet (3.6) allows a change after FINAL only if it is labelled "changed after a result",
with the reason, and the reading under the rule as written reported beside it. One such change is possible: read seed
42 under a wider V1 tolerance (for example 5 %), because only the displacement median missed 2 %, by 1.25 points,
while the two figures the classes use (touchdowns, support) agree within 0.5 %. Seed 42's probe panels were rolled but
not read, so the choice is made without seeing them.

## Files

rl/analysis/results/stance_diag_2026-12-01/: v0.txt, checks.txt, v1_detail.txt, jobs_seed42.txt, jobs_seed43.txt,
run.log, summary_seed43.txt and .json, criteria_seed43.txt, spectra_seed43.txt and .json, statue.json, and the
working copy's three records. The checkpoints, the full panels and traces stay in the container's scratch area
(stance_diag/), never committed.
