# The robot's first two stance runs: a mid-run reading (30 Nov 2026, about 01:30 UTC)

Simulation on Colab, read from each run's files on the owner's Drive while training. A reading, not a verdict: the
pass rule is the step sheet's (runs/trike60-main-stance1_STEPS.md, sections 2 and 8.4), and only the certificate at
the end of each run decides. No checkpoint was opened: the owner chose to wait for the end (30 Nov 2026) rather than
roll the current best checkpoints now, which section 7 of the sheet rules out before a run's manifest exists.

## Sources

- `01_stance/progress.json` of each run, written 01:26:46 UTC (stance1) and 01:17:41 UTC (stance2).
- `01_stance/gate_progress.npz` of each run, the same evaluations (opened with numpy, no pickle).
- `01_stance/eval_episodes.csv` of stance1 (per-episode returns of the in-training evaluations).
- Each run's `provenance.json` (seeds and commit) and `zero_action_baseline.json`.
- The statue's touch duties: zero action on `build_env(triceratops_horridus/robot, stage 1)` at main 3b6b4576, 8
  episodes from seed 1042, `stance_diagnostics.derive_stance_info` after the 24-step settle (scratch script, 30 Nov
  2026).

## Progress

| | stance1 (seed 42) | stance2 (seed 43) |
|---|---|---|
| Steps | 1,600,000 of 11,000,000 | 1,200,000 of 11,000,000 |
| Speed on the L4, the run's own figure | 137.4 steps/s | 136.7 steps/s |
| End of training, the run's own projection (UTC) | 30 Nov 20:26 | 30 Nov 21:12 |
| Evaluation reward (40 episodes; statue 1500.0) | 1498.75 | 1498.29 |
| Falls in evaluations and training rollouts | 0 | 0 |
| Full-horizon fraction | 1.0 | 1.0 |
| best_model and robust_best_model | 800,000 steps (1499.22) | 600,000 steps (1499.31) |
| Warnings in progress.json | 0 | 0 |

At 137 steps/s an 11M stance trains in about 22.3 h on Colab, near the top of the 16-24 h projection (section 1).
With the handoff choice (an estimated 0.75-1.7 h) and the certificate (about 0.8 h) after it, both runs will
probably meet the about-24 h session cap after training: a second session that trains nothing (section 4, "Nothing
to resume: ... its final pair").

## The front feet

`gate_progress.npz`'s `unsupported_duty` and `bilateral_support_duty` come from `derive_stance_info`, which on this
robot reads the two FRONT feet (`r_foot_contact`, `l_foot_contact` are the front pair, `triceratops_horridus/
base_env.py:273-279`), each the minimum touch over the control step's 20 physics steps, at 0.1 N, after the settle.
So `unsupported_duty` is the share of 20 ms steps in which both front feet read no load at some point of the step.

| steps | stance1 unsupported | stance1 both loaded | stance2 unsupported | stance2 both loaded |
|---|---|---|---|---|
| statue (8 episodes) | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 100,000 | 0.0018 | 0.2251 | 0.0034 | 0.2754 |
| 600,000 | 0.1756 | 0.1041 | 0.1675 | 0.2310 |
| 800,000 | 0.2006 | 0.1404 | 0.2587 | 0.1834 |
| 1,200,000 | 0.3027 | 0.0819 | 0.2685 | 0.1017 |
| 1,600,000 | 0.3910 | 0.0450 | - | - |

The policy's actions oscillate at about 18-19 Hz (`action_freq_hz`), with the oscillating part growing from 0.038 to
0.171 (stance1) and from 0.039 to 0.141 (stance2) in `action_ac_rms`, while the steady part stays near 0.03. The
reward's drift, posture and spin penalties grow a little (stance1 at 1.6M: -0.21, -0.14 and -0.53 against about
-0.01, -0.10 and -0.24 at 100k).

Reading: the policies are learning to tap or rock the front feet rapidly while standing, which the reward barely
sees (standing still already scores about its top). It resembles the T. rex micro-hop that main's hop watch was made
for (`environments/shared/curriculum/hop_watch.py`); the hop watch is off for this stance (not part of D60: the
implementer's choice, sheet 2.2). This is the touch sensor's view; the certificate judges the bars on floor truth
(all-feet support, touchdown rate, phantom support), so it is a warning, not a result. The best checkpoints so far
(600k and 800k) already read 17-20 % on this measure.

## What follows

Nothing changes in the runs (the owner's choice, 30 Nov 2026). Each run's certificate decides under the sheet's
rules. Whatever the verdicts, this reading goes to D40's revision with them: if the certificates fail on the support
or touchdown bars, the hop watch, the smoothness weight and the action noise are the first candidates to look at.

## Second reading (30 Nov 2026, about 12:30 UTC)

Same sources, re-read: progress.json written 12:30:56 (stance1) and 12:26:40 (stance2), and gate_progress.npz.

| | stance1 (seed 42) | stance2 (seed 43) |
|---|---|---|
| Steps | 7,200,000 (65 %) | 6,700,000 (61 %) |
| Speed, the run's own figure | 139.8 steps/s | 137.0 steps/s |
| End of training, the run's own projection (UTC) | 30 Nov 20:04 | 30 Nov 21:10 |
| Evaluation reward (statue 1500.0) | 1493.35 (std 3.4) | 1485.46 (std 10.7) |
| Falls; full-horizon fraction | 0; 1.0 | 0; 1.0 |
| best_model = robust_best_model | 800,000 steps | 600,000 steps |
| Largest share of rollout actions at the limit (with exploration noise) | 2.2 % | 6.6 % |
| Warnings | BaselineProgress at 3.9M (expected, sheet 3.8 f) | the same |

| steps | stance1 unsupported / both loaded / drift term / oscillation | stance2 unsupported / both loaded / drift term / oscillation |
|---|---|---|
| 2,000,000 | 0.47 / 0.028 / -0.55 / 0.21 | 0.47 / 0.036 / -3.86 / 0.20 |
| 4,000,000 | 0.67 / 0.012 / -3.08 / 0.30 | 0.64 / 0.009 / -2.76 / 0.30 |
| 6,000,000 | 0.69 / 0.016 / -3.73 / 0.32 | 0.51 / 0.013 / -2.40 / 0.27 |
| latest | 0.64 / 0.010 / -4.58 / 0.33 (7.2M) | 0.46 / 0.015 / -11.76 / 0.26 (6.7M) |

The front-foot tapping has grown and settled at about half to three quarters of all steps, at 18-20 Hz, and the
reward's drift penalty has grown from about -0.01 to -4.6 and -11.8 an episode: the body now moves over the floor far
more than at the start. Both runs' best and robust-best checkpoints are still the early ones (800k, 600k), which the
handoff choice will play against each run's final save; whether either passes the floor-truth bars is the
certificate's to say. Still a warning, not a result.

Timing against the session cap (estimates): both best_model and robust_best_model are one checkpoint per run, so the
handoff choice rolls two grids, about 0.75-1.15 h (the README's per-grid figures), then about 0.8 h for the
certificate and bundle. stance1 would end about 21:35-22:00 UTC and stance2 about 22:45-23:05 UTC. Each Colab
session began a few minutes before its first provenance.json (stance1's first, mistyped attempt at 22:01:25 UTC on
29 Nov; stance2 at 22:44:21), so a cap of about 24 h falls near 22:00 and 22:40 UTC: stance1 is at the edge, stance2
likely past it by minutes to half an hour, a short second session that trains nothing (section 4).

## Third reading (30 Nov 2026, about 15:45 UTC)

progress.json written 15:42:13 (stance1) and 15:35:47 (stance2), and gate_progress.npz.

| | stance1 (seed 42) | stance2 (seed 43) |
|---|---|---|
| Steps | 8,800,000 (80 %) | 8,300,000 (75 %) |
| Speed; end of training, the run's own projection (UTC) | 139.7 steps/s; 20:05 | 137.7 steps/s; 21:03 |
| Evaluation reward (statue 1500.0) | 1495.24 (std 2.5) | 1495.43 (std 1.9) |
| Falls; warnings | 0; BaselineProgress only | 0; BaselineProgress only |
| Front feet both unloaded within a step (statue 0) | 0.68, steady since 7M | 0.25, down from 0.45 at 7M |
| Both front feet loaded throughout (statue 1.0) | 0.007 | 0.038, up from 0.017 at 7M |
| Drift term an episode | -2.7 (between -1.7 and -7.5 since 7M) | -1.9 (between -1.9 and -5.3 since 7M) |
| Action oscillation (ac rms; Hz) / steady part (dc rms) | 0.34; 19.6 Hz / 0.07 | 0.23; 17.0 Hz / 0.20, up from 0.18 |
| Largest share of rollout actions at the limit (with exploration noise) | 2.2 % | 11.8 %, up from 6.6 % |
| best_model = robust_best_model | 800,000 steps | 600,000 steps |

stance1 has settled in the tapping habit. stance2 taps less than at its worst, but holds a larger steady offset in its
actions and its training rollouts now drive one actuator to its limit on 11.8 % of steps (with exploration noise;
the certificate's bar, 10 % of the window's steps for the most saturated drive, is read on the deterministic policy,
so this is a watch item, not a failure). Timing as in the second reading: stance1 ends near the about-22:00 cap,
stance2 near the about-22:40 cap.

## Check-in, 30 Nov 2026 18:00 UTC

progress.json written 17:53:26 (stance1) and 17:58:14 (stance2); no handoff_choice.json, gate_verdict.json,
stance_heading_report.txt, artifact_manifest.json or summary.json in either run yet; no stall.

| | stance1 (seed 42) | stance2 (seed 43) |
|---|---|---|
| Steps; end of training, projected (UTC) | 9,900,000 (90 %); 20:05 | 9,500,000 (86 %); 20:59 |
| Evaluation reward (statue 1500.0) | 1473.19 (std 23.8), down from 1494 at 9.0M | 1497.78 (std 0.7), up from 1496 at 9.0M |
| Drift term an episode | -24.7 (-3.7 at 9.0M) | -0.64 (-1.7 at 9.0M) |
| Front feet both unloaded within a step (statue 0) | 0.67 | 0.15 (0.26 at 9.0M) |
| Action oscillation (ac rms) / steady part (dc rms) | 0.32 / 0.09 | 0.18 / 0.19 |
| Largest share of rollout actions at the limit (with noise) | 3.1 % | 8.0 % |
| Falls | 0 | 0 |

The runs diverge: stance1's body now slides far more over the floor (its drift penalty is about seven times what it
was at 9M), while stance2 taps less and drifts less than at any time since 2M. Both runs' best and robust-best
checkpoints are still 800k and 600k. Nothing to do; the next check-in is at 20:20 UTC.

## Check-in, 30 Nov 2026 20:20 UTC

- stance1: training ended. progress.json reads status "ended" at 20:05:44: 11,001,856 steps in 78,781 s (21.9 h,
  139.7 steps/s), last evaluation 1493.95 (std 1.5; it was 1473 at 9.9M), no falls. models/ holds stage1_final.zip
  and stage1_final_vecnorm.pkl (20:05:44) and the 11,000,000-step pair. No handoff_choice.json yet and nothing written
  since 20:05:55: the handoff choice is under way inside the training session and prints nothing (sheet 3.8 f). With
  best_model and robust_best_model the same 800k checkpoint, it rolls two grids, an estimated 0.75-1.15 h, so the
  choice should land about 20:50-21:15 and the verdict about 21:40-22:00, near the about-22:00 cap.
- stance2: 10,600,000 steps at 20:09:55 (138.2 steps/s), evaluation 1496.88 (std 0.27), no falls; training projected
  to end 20:58 UTC.

Nothing to do; the next check-in is at 21:20 UTC.

## Check-in, 30 Nov 2026 21:25 UTC

- stance1: the handoff choice is made. `01_stance/models/handoff_choice.json`, written 21:05:23, names the gate
  sha256:182fd039... and the task sha256:1c41ef61... of sheet 2.1, and the plan of 2.1: the 40 seeds 2042-2081 at
  -90, -45, 0, 45, 90 and 180 degrees, whole_scene_yaw/v1. Every candidate failed on that grid, each with
  "clean_seed_lcb 0.0000 < 0.8000 (0/40 seeds clean at every heading ...)" and, at each of the six headings,
  "clean_stance_lcb 0.0000 < 0.8000 (0/40 episodes clean)":
  - robust_best_model and best_model, one pair (checkpoint sha256:fe1482a8..., the 800,000-step save; the file marks
    best_model "same_pair_as" robust_best_model);
  - stage1_final (sha256:8fe9e176...), the 11M final save.
  All three candidates (two of them one checkpoint) score 0 on every ranking measure, so the tie rule of 2.1
  selected robust_best_model. The selection grid only picks (2.1): this is
  not the verdict. The file gives the bound only, not the bars each episode failed; the certificate's report will.
- Then the notebook's own evaluations, 30 episodes each, deterministic, from seed 3042 at the spawn heading (not the
  certificate, which turns the whole scene to six headings): `evaluation_final.csv` (21:08:07, stage1_final) and
  `evaluation_selected.csv` (21:11:04, robust_best_model). Every episode reached 1000 steps.

  | | stage1_final | robust_best_model (800k) |
  |---|---|---|
  | Reward an episode (statue 1500.0) | 1489.2-1496.6 | 1498.2-1499.4 |
  | Root path over the episode (base_env's distance_traveled, the sum of each step's horizontal move) | 0.96-1.35 m | 0.63-0.76 m |
  | Mean forward speed (mean of the step's forward_vel) | -7.8 to +13.9 mm/s | -5.0 to +3.7 mm/s |

  (Read on Drive at 21:25; the two CSVs were not downloaded, so these ranges are not re-checked. Added after the
  verdict: gate_verdict.json (written 21:41:40) holds in stage_result the means of the same 30 episodes each
  (environments/shared/reporting/stage_artifacts.py:2063-2069, 2196-2202): 1494.26, 1.135 m and +2.0 mm/s for
  stage1_final; 1499.11 and 0.69 m for robust_best_model. Each lies inside its range above.)

  A mean forward speed of a few mm/s over the 20 s episode is a net move of several centimetres, against the
  0.8 mm window displacement bar (statue 0.000196 m), and the root's path of 0.6-1.4 m an episode says the body is
  never still. This points to the window displacement bar, and with the front feet's tapping seen in training to the
  support and touchdown bars too; the certificate's report names the bars, and nothing is concluded before it.
- No gate_verdict.json or stance_heading_report.txt yet: the certificate (about 0.8 h with the bundle) started after
  21:11 and should end about 21:55-22:05 UTC, at the about-22:00 cap. If the cap stops it first, the resume of
  section 4 judges it in a second session, which trains nothing.
- stance2: training ended at 20:57:39 (stage1_final.zip and its vecnorm pair; the 11,000,000-step pair at 20:57:30;
  progress.json at 20:57:46). Nothing written since: its handoff choice is under way (best_model = robust_best_model,
  600k, so two grids, an estimated 0.75-1.15 h): the choice about 21:45-22:10 and the verdict about 22:35-23:00,
  near or past its about-22:40 cap.

Next check-ins: 22:15 and 23:00 UTC.

## stance1's verdict, read 30 Nov 2026 22:16 UTC: FAIL

Simulation. Read from the run's own files on Drive, written by the notebook's certificate; the screen line (the
first of sheet 2.1's three places) is the owner's to send. The other two, read here, agree.

- `01_stance/gate_verdict.json` (judged_at 2026-11-30T21:41:40+00:00, judged_by
  reporting.stage_artifacts.generate_stage_artifacts): "passed": false, checkpoint models/robust_best_model.zip
  (sha256:fe1482a8..., the 800,000-step save named by handoff_choice.json), gate sha256:182fd039..., task
  sha256:1c41ef61..., thresholds: the sixteen of sheet 2.2 at their values, plus required_consecutive 3 (2.3).
- `01_stance/stance_heading_report.txt` (21:41:39): its head names measurement floor-truth/v2
  (sha256:b77dd6fa...), task sha256:1c41ef61... and gate sha256:182fd039..., the three of sheet 2.1. It ends:

      GATE: FAIL
       - clean_seed_lcb 0.0000 < 0.8000 (0/40 seeds clean at every heading of -90, -45, +0, +45, +90, +180)
       - heading -90: clean_stance_lcb 0.0000 < 0.8000 (0/40 episodes clean)
       ... and the same line for -45, +0, +45, +90 and +180.

- The bundle followed: artifact_manifest.json at 21:42:42, provenance.json at 21:42:51. 11,001,856 steps;
  gate_verdict.json's duration_seconds reads 82,369 s (22.9 h), which covers training (78,781 s, to 20:05:44) and the
  handoff choice (to about 21:05), not the evaluations, certificate and bundle after it.

Every heading reads 0/40 clean, full horizon 1.0000 and reward 1499.2; the two rails are not among the failures
(reward 1499.2 against 900, full horizon 1.0 against 0.95). The heading table's statue columns read "-" and "nan": the gate declares no
statue-relative key (D60), so no statue is rolled. The report's 0 degree cell, per-episode bars (fails out of 40;
median and worst):

| Bar | Fails | Median | Worst | Statue (2.2) |
|---|---|---|---|---|
| min_all_feet_support >= 0.98 | 40/40 | 0.3186 | 0.209 | 1.000 |
| max_touchdown_rate <= 0.25 per foot per s | 40/40 | 7.608 | 8.325 | 0 |
| max_window_displacement_m <= 0.0008 | 40/40 | 0.06622 | 0.1348 | 0.000196 |
| min_foot_load_share >= 0.17 | 40/40 | 0.1274 | 0.08982 | 0.2153 |
| max_settle_peak_floor_force_bw <= 1.23 | 40/40 | 2.976 | 5.994 | 1.068 |
| max_settle_airborne_substeps <= 0 | 14/40 | 0 | 12 | 0 |
| max_episode_yaw_change_deg <= 25 | 38/40 | 34.51 | 44.81 | 0.594 |
| max_actuator_saturation_fraction <= 0.1 | 0/40 | 0 | 0 | 0 |
| max_foot_contact_fraction <= 0.02 | 0/40 | 0 | 0 | 0 |
| max_phantom_support_fraction <= 0.05 | 0/40 | 0 | 0 | 0 |
| max_nonfoot_load_fraction <= 0.02 | 0/40 | 0 | 0 | 0 |

Report-only lines of the same cell (median, max): window peak floor force 5.11 BW (6.315), settle-window
touchdowns 16 (22), spawn-grace peak floor force 3.055 BW (5.331).

In plain words: the policy does not stand still; it steps in place. The feet touch down about 7.6 times a second
each on average, all four feet are down on about a third of the window's steps, the feet strike at up to about 5-6
body weights, over the 19.5 s window the body slides a median 66 mm, and over the episode its heading ends a median
34.5 degrees from where it started. Its reward, 1499.2 an episode, is 0.8 below the statue's 1500.0: the stance
reward barely tells this stepping from standing still. At the 0 degree cell, three of D60's four guards (leg-leg
contact, phantom support, non-foot load) fail no episode and the fourth, the yaw guard, fails 38/40; six of the other
per-episode bars fail too (all-feet support, touchdown rate, window displacement, foot load share and settle peak
force on 40/40, settle airborne on 14/40); only saturation fails none. The report gives per-bar counts for the
0 degree cell only.

This is the verdict for seed 42 (sheet 2.4 a). It is one seed: section 8.4's two-seed reading waits for stance2.

stance2 at 22:16: handoff_choice.json written 21:56:42 selects robust_best_model (sha256:da41641d..., the 600,000-step
save; best_model the same pair) with every candidate, stage1_final (sha256:ac4595d0...) included, at 0/40 seeds
clean on the 2042 grid, as in stance1. Its 30-episode evaluations from seed 3043 (sheet 8.3) followed
(evaluation_final.csv 21:59:23,
evaluation_selected.csv 22:02:18); the certificate is running, verdict expected about 22:35 UTC.

## stance2's verdict, read 30 Nov 2026 22:50 UTC: FAIL. The two-seed reading: neither seed passes these bars

Simulation. stance2's files on Drive, written by the notebook's certificate (the screen line, the first of 2.1's
three places, is the owner's to send):

- `01_stance/gate_verdict.json`: judged_at 2026-11-30T22:32:41+00:00, "passed": false, checkpoint
  models/robust_best_model.zip (sha256:da41641d..., the 600,000-step save named by its handoff_choice.json); 11,001,856
  steps; duration_seconds 83,130 s (23.1 h), which covers training (ended 20:57:39) and the handoff choice (to about
  21:56), not training alone.
- `01_stance/stance_heading_report.txt` (22:32:40) ends "GATE: FAIL" with the same seven lines as stance1's
  (clean_seed_lcb 0.0000 < 0.8000, 0/40 seeds clean at every heading; 0/40 episodes clean at each of the six
  headings). Reward 1499.3 and full horizon 1.0000 at every heading. The bundle followed: artifact_manifest.json at
  22:33:44, provenance.json at 22:33:51.

### A partial section 7 check, both runs

The scratch checker section7_check.py, run 22:51-22:53 UTC on byte-exact copies downloaded through the Drive tool
(read as data; no checkpoint downloaded or opened), printed "0 check(s) differ" for each run:

- every downloaded file's sha256 matches the run's artifact_manifest.json (7 files for stance1, 4 for stance2);
- stage_config.json: git_commit 3b6b4576be686c7dff047a21f0d1399eabed550f, run.seed 42 / 43, run.evaluation_seed
  1042 / 1043, n_envs 4, the 27 curriculum values of sheet 2.2-2.3 with no other key, task sha256:1c41ef61...;
- the report head's measurement, task and gate are the three of sheet 2.1;
- handoff_choice.json: gate and task digests as 2.1, selection seeds 2042-2081.

Checked by hand at about 23:11-23:12 UTC: stance.toml at 3b6b4576 holds the sheet's 27 values, 0 differ (the
scratch scripts check_values.py and check_extra.py, which gave the sheet's preamble checks "22 values checked (16
bars, 6 backstop), 0 differ" and "5 other values checked, 0 differ", run again); each run's provenance.json (downloaded, its sha256 matching the
manifest) records repository_commit 3b6b4576be686c7dff047a21f0d1399eabed550f, training seed 42 / 43 and
certification panel 3042; the checkpoint handoff_choice.json selects (checkpoint and normalisation sha256) is the one
gate_verdict.json names and the report scored (robust_best_model.zip). Read, not checked by the script: each
manifest lists 77 files and the bundle's status reads "failed", the status a bundle takes when no stage is certified
(environments/shared/result_schema.py:497-504); stage_config.json's GPU reads L4.

Not checked here: the other 69 (stance1) and 72 (stance2) files of each manifest (videos, figures, CSVs, the
checkpoints); CRITIC_PHASE off, which no downloaded file records, and each session's "Repository ref" screen line
(the owner's lines).

### The two runs side by side (certificate, 0 degree cell, 40 episodes: fails, median (worst))

| Bar | stance1 (seed 42, 800k) | stance2 (seed 43, 600k) | Statue (2.2) |
|---|---|---|---|
| min_all_feet_support >= 0.98 | 40/40, 0.3186 (0.209) | 40/40, 0.5215 (0.4744) | 1.000 |
| max_touchdown_rate <= 0.25 /foot/s | 40/40, 7.608 (8.325) | 40/40, 5.751 (6.455) | 0 |
| max_window_displacement_m <= 0.0008 | 40/40, 0.06622 (0.1348) | 40/40, 0.04971 (0.07755) | 0.000196 |
| min_foot_load_share >= 0.17 | 40/40, 0.1274 (0.08982) | 0/40, 0.221 (0.2043) | 0.2153 |
| max_settle_peak_floor_force_bw <= 1.23 | 40/40, 2.976 (5.994) | 40/40, 2.572 (3.876) | 1.068 |
| max_settle_airborne_substeps <= 0 | 14/40, 0 (12) | 6/40, 0 (2) | 0 |
| max_episode_yaw_change_deg <= 25 | 38/40, 34.51 (44.81) | 0/40, 11.24 (19.87) | 0.594 |
| saturation, leg-leg contact, phantom support, non-foot load | 0/40 each | 0/40 each | 0 |
| Reward an episode (rail 900) | 1499.2 | 1499.3 | 1500.0 |

Both step in place; seed 43 less hard (fewer touchdowns, more support, less slide and turn), but still about 23
times the touchdown bar and 62 times the window displacement bar.

### The two-seed reading (sheet 8.4)

Both runs count as seeds: each ends with a verdict on the bars that 2.1's checks admit, and neither FAIL names only
the handoff choice. Both FAIL: neither seed passes these bars (simulation, main 3b6b4576). This rests on two of
2.1's three places for each run (gate_verdict.json and the report's GATE lines); the screen lines are the owner's to
send, and if either differs, that run's count is read again under 8.4 before this reading stands. The verdicts stand
(2.5): no bar is changed for them and they are not read again under these bars. D40's revision of the bars follows
(D54, D60); these runs give it the per-bar results in the table above. The section below is about the policy and the
reward, not the bars.

### What may let the policy step: the evidence so far (a reading, not a tested cause; simulation, code at 3b6b4576, read 30 Nov 2026)

The in-training figures are the runs' gate_progress.npz (deterministic evaluations, 40 episodes from seed 1042 / 1043,
the local copies of 18:00 UTC, opened without pickle); the front-foot figures are touch-sensor readings, not floor
truth.

1. The reward does not price what the bars measure. The stance reward is one chain
   (environments/triceratops_horridus/base_env.py:287-299): alive pays 1.0 a step whatever the feet do
   (environments/shared/reward_functions.py:81-83); height pays up to 0.5 a step; drift charges 0.5 x (d / 2 m)^2 a
   step, d the root's horizontal distance from the spawn (reward_functions.py:64-78; drift_penalty_weight 0.5), about
   0.2 an episode for a slide that grows steadily to 66 mm (about 0.5 if the offset is reached at once); spin
   prices the root's angular rate, not its heading; energy and smoothness price the command after the robot's
   5.2 Hz low-pass filter (environments/shared/base_env.py:1924-1934, before the reward at :2044), which passes about a
   quarter of 18-20 Hz content. The one term that reads foot contact, gait_symmetry, has weight 0. Nothing prices
   touchdowns, foot lift, floor-force peaks or the yaw angle.
2. The judged checkpoint's terms (stance1, 800k row): alive 1000, height 499.873, drift -0.195, spin -0.382, posture
   -0.040, energy -0.022, smoothness -0.017; total 1499.218. Stepping in place costs about 0.8 an episode.
3. The stepping is learned early, and choosing by reward prefers it. Both front feet unloaded within a step: 0.0018
   (stance1) and 0.0034 (stance2) of steps at 100k, 0.1756 and 0.1675 at 600k. stance2 scored 1499.268 at 100k and
   1499.314 at 600k, so its best checkpoint is a stepping one; stance1's 100k scored 1496.819 (its height term 2.7
   below the 800k checkpoint's).
   The 100k-400k checkpoints are gone (the newest five periodic checkpoints are kept), so their bars are unknown.
4. The statue stands 40/40 on the same plant draws, delay and sensor noise (sheet 2.2: the zero-action statue
   panels, seeds 3042-3081, 28-29 Nov 2026, simulation), so standing still is possible on this plant. Zero action
   ignores the sensors; a trained policy reacts to them. Whether the sensor noise seeds the stepping is a
   hypothesis, untested (at 100k the action rhythm read 15.8-16.3 Hz, close to the 16.7 Hz this measure gives for
   white noise, each 20 ms action independent of the last: jerk/delta = 3, so asin(sqrt(3)/2)/(pi x 0.02 s), worked
   out from the formula at eval_diagnostics.py:2505-2512; the 18-20 Hz rhythm came later).
5. At the 0 degree cell the median episode fails touchdowns by 23-30 times and window displacement by 62-83 times
   (stance1's worst: about 33 and 168 times). To turn either verdict, a revised bar would have to be looser than
   nearly every episode's value, not just the median: a pass needs 37 of the 40 seeds clean at all six headings
   (2.1). Whether any revision goes there is for D40's revision to weigh, with the owner. The nearer
   misses (settle peak force 2.1-2.4 times its bar; stance1's foot load share
   0.127 against 0.17 and turn 34.5 against 25 degrees; settle airborne on 14/40 and 6/40) are for D40's revision to
   weigh. D60's provision to revise the 0.8 mm bar covers "a stance that looks sound"; neither run is one.

### Next steps (proposals; each needs the owner unless marked)

1. Report-only diagnostics on the two judged checkpoints, before any retraining: the repo's
   environments/shared/scripts/stance_gate_report.py on Colab, written outside the run folders: (a) with
   --filter-actions (for example 2.5 Hz and 1.0 Hz, each in its own call of the script: the flag takes one value):
   does the stepping stop when the fast rhythm
   is filtered out? (On this stage a filtered rollout is a probe: one panel at the training heading, read on the
   touch sensors' front-pair duty, without the certificate's floor-truth bars; stance_gate_report.py:351-356.)
   (b) --hold-constant: does the policy's mean pose stand? If so the rhythm is waste, not support. (c) the stance
   with observation_noise_eval = false (a copy of stance.toml outside the repo, --config): does the stepping stop
   without sensor noise? Its report carries another task digest, so it cannot pass for a verdict. (d)
   episode_trace_report.py --seed 3042: which legs carry the rhythm. Nothing is certified and no bar is touched.
   Estimate: about 5 min a 40-episode panel; (b) and (c) each roll a six-heading grid first (about 30 min); about
   2-3 h for both checkpoints, about 5-7 compute units on the L4 (from stance1's handoff choice: two six-heading
   grids in about 1 h, 20:06-21:05 UTC on 30 Nov; 2.33 compute units an hour, sheet 8.2). I would write it as a step sheet with what each
   outcome means, fixed before it runs.
2. D40's revision of the bars, with the owner, as 2.5 and 8.4 say; the evidence above is about the policy and the
   reward, not the bars. Whether revised bars are then applied to these runs' checkpoints (D54 allows it without
   training again) is decided in that revision: it would be a new verdict under new bars, not these, with the
   handoff choice made again by the revised bars (it could pick stage1_final instead; best_model is the same save as
   robust_best_model in both runs), about 1 h for the two grids (each run's choice on 30 Nov: 20:06-21:05 and
   20:58-21:56 UTC) plus the certificate's time per run on Colab (2.5).
3. For any next stance run, additions that change neither the reward, the gate nor the task digest
   (environments/shared/curriculum/gate_schema.py:271-327): keep every 100k checkpoint
   (checkpoint_archive_every_timesteps = 100000); the hop watch (hop_watch_max_unsupported_duty = 0.05,
   hop_watch_after_timesteps = 1000000, hop_watch_stop = true; hop_watch_after_timesteps defaults to 0 and
   hop_watch_stop to false (warn and record only), and without hop_watch_max_unsupported_duty there is no watch,
   curriculum/hop_watch.py:59-74): both runs read about 0.27-0.28 at 1.0M, so each would have stopped about 20 h
   early. It reverses the implementer's choice to leave it off (not part of D60, sheet 2.2), so it is the owner's to
   decide, and the sheet's 2.4 would need a stop reading for it; and the report probes
   (stance_probe_filter_hz, stance_probe_hold_constant, stance_probe_release_ablation).
4. Training levers the config already takes, tried as short pre-registered pilots (about 1M steps, about 2 h,
   about 5 compute units each, at these runs' 137-140 steps/s and 2.33 units an hour) read on gate_progress before
   any full run: a larger drift_penalty_weight,
   smoothness_weight or spin_penalty_weight (on stance2's evaluations, doubling drift, ten times smoothness or
   doubling spin would each already rank the 100k checkpoint above the 600k one); heading_weight, the only config
   route to pricing the accumulated turn; the optimiser six other stances use (learning rate 3e-5, target_kl 0.03;
   the robot uses the build's 3e-4 and no target_kl). Not energy: it favours the stepping checkpoint. Reward keys
   change the task digest, so a new sheet, and two seeds for a verdict.
5. Code on main, only if 1 and 4 point there: a four-foot contact term (a touchdown or lift price, or alive paid
   only with support; no quadruped term exists), a floor-impact term, and raw-command and jerk pricing as the
   T. rex has. In one short T. rex re-run (seed 42, 450,560 steps; configs/tyrannosaurus_rex/anatomical/
   stance.toml:540-542 at 3b6b4576) the stochastic policy's touchdowns fell from 7.5 to 3.4 per foot per second over
   training under that whole recipe, with no run without these terms compared on touchdowns; its later stance passes
   were screen runs that "never count as certified" and came with other changes. Neither is evidence for these
   terms alone.
6. Sensor noise, delay or randomisation (D32-D38): changed only if 1(c) implicates them.

Recommended order: 2 (D40's revision, with the owner) now, as 2.5 and 8.4 set, with 1 alongside it (no training;
it decides between 4, 5 and 6); 3's additions in any next run; then 4's pilots; 5 only if they do not stop the
stepping. Any next run is judged on the bars fixed in its own sheet before it starts.

The sections from "Check-in, 30 Nov 2026 21:25 UTC" to here were checked independently after they were written
(figures against the run files, code claims against main 3b6b4576, the sheet's rules); the fixes were made here at
about 23:12 UTC on 30 Nov 2026, checked again, and the second check's fixes made at about 23:20-23:22 UTC.
