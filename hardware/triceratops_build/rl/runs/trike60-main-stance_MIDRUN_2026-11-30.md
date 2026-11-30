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
for (`environments/shared/curriculum/hop_watch.py`); the hop watch is off for this stance (D60: not taken, the
implementer's choice). This is the touch sensor's view; the certificate judges the bars on floor truth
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
  All three keys tie at 0, so the tie rule selected robust_best_model. The selection grid only picks (2.1): this is
  not the verdict. The file gives the bound only, not the bars each episode failed; the certificate's report will.
- Then the notebook's own evaluations, 30 episodes each, deterministic, from seed 3042 at the spawn heading (not the
  certificate, which turns the whole scene to six headings): `evaluation_final.csv` (21:08:07, stage1_final) and
  `evaluation_selected.csv` (21:11:04, robust_best_model). Every episode reached 1000 steps.

  | | stage1_final | robust_best_model (800k) |
  |---|---|---|
  | Reward an episode (statue 1500.0) | 1489.2-1496.6 | 1498.2-1499.4 |
  | Root path over the episode (base_env's distance_traveled, the sum of each step's horizontal move) | 0.96-1.35 m | 0.63-0.76 m |
  | Mean forward speed (mean of the step's forward_vel) | -7.8 to +13.9 mm/s | -5.0 to +3.7 mm/s |

  A mean forward speed of a few mm/s over the about 19.5 s window is a net move of several centimetres, against the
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
third place of sheet 2.1) is the owner's to send.

- `01_stance/gate_verdict.json` (judged_at 2026-11-30T21:41:40+00:00, judged_by
  reporting.stage_artifacts.generate_stage_artifacts): "passed": false, checkpoint models/robust_best_model.zip
  (sha256:fe1482a8..., the 800,000-step save named by handoff_choice.json), gate sha256:182fd039..., task
  sha256:1c41ef61..., thresholds the sixteen of sheet 2.2.
- `01_stance/stance_heading_report.txt` (21:41:39): its head names measurement floor-truth/v2
  (sha256:b77dd6fa...), task sha256:1c41ef61... and gate sha256:182fd039..., the three of sheet 2.1. It ends:

      GATE: FAIL
       - clean_seed_lcb 0.0000 < 0.8000 (0/40 seeds clean at every heading of -90, -45, +0, +45, +90, +180)
       - heading -90: clean_stance_lcb 0.0000 < 0.8000 (0/40 episodes clean)
       ... and the same line for -45, +0, +45, +90 and +180.

- The bundle followed: artifact_manifest.json at 21:42:42, provenance.json at 21:42:51. The run took 82,369 s
  (22.9 h) by gate_verdict.json's duration_seconds, 11,001,856 steps.

Every heading reads 0/40 clean, full horizon 1.0000 and reward 1499.2; the rails pass (reward 1499.2 against 900,
full horizon 1.0 against 0.95). The heading table's statue columns read "-" and "nan": the gate declares no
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

In plain words: the policy does not stand still; it steps in place. Each foot touches down about 7.6 times a
second, all four feet are down on about a third of the window's steps, the feet strike at up to about 5-6 body
weights, and over the 19.5 s window the body slides a median 66 mm and turns a median 34.5 degrees. Its reward,
1499.2 an episode, is 0.8 below the statue's 1500.0: the stance reward barely tells this stepping from standing
still. The four guards (D60) pass; the failures are the five copied and measured bars above plus the yaw guard.

This is the verdict for seed 42 (sheet 2.4 a). It is one seed: section 8.4's two-seed reading waits for stance2.

stance2 at 22:16: handoff_choice.json written 21:56:42 selects robust_best_model (sha256:da41641d..., the 600,000-step
save; best_model the same pair) with every candidate, stage1_final (sha256:ac4595d0...) included, at 0/40 seeds
clean on the 2042 grid, as in stance1. Its 3042 evaluations followed (evaluation_final.csv 21:59:23,
evaluation_selected.csv 22:02:18); the certificate is running, verdict expected about 22:35 UTC.
