# Training artifact names and hold replays

Human-facing training output uses the model display names from
`configs/species_manifest.toml`, through `model_display_name()`: the species
display name followed by the embodiment label, such as "Tyrannosaurus rex
(Anatomical)" or "Compsognathus longipes (Robot)" (decision D-D33). Stage
headings use `stage_display_name()`: the historical `balance` name is shown
as **Hold**, and every hold config records `name = "hold"`.
This applies to CLI logs, text summaries, gate and probe reports, plot
legends, notebook tables and the public catalog.

All nine legged models use `hold_quality_heading/v1`. The report scores
the same 40 seeds at six headings. Each heading must pass its own checks,
and at least 37 seeds must be clean at every heading. The
[species catalog](SPECIES_CATALOG.md) lists the criteria for each model.

Examples use `RUN` for the directory containing `provenance.json` and
`RUN/stages/01_hold/` for its locally trained hold. In a new notebook run,
the stage's `config/` folder holds saved settings, `training/` holds
progress and logs, `checkpoints/` holds policies and normalization files,
and `evaluation/` holds decisions and trial data. Older runs and standalone
CLI stages use `models/` for checkpoints and keep records at the stage root.
See the [path mapping](DRIVE_LAYOUT.md#the-run-level) before copying a run.

For a certified hold, `checkpoints/handoff_choice.json` names the checkpoint
and its normalization file. Read `evaluation/hold_heading_report.json` for the
decision and `evaluation/hold_heading_panel_selected.csv` for individual trials.
Earlier adult Triceratops runs used a single heading. To qualify an older
compatible checkpoint, repeat selection and certification at six headings.

| Species ID | Embodiment | Model display name |
|---|---|---|
| `velociraptor_mongoliensis` | `anatomical` | Velociraptor mongoliensis (Anatomical) |
| `tyrannosaurus_rex` | `anatomical` | Tyrannosaurus rex (Anatomical) |
| `brachiosaurus_altithorax` | `anatomical` | Brachiosaurus altithorax (Anatomical) |
| `dibothrosuchus_elaphros` | `anatomical` | Dibothrosuchus elaphros (Anatomical) |
| `compsognathus_longipes` | `anatomical` | Compsognathus longipes (Anatomical) |
| `compsognathus_longipes` | `robot` | Compsognathus longipes (Robot) |
| `allosaurus_fragilis` | `anatomical` | Allosaurus fragilis (Anatomical) |
| `triceratops_horridus` | `anatomical` | Triceratops horridus (Anatomical) |
| `triceratops_horridus` | `robot` | Triceratops horridus (Robot) |

Each report names its gate. The `hold` recipe runs the hold stage on
every legged model. The `recover` recipe runs hold and recover on
anatomical Tyrannosaurus rex and both Compsognathus embodiments
(decision D-D35). Their recover outputs are labeled **Recover**.
Before that decision, `stand` ran both stages there. The hold recipe
was called `stand` until D-D38 and `stance` until D-D82. Both retired
labels now produce an error directing the user to `hold`.

## Reading the hold results in the SB3 notebook

The [training notebook](../notebooks/sb3_training.ipynb) shows the following
checks for land models. Use section 3 to see the thresholds and seed counts
for the configuration you loaded.

| Section | What to look for |
|---|---|
| 3. Configuration | Candidate selection compares distinct checkpoints on resets 2042–2081. Certification evaluates the selected pair on resets 3042–3081. |
| 4. Zero-action preflight | This checks the home controls at 0°. Mean foot loads and worst support, coverage and drift describe completed episodes after settling. If no episode finishes, the measurements are unavailable. A model may need active control to stand. |
| 6. Training | Read the recorded verdict, the number of clean seeds across all headings and the one-sided 95% lower confidence bound. The heading table and failure counts help locate the problem. One episode can fail multiple criteria. |
| 8. Diagnostic evaluation | These 30 extra episodes describe the certified checkpoint. They leave its verdict unchanged. |

For example, if four distinct seeds each fail at one heading, only 36 of
40 seeds are clean across the grid. The lower confidence bound is 0.7856,
below the current 0.80 requirement, even if every individual heading passes.
The 240 trials share reset seeds, so the certificate counts each seed once.

For Hold, [sliding one-second measurements](#hold-over-one-second) show
the lightest leg and how much each leg carried at the time. For box pads
they also show when the centre of pressure (CoP) was closest to an edge
or the pad lost contact. The summary gives the seed and turn for each extreme.

Section 6 also shows the latest available [robot drive loads](#robot-drive-loads)
from `progress.json`. Evaluation and training rollout measurements can come
from different steps. Warnings are advisory. A missing measurement gives no
information about saturation.

After each stage, section 6 reads actuator saturation from `eval_episodes.csv`.
The last evaluation shows the top three actuators by mean share of post-settle
steps at `|command| >= 0.99`, their signs, worst episodes and counts over 10%.
Stages without a settle window use the most saturated actuator in each
episode starting 1 s after reset. Filtered models also show the share after
filtering. Each count uses only finite measurements in its own window.
An empty window is unmeasured. A measured zero means no step reached 0.99.

Across evaluations, the block shows the first step with any episode over
10% and the evaluation with the largest proportion of measured episodes
over 10%. Ties go to the larger peak, then the earlier step. Each signed
parked command counts once per evaluation in which it occurs, using the
body columns' original window. A sign of `+/-` means the ledger records
both directions. The summary combines the signs reported by every episode
in the window. Only checkpoints saved by the evaluation callback can use
the matching training step in `handoff_in_training.json`. A final checkpoint
can already include an optimizer update after a screen at the same step. The Hold certificate separately shows
the worst saturation across the selected policy's heading trials.

These summaries are report only. The live plots and saved reports also
show `02_saturation.png` and `13_commands.png` when available. On Hold,
the saturation plot counts recorded screen failures. An unmeasured window
can fail that screen and appear as `(unmeasured)` in the plot. The block
counts only observed excursions over 10%.

To reuse a hold, keep the selected checkpoint, matching VecNormalize file,
gate verdict and individual heading trials together. Backfill can only use
evidence already recorded under the applicable gate. A completed bundle
remains immutable. For a new training attempt, choose a fresh explicit
`RUN_ID`.

## Shared replay layout

In this guide, `figures/`, `replays/` and `media_status.json` are relative
to a stage's media folder. For a run with `"report_layout": "run/v1"` in
`provenance.json`, look in `<run>/reports/<stage_dir>/`, for example
`reports/01_hold/replays/`. Older runs use `<run>/<stage_dir>/`. The
[Drive layout](DRIVE_LAYOUT.md#the-reports-tree) shows where to find the
run page, inventory and stage records in either layout.

Hold and recover stages use the same replay outputs for every model.
When both checkpoint pairs are present and rendering dependencies are
available, each stage writes eight files under `replays/`:

| Checkpoint role | Files |
|---|---|
| Selected | `<species>_<embodiment>_<algorithm>_<stage>_selected.mp4`, `_selected_side.mp4`, `_selected_front.mp4`, `_selected_stance.csv` |
| Final | `<species>_<embodiment>_<algorithm>_<stage>_final.mp4`, `_final_side.mp4`, `_final_front.mp4`, `_final_stance.csv` |

`<species>` and `<embodiment>` are the model's two IDs
([SPECIES_NAMING.md](SPECIES_NAMING.md)) and `<stage>` is the existing artifact label,
such as `stage1` or `recover`. The selected replay uses the same
`select_handoff_checkpoint()` choice and matched VecNormalize statistics
as the gate report and the next-stage handoff. The final replay uses the
final checkpoint and its own statistics. Missing pairs and rendering
failures are reported through the existing artifact-generation logging, and
the stage's `media_status.json` records how the replay step ended: `warned`
for a pair skipped for want of its matched statistics (a second attempt would
skip it again, so nothing records it again), `partial` if only some files
were copied, `failed` for a rendering error or failure to copy any file,
and `crashed` or `timeout` for the child
process the replays render in (it is stopped only when it renders no frame
and writes no file for 10 minutes, so a slow CPU runtime finishes its
replays). The run index warns about these outcomes. Use
[media repair](SB3_TRAINING.md#repair-media-and-publish-a-bundle) after
a failed or interrupted step, a partial copy or a loss of recorded files.
Repair works on completed `run/v1` runs because the manifest excludes
their generated media. Older runs allow repair only before completion.
An unpaired final checkpoint is skipped, just like an unpaired selected
checkpoint, rather than silently replayed with unnormalized observations.

The default, side, and front cameras record **one rollout**, with one
policy prediction and physics step per frame. Side/front views share fixed
angles and preserve each species' tracking body and default camera distance.
Tyrannosaurus rex keeps its historical 3.4 m side/front framing;
Brachiosaurus uses a 9 m front view to include its tall neck.

Playback uses `fps = 1 / env.dt`. Models with a 0.01 s step produce 100 fps
videos. The Compsognathus and Triceratops robots use
0.02 s steps and 50 fps. A recording
lasting 10 s in simulation lasts 10 s on playback. Historical videos used
50 fps universally, making 0.01 s recordings play at half speed.

Each stance CSV has one row per frame, with `step`, elapsed `time_s`,
`reward`, `terminated`, `truncated`, and common `root_*` position/orientation
columns. It also preserves measured scalar environment info. The five biped models
also have joint and foot geometry, with head and tail fields where available.

### Land diagnostics revision 2

Current rollout and replay data, evaluation ledgers and Hold panels carry
`land_diagnostics_revision = 2`. It is independent of the floor gate's
`measurement_version`. Keep unstamped archives separate. Earlier replay
pitch used the opposite sign, terrain clearance could be world elevation,
and the toe lead included the crossing interval. Earlier
`pelvis_yaw_vel` could be unsigned or absent depending on the species.

Replay `root_pitch_deg`, `pelvis_pitch_deg` and `skull_pitch_deg` use
forward-axis elevation, positive nose up, like the history chart. The
corresponding `*_euler_roll_deg` is the Euler roll angle about local X.
The `*_left_axis_elevation_deg` columns measure the left axis above the
horizontal, positive left side up, like body telemetry's `root_roll_mean_deg`.
The two can differ at nonzero pitch. Replay `*_world_z_m` gives the world
height of each named point. Each `*_clearance` subtracts the terrain height
directly under that point, in metres.

The IMU reports signed local Z rotation `root_gyro_z_rad_s` by the right-hand
rule, its magnitude `root_abs_gyro_z_rad_s` and the three-axis magnitude
`root_gyro_norm_rad_s`. All use rad/s at the final physics substep. The
historical step keys `pelvis_yaw_vel` and `pelvis_angular_vel` alias signed Z
and the norm. The historical episode yaw summaries use the magnitude.
Command tracking's `actual_yaw_rate` measures the change in horizontal
heading over the control interval.

### Touch, floor load and gait

The raw `r_foot_contact` and `l_foot_contact` channels on quadrupeds are
the front feet. Their hind feet use `rr_foot_contact` and `rl_foot_contact`.
Derived per-foot columns use `fr`, `fl`, `rr`, `rl` on four legs and `r`, `l`
on two. Missing hind channels in a partial four-foot sample leave its
derived support measurements unavailable.

`figures/foot_contacts.png` shows the rollout mean of each foot's minimum
touch force per control interval in newtons. On quadrupeds,
`standard_touch_fr_rl_overlap_duty` and `standard_touch_fl_rr_overlap_duty`
measure the fraction of observed intervals when both diagonal feet stayed
above the standard threshold. The callback pairs the feet in the same
interval before averaging. Older files with only individual rollout means
cannot establish overlap. These measurements alone cannot classify a gait.

- **Standard touch** uses the minimum reading of each foot over the control
  interval (`touch_min_window_s`, `touch_min_substeps`). A foot must exceed
  `standard_touch_threshold_n` (0.1 N). Under `standard_touch_*`,
  `bilateral_support_duty` means at least one foot on each side is loaded,
  `single_support_duty` means just one side, and `unsupported_duty` means
  neither side. `all_feet_support_duty` requires all four quadruped feet.
  `<label>_foot_contact_duty` and `<label>_foot_load_share` give each
  foot's flag and share of the summed touch readings. Unsupported steps
  receive maximum left/right imbalance. The old unqualified duty names
  follow the standard rule in revision 2. Use the qualified fields for
  cross-species comparisons because a reward can supply its own imbalance.
- **Reward touch** records the binary support condition on the Allosaurus
  and both Compsognathus models under `touch_reward_*`. The larger foot
  minimum (`max_foot_n`) on Allosaurus or the sum of both minima
  (`sum_feet_n`) on Compsognathus must exceed `touch_reward_threshold_n`,
  4% of the model's reference body weight. For example, a single 475 N
  load on Allosaurus exceeds 0.1 N but falls below the reward threshold
  of about 582 N. This condition applies to the gated reward terms. Other
  models can use continuous support rewards with no such binary condition.
- **Floor support** uses the whole leg's ground reaction. Replay records
  mean normal force (`<label>_floor_force_n`) and `<label>_floor_down`.
  A limb is down when its force exceeds `floor_contact_threshold_n` (0.1 N)
  on at least `floor_down_substep_fraction` (50%) of that step's physics
  substeps. A foot can press another foot without loading the ground.
  The Hold certificate uses this floor reading. Its panel includes the
  standard touch duties separately for comparison.
- **Gait** uses `alternation_ratio` for the environment's touchdown history
  where available. Older reports called this `contact_asymmetry`. The history
  can persist while standing still. Use the command panel for walking quality.

The rollout and generic episode summaries use all measured control steps.
Hold panel duty starts after `support_window_start_step` completed steps
and runs through each episode's final step. The panel mean uses surviving
full-horizon episodes with measured duty. The Hold JSON records thresholds
and window under `support_measurement`, repeated on each evidence CSV row.

Rollout means appear in `diagnostics.npz` and TensorBoard's `diagnostics/`.
The post-training quality summary uses `eval_mean_<key>` and
`eval_std_<key>` across episode means. The stance figure draws available
measurements for either body plan. Read older quadruped touch summaries
with care. They could treat the front pair as the entire animal.

### Movement and command changes

The CLI reports three distances per episode in metres. Signed forward
progress integrates the velocity projected onto each step's active
reference. It can be negative, and the reference can turn. The XY path
adds horizontal segment lengths between consecutive control boundaries.
Net XY displacement is the straight-line distance from spawn to the final
position. In `diagnostics.npz`, `distance_traveled` and `xy_displacement_m`
average the running values at sampled rollout steps. A command's drift
anchor can move to the start of its latest event.

Use the mean within-episode standard deviation of forward velocity in m/s
for Hold. The historical `velocity_consistency` ratio is omitted when the
absolute mean is below 0.01 m/s or smaller than its standard deviation.

For rollout comparisons use `clipped_action_delta`. It describes the
normalized policy command bounded to [−1, 1] before any task guide.
`policy_action_delta` uses PPO's unbounded sample where available.
`filtered_action_delta` uses the command after any guide and low-pass
filter, before actuator scaling or delay. Each field averages the sum of
squared component changes between adjacent control steps within an
episode. The matching `_count` field counts those pairs. Pool the means
weighted by pair count, divide by `action_dim`, then take the square root
for RMS change per actuator per control interval (`control_dt_s` seconds).
The older `action_delta` rollout field uses each model's reward input and
can differ by stage. The deterministic evaluation's `action_delta` in
`gate_progress.npz` uses the clipped command over its post-settle window.
Both actions in a first difference and all three in a second difference
must fall inside that window in one episode. The effective frequency
is unavailable with no triples or a constant action. Earlier logs could
include a change from the settling period in the first scored step.

### Command columns

Every model's stance CSV also has, per actuator (named as in the MJCF, such
as `tail_3_pitch_act`), what the policy asked for at that frame:

| Column | Meaning |
|---|---|
| `<actuator>_command` | The action the replay sent: `predict(deterministic=True)`'s, already clipped to the action bound, in action units |
| `<actuator>_raw_mean` | The policy's Gaussian mean for the same observation, before that clip; a command at `+1` with a raw mean of `+1.1` is pushing past the rail |
| `<actuator>_joint_pos` | The position of the joint the actuator drives, after the step (rad on a hinge) |

The raw mean is a second forward pass of the observation `predict` was
given (`stance_diagnostics.policy_raw_mean`: `obs_to_tensor` and
`get_distribution(...).mode()` under `torch.no_grad()`, the policy probe's
pass). It draws no random number and changes no parameter, so the video,
the trajectory and every other column are those of a replay without it; it
costs about 0.15 ms per frame on a [512, 256] policy, against about 1.2 ms
for the T. rex's physics step. It is absent where the policy has no
diagonal Gaussian (SAC). The joint position is absent for an actuator that
does not drive a hinge or slide joint. No column the snapshot writes ends in
these names on any model (`test_stance_diagnostics.py`), and nothing in the
repository parses the stance CSV's columns: `stage_layout.iter_replay_files`
lists it, and the gate reports, audits and result bundles read their own
files. The CSV's `step` counts from 1 (the frame after the first step); the
gate's window starts at its 0-based step index `settle_steps`, the CSV's row
`settle_steps + 1`. To join it to an episode trace of the same seed, read
the stance CSV's `step` k against the trace CSV's `step` k - 1.

### Pad columns

Every model whose `FOOT_SUPPORT` sole is a box adds a pad column per such
foot and a digit column where applicable. Both use the recorder’s foot label (`r`/`l`, and
`fr`/`fl`/`rr`/`rl` on the Dibothrosuchus):

| Column | Meaning |
|---|---|
| `<label>_sole_cop_fore_aft` | The step's signed fore-aft centre of pressure on the pad, in pad half-lengths, positive toward the toe (`+1` the toe edge, `-1` the heel edge) |
| `<label>_digit_share` | The step's floor force on the foot's digits (its `FOOT_SUPPORT` support geoms other than the sole) over the whole limb's floor force |

They come from the floor-truth recorder
(`environments/shared/gait/recorder.py`), attached to the replay env for
the replay only, and are reduced by
`environments/shared/gait/pad_telemetry.py`'s `pad_step_columns`. The CoP is
the hold gate's measurement, normalized as `hold_quality/v2`'s
`max_sole_cop_fore_aft` reads it. A cell is empty on a step the gate counts as
unloaded: no floor force on the pad, or no pad contact above 0.1 N. The gate
counts such a step as 1. So the gate's per-foot statistic over any window is
the mean of `|value|`, with an empty cell read as 1. The digit share is empty
on a step the limb carries nothing. The column is absent, not empty, on a
foot that declares no digits, such as the Compsognathus robot's sole.

The pad columns cover the four box-soled models: Tyrannosaurus rex, both
Compsognathus embodiments and Dibothrosuchus. Velociraptor, Brachiosaurus,
Allosaurus and both Triceratops models record the same generic floor columns
as the box-soled models. They have no pad columns.

A pad foot whose `FOOT_SUPPORT` entry declares its ankle and a support span
(`ankle`, `heel_line`, `toe_line`; only the Tyrannosaurus rex, whose span is
its pad's own heel and toe edges, 0.070 and 0.210 m ahead of the ankle) also
has the whole-foot columns, and every pad foot with digits has per-digit
columns, named by the digit's geom less the foot label and `_geom`
(`r_toe_d2_geom` is the digit `toe_d2`, with the columns
`r_toe_d2_load_share` and `r_toe_d2_load_pos`):

| Column | Meaning |
|---|---|
| `<label>_foot_cop_fore_aft` | The step's signed WHOLE-FOOT centre of pressure: every floor contact of the limb (pad, digits, any other leg geom), force-weighted along the pad's forward axis from the ankle axis, in half-lengths of the declared span (`-1` the heel line, `+1` the toe line, beyond `+1` past it on the digits) |
| `<label>_toe_margin_nm`, `<label>_heel_margin_nm` | The floor-load moment left before that CoP reaches the toe line, `F (toe_line - x)`, and the heel line, `F (x - heel_line)`, in N m, with `F` the limb's floor force; negative past the line |
| `<label>_<digit>_load_share` | The step's floor force on that digit over the whole limb's |
| `<label>_<digit>_load_pos` | Where along the digit its floor load sits, force-weighted: 0 at the MTP joint's axis, 1 at the tip. Only on a digit with its own MTP joint (the Tyrannosaurus rex's; the anatomical Compsognathus's digits share the pad's body) |

The whole-foot cells are empty on a step the limb carries nothing above
0.1 N, so the per-foot whole-foot statistic over any window is again the
mean of `|value|` with an empty cell read as 1, and its maximum over the
feet is `hold_quality/v2`'s report-only `max_foot_cop_fore_aft`. The load
position is empty on a step its digit carries nothing.

### Biped feet and leg joints

| Model | Foot site (`r_`/`l_` columns) | Leg joints |
|---|---|---|
| Velociraptor mongoliensis (Anatomical), Tyrannosaurus rex (Anatomical) | `r_foot`, `l_foot` | `r_*`, `l_*` |
| Allosaurus fragilis (Anatomical) | `r_foot`, `l_foot` | `r_*`, `l_*` |
| Compsognathus longipes (Anatomical) | `r_foot_touch_volume`, `l_foot_touch_volume` | `r_*`, `l_*` |
| Compsognathus longipes (Robot) | `right_foot_touch_volume`, `left_foot_touch_volume` | `right_*`, `left_*` |

The foot site is the `foot_site` of the embodiment class's `FOOT_SUPPORT`
(`environments/<species>/<embodiment>/env.py`, read through
`environments/shared/gait/morphology.py`): the reference point the
floor-truth recorder measures stance width and foot shift from, and the one
the T. rex and anatomical Compsognathus stance-width rewards read. The CSV's
foot positions, support midpoint and pelvis-over-support offset are
therefore measured where the gate (and, on those two species, the reward)
measures the feet. The leg joints share the site's side spelling. Both
Compsognathus volumes enclose the load-bearing sole. The anatomical one also
covers the digits; its centre lies 10 mm ahead of the `r_sole` site, which
marks the centre of the plantar pad's underside, and 5 mm above it. The
robot's volume shares the `right_sole` site's x and y and sits 4 mm higher.
The sole sites are not used: T. rex and Velociraptor have none, so the same
columns would name different points on different species, and neither the
gate nor any reward reads them.

On every biped, `stance_width` is the planar distance between the foot
sites, the quantity the stance-width rewards use. `stance_lateral_width`
is their absolute separation across the pelvis heading. The signed
right-minus-left projection along that heading is `foot_fore_aft_offset`,
with magnitude `foot_fore_aft_separation`. Site coordinates remain in the
world frame. Historical CSVs without `stance_lateral_width` used world
`|Δy|` for width and `Δx` for stagger. Recover their planar width with
`hypot(stance_width, foot_fore_aft_offset)`.

Leg home
errors compare each side's hip pitch, hip roll, knee, and ankle with the
`home` keyframe, with per-leg and per-joint means; the robot's hip yaw and
ankle roll are not included. The robot's env has no leg-home-pose reward
term, so its CSV has these errors but no env `leg_home_pose_error`.

## Evaluation telemetry: `gate_progress.npz`

Each stage's `training/` folder holds `gate_progress.npz` beside
`diagnostics.npz` and `evaluations.npz`. `StageGatePlateauCallback`
(`environments/shared/eval_diagnostics.py`) rewrites it after every periodic
evaluation (every `eval_freq` steps, 100,000 by default since 2026-11-28, 50,000 before). It is measured on the
deterministic policy over the evaluation panel: `max(30, min_eval_episodes)`
episodes, 40 on the hold stages that declare it. Every array has one
value (or one row) per evaluation, aligned with `timesteps`. A key a run
cannot supply on every evaluation is dropped rather than written misaligned.
The file is report-only. No gate verdict, checkpoint selection or reward
reads it. The opt-in hop watch reads only its `unsupported_duty`. The
posture-drift advisory (below) reads its fore-aft over-bar fractions and,
for the line it prints, the latest row's signed per-foot centre of
pressure. The posture-trend advisory reads the same fractions and the
signed per-foot centre-of-pressure series.

On live command stages, `cruise_episodes` and `stand_episodes` count the
actual episode families. Each family also gets `mean_reward`,
`full_horizon_fraction` and `tracking_fraction` with the same prefix.
The tracking fraction averages each episode's fraction of steps in
tolerance, including starts and falls. Certification has its own settling
and gait rules. A family absent from the panel has no measured rates.

Three advisory flags (`cruise_mean_reward_drop`,
`cruise_full_horizon_fraction_drop`, `cruise_tracking_fraction_drop`)
track sustained declines independently. Each compares the latest
`collapse_patience` evaluations to the best earlier median over
`collapse_smoothing_window` evaluations after warmup. Every recent
value must fall below `(1 - collapse_drop_fraction) × peak`, the peak
must be positive and the total evaluation count must reach
`collapse_min_evals`. An absent measurement breaks the streak.
The first alert in a streak appears in the training log and
`progress.json` warnings. Read current values and flags under
`evaluation.cruise` and `evaluation.stand` in that file or as
`diagnostics/eval_<key>` in TensorBoard. The pooled automatic stopping
rule and checkpoint rankings remain unchanged.

On the walk profile, the deterministic cruise episodes also have their own
screen. It reuses the gate's post-settle timing and tolerances. A tracking
LCB below `min_cruise_success_lcb` rules out enough complete successes on
these episodes even before checking gait, acquisition and speed ratio.
Once there are at least `min_cruise_episodes`, the callback warns on a
downward crossing of that bar or `min_cruise_survival_lcb`, and once for
a series that starts below a bar for the first measured plateau window
(default five evaluations). Earlier unmeasured rows on resume do not
count. The warnings go to `progress.json`. The screen never stops training
or certifies the policy.

| Keys | Meaning |
|---|---|
| `cruise_episodes`, `cruise_survivors`, `cruise_survival_lcb` | Cruise trials, time-limit finishes and the one-sided 95% lower bound on their fraction |
| `cruise_tracking_measured`, `cruise_tracking_fraction_after_settle` | Episodes with post-settle samples and the mean of those episodes' fractions in tolerance |
| `cruise_tracking_lcb` | One-sided 95% lower bound on the proportion meeting `min_cruise_tracking_fraction` among all cruise trials. Early falls with no samples count against it |
| `timesteps` | The training step of each evaluation |
| `full_horizon_fraction`, `duty_episodes`, `unsupported_duty`, `unsupported_duty_ucb`, `bilateral_support_duty`, `mean_reward` | The hold panel's gate quantities, as `curriculum/stance_gate.py` reduces them |
| `action_dc_rms`, `action_ac_rms`, `action_delta`, `action_jerk`, `action_freq_hz`; `action_dc_per_actuator`, `action_ac_rms_per_actuator` | The deterministic action's static offset from the home control and its tremor, over the post-settle window, as scalars and as (evaluations, actuators) matrices |
| `term_*` | Each reward term's per-episode mean |
| `full_horizon_term_*`, `fall_term_*` | Each reward term's per-episode mean over the evaluation's full-horizon episodes, and over its fallen ones (shorter than the horizon); NaN when it has no episode of that kind. With `n_fh` full-horizon and `n_fall` fallen episodes of `n`, `n_fh × full_horizon_term_x + n_fall × fall_term_x = n × term_x`. TensorBoard gets only the totals, `reward_terms/eval_full_horizon_total` and `reward_terms/eval_fall_total` |
| `<label>_sole_cop_fore_aft` | Per box-soled foot: the evaluation's mean, over its full-horizon episodes, of the foot's signed fore-aft pad centre of pressure, in pad half-lengths, positive toward the toe. An episode's value is the mean over the post-settle steps the gate counts as loaded |
| `<label>_sole_cop_fore_aft_gate` | Per box-soled foot: the evaluation's mean, over its full-horizon episodes, of the foot's per-episode gate statistic: the post-settle mean of `\|CoP\|`, with an unloaded step counted as 1. In each episode, its maximum over the feet is that episode's `max_sole_cop_fore_aft`. The maximum over the feet of these per-evaluation means is not the panel's statistic, only a lower bound of the next key |
| `max_sole_cop_fore_aft_mean` | A model with a box pad: the evaluation's mean, over its full-horizon episodes, of each episode's own `max_sole_cop_fore_aft` (the maximum over the feet of `<label>_sole_cop_fore_aft_gate`), the number the gate's pad rail reads |
| `max_sole_cop_fore_aft_over_bar_fraction` | A model with a box pad, on a stage that declares the `max_sole_cop_fore_aft` bar (the T. rex 0.80, the anatomical Compsognathus 0.70): the fraction of the full-horizon episodes whose `max_sole_cop_fore_aft` exceeds the bar, the rail's own criterion on this panel |
| `<label>_digit_share` | Per box-soled foot with digits: the evaluation's mean, over its full-horizon episodes, of the post-settle floor force on its digits (its `FOOT_SUPPORT` support geoms other than the sole) over the whole limb's |
| `<label>_foot_cop_fore_aft`, `<label>_foot_cop_fore_aft_gate` | Per foot that declares a support span (the T. rex): the same pair for the whole-foot centre of pressure (every floor contact of the limb, from the ankle axis, in half-lengths of the declared span; an unloaded step counts 1 in the second). In each episode the maximum over the feet of the second is that episode's `max_foot_cop_fore_aft`. On the T. rex's span, its pad's own edges, it reads in pad half-lengths |
| `max_foot_cop_fore_aft_mean` | A model whose feet declare a span: the evaluation's mean, over its full-horizon episodes, of each episode's own `max_foot_cop_fore_aft`. Report-only: no stage declares that bar, so there is no `max_foot_cop_fore_aft_over_bar_fraction` (it would follow a declared bar as the pad rail's does) |
| `<label>_foot_cop_std_m`, `<label>_foot_cop_dominant_hz` | Per foot that declares a span: the standard deviation (m) of the per-step whole-foot CoP over the post-settle loaded steps, and the strongest non-zero frequency of that series (unloaded steps dropped), means over the full-horizon episodes. The window means cannot see a foot rocking heel to toe; these can |
| `<label>_toe_margin_nm`, `<label>_heel_margin_nm` | Per foot that declares a span: the post-settle mean, over loaded steps, of the floor-load moment left before the whole-foot CoP reaches the toe line and the heel line, in N m; means over the full-horizon episodes |
| `<label>_<digit>_load_share`, `<label>_<digit>_load_pos` | Per digit of a box-soled foot: its share of the limb's post-settle floor force, and (a digit with an MTP joint only) where along it that load sits, force-weighted, 0 at the MTP axis and 1 at the tip; means over the full-horizon episodes |
| `leg_dc_<left>_minus_<right>_<joint>_deg` | Per left/right foot pair and sagittal joint (`hip_pitch`, `knee`, `ankle`): the left joint's commanded offset from home minus the right one's, in degrees, each signed as a rotation about the animal's leftward axis. A mirror-symmetric posture reads 0 |
| `leg_dc_<left>_<right>_mean_<joint>_deg` | The same pair's mirror-even mean, `(left + right) / 2` of the two signed offsets, in degrees: a symmetric crouch or lean, which the left-minus-right key reads as 0 |
| `<label>_sole_tilt_deg`, `<label>_sole_corner_lift_m` | Per box-soled foot: the evaluation's mean, over its full-horizon episodes, of the sole's post-settle mean tilt from level (degrees) and mean corner lift (the height of its highest bottom corner over its lowest, m). In each episode, the maximum over the feet of each is that episode's `max_sole_tilt_deg` and `max_sole_corner_lift_m`, the gate's two roll rails |
| `max_sole_tilt_deg_mean`, `max_sole_corner_lift_m_mean` | A model with a box sole: the evaluation's mean, over its full-horizon episodes, of each episode's own `max_sole_tilt_deg` and `max_sole_corner_lift_m` |
| `max_sole_tilt_deg_over_bar_fraction`, `max_sole_corner_lift_m_over_bar_fraction` | A model with a box sole, on a stage that declares the bar (the T. rex 2.0° and 0.004 m, the anatomical Compsognathus 2.0° and 0.003 m): the fraction of the full-horizon episodes whose value exceeds the bar |
| `termination_<cause>` | Per evaluation, the number of its episodes that ended by each cause: the env's `termination_reason` for an episode it terminated (`nosedive`, `head_contact`, `fallen`, ...; `terminated` when the env gave none) and `truncated` for one that reached its time limit. Every cause the file has seen is written on every evaluation, so the counts of one evaluation sum to its episodes |

The pad and leg DC keys exist so that an asymmetric pad posture is visible
when it forms. In the 2026-10-11 T. rex hold run, the left-right leg offset
that put its right pad on the toe edge had formed about 11M steps before
`stance_quality/v2` refused it at the end. Its artifacts kept only the
per-episode maximum over the feet.

A pad value is the mean of its per-episode values over the full-horizon
episodes, the set the duty is averaged over. The per-episode values are not
kept. The worse pad can change from episode to episode: one 1M-step probe
policy failed the rail on its right pad in 23 episodes and on its left in 7.
Then every per-foot mean can sit under the bar while most episodes fail it.
The two `max_sole_cop_fore_aft_*` keys keep the rail's own per-episode
number for that reason. They are telemetry on the training evaluation panel,
not the gate's verdict. The gate judges its own certification panel, counts
a fallen episode as failed whatever its pad reads, and decides on its bound
of clean episodes. An episode measured on no foot is left out of both keys.

By default every registered model uses the floor-truth recorder
(`environments/shared/gait/recorder.py`) during in-process evaluations.
It reads simulation state and detaches after evaluation. Training workers
continue to use the lighter training ledger. Recording takes extra time
(an earlier measurement on T. rex was +34% of evaluation simulation time).
With `report_extensions` disabled the original pad-only recording path
remains available.

`environments/shared/gait/pad_telemetry.py` supplies the same pad fields
as the replay CSV.

- A field exists for a foot only if the foot has what the field measures.
  The CoP keys exist for every foot whose `FOOT_SUPPORT` sole is a box: the
  Tyrannosaurus rex, both Compsognathus embodiments and the Dibothrosuchus.
- The digit share exists on the box soles with digits, those of
  Tyrannosaurus rex, anatomical Compsognathus and Dibothrosuchus.
- Velociraptor, Allosaurus, Brachiosaurus and both Triceratops embodiments
  have no box soles. Their generic floor measurements are described below.
- The `max_sole_cop_fore_aft_*` keys follow the pad keys, and the bar
  fraction exists only where the stage declares the bar.
- The whole-foot keys, and `max_foot_cop_fore_aft_mean`, exist only on a foot
  whose `FOOT_SUPPORT` entry declares its ankle and support span: the
  Tyrannosaurus rex. The per-digit load share exists on every box-soled foot
  with digits; the load position only on a digit with its own MTP joint (the
  Tyrannosaurus rex's three per foot).
- NaN in a key that exists means the value could not be measured at that
  evaluation. That happens when no episode reached the horizon or the
  evaluation could not be recorded. It also happens when no full-horizon
  episode measured the key: the signed pad CoP when the pad was never loaded;
  the signed whole-foot CoP, its spread, its dominant frequency and both
  moment margins when the limb was never loaded (both gate statistics then
  read 1); the dominant frequency also on a still series (a range of at most
  1 nm) or one of fewer than 3 loaded steps; the digit shares when the limb
  carried nothing; and a digit's load position when that digit carried
  nothing. The frequency drops unloaded steps from its series, so its time
  base is approximate when a foot lifts within the window.

The leg DC is computed from `action_dc_per_actuator`, which is in action
units. Each actuator's DC is mapped through the env's own action map
(`_scale_action`), and the control of action zero, the home control, is
subtracted. The result is the joint target offset the DC commands, in
radians. Each side's offset is multiplied by the sign of its joint axis
along the leftward axis: the horizontal direction from the right foot's
reference site to the left one's, in the `home` keyframe. The right side is
then subtracted from the left, and the difference is given in degrees. So
the zero action reads 0, and so does any mirror-symmetric offset. Action
units alone would not do this. The Compsognathus robot's left hip pitch axis
points right and its right one left, with mirrored control ranges. There, a
symmetric 0.03 rad hip pitch offset read -0.036 or +0.61 action units,
depending on its direction.

Positive is a rotation about the leftward axis by the right-hand rule. On the
T. rex, Velociraptor, anatomical Compsognathus, Allosaurus, Brachiosaurus and
Dibothrosuchus, that is each joint's own positive direction. On the Compsognathus robot it is
the negative direction of every leg joint except the right hip pitch. The
2026-10-11 T. rex run's mean action reads -3.2° at the ankle and -2.1° at
the knee: its left ankle and left knee were commanded below the right ones.

Under the softcubic leg map of the anatomical Compsognathus and, since
physics r3, the Allosaurus, this is the target of the mean action rather than
the mean target. The two differ by the map's
curvature times the tremor's variance. A pair is read only when both joints
are unit-gear hinge position servos, so that a control value is an angle, and
when both axes lie within about 45° of the leftward axis. Seven models supply
these pairs, the Allosaurus since its physics r3 servos. Both Triceratops
embodiments lack matching sagittal servo pairs under this rule.
Each side's joints use the prefix of its `FOOT_SUPPORT` foot site
(`r_knee`, or `right_knee` on the Compsognathus robot).

Roll-rail keys apply only to box soles. Brachiosaurus's ellipsoid soles
have a measurable tilt that includes their authored pitch of 16 to 19°,
but lack box corners. A roll-rail key is NaN where no full-horizon episode measured it; the
corner lift also when a sole had no finite corner reading in the window. An
episode whose roll rails cannot be reduced reads NaN on them alone (logged
once); its pad and whole-foot values stand.

A termination count is 0 for an evaluation in which no episode ended by
that cause. A cause first seen at a later evaluation reads 0 on the earlier
rows, except on rows a same-stage resume carried over from a file recorded
before these counts existed, which read NaN, as does every count of an
evaluation whose causes were not captured. Before the first cause there is
no `termination_` key at all.

A training run that names no model (`model_id=None`) records neither the pad
and roll-rail keys nor the leg DC keys. TensorBoard carries the finite values
of the same keys as `diagnostics/eval_<key>`, and the termination counts as
`terminations/eval_<cause>` (the training rollouts' termination fractions are
`terminations/<cause>`).

### Whole-body balance and floor forces

The pad and whole-foot centres of pressure say where each foot carries its
load. They cannot say how close the animal stands to falling over its toes,
or how it holds a lean: the T. rex hold runs that nosedived reached the
toe line with every foot rail still inside its bar.

All nine models record whole-body balance, floor load and duty by default
during evaluation. At the last physics substep of every control step, and
once at the episode's first substep, the recorder copies the whole animal's centre of mass (`subtree_com` of the free root),
the applied actuator forces, the torque at each declared ankle
(`qfrc_actuator + qfrc_passive`), and each floor contact's frame, tangential
constraint forces and sliding friction. It reads the physics and writes
nothing, so the evaluation is unchanged.
`environments/shared/gait/balance_telemetry.py` reduces each episode over
the gate's post-settle window. The heading of every sample is the one
`heading_observation` uses: forward is the horizontal projection of the
root's forward axis. Each key below is the evaluation's mean, over its
full-horizon episodes, of the per-episode value, except where noted.

| Keys | Meaning |
|---|---|
| `com_fore_aft_mean_m` | The whole animal's centre of mass (CoM) ahead of the mean of the feet's reference sites, along the heading (m), window mean |
| `root_pitch_mean_deg` | The root's forward axis above horizontal (degrees, + nose up), window mean |
| `xcom_fore_aft_max_m` | The extrapolated centre of mass (XcoM, Hof 2008: `xi = c + v / omega0`, `omega0 = sqrt(g / h)`, with `h` the CoM's height above the floor plane and `v` from the differences of successive samples) ahead of the feet's reference point, window maximum (m) |
| `hof_cop_term_mean_mps2`, `hof_counter_rotation_mean_mps2`, `hof_counter_rotation_rms_mps2` | Hof's split (2007) of the CoM's forward acceleration `a = f . F / m`, with `F` the net floor force on the animal, the only horizontal external force on a stage without pushes (see below). The centre-of-pressure term `F_z f . (c - CoP) / (m h)` is the part the floor centre of pressure's offset from the CoM explains; the counter-rotation term is the rest, body segments rotating about the CoM. The two sum to `a` at every sample. Window means of both, and the counter-rotation term's root mean square (m/s²) |
| `leg_q_<left>_minus_<right>_<joint>_deg`, `leg_q_<left>_<right>_mean_<joint>_deg` | The achieved counterpart of the commanded leg DC: each sagittal joint's angle offset from the home pose (the env's reset keyframe), each side signed about the leftward axis as the `leg_dc_` keys are; left minus right, and the mirror-even mean; window means in degrees |
| `xcom_toe_margin_min_m`, `xcom_toe_margin_mean_m`, `xcom_heel_margin_min_m` | Feet that declare a support span (the T. rex): how far the XcoM is inside the declared toe line and heel line, each line the mean over those feet along the heading (m, + inside): the toe margin's window minimum and mean, and the heel margin's window minimum. In Hof's inverted-pendulum model, once the XcoM is past the toe line, moving the centre of pressure within the feet can no longer stop the CoM |
| `xcom_past_toe_fraction` | The same feet: the window fraction of steps with the XcoM past the toe line |
| `time_to_toe_min_s` | The same feet: the shortest time for the CoM to reach the toe line at its forward speed, over the window steps on which it moves toward a line still ahead of it; NaN when it never does |
| `fall_xcom_toe_lead_s` | Mean seconds from the XcoM’s first crossing past the toe line in the window to the last recorded pose on falls. Both samples precede integration by one physics substep. A crossing on the final sample gives zero. NaN when no fall has a crossing |
| `xcom_tip_margin_min_m` | Hinged digits (the T. rex): the XcoM's margin to the digit tips (the forward-most tip of each foot along the heading, averaged over the feet), window minimum (m) |
| `actuator_force_frac_max` | The highest, over the force-limited actuators, of the window mean of `\|F\| / limit` (the upper limit for a positive force, the lower one negated for a negative force) |
| `actuator_force_limited_fraction` | The window fraction of steps on which some force-limited actuator is at 0.99 of its limit or more |
| `actuator_force_frac_per_actuator` | An (evaluations, actuators) matrix: each actuator's window mean of `\|F\| / limit`, averaged over the evaluation's episodes that have a window, fallen ones included, as the action DC is; NaN for an actuator without a force limit |
| `<label>_floor_load_share` | The limb's summed normal load against the floor divided by the total for all limbs over the window. Each control step contributes its mean over physics substeps. Undefined if the total load is zero. |
| `<label>_floor_duty` | Fraction of control steps with this limb down. The shared `gait.events.down_mask` counts a step when the limb's normal load exceeds 0.1 N on at least half the physics substeps. A measured airborne window has duty 0. |
| `floor_load_imbalance` | Absolute difference between left and right load shares. For four feet this compares `fl + rl` with `fr + rr`. Undefined with no load. Inspect individual feet too, since diagonal support can give equal left and right totals. |
| `shear_over_normal`, `<label>_shear_over_normal` | The floor's forward force over its normal force, each summed over the loaded window steps, for the whole animal and per limb (+ the floor pushes the animal forward) |
| `<label>_cone_use_mean`, `<label>_cone_use_max` | Per limb: the horizontal floor force over `mu F_z`, with `mu` the limb's load-weighted sliding friction, the fraction of the friction cone used; mean and maximum over the loaded window steps |
| `<label>_ankle_moment_arm_m` | Per foot with a declared ankle (the T. rex): the ankle torque about the leftward axis over the normal force on the limb, each summed over the loaded window steps (m, + ahead of the ankle). It estimates the whole-foot centre of pressure's lever about the ankle from the joint side; it also carries the shear times the ankle's height and the foot's own weight |

Foot labels are `r` and `l` on bipeds and `fr`, `fl`, `rr`, `rl` on quadrupeds.
Load shares and duty use all substeps. Positions and the vector forces
used for shear are sampled on the last physics substep of each control
step, one physics step (2 ms on T. rex) before the control boundary.
CoM height is relative to the flat floor at z = 0 during Hold.

Hof acceleration and capture-point velocity use the mass of the animal's
root subtree at the episode's first physics substep. This includes any
mass randomization at reset. Hold thresholds expressed in body weights
(`*_bw`) retain the **nominal** weight used for calibration.

Two limits of the Hof keys (`hof_*`):

- **Pushes.** The split assumes the floor is the only horizontal external
  force. A recover stage's env also pushes the animal on a schedule,
  through `xfrc_applied` on its root, and the split does not include the
  push: while one acts, `a` is the floor's share of the CoM's acceleration
  only, not the CoM's acceleration, and the counter-rotation term and its
  RMS take in the push's effect on the floor forces. In one zero-action
  episode of the T. rex recover stage (seed 3042, 561 steps, 40 of them pushed), the
  root mean square of the CoM's second difference less `F/m` was
  0.84 m/s² on the pushed steps (correlation -0.47) and 0.024 m/s² on the
  others (correlation 0.999). On a stage with pushes, read the `hof_*`
  keys as the floor's share only.
- **One substep per control step.** `F` is decoded exactly, but at one
  substep, the control step's last. Where the contacts chatter between
  substeps, that one sample can stand far from the step's mean. On the T.
  rex (`frame_skip` 5) `F/m` and the CoM's second difference agree with
  correlation 1.000 even in a nosedive, and every model's statue gives
  0.998 or more. On the Compsognathus robot (`frame_skip` 10) holding a
  -0.05 ankle offset, the correlation was 0.42 forward and 0.03 vertical,
  and the window mean of `F/m` was -0.0099 m/s² forward against the CoM's
  -0.0001: on a quiet `frame_skip`-10 stance the `hof_*` window means are
  mostly the sampling phase of that substep, not the body's balance.

Adult anatomical Triceratops uses a pyramidal friction cone. It still
reports actuator forces, limb load shares and duty. Shear, friction-cone
use and ankle moment arms read NaN. The other legged models use elliptic
cones. On the adult, turning 45° changes how the feet align with the
friction pyramid, so floor forces can differ even with identical actions.

All models report the generic CoM, root pitch, XcoM, Hof and force
measurements. Achieved joint offsets follow the same servo pairs as
commanded leg DC. Only T. rex declares an ankle and support span for
the toe and heel margins, `xcom_past_toe_fraction`, `time_to_toe_min_s`,
`fall_xcom_toe_lead_s` and the ankle moment arm. The digit-tip margin
requires hinged digits.

NaN in a key that exists means it was not measured at that evaluation: no
full-horizon episode (no episode with a window, for the matrix), an empty
window, a limb never loaded in it, or a failed capture. The balance capture
and its reduction each have their own guard: a failure reads NaN on the
balance and force keys alone, logged once, and leaves the evaluation, the
run, and the pad, whole-foot and roll-rail fields as they were. If the
recorder cannot be built with the balance capture, it is built without it,
and those keys read NaN for the rest of the run. The capture copies at
most a few hundred numbers per control step, and the reductions run once
per episode, vectorised. On the T. rex, a four-episode evaluation of
1,000-step zero-action episodes takes about 3% longer with them: over ten
interleaved rounds on one CPU, the median of each round's best of three
was 7.33 s on main before this change and 7.58 s with it. TensorBoard
carries the finite scalars as `diagnostics/eval_<key>`, and never the
console.

### The in-training `hold_quality/v2` screen

The evaluation callback runs `evaluate_stance_v2_gate(..., in_training=True)`
at yaw 0 on the evaluation environment's resets for stages that declare
`hold_quality/v2` or `hold_quality_heading/v1`. All current legged holds
use the latter. The screen omits the statue-relative criteria
(`min_avg_reward_statue_ratio` and `min_foot_load_share_statue_ratio`
where declared). It reports progress only. The post-stage judge evaluates
each heading independently and groups the results by seed. Neither
checkpoint selection nor certification reads the screen values.

| Keys | Meaning |
|---|---|
| `screen_v2_episodes` | The episodes judged, the evaluation's |
| `screen_v2_clean_count` | Those clean on every per-episode bar the screen applies |
| `screen_v2_clean_lcb` | The lower confidence bound on the clean fraction the gate certifies with (`binomial_lcb`) |
| `screen_v2_yaw0_bars_met` | 1 when the screen's decision passes, else 0 |
| `screen_v2_hop_or_fall_episodes` | Where the stage declares `max_hop_or_fall_episodes`: the episodes that hopped or fell |
| `screen_v2_fail_<criterion>_count` | Per criterion the gate counts (`horizon`, then each declared episode criterion): the episodes failing it; NaN for a criterion the screen skips (`min_foot_load_share_statue_ratio`), which it never judges |

The key set is fixed by the stage's declaration, and every key is NaN on an
evaluation the screen could not judge (a failed capture, an episode without
metrics). A skipped criterion keeps its key, but its count is NaN on every
evaluation: the gate's own tally starts it at 0, which would read as "no
episode failed it" when the screen never applied it (`progress.json` lists
it under `evaluation.screen_v2.skipped`). The `screen_v2_` prefix keeps
these diagnostics separate from the verdict. For example, a screen
records `screen_v2_clean_count`. The post-training gate reports
`stance_clean_count` for a judged panel. Per-criterion counts end in
`_count` so the posture readers cannot confuse them with a foot rail
that ends in `..._sole_cop_fore_aft`. TensorBoard files the screen
under `screen_v2/`, apart from `diagnostics/eval_gate_met`.

### The posture-drift advisory

On a stage that declares a fore-aft centre-of-pressure bar
(`max_sole_cop_fore_aft` or `max_foot_cop_fore_aft`), a warning line starting
`PostureDrift` appears in the training output (in the notebook, the training
cell's output) when that rail's `_over_bar_fraction` is at least 0.5 on 2
evaluations in a row. It names the rail, the fractions, the steps and each
foot's latest signed centre of pressure (+ toward the toe), and repeats at
most once per 10 evaluations while the drift lasts. It never stops or
changes training (`curriculum/posture_watch.py`). Three `[curriculum]` keys
tune it, like `baseline_warn_after_budget_fraction`, and enter no gate, task
or hyperparameter digest: `posture_drift_warn_over_bar_fraction` (0.5),
`posture_drift_warn_consecutive_evals` (2) and
`posture_drift_warn_repeat_evals` (10). No committed stage sets them.

Two evaluations in a row, not three, because two warn earlier, and on no
series that three would not warn on. Replayed on the T. rex physics-r10
screen's own whole-foot series (bar 0.80, one evaluation per 131,072 steps,
to 6.16M steps), two first warn on the drifting seeds 52 and 60 at 917,504
steps and never warn on seed 42 (through 6.03M). Three first warn on seed 52
at 2,359,296 steps, 1.44M steps later, and on seed 60 at 1,048,576, one
evaluation later. Over the 69 pad-rail series of 3M steps or more from the
earlier T. rex hold screens, every series two warn on, three warn on too,
1 to 10 evaluations later, and none warns under two only.

An evaluation with no full-horizon episode has a NaN over-bar fraction
(nothing measured the posture), and NaN ends the streak of drifting
evaluations. A seed whose evaluation episodes all fall therefore goes quiet
in this advisory exactly when it is worst. The falls still show in
`progress.json`'s `evaluation.falls` and in `gate_progress.npz`'s
`full_horizon_fraction`.

### The posture-trend advisory

`PostureDrift` warns once half the panel stands over a fore-aft bar. A line
starting `PostureTrend` (`PostureTrendWatchCallback`,
`curriculum/posture_watch.py`) reads earlier. On a stage that declares a
fore-aft centre-of-pressure bar, after every evaluation and for each such
rail, it takes:

- the rail's over-bar fraction;
- the mean over the feet of their signed per-foot centre of pressure
  (`<label>_sole_cop_fore_aft` for the pad rail, `<label>_foot_cop_fore_aft`
  for the whole-foot rail; + toward the toe);
- that mean's least-squares slope against the steps, in half-lengths per
  million steps, over the finite values among the last 5 evaluations (at
  least 3).

It prints one line when the last 2 evaluations both have an over-bar
fraction of 0.1 or more and the signed mean moves toward the edge it is on
(slope times mean above 0). The line names the rail, its fractions and
steps, the signed mean and its slope, and each foot's signed centre of
pressure, and says that training continues unchanged. It repeats at most
once per 10 evaluations, and a NaN fraction (no full-horizon episode) ends
the streak, as for `PostureDrift`. It is listed in `progress.json`'s
warnings (`source: "posture_trend"`). TensorBoard gets
`posture/<rail>_signed_mean` and `posture/<rail>_trend_per_mstep` at every
evaluation. It never stops or changes training.

Why 0.1: on the T. rex's 40-episode panel, 4 episodes of 40 over a bar
already fail the 37-of-40 bound on that rail alone. Four `[curriculum]`
keys tune it, registered and validated like the drift watch's, set by no
committed stage and in no digest: `posture_trend_warn_over_bar_fraction`
(0.1), `posture_trend_warn_consecutive_evals` (2),
`posture_trend_window_evals` (5, at least 3) and
`posture_trend_warn_repeat_evals` (10).

Replayed on the arm L screens' own series (10-episode evaluations every
131,072 steps; r9 on the pad rail to 6,291,456 steps, r10 on the
whole-foot rail to 11,927,552; the first four lines of each r10 series),
against `PostureDrift` at its defaults:

| Series | `PostureTrend` lines | `PostureDrift` lines |
|---|---|---|
| r9 arm L seed 60, pad rail | 4,325,376; 5,636,096 | 4,849,664 |
| r9 arm L seed 52, pad rail | 3,407,872 | none |
| r9 arm L seed 42, pad rail | 2,621,440; 4,063,232; 5,505,024 | none |
| r10 arm L seed 60, whole-foot rail | 393,216; 1,703,936; 3,014,656; 5,111,808 | 917,504; 2,228,224; 3,538,944; 4,849,664 |
| r10 arm L seed 52, whole-foot rail | 786,432; 2,097,152; 3,801,088; 5,111,808 | 917,504; 2,228,224; 3,538,944; 4,849,664 |
| r10 arm L seed 42, whole-foot rail | 655,360; 3,407,872; 4,718,592; 6,553,600 | none |

On r9 seed 60 the first line came at 4,325,376 steps, one evaluation into
the drift that lasted (from 4,194,304) and four evaluations before
`PostureDrift`. In these 10-episode series 0.1 is a single episode, so the
rule fires more readily there than it will on a 40-episode panel: it
printed on all six series, r10 seed 42 included, the one r10 seed that
passed `stance_quality/v2` at 6M. A `PostureTrend` line says "look at this
run's posture", not that the stage will fail.
`test_curriculum_posture_watch.py::TestTheReplays` holds the series and
pins these steps.

### Training curves

`figures/training_curves.png` separates evaluation return, mean episode
length and survival. The shaded bands show one population standard
deviation across episodes. The survival panel compares the observed share
of episodes that reached the scheduled horizon without termination to
`min_full_horizon_fraction` when configured. A 1,000-step episode that
ends in a fall on step 1,000 contributes its full length and zero survival.
The tilt and projected velocity panels use the training workers' rollouts.
Charts and the comparison CLI use the recording to identify the drift
reference. Without that evidence the reference stays unknown.

`training/evaluations.npz` records the horizon in `max_episode_steps`, the
control interval in `control_dt_s` and a `termination_causes` array aligned
with `results` and `ep_lengths`. A same-stage resume preserves these causes.
A blank cause or a placeholder such as `unknown`, `none` or `nan` leaves
survival and the fall count unavailable for that evaluation. An episode
length outside the scheduled range also leaves a gap. Training windows
retain their episode counts when a cause is missing and withhold the fall
rate. See [the measurement checks](RESULT_BUNDLES.md#checking-measurement-consistency)
for the matching CSV, plot and summary tests.

### The gate progress figure

When a stage ends, `generate_stage_artifacts` draws
`figures/gate_progress.png` from `gate_progress.npz`
(`visualization.plot_gate_progress`): one panel per group the file holds,
against millions of steps.

1. Mean reward and full-horizon fraction. A recorded command-free task
   also shows its model's zero-action baseline when available.
2. The signed per-foot pad and whole-foot centres of pressure, with each
   declared bar at plus and minus.
3. Each rail's over-bar fraction, with `PostureDrift`'s 0.5 and
   `PostureTrend`'s 0.1 dashed.
4. The screen's `screen_v2_clean_lcb` against the stage's
   `min_clean_hold_lcb`.
5. `com_fore_aft_mean_m` and `xcom_toe_margin_min_m`, with 0.
6. The leg DC, left minus right and mirror-even: commanded (`leg_dc_`,
   solid) and achieved (`leg_q_`, dashed).

It is drawn after the other figures in its own guard, so a failure costs
this figure only. To plot a hold while training, keep `provenance.json`
and the `stages/` folder together when downloading a run. From the
repository root, pass the stage directory to the script.

```bash
python -m environments.shared.scripts.plot_gate_progress RUN/stages/01_hold
```

It reads the bars from `config/stage_config.json` and writes
`gate_progress_<stage dir name>.png` in the current directory. Both the
default path and `--out` must be outside the input stage and every run
directory (a directory holding `provenance.json`), including other runs.
The check follows symbolic links. Verification rejects undeclared bundle
artifacts, and the run's `reports/` tree is reserved for automatic output.

### The command-tracking figures

A `command_tracking/v1` stage (decision D-D61) also gets two figures, drawn
after its verdict by `generate_stage_artifacts` and by the command-line
curriculum's judge (`stage_artifacts.write_command_tracking_figures`, which
never raises; each figure is in its own guard):

- `figures/command_tracking.png` (`visualization.plot_command_tracking`):
  one column per chart episode, the certification panel's first cruise
  episode and first stand episode, rolled again with their step rows into
  `command_tracking_trace.csv` (`reporting/command_tracking_trace.py`) on
  the pair the report scored. Each column draws commanded against achieved
  speed (along the requested heading, and planar), commanded against
  achieved yaw rate and the heading error (on a stand, the distance from the
  spawn), with the tolerances, the start of the window the gate judges and
  the settle deadline, and shades the steps the gate's per-step test holds.
  The column's title gives the episode's verdict from the report and says
  whether the re-rolled episode's record is the certified one. The bottom
  panel is the tracking fraction over training: `diagnostics.npz`'s
  `tracking_in_tolerance`, the training rollouts' mean of the environment's
  in-tolerance flag (`DiagnosticsCallback` records it, with
  `tracking_error_v`, `tracking_error_yaw` and `reward_tracking`, only for a
  run whose environment emits them), against the profile's tracking bar. It
  mixes both families and every step of a stochastic policy, so it shows the
  trend, not the gate's statistic. When the recorded task declares a cruise
  ramp, its window is shaded up to the last recorded rollout, so a run
  shorter than its ramp (a quick test) keeps the axis its data spans, and
  the label then says the ramp continues past the run. The reward
  decomposition of `locomotion_health.png` draws `reward_tracking`, the
  locomote stage's dominant term, beside the other terms on a live stage whose
  command config pays it (`tracking_weight` above 0), as a heavier black
  line: the other terms take tab10 colours by index, which wrap every ten
  terms, so the tracking term would otherwise share its colour and line
  style with an active term of the locomote stage. A command-free stage has no such series
  and draws what it drew before.
- `figures/command_gate_progress.png`
  (`visualization.plot_command_gate_progress`): the kind's gate-progress
  view. One panel per gated statistic (walk: the cruise survival and success
  bounds and the stand success fraction; follow: the survival and success
  bounds, and the paired difference when declared), each with every handoff
  candidate's value on the selection panel (`checkpoints/handoff_choice.json`;
  filled for a candidate that passed), in the order training saved them, the
  certified handoff's value on the certification panel as a star, and the
  bar; and a panel counting the certification episodes that failed each
  criterion, per family. The title states the stage's verdict, which can
  refuse a report that records a pass (a missing handoff choice, say); drawn
  without one it reads "report records PASS" (or FAIL).

The figures describe the judgement that drew them. The writer first removes
the trace and both figures an earlier judgement left, and draws nothing
when this judgement built no report (the panel could not be rolled, and the
gate failed closed). Both paths draw the two figures into a local staging
directory and copy them into `figures/` in the stage's media folder with `atomic_copy`:
the notebook's post-stage pipeline (`generate_stage_artifacts`) and the
command-line curriculum's post-training judge alike, so a runtime that dies
mid-draw leaves no half-written png on a Drive mount. The copy runs even
when a draw raises or is interrupted (Ctrl-C, a Colab interrupt), so the
writer first removes the failed figure's partial file. The trace stays in
the stage directory beside the verdict. Repair on a `run/v1` run reuses
the saved trace if available and never writes one. Each trace row carries
the checkpoint digest it was rolled on, and the tracking figure draws only
the rows of the report's handoff, so a trace of another pair never appears
as this one's. Neither the trace nor the figures affect the gate decision.

## Evaluation episodes: `eval_episodes.csv`

`gate_progress.npz` keeps one value per evaluation, a mean over its
episodes. The `training/` folder also holds `eval_episodes.csv`, one row per
evaluation episode (`StageAwareEvalCallback` with
`environments/shared/episode_ledger.py`), on every model. It is rewritten
atomically on the checkpoint cadence (in the calls a periodic checkpoint is
saved in, as `train_episodes.csv` is) and when training ends, an early or
gate stop included. The callback runs before the checkpoint's, so every row
up to a periodic checkpoint's step is on disk before a run can resume from
that checkpoint. After an interrupt that `train()` or the curriculum saves
(`save_on_interrupt`), `learn()` skips its end, so the trainer rewrites this
file, `train_episodes.csv` and `policy_probe.npz` itself, after the final
pair is saved (`train_base._flush_report_records`): a second Ctrl-C during
those rewrites cannot cost the final pair. Until 2026-11-24 it was
rewritten after every evaluation (the cost below); a crash now loses the
rows of the evaluations since the newest periodic checkpoint, the rows a
same-stage resume from that checkpoint drops anyway. So does an interrupt
in the notebook, which does not save one (`save_on_interrupt=False`): its
resume step drops those rows too, but a stage judged or backfilled from its
newest checkpoint instead of resumed lacks them in its training history.
Mid-run, the file on Drive lags the evaluations by up to one checkpoint
interval (100,000 steps on the notebook's cadence).
A same-stage resume in the original directory keeps the previous session's rows at or
before the resumed step. It does so where it seeds `gate_progress.npz`:
when the resume can seed the evaluation history from the stage's
`evaluations.npz`. When that file is missing, unreadable or holds another
panel size, this file, `train_episodes.csv` and `policy_probe.npz` start
again with the resumed session's rows. Each best-score tracker can carry a
score forward only if its checkpoint pair is available in the same directory.

<a id="resume-evidence"></a>

A same-stage PPO resume into a fresh directory continues the step counter
and schedule from the numbered policy and its own normalization state.
With the pair in its original stage and a complete best pair available,
the trainer seeds the evaluation history through the loaded step. It
copies each eligible `best_model` and `robust_best_model` ZIP together with
its own `_vecnorm.pkl`. Each score comes from the unique evaluation at the
saved policy's step. If the source recorded a handoff choice, both files
must also match the hashes it recorded for that candidate.

A missing, damaged, later or unverifiable pair leaves its slot open for
the next evaluation. An incompatible or missing evaluation record prevents
both imports. The source stays intact. Its final policy, numbered snapshots
and handoff decision stay in the source directory. The new choice compares
the available mean-best and robust-best pairs with the new final pair.

Floats are written in full
(`repr`), `nan` where not measured, and a column whose values the
evaluation could not align with its episodes reads empty.

| Columns | Meaning |
|---|---|
| `evaluation`, `timesteps`, `episode`, `env` | The evaluation's index and training step, the episode's index in it, and the evaluation env it ran on |
| `return`, `length`, `full_horizon`, `cause` | The episode's return and length (in `evaluations.npz`'s order), 1 when it reached the horizon, and how it ended: `truncated`, the env's `termination_reason`, or `terminated` |
| `screen_v2_clean`, `screen_v2_reasons` | Where the screen runs: 1 when the episode met every bar the screen applies, and the bars it failed, `;`-joined |
| `saturated_actuator`, `saturated_actuator_fraction`, `saturated_actuator_positive_share`, `saturated_actuator_ties`, `actuators_saturated` | Where the recorder runs: the actuator behind the episode's `max_actuator_saturation_fraction` and its sign. The name (text; empty when no actuator saturates or the window is unmeasured) of the actuator with the largest fraction of post-settle window steps at `\|action\| >= 0.99`, the lowest index on a tie; that fraction, the screen's metric bit for bit (the same window, threshold and NaN rule: 0 when nothing saturates, `nan` unmeasured); the share of its saturated steps commanded positive (1: all at +1, 0: all at -1; `nan` when none is named); the other actuators tied at that fraction; and the actuators with at least one saturated window step. Report only, in this file only |
| `settled_window_start_step`, `settled_saturated_actuator`, `settled_saturated_actuator_fraction`, `settled_saturated_actuator_positive_share`, `settled_saturated_actuator_ties`, `settled_actuators_saturated` | Only on a stage whose gate declares no settle window (locomote, follow_direction, recover: `settle_steps` 0, so the columns above include the reset transient): the same five over a report window that starts `eval_diagnostics.REPORT_SETTLE_S` (1 s) after the reset, and that start step. Report only, in this file only; no gate reads them, and the columns above keep their whole-episode values |
| `filtered_saturated_actuator`, `filtered_saturated_actuator_fraction` | On filtered models, the actuator with the largest share of window steps at `\|command\| >= 0.99` after filtering and that share. The recorder samples the normalized target after guidance and filtering, before scaling, delay and reset. The gate still reads the policy command. These report-only fields use the same window as the saturation block and stay unmeasured if the trace is missing or misaligned. Older ledgers replayed the filter directly on policy commands, which can overstate saturation for the guided Triceratops robot. |
| `spawn_stance_width_change_m`, `<label>_spawn_tilt_deg` | Where the recorder runs: at the episode's first substep, the largest change of a foot pair's horizontal distance from the home pose (m), and each box sole's tilt (degrees). In this file only |
| `<label>_sole_cop_fore_aft`, `<label>_sole_cop_fore_aft_gate`, `<label>_digit_share`, `<label>_foot_cop_fore_aft`, `<label>_foot_cop_fore_aft_gate`, `<label>_toe_margin_nm`, `<label>_sole_tilt_deg`, `<label>_sole_corner_lift_m` | Per foot, where it has them: the episode values whose full-horizon means `gate_progress.npz` holds |
| `max_sole_cop_fore_aft`, `max_foot_cop_fore_aft`, `max_sole_tilt_deg`, `max_sole_corner_lift_m` | The episode's maxima over the feet, the per-episode numbers the gate's rails read |
| The balance and force keys | The episode's own values of the keys in the balance table above, with `xcom_toe_lead_s` in place of its fall mean (NaN on an episode that did not fall) |
| `head_tip_height_mean_m`, `head_tip_height_min_m` | Where the recorder runs: the head tip's height over the post-settle window, its mean and minimum (m above the floor plane `z = 0`; a heightfield's local height is not subtracted). The model's `head_tip` site, else `snout_tip`, read at each control step's boundary substep, as the recorder reads the feet and the root: bit for bit the env's own `info["head_tip_z"]` on flat ground, one physics step before forward kinematics at the control boundary would read it (on stance3's walking parent, at most 3.8e-5 m per episode in the mean and 2.9e-4 m in the minimum on physics r9, 4.7e-6 m and 6.3e-5 m on r10; measured). In this file only |
| `neck_pitch_mean_deg`, `head_pitch_mean_deg` | Where the recorder runs: the window mean of the neck's pitch (the sum over its pitch hinges, `neck_pitch` or `neck_<n>_pitch`) and of the `head_pitch` or `occipital_pitch` hinge, each from its home keyframe angle and signed about the animal's leftward axis, so + pitches the head down (nose down), in degrees, at the control boundary. In this file only |
| `<label>_hip_roll_mean_deg`, `<label>_hip_roll_max_abs_deg` | Where the recorder runs, per foot: the window mean of its hip roll or abduction hinge from its home angle, signed so + is abduction (the foot away from the midline) on either side, so a mirror-symmetric posture reads the same on both legs; and the window maximum of its absolute angle from home, unsigned. Degrees. In this file only |
| The body columns | Where the recorder runs: the commands, tail and body posture, energy, drift and slip, and the four `MjData` extras of "The body columns" below. In this file only |

The per-digit load fields and the whole-foot CoP spread and frequency stay
in `gate_progress.npz` only. Before the floor duty and load columns were added,
a T. rex row had 76 columns and about
1.24 KB before the body columns (measured; the five saturating-actuator
columns add 13 bytes to a row that names no actuator and up to about 50 to
one that does, and the eight head posture and hip roll columns 148 to 157
bytes, measured on physics r10 rows of the walking parent and the statue);
the 118 body columns brought it to 194 columns and about 3 KB (below).
The two added columns per foot and one for imbalance increase this by
five columns on bipeds and nine on quadrupeds.

The saturating-actuator columns name what `max_actuator_saturation_fraction`
only flags: `gait.stance_metrics.saturated_actuator` reads the trace the
recorder already closed, through the reduction the metric itself uses, and
names the actuator from the evaluation env's model (`actuator[<index>]` when
it has no name). They are not `StanceEpisodeMetrics` fields, panel columns
or gate keys, and they never reach `gate_progress.npz`: no gate verdict,
reward, observation, action, termination, checkpoint selection or digest
reads them, and no name begins with `max_` or `min_` or ends in a per-foot
suffix, so no rail, foot or gate reader takes one up. A ledger written
before them lacks the columns (a resumed run's earlier rows read empty).

The head posture and hip roll columns read what the hold gate does not:
on T. rex physics r10 the walking parent of stance3 passed 37 of 40 clean
zero-shot with its head tip down from 1.24 to 0.61 m and its neck pitched
about +33 degrees (the CPU checks of 2026-10-25), and the left-right
offsets above stop at hip pitch, knee and ankle.
`gait.posture_telemetry.episode_posture_telemetry` reduces the trace the
recorder closed over the gate's window `[settle_steps, T)`; the recorder
captures the head-tip site for it (`record_sites`, one `site_xpos` read per
control step, behind `report_extensions`, so the in-suite inertness proof
covers it), and `PostureLayout.from_env` fixes each hinge's sign once at
the home keyframe on a scratch `MjData`. The columns are the same on every
model with the same feet, and what a model lacks reads `nan` for a fixed
reason: no head-tip site, no neck pitch hinge, no `head_pitch` hinge, or a
leg without a hip roll hinge. Where the recorder runs:

| Model | Head tip | Neck pitch | Head pitch | Hip roll |
|---|---|---|---|---|
| Tyrannosaurus rex | `head_tip` | `neck_pitch` | `head_pitch` | `r`, `l` |
| Compsognathus longipes (Anatomical) | `head_tip` | `neck_pitch` | `nan` (the head turns on the neck alone) | `r`, `l` |
| Compsognathus longipes (Robot) | `head_tip` | `nan` (no neck hinge) | `nan` | `r`, `l` (`right_hip_roll`, `left_hip_roll`) |
| Dibothrosuchus elaphros | `snout_tip` | `neck_pitch` | `head_pitch` | `fr`, `fl`, `rr`, `rl` |
| Velociraptor mongoliensis | `head_tip` | `neck_pitch` | `head_pitch` | `r`, `l` |
| Brachiosaurus altithorax | `head_tip` | `neck_1_pitch` through `neck_4_pitch` | `head_pitch` | `fr`, `fl`, `rr`, `rl` |
| Allosaurus fragilis | `head_tip` | `nan` | `nan` | `r`, `l` |
| Triceratops horridus (Anatomical) | `nan` | `neck_pitch` | `occipital_pitch` | Fore shoulder and hind hip abduction on both sides |
| Triceratops horridus (Robot) | `nan` | `neck_pitch` | `nan` | `nan` |

These posture columns appear only in the episode ledger. Like the
saturating-actuator columns, they are independent of the gate criteria.
On a resumed run, earlier rows without these measurements read empty.

### The body columns: commands, tail and body posture, energy, drift and slip, and four `MjData` extras

After the posture columns, each evaluation episode where the recorder
runs gets the body columns of `gait.body_telemetry.episode_body_telemetry`
(the maintainer's decisions of 2026-10-25 15:44 UTC, items (1) to (3), and
16:15 UTC, the four extras; the specification's defaults accepted). They
are reduced over the gate's window `[settle_steps, T)` from the trace the
recorder closed; a per-substep quantity is read at each of the
`frame_skip` substeps of those steps (the T. rex: 5 of 2 ms), a
boundary-sampled one at each control step's last substep, as the recorder
reads the root and the sites (the head rate, the angular momentum and the
base wrenches: within 3% of their all-substep RMS, and within 1% for the
wrench means, under K3's joint-space noise [measured on
`stance5_LTSB_s42` at 4,194,304, two episodes; within 0.5%
deterministic]). No MuJoCo sensor is added: everything is read
from `MjData` by the recorder's opt-in captures (`record_actuators`,
`record_slip`, `record_joint_limits`, `record_momentum`, `record_wrenches`,
`record_body_velocity`, and the tail tip in the one `record_sites` call
that also holds the head tip), which copy and never write, and run after
every other copy of the hook in a guard of their own, behind
`report_extensions` (so the in-suite inertness proof covers them). Like
the posture columns they are not panel columns, balance keys, gate inputs
or `progress.json` entries and never reach `gate_progress.npz`; two of
them (`window_displacement_m`, `window_yaw_change_deg`) carry
`StanceEpisodeMetrics` names on purpose, copied from the episode's own
screen metrics bit for bit. Units are SI, angles in degrees, commands in
action units; a column a model lacks reads `nan` on every episode for the
reason `BodyLayout.reasons` names, and the column set is fixed per model.
On the T. rex (names below are the T. rex's; 118 columns):

| Columns | What they hold |
|---|---|
| `<actuator>_command_mean` (15, model order) | (1a) The window mean of the deterministic command the policy sent (`EpisodeTrace.action`, clipped to [-1, 1]), + toward the actuator's `ctrlrange` upper end. It is the policy's command before the env's action filter: on the T. rex a 10 Hz first-order low-pass (`action_filter_cutoff_hz`) sits between it and `ctrl`, which leaves the window means within 0.001 [measured] but not the step-to-step change (below). Window-step weighted over an evaluation they are its `action_dc_per_actuator` (to 1e-12; tested in the suite and on the inertness proof's real run). NaN when a window step has no action |
| `actuators_at_rail`, `rail_actuators` | The actuators whose share of window steps at `|command| >= 0.99` exceeds 0.10 (the tail screen's tail-up flag), and their names, `;`-joined in model order, each suffixed `+` or `-` by the sign of most of its saturated steps (ties `+`) |
| `<actuator>_saturated_share` | Per actuator in model order, after the four summary columns: its share of window steps at `\|command\| >= 0.99` (`gait.reductions.saturated_shares`, the gate's per-actuator fraction, so the largest is `saturated_actuator_fraction` bit for bit), recorded below the 0.10 rail too |
| `actuators_parked`, `parked_actuators` | The actuators not at rail whose `|window mean| >= 0.60` (the tail screen's PARKED line), suffixed by the mean's sign. Descriptive classes, never a verdict (a clean holding state reads PARKED) |
| `tail_1_pitch_mean_deg`, `tail_1_yaw_mean_deg`, `tail_2_pitch_mean_deg`, `tail_3_pitch_mean_deg` | (1b) Per `tail_<n>_pitch` / `tail_<n>_yaw` hinge, actuated or passive: the window mean of its angle from home, signed once at the keyframe so + raises the tail tip (pitch) or moves it to the animal's left (yaw; the T. rex's `tail_1_yaw` reads with sign -1) |
| `tail_tip_chord_mean_deg`, `_min_deg`, `_max_deg` | The angle above horizontal of the chord from the tail's base (the first tail hinge's anchor, fixed in the root frame and carried by the recorded root pose) to the `tail_tip` site, + tip above base |
| `root_height_mean_m`, `root_height_min_m` | The root body's height above `z = 0` (the pelvis) |
| `root_pitch_min_deg`, `root_pitch_max_deg` | `balance_telemetry.heading_frames`' pitch (+ nose up), whose window mean is the balance group's `root_pitch_mean_deg` (a model without the balance group gets `root_pitch_mean_deg` here) |
| `root_roll_mean_deg`, `_min_deg`, `_max_deg` | `asin(R[2, 1])`: + left side up |
| `<group>_work_abs_j`, `_work_net_j`, `_power_peak_w`, `_torque_rms_nm`, `_torque_rms_frac`, `_command_delta_rms` for `legs`, `tail`, `neck_head` | (2) From each substep's `actuator_force` F and `actuator_velocity` v (the actuator's mechanical power F v for any transmission): the absolute work `sum |F v| dt` and the net work `sum F v dt` (+ the actuators deliver energy; positive and negative work are (abs ± net) / 2), the largest substep sum of `|F v|`, RMS delivered hinge torque `sqrt(mean((gear × F)^2))` in N·m (NaN if any drive in the group lacks an unambiguous direct hinge torque), RMS `F / limit` using the active side of each force-limited actuator, and the RMS step-to-step command change (of the policy's command, as `action_delta` reads it: under K3's joint-space noise about 3 times the change `ctrl` sees after the T. rex's low-pass [measured: 0.28 against 0.087 on `stance5_LTSB_s42` at 4,194,304]) `legs`: the actuators on the chains from the root to each foot's reference site; `tail`: joints `tail_*`; `neck_head`: `neck*`, `head*`, `jaw*`; an `other` group joins only on a model with an actuator outside them |
| `action_delta_mean` | Mean of `sum_i (a_t,i - a_t-1,i)^2` over adjacent post-settle command pairs. Weight each episode by its pair count `max(0, length - settle_steps - 1)` to reproduce `gate_progress.npz`’s `action_delta`. |
| `<foot>_leg_work_abs_j` | The absolute work of the actuators on that foot's chain (a mirror pair) |
| `window_displacement_m`, `window_yaw_change_deg` | (3) Copied from the episode's `StanceEpisodeMetrics` (the screen's), bit for bit |
| `window_displacement_fore_aft_m`, `window_displacement_lateral_m` | That displacement in the heading frame at the window's start: + forward, + left; their hypot is the displacement |
| `window_path_length_m`, `window_yaw_change_signed_deg` | The root's horizontal path over the window (sway the net displacement hides), and the yaw change, + turning left (its absolute value is `window_yaw_change_deg` bit for bit) |
| `<foot>_slip_m`, `<foot>_slip_speed_max_mps` | The distance the loaded foot's contact points slide on the floor: per substep, the floor-force-weighted tangential speed of the limb's floor contacts from `efc_vel`'s two tangential rows (the material points' relative velocity, exact under the elliptic cone; NaN with the reason under a pyramidal one), integrated over the substeps the limb carries more than `CONTACT_THRESHOLD_N`; and its largest substep value (NaN on a foot never loaded) |
| `<foot>_site_travel_m` | The reference site's net horizontal travel over the window; the largest over the feet is `max_foot_slide_m` bit for bit |
| `<joint>_stop_share`, `<joint>_stop_torque_mean_nm` (12 joints: the 4 tail hinges, the 8 leg joints) | (g) For each limited tail hinge and leg joint: the share of window substeps on which its limit constraint pushes, and the window mean of that constraint's torque about the joint's own axis (0 off the stop; + toward the upper end of its range, so + is the joint resting on its LOWER stop, and on the T. rex tail pitch hinges + holds the tail tip up). Signed on each joint's own axis, not the posture columns' conventions: on the T. rex +q moves the foot to the animal's left on both hip rolls [measured by perturbation at the keyframe], so a mirror-symmetric pair on its two abduction stops reads opposite signs, and `tail_1_yaw`'s + is the stop pushing the tip to the right (the joint on its tip-left stop), while `tail_1_yaw_mean_deg` reads + tip left. Commanded to the rail is the commands' column; carrying load on the mechanical stop is this one |
| `com_toe_margin_min_m`, `_mean_m`, `com_heel_margin_min_m`, `_mean_m`, `capture_toe_margin_min_m`, `_mean_m`, `capture_heel_margin_min_m`, `_mean_m` | (h) On feet that declare a support span: the centre of mass's and the capture point's (`c + v / sqrt(g / h)`, v the centroidal linear momentum over the mass at the boundary substep) margins to the toe and heel lines along the heading, + inside, the lines as the balance group's `xcom_*` margins take them (those difference the boundary CoM samples instead). So `capture_toe_margin_min_m`, `capture_toe_margin_mean_m` and `capture_heel_margin_min_m` are the same capture point as `xcom_toe_margin_min_m`, `xcom_toe_margin_mean_m` and `xcom_heel_margin_min_m` up to the CoM velocity's estimate (the momentum here, a 10 ms backward difference there): per episode they differ by at most 0.05 mm standing, about 1 mm under K3's joint-space noise and up to 6 mm in a fall [measured on the r10 statue, its falls and the r9 checkpoint `stance5_LTSB_s42` at 4,194,304]; `capture_heel_margin_mean_m` has no balance-group twin |
| `angular_momentum_<pitch|roll|yaw>_rms_nms`, `_max_abs_nms` | The angular momentum about the centre of mass (summed from each body's `cinert` and `cvel`, as `mj_subtreeVel` sums it) about the heading frame's leftward, forward and vertical axes, N m s |
| `tail_base_*`, `neck_base_*`: `force_down_mean_n`, `pitch_moment_mean_nm`, `pitch_moment_std_nm`, `roll_moment_mean_nm`, `yaw_moment_mean_nm` | (c, d) The wrench the tail (the neck with the head) exerts on its parent body, from `cfrc_int` moved to the base joint's anchor (`tail_1_pitch`, `neck_pitch`): the load it hangs on the parent (+ down), and its moments in the heading frame, + pitching the parent nose up, + rolling it left side up, + turning it left |
| `head_angular_rate_rms_dps`, `head_pitch_rate_rms_dps`, `head_roll_rate_rms_dps`, `head_yaw_rate_rms_dps` | (a) The RMS of the head body's angular velocity (the head-tip site's body, `cvel`'s rotation, world frame) and of its components about the heading frame's axes, deg/s: head stabilisation beside the head posture columns |

The current Hold models have the following actuator groups and body
measurements. The final column lists values unavailable from each model's
layout. A short episode may also end before the measurement window starts.

| Model | Groups (legs/tail/neck_head) | Tail hinges | Stops | Bases | Head body | Reads `nan` |
|---|---|---|---|---|---|---|
| Tyrannosaurus rex | 8 / 4 / 3 | 4 | 12 | `tail_1_pitch`, `neck_pitch` | `skull` | nothing |
| Compsognathus longipes (Anatomical) | 10 / 2 / 2 | 5 | 15 | `tail_1_pitch`, `neck_pitch` | `skull` | the eight margins (no foot declares a support span) |
| Compsognathus longipes (Robot) | 12 / 0 / 0 | 0 | 12 | none | `fixed_head` | the tail and neck_head groups, the chord, the margins, both bases (no tail or neck joint) |
| Dibothrosuchus elaphros | 20 / 4 / 3 | 5 | 25 | `tail_1_pitch`, `neck_pitch` | `skull` | the eight margins |
| Velociraptor mongoliensis | 8 / 4 / 3 (+2 other) | 4 | 12 | `tail_1_pitch`, `neck_pitch` | `skull` | the eight margins |
| Brachiosaurus altithorax | 20 / 4 / 6 | 5 | 25 | `tail_1_pitch`, `neck_1_pitch` | `head` | the eight margins |
| Allosaurus fragilis | 10 / 0 / 0 | 0 | 10 | `tail_base_yaw` | `head` | tail and neck_head groups, chord, margins, neck base |
| Triceratops horridus (Anatomical) | 16 / 6 / 4 | 0 | 22 | `tail_1_yaw`, `neck_yaw` | none | torque fractions, tail hinge angles, chord, margins, slip and head rates |
| Triceratops horridus (Robot) | 12 / 0 / 0 | 0 | 16 | `tail_yaw`, `neck_pitch` | none | tail and neck_head groups, chord, margins and head rates |

Validated against independent calculations on the r10 statue (zero
command, and the K3 joint-space noise with `sigma_s70_s80.json`'s seed-70
vector) and on the r9 checkpoint `stance5_LTSB_s42` 4,194,304 (on an r9
tree with this code; deterministic, joint-space and own-sigma noise),
seeds 3042 and 3043, 1000-step episodes [measured]: a wrapper of
`mj_step` copied `env.data` before each substep into a scratch `MjData`
and recomputed every column there with MuJoCo's own functions and plain
loops (the actuator law for the force, `mj_contactForce` and the foot
geom's material-point velocity from `mj_objectVelocity` for the slip,
`efc_J` times `efc_force` for the stops, `mj_subtreeVel` for the momentum,
`mj_rnePostConstraint` for the wrenches, `mj_objectVelocity` for the head):
all 116 numeric columns agree to at most 2.3e-14 absolute on all ten
episodes; the copied drift columns, the per-foot travel's maximum and
`|signed yaw|` are bit for bit the screen's. A Newton-Euler free-body check
of each base subtree (finite-differenced momentum and angular momentum
about its own centre of mass, contact wrenches, gravity) agrees with
`cfrc_int` to 4e-4 N and 3e-4 N m in the mean on the statue and within
0.42 N (of 154) and 0.18 N m under joint noise; standing still, the tail
base carries 153.06 N (its 15.6 kg) at +73.3 N m nose up and the neck base
134.38 N (13.7 kg) at -42.79 N m, `TyrannosaurusRexEnv`'s own 42.85 N m
neck gravity torque. Figures: the r9 checkpoint (deterministic) holds
`tail_1_pitch` on its lower stop for the whole window
(`tail_1_pitch_stop_share` 1.0, +28.96 and +28.73 N m), its chord at
-20.3 and -20.8 deg, legs abs work 1.22 and 1.94 J and slip 7.3 to 8.7 mm
per foot; under the K3 joint noise the legs do 1,155 and 1,094 J and the
feet slip 0.19 to 0.21 m against 0.013 to 0.020 m of net travel; the r10
statue's tail joints sit within 0.02 deg of home, its chord +0.09 and
+0.16 deg, its tail torque RMS 0.06 and 0.19 N m (the springs carry the
tail) and its slip 4.7 to 5.0 mm.

Cost [measured, a loaded 4-vCPU host]: the captures and reductions cost
about 67 ms per 1000-step T. rex statue episode, measured in place (4.4%
of the branch's median recorder episode of 1.51 s); interleaved A/B
episodes (20 pairs on the statue, 16 with the r9 checkpoint's
deterministic policy, whose episode costs 2.09 s) differ by a median of
+2.3% and +6.0%, within a noise of about 20% per episode, and the in-place
attribution on the policy's episodes is 100 ms (4.8%): inside the
specification's +10%. The columns add about 1.6 to 2.0 KB to a row
[measured: 1.59 to 1.88 KB on the r10 statue and K3 joint-noise episodes,
whose many exact zeros print short, and 1.95 to 1.97 KB on the inertness
proof's trained toy policy, whose rows are 3.19 to 3.23 KB], so a T. rex
row is about 3.2 KB: the file of a 12M hold run at main's default cadence
(9,600 rows) ends at about 31 MB and its rewrites at every evaluation wrote
about 3.7 GB to Drive over the run; at the first r10 round's draft cadence
(10 episodes every 131,072 steps, 910 rows) about 2.9 MB and 135 MB
[inferred from the measured rows; a synthetic 910-row ledger measures
2.94 MB]. Since 2026-11-24 the file is rewritten on the checkpoint cadence
instead, every 100,000 steps on the notebook's cadence against an
evaluation every 50,000, which halves that total to about 1.9 GB [inferred:
the same rows over half as many rewrites]. Since 2026-11-28 the evaluation is
every 100,000 steps too (decision D-D79 (4)): half the rows over the same
rewrites, 4,800 rows and about 15 MB at the end, about 0.9 GB written for 12M
steps [inferred: 3.2 KB a row, 40 rows an evaluation, 120 rewrites].

### Hold over one second

A leg can stay in contact while carrying very little weight. Look for a brief
shift by comparing `foot_load_share_sliding_min` with the same model's quiet
stance. On quadrupeds, check all four shares for diagonal shifts that an
even left/right split can hide. On box pads, check the loaded fraction
before interpreting a high CoP score as a shift toward the toe or heel.

The [reducer](../environments/shared/gait/hold_windows.py) reads the recorded
floor forces and commands after settling. It moves a full one-second window by one control
step at a time, including the last possible start. Times are in seconds from
the end of settling. Ties use the earliest start, then the first leg in the
recorded order. Bipeds use `r` and `l` for right and left.
Quadrupeds use `fr`, `fl`, `rr` and `rl` for front right, front left,
rear right and rear left.

| Field | How to read it |
|---|---|
| `foot_load_share_sliding_min`, `lightest_foot_sliding`, `lightest_foot_start_s` | Lowest share of total leg load, which leg and when that second began. Each share divides the leg's summed normal forces by the sum across all legs in the same second. A fully airborne second has zero shares and an empty leg label. |
| `<leg>_lightest_window_share` | Each leg's share in that same second. |
| `<leg>_load_share_sliding_min` | Each leg's own minimum. These can occur at different times. |
| `lightest_window_mean_force_n`, `lightest_window_all_feet_support` | Mean combined leg load in newtons and fraction of steps with all legs down in the weakest second. |
| `action_alternating_rms` | Largest one-second amplitude of commands alternating every step, in normalized action units before filtering. The RMS across actuators reads 0.2 when every channel alternates between ±0.2. This measures 25 Hz at 50 Hz control and 50 Hz at 100 Hz control. |
| `action_25hz_rms` | Peak one-second amplitude of the original 25 Hz pattern at either control rate. At 100 Hz, the even and odd commands each give a 50 Hz stream. Their RMS combines both phases. |
| `front_load_imbalance_sliding_max`, `rear_load_imbalance_sliding_max` | For each quadruped pair, the largest absolute difference between the two summed loads divided by their sum. Zero means equal loading and one means a single leg carried the pair. Windows with neither leg loaded have no defined split. |
| `sole_cop_fore_aft_sliding_max`, `worst_sole_sliding`, `worst_sole_start_s` | On box pads only, the highest one-second mean absolute fore-aft centre of pressure in pad half-lengths, its foot and start time. This window can differ from the weakest load window. As in the existing pressure check, an unloaded step scores one. |
| `worst_sole_loaded_fraction`, `worst_sole_signed_cop_fore_aft` | Fraction of that pressure window with a loaded pad and signed mean over loaded steps only, positive toward the toe. No loaded steps leaves the signed mean unavailable. Only Dibothrosuchus has box pads among the current quadrupeds. |

These fields follow the body columns in `training/eval_episodes.csv` and the
existing evidence columns in `evaluation/hold_heading_panel_selected.csv`.
The matching JSON episode has a `biped_hold` or `quadruped_hold` object. The heading summary
uses policy rows only. A short episode with less than a second after settling
has no window. Unmeasured numbers are NaN in new CSV rows and null in JSON.
A same-stage resume leaves the new cells blank on earlier rows.

The existing whole-hold criterion and fixed-block `min_foot_load_share_windowed`
keep their definitions. The sliding measurements do not affect rewards,
checkpoint selection, advancement or certification.
The [biped](investigations/BIPED_HOLD_2026_12.md#brief-load-and-pressure-shifts)
and [quadruped](investigations/QUADRUPED_HOLD_2026_12.md#brief-weight-shifts) examples
show why a single cutoff across models would be misleading.

## Training episodes: `train_episodes.csv` and the rollout counts

The evaluation episodes are the deterministic policy's. The falls a
hold run learns from are its training episodes: 15 to 17% of one T. rex
seed's training episodes ended early at 4.7 to 5.2M steps while its
evaluations stood. `TrainingEpisodeLedgerCallback`
(`environments/shared/rollout_ledger.py`) writes one row per training
episode to `train_episodes.csv`, on every model trained by `train()` or
the command-line curriculum:

| Columns | Meaning |
|---|---|
| `timesteps`, `env`, `length`, `return`, `cause` | The run's step count when the episode ended, its training env, Monitor's length and return, and how it ended, as in `eval_episodes.csv` |
| `com_fore_aft_mean_m`, `root_pitch_mean_deg` | The evaluation keys' definitions, over the post-settle window |
| `com_fore_aft_last_m`, `root_pitch_last_deg` | The same at the last reading before the episode ended |
| `actuator_force_limited_fraction` | The evaluation key's definition (one function serves both), over the window |
| `<label>_touch_share_pad`, `<label>_touch_share_<stem>`, `<label>_touch_share_digits` | On a foot with a sole, one touch sensor on the sole's body and at least one on a hinged digit (the T. rex: `toe_d2`, `toe_d3` and `toe_d4`): each sensor's share of the foot's summed touch readings over the window, and the digits' sum. Measured against floor truth, these four shares predict the whole-foot centre of pressure with R² 0.91. No other model has such a foot |

When an env reports `done` it has already reset, so its data belong to the
next episode: the terminal state is never read, and the window is the
post-step readings past `settle_steps`, the terminal one excluded. An
episode that ends inside the settle window has NaN means and finite last
values. Per step the callback only copies raw `mjData` reads of the envs
that are not done (the root's CoM and orientation, the feet's reference
sites, those touch sensors and the actuator forces); the frames and
reductions run once per episode. A `SubprocVecEnv`'s envs live in other
processes: their rows keep the outcome columns and read NaN in the rest
(one warning). A failure costs that env's episode (NaN, one warning), never
the run. The file is rewritten on the checkpoint cadence (in the calls a
periodic checkpoint is saved in), at training end and, since 2026-11-24,
after the final save of an interrupt the trainer saves (as
`eval_episodes.csv` is), and a same-stage resume keeps the previous
session's rows at or before the resumed step.
On four T. rex envs the per-step copies cost 44 to 48 µs per vector step
in a micro-benchmark, against a 4.8 to 5.2 ms physics step (about 0.9%);
the short T. rex proof run clocked the whole callback, row closes and
checkpoint-cadence writes included, at about 59 µs per vector step (0.85 s
over 14,336 vector steps, about 1.2% of the physics step), with the main
run beside it on the same machine. TensorBoard gets, per
rollout, over the episodes that ended in it: `rollout_balance/episodes`,
`falls`, `com_fore_aft_mean_m`, `com_fore_aft_last_falls_m` and
`force_limited_fraction_falls`.

The rollout balance ledger counts every termination before timeout as a
fall. Read its `cause` column or `rollout_term_count_<reason>` to distinguish
early successes in historical runs. With live Allosaurus commands,
`course_complete` marks the first supported crossing and the episode
continues. A subsequent fall cancels episode success. The event count
still records the crossing. Use the command panel to assess cruise tracking,
since a correctly paced slow cruise can finish short of the course line.

Each rollout reward contribution in `diagnostics.npz` and TensorBoard uses
the full step count. For example, a neck reward of 0.25 paid on 15% of steps
contributes 0.0375 per step. A term absent for an entire rollout after it
was active contributes zero. Never-observed terms remain NaN, and sensor
means use only observations. On an unsuccessful termination,
`reward_termination` records the residual between the raw environment
reward and all reported components, normally the fall penalty. This is
an accounting change. The learner receives the same rewards. A resumed
run retains older rows with their original averaging convention.

Reward charts use the stage's declared weights, including stop overrides.
When a weight is implicit, a finite nonzero recording makes the component
visible. For example, Allosaurus pays a fixed posture reward and inherits
its Hold alive bonus from the environment constructor.

### Comparing rollouts and optimizer updates

In `diagnostics.npz`, `timesteps` records rollout ends. Each
`rollout_episodes` value counts all completed episodes in the rollout.
`rollout_falls` excludes time limits, successful course completions and
terrain exits. Both counts also appear under `terminations/` in TensorBoard.
Rollouts with terminal events contribute a row to `term_timesteps`, with
`rollout_term_count_<reason>` counts and `term_<reason>` fractions.
Time limits alone contribute no terminal event.

The stage chart pools the counts across the stage. The comparison script
uses the same calculation over the last fifth of the span between the first
and last recorded rollout ends. It selects events by rollout end step.
For example, one tilt followed by 99 other terminal events gives a tilt
share of 1%. A measured window with no events has no share. An older file
holding only fractions lacks the counts needed to calculate a pooled share.

Each `algo_timesteps` row gives the rollout end step that supplied an
optimizer update. The callback reads SB3's `train/*` scalars after training
on that rollout, including the last update, and records `algo_post_update=1`.
`algo_grad_norm` is the clipped PPO gradient norm. Older rows without the
marker can be one rollout late, with the last update missing.

On a same-stage resume, `DiagnosticsCallback.seed_prior_diagnostics` keeps
rows through the checkpoint's step on each clock. A periodic checkpoint
can precede the update at that step. If its optimizer counter is lower,
the resumed history excludes that update. Missing series on prior rows
read NaN, including unmeasured counts. Before its first rewrite a session
copies the prior file to `diagnostics.prior_<UTC>.npz`. Figures and
`scripts/compare_run_diagnostics.py` read only `diagnostics.npz`.

In the comparison, the last screen comes from `evaluations.npz`. Horizon
reach counts episodes that lasted the scheduled number of control steps.
Survival additionally requires a time limit without termination. A fall
on the last step contributes only to horizon reach. The comparison gives
the observed counts and episode denominator, and converts steps to seconds
when the recorded control interval is available. Missing or conflicting
horizons leave both shares unavailable. Missing end causes leave survival
unavailable. These screens do not measure the final checkpoint's post-training
performance or certify it.

`diagnostics.npz` also gains `reward_action_jerk`, the action-jerk reward
term every hold stage pays (`action_jerk_weight`): the env emitted it,
but nothing recorded it. It reaches TensorBoard
(`diagnostics/reward_action_jerk`) and the post-training results CSV
(`eval_reward_action_jerk`) as the other reward terms do.
`diagnostics.npz` also gains `action_saturated_high_share` and
`action_saturated_low_share`, each (rollouts, actuators) with rows aligned
with `timesteps`: per training rollout, each actuator's share of SB3's
sampled actions (`self.locals["actions"]`) at `>= +0.99` and `<= -0.99`
(`SATURATION_ABS`, the gate's threshold). They are written for every model
and both algorithms, so a run with no `policy_probe.npz` (SAC) or whose
probe built no state bank still records per-actuator training saturation.
Under PPO a row is one rollout buffer of Gaussian samples before the clip;
under SAC a row is one `train_freq` block of tanh-squashed samples, so
"pre-clip" does not apply there. A resume keeps the prior file's rows (a
prior file without them reads NaN rows). The names avoid the `rollout_`,
`term_` and `algo_` prefixes other readers enumerate.

## The policy probe: `policy_probe.npz`

TensorBoard's `train/std` is the exploration noise averaged over the
actuators; on the r9 arm L runs it hid a 9- to 13-fold spread between
them. Nothing recorded what the policy does at a known posture as it
trains, or what its critic makes of a lean. `PolicyProbeCallback`
(`environments/shared/policy_probe.py`) records, at the end of every PPO
rollout (so for the policy that collected it, before `train()` updates
it), the policy's state and its outputs on a fixed bank of states.

The bank specifies ten states (`policy_probe.BANK_SPEC`) of the stage's own
env, on reset seeds 3042 and 3043: the settled statue at step 199, the
statue at step 599, mirror-symmetric ankle leans of +0.03 and -0.03 action
units (ramped over steps 200 to 300, then held) at step 599, and a -0.05
lean at step 400. The lean is applied as `sign × x` to each side of every
sagittal ankle pair, with each side's leftward-axis sign, so it is the same
posture on every model. The bank is built once per session on a separate env
instance that nothing else steps, with a horizon of its own (the stage's, or
601 steps if that is longer), so a short stage horizon truncates no row
before its kept step. A row whose episode ends at or before its kept step is
dropped, with one warning naming every dropped row; a scalar that compares
with it averages the seeds whose rows remain and reads NaN (`null` in
`progress.json`) when none does. A guard snapshots and restores the global
random generators around the build, which draws from none of them. The
build costs about 5.6 s per session on the T. rex. SAC gets no bank and no
rows.

Since T. rex physics r12 (`configs/plant_versions.toml` note 24) the
T. rex's bank holds nine of the ten states, on its hold and recover
stages alike: the +0.03 lean, a backward lean of the shank, falls on seed
3043 at step 515, before its kept step 599, so that row is dropped. It held
on r11; the r12 statue, its skull's 0.2 kg bite box gone, stands 4.6 mm
further back, and a +0.025 lean holds on seeds 3042 to 3045. The bank's
specification stays as it is: a dropped row is what the probe is built to
tolerate, and the T. rex's scalars that compare with the +0.03 lean average
the seed-3042 row alone (measured 2026-11-23; both Compsognathus banks hold
all ten).

On a stage with scheduled pushes (a recover stage's
`perturbation_capture_velocity_multiple`), the bank env runs with the
pushes off (`policy_probe.bank_env_kwargs`): a push topples the statue and
the leans before their kept steps. With the pushes on, the T. rex recover
stage kept 4 of the 10 states (no `statue` row) and the anatomical
Compsognathus recover stage 6, measured on the T. rex's physics r11 and
the push schedules of that date. Note 24 moved both schedules (the reset
draws fewer numbers before them): on the current plants the same build
keeps 5 of the 10 on the T. rex (neither `statue` row), all 10 on the
anatomical Compsognathus and 9 on the robot (measured 2026-11-23). With the
multiple at 0 the env's reset draws exactly what a push-free reset of the
same seed draws, and the observation does not depend on it. On a stage
that sets the opt-in observation noise's `observation_noise_eval`, the bank
env holds it false too: the bank env is never a trainer's rollout env, so
its states are the clean observations.

Per update the probe reads parameters and runs `torch.no_grad()` forward
passes of the constant bank: no sampling, no gradient, and no parameter,
optimizer, buffer or training-mode change. It cost 1.6 to 2.3 ms per update
on the T. rex. The file is rewritten atomically on the checkpoint cadence,
at training end and after the final save of an interrupt the trainer saves
(as `eval_episodes.csv` is). A same-stage resume keeps the previous session's rows
at or before the resumed step when its bank equals this session's (the
labels, seeds, steps, offsets and raw observations); otherwise it drops
them with one warning.

The probe also reads the rollout itself. SB3 clips a sampled action to the
action bounds only at `env.step`; the rollout buffer keeps the unclipped
sample and its log-probability, and PPO trains on those. Deterministic play
acts on the policy's mean, clipped. The two can sit on opposite sides of a
bound: in a scratch T. rex experiment `tail_3_pitch_act`'s mean was beyond
+1 on 2.5% and 27.5% of the training rows of two arms, while deterministic
rollouts held it beyond +1 on 21 to 46% of their window steps, and nothing
recorded the training side. So at each rollout's end the probe also counts,
per actuator, over every row of the buffer that update trains on
(`n_steps × n_envs`, 8,192 on the T. rex hold stage): the samples above the high
bound and below the low one (the ones `env.step` clipped), the samples at
`|clip(a)| >= 0.99` (the gate's saturation threshold), and, from one
`torch.no_grad()` forward pass of the buffer's observations through the
policy's distribution (`get_distribution(obs).mode()`, the bank's pass;
float32, at most 16,384 rows at a time), the means beyond each bound and the
means' average, median and 95th percentile. The buffer's observations are
the normalized ones the policy acted on, so these means are the ones the
samples were drawn around, to float32 rounding (on a T. rex hold run the
batched pass differed from the per-step ones by about 1e-7, and every
share was equal). It reads the buffer and draws nothing; on the T. rex
hold config (4 envs, `n_steps` 2048, `[512, 256]`, one CPU thread) it
added 41 to 46 ms per rollout, about 0.25% of the 13 to 15 s collection
and 3.5 to 3.7 s update of that rollout (the bank's passes took 1.2 to
1.4 ms of the row). A buffer of dict observations or a non-`Box` action
space reads NaN, with one warning, and a pass that fails costs the row's
`rollout_*` arrays only (NaN, with one warning), never the rest of it.

| Key | Shape | Meaning |
|---|---|---|
| `update_timesteps` | (U,) | The step count at each rollout's end |
| `std_per_actuator` | (U, actuators) | The exploration standard deviation, `exp(log_std)` |
| `obs_rms_mean`, `obs_rms_var`, `obs_rms_count`, `ret_rms_var` | (U, observations), (U,) | VecNormalize's statistics (NaN without VecNormalize) |
| `ent_coef`, `learning_rate` | (U,) | The entropy coefficient and the learning rate the coming `train()` applies (the rate from SB3's own schedule, not the optimizer's current value, which is the previous update's) |
| `bank_value_now`, `bank_value_frozen` | (U, B) | The critic's value at each bank state, under the current observation normalization and under the one frozen at the session's start, so that a change of value can be told apart from a change of the normalizer |
| `bank_action_now`, `bank_action_frozen` | (U, B, actuators) | The deterministic mean action at each bank state, under both normalizations, before clipping |
| `frozen_reference_timesteps` | (U,) | The step the frozen statistics were taken at (the session's start) |
| `rollout_rows` | (U,) | The buffer rows the `rollout_*` arrays were read over (`n_steps × n_envs`; 0 for a row kept on a resume from a file written before them) |
| `rollout_action_clip_high_share`, `rollout_action_clip_low_share` | (U, actuators) | The share of the rollout's sampled actions above the action space's high bound and below its low one: the samples `env.step` clipped |
| `rollout_action_saturated_share` | (U, actuators) | The share of the clipped samples at `\|a\| >= 0.99` (`SATURATION_ABS`, the gate's threshold) |
| `rollout_mu_beyond_high_share`, `rollout_mu_beyond_low_share` | (U, actuators) | The share of the policy's mean actions at the buffer's observations above the high bound and below the low one |
| `rollout_mu_mean`, `rollout_mu_q50`, `rollout_mu_q95` | (U, actuators) | Those means' average, median and 95th percentile, before clipping |
| `frozen_obs_mean`, `frozen_obs_var` | (observations,) | The frozen statistics |
| `bank_raw_obs` | (B, observations) | The bank's observations, before normalization |
| `bank_labels`, `bank_seeds`, `bank_steps`, `bank_ankle_offset`, `bank_com_fore_aft_m` | (B,) | The bank: each state's label, reset seed, step, lean, and its CoM ahead of the feet (m) |
| `bank_horizon`, `bank_build_seconds` | () | The bank env's horizon and the build's wall time |
| `ankle_actuators`, `ankle_signs` | (P, 2) | Each ankle pair's left and right actuators and leftward-axis signs: see the probe ankle pairs in “Which model records what” |

The per-update arrays are float32, but the step counts and `rollout_rows`
(int64) and `obs_rms_count` (float64): about 2.4 KB per update on the
T. rex of policy interface r16 (15 actuators, 63 observations, 10 states; 0.5 KB of it the
`rollout_*` arrays), about 3.5 MB over the 1,465 updates of a 12M run. A
same-stage resume from a file written before the `rollout_*` arrays keeps
its rows, with 0 rows and NaN there. TensorBoard gets, at every update and
never on the console:

| Tag | Meaning |
|---|---|
| `policy_probe/std_min`, `std_max`, `std_max_over_min` | The spread of the per-actuator exploration noise that the mean `train/std` hides |
| `policy_probe/ent_coef` | The entropy coefficient the next `train()` uses, logged nowhere else |
| `policy_probe/obs_var_min`, `obs_var_max` | The normalizer's per-dimension extremes |
| `policy_probe/value_statue` | The critic's value at the two `statue` states |
| `policy_probe/value_ankle_plus_minus_statue`, `value_ankle_minus_minus_statue`, `value_ankle_minus_0.05_minus_statue` | Each lean's value less the statue's on the same seed, averaged over the seeds |
| `policy_probe/value_normalization_shift_statue` | The statue's value under the current normalization less its value under the frozen one (on a fresh normalizer, against the initial statistics: see below) |
| `policy_probe/statue_ankle_action_mean` | The mirror-even ankle action at the statue states, averaged over the ankle pairs |
| `policy_probe/ankle_gain_per_m` | The difference of the mirror-even ankle action between the +0.03 and -0.03 leans over the difference of their CoM positions, averaged over the seeds: the deterministic policy's ankle feedback gain to a CoM lean, in action units per metre |
| `policy_probe/rollout_action_clip_share_max`, `rollout_mu_beyond_share_max` | The rollout's largest per-actuator share of clipped samples, and of means beyond a bound, each actuator's two bounds summed |
| `policy_probe/rollout_action_saturated_share_max` | The rollout's largest per-actuator share of clipped samples at `\|a\| >= 0.99` |

The frozen statistics are VecNormalize's at the session's start. On a
stage that loads a normalizer (a later stage, or a resume) they are that
normalizer's. On a stage that starts with a fresh one they hold only the
initial reset observations (a count of about the number of envs), so some
variances are tiny and the frozen reference is near-degenerate: on the
short T. rex proof run the smallest frozen variance was 2.5e-5 (median
7.5e-4), 1.4% of the bank's inputs clipped at ±10 under it and none under
the first update's statistics, and the first row's `bank_value_frozen`
read 0.63 at the settled statue against 0.16 for `bank_value_now`. There
`bank_*_frozen` and `value_normalization_shift_statue` measure against the
initial statistics, not a meaningful earlier normalizer; compare rows of
`bank_value_now` with `obs_rms_*` instead.

## The in-run K3 noise panel (retired): `k3_panel.csv` and `k3_panel.json`

The in-run K3 noise panel (`environments/shared/k3_panel.py`, decision
D-D48) rolled the stance5 replication judge's two K3 noise tests (20 spawns
each, own-sigma and joint-space) on the live policy every 1,048,576 steps
and at the end of the hold stage, into `k3_panel.csv` and `k3_panel.json`
in the stage directory. It was report only and off unless the launch
enabled it (the notebook's `K3_PANEL`, `train --k3-panel`,
`train_base.train(..., k3_panel=...)`).

It is retired, with its module, its launch options and its report reader,
by the maintainer's decision of 2026-11-26. Its purpose, a K3 readout for
the first r10 T. rex hold round, was met on 2026-10-28: it equalled the
offline judge's K3 in falls and in the falling seeds at all 18 judged
checkpoints of that round's three runs (D-14 in
`investigations/stance_2026_10/stance6_results/review/REVIEW.txt`; §27.3 of
`investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md`). It ran only in
r10 screen runs, all among the nine that never count
(`environments/shared/run_exclusions.py`; the record has it on in the three
`stance6_r10LTSB` runs). No gate, certificate, scheduled session or roadmap
item read it. Its joint-space sigma came from r9-era control runs (the
stance5 replication's `sigma_s70_s80.json`) and is 15 wide, so its joint
test could run on the T. rex alone: not on the Velociraptor's 17 actuators
or any other model's. It cost about 20 minutes per 11M-step hold run (11
panels of about 1.5 to 2 minutes, the notebook's estimate), near Colab's
24-hour session cap. No training run changes: the panel was never a stage
key, so no digest moves.

The `k3_panel.csv` and `k3_panel.json` files those screen runs wrote stay
on Drive as they are, and nothing reads them any more: the
training-history report reads K3 from the judge files alone (`--judged`;
page `17_exploration_k3`, below). The offline judges' K3 stays the K3 of
record for r9 and r10. Those are the T. rex hold judges (stance3 to the
stance5 replication); no other model has a K3 judge, so page 17 draws no
K3 falls for the Velociraptor, the Allosaurus, the Brachiosaurus, the
Dibothrosuchus or either Compsognathus.

## Joint excursions and observation ablation

Both diagnostics take the model's stage name or its legacy number (1 for
Hold, 2 for Locomote) and use the stage settings in this checkout. These
reports and the action bound diagnostic print the current task fingerprint,
the policy and normalization file digests and the reset seeds. They flag a
different, missing or invalid training task. An explicit replacement
normalizer changes the evaluated pair even when its shapes match. These
diagnostics do not certify the pair or change the original run.

```bash
python environments/shared/scripts/joint_excursion_report.py \
  --species triceratops_horridus --embodiment anatomical hold /path/to/model.zip
python environments/shared/scripts/observation_ablation_report.py \
  --species triceratops_horridus --embodiment anatomical hold --model /path/to/model.zip \
  --slices root_linvel command
```

- `reporting.joint_excursions.joint_excursions` pools the applied controls
  and achieved hinge angles across all steps. Servo targets and angles
  use degrees. Motor drives use ±1 at their control limits. The RMS command
  change weights each adjacent pair within an episode equally. A panel of
  one-step episodes has no pairs and reads NaN. Delivered torque uses
  `gait.actuation.JointDrives` in both this report and the episode ledger.
  The report samples each step's last physics substep. The ledger's group
  RMS includes every substep in its post-settle window. Historical anatomical
  Triceratops ledgers that recorded raw actuator force in `*_torque_rms_nm`
  need a fresh evaluation because gears differ within each group.
- `reporting.observation_ablation` reads the heading-frame velocity and
  command slices from the model's observation layout. The `privileged`
  alias selects `root_linvel`. Trial and baseline use the same reset seeds.
  A raw-zero trial sets the measurement to zero before normalization. A
  mean trial replaces it with the running mean and requires active
  observation normalization with known statistics. Without a sidecar,
  `--allow-unnormalized` evaluates raw observations and omits mean trials.
  The return delta is trial minus baseline. Its percentage divides the change
  by the magnitude of the baseline so an improvement always has a positive
  sign. This percentage is undefined for a zero baseline.

## Single-episode trace: `episode_trace_report.py`

The hold gate flags actuator saturation, the share of window steps at
`|a| >= 0.99`, and the hold report reduces each actuator's action to a
window mean and spread. Neither says, step by step, what the policy asks
for and what the joint and motor do with it. The tail habit of stance3
Run 2 and stance4 s42 (`tail_3_pitch_act` commanded at +1, tail up) took
scratch tools to read: a raw mean of +1.01 to +1.12 before the clip, the
joint 0.216 rad below its stop on 0.26 of its force limit, and a first
step at 0.99 with a median of 216
(`investigations/stance_2026_10/stance4/satdiag/report.md`).
`environments/shared/scripts/episode_trace_report.py` (library:
`environments/shared/reporting/episode_trace.py`) measures them for any
checkpoint, offline and report-only:

```bash
python -m environments.shared.scripts.episode_trace_report \
    --species tyrannosaurus_rex --embodiment anatomical \
    --model RUN/stages/01_hold/checkpoints/stage1_2097152_steps.zip \
    --vecnorm RUN/stages/01_hold/checkpoints/stage1_vecnormalize_2097152_steps.pkl \
    --seed 3042 --episodes 3 --actuators tail --out-dir scratch/trace
```

The rollout is the hold judge's: the stage's own env from its config,
checked against the model's current plant; the checkpoint and its named
VecNormalize statistics loaded frozen, with no sidecar guessing, as the
hold report loads them (a missing `--vecnorm` is refused unless
`--allow-unnormalized`); the same normalization, `predict(deterministic=True)`
and clip; and `env.reset(seed=s)` per episode. The trace of seed `3042 + i`
is episode `i` of the hold panel, command for command, on the v1 and v2
panels and the heading certificate's 0 degree cell (`test_episode_trace.py`
checks it against `run_panel`). `--seeds 3042,3059` picks episodes;
`--actuators SUBSTRING` (repeatable) narrows the columns and the summary.

Each episode writes `episode_trace_seed<seed>.csv`, one row per step, with
`step` (0-based, the gate's index), `time_s`, `in_window` and `reward`, and
per traced actuator (the replay's stance CSV counts `step` from 1: its row k
is the trace's row k - 1):

| Column | Meaning |
|---|---|
| `<actuator>_raw_mean` | The Gaussian mean before the clip (`get_distribution(obs).mode()`) |
| `<actuator>_sample` | With `--stochastic` only: the mean plus the policy's own noise, before the clip |
| `<actuator>_command` | The action sent to `env.step` |
| `<actuator>_ctrl` | `data.ctrl`, the servo target the env applied |
| `<actuator>_joint_pos`, `<actuator>_joint_vel` | The driven joint's position and velocity after the step (empty for another transmission) |
| `<actuator>_force`, `<actuator>_force_frac` | `data.actuator_force` after the step (the last substep's) and its fraction of the force limit on that side, as the balance telemetry computes it (empty without a limit) |

`episode_trace.json` (`mesozoic.episode-trace/v2`; v2 computes the saturation
fractions through the gate's own reduction, so a window with a non-finite
command reads `null` as the gate reads it unmeasured) records the inputs and,
per episode, the length, return, termination and the gate's two saturation
fractions over every actuator, and per traced actuator over the gate's
window (steps `settle_steps` to the end, at `SATURATION_ABS` 0.99): the
window means of the command, the raw mean, `ctrl`, the joint position and
the force fraction (and the force fraction's maximum); the shares of window
steps at `|command| >= 0.99` and `>= 0.9` and with `|raw mean| > 1`; the raw
mean's maximum and minimum (`raw_mean_max`, `raw_mean_min`); and the first
step at `|command| >= 0.99`, anywhere and in the window. The reset transient
can touch the rail, and push the raw mean past its window maximum, before
the window opens: `first_saturated_step` and `raw_mean_episode_max` and
`raw_mean_episode_min` read the whole episode, and nothing else does. The
script prints the same summary (`rawmax` is the window maximum).

Two flags make the rollout a probe, and the summary records them:

* `--stochastic SEED` sends `clip(mean + exp(log_std) z)`, with `z` from
  `numpy.random.default_rng(SEED + i)` in episode `i`: the policy under its
  own exploration noise. With the first reset seed as `SEED` this is the
  hold screens' `noise_matched_own` draw.
* `--hold NAME=VALUE` (repeatable) sends `VALUE` for that actuator on every
  step, while the raw mean still says what the policy would have sent: the
  satdiag's counterfactual of holding `tail_3_pitch_act` at 0.

The trace writes to `--out-dir` (default `episode_trace_<checkpoint stem>`
in the current directory) and refuses one inside a run directory (the
nearest ancestor holding `provenance.json`) or inside the stage directory of
the checkpoint or its statistics. The trace shares
`result_bundle.refuse_output_inside_run` with `stance_gate_report.py`,
`warm_start_noise_scan.py`, `harnesses/recovery_offdist_panel.py`,
`plot_gate_progress.py` and `plot_training_history.py`. The trace changes no gate, reward,
observation, action, task, checkpoint selection or plant, and the digest
snapshot does not move. It traces the training heading only, not the
certificate's turned headings.

## Locomote warm-start noise scan: `warm_start_noise_scan.py`

A locomote stage warm-starts PPO from its parent's handoff and keeps the
parent's learned `log_std`. `environments/shared/scripts/warm_start_noise_scan.py`
measures, offline and report-only, how much noise the parent tolerates in
the locomote stage's env, so a `[curriculum] warm_start_log_std` can be chosen
from a measurement (the maintainer's decision of 2026-11-26; no committed
locomote stage declares one):

```bash
python -m environments.shared.scripts.warm_start_noise_scan \
    --species tyrannosaurus_rex --embodiment anatomical \
    --stage-dir RUN/01_hold --jobs 4 --out-dir scratch/noise_scan
```

`--stage-dir` scans the stage's handoff pair (`select_handoff_checkpoint`),
or `--model` and `--vecnorm` name a pair (a missing file is refused by name).
The pair loads frozen and checked against the current plant, as the episode
trace loads it. Both files must record the plant identity. The policy's
recorded task must match the locomote stage's declared parent. The locomote stage defaults to the
manifest's `locomote` node that warm-starts from the parent (from the hold
on every model). Its env is built through `config.build_env` from the
committed `[env]` and `[commands]` keys and set as a fresh live locomote stage starts
training (decision D-D62): its commands are drawn from the cruise ramp's
start, the config the ramp `train_base._cruise_ramp_callback` builds primes
the training workers with at ramp step 0 (`cruise_speed` and `speed_range` at
`cruise_ramp_start_fraction`, 0.25 on every locomote stage; the stop probability,
heading offset, tracking terms and stand block the locomote stage's own), each
episode's command the one the locomote stage's command stream draws for its reset
seed. No reward weight is ramped: a live locomote stage has no forward-velocity ramp
(`load_stage_config` refuses `ramp_start_value` and `ramp_timesteps` under
`[commands]`). A parent that already tracked a command is refused, as
training refuses its cruise ramp, and so are statistics whose command slice
is off identity, as `load_vecnorm_stats` refuses them. The policy is
prepared in memory as `train_base._create_or_load_model` prepares the
locomote stage's: a critic-phase parent's critic loses its phase inputs, as no
locomote stage declares one (`critic_phase_ppo.drop_critic_phase`), then the command
columns of a parent that never saw a command are zeroed
(`policy_loading.neutralize_command_columns`) and the policy proven
unchanged on zero commands and blind to live ones (`assert_command_blind`).
The hold's untrained command weights would otherwise turn the locomote stage's
commands into noise of their own; prepared, its actions do not depend on the
command, and neither do the locomote stage's terminations, so the stand counts depend
on the noise and the reset seeds alone. Two reference settings come first:
`mean`, the policy's mean action with no noise, rolled once per seed, and
`own`, the parent's learned `log_std`. Then each grid value is written into
every entry of the policy's `log_std`, in memory, and restored. The default
grid has two passes: the parent's largest learned `log_std` rounded to a
multiple of 0.125, from 0.5 below it to 1.0 above it in steps of 0.25, then
one value 0.125 above the largest first-pass value at which every episode
stood (none when no value or the largest value stood every episode). A
`--log-std` grid is rolled as given. Every noisy setting rolls seeds
12042-12081 in three noise streams to the locomote stage's episode length (`--seeds`,
`--streams`, `--horizon`). This keeps calibration separate from handoff
selection and certification. Use `--seed 3042` only to reproduce an older
scan, since those resets overlap the certification panel.
Actions are `clip(mean + std z)` from the
policy's own distribution, with `z` from
`numpy.random.default_rng(SeedSequence([seed, 20261126, stream]))`, the same
draws for every setting.

An episode stands when it reaches the horizon and `env.step` reported no
termination; `info["termination_reason"]` names the cause of an early end.
`warm_start_noise_scan.txt` (the printed table) and
`warm_start_noise_scan.json` (`mesozoic.warm-start-noise-scan/v1`) hold, per
setting:

| Field | Meaning |
|---|---|
| `stood_per_stream`, `stood`, `episodes` | Standing episodes per noise stream and in total |
| `stood_by_command_family` | Standing episodes and episodes per command family (`cruise`, `stand`), read off each episode's first step |
| `ends` | The early ends by `termination_reason` |
| `mean_length`, `mean_return` | Over every episode, the return at the warm start's commands and reward weights (over the finite returns) |
| `nonfinite_episodes` | Episodes whose return or displacement was not finite (a `nonfinite_state` end); their record holds `None` |
| `lift_offs_per_standing_episode`, `standing_episodes_with_lift_off` | Touch-sensor lift-offs of the standing episodes after the 0.1 s spawn grace: a foot is down when its touch force exceeds 0.1 N on at least half the substeps, debounced over 20 ms (the gait rule, in seconds: 2 steps at 0.01 s, 1 step, so no debounce, at the robots’ 0.02 s; the JSON's `lift_off_debounce_steps`) |
| `forward_displacement_mean_m`, `forward_displacement_sd_m` | The slide of the standing episodes along the locomote reward's forward reference at reset (the commanded heading) |
| `clipped_fraction` | The share of action entries the clip changed |
| `episode_records` | Every episode's seed, stream, length, end, command family and requested speed, return, lift-offs and displacement |

`largest_all_standing` is the largest grid value at which every episode
stood (`docs/NEXT_STEPS.md`'s "largest value at which 120/120 episodes
stand"), with the next value up and how it stood.
`below_first_failure_log_std` is the largest value with every smaller grid
value standing too; it differs only when a smaller value fell
(`failing_below`). The printed recommendation line states those
measurements, the two reference rows and any change to the default panel.
The JSON also records the inputs and their
sha256 (checked unchanged after the scan), the parent's per-actuator
`log_std`, the policy's classes, the warm start's commands (`command`: the
mode, the ramp step and fraction, the commanded speeds, the stop probability
and the seeds that draw a stand), its policy preparation
(`warm_start_policy`) and the definitions. `--out-dir` is refused
inside a run directory or the parent's stage directory
(`result_bundle.refuse_output_inside_run`), and when it already holds a
scan, finished, running or interrupted. The scan creates
`warm_start_noise_scan.partial.json` before its first setting rolls and is
refused if another scan created it first, so two scans started into one
directory at once never both roll, and a JSON or table another scan wrote
there meanwhile is refused at the end, never replaced. The file is
rewritten as each pass starts and as each setting finishes (`complete`
false, the pass's grid and rule, the rows so far and the current pass's
`pending` settings), so an interrupted scan keeps what it measured; a
rewrite that fails is warned about and the scan goes on. It is removed once
both outputs are written. The tool changes no config, gate,
reward, task, checkpoint or plant. The default T. rex scan is at most 1.12M
control steps, about 26 minutes of one CPU at the measured 1.4 ms per step;
`--jobs N` splits each pass over N processes with the same records. It runs
as a session of its own, never inside a training session.

## Training progress: `progress.json`

Each stage's `training/` folder also holds `progress.json`, a small
human-readable snapshot of the stage, so a run can be checked mid-run
without opening the binary `.npz` files. On the T. rex it is about 8 KB
before any warning (7.8 KB measured on a short hold run, which wrote
4.6 KB without the balance, force, policy and training-rollout blocks
below); each warning it keeps adds 0.6 to 0.9 KB, and it keeps the
newest ten, so it stays under about 17 KB. On Colab, open it from
Drive (`MyDrive/mesozoic-labs/logs/<species>/<embodiment>/<algorithm>/<run>/stages/<stage_dir>/training/progress.json`).
`TrainingProgressCallback` (`environments/shared/curriculum/progress_report.py`)
rewrites it atomically (a temporary file beside the progress file, then
`os.replace`, safe on a Drive mount) when training starts, after every
periodic evaluation and when training ends. It reads what the evaluation
callbacks already recorded (the evaluation history, the latest
`gate_progress.npz` row, the policy probe's latest row and the training
ledger's summary) and recomputes nothing. Nothing reads it back, and
a failure to write it is logged once and never stops a run. It is strict
JSON: a value that could not be measured is `null`, never NaN. Numbers keep
six significant digits, and the posture, balance, force and probe
statistics four. A block whose source a run does not have is left out,
never filled with `null`.

The schema string changes only when a key is removed or renamed, or changes
its meaning, units or type. Adding a key or a block does not change it:
the balance, force, policy and training-rollout blocks, the screen and the
achieved leg offsets were added under `mesozoic.training-progress/v1`, and
every key and type the file had before is kept.

| Key | Meaning |
|---|---|
| `schema` | `mesozoic.training-progress/v1` |
| `status` | `training`, or `ended` once `learn()` returns. A run killed mid-stage (a Colab disconnect) is left at `training` with an old `written_at` |
| `written_at` | When the file was written, UTC (`2026-10-16T20:20:01Z`) |
| `species`, `embodiment`, `model` | The model's two IDs and its display name (`null` for a run that names no model) |
| `stage` | The stage id (`hold`) |
| `run_id`, `run_dir`, `stage_dir` | The run's `provenance.json` `run_id` (`null` when the run directory has none) and the two directory names |
| `seed` | The run's seed |
| `timesteps`, `budget_timesteps`, `fraction_done` | Steps trained (cumulative across a same-stage resume), the cumulative step count this session trains to, and their ratio |
| `session_started_at`, `wall_clock_s`, `steps_per_s`, `projected_finish` | When this session's training started (UTC), the seconds since, the steps per second observed over them (evaluations included), and the UTC time the budget is reached at that rate (`null` before the first step) |
| `zero_action_reward` | The zero-action statue's mean reward from the run's `zero_action_baseline.json`, when the run captured one |
| `evaluation` | The latest evaluation: `timesteps`, `episodes`, `mean_reward`, `std_reward`, `mean_episode_length`, `falls` (episodes shorter than the horizon), `full_horizon_fraction` and `termination_causes` (each cause's count, causes no episode ended by left out); `null` before the first. Where the screen runs, `screen_v2`: `clean`, `episodes`, `clean_lcb`, `bar` (the stage's `min_clean_hold_lcb`), `yaw0_bars_met` (never a verdict), `hop_or_fall` and `hop_or_fall_bar` where the stage declares that bar, `failing` (each criterion some episode failed, with its count) and `skipped` (the statue-relative criteria the screen leaves out) |
| `posture` | Per rail the model measures (`max_sole_cop_fore_aft`, `max_foot_cop_fore_aft`, `max_sole_tilt_deg`, `max_sole_corner_lift_m`): `bar` (the stage's, `null` when it declares none), `mean` (the `_mean` key), `over_bar_fraction` (with a bar only) and `per_foot`. Per foot, the CoP rails give `gate` (the per-foot statistic's mean) with the signed CoP and the digit share or the moment margins where the foot has them; the roll rails a number. Then `leg_dc_deg`, the commanded leg DC per joint pair, left minus right (`l_minus_r_ankle`) and mirror-even (`l_r_mean_ankle`), and, where the recorder runs, `leg_q_deg`, the achieved joint offsets in the same form. `{}` before the first evaluation |
| `balance` | Where the recorder runs: the latest row's balance keys (`com_fore_aft_mean_m`, `root_pitch_mean_deg`, `xcom_fore_aft_max_m`, the Hof terms, and on the T. rex the XcoM margins, `xcom_past_toe_fraction`, `time_to_toe_min_s`, `fall_xcom_toe_lead_s` and `xcom_tip_margin_min_m`) |
| `forces` | Where the recorder runs: `actuator_force_frac_max`, `actuator_force_limited_fraction`, `shear_over_normal`, `floor_load_imbalance`, and `per_foot` with `floor_load_share`, `floor_duty`, `shear_over_normal`, `cone_use_mean`, `cone_use_max` and, on a declared ankle, `ankle_moment_arm_m` |
| `policy` | PPO stages: the policy probe's latest row, its `policy_probe/*` scalars (without the prefix) and `update_timesteps` |
| `training_rollouts` | The training episodes that ended in the last 262,144 steps (`window_timesteps`): `episodes`, `falls` (episodes that did not reach the time limit, a task stage's success terminations included), `fall_fraction`, `com_fore_aft_mean_m` over them, `com_fore_aft_last_falls_m` and `force_limited_fraction_falls` over the falls, and per foot with touch shares `touch_shares` (`pad`, each digit, `digits`; each a mean of the episodes' shares); then this session's `episodes_total` and `falls_total` |
| `history` | The last 5 evaluations, oldest first: the `evaluation` fields but the causes and the screen, with each rail's `_mean` and `_over_bar_fraction`, and the screen's `screen_v2_clean_count` and `screen_v2_clean_lcb`, where recorded |
| `checkpoints` | `latest_periodic_timesteps` (the newest periodic checkpoint in `checkpoints/`, by its name), `periodic_timesteps` (every periodic checkpoint kept, sorted: the newest few and, under the archive rule below, one per interval), `best_model_timesteps` and `best_mean_reward` (SB3's mean-reward best), `robust_best_model_timesteps` and `robust_best_score` (the robust tracker's score: mean minus one standard deviation; on a live-command stage the family-aware score of decision D-D62, each family's mean minus one standard deviation weighted at the stage's family probabilities, cruise 1 - p and stand p, on the families each evaluation rolled, so the step is the evaluation whose score the tracker saved at). A best checkpoint whose evaluation a resume dropped from the history reads `null`, while its score (`best_mean_reward`, `robust_best_score`) keeps the value the resumed tracker carried over |
| `warnings_total`, `warnings` | How many advisories this session has raised, and the newest 10 in step order, each `{"timesteps", "source", "message"}`: `posture_drift` and `posture_trend` (each with `rails`), `evaluation_plateau`, `zero_action_baseline` and `hop_watch`. Each also appears as a warning line in the training output. A resumed session counts its own |

## Training history pages: `plot_training_history.py`

`gate_progress.npz` and `progress.json` hold per-evaluation means and the
latest row. To see how one run's feet, balance, asymmetry, saturation, head
posture and hip roll moved over its training, or to overlay several runs,
draw them from the ledgers above:

    python -m environments.shared.scripts.plot_training_history STAGE_DIR [STAGE_DIR ...] --out DIR \
        [--labels ...] [--groups ...] [--mark-steps 4194304 ... final] [--title ...] \
        [--reference-band LOWER UPPER PAD_LOWER PAD_UPPER] [--judged JUDGED_DIR ...] [--gait-evaluations K]

Use the same stage path as the gate progress plot. For example, compare
the hold stages of two runs with

```bash
python -m environments.shared.scripts.plot_training_history \
    RUN_A/stages/01_hold RUN_B/stages/01_hold --out scratch/hold_history
```

One stage directory gives that run's pages; several give a comparison (at
most eight runs, with distinct labels), one colour per seed (else per run)
and one line style per `--groups` value, each run's name at the end of its
line. `--out` receives one PNG per page, `training_history.html`, which
embeds them (base64) beside tables of the values at the marked, best and
last checkpoints, and `training_history.json`
(`mesozoic.training-history/v1`: every reduced series, the declared bars,
the band settings and the edges counted, the alarms, the checkpoints kept,
the plant check and what was absent). Choose an `--out` outside every run
directory. The script also protects the parent of each input stage so
copies without `provenance.json` stay intact. It reads the files and writes
nothing else.

For Python callers, `reporting.training_history` remains the entry point.
Its helpers in `reporting/_history/` read checkpoints, normalization
statistics and ledgers, reduce them into series, and render the charts and
HTML. Generating the JSON alone does not require the plotting libraries.

| Page | What it draws, against the training step |
|---|---|
| Outcomes | Clean episodes (`screen_v2_clean`), falls and mean return per evaluation. Training falls per 262,144 steps exclude timeouts, successes and terrain exits. Verified `--judged` files add historical K3 results. |
| Saturation | The episodes per evaluation listing `max_actuator_saturation_fraction` in `screen_v2_reasons` (on a stage with no screen, the episodes whose `settled_saturated_actuator_fraction` exceeds 0.10, named by `settled_saturated_actuator`); those episodes by the actuator each names (`saturated_actuator`) and its sign; `saturated_actuator_fraction` (mean and worst episode) against the stage's `max_actuator_saturation_fraction` bar; `actuator_force_frac_max` against its limit of 1; and, per training rollout from `policy_probe.npz`, each actuator's share of sampled actions clipped at a bound and of the policy's means beyond one; and, per training rollout from `diagnostics.npz` (every model, PPO and SAC), each actuator's share of sampled actions at `\|action\| >= 0.99`, split by sign |
| Whole-foot CoP | Per foot, the signed `<label>_foot_cop_fore_aft` with the reward band's edges; the full-horizon episodes with either foot's window mean outside the band; the report-only `max_foot_cop_fore_aft` |
| Pad CoP and the pad rail | Per foot, the signed `<label>_sole_cop_fore_aft` with the pad band's edges; the rail's own `max_sole_cop_fore_aft` (mean and worst episode) against its bar; the full-horizon episodes over that bar; those outside the pad band |
| Digits and margins | Per foot, `<label>_digit_share` and `<label>_toe_margin_nm` |
| Balance | `xcom_toe_margin_min_m`, `xcom_heel_margin_min_m`, `com_fore_aft_mean_m`, `root_pitch_mean_deg`, `<label>_floor_load_share`, `<label>_floor_duty`, `floor_load_imbalance` |
| Sole roll | `max_sole_tilt_deg` and `max_sole_corner_lift_m` against their bars, and the full-horizon episodes over each |
| Floor forces | Per foot, `<label>_shear_over_normal` and `<label>_cone_use_mean` |
| Asymmetry | `leg_q_<left>_minus_<right>_<joint>_deg` for hip pitch, knee and ankle, plus left minus right hip roll (both positive in abduction). Quadrupeds have separate front and rear panels. A mirror-symmetric posture reads 0. |
| Policy std | `exp(log_std)` per actuator at the checkpoint zips in `checkpoints/` (`robust_best`, `best`, final, and at most 12 periodic ones evenly spaced), with the number read of those chosen |
| Head posture | `head_tip_height_mean_m` (mean), `head_tip_height_min_m` (mean and the lowest episode), `neck_pitch_mean_deg` and `head_pitch_mean_deg` (+ nose down), with the `head_clearance` reward's target height where the stage records one (`reward_weights.head_clearance_target`), dotted. Report only: no gate reads them |
| Hip roll | Per foot, `<label>_hip_roll_mean_deg` (+ abduction) and `<label>_hip_roll_max_abs_deg` (mean and the worst episode). Report only |
| Commands (`13_commands`) | Each actuator's `<actuator>_command_mean` (legs, tail, and neck/head/other on three panels; a left-right pair in one colour, right solid, left dashed), with the parked line at +/-0.60 (dotted) and the rails at +/-1 (dashed); per evaluation, the full-horizon episodes with an actuator at rail and parked, by actuator and sign (`rail_actuators`, `parked_actuators`), stacked; each actuator's `<actuator>_saturated_share` |
| Tail and body (`14_tail_body`) | `tail_tip_chord_mean_deg` shaded from the lowest episode's window minimum to the highest's window maximum; the `tail_<n>_<pitch\|yaw>_mean_deg` hinges; `root_height_mean_m` and `root_height_min_m`; `root_pitch_mean_deg` and `root_roll_mean_deg`, each shaded over its episodes' window range |
| Energy (`15_energy`) | Per actuator group (legs, tail, neck_head, other where present): absolute work (log), net work, peak power (log), torque RMS as a fraction of the force limit, command jitter; each leg's absolute work (log) |
| Drift and slip (`16_drift_slip`) | `window_displacement_fore_aft_m` and `_lateral_m`; `window_path_length_m` beside `window_displacement_m`; `window_yaw_change_signed_deg`; per foot, `<label>_slip_m` and `<label>_site_travel_m` (log) |
| Leg actuator exploration noise (`17_exploration_k3`) | Standard deviation of leg actions over training. Verified `--judged` files add a panel of historical noise tests. |
| Normalization (`18_obs_normalization`) | The observation normalization's drift per checkpoint, from the VecNormalize pickles in `checkpoints/` (below) |
| Body dynamics (`19_body_dynamics`) | The four MjData-derived extras: each limited joint's stop share and mean stop torque (only joints ever on a stop), the tail-base and neck-base pitch moment and load, the CoM's and capture point's toe and heel margins, the centroidal angular momentum RMS, the head's angular-rate RMS |
| Gait ledger (`20_gait_ledger`) | The gait columns over the run's last 6 evaluations (`--gait-evaluations`), as text lines, and each per evaluation (its median): `window_yaw_change_signed_deg` (+ left) led by its same-sign share, since it runs from the settle step to the episode end and so includes steering toward the task's target ("magnitude includes target steering"); `window_displacement_lateral_m`; the `leg_q_<left>_minus_<right>_<joint>_deg` offsets (window-mean angle from home, + = left above right); the right-over-left `<foot>_leg_work_abs_j` and `<foot>_slip_m` ratios (per episode, then the median); `root_roll_mean_deg` (+ right side down); `saturated_actuator` and `saturated_actuator_fraction`; each `<joint>_stop_share`; `head_angular_rate_rms_dps`. Report-only flags on a locomote stage only, each bar a choice set on three seeds and three hand-built walks: VEER (same-sign share >= 0.8; only that half of the gait report's bar, with no turn-rate bar, so a consistent turn of any size fires it), ASYMMETRY (`<foot>_leg_work_abs_j` max/min > 1.3, a proxy for the gait report's leg-power bar), LEAN (\|roll\| > 2 deg), ON STOP (`<joint>_stop_share` > 0.05). The numbers, their trend and the rules are the JSON's per-run `gait_ledger` block; a column the ledger lacks is listed as absent, and a run with no full-horizon evaluation episode says so |

Each per-episode value is reduced over the evaluation's full-horizon
episodes, as `gate_progress.npz` reduces it: one run's pages draw the mean
with one standard deviation shaded, or with the worst episode dashed for a
maximum or minimum. A signed per-foot mean is not a rail's statistic: toe
and heel episodes, and the two feet, cancel in it, so every per-foot mean
can sit inside the band or under the pad bar while many episodes leave it.
The pages therefore count, per evaluation, the full-horizon episodes whose
own rail value (`max_sole_cop_fore_aft`, `max_sole_tilt_deg`,
`max_sole_corner_lift_m`) exceeds the stage's bar
(`<rail>_over_bar`, with `<rail>_over_bar_fraction` in the JSON), and
those with either foot's window-mean CoP outside the band's edges
(`foot_cop_outside_band`, `sole_cop_outside_pad_band`; an unloaded foot is
not counted). The band is paid per window step, so the window mean is a
proxy. A run that records no band is counted against the edges the
band-paying runs of a comparison share, or against `--reference-band`, and
the JSON names the edges' source. The whole-foot CoP is in half-lengths of
the declared span: 0 its middle, -1 the heel line, +1 the toe line.

Counts (clean, falls, saturation flags, the over-bar and outside-band
counts, the training falls) are never smoothed. One run's pages draw them as
lines with a point per evaluation, each fall's count written beside it, and
the training-fall axis scaled to the windows after the first (the start-up
window's value is written instead). A comparison draws each count as one
strip per run, a cell per evaluation (per window for the training falls)
coloured by the count, with the flagged evaluations outlined and every alarm
a triangle in its run's row; only the continuous series are smoothed, as a
centred rolling mean over 5 evaluations (`--smooth`) with each evaluation's
value faint behind it.

An evaluation is flagged when at least 5 of its episodes list
`max_actuator_saturation_fraction` (some actuator commanded at
`|action| >= 0.99` on more than the bar's fraction of its window steps), and
two flagged evaluations in a row are an alarm, at the second (the stance4 and
stance5 scorers' report-only rule, set on 10-episode evaluations; the JSON
records the evaluation sizes and notes any other). Where the ledger records
`saturated_actuator`, each flagged episode names its actuator and sign (`+`
when every saturated step was commanded at +1, `-` at -1, `+/-` both;
`(unmeasured)` an unmeasured window, which fails the bar; `(not recorded)` a
row written before the column), counted per evaluation and never smoothed:
one run's page stacks them per evaluation, a comparison colours each run's
cell by the actuator most of its flagged episodes name, with the key (the
labels a cell is drawn in) in the legend. Each alarm is labelled with the
actuator its flagged evaluations' episodes name most, on the page, in the
legend and in the runs table. An actuator is counted over its signs, so a
tail whose episodes split between `+` and `+/-` is not outnumbered by a rival
of one sign; a tie goes to a named actuator before `(unmeasured)` and
`(not recorded)`, then to the first by name, and the label carries the sign
most of its episodes carry (`+/-` on a tie). The JSON carries the counts per
evaluation (`evaluations.flagged_actuators`), per alarm
(`saturation.runs[].actuators`, `named`) and in the checkpoint table, so the
final, `best` and `robust_best` checkpoints are read from their own
evaluation's rows. An older ledger without the columns is an absent series,
said in the page's caption. One run's pages mark every alarm, `robust_best`,
`best` and each checkpoint kept in `checkpoints/`; a comparison's line panels mark
each run's first alarm in its colour. Every page marks the `--mark-steps`
checkpoints. From a checkpoint zip the report reads only `policy.pth`'s
`log_std` (`torch.load(..., weights_only=True)`) and, for a named checkpoint,
`num_timesteps` from the JSON `data` member, and the reads stop after 10 s;
the only pickles it opens are the VecNormalize pickles of the normalization
page (below), through a stub unpickler. The std lines join adjacent periodic checkpoints
only; a longer gap, where nothing was read, is a dotted connector. The
actuator names come from the checkout's MJCF, used only when the stage's
`plant_identity.json` records the checkout's physics digest; otherwise the
actuators are labelled by index. A missing file or column is an absent
series, listed in the JSON and on the page, never an error. The evaluation
episodes are the deterministic policy's at yaw 0, so the judge's perturbation
panels and verdicts are not in these files; the K3 readout below reads the
judge's own files.

The saturation page's last two panels are the training rollouts', from
`policy_probe.npz`'s `rollout_*` arrays (above): per rollout, each
actuator's share of sampled actions clipped at the high bound (`+`, solid)
and the low one (`-`, dashed), and of the policy's mean actions beyond
them. An actuator at a bound is drawn by name once its share reaches 0.01
at some rollout (at most six such series, the highest peak first, in the
colour its flagged evaluation episodes are drawn in above where they name
it, else in one that no flagged actuator on the page holds, so a colour
names one actuator across the page while the palette lasts); one grey line
is the largest share of every other actuator and bound. A comparison draws
each run's largest actuator share per rollout, its two bounds summed, with
the actuator that line traces at its peak beside the run's name (once it
reaches 0.01). Nothing is smoothed. The JSON's `rollout_shares` keeps, per
actuator, each share's peak, every array's value at the last measured
rollout and the first rollout at which either bound's share reaches 0.01,
with the series the pages name; the per-rollout series stay in the file. A
run without the file, or with a file written before the arrays, is an
absent series, said in the page's caption and the JSON's `absent`. A run
resumed from such a file has no value at the rollouts before the resume
(nor at a rollout whose buffer pass failed): the panel says from which
step its rollouts were measured, the caption says the run has gaps, and
the JSON's `rollouts_measured` and `first_timesteps` record them.

The head posture and hip roll pages (`11_head_posture`, `12_hip_roll`) are
drawn after the policy std page, so every earlier page keeps its name. They
reduce the ledger's report-only posture columns ("Evaluation episodes",
above) like any other column, over the evaluation's full-horizon episodes,
with the head's values and the left-minus-right hip roll in the checkpoint
table (`head tip m`, `head tip lowest m`, `neck pitch`,
`head pitch`, `L-R hip roll`). For older ledgers without these columns, the captions and
the JSON's `absent` list the missing series. A comparison draws the runs
that have them. A column the model
has no site or hinge for reads nan on every episode: its panel says so
("nan on every episode (column): the model has no such site or hinge"),
the captions name it and `absent` lists it, rather than an empty panel
with a legend. The posture panels keep a least y span (0.05 m for the head
tip, 1 degree for the pitches and hip rolls) with plain tick labels, so a
near-constant series is not drawn at micrometre scale with an offset.

For historical anatomical T. rex Hold runs, `--judged` accepts one offline
judge directory per run. Use `-` to skip a run. The reader accepts
`judge_<steps>.json` and `judge_final.json` from the stance3 through stance5
replication series. The outcomes and exploration plots require a matching
training seed and checkpoint step, with consistent fall counts for all
20 spawns (3042–3061) in both noise tests. The HTML table and `judge_k3`
JSON explain rejected points. At 6,291,456 steps and the final checkpoint,
the [original K3 criteria](investigations/stance_2026_10/stance5/replication/criteria.txt)
allowed up to two joint-space falls and one own-sigma fall. The scorer
determines the verdict.

Pages 13 to 19 show additional diagnostics. Older ledgers without body columns
show labelled absent panels. The captions and JSON's `absent` list the
missing measurements. A column for a missing part (no tail, no neck) reads nan on
every episode and its panel says "the model has no such part". The rail and
parked counts are never smoothed and are drawn like the saturation page's
flagged actuators (stacked per evaluation on one run's page, an episode
naming several actuators counted once for each, so a bar can exceed the
evaluation's episodes; on a comparison, one strip per run, each cell
coloured by the actuator most of its episodes name); their absent note on
an older ledger names `rail_actuators` and `parked_actuators`. A comparison draws a multi-column panel as one panel per
column, a line per run.

- **Leg actuator exploration noise** (`17_exploration_k3`). Each line shows
  `exp(log_std)` on a log scale, from `policy_probe.npz` at each PPO update
  or from saved checkpoints. Left and right use dashed and solid lines.
  Identical pairs share a line. Comparisons show the mean per run.
  Only when every run has verified K3 results does the chart show the
  historical 0.08 reference. The optional lower panel uses diamonds for
  joint-space falls and crosses for own-sigma falls. For each verified
  checkpoint, `exploration.leg_std_at_k3` uses the judge's `sigma_vector`
  or the last available value at or before that step. The `std_source`
  field identifies which. Old in-run `k3_panel.json` files are ignored.
- **Normalization** (`18_obs_normalization`). From each periodic
  (`<prefix>_vecnormalize_<steps>_steps.pkl`) and the final
  (`<prefix>_final_vecnorm.pkl`) VecNormalize pickle in `checkpoints/`, the pairs
  the judges load, read through a stub unpickler: it resolves numpy's
  dtype, array, protocol-5 buffer and scalar reconstruction to records of
  their arguments and the classes such a pickle names (SB3's `VecNormalize`
  and `RunningMeanStd`, gymnasium's `Box`, numpy's random generator parts)
  to inert stand-ins, and refuses every other global, so no numpy, SB3 or
  gymnasium code runs while a pickle loads and a hostile pickle cannot name
  `os.system`. The statistics it reads (the observation mean and variance,
  the count, `epsilon`, `clip_obs`) are decoded from their raw bytes as
  plain booleans, integers or floats, the shape checked against the data;
  an object, structured or sub-array dtype is refused, so neither
  `numpy.ndarray(shape, object, buffer)` nor a dtype whose state denies the
  object field it declares can forge object pointers (numpy's own
  unpickling builds both, and reading them crashed the process [measured,
  2026-10-25]). Protocol 4 and 5 pickles (Python 3.14's default) read the
  same. Per checkpoint k and observation dimension, against the
  checkpoint before and against the final pickle (else the last one kept):
  the shift `(mean_k - mean_ref) / sqrt(var_ref + eps)`, a fixed raw
  input's change in normalized units, and the scale change `0.5 ln((var_k +
  eps) / (var_ref + eps))`; their maximum and median over the dimensions
  (the flat ones, which never move, included; log axes); the probe bank's settled-statue observation as each
  checkpoint's normalization sees it (clipped), its change from the
  checkpoint before; and, dense and faint, the same distance from the end
  computed from `policy_probe.npz`'s per-update `obs_rms_mean` and
  `obs_rms_var` (float32 casts). The three most drifting dimensions are
  named in the first panel's title by the checkout's
  `configs/<species>/<embodiment>/mirror_map.json` observation names (the
  index elsewhere); dimensions with variance under 1e-6 (the hold stage's
  constant command inputs) are listed per checkpoint. At each pickle's step
  that is a probe row, the JSON says whether the pickle cast to float32
  equals that row (measured equal on the stance5 replication run s80's
  4,194,304 pair and, in the suite, at 512 and the final step of the
  inertness proof's run). A pickle retention pruned is absent; without
  pickles the probe's rows alone are drawn; with neither the page says so.

### At stage end: `figures/training_history/`

When a stage ends, `generate_stage_artifacts` draws the same report for
that stage into `figures/training_history/`
(`stage_layout.training_history_dir`): the twenty pages as PNGs
(`training_history.page_names()`, `01_outcomes` to `20_gait_ledger`),
`training_history.html` and `training_history.json`, as
`plot_training_history.py STAGE_DIR` draws them with its defaults (one run,
no `--mark-steps`; the alarms, `robust_best`, `best` and the kept
checkpoints are marked as on any one-run page). For `run/v1` runs, open
`<run>/reports/<stage_dir>/figures/training_history/training_history.html`.
Older runs store the report in the stage directory and their manifests
cover it like the other figures.

- **When.** After the verdict is recorded (`gate_verdict.json`) and
  `stage_summary.txt` is written, after `figures/gate_progress.png`, and
  before the replays and the hold probes. It follows `generate_graphs`:
  a caller that asks for no figures gets no report.
- **A failure costs this report only.** It is drawn in its own guard, as
  the gate progress figure is: a failure logs one warning ("The training
  history failed; the other figures are unaffected.") and the stage goes on.
  It is written into a private temporary directory and moved into the
  staging tree in one rename once every file is complete, then published
  with the other figures, so a failure or an interrupt part-way publishes
  none of it. A page that fails alone is listed in the JSON's `errors`, as
  the script lists it.
- **A stage judged again keeps an older copy when the new one is not
  drawn.** Publishing only creates or replaces files, never deletes them,
  as for every other figure. So when a stage is judged again in the same
  directory and its report fails, or the stage has no ledger, the previous
  judging's `figures/training_history/` stays in place. When a single page
  fails, the new HTML and JSON leave it
  out, but the previous judging's PNG of that page stays beside them. The
  JSON says which copy is which: its `generated_at`, and each run's
  `last_step`, `final_step` and `progress_written_at`, show when and from
  which ledger it was drawn.
- **Report only.** Nothing reads it back: the verdict, the stage summary,
  the evidence CSVs, the handoff and the results `generate_stage_artifacts`
  returns are the same with it, without it and when it fails, and the
  per-actuator std reads draw from no random number stream, so the probes
  after it see the same state (the replays render in a child process of
  their own by default, and each is seeded explicitly).
- **Old runs.** A stage directory holding neither `eval_episodes.csv` nor
  `train_episodes.csv` (a run from before the ledgers) gets none, with one
  log line: every page would be empty. One ledger is enough; whatever else
  is missing is an absent series, as in the script.
- **Size.** On the stance5 band run s42's ledger (91 evaluations to
  11,927,552 steps, read without its checkpoints) it took about 5.5 s and
  wrote 1.7 MB before pages 13 to 19, about half of it the HTML page, which
  embeds the pages again. On a ledger of the body columns' width (a
  synthetic 910-row, 194-column copy of the inertness proof's rows, 2.9
  MB; no checkpoints or probe) it takes 11.5 s and writes 4.1 MB: the HTML
  2.0 MB, the JSON 0.68 MB (every reduced column's statistics per
  evaluation) [measured, 4-vCPU host].

`plot_training_history.py` refuses an `--out` inside any run directory,
including its generated reports. For the stage-end report, `generate_stage_artifacts`
calls `training_history.load_run_history` and `write_report` directly,
before the notebook saves the bundle, as it draws every other figure. Use
the script for any other view: a run still training, a comparison, marked
checkpoints, or a run from before this step. Open `training_history.html` in
the stage's media folder for the full set of pages.

## The handoff's in-training score: `handoff_in_training.json`

A hold certificate scores the handoff checkpoint (the pair
`checkpoints/handoff_choice.json` names on a six-heading hold since decision
D-D80, else `robust_best_model` first) on its own panel, but nothing beside it said at which in-training
evaluation that checkpoint was saved, or how it scored there. Whenever a
hold gate (any of its kinds) or the `command_tracking/v1` report scores
the handoff checkpoint, after that attempt has returned, whatever it
returned, the stage writes `handoff_in_training.json` into its directory
and logs one line, for example `Handoff in training: robust_best_model,
saved at 655,360 steps: evaluation mean 3959.1, std 0.0 over 40 episodes
(mean - 1.0 x std = 3959.1)`.

| Key | Meaning |
|---|---|
| `selected` | The handoff checkpoint's name |
| `timesteps` | Its own `num_timesteps`, from the zip's `data` member (no torch load) |
| `mean_reward`, `std_reward`, `episodes` | The evaluation at exactly that step in `evaluations.npz` (the standard deviation with ddof 0, as the robust selector computes it) |
| `selection_rule`, `selection_score` | `mean - 1.0 x std` for `robust_best_model` and `mean` for `best_model`, and its value at that evaluation. On a live-command stage `robust_best_model` reads the tracker's family-aware rule instead, named with the stage's family weights, for example `family-weighted mean - 1.0 x std (cruise 0.85, stand 0.15)`: each family's mean minus one standard deviation on the families that evaluation rolled, weighted at the stop probability p (cruise 1 - p, stand p) and renormalized over the families it holds, the number `RobustBestModelCallback` compared, bit for bit |
| `first_scoring_timesteps`, `step_agrees` | The first evaluation whose score equals the history's best (`progress.json`'s reading) and whether it is the checkpoint's own step |
| `error` | Only when a value could not be found (a truncated zip, no `evaluations.npz`, no evaluation at that step, as for `stage1_final`, or a live stage's record without its families): the reason, with the values not found `null` |

On a live-command stage (decision D-D62) the families come from the
record itself: `StageAwareEvalCallback` adds each evaluation's episode
families (`cruise` or `stand`, read from each episode's first command) to
the `evaluations.npz` SB3 has just written, as a `command_families` array
aligned with `results`, before the file is published to the stage
directory. An extra key of the record rather than a sidecar file, because
every reader of `evaluations.npz` reads its keys by name and the families
then travel wherever the record does: the publish copy, a same-stage
resume (which seeds them with the rest of the history, scores the prior
record on them, and reads a record written before they were kept as the
plan's) and the result bundle. So the sidecar and `progress.json` score
each evaluation without replaying the command plan. Archived widened roots did
not inherit `evaluations.npz` or its command families. They require a new
panel before certification.
A command-free stage's record has no such key, and its sidecar is the
pooled one, byte for byte as before.

It is a sidecar, not a key of the certificate: a failure inside the
certificate's own guard fails the stage closed, so nothing new runs there.
It never raises, nothing reads it back, and the certificate's bytes, its
verdict and `gate_verdict.json` are the same with or without it. It sits in
the stage's `evaluation/` folder before the result bundle is built, so the bundle's
manifest lists it with the other artifacts.

## Onset checkpoints: the archive rule

`CheckpointRetentionCallback` keeps the newest `max_checkpoints` periodic
checkpoints (5 by default) and deletes older ones. By the end of a 12M
hold run, nothing more than about 0.5M steps old remains, so the checkpoints
from when a posture set in cannot be replayed. A retention key adds an
archive: with `checkpoint_archive_every_timesteps = A`, a periodic
checkpoint outside the newest `max_checkpoints` is also kept when it is
the newest one present in its interval `(k A, (k + 1) A]`. The kept set
depends on the checkpoint names alone, so a restart or a resume prunes the
same way. `best_model`, `robust_best_model` and `stage1_final` are never
periodic checkpoints and are never pruned, and a zip's VecNormalize pickle
is kept or deleted with it. The key must be a whole number of steps, 0 or
more (0 or absent: no archive). Like `max_checkpoints`, it enters no gate,
task or hyperparameter digest; only the stage's two
`stage_config_view_sha256` lines of the digest snapshot move with it.

The T. rex hold stage sets 500,000. At the notebook's hold cadence (a
checkpoint every 100,000 steps) a 12M run keeps, at 4.04 MB per pair (a
policy zip and its VecNormalize pickle, measured on the T. rex):

| Retention | Pairs kept at 12M | Drive | Onset resolution |
|---|---|---|---|
| The newest 5 only (before) | 5 | 20.2 MB | none older than 0.5M steps before the end |
| `max_checkpoints = 0` (every one) | 120 | 484.5 MB | 0.1M steps |
| Archive every 1,048,576 steps | 16 | 64.6 MB | about 1.05M steps |
| **Archive every 500,000 steps (the T. rex hold stage)** | **28** | **113.1 MB** | **0.5M steps** |
| Archive every 250,000 steps | 51 | 205.9 MB | 0.25M steps |

Every hold stage's budget has been 11M steps since 2026-11-26; at 11M the
T. rex hold stage's archive keeps 26 pairs (about 105 MB).

The result bundle's manifest reads each kept pair once when the bundle is
written. At a cadence of 1,048,576 steps the rule keeps every checkpoint,
so there the cadence sets the resolution. `progress.json`'s
`checkpoints.periodic_timesteps` lists the steps kept.

## Robot drive loads

Before a first run, [check the hardware profile](hardware/ROBOT_PROFILES.md)
for the selected robot and physics revision. Preflight lists unsupported or
missing measurements without starting training.

For the registered Triceratops and Compsognathus robots, start with
`progress.json` → `robot_health`. The `evaluation` entry describes the latest
deterministic panel. The `training` entry covers the current rollout with
finished episodes or the last nonempty one, with worker counts since start
or resume. Both include failed episodes and timeouts. Empty blocks mean no
results yet. A missing measurement is unknown. Check coverage before
interpreting a zero. In the notebook the trainer prints advisory warnings.
TensorBoard records `robot_eval/` and `robot_rollout/` scalars.

A hit means the absolute delivered torque reached at least 99% of the
**episode's** force cap in that direction on a physics step. These models
have direct unit-gear hinge servos. The percentage describes simulated
actuator authority. It says nothing about allowable continuous torque,
temperature or component strength. Action saturation describes a policy
command and can disagree with the measured torque.

For example, a front pitch servo limited to 19.4 N·m can reach its cap
between two 50 Hz samples even though its nominal cap is 21 N·m. The new
measurements use every physics interval, 1 ms on Triceratops and 2 ms on
Compsognathus. Existing force fractions in the balance, energy, rollout
and checkpoint trace reports retain their original windows and sampling
rates. They now use each episode's own limits. Earlier randomized runs
could have used a prior reset's limits. Historical files stay as recorded.

### Investigate a warning

1. Read the step, drive and episode in the warning. Evaluation alerts fire
   on first occurrence, on the second consecutive comparable panel and
   every tenth consecutive panel thereafter. Recurrence requires the same
   drive, command family and 0.025 m/s speed bin. A gap in coverage breaks
   the streak. Training workers also report between evaluations, with
   warnings limited to one per kind per 10,000 timesteps.
2. In `training/` join `eval_robot_health.csv` to `eval_episodes.csv`
   by `timesteps` and zero-based `episode`. The robot file has one row per
   drive and episode, schema `mesozoic.robot-health/v3`. Check the panel
   seed, worker index, within-worker episode ordinal, model revision,
   effective and nominal caps, desired speed and heading. Replay the same
   panel sequence from its seed, including earlier resets. An evaluation
   timestep alone does not guarantee a saved policy. For checkpoint
   replay use the matching normalization statistics.
3. Compare `peak_nm`, `peak_fraction`, `rms_nm`, `near_limit_events`,
   `near_limit_ms` and `longest_near_limit_ms`. Rank exposure by longest
   continuous run, total time and peak fraction, in that order. Read
   `any_near_limit_ms` once per episode because it combines simultaneous
   hits. The highest RMS drive can be different. Times are seconds from
   the beginning of the episode, starting at zero. `startup_` covers the
   settling prefix and `settled_` the remaining steps. A zero-length
   window has blank cells. Unprefixed metrics include startup and the
   terminal interval. For the worst affected drive, `event_nm_json` holds
   up to 21 signed samples around its first hit, starting at
   `event_start_s` with interval `sample_dt_s`.
4. Inspect the last six evaluations in the training history HTML or the
   full `robot_health` series in its JSON. The drive CSV follows the
   evaluation ledger's checkpoint and final flush cadence. A same-stage
   resume keeps rows through the loaded step and starts new warning
   streaks. Old runs without the file have no drive history section.

Set `MESOZOIC_ROBOT_ROLLOUTS=0` before launching training to skip the
additional worker measurements when throughput matters. Standard scheduled
evaluations and final behavior evaluations still measure drive loads.

The worker wrapper passes summaries only at episode end, including with
subprocess vectorization. Neither the policy observation nor its reward
changes. These reports do not stop training, rank checkpoints or alter
certification. A behavior run writes separate
`behavior_train_robot_health.json` at periodic saves and training end, and
`behavior_eval_robot_health.json` at evaluation end. The latter identifies
the episode, terrain and command event at peak and first hit. Foot loads
there are control-step minima, so they need not coincide with the peak
physics interval.

### Read the load and margin reports

Start with `robot_health.evaluation.loads` in `progress.json` or the
**Drive and part margins** table in training history. Each column identifies
the component and episode that produced its own extreme. A peak torque,
smallest headroom and longest time near a limit can all occur on different
drives. Estimated part peaks have separate columns for force and moment.
The JSON counts rows with verified demand, measured stop torque, estimated
part loads and applicable part ratings. Inspect coverage before drawing
conclusions. Unknown fields are null in JSON or empty in CSV.

The robot ledgers share `timesteps`, `episode`, model identity, physics
revision, stage and command metadata. The trainer flushes them atomically
at checkpoints and on exit. A resume can mix earlier v1 or v2 drive rows
with v3 rows. The new measurements remain blank for the older rows.

| Stage file | What to inspect |
| --- | --- |
| `eval_robot_health.csv` | One row per actuator. Compare policy and target clipping, demand, delivered load and component references. |
| `robot_rating_profile.json` | Versioned `mesozoic.drive-ratings/v1` mapping from drive to joint, component, evidence, voltage, mounting, ambient, gearing, efficiency and supported load cases. |
| `robot_hardware.json` | Resolved profiles keyed by `hardware_digest` under `profiles`. The same digest identifies each evaluation and its rows across the four robot ledgers. |
| `eval_robot_joints.csv` | One row per hinge, including passive ankles. Inspect signed travel, spring and damping loads, and joint-limit reactions. |
| `eval_robot_power.csv` | One row per evaluation episode with calibration coverage, missing-data reason and supported bus estimates. |
| `robot_calibration.json` | Optional archive of validated calibration profiles keyed by the combined measurement and hardware hash, including evidence, ranges and held-out errors. |
| `eval_robot_parts.csv` | One row per mapped Triceratops foreleg load path. See [geometry, assumptions and cycle counts](reviews/ROBOT_PART_LOADS.md). Compsognathus has no part mapping. |

Training history starts a new comparison table when the hardware digest
changes. A same-stage resume preserves previous profiles. The archive
keeps an older rating export under `legacy_rating_profile` when present.
Rows predating hardware tracking retain an empty digest and are never
assigned the current profile.

**Follow the signal through the controller.** The deterministic Gaussian
policy's `policy_clipped_fraction` measures how often SB3 clipped its raw
mean, when the prediction can be checked against the action sent. This is
unknown for SAC. At the environment input, `action_clipped_fraction` counts
values outside the normalized box and `action_bound_fraction` includes
values exactly on the boundary. Internal guide clipping is unobserved.
After filtering and `delay_steps` physics intervals, `target_clipped_fraction`
counts the substeps when MuJoCo clamps the applied control. The servo's
unconstrained demand uses its live gain and bias, actuator length and
velocity from that same substep. The report requires the force-limited
reconstruction to match MuJoCo's delivered torque throughout the episode.
Check `demand_coverage`, `law_max_error_nm` and the synchronized
`demand_peak_*` fields.

**Separate saturation from rating comparisons.** Negative
`simulation_headroom` means demand exceeded the episode's active cap in
the requested direction. `demand_clipped_ms` measures actual clipping.
For example, on Triceratops physics revision 2 with the guide used before
22 December 2026 (commit `36f0ffb8`), seed 3042, the front-left pitch drive spent 17 ms at or above 99% during 20 s. Its
peak demand was 19.794 N·m against a 19.416 N·m cap. Clipping lasted 1 ms.

* `rolling_1s_rms_nm` and `rolling_5s_rms_nm` are maxima over complete,
  overlapping windows of delivered torque. A window never crosses a reset.
  `torque_squared_n2m2s` integrates torque squared in N²·m²·s. A stationary
  loaded hold can accumulate exposure while signed mechanical work
  (`work_j`) is zero. These metrics also reach rollout workers and behavior
  reports. Worker summaries keep separate maxima in `loads`.
* Headroom is `1 − load / allowable` in the same frame. Negative values
  remain visible. The Triceratops [design review](reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md)
  supplies a **provisional** 48 V, 27 °C, conductive-mount scenario.
  The continuous references are 7.5 N·m at X4 output and a 12 N·m stand-in
  at X6-60 output, with a 0.90 factor on flexion. Compare full-episode
  and 1 s and 5 s RMS using `continuous_headroom`, `rolling_1s_headroom`
  and `rolling_5s_headroom`. These screens assume a constant continuous
  reference. The separate X4 `motoring_headroom` uses the provisional
  torque-speed curve, excludes braking and flags out-of-range speed.
  Neck and tail servo saturation is unmodeled.
* The [Compsognathus design](reviews/COMPSOGNATHUS_ROBOT_DESIGN.md) supplies
  reference ratings at 12 V for a regulated 11.5 V system. Continuous margins
  remain unknown. Neither robot has a verified peak-duration envelope, so
  `peak_headroom` remains unknown. The foreleg model has no verified
  structural allowables. A motor cap cannot establish a bearing or bracket
  rating. No temperature, fatigue life or safety verdict is inferred.

**Inspect stops and compliance.** Negative `min_travel_deg` measures travel
past a simulated soft stop. `peak_stop_nm`, `stop_impulse_nms` and
`stop_dwell_ms` measure absolute joint-limit reactions. `stop_strikes`
counts new contacts, including a switch to the opposite end. A sustained
contact crossing the settling boundary counts as one strike. Compare
`peak_spring_deflection_deg`, `peak_spring_nm` and `peak_damping_nm` across
startup and settled windows. On the drive row, `tracking_peak_error_rad`
uses the delayed target. Compare the foot load and slip at that instant
with `home_preload_rad`, the keyframe target offset. Rigid link flex remains
unknown. Tracking error alone cannot establish compliance.

The trainer warns on negative 1 s or 5 s RMS headroom, a negative part
margin, travel beyond a soft stop, or a load outside the provisional
motoring curve. It reports the first affected panel
per component and metric and every tenth consecutive panel. A later
first occurrence on a different component is reported even if another
component remains worse. These advisories use the same evaluation step as
the TensorBoard scalars.

### Continuous robot replay

Run from the repository root. This example runs the fixed guide once,
then repeats the same seed with one change per trial.

```bash
python -m environments.shared.scripts.robot_load_replay \
  --species triceratops_horridus --embodiment robot --stage locomote \
  --controller guide --seed 3042 --duration-s 60 \
  --stiffness-scale 0.8 --backlash-deg 1 --payload-kg 0.5 --delay-ms 20 \
  --out-dir scratch/robot-loads
```

Use `--controller zero` for zero actions or `--controller checkpoint` with
`--model` and its matching `--vecnorm` to replay a trusted policy. The
controller and normalization stay frozen. The guide requires Triceratops
Locomote. `--stiffness-scale` multiplies the live stiffness of the joints in
the hardware profile's `ankle` spring group. Pass `--spring-group NAME` to
select a different declared group. Each trial reports the group and scale.
The backlash scenario adds a reversal gap to servo targets and cannot model
tooth impacts.

`robot_load_replay.json` (`mesozoic.robot-load-replay/v2`) stores the resolved
`hardware_profile` and `hardware_digest` shared by all trials. If the profile
is missing or incompatible, check `hardware_reason`. Raw simulated loads
remain available. An explicit bench or spring comparison needs a matching
profile and fails before the first trial if it is unavailable.

The report also records the seed, controller, source task and plant,
rating profile, scenario settings, drive, joint and part measurements,
elapsed time and reason for stopping. Each trial has a single reset and
ends at a fall or the time limit. Compare
`stage_prefix_torque_sha256` at equal prefix lengths to check the standard
horizon. Paired drive differences require equal elapsed times. Output must
be outside the run directory. A 60 s trial does not establish thermal
equilibrium.

### Robot current and temperature

Use the [bench evidence and input contract](reviews/ROBOT_BENCH.md) to
interpret these two independent sections of the scheduled evaluation or
continuous replay. Rollout summaries between evaluations retain mechanical
load proxies only.

- The Triceratops **provisional vendor screen** in `evaluation.loads`
  compares estimated phase RMS current, mean winding copper loss and time
  above rated speed under the reference supply assumption. Inspect
  `reference_` columns per actuator. No battery or temperature estimate
  follows from these comparisons.
- The **calibrated** section in `robot_health.evaluation.power` in
  `progress.json`, training history and replay `trials[].power` has status
  `unavailable`, `partial` or `validated`. Check coverage and the profile ID
  before comparing runs. Validation means the supplied trials met the
  stated tolerances. Hardware safety remains undetermined. The unconfigured
  default keeps all calibrated measurements unknown.

Use `MESOZOIC_ROBOT_BENCH` in training or `--bench` for a replay.
Inspect the power ledger for simultaneous peak discharge and return current,
1 s and 5 s RMS, minimum voltage, sag, discharge, regeneration and net Wh.
Inspect drive rows for `phase_peak_a`, `phase_rms_a`, `loss_energy_j`,
and the `case_` and `winding_` columns. Each sensor has its own peak,
signed headroom in °C, time above limit, first time to limit, projection
under constant mean loss, cooldown and validation error where supported.
The trainer warns on negative temperature headroom and records available
panel statistics under `robot_eval/power_*` in TensorBoard. Episode
temperatures start from ambient, including after any reset.

## Which model records what

The standard training callbacks record `train_episodes.csv`, rollout
diagnostics, `eval_episodes.csv`, reward terms split by outcome and,
on PPO, `policy_probe.npz`. In-process evaluations with the default
report extensions collect generic balance and force keys for every model.
The Hold screen follows the configured gate. The probe and leg DC columns
require a matching pair of sagittal position servos.

| Model | Box pad keys | Span, tip and ankle keys | In-training Hold screen | Training touch shares | Probe ankle pairs |
|---|---|---|---|---|---|
| Tyrannosaurus rex | yes | yes | yes | `pad`, `toe_d2`, `toe_d3`, `toe_d4`, `digits` per foot | 1 |
| Compsognathus longipes (Anatomical) | yes | no | yes | no | 1 |
| Compsognathus longipes (Robot) | yes | no | no | no | 1 |
| Dibothrosuchus elaphros | yes | no | no | no | 2 |
| Velociraptor mongoliensis | no | no | yes | no | 1 |
| Brachiosaurus altithorax | no | no | no | no | 2 |
| Allosaurus fragilis | no | no | yes | no | 1 |
| Triceratops horridus (Anatomical) | no | no | yes | no | 0 |
| Triceratops horridus (Robot) | no | no | yes | no | 0 |

Behaviour stages trained by `train_behaviors.py` build their own callbacks
and get none of these, nor `progress.json`.

## Compatibility and verification

The display-name change kept run directories, replay filename IDs, semantic
stage IDs, recipe labels, W&B resume IDs and filter tags (W&B has since been
removed), and checkpoint
loading contracts stable. Decision D-D33 later renamed the species IDs and
added the embodiment to run directories, replay names and W&B IDs, so runs
recorded under the old IDs no longer resolve. The Drive summary formats copies
of its dataframes: raw records and CSV exports retain their species and
embodiment IDs and recorded stage names. Existing
completed bundles are not rewritten; re-rendering historical reports maps
`balance` to Hold (Stance before decision D-D82) without changing their payloads or verdicts. A stage
resumed after this change records the new stage name, `stance` (`hold` since decision D-D82), in its
rewritten `stage_config.json`.

The config-name change deliberately changes twelve config-view golden
hashes: PPO and SAC for each of the six hold nodes. All other 637 lines of
the 649-line digest snapshot remain equal, including plant identities,
policy interfaces, task and gate digests, hyperparameters, behavior recipes,
and reward captures. No physics or policy-interface revision is required.

Regression coverage checks the display names through the
summary writers and notebook displays/exports, the hold and recover
replay producers, and snapshot collection
without changing simulation state or fabricating quadruped support; on each
biped, the stance width, foot position, pelvis-over-support and leg
home-error columns at its own foot sites and leg joints; and, on T. rex, that
the shared snapshot keeps every column
`capture_tyrannosaurus_rex_stance_snapshot` records, with its value.

The rendering check serializes and reloads a tiny untrained PPO and matched
VecNormalize pair for each model, with deterministic zero actions and a
six-step horizon. It produces six videos and two CSVs per model, checks
the encoded frame counts and durations with `ffprobe`, and inspects all
eighteen camera views. These short runs verify artifact production and
playback; they are not evidence that a trained policy passes its hold gate.
