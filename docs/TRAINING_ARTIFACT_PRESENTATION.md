# Training artifact names and stance replays

Human-facing training output uses the model display names from
`configs/species_manifest.toml`, through `model_display_name()`: the species
display name followed by the embodiment label, such as "Tyrannosaurus rex
(Anatomical)" or "Compsognathus longipes (Robot)" (decision D-D33). Stage
headings use `stage_display_name()`: the historical `balance` name is shown
as **Stance**, and the six current stance configs record `name = "stance"`.
This applies to CLI logs, text summaries, gate and probe reports, plot
legends, notebook tables and the public catalog.

| Species ID | Embodiment | Model display name | Stance gate |
|---|---|---|---|
| `velociraptor_mongoliensis` | `anatomical` | Velociraptor mongoliensis (Anatomical) | `stance_quality_heading/v1` |
| `tyrannosaurus_rex` | `anatomical` | Tyrannosaurus rex (Anatomical) | `stance_quality_heading/v1` |
| `brachiosaurus_altithorax` | `anatomical` | Brachiosaurus altithorax (Anatomical) | `reward_and_length/v1` |
| `dibothrosuchus_elaphros` | `anatomical` | Dibothrosuchus elaphros (Anatomical) | `reward_and_length/v1` |
| `compsognathus_longipes` | `anatomical` | Compsognathus longipes (Anatomical) | `stance_quality_heading/v1` |
| `compsognathus_longipes` | `robot` | Compsognathus longipes (Robot) | `stance_quality/v1` |

Consistent presentation does not imply identical anatomy or certification
criteria. The gate kind remains visible in each report. `stance` and `recover`
are **recipes**: `stance`, the stance stage's id and its label, resolves to the
stance stage on every model, and `recover`, on the anatomical Tyrannosaurus rex
and both Compsognathus embodiments, through stance and recovery (decision D-D35;
before it the stance label, then `stand`, resolved through both there). The
stance label was `stand` until decision D-D38, which refuses `stand` naming
`stance`. Their recovery outputs are labeled **Recovery**.

## Shared replay layout

Stance and recovery stages use the same replay outputs for every model.
When both checkpoint pairs are present and rendering dependencies are
available, each stage writes eight files under `replays/`:

| Checkpoint role | Files |
|---|---|
| Selected | `<species>_<embodiment>_<algorithm>_<stage>_selected.mp4`, `_selected_side.mp4`, `_selected_front.mp4`, `_selected_stance.csv` |
| Final | `<species>_<embodiment>_<algorithm>_<stage>_final.mp4`, `_final_side.mp4`, `_final_front.mp4`, `_final_stance.csv` |

`<species>` and `<embodiment>` are the model's two IDs
([SPECIES_NAMING.md](SPECIES_NAMING.md)) and `<stage>` is the existing artifact label,
such as `stage1` or `recovery`. The selected replay uses the same
`select_handoff_checkpoint()` choice and matched VecNormalize statistics
as the gate report and the next-stage handoff. The final replay uses the
final checkpoint and its own statistics. Missing pairs and rendering
failures are reported through the existing artifact-generation logging.
An unpaired final checkpoint is skipped, just like an unpaired selected
checkpoint, rather than silently replayed with unnormalized observations.

The default, side, and front cameras record **one rollout**, with one
policy prediction and physics step per frame. Side/front views share fixed
angles and preserve each species' tracking body and default camera distance.
Tyrannosaurus rex keeps its historical 3.4 m side/front framing;
Brachiosaurus uses a 9 m front view to include its tall neck.

Playback uses `fps = 1 / env.dt`. The four 0.01 s models produce 100 fps
videos; both Compsognathus embodiments use 0.02 s steps and 50 fps. A recording
lasting 10 s in simulation lasts 10 s on playback. Historical videos used
50 fps universally, making 0.01 s recordings play at half speed.

Each stance CSV has one row per frame, with `step`, elapsed `time_s`,
`reward`, `terminated`, `truncated`, and common `root_*` position/orientation
columns. It also preserves measured scalar environment info. The four bipeds
add the historical T. rex joint, foot, head, and tail diagnostics, measured
at each species' own foot sites and leg joints (below). Unavailable
measurements stay absent. In particular, the two front-foot contacts of a
quadruped are not converted into a fabricated whole-animal support verdict.

On Brachiosaurus and Dibothrosuchus, the raw `r_foot_contact` and
`l_foot_contact` columns are the **front**-right and front-left touch
forces: their envs report the `fr` and `fl` feet under these biped names,
beside `rr_foot_contact` and `rl_foot_contact` for the hind feet. The names
are kept because the diagnostics callback, episode metrics and plots read
them. Quadruped CSVs have no support, foot-position, or leg-home columns;
the Dibothrosuchus CSV has the pad columns below.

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

Every model whose `FOOT_SUPPORT` sole is a box adds two columns per such
foot, named by the floor-truth recorder's foot label (`r`/`l`, and
`fr`/`fl`/`rr`/`rl` on the Dibothrosuchus):

| Column | Meaning |
|---|---|
| `<label>_sole_cop_fore_aft` | The step's signed fore-aft centre of pressure on the pad, in pad half-lengths, positive toward the toe (`+1` the toe edge, `-1` the heel edge) |
| `<label>_digit_share` | The step's floor force on the foot's digits (its `FOOT_SUPPORT` support geoms other than the sole) over the whole limb's floor force |

They come from the floor-truth recorder
(`environments/shared/gait/recorder.py`), attached to the replay env for
the replay only, and are reduced by
`environments/shared/gait/pad_telemetry.py`'s `pad_step_columns`. The CoP is
the stance gate's measurement, normalized as `stance_quality/v2`'s
`max_sole_cop_fore_aft` reads it. A cell is empty on a step the gate counts as
unloaded: no floor force on the pad, or no pad contact above 0.1 N. The gate
counts such a step as 1. So the gate's per-foot statistic over any window is
the mean of `|value|`, with an empty cell read as 1. The digit share is empty
on a step the limb carries nothing. The column is absent, not empty, on a
foot that declares no digits (the Compsognathus robot's sole and every
Dibothrosuchus foot).

The pad columns cover the four box-soled models: Tyrannosaurus rex, both
Compsognathus embodiments and Dibothrosuchus. The Velociraptor's capsule feet
and the Brachiosaurus's ellipsoids have no box pad, so their CSVs have no pad
column, just as their gates have no fore-aft CoP.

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
feet is `stance_quality/v2`'s report-only `max_foot_cop_fore_aft`. The load
position is empty on a step its digit carries nothing.

### Biped feet and leg joints

| Model | Foot site (`r_`/`l_` columns) | Leg joints |
|---|---|---|
| Velociraptor mongoliensis (Anatomical), Tyrannosaurus rex (Anatomical) | `r_foot`, `l_foot` | `r_*`, `l_*` |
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

On every biped, `stance_width` is the world-frame lateral offset `|Δy|` of
the two foot sites, as on T. rex before. T. rex and the anatomical
Compsognathus also report an env `stance_width`: the planar distance between
the same two sites, which their stance-width rewards read and which the
floor-truth gate's stance width (`max_settle_stance_width_change_m`)
measures on every species whose gate bounds it (T. rex, Velociraptor and the
anatomical Compsognathus). The CSV column replaces it, and
`hypot(stance_width, foot_fore_aft_offset)` recovers it exactly. The env's
`stance_width_target`, `stance_width_error` and `stance_width_quality`
columns stay in that planar distance, so compare them with the hypot, not
with the CSV's `stance_width`. Leg home
errors compare each side's hip pitch, hip roll, knee, and ankle with the
`home` keyframe, with per-leg and per-joint means; the robot's hip yaw and
ankle roll are not included. The robot's env has no leg-home-pose reward
term, so its CSV has these errors but no env `leg_home_pose_error`.

## Evaluation telemetry: `gate_progress.npz`

Each training stage directory holds `gate_progress.npz` beside
`diagnostics.npz` and `evaluations.npz`. `StageGatePlateauCallback`
(`environments/shared/eval_diagnostics.py`) rewrites it after every periodic
evaluation (every `eval_freq` steps, 100,000 by default since 2026-11-28, 50,000 before). It is measured on the
deterministic policy over the evaluation panel: `max(30, min_eval_episodes)`
episodes, 40 on the stance stages that declare it. Every array has one
value (or one row) per evaluation, aligned with `timesteps`. A key a run
cannot supply on every evaluation is dropped rather than written misaligned.
The file is report-only. No gate verdict, checkpoint selection or reward
reads it. The opt-in hop watch reads only its `unsupported_duty`. The
posture-drift advisory (below) reads its fore-aft over-bar fractions and,
for the line it prints, the latest row's signed per-foot centre of
pressure. The posture-trend advisory reads the same fractions and the
signed per-foot centre-of-pressure series.

| Keys | Meaning |
|---|---|
| `timesteps` | The training step of each evaluation |
| `full_horizon_fraction`, `duty_episodes`, `unsupported_duty`, `unsupported_duty_ucb`, `bilateral_support_duty`, `mean_reward` | The stance panel's gate quantities, as `curriculum/stance_gate.py` reduces them |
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
| `touch_pad_share_<label>_median` | A model whose feet have a pad touch sensor beside digit ones (the T. rex and the Velociraptor), per foot: the median pad share (`eval_episodes.csv`'s `<label>_touch_share_pad`) over the evaluation's episodes that ended at the time limit (cause `truncated`) and are measured on that foot. Read off the touch sensors, with no recorder |
| `touch_pad_share_lighter_median`, `touch_pad_share_lighter_min` | The same models: per episode, the smaller pad share of the feet; its median and its least value over the `truncated` episodes measured on every foot |
| `touch_pad_share_abs_r_minus_l_median` | The same models (feet `r` and `l`): the median of `\|r - l\|` of the pad shares over the `truncated` episodes measured on every foot |
| `touch_pad_share_episodes` | The same models: the number of `truncated` episodes measured on every foot, the episodes behind the three cross-foot keys |
| `leg_achieved_<left>_minus_<right>_<joint>_deg`, `leg_achieved_<left>_<right>_mean_<joint>_deg` | Per left/right foot pair and joint (`hip_pitch`, `hip_roll`, `knee`, `ankle`), on every model the callback can describe that has such a pair: the achieved counterpart of the leg DC, read off `qpos` with no recorder. Each side's hinge offset from the model's `home` keyframe, signed per side (below), averaged over the evaluation's post-settle readings; left minus right, and the mirror-even mean, in degrees |
| `eval_seconds` | The evaluation's wall-clock duration (s), the capture callback's reductions and ledger rows included |
| `wall_time_s` | The wall-clock seconds from this session's training start to the end of the evaluation; it restarts with each session |

The pad and leg DC keys exist so that an asymmetric pad posture is visible
when it forms. In the 2026-10-11 T. rex stance run, the left-right leg offset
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

The pad values use the floor-truth recorder
(`environments/shared/gait/recorder.py`), reduced by
`environments/shared/gait/pad_telemetry.py`. The recorder is attached to the
evaluation env for the evaluation only and never to the training envs. It
reads the physics without writing it, so the evaluation itself is unchanged.
It adds about a third to each evaluation's simulation time on the four
box-soled models (+34 % measured on the T. rex); the other two attach no
recorder. The pad keys follow one rule, the same as the replay CSV's pad
columns:

- A field exists for a foot only if the foot has what the field measures.
  The CoP keys exist for every foot whose `FOOT_SUPPORT` sole is a box: the
  Tyrannosaurus rex, both Compsognathus embodiments and the Dibothrosuchus.
- The digit share exists only on a box-soled foot with digits: the Tyrannosaurus
  rex and the anatomical Compsognathus.
- The Velociraptor and the Brachiosaurus have no pad key: they have no box pad.
  The Velociraptor's `touch_pad_share_*` keys (below) are not pad keys in
  this sense: they read its touch sensors, not the recorder.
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
T. rex, the Velociraptor, the anatomical Compsognathus and both quadrupeds,
that is each joint's own positive direction. On the Compsognathus robot it is
the negative direction of every leg joint except the right hip pitch. The
2026-10-11 T. rex run's mean action reads -3.2° at the ankle and -2.1° at
the knee: its left ankle and left knee were commanded below the right ones.

Under the anatomical Compsognathus's softcubic leg map, this is the target of
the mean action rather than the mean target. The two differ by the map's
curvature times the tremor's variance. A pair is read only when both joints
are unit-gear hinge position servos, so that a control value is an angle, and
when both axes lie within about 45° of the leftward axis. Every model's hip
pitch, knee and ankle pass, so the keys exist on all six. Each side's joints
use the prefix of its `FOOT_SUPPORT` foot site (`r_knee`, or `right_knee` on
the Compsognathus robot).

The roll-rail keys follow the pad keys' rule: they exist on the box-soled
feet only, so they add no recorder to any model. The Brachiosaurus's
ellipsoid soles have a tilt the gate would read, which includes the pitch
the feet are authored at (16 to 19°), and no corners; recording it would
attach the recorder to every Brachiosaurus evaluation (45% more evaluation
time, measured) for a bar no Brachiosaurus stage declares, so it is left
out. A roll-rail key is NaN where no full-horizon episode measured it; the
corner lift also when a sole had no finite corner reading in the window. An
episode whose roll rails cannot be reduced reads NaN on them alone (logged
once); its pad and whole-foot values stand.

A termination count is 0 for an evaluation in which no episode ended by
that cause. A cause first seen at a later evaluation reads 0 on the earlier
rows, except on rows a same-stage resume carried over from a file recorded
before these counts existed, which read NaN, as does every count of an
evaluation whose causes were not captured. Before the first cause there is
no `termination_` key at all.

The touch-share keys exist so that a foot without a box pad has a live pad
readout. The Velociraptor's arm A runs had none: their right pads' share of
the foot's load fell to 0.007 and 0.093 by 2M steps, and only offline rolls
found it (`docs/investigations/velociraptor_stance_2026_11/TELEMETRY.md`,
item 1). The keys read the touch sensors off `data.sensordata`, so they need
no recorder. They exist on a model whose feet each have one touch sensor on
the pad and at least one on a hinged digit (`rollout_ledger.TouchLayout`):
the T. rex (one on its sole and one on each of digits II to IV) and the
Velociraptor (one on its metatarsus, which carries the metatarsal pad
capsule, `r_mtp_pad` or `l_mtp_pad`, and one on each of digits III and IV).
Both have feet `r` and `l`, so both have all six keys. An episode's pad
share, its `eval_episodes.csv` column `<label>_touch_share_pad`, is the pad
sensor's summed post-step readings over the post-settle window (the steps at
or after `settle_steps`, the terminal reading excluded: at `done` the VecEnv
has already reset) over the summed readings of all the foot's sensors. It is
NaN, the foot unmeasured, when the window is empty, the foot's sum is not
positive or the sensors could not be read. Every key reduces the episodes
that ended at the time limit (cause `truncated`), but not all the same ones:

- `touch_pad_share_<label>_median` takes those measured on that foot. An
  episode unmeasured on one foot still counts in the other foot's median.
- The cross-foot keys (`touch_pad_share_lighter_median`, `_lighter_min` and
  `_abs_r_minus_l_median`) and `touch_pad_share_episodes` take those
  measured on every foot. `termination_truncated` less
  `touch_pad_share_episodes` is the number of `truncated` episodes left out
  of them.
- A foot's median is NaN when no `truncated` episode is measured on that
  foot. The cross-foot keys are NaN when none is measured on every foot, and
  the count is then 0.
- Every key, the count too, is NaN on an evaluation whose shares or
  termination causes were not captured one per episode, or whose reduction
  failed (logged once). Rows a same-stage resume carried over keep the prior
  file's values, and read NaN when that file was recorded before these keys
  existed.

The `leg_achieved_` keys are the achieved counterpart of the leg DC, read
off `qpos` with no recorder, so every model with a left/right foot pair has
them, the Velociraptor and the Brachiosaurus included. The foot pairs are
the leg DC's (`l` and `r`; `fl` and `fr`, `rl` and `rr` on a quadruped),
and a side's hinge is `<prefix>_<joint>` with its foot site's prefix
(`r_hip_roll`). Every pair gets all four joints, eight keys, so the key set
is fixed by the feet. A side's value is `sign * (q - q_home)`: the hinge's
offset from its angle in the model's `home` keyframe (`qpos0` without one),
signed per side so that a mirror-symmetric posture reads the same on both
sides and its left minus right reads 0.

- Hip pitch, knee and ankle take the sign of the hinge axis along the
  leftward axis, as the `leg_dc_` keys do: + is a rotation about the
  leftward axis by the right-hand rule, which swings the segment below the
  hinge backward.
- The hip roll is signed so that + is abduction on either side (the foot
  swings away from the midline), the sign of `eval_episodes.csv`'s
  `<label>_hip_roll_mean_deg`. Its mean is the stance's widening, and its
  left minus right is negative when both feet swing toward the animal's
  right. The Velociraptor's hip roll axes both point forward, so both raw
  angles below home read a negative left minus right and a mean near 0.

Each key pools every post-step reading at or after `settle_steps` of every
episode of the evaluation, fallen ones included, so a longer episode weighs
more. Each episode's terminal reading is left out: at `done` the VecEnv has
already reset, so that state is the next episode's. The action DC behind
`leg_dc_*` pools the same steps plus each episode's terminal step. The
recorder's `leg_q_` keys (below) are instead per-episode window means
averaged over the full-horizon episodes, on the box-soled models only,
without the hip roll. A joint reads NaN on every evaluation when either side
lacks it: no `<prefix>_<joint>` hinge, or one that turns the wrong way at
home (a sagittal hinge whose axis is more than about 45° off the leftward
axis, or a hip roll whose swing of the foot, `axis × (foot site - anchor)`,
is more than about 45° off the side's outward direction). The Triceratops
robot's leg hinges are `<prefix>_roll`, `_pitch`, `_flexion` and `_ankle`,
so only the two `ankle` keys of each of its pairs are read; the other six
read NaN on every evaluation. Every key reads NaN on an evaluation with no
post-settle reading (every episode ended inside the settle window), whose
reads all failed (logged once; a failed read or pooling costs its episode)
or whose reduction failed (logged once), and on rows a resume carried over
from a file recorded before these keys existed.

`eval_seconds` and `wall_time_s` are wall-clock times, so they differ
between any two runs, two runs of one seed included, and an identity check
between two runs' files must leave them out. `eval_seconds`
(`time.perf_counter`) runs from the start of the evaluation's step in the
capture callback (`StageAwareEvalCallback`), before the evaluation env is
reseeded and the recorder attached, to the end of that callback's
publishes. It covers SB3's `evaluate_policy`, its saves of
`evaluations.npz` and `best_model` (with its VecNormalize statistics,
through `callback_on_new_best`) and its logger dump, and the capture
callback's reductions and ledger rows, but not a ledger flush on the
checkpoint cadence. `wall_time_s` (`time.monotonic`) is the time from this
session's training start (the capture callback's `on_training_start`,
which `learn()` calls once it has set the run up) to the end of the
evaluation. It restarts with every session: a resumed run's carried-over
rows keep the prior session's values, and the series drops at the first row
of each session.

Between two rows of one session, the difference of `wall_time_s` less the
later row's `eval_seconds` is the time between the two evaluations spent
outside the timed span. That is training plus every callback's work after
the earlier evaluation's publishes: the ledger flush on the checkpoint
cadence, `StageGatePlateauCallback`'s `gate_progress.npz` write, the
curriculum's supplementary evaluation, checkpoint saves and the watches. So
it overstates the training time alone. It does not hold across a session
boundary, where the clock restarts. Both keys read NaN when unmeasured: no
training start seen, an evaluation not timed, or rows carried over from a
file recorded before them.

A training run that names no model (`model_id=None`) records neither the pad
and roll-rail keys nor the leg DC keys. A run whose evaluation env the
callback cannot describe (no `model_id`, an evaluation env that is not an
in-process VecEnv, or a model the morphology refuses) records none of the
touch-share or `leg_achieved_` keys; it still records `eval_seconds` and
`wall_time_s`. All three groups are behind `report_extensions`.
TensorBoard carries the finite values of the pad, roll-rail and leg DC keys
as `diagnostics/eval_<key>`, and the termination counts as
`terminations/eval_<cause>` (the training rollouts' termination fractions are
`terminations/<cause>`). The touch-share, `leg_achieved_` and timing keys go
to `gate_progress.npz` only, not to TensorBoard, and no gate, plateau
statistic or watch reads them. The names keep them apart from the readers
that pick keys by name: no touch-share key starts with a foot label or ends
in a foot rail's suffix, and the `leg_achieved_` prefix is neither
`leg_dc_` nor `leg_q_`, so `progress.json`'s `posture` block and the gate
progress figure do not take them up.

### Whole-body balance and floor forces

The pad and whole-foot centres of pressure say where each foot carries its
load. They cannot say how close the animal stands to falling over its toes,
or how it holds a lean: the T. rex stance runs that nosedived reached the
toe line with every foot rail still inside its bar. So on a model whose
recorder runs (the box-soled models), each evaluation episode is also
reduced to whole-body balance and force numbers. For the evaluation only,
the recorder is built with its balance capture on. At the last physics
substep of every control step, and once at the episode's first substep, it
copies the whole animal's centre of mass (`subtree_com` of the free root),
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
| `fall_xcom_toe_lead_s` | The same feet: over the evaluation's fallen episodes, the mean time from the XcoM's first step past the toe line in the window to the episode's end (s). Only a fallen episode has the value, so there is no full-horizon mean of it; NaN when no fallen episode passed the toe line |
| `xcom_tip_margin_min_m` | Hinged digits (the T. rex): the XcoM's margin to the digit tips (the forward-most tip of each foot along the heading, averaged over the feet), window minimum (m) |
| `actuator_force_frac_max` | The highest, over the force-limited actuators, of the window mean of `\|F\| / limit` (the upper limit for a positive force, the lower one negated for a negative force) |
| `actuator_force_limited_fraction` | The window fraction of steps on which some force-limited actuator is at 0.99 of its limit or more |
| `actuator_force_frac_per_actuator` | An (evaluations, actuators) matrix: each actuator's window mean of `\|F\| / limit`, averaged over the evaluation's episodes that have a window, fallen ones included, as the action DC is; NaN for an actuator without a force limit |
| `shear_over_normal`, `<label>_shear_over_normal` | The floor's forward force over its normal force, each summed over the loaded window steps, for the whole animal and per limb (+ the floor pushes the animal forward) |
| `<label>_cone_use_mean`, `<label>_cone_use_max` | Per limb: the horizontal floor force over `mu F_z`, with `mu` the limb's load-weighted sliding friction, the fraction of the friction cone used; mean and maximum over the loaded window steps |
| `<label>_ankle_moment_arm_m` | Per foot with a declared ankle (the T. rex): the ankle torque about the leftward axis over the normal force on the limb, each summed over the loaded window steps (m, + ahead of the ankle). It estimates the whole-foot centre of pressure's lever about the ankle from the joint side; it also carries the shear times the ankle's height and the foot's own weight |

The positions are those of the control step's last physics substep, one
physics step (2 ms on the T. rex) before the control boundary, as for every
other recorder field. The CoM's height is measured from the z = 0 plane:
the stance floors are flat.

Two limits of the Hof keys (`hof_*`):

- **Pushes.** The split assumes the floor is the only horizontal external
  force. A recovery stage's env also pushes the animal on a schedule,
  through `xfrc_applied` on its root, and the split does not include the
  push: while one acts, `a` is the floor's share of the CoM's acceleration
  only, not the CoM's acceleration, and the counter-rotation term and its
  RMS take in the push's effect on the floor forces. In one zero-action T.
  rex recovery episode (seed 3042, 561 steps, 40 of them pushed), the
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

The force keys decode the elliptic friction cone, which every model uses;
under a pyramidal cone every force key but the two actuator ones would
read NaN.

The keys follow the pad keys' rule: a key exists only where the model has
what it measures, so no model attaches a recorder it did not attach
before.

- `com_fore_aft_mean_m`, `root_pitch_mean_deg`, `xcom_fore_aft_max_m`, the
  Hof terms, the achieved leg offsets and the force keys but the ankle's:
  the four box-soled models (the Tyrannosaurus rex, both Compsognathus
  embodiments and the Dibothrosuchus).
- The toe and heel margins, `xcom_past_toe_fraction`, `time_to_toe_min_s`,
  `fall_xcom_toe_lead_s` and the ankle moment arm need a declared support
  span and ankle, and the tip margin needs hinged digits: the
  Tyrannosaurus rex only.
- The Velociraptor and the Brachiosaurus have none of them: no box pad, no
  recorder. Their achieved leg angles are the `leg_achieved_` keys (above),
  which need no recorder.
- `leg_dc_<left>_<right>_mean_<joint>_deg` follows the left-minus-right leg
  DC keys: every model.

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

### The in-training `stance_quality/v2` screen

On a stage whose gate is `stance_quality/v2` or the six-heading certificate
`stance_quality_heading/v1` (which applies v2's decision) and whose
recorder runs, every evaluation is also judged by the stage's own v2 bars:
`evaluate_stance_v2_gate(..., in_training=True)` on the evaluation's
episodes, at yaw 0, on the evaluation env's own resets, without the
statue-relative criteria (on the T. rex, `min_avg_reward_statue_ratio`; on
the anatomical Compsognathus, that and `min_foot_load_share_statue_ratio`).
Today that is the T. rex and the anatomical Compsognathus stances. The
Velociraptor's stance (the six-heading certificate since 2026-11-06) has no
box pad and no recorder, so it has no screen. The screen shows during training whether an
evaluation's episodes clear the stage's clean-episode bound at yaw 0. It is
never a verdict: the certificate applies the full decision at six headings
on its own seeded panel after the stage, and no gate, verdict or checkpoint
selection reads these keys.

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
it under `evaluation.screen_v2.skipped`). The names keep the screen apart
from a verdict: `screen_v2_yaw0_bars_met` says what it is; no key is the
recorded-history gate's `stance_clean_count` (`reporting/gates.py`), so
nothing reads the screen as one; the per-criterion counts end in `_count`,
so that no key ends in a foot rail's suffix (`..._sole_cop_fore_aft`),
which the posture readers would take for a foot; and TensorBoard files them
under their own namespace, `screen_v2/`, apart from
`diagnostics/eval_gate_met`.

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
earlier T. rex stance screens, every series two warn on, three warn on too,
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

### The gate progress figure

When a stage ends, `generate_stage_artifacts` draws
`figures/gate_progress.png` from `gate_progress.npz`
(`visualization.plot_gate_progress`): one panel per group the file holds,
against millions of steps.

1. The mean reward, with the zero-action statue's reward when the run
   captured one, and the full-horizon fraction.
2. The signed per-foot pad and whole-foot centres of pressure, with each
   declared bar at plus and minus.
3. Each rail's over-bar fraction, with `PostureDrift`'s 0.5 and
   `PostureTrend`'s 0.1 dashed.
4. The screen's `screen_v2_clean_lcb` against the stage's
   `min_clean_stance_lcb`.
5. `com_fore_aft_mean_m` and `xcom_toe_margin_min_m`, with 0.
6. The leg DC, left minus right and mirror-even: commanded (`leg_dc_`,
   solid) and achieved (`leg_q_`, dashed).

It draws none of the touch-share, `leg_achieved_` or timing keys. It is
drawn after the other figures in its own guard, so a failure costs this
figure only. To plot a run while it trains, from a copy of its stage
directory (a Drive download): `python
environments/shared/scripts/plot_gate_progress.py <stage_dir> [--out
PNG]`. It reads the bars from the copy's `stage_config.json` and writes
`gate_progress_<stage dir name>.png` in the current directory. It refuses
an `--out` inside the run directory (the nearest ancestor holding
`provenance.json`): a result bundle's manifest hashes every file there, and
verification rejects a file it did not list.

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
  walk's dominant term, beside the other terms on a live stage whose
  command config pays it (`tracking_weight` above 0), as a heavier black
  line: the other terms take tab10 colours by index, which wrap every ten
  terms, so the tracking term would otherwise share its colour and line
  style with an active walk term. A command-free stage has no such series
  and draws what it drew before.
- `figures/command_gate_progress.png`
  (`visualization.plot_command_gate_progress`): the kind's gate-progress
  view. One panel per gated statistic (walk: the cruise survival and success
  bounds and the stand success fraction; follow: the survival and success
  bounds, and the paired difference when declared), each with every handoff
  candidate's value on the selection panel (`models/handoff_choice.json`;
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
directory and copy them into the stage's `figures/` with `atomic_copy`:
the notebook's post-stage pipeline (`generate_stage_artifacts`) and the
command-line curriculum's post-training judge alike, so a runtime that dies
mid-draw leaves no half-written png on a Drive mount. The copy runs even
when a draw raises or is interrupted (Ctrl-C, a Colab interrupt), so the
writer first removes the failed figure's partial file: the stage's
`figures/` then holds no copy of that figure. Each trace row carries
the checkpoint digest it was rolled on, and the tracking figure draws only
the rows of the report's handoff, so a trace of another pair never appears
as this one's. Nothing reads the trace or the figures: they are
report-only.

## Evaluation episodes: `eval_episodes.csv`

`gate_progress.npz` keeps one value per evaluation, a mean over its
episodes. Each stage directory also holds `eval_episodes.csv`, one row per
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
RESUME cell drops those rows too, but a stage judged or backfilled from its
newest checkpoint instead of resumed lacks them in its training history.
Mid-run, the file on Drive lags the evaluations by up to one checkpoint
interval (100,000 steps on the notebook's cadence).
A same-stage resume keeps the previous session's rows at or
before the resumed step. It does so where it seeds `gate_progress.npz`:
when the resume can seed the evaluation history from the stage's
`evaluations.npz`. When that file is missing, unreadable or holds another
panel size, this file, `train_episodes.csv` and `policy_probe.npz` start
again with the resumed session's rows. Floats are written in full
(`repr`), `nan` where not measured, and a column whose values the
evaluation could not align with its episodes reads empty.

| Columns | Meaning |
|---|---|
| `evaluation`, `timesteps`, `episode`, `env` | The evaluation's index and training step, the episode's index in it, and the evaluation env it ran on |
| `return`, `length`, `full_horizon`, `cause` | The episode's return and length (in `evaluations.npz`'s order), 1 when it reached the horizon, and how it ended: `truncated`, the env's `termination_reason`, or `terminated` |
| `screen_v2_clean`, `screen_v2_reasons` | Where the screen runs: 1 when the episode met every bar the screen applies, and the bars it failed, `;`-joined |
| `saturated_actuator`, `saturated_actuator_fraction`, `saturated_actuator_positive_share`, `saturated_actuator_ties`, `actuators_saturated` | Where the recorder runs: the actuator behind the episode's `max_actuator_saturation_fraction` and its sign. The name (text; empty when no actuator saturates or the window is unmeasured) of the actuator with the largest fraction of post-settle window steps at `\|action\| >= 0.99`, the lowest index on a tie; that fraction, the screen's metric bit for bit (the same window, threshold and NaN rule: 0 when nothing saturates, `nan` unmeasured); the share of its saturated steps commanded positive (1: all at +1, 0: all at -1; `nan` when none is named); the other actuators tied at that fraction; and the actuators with at least one saturated window step. Report only, in this file only |
| `spawn_stance_width_change_m`, `<label>_spawn_tilt_deg` | Where the recorder runs: at the episode's first substep, the largest change of a foot pair's horizontal distance from the home pose (m), and each box sole's tilt (degrees). In this file only |
| `<label>_sole_cop_fore_aft`, `<label>_sole_cop_fore_aft_gate`, `<label>_digit_share`, `<label>_foot_cop_fore_aft`, `<label>_foot_cop_fore_aft_gate`, `<label>_toe_margin_nm`, `<label>_sole_tilt_deg`, `<label>_sole_corner_lift_m` | Per foot, where it has them: the episode values whose full-horizon means `gate_progress.npz` holds |
| `max_sole_cop_fore_aft`, `max_foot_cop_fore_aft`, `max_sole_tilt_deg`, `max_sole_corner_lift_m` | The episode's maxima over the feet, the per-episode numbers the gate's rails read |
| The balance and force keys | The episode's own values of the keys in the balance table above, with `xcom_toe_lead_s` in place of its fall mean (NaN on an episode that did not fall) |
| `head_tip_height_mean_m`, `head_tip_height_min_m` | Where the recorder runs: the head tip's height over the post-settle window, its mean and minimum (m above the floor plane `z = 0`; a heightfield's local height is not subtracted). The model's `head_tip` site, else `snout_tip`, read at each control step's boundary substep, as the recorder reads the feet and the root: bit for bit the env's own `info["head_tip_z"]` on flat ground, one physics step before forward kinematics at the control boundary would read it (on stance3's walking parent, at most 3.8e-5 m per episode in the mean and 2.9e-4 m in the minimum on physics r9, 4.7e-6 m and 6.3e-5 m on r10; measured). In this file only |
| `neck_pitch_mean_deg`, `head_pitch_mean_deg` | Where the recorder runs: the window mean of the neck's pitch (the sum over its pitch hinges, `neck_pitch` or `neck_<n>_pitch`) and of the `head_pitch` hinge, each from its home keyframe angle and signed about the animal's leftward axis, so + pitches the head down (nose down), in degrees, at the control boundary. Every model's hinges have home 0 and point left today, so these are the joints' own angles. In this file only |
| `<label>_hip_roll_mean_deg`, `<label>_hip_roll_max_abs_deg` | Where the recorder runs, per foot: the window mean of its leg's hip roll hinge (`<prefix>_hip_roll`, the prefix of the foot's reference site) from its home angle, signed so + is abduction (the foot away from the midline) on either side, so a mirror-symmetric posture reads the same on both legs; and the window maximum of its absolute angle from home, unsigned. Degrees. In this file only |
| The body columns | Where the recorder runs, after the posture columns: the commands, tail and body posture, energy, drift and slip, and the four `MjData` extras of "The body columns" below. In this file only |
| `<label>_touch_share_pad`, `<label>_touch_share_<stem>`, `<label>_touch_share_digits` | On a model whose feet have a pad touch sensor beside digit ones (the T. rex and the Velociraptor), recorder or not: the training ledger's touch shares of the episode ("The touch-share and `live_` columns" below). `gate_progress.npz`'s `touch_pad_share_` keys reduce the pad column |
| `live_root_roll_mean_deg`, `live_root_roll_last_deg`, `live_com_lateral_mean_m`, `live_com_lateral_last_m`, `live_spawn_root_vel_fore_aft_mps`, `live_spawn_root_vel_lateral_mps` | On every model the callback can describe, recorder or not, last: the training ledger's fall-side and spawn columns of the episode, behind a `live_` prefix (below). In this file only |

The per-digit load fields and the whole-foot CoP spread and frequency stay
in `gate_progress.npz` only. On the T. rex a row has 76 columns and about
1.24 KB before the body columns (measured; the five saturating-actuator
columns add 13 bytes to a row that names no actuator and up to about 50 to
one that does, and the eight head posture and hip roll columns 148 to 157
bytes, measured on physics r10 rows of the walking parent and the statue);
the 118 body columns bring it to 194 columns and about 3 KB (below), and
the 10 touch-share and 6 `live_` columns after them bring it to 210
columns and about 0.3 KB more (inferred, below).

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

The head posture and hip roll columns read what the stance gate does not:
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

The Velociraptor mongoliensis (Anatomical) (no head-tip site, no neck
hinge; hip rolls on both legs) and the Brachiosaurus altithorax
(Anatomical) (`head_tip`, `neck_1_pitch` to `neck_4_pitch`,
`head_pitch`, four hip rolls) have no box pad, so their evaluations run no
recorder and their ledgers hold none of the recorder's columns, these
included. The maintainer's decision of 2026-10-25 17:42 UTC keeps that gap rather
than attach a recorder for the posture columns alone, and the callback
names none of them there either: `StageAwareEvalCallback.posture_columns`
is empty on a model whose evaluation runs no recorder, as on one it cannot
describe. Like the saturating-actuator columns, these are not
`StanceEpisodeMetrics` fields, panel columns, balance keys or gate keys,
never reach `gate_progress.npz` or `progress.json`, and no name begins with
`max_`, `min_` or `leg_q_` or ends in a per-foot rail suffix. They follow
every column that came before them, so a ledger written before them keeps
each column where it was, and a resumed run's earlier rows read empty. The
body, touch-share and `live_` columns follow them.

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
| `actuators_parked`, `parked_actuators` | The actuators not at rail whose `|window mean| >= 0.60` (the tail screen's PARKED line), suffixed by the mean's sign. Descriptive classes, never a verdict (a clean holding state reads PARKED) |
| `tail_1_pitch_mean_deg`, `tail_1_yaw_mean_deg`, `tail_2_pitch_mean_deg`, `tail_3_pitch_mean_deg` | (1b) Per `tail_<n>_pitch` / `tail_<n>_yaw` hinge, actuated or passive: the window mean of its angle from home, signed once at the keyframe so + raises the tail tip (pitch) or moves it to the animal's left (yaw; the T. rex's `tail_1_yaw` reads with sign -1) |
| `tail_tip_chord_mean_deg`, `_min_deg`, `_max_deg` | The angle above horizontal of the chord from the tail's base (the first tail hinge's anchor, fixed in the root frame and carried by the recorded root pose) to the `tail_tip` site, + tip above base |
| `root_height_mean_m`, `root_height_min_m` | The root body's height above `z = 0` (the pelvis) |
| `root_pitch_min_deg`, `root_pitch_max_deg` | `balance_telemetry.heading_frames`' pitch (+ nose up), whose window mean is the balance group's `root_pitch_mean_deg` (a model without the balance group gets `root_pitch_mean_deg` here) |
| `root_roll_mean_deg`, `_min_deg`, `_max_deg` | `asin(R[2, 1])`: + left side up |
| `<group>_work_abs_j`, `_work_net_j`, `_power_peak_w`, `_torque_rms_nm`, `_torque_rms_frac`, `_command_delta_rms` for `legs`, `tail`, `neck_head` | (2) From each substep's `actuator_force` F and `actuator_velocity` v (the actuator's mechanical power F v for any transmission): the absolute work `sum |F v| dt` and the net work `sum F v dt` (+ the actuators deliver energy; positive and negative work are (abs ± net) / 2), the largest substep sum of `|F v|`, `sqrt(mean F^2)`, the same of `F / limit` with the side-aware force limit (the limited actuators only), and the RMS step-to-step command change (of the policy's command, as `action_delta` reads it: under K3's joint-space noise about 3 times the change `ctrl` sees after the T. rex's low-pass [measured: 0.28 against 0.087 on `stance5_LTSB_s42` at 4,194,304]) `legs`: the actuators on the chains from the root to each foot's reference site; `tail`: joints `tail_*`; `neck_head`: `neck*`, `head*`, `jaw*`; an `other` group joins only on a model with an actuator outside them |
| `action_delta_mean` | The episode's term of the evaluation's `action_delta`: the mean over window steps of `sum_i (a_t,i - a_t-1,i)^2`, the first against step `settle - 1`; window-step weighted it is `gate_progress.npz`'s `action_delta` (to 1e-12, tested) |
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

Where the recorder runs, what each model reads (measured from the MJCF on
2026-10-25):

| Model | Groups (legs/tail/neck_head) | Tail hinges | Stops | Bases | Head body | Reads `nan` |
|---|---|---|---|---|---|---|
| Tyrannosaurus rex | 8 / 4 / 3 | 4 | 12 | `tail_1_pitch`, `neck_pitch` | `skull` | nothing |
| Compsognathus longipes (Anatomical) | 10 / 2 / 2 | 5 | 15 | `tail_1_pitch`, `neck_pitch` | `skull` | the eight margins (no foot declares a support span) |
| Compsognathus longipes (Robot) | 12 / 0 / 0 | 0 | 12 | none | `fixed_head` | the tail and neck_head groups, the chord, the margins, both bases (no tail or neck joint) |
| Dibothrosuchus elaphros | 20 / 4 / 3 | 5 | 25 | `tail_1_pitch`, `neck_pitch` | `skull` | the eight margins |

The Velociraptor and the Brachiosaurus run no recorder, so they have no
body columns either (the documented gap, as for the posture columns).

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
row was about 3.2 KB before the touch-share and `live_` columns: the file
of a 12M stance at main's default cadence (9,600 rows) ends at about 31 MB
and its rewrites at every evaluation wrote about 3.7 GB to Drive over the
run; at the first r10 round's draft cadence (10 episodes every 131,072
steps, 910 rows) about 2.9 MB and 135 MB [inferred from the measured rows;
a synthetic 910-row ledger measures 2.94 MB]. Since 2026-11-24 the file is
rewritten on the checkpoint cadence instead, every 100,000 steps on the
notebook's cadence against an evaluation every 50,000, which halves that
total to about 1.9 GB [inferred: the same rows over half as many
rewrites]. Since 2026-11-28 the evaluation is every 100,000 steps too
(decision D-D79 (4)): half the rows over the same rewrites, 4,800 rows and
about 15 MB at the end, about 0.9 GB written for 12M steps [inferred:
3.2 KB a row, 40 rows an evaluation, 120 rewrites]. Since 2026-12-10 the
16 touch-share and `live_` columns add about 0.3 KB to a T. rex row, about
1.5 MB at the end and 0.1 GB written over such a run [inferred: 16 values
of about 20 characters each; not measured].

### The touch-share and `live_` columns: pad shares, fall side and spawn

Since 2026-12-10 two groups of columns come after every other column (after
the body columns where the recorder runs), behind `report_extensions`: the
touch-share columns, then the `live_` columns, last. They read the
evaluation env's own `MjData`, with no recorder, so the Velociraptor's
ledger has them too. A Velociraptor row holds the 8 outcome columns (the
table's first two rows), its 8 touch-share columns and the 6 `live_`
columns; a Brachiosaurus row holds the outcome and `live_` columns. A
ledger written before them keeps each column where it was, and a resumed
run's earlier rows read empty in them.
Both groups are left out, not written as NaN, when the callback cannot
describe the evaluation env: no `model_id`, an evaluation env that is not
an in-process VecEnv, or a model the morphology refuses.

The touch-share columns are the training ledger's, from the same feet,
sensors and reduction (`TouchLayout.shares`; "Training episodes" below):
`<label>_touch_share_pad`, `<label>_touch_share_<stem>` per digit sensor
and `<label>_touch_share_digits`, the right foot's then the left's. The
T. rex has 10 and the Velociraptor 8; no other model has any. On each
post-settle step of each sub-env the callback copies the layout's
`sensordata` entries once and adds them to the episode's sums. The step
that reports `done` is not read: the VecEnv has already reset, so its data
is the next episode's. A foot's shares read NaN when its window is empty,
its sum is not positive or its sensors could not be read (one warning).
`gate_progress.npz`'s `touch_pad_share_` keys (above) reduce the pad
column. On the Velociraptor's zero-action statue, reset seeds 3042 to
3047, each pad and digit share was within 6.07e-5 of the stance report's
floor-truth `support_geom_share` [measured].

The `live_` columns are the training ledger's fall-side and spawn columns,
with the same definitions, signs, units and code (`rollout_ledger`'s
`side_columns` and `read_spawn`), each behind the prefix `live_`:
`live_root_roll_mean_deg`, `live_root_roll_last_deg`,
`live_com_lateral_mean_m`, `live_com_lateral_last_m`,
`live_spawn_root_vel_fore_aft_mps` and `live_spawn_root_vel_lateral_mps`.
They are written on every model the callback can describe. No other column
starts with `live_`, so none of them can take the name of a recorder-gated
column. Without the prefix, the roll would collide with the body group's
`root_roll_mean_deg` on a box-soled model. That column's window also holds
the terminal reading, and the training history's gait ledger reads it
(`training_history.GAIT_ROLL_COLUMN`). Per step the callback copies the
root's `subtree_com` and `xquat` and the feet's reference sites of each
sub-env; the frames and reductions run once per episode.

SB3's `evaluate_policy` resets the evaluation env itself before its first
step, and no callback sees that reset. So each sub-env's first episode of
every evaluation reads NaN in both spawn columns; with one evaluation
sub-env, that is episode 0 of every evaluation. Every later episode carries
the spawn read at the `done` that reset into it, read only while the env's
`_step_count` is 0 and its root has a free joint, as in training. The means
read NaN when the window is empty and the `_last` columns when no reading
was taken. A failed read of the root and feet costs that episode's four
fall-side columns, and a failed spawn read costs the next episode's two
spawn columns (one warning). A sub-env whose model was swapped for one the
callback cannot describe reads NaN in all six for the rest of the run. The
file has no `env_episode`: `evaluation`, `episode` and `env` already name
each episode. The `live_` columns are ledger-only: they never reach
`gate_progress.npz`, `progress.json`, a gate, a plateau statistic or a
watch.

## Training episodes: `train_episodes.csv` and the rollout counts

The evaluation episodes are the deterministic policy's. The falls a
stance run learns from are its training episodes: 15 to 17% of one T. rex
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
| `<label>_touch_share_pad`, `<label>_touch_share_<stem>`, `<label>_touch_share_digits` | On a foot with one touch sensor on its pad's body and at least one on a hinged digit's (below): each sensor's share of the foot's summed touch readings over the window, and the digits' sum, so `pad` plus `digits` is 1. `<stem>` is the digit sensor's name less the foot label and `_touch` (`r_toe_d2_touch`: `toe_d2`). NaN on a foot whose window sum is not positive. The T. rex has `pad`, `toe_d2`, `toe_d3` and `toe_d4` per foot; measured against floor truth, these four shares predict the whole-foot centre of pressure with R² 0.91. Since 2026-12-10 the Velociraptor has `pad`, `toe_d3` and `toe_d4`. No other model has such a foot |
| `root_roll_mean_deg`, `root_roll_last_deg` | The root's roll, `asin(R[2, 1])` of its rotation (its leftward axis above horizontal), degrees, + left side up: the window mean and the last reading, as `root_pitch_*` |
| `com_lateral_mean_m`, `com_lateral_last_m` | The whole animal's centre of mass (`subtree_com` of the root) less the mean foot reference site, along the heading frame's leftward axis, m, + toward the animal's left: the window mean and the last reading, as `com_fore_aft_*` |
| `spawn_root_vel_fore_aft_mps`, `spawn_root_vel_lateral_mps` | The root free joint's horizontal velocity in the state the reset that started the episode left, in that state's heading frame, m/s, + forward and + toward the animal's left (below) |
| `env_episode` | The number of episodes this env had closed in this session before this one, from 0 (below) |

The columns come in this order: the five outcome columns, the five
posture and force columns in the order `com_fore_aft_mean_m`,
`com_fore_aft_last_m`, `root_pitch_mean_deg`, `root_pitch_last_deg`,
`actuator_force_limited_fraction`, the touch-share columns (the right
foot's, then the left's), then the fall-side, spawn and `env_episode`
columns, last on every model (`rollout_ledger.TRAIN_LEDGER_SIDE_COLUMNS`,
in the table's order). A ledger written before a column keeps its rows on
a resume, and they read empty in it.

When an env reports `done` it has already reset, so its data belong to the
next episode: the terminal state is never read, and the window is the
post-step readings past `settle_steps`, the terminal one excluded. An
episode that ends inside the settle window has NaN means and finite last
values. Per step the callback only copies raw `mjData` reads of the envs
that are not done (the root's CoM and orientation, the feet's reference
sites, those touch sensors and the actuator forces); the frames and
reductions run once per episode. The fall-side columns reduce the same
copies, and the spawn adds one copy of the root's `qvel` and `xquat` per
episode. A `SubprocVecEnv`'s envs live in other processes: their rows keep
the outcome columns and `env_episode` and read NaN in the rest, and the
file has no touch-share columns (one warning). A failure costs that env's
episode (NaN, one warning), never the run. The file is rewritten on the
checkpoint cadence (in the calls a periodic checkpoint is saved in), at
training end and, since 2026-11-24, after the final save of an interrupt
the trainer saves (as `eval_episodes.csv` is), and a same-stage resume
keeps the previous session's rows at or before the resumed step.
On four T. rex envs the per-step copies cost 44 to 48 µs per vector step
in a micro-benchmark, against a 4.8 to 5.2 ms physics step (about 0.9%);
the short T. rex proof run clocked the whole callback, row closes and
checkpoint-cadence writes included, at about 59 µs per vector step (0.85 s
over 14,336 vector steps, about 1.2% of the physics step), with the main
run beside it on the same machine. TensorBoard gets, per
rollout, over the episodes that ended in it: `rollout_balance/episodes`,
`falls`, `com_fore_aft_mean_m`, `com_fore_aft_last_falls_m` and
`force_limited_fraction_falls`. Neither TensorBoard nor `progress.json`'s
`training_rollouts` reads the fall-side, spawn or `env_episode` columns;
`training_rollouts.touch_shares` takes every foot with touch-share columns,
so it holds the Velociraptor's feet too.

A foot gets touch-share columns when it has exactly one touch sensor on its
pad's body and at least one on the body of a hinged digit
(`rollout_ledger.TouchLayout.from_morphology`). On a foot with a sole, the
pad's body is the sole's, and a hinged digit is a support geom with an MTP
joint in the morphology (`support_geom_mtp`): on the T. rex, one sensor on
the sole and one on each of digits II to IV. A foot without a sole has no
MTP joint in the morphology, whose rule needs a sole. Its hinged digits are
instead the support geoms that rule accepts with another of the foot's
support geoms standing in for the sole: a capsule on a child body of that
geom's body, joined to it by exactly one hinge. Its pad is the body of the
foot's other support geoms. On the Velociraptor these are digits III and
IV, on children of the metatarsus, and the metatarsus itself, which carries
the metatarsal pad capsule (`r_mtp_pad`, `l_mtp_pad`) and the pad sensor
(`r_foot_touch`, `l_foot_touch`); its `<label>_touch_share_pad` is the
metatarsal pad's share of the foot's load. A sensor on any other body
counts for neither. The T. rex keeps its layout, columns and values bit for
bit, and every model but these two has no touch-share column.

The spawn columns read the state that the reset starting the episode left:
the root free joint's `qvel[0:2]` (world axes), turned into the heading
frame of that state's root pose. When an env reports `done` its data is
already that state for its next episode, so the next row's spawn is read
there. An env's first episode in a session is read in
`_on_training_start`: SB3's `learn()` resets the envs before that hook, on
a fresh start and on a resume that loads the checkpoint with its env. A
spawn is read only from an env whose `_step_count` is 0 (just reset) and
whose root has a free joint. It reads NaN otherwise, as on an env that is
mid-episode at training start (`learn()` called again without a reset), and
when the read fails (one warning). `env_episode` counts the `done`s the env
had reported in this session before this episode, a row that failed to
close included, so `env` and `env_episode` name an episode within a
session. It restarts at 0 in every session, a same-stage resume included;
the rows a resume keeps carry their own values, or read empty when the
prior file predates the column.

A fall here is any episode that did not reach the time limit (`cause` not
`truncated`). On a stance stage no termination is a success. On a task stage
the env also terminates on success (the Allosaurus walk's `course_complete`;
before decision D-D59 removed the hunt stages, also `bite_success`,
`strike_success`, `food_reached`, `target_reached` and `snap_success`), and
those episodes count as falls in the ledger's summaries (`rollout_balance/falls`,
`training_rollouts.falls`, `fall_fraction`, `falls_total` and the `_falls`
means) and in `rollout_falls` below; the ledger's `cause` column and
`rollout_term_count_<reason>` name them.

`diagnostics.npz` gains the counts behind its termination fractions:
`rollout_episodes` (episodes that ended in each rollout) and
`rollout_falls` (those that terminated, success terminations included
on a task stage), aligned with `timesteps`, and
`rollout_term_count_<reason>`, aligned with `term_timesteps` like the
`term_<reason>` fractions and back-filled with 0 the same way. A fraction
alone cannot say whether a rollout ended two episodes or forty. They are
deliberately not `term_count_<reason>`: every `term_` key but
`term_timesteps` is read as a termination fraction
(`visualization.termination_fraction_keys`,
`scripts/compare_run_diagnostics.py`). TensorBoard gets
`terminations/rollout_episodes` and `terminations/rollout_falls`. A
same-stage continuation keeps the prior session's rows of
`diagnostics.npz` at or before the resumed step on each of its three
clocks (`timesteps`, `term_timesteps`, `algo_timesteps`;
`DiagnosticsCallback.seed_prior_diagnostics`), the counts included; a
series the prior file lacks reads NaN on those rows (a count too: unknown,
not zero). A session's first rewrite of a `diagnostics.npz` already there
copies it aside first, as `diagnostics.prior_<UTC>.npz` beside it, so a
resume that cannot seed (an unreadable file, or a SAC or curated `--load`
into a directory that holds no training records yet) loses no row either; the
figures and `scripts/compare_run_diagnostics.py` read `diagnostics.npz` by
name.
`diagnostics.npz` also gains `reward_action_jerk`, the action-jerk reward
term every stance stage pays (`action_jerk_weight`): the env emitted it,
but nothing recorded it. It reaches TensorBoard
(`diagnostics/reward_action_jerk`) and the post-training results CSV
(`eval_reward_action_jerk`) as the other reward terms do.

## The policy probe: `policy_probe.npz`

TensorBoard's `train/std` is the exploration noise averaged over the
actuators; on the r9 arm L runs it hid a 9- to 13-fold spread between
them. Nothing recorded what the policy does at a known posture as it
trains, or what its critic makes of a lean. `PolicyProbeCallback`
(`environments/shared/policy_probe.py`) records, at the end of every PPO
rollout (so for the policy that collected it, before `train()` updates
it), the policy's state and its outputs on a fixed bank of states.

The bank specifies fourteen states (`policy_probe.BANK_SPEC`) of the stage's
own env, on reset seeds 3042 and 3043. The first ten are mirror-even: the
settled statue at step 199, the statue at step 599, mirror-symmetric ankle
leans of +0.03 and -0.03 action units (ramped over steps 200 to 300, then
held) at step 599, and a -0.05 lean at step 400. The lean is applied as
`sign × x` to each side of every sagittal ankle pair, with each side's
leftward-axis sign, so it is the same posture on every model. The last four
are one-sided: `ankle_left_minus_0.03` and `ankle_right_minus_0.03` on each
seed, the -0.03 lean ramped and held the same way and kept at step 599, on
the left member of every sagittal ankle pair alone (or the right one), the
other ankle at 0. The moved ankle gets exactly what `ankle_minus_0.03` gives
it; on a quadruped `left` moves the front and rear left ankles. A
mirror-even lean moves both ankles together, so it cannot show a policy that
leans on one side; the one-sided rows can. They are rolled after the ten, on
the same bank env and seeds, so the ten rows' states and the bank's horizon
are unchanged. A model without a sagittal ankle pair (the Triceratops robot,
for one) keeps its statue rows only, and logs each lean it leaves out,
mirror-even or one-sided. The bank is built once per session on a separate
env instance that nothing else steps, with a horizon of its own (the
stage's, or 601 steps if that is longer), so a short stage horizon truncates
no row before its kept step. A row whose episode ends at or before its kept
step is dropped, with one warning naming every dropped row; a scalar that
compares with it averages the seeds whose rows remain and reads NaN (`null`
in `progress.json`) when none does. A guard snapshots and restores the
global random generators around the build, which draws from none of them.
The build cost about 5.6 s per session on the T. rex, measured on the ten
mirror-even rows, which roll eight episodes; the one-sided rows add four
more, of 600 control steps each, about 1.3 s more on the T. rex and 1.4 s
on the Velociraptor (measured 2026-12-10 against the ten-row build). SAC
gets no bank and no rows.

Since T. rex physics r12 (`configs/plant_versions.toml` note 24) the
T. rex's bank holds nine of the ten mirror-even states, on its stance and
recovery stages alike: the +0.03 lean, a backward lean of the shank, falls
on seed 3043 at step 515, before its kept step 599, so that row is dropped.
It held on r11; the r12 statue, its skull's 0.2 kg bite box gone, stands
4.6 mm further back, and a +0.025 lean holds on seeds 3042 to 3045. The
bank's specification stays as it is: a dropped row is what the probe is
built to tolerate, and the T. rex's scalars that compare with the +0.03 lean
average the seed-3042 row alone (measured 2026-11-23 on the ten-row bank;
both Compsognathus banks held all ten). On its stance stage the T. rex holds
all four one-sided rows, 13 of the 14 states, and the Velociraptor's stance
bank holds all 14 (measured 2026-12-10; the probe's tests pin both); the
one-sided rows were not measured on the other models or stages.

On a stage with scheduled pushes (a recovery stage's
`perturbation_capture_velocity_multiple`), the bank env runs with the
pushes off (`policy_probe.bank_env_kwargs`): a push topples the statue and
the leans before their kept steps. With the pushes on, the T. rex recovery
stage kept 4 of the 10 mirror-even states (no `statue` row) and the
anatomical Compsognathus recovery stage 6, measured on the T. rex's physics
r11 and the push schedules of that date. Note 24 moved both schedules (the
reset draws fewer numbers before them): on the current plants the same
build keeps 5 of the 10 on the T. rex (neither `statue` row), all 10 on the
anatomical Compsognathus and 9 on the robot (measured 2026-11-23, before
the one-sided rows). With the multiple at 0 the env's reset draws exactly
what a push-free reset of the same seed draws, and the observation does not
depend on it. On a stage that sets the opt-in observation noise's
`observation_noise_eval`, the bank env holds it false too: the bank env is
never a trainer's rollout env, so its states are the clean observations.

Per update the probe reads parameters and runs `torch.no_grad()` forward
passes of the constant bank: no sampling, no gradient, and no parameter,
optimizer, buffer or training-mode change. It cost 1.6 to 2.3 ms per update
on the T. rex, measured on the ten-row bank. The mirror-even rows go through
the policy in one batch and the one-sided rows in a second
(`policy_probe._forward_batches`): a float32 matrix product's rounding can
depend on the size of its batch, and the two batches keep the mirror-even
rows' values and actions bit for bit the ones a bank without the one-sided
rows gives. The file is rewritten atomically on the checkpoint cadence, at
training end and after the final save of an interrupt the trainer saves (as
`eval_episodes.csv` is).

A same-stage resume keeps the previous session's rows at or before the
resumed step when its bank equals this session's (the labels, seeds, steps,
offsets, sides and raw observations, in order). A prior file without
`bank_ankle_side` reads as every row mirror-even, so a model without a
sagittal ankle pair, whose bank did not change, keeps its rows. A prior file
whose bank is a strict prefix of this session's, every one of its rows
mirror-even and every row after them one-sided (a file written before the
one-sided rows), keeps its rows too, with one info line naming the counts:
their `bank_value_now`, `bank_value_frozen`, `bank_action_now` and
`bank_action_frozen` read NaN at the one-sided rows, which that session did
not probe, so
`value_ankle_left_minus_minus_statue` and
`value_ankle_right_minus_minus_statue` read NaN (`null` in `progress.json`)
on them; every other array is as the file held it. Any other bank change
drops the prior rows, with one warning, and the file starts again at this
session's first update.

The probe also reads the rollout itself. SB3 clips a sampled action to the
action bounds only at `env.step`; the rollout buffer keeps the unclipped
sample and its log-probability, and PPO trains on those. Deterministic play
acts on the policy's mean, clipped. The two can sit on opposite sides of a
bound: in a scratch T. rex experiment `tail_3_pitch_act`'s mean was beyond
+1 on 2.5% and 27.5% of the training rows of two arms, while deterministic
rollouts held it beyond +1 on 21 to 46% of their window steps, and nothing
recorded the training side. So at each rollout's end the probe also counts,
per actuator, over every row of the buffer that update trains on
(`n_steps × n_envs`, 8,192 on the T. rex stance): the samples above the high
bound and below the low one (the ones `env.step` clipped), the samples at
`|clip(a)| >= 0.99` (the gate's saturation threshold), and, from one
`torch.no_grad()` forward pass of the buffer's observations through the
policy's distribution (`get_distribution(obs).mode()`, the bank's pass;
float32, at most 16,384 rows at a time), the means beyond each bound and the
means' average, median and 95th percentile. The buffer's observations are
the normalized ones the policy acted on, so these means are the ones the
samples were drawn around, to float32 rounding (on a T. rex stance run the
batched pass differed from the per-step ones by about 1e-7, and every
share was equal). It reads the buffer and draws nothing; on the T. rex
stance config (4 envs, `n_steps` 2048, `[512, 256]`, one CPU thread) it
added 41 to 46 ms per rollout, about 0.25% of the 13 to 15 s collection
and 3.5 to 3.7 s update of that rollout (the bank's passes took 1.2 to
1.4 ms of the row; both measured on the ten-row bank, before the one-sided
rows). A buffer of dict observations or a non-`Box` action space reads
NaN, with one warning, and a pass that fails costs the row's `rollout_*`
arrays only (NaN, with one warning), never the rest of it.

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
| `ankle_actuators`, `ankle_signs` | (P, 2) | Each ankle pair's left and right actuators and leftward-axis signs: one pair on a biped, two on the Dibothrosuchus and the Brachiosaurus |
| `bank_ankle_side` | (B,) | Which members of each sagittal ankle pair a row's lean moves: `both` (the mirror-even rows), `left` or `right` (the other ankle at 0). The file's last array; a file without it reads `both` on every row |

Every per-row array holds the one-sided rows after the mirror-even ones, so
a mirror-even row keeps the index it had before them. A reader that
averages, or takes an extreme, over every bank row must now select the
mirror-even rows (`bank_ankle_side == "both"`, or every row of a file
without it); one that picks its rows by label, as the probe's scalars and
the training history pages do, is unaffected.

The per-update arrays are float32, but the step counts and `rollout_rows`
(int64) and `obs_rms_count` (float64): about 2.7 KB per update on the
T. rex stance (15 actuators, 59 observations, 13 states; 0.5 KB of it the
`rollout_*` arrays), about 4.0 MB over the 1,465 updates of a 12M run,
counted from the arrays' shapes (the file is an uncompressed `np.savez`). A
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
| `policy_probe/value_ankle_left_minus_minus_statue`, `value_ankle_right_minus_minus_statue` | Each one-sided -0.03 lean's value less the statue's (step 599) on the same seed, from `bank_value_now`, averaged over the seeds whose bank holds both rows (when none does, NaN: no TensorBoard point at that update, `null` in `progress.json`); positive when the critic values the one-sided lean above the statue. After every other tag, here and in `progress.json`'s `policy` block |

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
and at the end of the stance stage, into `k3_panel.csv` and `k3_panel.json`
in the stage directory. It was report only and off unless the launch
enabled it (the notebook's `K3_PANEL`, `train --k3-panel`,
`train_base.train(..., k3_panel=...)`).

It is retired, with its module, its launch options and its report reader,
by the maintainer's decision of 2026-11-26. Its purpose, a K3 readout for
the first r10 T. rex stance round, was met on 2026-10-28: it equalled the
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
or any other model's. It cost about 20 minutes per 11M-step stance (11
panels of about 1.5 to 2 minutes, the notebook's estimate), near Colab's
24-hour session cap. No training run changes: the panel was never a stage
key, so no digest moves.

The `k3_panel.csv` and `k3_panel.json` files those screen runs wrote stay
on Drive as they are, and nothing reads them any more: the
training-history report reads K3 from the judge files alone (`--judged`;
page `17_exploration_k3`, below). The offline judges' K3 stays the K3 of
record for r9 and r10. Those are the T. rex stance judges (stance3 to the
stance5 replication); no other model has a K3 judge, so page 17 draws no
K3 falls for the Velociraptor, the Allosaurus, the Brachiosaurus, the
Dibothrosuchus or either Compsognathus.

## Single-episode trace: `episode_trace_report.py`

The stance gate flags actuator saturation, the share of window steps at
`|a| >= 0.99`, and the stance report reduces each actuator's action to a
window mean and spread. Neither says, step by step, what the policy asks
for and what the joint and motor do with it. The tail habit of stance3
Run 2 and stance4 s42 (`tail_3_pitch_act` commanded at +1, tail up) took
scratch tools to read: a raw mean of +1.01 to +1.12 before the clip, the
joint 0.216 rad below its stop on 0.26 of its force limit, and a first
step at 0.99 with a median of 216
(`investigations/stance_2026_10/stance4/satdiag/report.md`).
`environments/shared/scripts/episode_trace_report.py` (library:
`environments/shared/reporting/episode_trace.py`) measures them for any
checkpoint, or for the statue, offline and report-only, and since
2026-12-10 it also traces each step's balance (below):

```bash
python -m environments.shared.scripts.episode_trace_report \
    --species tyrannosaurus_rex --embodiment anatomical \
    --model RUN/01_stance/models/stage1_2097152_steps.zip \
    --vecnorm RUN/01_stance/models/stage1_vecnormalize_2097152_steps.pkl \
    --seed 3042 --episodes 3 --actuators tail --out-dir scratch/trace
```

The rollout is the stance judge's: the stage's own env from its config,
checked against the model's current plant; the checkpoint and its named
VecNormalize statistics loaded frozen, with no sidecar guessing, as the
stance report loads them (a missing `--vecnorm` is refused unless
`--allow-unnormalized`); the same normalization, `predict(deterministic=True)`
and clip; and `env.reset(seed=s)` per episode. The trace of seed `3042 + i`
is episode `i` of the stance panel, command for command, on the v1 and v2
panels and the heading certificate's 0 degree cell (`test_episode_trace.py`
checks it against `run_panel`). `--seeds 3042,3059` picks episodes;
`--actuators SUBSTRING` (repeatable) narrows the actuator columns and
their summary.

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

Since 2026-12-10 every row then ends, after every actuator's columns and
whatever `--actuators` selects, with the step's balance
(`episode_trace.balance_columns`). These columns commit the per-step
readout that traced the Velociraptor's early ends, slow falls to the left,
which an uncommitted tool had taken
(`docs/investigations/velociraptor_stance_2026_11/TELEMETRY.md`, item 5).
They follow the training ledger's definitions and share its frame code
(`rollout_ledger`; "Training episodes" above), but read every step, the
terminal one included, with no window:

| Column | Meaning |
|---|---|
| `root_pitch_deg` | The root's forward axis above horizontal, `asin(R[2, 0])` of its rotation, degrees, + nose up |
| `root_roll_deg` | The root's leftward axis above horizontal, `asin(R[2, 1])`, degrees, + left side up: per step what `train_episodes.csv`'s `root_roll_mean_deg` and `root_roll_last_deg` reduce |
| `com_fore_aft_m`, `com_lateral_m` | The whole animal's centre of mass (`subtree_com` of the root) less the mean of the feet's reference sites, along the heading frame's forward axis and its leftward axis `(-forward_y, forward_x)`, m, + forward and + toward the animal's left: per step what the ledger's `com_fore_aft_*` and `com_lateral_*` reduce |
| `com_lateral_vel_mps` | The centre of mass's velocity along this step's leftward axis, m/s, + toward the animal's left: its horizontal displacement since the previous step's reading, over the control step (`timestep * frame_skip`). Empty at step 0 (below) |
| `<label>_load_bw` | Per foot of the model's `Morphology`, in its order: the foot's touch sensors summed, over the body weight (`Morphology.body_weight_n`, the root's subtree mass times `\|g_z\|`). Dimensionless and never negative; the feet's sum is about 1 standing still. Empty for a foot without a touch sensor |
| `<label>_touch_share_pad` | Per foot: its pad sensor over its pad and digit sensors summed, on this step's readings, in [0, 1]: the ledger's column of the same name over one step (`TouchLayout.shares`). Empty when the foot is unloaded (that sum is not positive) or has no pad share: only the T. rex's sole and the Velociraptor's metatarsal pad have one |
| `<joint>_error_deg` | Per leg hinge: `q - q_home` in degrees, in the hinge's own MuJoCo sign, not the per-side sign of the `leg_achieved_` keys; `q_home` is its angle in the model's `home` keyframe (`qpos0` without one) |

The per-foot columns come in two runs, every foot's `_load_bw` and then
every foot's `_touch_share_pad`, and the hinges last. The hinges are the
ones the `leg_achieved_` keys name (`eval_diagnostics.achieved_leg_joints`):
`<prefix>_<joint>` for each foot, with its reference site's prefix, and
`hip_pitch`, `hip_roll`, `knee` and `ankle`, in foot then joint order; here
every such hinge the model has, unpaired and without the axis check. On the
T. rex and the Velociraptor the feet are `r` and `l`, so a row gains 17
columns: five whole-body ones, four per-foot ones and eight hinges, from
`r_hip_pitch_error_deg` to `l_ankle_error_deg`.

`com_lateral_vel_mps` differences the centre of mass instead of reading
`subtree_linvel`, which MuJoCo computes only for a sensor that asks for it
(no model here has one, so it reads 0). The centre of mass, root pose,
sites and touch sensors are the last physics substep's forward-pass reads,
and `qpos` the state after it, as the ledgers read them. So consecutive
steps' readings lie exactly one control step apart, but the reset state's
lies one substep short of that before step 0's, and step 0 is empty.

A model the morphology cannot describe gets the five whole-body columns
empty and no per-foot or per-hinge column, and a read that fails empties
that episode's balance columns; either logs one warning. The reads copy
`mjData` after `env.step`, write nothing and draw no random number, so the
rollout and every other column are the same with them or without them.

`episode_trace.json` (`mesozoic.episode-trace/v1`) records the inputs and,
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
`raw_mean_episode_min` read the whole episode, and no other actuator field
does. The script prints the same summary (`rawmax` is the window maximum).

Since 2026-12-10 each episode's summary ends, after `actuators`, with four
fields that read the whole episode, the reset transient included:

* `spawn_root_vel_fore_aft_mps` and `spawn_root_vel_lateral_mps`: the root
  free joint's horizontal velocity (`qvel[0:2]`, world axes) in the state
  `env.reset(seed=s)` left, in that state's heading frame, m/s, + forward
  and + toward the animal's left (`rollout_ledger.read_spawn`, the training
  ledger's spawn columns); `null` when it cannot be read. It is read before
  the first action, so it does not depend on the policy.
* `leg_error_onset_step`: the first step (0-based, the CSV's `step`) whose
  post-step state has a traced hinge more than `LEG_ERROR_ONSET_DEG`, 6°,
  from home (`|<joint>_error_deg| > 6`; exactly 6° does not count, nor an
  empty cell); `null` when none does or no hinge is traced. 6° is the onset
  marker of the investigation's fall traces.
* `leg_error_onset_joint`: the hinge with the largest `|error|` at that
  step; `null` with it.

The report ends, after `episodes`, with `zero_action`, `body_weight_n` (N;
`null` without a morphology), `foot_labels` and `leg_error_joints` (the
feet and hinges of the per-foot and per-hinge columns, in column order) and
`leg_error_onset_deg`. The printed summary adds a line per episode with the
spawn velocity and the onset step and hinge, and its closing legend a
sentence saying that the per-step balance is in the CSVs. Every column and
field the trace had before keeps its name, order and value, and the schema
stays `mesozoic.episode-trace/v1` (`test_episode_trace.py` pins them).

Two flags make the rollout a probe, and the summary records them:

* `--stochastic SEED` sends `clip(mean + exp(log_std) z)`, with `z` from
  `numpy.random.default_rng(SEED + i)` in episode `i`: the policy under its
  own exploration noise. With the first reset seed as `SEED` this is the
  stance screens' `noise_matched_own` draw.
* `--hold NAME=VALUE` (repeatable) sends `VALUE` for that actuator on every
  step, while the raw mean still says what the policy would have sent: the
  satdiag's counterfactual of holding `tail_3_pitch_act` at 0.

`--zero-action` (since 2026-12-10) traces the statue instead of a
checkpoint: action 0, the home control, on every step, as
`stance_gate_report.py --zero-action` rolls it, so the trace of seed
`3042 + i` is episode `i` of the statue's panel (`test_episode_trace.py`
checks the length and return against `run_panel`). It takes no `--model`,
`--vecnorm`, `--stochastic`, `--allow-unnormalized` or
`--allow-legacy-plant`: any of them with it is a usage error (exit 2), as
is giving neither `--model` nor `--zero-action`. `--hold` still applies, a
static hold on the statue. The raw mean columns are empty and the raw
mean's summary fields `null`; the summary records `zero_action` true,
`checkpoint`, `vecnorm` and `checkpoint_plant_validated` `null` and the
normalization mode `none`, and the printed header gives the checkpoint as
`none (zero action)` and the rollout as the statue. To trace a
Velociraptor checkpoint's early ends on 3063 and 3069, the panel seeds
whose falls the investigation traced, and then the statue on the same
resets:

```bash
python -m environments.shared.scripts.episode_trace_report \
    --species velociraptor_mongoliensis --embodiment anatomical \
    --model RUN/01_stance/models/stage1_1000000_steps.zip \
    --vecnorm RUN/01_stance/models/stage1_vecnormalize_1000000_steps.pkl \
    --seeds 3063,3069 --actuators hip --actuators ankle \
    --out-dir scratch/falls_1M
python -m environments.shared.scripts.episode_trace_report \
    --species velociraptor_mongoliensis --embodiment anatomical \
    --zero-action --seeds 3063,3069 --out-dir scratch/falls_statue
```

On these two resets `spawn_root_vel_lateral_mps` reads 0.034 and
0.031 m/s, the leftward drift the investigation's traced falls began from
(a test pins both on the statue).

The trace writes to `--out-dir` (default `episode_trace_<checkpoint stem>`,
or `episode_trace_zero_action` for the statue, in the current directory)
and refuses one inside a run directory (the nearest ancestor holding
`provenance.json`) or inside the stage directory of the checkpoint or its
statistics (`result_bundle.refuse_output_inside_run`, which
`stance_gate_report.py`, `warm_start_noise_scan.py` and
`harnesses/recovery_offdist_panel.py` share; `plot_gate_progress.py` has
its own, narrower guard: it refuses an `--out` inside the run of the stage
directory it plots): a result bundle's
manifest hashes every file under the run. It changes no gate, reward,
observation, action, task, checkpoint selection or plant, and the digest
snapshot does not move. It traces the training heading only, not the
certificate's turned headings.

## Walk warm-start noise scan: `warm_start_noise_scan.py`

A walk stage warm-starts PPO from its parent's handoff and keeps the
parent's learned `log_std`. `environments/shared/scripts/warm_start_noise_scan.py`
measures, offline and report-only, how much noise the parent tolerates in
the walk stage's env, so a `[curriculum] warm_start_log_std` can be chosen
from a measurement (the maintainer's decision of 2026-11-26; no committed
walk stage declares one):

```bash
python -m environments.shared.scripts.warm_start_noise_scan \
    --species tyrannosaurus_rex --embodiment anatomical \
    --stage-dir RUN/01_stance --jobs 4 --out-dir scratch/noise_scan
```

`--stage-dir` scans the stage's handoff pair (`select_handoff_checkpoint`),
or `--model` and `--vecnorm` name a pair (a missing file is refused by name).
The pair loads frozen and checked against the current plant, as the episode
trace loads it (`--allow-legacy-plant` admits a pre-contract checkpoint and
records `checkpoint_plant_validated` false), and its recorded task must be
the walk's declared parent. The walk stage defaults to the manifest's `walk`
node that warm-starts from the parent (`locomotion`, from the stance on
every model). Its env is built through `config.build_env` from the
committed `[env]` and `[commands]` keys and set as a fresh live walk starts
training (decision D-D62): its commands are drawn from the cruise ramp's
start, the config the ramp `train_base._cruise_ramp_callback` builds primes
the training workers with at ramp step 0 (`cruise_speed` and `speed_range` at
`cruise_ramp_start_fraction`, 0.25 on every walk; the stop probability,
heading offset, tracking terms and stand block the walk's own), each
episode's command the one the walk's command stream draws for its reset
seed. No reward weight is ramped: a live walk has no forward-velocity ramp
(`load_stage_config` refuses `ramp_start_value` and `ramp_timesteps` under
`[commands]`). A parent that already tracked a command is refused, as
training refuses its cruise ramp, and so are statistics whose command slice
is off identity, as `load_vecnorm_stats` refuses them. The policy is
prepared in memory as `train_base._create_or_load_model` prepares the
walk's: a critic-phase parent's critic loses its phase inputs, as no walk
declares one (`critic_phase_ppo.drop_critic_phase`), then the command
columns of a parent that never saw a command are zeroed
(`policy_loading.neutralize_command_columns`) and the policy proven
unchanged on zero commands and blind to live ones (`assert_command_blind`).
The stance's untrained command weights would otherwise turn the walk's
commands into noise of their own; prepared, its actions do not depend on the
command, and neither do the walk's terminations, so the stand counts depend
on the noise and the reset seeds alone. Two reference settings come first:
`mean`, the policy's mean action with no noise, rolled once per seed, and
`own`, the parent's learned `log_std`. Then each grid value is written into
every entry of the policy's `log_std`, in memory, and restored. The default
grid has two passes: the parent's largest learned `log_std` rounded to a
multiple of 0.125, from 0.5 below it to 1.0 above it in steps of 0.25, then
one value 0.125 above the largest first-pass value at which every episode
stood (none when no value or the largest value stood every episode). A
`--log-std` grid is rolled as given. Every noisy setting rolls seeds
3042-3081 in three noise streams to the walk's episode length (`--seeds`,
`--streams`, `--horizon`). Actions are `clip(mean + std z)` from the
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
| `lift_offs_per_standing_episode`, `standing_episodes_with_lift_off` | Touch-sensor lift-offs of the standing episodes after the 0.1 s spawn grace: a foot is down when its touch force exceeds 0.1 N on at least half the substeps, debounced over 20 ms (the gait rule, in seconds: 2 steps at 0.01 s, 1 step, so no debounce, on the Compsognathus models' 0.02 s; the JSON's `lift_off_debounce_steps`) |
| `forward_displacement_mean_m`, `forward_displacement_sd_m` | The slide of the standing episodes along the walk reward's forward reference at reset (the commanded heading) |
| `clipped_fraction` | The share of action entries the clip changed |
| `episode_records` | Every episode's seed, stream, length, end, command family and requested speed, return, lift-offs and displacement |

`largest_all_standing` is the largest grid value at which every episode
stood (`docs/NEXT_STEPS.md`'s "largest value at which 120/120 episodes
stand"), with the next value up and how it stood.
`below_first_failure_log_std` is the largest value with every smaller grid
value standing too; it differs only when a smaller value fell
(`failing_below`). The printed recommendation line states those
measurements, the two reference rows and, for a shortened panel, how it was
shortened, and nothing else. The JSON also records the inputs and their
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

Each training stage directory also holds `progress.json`, a small
human-readable snapshot of the stage, so a run can be checked mid-run
without opening the binary `.npz` files. On the T. rex it is about 8 KB
before any warning (7.8 KB measured on a short stance run, which wrote
4.6 KB without the balance, force, policy and training-rollout blocks
below); each warning it keeps adds 0.6 to 0.9 KB, and it keeps the
newest ten; each session in its session history adds about 0.2 KB
(counted from an entry's JSON, not measured), and it keeps the newest
twenty; so it stays under about 21 KB. On Colab, open it from
Drive (`MyDrive/mesozoic-labs/logs/<species>/<embodiment>/<algorithm>/<run>/<stage_dir>/progress.json`).
`TrainingProgressCallback` (`environments/shared/curriculum/progress_report.py`)
rewrites it atomically (a temporary file in the stage directory, then
`os.replace`, safe on a Drive mount) when training starts, after every
periodic evaluation and when training ends. It reads what the evaluation
callbacks already recorded (the evaluation history, the latest
`gate_progress.npz` row, the policy probe's latest row and the training
ledger's summary) and recomputes nothing. In training, only a same-stage
resume's writer reads it back, and only for the session history (below).
`reporting/training_history.py` reads it for display: the run's identity
(`species`, `embodiment`, `seed`, `run_id`), `status`, `timesteps`,
`written_at` and `checkpoints`. No gate, plateau statistic, handoff
choice, baseline watch or certificate reads it. A failure to write it is
logged once and never stops a run. It is strict JSON: a value that could
not be measured is `null`, never NaN. Numbers keep six significant digits,
the posture, balance, force and probe statistics and `fraction_done` four,
and the clock's `wall_clock_s` seven and `steps_per_s` four, at the top
level and in each `sessions` entry. A block whose source a run does not
have is left out, never filled with `null`.

The schema string changes only when a key is removed or renamed, or changes
its meaning, units or type. Adding a key or a block does not change it:
the balance, force, policy and training-rollout blocks, the screen, the
achieved leg offsets and the session history were added under
`mesozoic.training-progress/v1`, and every key and type the file had
before is kept.

| Key | Meaning |
|---|---|
| `schema` | `mesozoic.training-progress/v1` |
| `status` | `training`, or `ended` once `learn()` returns. A run killed mid-stage (a Colab disconnect) is left at `training` with an old `written_at` |
| `written_at` | When the file was written, UTC (`2026-10-16T20:20:01Z`) |
| `species`, `embodiment`, `model` | The model's two IDs and its display name (`null` for a run that names no model) |
| `stage` | The stage id (`stance`) |
| `run_id`, `run_dir`, `stage_dir` | The run's `provenance.json` `run_id` (`null` when the run directory has none) and the two directory names |
| `seed` | The run's seed |
| `timesteps`, `budget_timesteps`, `fraction_done` | Steps trained (cumulative across a same-stage resume), the cumulative step count this session trains to, and their ratio |
| `session_started_at`, `wall_clock_s`, `steps_per_s`, `projected_finish` | When this session's training started (UTC), the seconds since, the steps per second observed over them (evaluations included), and the UTC time the budget is reached at that rate (`null` before the first step) |
| `zero_action_reward` | The zero-action statue's mean reward from the run's `zero_action_baseline.json`, when the run captured one |
| `evaluation` | The latest evaluation: `timesteps`, `episodes`, `mean_reward`, `std_reward`, `mean_episode_length`, `falls` (episodes shorter than the horizon), `full_horizon_fraction` and `termination_causes` (each cause's count, causes no episode ended by left out); `null` before the first. Where the screen runs, `screen_v2`: `clean`, `episodes`, `clean_lcb`, `bar` (the stage's `min_clean_stance_lcb`), `yaw0_bars_met` (never a verdict), `hop_or_fall` and `hop_or_fall_bar` where the stage declares that bar, `failing` (each criterion some episode failed, with its count) and `skipped` (the statue-relative criteria the screen leaves out) |
| `posture` | Per rail the model measures (`max_sole_cop_fore_aft`, `max_foot_cop_fore_aft`, `max_sole_tilt_deg`, `max_sole_corner_lift_m`): `bar` (the stage's, `null` when it declares none), `mean` (the `_mean` key), `over_bar_fraction` (with a bar only) and `per_foot`. Per foot, the CoP rails give `gate` (the per-foot statistic's mean) with the signed CoP and the digit share or the moment margins where the foot has them; the roll rails a number. Then `leg_dc_deg`, the commanded leg DC per joint pair, left minus right (`l_minus_r_ankle`) and mirror-even (`l_r_mean_ankle`), and, where the recorder runs, `leg_q_deg`, the achieved joint offsets in the same form. `{}` before the first evaluation |
| `balance` | Where the recorder runs: the latest row's balance keys (`com_fore_aft_mean_m`, `root_pitch_mean_deg`, `xcom_fore_aft_max_m`, the Hof terms, and on the T. rex the XcoM margins, `xcom_past_toe_fraction`, `time_to_toe_min_s`, `fall_xcom_toe_lead_s` and `xcom_tip_margin_min_m`) |
| `forces` | Where the recorder runs: `actuator_force_frac_max`, `actuator_force_limited_fraction`, `shear_over_normal`, and `per_foot` with `shear_over_normal`, `cone_use_mean`, `cone_use_max` and, on a declared ankle, `ankle_moment_arm_m` |
| `policy` | PPO stages: the policy probe's latest row, its `policy_probe/*` scalars (without the prefix, in their TensorBoard order, so `value_ankle_left_minus_minus_statue` and `value_ankle_right_minus_minus_statue` last) and `update_timesteps` |
| `training_rollouts` | The training episodes that ended in the last 262,144 steps (`window_timesteps`): `episodes`, `falls` (episodes that did not reach the time limit, a task stage's success terminations included), `fall_fraction`, `com_fore_aft_mean_m` over them, `com_fore_aft_last_falls_m` and `force_limited_fraction_falls` over the falls, and per foot with touch shares `touch_shares` (`pad`, each digit, `digits`; each a mean of the episodes' shares); then this session's `episodes_total` and `falls_total` |
| `history` | The last 5 evaluations, oldest first: the `evaluation` fields but the causes and the screen, with each rail's `_mean` and `_over_bar_fraction`, and the screen's `screen_v2_clean_count` and `screen_v2_clean_lcb`, where recorded |
| `checkpoints` | `latest_periodic_timesteps` (the newest periodic checkpoint in `models/`, by its name), `periodic_timesteps` (every periodic checkpoint kept, sorted: the newest few and, under the archive rule below, one per interval), `best_model_timesteps` and `best_mean_reward` (SB3's mean-reward best), `robust_best_model_timesteps` and `robust_best_score` (the robust tracker's score: mean minus one standard deviation; on a live-command stage the family-aware score of decision D-D62, each family's mean minus one standard deviation weighted at the stage's family probabilities, cruise 1 - p and stand p, on the families each evaluation rolled, so the step is the evaluation whose score the tracker saved at). A best checkpoint whose evaluation a resume dropped from the history reads `null`, while its score (`best_mean_reward`, `robust_best_score`) keeps the value the resumed tracker carried over |
| `warnings_total`, `warnings` | How many advisories this session has raised, and the newest 10 in step order, each `{"timesteps", "source", "message"}`: `posture_drift` and `posture_trend` (each with `rails`), `evaluation_plateau`, `zero_action_baseline` and `hop_watch`. Each also appears as a warning line in the training output. A resumed session counts its own |
| `sessions_total`, `sessions` | Last: how many training sessions the stage's history has seen, and the newest 20 (`SESSIONS_KEPT`), oldest first, each `{"started_at", "start_timesteps", "latest_timesteps", "wall_clock_s", "steps_per_s", "device"}`: when its training started (UTC, to the second), the cumulative step count then (0 from scratch, the loaded checkpoint's on a resume) and at its last write of the file, the wall-clock seconds from its start to that write (evaluations included), `(latest_timesteps - start_timesteps) / wall_clock_s` (`null` until the session has stepped), and `str(model.device)`, the device the algorithm ran on (`cpu`, `cuda`). The last entry is this session's, equal to the top-level `session_started_at`, `timesteps`, `wall_clock_s` and `steps_per_s`; an earlier one keeps its session's last write |

A same-stage resume continues the session history: before training starts
it reads the prior `progress.json` beside the evaluation record it seeds
from (this stage directory's `evaluations.npz`, else the one of the
interrupted directory, whose `models/` holds the loaded checkpoint). When
neither directory holds an evaluation record (a session stopped before its
first evaluation), it reads the first of the two that holds a
`progress.json`, so a resume into a fresh directory (the command line's
default) still continues the interrupted directory's history, and starts
it at itself only when neither directory holds one. It keeps the prior
entries whatever step it resumes at, appends its own and counts itself in
`sessions_total`. A prior file written before the history existed
contributes one entry, its own session, from its top-level
`session_started_at`, `timesteps`, `wall_clock_s` and `steps_per_s`, with
`start_timesteps` and `device` `null`, and counts once (the sessions before
it are not counted); one without a `session_started_at` string contributes
none, as does an unreadable one. Each prior entry is read field by field: a
field of the wrong type, a negative step count or a non-finite number reads
`null`, and any other field, or an entry that is not an object, is dropped.
A `sessions_total` that is missing or below the list's length reads as the
length. A session that is not a same-stage resume starts the history at
itself. `device` is the algorithm's device only: each session's full
hardware record is in the `stage_config.json` of the directory it trained
in, as `run.hardware` for the session that started that directory's record
and as `hardware` in each `run.resume_sessions` entry. After a resume into
a fresh directory the earlier sessions' records stay in the
`stage_config.json` of the directory whose `models/` holds the
`run.load_path` checkpoint (`docs/RESULT_BUNDLES.md`); a session from
before the record has none.

## Training history pages: `plot_training_history.py`

`gate_progress.npz` and `progress.json` hold per-evaluation means and the
latest row. To see how one run's feet, balance, asymmetry, saturation, head
posture and hip roll moved over its training, or to overlay several runs,
draw them from the ledgers above:

    python -m environments.shared.scripts.plot_training_history STAGE_DIR [STAGE_DIR ...] --out DIR \
        [--labels ...] [--groups ...] [--mark-steps 4194304 ... final] [--title ...] \
        [--reference-band LOWER UPPER PAD_LOWER PAD_UPPER] [--judged JUDGED_DIR ...] [--gait-evaluations K]

One stage directory gives that run's pages; several give a comparison (at
most eight runs, with distinct labels), one colour per seed (else per run)
and one line style per `--groups` value, each run's name at the end of its
line. `--out` receives one PNG per page, `training_history.html`, which
embeds them (base64) beside tables of the values at the marked, best and
last checkpoints, and `training_history.json`
(`mesozoic.training-history/v1`: every reduced series, the declared bars,
the band settings and the edges counted, the alarms, the checkpoints kept,
the plant check and what was absent). An `--out` inside a run directory is
refused, as `plot_gate_progress.py` refuses it; for a copy without
`provenance.json` the run directory is the stage directory's parent. It
reads the files and writes nothing else (`reporting/training_history.py`).

| Page | What it draws, against the training step |
|---|---|
| Outcomes | Clean episodes (`screen_v2_clean`), falls (shorter than the horizon) and the mean return per evaluation, and the training falls per 262,144-step window of `train_episodes.csv` (`cause` not `truncated`; the stochastic policy's); with `--judged`, the stance5 replication judge's K3 readout (below) |
| Saturation | The episodes per evaluation listing `max_actuator_saturation_fraction` in `screen_v2_reasons`; those episodes by the actuator each names (`saturated_actuator`) and its sign; `saturated_actuator_fraction` (mean and worst episode) against the stage's `max_actuator_saturation_fraction` bar; `actuator_force_frac_max` against its limit of 1; and, per training rollout from `policy_probe.npz`, each actuator's share of sampled actions clipped at a bound and of the policy's means beyond one |
| Whole-foot CoP | Per foot, the signed `<label>_foot_cop_fore_aft` with the reward band's edges; the full-horizon episodes with either foot's window mean outside the band; the report-only `max_foot_cop_fore_aft` |
| Pad CoP and the pad rail | Per foot, the signed `<label>_sole_cop_fore_aft` with the pad band's edges; the rail's own `max_sole_cop_fore_aft` (mean and worst episode) against its bar; the full-horizon episodes over that bar; those outside the pad band |
| Digits and margins | Per foot, `<label>_digit_share` and `<label>_toe_margin_nm` |
| Balance | `xcom_toe_margin_min_m`, `xcom_heel_margin_min_m`, `com_fore_aft_mean_m`, `root_pitch_mean_deg` |
| Sole roll | `max_sole_tilt_deg` and `max_sole_corner_lift_m` against their bars, and the full-horizon episodes over each |
| Floor forces | Per foot, `<label>_shear_over_normal` and `<label>_cone_use_mean` |
| Asymmetry | `leg_q_<left>_minus_<right>_<joint>_deg` for hip pitch, knee and ankle, and the hip roll's left minus right: per episode, the left leg's `<left>_hip_roll_mean_deg` minus the right leg's (both + abduction, so a mirror-symmetric posture reads 0; the first foot pair on a quadruped) |
| Policy std | `exp(log_std)` per actuator at the checkpoint zips in `models/` (`robust_best`, `best`, final, and at most 12 periodic ones evenly spaced), with the number read of those chosen |
| Head posture | `head_tip_height_mean_m` (mean), `head_tip_height_min_m` (mean and the lowest episode), `neck_pitch_mean_deg` and `head_pitch_mean_deg` (+ nose down), with the `head_clearance` reward's target height where the stage records one (`reward_weights.head_clearance_target`), dotted. Report only: no gate reads them |
| Hip roll | Per foot, `<label>_hip_roll_mean_deg` (+ abduction) and `<label>_hip_roll_max_abs_deg` (mean and the worst episode). Report only |
| Commands (`13_commands`) | Each actuator's `<actuator>_command_mean` (legs, tail, and neck/head/other on three panels; a left-right pair in one colour, right solid, left dashed), with the parked line at +/-0.60 (dotted) and the rails at +/-1 (dashed); per evaluation, the full-horizon episodes with an actuator at rail and parked, by actuator and sign (`rail_actuators`, `parked_actuators`), stacked |
| Tail and body (`14_tail_body`) | `tail_tip_chord_mean_deg` shaded from the lowest episode's window minimum to the highest's window maximum; the `tail_<n>_<pitch\|yaw>_mean_deg` hinges; `root_height_mean_m` and `root_height_min_m`; `root_pitch_mean_deg` and `root_roll_mean_deg`, each shaded over its episodes' window range |
| Energy (`15_energy`) | Per actuator group (legs, tail, neck_head, other where present): absolute work (log), net work, peak power (log), torque RMS as a fraction of the force limit, command jitter; each leg's absolute work (log) |
| Drift and slip (`16_drift_slip`) | `window_displacement_fore_aft_m` and `_lateral_m`; `window_path_length_m` beside `window_displacement_m`; `window_yaw_change_signed_deg`; per foot, `<label>_slip_m` and `<label>_site_travel_m` (log) |
| Exploration and K3 (`17_exploration_k3`) | The leg actuators' exploration std over training (below) beside K3's noise falls from the judge files (`--judged`) |
| Normalization (`18_obs_normalization`) | The observation normalization's drift per checkpoint, from the VecNormalize pickles in `models/` (below) |
| Body dynamics (`19_body_dynamics`) | The four MjData-derived extras: each limited joint's stop share and mean stop torque (only joints ever on a stop), the tail-base and neck-base pitch moment and load, the CoM's and capture point's toe and heel margins, the centroidal angular momentum RMS, the head's angular-rate RMS |
| Gait ledger (`20_gait_ledger`) | The gait columns over the run's last 6 evaluations (`--gait-evaluations`), as text lines, and each per evaluation (its median): `window_yaw_change_signed_deg` (+ left) led by its same-sign share, since it runs from the settle step to the episode end and so includes steering toward the task's target ("magnitude includes target steering"); `window_displacement_lateral_m`; the `leg_q_<left>_minus_<right>_<joint>_deg` offsets (window-mean angle from home, + = left above right); the right-over-left `<foot>_leg_work_abs_j` and `<foot>_slip_m` ratios (per episode, then the median); `root_roll_mean_deg` (+ right side down); `saturated_actuator` and `saturated_actuator_fraction`; each `<joint>_stop_share`; `head_angular_rate_rms_dps`. Report-only flags on a locomotion stage only, each bar a choice set on three seeds and three hand-built walks: VEER (same-sign share >= 0.8; only that half of the gait report's bar, with no turn-rate bar, so a consistent turn of any size fires it), ASYMMETRY (`<foot>_leg_work_abs_j` max/min > 1.3, a proxy for the gait report's leg-power bar), LEAN (\|roll\| > 2 deg), ON STOP (`<joint>_stop_share` > 0.05). The numbers, their trend and the rules are the JSON's per-run `gait_ledger` block; a column the ledger lacks is listed as absent, and a run with no full-horizon evaluation episode says so |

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
`best` and each checkpoint kept in `models/`; a comparison's line panels mark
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
`head pitch`, `L-R hip roll`). A ledger written before the columns, or a
model whose evaluation runs no recorder, draws them as labelled absent
series, says so in the captions and lists the columns in the JSON's
`absent`; a comparison draws the runs that have them. A column the model
has no site or hinge for reads nan on every episode: its panel says so
("nan on every episode (column): the model has no such site or hinge"),
the captions name it and `absent` lists it, rather than an empty panel
with a legend. The posture panels keep a least y span (0.05 m for the head
tip, 1 degree for the pitches and hip rolls) with plain tick labels, so a
near-constant series is not drawn at micrometre scale with an offset.

`--judged` names, per stage directory (`-` for none), a directory of that
run's judge files: `judge_<steps>.json` and `judge_final.json`, one per
judged checkpoint, as the stance judges write them (their other panels,
`judge_best.json`, `judge_quick_<steps>.json` and the like, are listed as
not read). Only the stance3, stance4, stance5 and stance5 replication
judges' files are read (`stance3-judge/v1`, `stance4-judge/v1`,
`stance5-judge/v1`, `stance5r-judge/v1`: their criteria fix the same K3),
each named by its own judge; a file of any other schema is skipped with
its reason, since its K3 need not be this one. The outcomes page then
gains a last panel: a readout of the
stance5 replication judge's K3 criterion
(`docs/investigations/stance_2026_10/stance5/replication/criteria.txt`,
"CRITERIA, PER RUN", unchanged from stance3 and stance4: "K3, robustness at
6,291,456 and at final: joint-space noise falls at most 2 of 20, and
own-sigma falls at most 1 of 20"), labelled as such and never as a verdict.
Its inputs are the judge's own perturbation panels on spawns 3042-3061 at
each judged checkpoint (`noise_matched_control_joint` and
`noise_matched_own`: `falls` of `n`), not the ledger's deterministic
evaluations, which hold none of them. One run's panel draws both counts per
judged checkpoint against K3's two bars (dashed and dotted), the
checkpoints K3 reads (6,291,456 and the final, at the judge's recorded
`checkpoint_num_timesteps`) filled and annotated `joint/own`; a comparison
draws one strip per run, a cell per judged checkpoint with `joint/own`
written in it, coloured by the joint-space falls and outlined at K3's
checkpoints. A file that is not a full noise run, records another seed than
the run's or lacks either panel is skipped with its reason. The JSON's
`judge_k3` keeps every point, with `joint_within_bar` and `own_within_bar`
at K3's checkpoints, withheld (null, with `within_bar_withheld`) where
either panel is not K3's 20 episodes on spawns 3042-3061 or its `falls`
disagrees with its listed episodes, as the scorers check them; the HTML
lists them per run and the checkpoint table
adds `judge joint` and `judge own` at a checkpoint judged at exactly that
step. Whether a run holds stays the scorer's (`score_stance5r.py`, with the
criteria's missing-file, refusal and run-handling rules, none of which is
applied here). Without `--judged` (the stage-end report) the panel is not
drawn.

Pages 13 to 19 come after the hip roll page, so every earlier page keeps its
name; they draw the body columns ("The body columns", above) and the judge
files' K3 (page 17), report only. A ledger written before the body
columns, or a model whose evaluation runs no recorder, draws them as
labelled absent panels and says so in the captions and the JSON's
`absent`; a column the model has no part for (no tail, no neck) reads nan on
every episode and its panel says "the model has no such part". The rail and
parked counts are never smoothed and are drawn like the saturation page's
flagged actuators (stacked per evaluation on one run's page, an episode
naming several actuators counted once for each, so a bar can exceed the
evaluation's episodes; on a comparison, one strip per run, each cell
coloured by the actuator most of its episodes name); their absent note on
an older ledger names `rail_actuators` and `parked_actuators`. A comparison draws a multi-column panel as one panel per
column, a line per run.

- **Exploration and K3** (`17_exploration_k3`). Above: each leg actuator's
  `exp(log_std)` (the actuators named with a side, `r_`, `l_`, `fr_` and so
  on, that drive no arm, claw or shoulder) on a log axis, from
  `policy_probe.npz`'s `std_per_actuator` at every PPO update (float32),
  else from the checkpoint zips; a left-right pair in one colour, drawn once
  and marked tied when the two are bitwise equal throughout (as the
  mirror-symmetric PPO keeps them); dashed, 0.08, the stance3 design's
  line-2 floor on hip pitch, knee and ankle, a reference no stage applies.
  The names need the run's physics, as the std page's do. A pair is drawn
  right solid, left dashed, as on every other page (the specification
  asked for left solid, right dashed; kept for consistency). Below: K3's
  two noise tests at each checkpoint the judge files judged, where
  `--judged` names them (filled markers with a dark edge: diamonds for the
  joint-space falls, crosses for the own-sigma falls); K3's bars (in the
  legend) where a point has 20 episodes, and `joint/own` written at K3's
  checkpoints (6,291,456 and the final; stacked where two points share a
  step), with `joint_within_bar` and `own_within_bar` in the JSON's
  `judge_k3`, withheld where a panel is not 20 episodes on spawns
  3042-3061. A comparison draws each run's mean leg std and its falls in
  its colour. The JSON's `exploration` gives each leg actuator's std at
  every judged K3 point (`leg_std_at_k3`): the point's own sigma where the
  judge recorded it (`noise_matched_own`'s `sigma_vector`: `exp(log_std)`
  of the very weights K3 rolled), else the last update at or before it,
  which at a final point is the update before the last `train()`;
  `std_source` says which. The checkpoint table adds `tail chord deg` and
  `legs work J`, the row's evaluation's `tail_tip_chord_mean_deg` and
  `legs_work_abs_j` (their means over its full-horizon episodes), where the
  ledger has them. Without judge files the lower panel says so. A
  `k3_panel.json` left in a stage directory by a run trained before the
  in-run panel was retired (2026-11-26) is not read.
- **Normalization** (`18_obs_normalization`). From each periodic
  (`<prefix>_vecnormalize_<steps>_steps.pkl`) and the final
  (`<prefix>_final_vecnorm.pkl`) VecNormalize pickle in `models/`, the pairs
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
  index elsewhere); dimensions with variance under 1e-6 (the stance's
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
checkpoints are marked as on any one-run page). The SB3 training notebook
therefore holds it for every node it trains or judges, and the bundle saved
after the node declares and hashes it like the other figures.

- **When.** After the verdict is recorded (`gate_verdict.json`) and
  `stage_summary.txt` is written, after `figures/gate_progress.png`, and
  before the replays and the stance probes. It follows `generate_graphs`:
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
  judging's `figures/training_history/` stays in place, and the bundle
  declares it. When a single page fails, the new HTML and JSON leave it
  out, but the previous judging's PNG of that page stays beside them. The
  JSON says which copy is which: its `generated_at`, and each run's
  `last_step`, `final_step` and `progress_written_at`, show when and from
  which ledger it was drawn.
- **Report only.** Nothing reads it back: the verdict, the stage summary,
  the evidence CSVs, the handoff and the results `generate_stage_artifacts`
  returns are the same with it, without it and when it fails, and the
  per-actuator std reads draw from no random number stream, so the replays
  and probes after it see the same state.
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

The library writes it, not the script. `plot_training_history.py` refuses
an `--out` inside a run directory to keep manual writes out of runs: a
file added to a saved run is one its manifest does not list. The stage-end
report is the library's own artifact step: `generate_stage_artifacts`
calls `training_history.load_run_history` and `write_report` directly,
before the notebook saves the bundle, as it draws every other figure. Use
the script for any other view: a run still training, a comparison, marked
checkpoints, or a run from before this step. The notebook does not display
the pages inline; open `training_history.html` from the stage directory.

## The handoff's in-training score: `handoff_in_training.json`

A stance certificate scores the handoff checkpoint (the pair
`models/handoff_choice.json` names on a six-heading stance since decision
D-D80, else `robust_best_model` first) on its own panel, but nothing beside it said at which in-training
evaluation that checkpoint was saved, or how it scored there. Whenever a
stance gate (any of its kinds) or the `command_tracking/v1` report scores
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
each evaluation without replaying the command plan. A widened checkpoint
carries no record, and so no families: `widen_checkpoint` never writes
`evaluations.npz`, and the widened node is re-paneled before it certifies.
A command-free stage's record has no such key, and its sidecar is the
pooled one, byte for byte as before.

It is a sidecar, not a key of the certificate: a failure inside the
certificate's own guard fails the stage closed, so nothing new runs there.
It never raises, nothing reads it back, and the certificate's bytes, its
verdict and `gate_verdict.json` are the same with or without it. It sits in
the stage directory before the result bundle is built, so the bundle's
manifest lists it with the other artifacts.

## Onset checkpoints: the archive rule

`CheckpointRetentionCallback` keeps the newest `max_checkpoints` periodic
checkpoints (5 by default) and deletes older ones. By the end of a 12M
stance, nothing more than about 0.5M steps old remains, so the checkpoints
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

The T. rex stance sets 500,000. At the notebook's stance cadence (a
checkpoint every 100,000 steps) a 12M run keeps, at 4.04 MB per pair (a
policy zip and its VecNormalize pickle, measured on the T. rex):

| Retention | Pairs kept at 12M | Drive | Onset resolution |
|---|---|---|---|
| The newest 5 only (before) | 5 | 20.2 MB | none older than 0.5M steps before the end |
| `max_checkpoints = 0` (every one) | 120 | 484.5 MB | 0.1M steps |
| Archive every 1,048,576 steps | 16 | 64.6 MB | about 1.05M steps |
| **Archive every 500,000 steps (the T. rex stance)** | **28** | **113.1 MB** | **0.5M steps** |
| Archive every 250,000 steps | 51 | 205.9 MB | 0.25M steps |

Every stance's budget has been 11M steps since 2026-11-26; at 11M the
T. rex stance's archive keeps 26 pairs (about 105 MB).

The result bundle's manifest reads each kept pair once when the bundle is
written. At a cadence of 1,048,576 steps the rule keeps every checkpoint,
so there the cadence sets the resolution. `progress.json`'s
`checkpoints.periodic_timesteps` lists the steps kept.

## Which model records what

Every model whose stage is trained by `train()` or the command-line
curriculum records `train_episodes.csv` (its outcome, posture,
limited-force, fall-side and spawn columns and `env_episode`), the rollout
counts and `reward_action_jerk` in `diagnostics.npz`, `eval_episodes.csv`
(its outcome and `live_` columns), the reward terms split by outcome, the
mirror-even leg DC, `eval_seconds` and `wall_time_s`, each training
session's hardware in `stage_config.json` and its entry in
`progress.json`'s `sessions`, and, on PPO, `policy_probe.npz`. The rest
follows each model's feet:

| Model | Balance and force keys | Span, tip and ankle keys | In-training screen | Touch shares | Probe ankle pairs |
|---|---|---|---|---|---|
| Tyrannosaurus rex | yes | yes | yes | `pad`, `toe_d2`, `toe_d3`, `toe_d4`, `digits` per foot | 1 |
| Compsognathus longipes (Anatomical) | yes | no | yes | no | 1 |
| Compsognathus longipes (Robot) | yes | no | no (`stance_quality/v1`) | no | 1 |
| Dibothrosuchus elaphros | yes | no | no (`reward_and_length/v1`) | no | 2 |
| Velociraptor mongoliensis | no (no box pad) | no | no (no recorder) | `pad`, `toe_d3`, `toe_d4`, `digits` per foot (since 2026-12-10) | 1 |
| Brachiosaurus altithorax | no (no box pad) | no | no | no | 2 |

A model with touch shares has them in both episode ledgers, in
`progress.json`'s `training_rollouts.touch_shares` and as the
`touch_pad_share_` keys in `gate_progress.npz`; the Velociraptor's read its
metatarsal pad and digits III and IV, with no recorder. Every model in the
table has the `leg_achieved_` keys for all four joints of each left/right
foot pair, eight keys per pair, and, on PPO, a probe bank whose four
one-sided rows move one member of each of its ankle pairs. The Allosaurus
and the Triceratops robot, not in the table, have no touch-share column
and no sagittal ankle pair, so the probe bank of each holds its statue
rows only; the Allosaurus's `leg_achieved_` keys read all four joints, the
Triceratops robot's only its ankles. The balance columns of
`episode_trace_report.py` follow the same feet: `<label>_touch_share_pad`
is empty except on the T. rex and the Velociraptor.

Behaviour stages trained by `train_behaviors.py` build their own callbacks
and get none of these, nor `progress.json` or the session hardware record.
Their `run.json` names the device (`training.device`) and the torch
version (`versions.torch`), and nothing more of the hardware.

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
`balance` to Stance without changing their payloads or verdicts. A stage
resumed after this change records the new stage name, `stance`, in its
rewritten `stage_config.json`.

The config-name change deliberately changes twelve config-view golden
hashes: PPO and SAC for each of the six stance nodes. All other 637 lines of
the 649-line digest snapshot remain equal, including plant identities,
policy interfaces, task and gate digests, hyperparameters, behavior recipes,
and reward captures. No physics or policy-interface revision is required.

Regression coverage checks the display names through the
summary writers and notebook displays/exports; all six
stance replay producers plus the three recovery nodes; snapshot collection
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
playback; they are not evidence that a trained policy passes its stance gate.

The step 1 telemetry of the Velociraptor stance arm C plan (2026-12-10;
T1 to T6 in part 7 of
`docs/investigations/velociraptor_stance_2026_11/ARM_C_PLAN.md`) is
report-only and adds without removing or renaming any key, column, field
or array a file had before. The schema strings stay
`mesozoic.training-progress/v1` and `mesozoic.episode-trace/v1`. A file
written before it reads as follows:

- `gate_progress.npz`: a same-stage resume keeps the prior file's rows, and
  they read NaN in every key that file lacks (`touch_pad_share_*`,
  `leg_achieved_*`, `eval_seconds`, `wall_time_s`).
- `eval_episodes.csv` and `train_episodes.csv`: every column keeps its
  place, and the rows a resume keeps read empty in the columns they predate.
  In `eval_episodes.csv` those are the touch-share and `live_` columns; in
  `train_episodes.csv` the Velociraptor's touch-share columns, the
  fall-side and spawn columns and `env_episode`. `env_episode` restarts at
  0 in every session, so with `env` it names an episode within its session
  only.
- `policy_probe.npz`: a file without `bank_ankle_side` reads `both` on every
  row. A same-stage resume keeps the rows of a file written before the
  one-sided rows, with `bank_value_*` and `bank_action_*` NaN at the
  one-sided rows, and `value_ankle_left_minus_minus_statue` and
  `value_ankle_right_minus_minus_statue` read NaN (`null` in
  `progress.json`) on them. A model without a sagittal ankle pair, whose
  bank did not change, keeps its rows as they were. On a model with an
  ankle pair every per-row array now holds the one-sided rows too, so a
  reader that averages over every bank row, or takes an extreme, must
  select the mirror-even rows.
- `stage_config.json`: a stage whose first session trained before the
  hardware record has no `run.hardware`, and a `run.resume_sessions` entry
  from before it no `hardware`; a resume in place adds no `run.hardware`
  and records its own session's in its entry. A resume into a fresh
  directory (the command line's default) writes its own `run.hardware`
  there, and the earlier sessions' records, or their absence, are read
  through `run.load_path`. A judge reads a missing record as unverified,
  never as a CPU session, as it reads a record whose `cuda_available` is
  `null` and whose `device` does not start `cuda`
  (`docs/RESULT_BUNDLES.md`).
- `progress.json`: a resume from a file without `sessions` starts the
  history with one entry, that file's own session, from its top-level
  `session_started_at`, `timesteps`, `wall_clock_s` and `steps_per_s`, with
  `start_timesteps` and `device` `null`. The sessions before it are not
  counted in `sessions_total`, and an unreadable file contributes no entry.
- `episode_trace.json`: a summary written before the balance fields still
  renders (`render_episode_trace`), without the spawn and onset line; its
  closing legend gains the sentence on the per-step balance columns, as
  every summary's does.

The digest snapshot is unchanged. The in-suite inertness proof
(`test_curriculum_balance_telemetry.py`) trains each pair with its
switchable additions on and off, and the new evaluation, ledger and probe
telemetry sits behind those switches (the hardware record and the session
history do not). A third pair, the Velociraptor's stance over two training
envs, joins the two T. rex pairs, and its two runs train and evaluate
exactly alike too. `test_curriculum_policy_probe.py` checks that the
mirror-even rows' states, values and actions and every earlier scalar are
bit for bit those of a bank without the one-sided rows, and the two probe
resumes above. `test_curriculum_progress_report.py`, `test_config.py` and
`test_train_base.py` check the session history and the hardware record
across resumes. `test_episode_trace.py` pins every column and field the
trace had before, values included, and checks the balance columns against
an independent re-roll of the Velociraptor's statue, read straight off
`mjData`. `eval_seconds` and `wall_time_s` are wall-clock, so a comparison
of two runs' `gate_progress.npz` leaves them out, as a comparison of their
`policy_probe.npz` leaves out `bank_build_seconds`, the build's wall time.
