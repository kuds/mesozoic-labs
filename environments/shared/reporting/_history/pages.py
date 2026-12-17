"""Page names, quantity definitions and layout specifications shared by training history renderers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ...gait import body_telemetry as _body
from ...gait.constants import SATURATION_ABS
from .schema import (
    _BODY_GROUPS,
    ACTUATOR_FRACTION_COLUMN,
    GAIT_LEDGER_PAGE,
    K3_CRITERION,
    K3_EPISODES,
    LR_PAGE_JOINTS,
    REPORT_SATURATION_BAR,
    ROLLOUT_NAMED_SERIES,
    ROLLOUT_SHARE_LEVEL,
    TRAINING_WINDOW_TIMESTEPS,
)


@dataclass(frozen=True)
class Quantity:
    """One quantity drawn against the step.

    ``kind``: ``column`` (a reduced column, ``{foot}`` for each foot: the
    feet with a centre of pressure or floor readings, or with a hip roll for a hip roll key),
    ``series`` (a continuous evaluation series), ``count`` (a per-evaluation
    count: a line on one run's page, a strip per run on a comparison, never
    smoothed), ``training`` (the training-fall fraction per window, likewise),
    ``actuators`` (``flagged_actuators``: stacked counts per actuator on one
    run's page, a strip per run coloured by the actuator most named on a
    comparison, never smoothed) or ``rollout`` (a :data:`ROLLOUT_SHARES`
    share per training rollout: the named actuators' lines and the rest's
    maximum on one run's page, each run's largest actuator on a comparison,
    never smoothed), or ``k3`` (the judge's K3 inputs at each judged
    checkpoint, from the files a caller named: drawn only when some run has
    them).
    """

    key: str
    title: str
    unit: str
    kind: str = "column"
    spread: str | None = "std"  # one run: "std" band, "max" or "min" worst-episode line, or None
    scale: float = 1.0
    per_foot: bool = False
    ramp: str = "orange"  # a count strip's sequential ramp
    annotate: bool = False  # write each non-zero count (sparse counts only)
    #: A line panel's least y span (its unit), centred on the data, with plain tick labels: a near-constant series
    #: (a statue's head tip) is not drawn at micrometre scale with an offset; 0 leaves the panel's autoscale.
    min_span: float = 0.0
    #: Several columns on one panel (one run's page; a comparison draws one panel per column): each an exact column
    #: name or ``re:<pattern>`` matched against the reduced columns, in the ledger's order; ``strip_suffix`` is cut
    #: from each name for its label.  A left-right pair (``r_``/``l_``, ``right_``/``left_``, ``fr_``/``fl_``,
    #: ``rr_``/``rl_``, or the feet ``r``/``l``) shares a colour, right solid, left dashed.
    members: tuple[str, ...] = ()
    strip_suffix: str = ""
    #: Only the members that are non-zero at some evaluation of some run are drawn (the rest are said to be 0).
    nonzero_only: bool = False
    #: A log y axis (non-positive values are not drawn).
    log: bool = False
    #: ``(low column, high column)``: shaded from the evaluation's lowest episode value of the first to its highest of
    #: the second (one run's page).
    band: tuple[str, str] | None = None
    #: Extra reference lines: ``(y, label, linestyle)``; ``zero`` adds the zero line.
    lines: tuple[tuple[float, str, str], ...] = ()
    zero: bool = False


@dataclass(frozen=True)
class PageSpec:
    """One page: its file stem, title, caption and quantities, one per panel (per foot per panel when compared).

    The caption may name ``{episodes}`` (the evaluation sizes), ``{band}``
    (the band edges counted), ``{saturation_note}`` and ``{named_note}`` (the
    runs whose ledger names no actuator).
    """

    name: str
    title: str
    caption: str
    quantities: tuple[Quantity, ...]


_FH = "mean over the evaluation's full-horizon episodes"
#: What a one-run panel draws besides the mean, said in its title.
_SPREAD_NOTES = {
    "std": " (shaded: +/- 1 std over those episodes)",
    "max": " (dashed: the worst episode)",
    "min": " (dashed: the lowest episode)",
}
_PER_EPISODE = (
    "the bar applies to each episode's own value, so the count of episodes over it is drawn below; a mean under "
    "the bar does not mean every episode is"
)
PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "01_outcomes",
        "Outcomes: clean episodes, falls and return",
        "Counts are over each evaluation's episodes ({episodes}). Clean is the in-training hold_quality/v2 screen "
        "at yaw 0 without the statue-relative criteria (never a verdict). Evaluation episodes are the deterministic "
        "policy's; the training falls come from train_episodes.csv (the stochastic policy). Counts are never "
        "smoothed: a comparison draws one strip per run, a cell per evaluation (per window for training falls)."
        "{k3_note}",
        (
            Quantity("clean", "Clean episodes per evaluation (screen_v2_clean = 1)", "episodes", "count", ramp="blue"),
            Quantity(
                "falls",
                "Falls per evaluation (episodes shorter than the horizon; each fall count is written beside it)",
                "episodes",
                "count",
                annotate=True,
            ),
            Quantity(
                "fall_fraction",
                f"Training falls: fraction of the training episodes ending in each {TRAINING_WINDOW_TIMESTEPS:,}-step "
                "window that did not reach the time limit",
                "fraction",
                "training",
            ),
            Quantity("mean_return", "Mean evaluation return (all episodes)", "return", "series", None),
            Quantity(
                "k3",
                f"Judge K3 readout, never a verdict: joint-space noise falls and own-sigma falls of {K3_EPISODES} "
                "episodes at each judged checkpoint ({judges}), against the stance5 replication judge's K3 criterion, "
                f"the same K3 as stance3's to stance5's ({K3_CRITERION})",
                f"falls of {K3_EPISODES}",
                "k3",
                None,
            ),
        ),
    ),
    PageSpec(
        "02_saturation",
        "Actuator saturation and force",
        "A saturation flag is an episode whose screen_v2_reasons lists max_actuator_saturation_fraction: some actuator "
        "was commanded at |action| >= 0.99 on more than the stage's bar fraction of its post-settle window steps (the "
        "metric is the largest per-actuator fraction); on a stage with no screen (locomote, follow_direction, "
        f"recover) it is an episode whose settled_saturated_actuator_fraction, the same metric over the report window "
        f"after the reset transient, exceeds {REPORT_SATURATION_BAR:g}, and the actuator is settled_saturated_actuator. "
        "An evaluation with >= 5 such episodes is flagged (the scorers' "
        "rule, set on 10-episode evaluations{saturation_note}); two flagged evaluations in a row are an alarm (dotted "
        "line; on a comparison's strip, a triangle). Each flagged episode names its actuator, eval_episodes.csv's "
        "saturated_actuator: the one with the largest fraction (the lowest index on a tie), with its sign (+: every "
        "saturated step commanded +1; -: every one -1; +/-: both){named_note}; an alarm is labelled with the actuator "
        "its flagged episodes name most (counted over its signs, with the sign most of them carry; a comparison's cell "
        "likewise per evaluation). saturated_actuator_fraction is that largest fraction, the metric the bar reads. "
        "actuator_force_frac_max is about force, not the action command. The last two panels are the training "
        "rollouts' (policy_probe.npz): the stochastic policy's samples, which env.step clips to the action bounds "
        "(the rollout buffer keeps them unclipped), and the policy's mean action at the same observations, each "
        "actuator's share per rollout at the high bound (+, solid) and the low one (-, dashed); the deterministic "
        "evaluation acts on that mean, clipped. An actuator at a bound is named once its share reaches "
        f"{ROLLOUT_SHARE_LEVEL:g} at some rollout (at most {ROLLOUT_NAMED_SERIES}, the highest peak first, in its "
        "flagged episodes' colour above, else one no flagged actuator holds); grey: the largest share of every other "
        "actuator and bound. A comparison draws each run's largest actuator share per rollout, its two bounds summed "
        "(as policy_probe/rollout_*_share_max in TensorBoard), with the actuator it traces at its peak beside the "
        "run's name. Never smoothed{rollout_note}. The last panel is diagnostics.npz's (DiagnosticsCallback, "
        f"written for every model and both algorithms, so it is drawn where the probe is absent, as under SAC, or "
        f"built no bank): each actuator's share of the rollout's sampled actions at |action| >= {SATURATION_ABS:g}, "
        "the gate's threshold, split by sign; under PPO a rollout is the buffer and the sample is the Gaussian's "
        "before the clip, under SAC a train_freq block of tanh-squashed samples{training_note}.",
        (
            Quantity(
                "saturated",
                "Saturation-flagged episodes per evaluation (>= 5 flags the evaluation)",
                "episodes",
                "count",
            ),
            Quantity(
                "flagged_actuators",
                "Saturation-flagged episodes per evaluation by the actuator each names, with its sign "
                "(saturated_actuator)",
                "episodes",
                "actuators",
            ),
            Quantity(
                ACTUATOR_FRACTION_COLUMN,
                "saturated_actuator_fraction: each episode's largest per-actuator fraction of window steps at "
                f"|action| >= {SATURATION_ABS:g} (max_actuator_saturation_fraction); {_FH}",
                "fraction of window steps",
                spread="max",
            ),
            Quantity(
                "actuator_force_frac_max",
                "actuator_force_frac_max: the highest window mean of |F| / limit over the force-limited actuators "
                f"(limit 1.0; the saturation flags are about the action command, not force); {_FH}",
                "fraction of limit",
                spread="max",
            ),
            Quantity(
                "rollout_action_clip",
                "Training rollouts: share of each actuator's sampled actions clipped at a bound (+ the high bound, "
                "- the low one), per rollout",
                "share of rollout steps",
                "rollout",
                None,
            ),
            Quantity(
                "rollout_mu_beyond",
                "Training rollouts: share of each actuator's policy mean actions beyond a bound (+ above the high "
                "bound, - below the low one), per rollout",
                "share of rollout steps",
                "rollout",
                None,
            ),
            Quantity(
                "training_saturated",
                f"Training rollouts (diagnostics.npz, every model and algorithm): share of each actuator's sampled "
                f"actions at |action| >= {SATURATION_ABS:g} (+ at the high bound, - at the low one), per rollout",
                "share of rollout steps",
                "rollout",
                None,
            ),
        ),
    ),
    PageSpec(
        "03_foot_cop",
        "Whole-foot centre of pressure, per foot",
        "The signed whole-foot CoP fore-aft: every floor contact of the limb, in half-lengths of the declared support "
        "span: 0 the middle of the span, -1 the heel line, +1 the toe line, + toward the toe. The reward band (dotted, "
        "{band}) is paid per window step on each loaded foot's CoP, not on this signed mean over episodes, in which "
        "toe and heel episodes cancel: the count of episodes with either foot's window mean outside the band is drawn "
        "below it. max_foot_cop_fore_aft is each episode's maximum over the feet of the window mean of |CoP| (an "
        "unloaded step counted as 1); no stage declares its bar.",
        (
            Quantity(
                "{foot}_foot_cop_fore_aft",
                f"Whole-foot CoP fore-aft, signed; {_FH}",
                "half-lengths (+ toe)",
                per_foot=True,
            ),
            Quantity(
                "foot_cop_outside_band",
                "Full-horizon episodes with either foot's whole-foot window-mean CoP outside the band {band}",
                "episodes",
                "count",
            ),
            Quantity(
                "max_foot_cop_fore_aft",
                f"max_foot_cop_fore_aft per episode (report-only, no bar); {_FH}",
                "half-lengths",
                spread="max",
            ),
        ),
    ),
    PageSpec(
        "04_pad_cop",
        "Pad (sole) centre of pressure and the pad rail, per foot",
        "The signed fore-aft pad CoP in pad half-lengths (+1 the toe edge, -1 the heel edge). The pad rail "
        "max_sole_cop_fore_aft is each episode's maximum over the feet of the window mean of |pad CoP|, an unloaded "
        "step counted as 1: " + _PER_EPISODE + ". The signed mean is not the rail's statistic (toe and heel episodes, "
        "and the two feet, cancel in it), so the rail's bar is drawn on the rail's own panel only. Dotted: the pad "
        "band's edges ({pad_band}), paid per window step.",
        (
            Quantity(
                "{foot}_sole_cop_fore_aft",
                f"Pad CoP fore-aft, signed; {_FH}",
                "pad half-lengths (+ toe)",
                per_foot=True,
            ),
            Quantity(
                "max_sole_cop_fore_aft",
                f"Pad rail: max_sole_cop_fore_aft per episode; {_FH}",
                "pad half-lengths",
                spread="max",
            ),
            Quantity(
                "max_sole_cop_fore_aft_over_bar",
                "Full-horizon episodes over the pad rail's bar (their max_sole_cop_fore_aft above {bar})",
                "episodes",
                "count",
            ),
            Quantity(
                "sole_cop_outside_pad_band",
                "Full-horizon episodes with either foot's pad window-mean CoP outside the pad band {pad_band}",
                "episodes",
                "count",
            ),
        ),
    ),
    PageSpec(
        "05_digits_margins",
        "Digit share and toe moment margin, per foot",
        "Digit share: the post-settle floor force on the digits over the whole limb's. Toe margin: the floor-load "
        "moment left before the whole-foot CoP reaches the toe line (N m).",
        (
            Quantity("{foot}_digit_share", f"Digit share; {_FH}", "fraction of limb force", per_foot=True),
            Quantity("{foot}_toe_margin_nm", f"Toe moment margin; {_FH}", "N m", per_foot=True),
        ),
    ),
    PageSpec(
        "06_balance",
        "Whole-body balance",
        "XcoM margins: how far the extrapolated centre of mass is inside the declared toe and heel lines (m, + "
        "inside), each episode's window minimum. CoM: the centre of mass ahead of the feet's reference point. "
        "Pitch: the root's forward axis above horizontal. Floor load is each foot's share of the total load "
        "after settling. Duty is the fraction of steps that foot was down. Imbalance is the absolute difference "
        "between the total shares on the left and right.",
        (
            Quantity(
                "xcom_toe_margin_min_m",
                f"XcoM toe margin, window minimum; {_FH}",
                "m (+ inside)",
                spread="min",
            ),
            Quantity(
                "xcom_heel_margin_min_m",
                f"XcoM heel margin, window minimum; {_FH}",
                "m (+ inside)",
                spread="min",
            ),
            Quantity("com_fore_aft_mean_m", f"CoM ahead of the feet, window mean; {_FH}", "m (+ forward)"),
            Quantity("root_pitch_mean_deg", f"Root pitch, window mean; {_FH}", "degrees (+ nose up)"),
            Quantity("{foot}_floor_load_share", f"Floor load share per foot, {_FH}", "fraction", per_foot=True),
            Quantity("{foot}_floor_duty", f"Floor contact duty per foot, {_FH}", "fraction", per_foot=True),
            Quantity("floor_load_imbalance", f"Left-right floor load imbalance, {_FH}", "fraction"),
        ),
    ),
    PageSpec(
        "07_sole_roll",
        "Sole tilt and corner lift (the gate's roll rails)",
        "Each episode's maximum over the feet of the sole's post-settle mean tilt and corner lift, the numbers the "
        "gate's roll rails read; dashed horizontal: the stage's bar. "
        + _PER_EPISODE[0].upper()
        + _PER_EPISODE[1:]
        + ".",
        (
            Quantity(
                "max_sole_tilt_deg",
                f"Sole tilt, max over the feet; {_FH}",
                "degrees",
                spread="max",
            ),
            Quantity(
                "max_sole_corner_lift_m",
                f"Sole corner lift, max over the feet; {_FH}",
                "mm",
                spread="max",
                scale=1000.0,
            ),
            Quantity(
                "max_sole_tilt_deg_over_bar",
                "Full-horizon episodes over the tilt bar (their max_sole_tilt_deg above {bar})",
                "episodes",
                "count",
            ),
            Quantity(
                "max_sole_corner_lift_m_over_bar",
                "Full-horizon episodes over the corner-lift bar (their max_sole_corner_lift_m above {bar})",
                "episodes",
                "count",
            ),
        ),
    ),
    PageSpec(
        "08_floor_forces",
        "Floor shear and friction-cone use, per foot",
        "Shear over normal: the floor's forward force over its normal force on the limb, summed over the loaded "
        "window steps (+ the floor pushes forward). Cone use: the horizontal floor force over mu F_z, the window mean.",
        (
            Quantity("{foot}_shear_over_normal", f"Shear over normal; {_FH}", "ratio (+ forward)", per_foot=True),
            Quantity(
                "{foot}_cone_use_mean", f"Friction-cone use, window mean; {_FH}", "fraction of cone", per_foot=True
            ),
        ),
    ),
    PageSpec(
        "09_asymmetry",
        "Left-right asymmetry of the legs: hip pitch, knee, ankle and hip roll",
        "The achieved joint angle offset from the home pose, left minus right, each side signed about the animal's "
        "leftward axis (leg_q_<left>_minus_<right>_<joint>_deg); a mirror-symmetric posture reads 0. Hip roll: each "
        "episode's left leg's <left>_hip_roll_mean_deg minus its right leg's, both signed + abduction (the foot away "
        "from the midline), so a mirror-symmetric posture reads 0 too and + means the left leg is the more abducted "
        "(for example, a lean to the right). Quadrupeds have separate front and rear panels. "
        "Hip roll is recorded only in ledgers "
        "written since its columns were added{posture_note}.",
        tuple(
            Quantity(
                f"lr:{joint}",
                f"{joint.replace('_', ' ').capitalize()}: left minus right"
                + (" (each leg + abduction)" if joint == "hip_roll" else "")
                + f"; {_FH}",
                "degrees",
            )
            for joint in LR_PAGE_JOINTS
        ),
    ),
)
#: The pages drawn after the policy std page (``10_policy_std``), so the earlier pages keep their names: the head
#: posture and the hip roll per leg (``gait.posture_telemetry``), report-only columns no gate reads.
POSTURE_PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "11_head_posture",
        "Head posture: head-tip height, neck and head pitch",
        "Report only: no gate criterion reads where the head is (gait.posture_telemetry). Over each episode's "
        "post-settle window: the head tip's height (the model's head_tip site, else snout_tip, in m above the floor "
        "plane, the env's own head_tip_z), its mean and its minimum; the neck's pitch (its pitch hinges summed) and "
        "the head's on the neck, each from its home angle, + nose down. Dotted: the head_clearance reward's target "
        "height (reward_weights.head_clearance_target), where the stage records one: {head_target}. Recorded only in "
        "ledgers written since these columns were added{posture_note}.",
        (
            Quantity("head_tip_height_mean_m", f"Head-tip height, window mean; {_FH}", "m", min_span=0.05),
            Quantity(
                "head_tip_height_min_m",
                f"Head-tip height, window minimum; {_FH}",
                "m",
                spread="min",
                min_span=0.05,
            ),
            Quantity(
                "neck_pitch_mean_deg",
                f"Neck pitch (its hinges summed), window mean; {_FH}",
                "deg (+ nose down)",
                min_span=1.0,
            ),
            Quantity(
                "head_pitch_mean_deg", f"Head pitch on the neck, window mean; {_FH}", "deg (+ nose down)", min_span=1.0
            ),
        ),
    ),
    PageSpec(
        "12_hip_roll",
        "Hip roll, per leg",
        "Report only: no gate criterion reads the hip roll (gait.posture_telemetry). Each leg's hip roll hinge "
        "from its home angle over the post-settle window, signed + abduction (the foot away from the midline) on "
        "either side, so a mirror-symmetric posture reads the same on both legs: the window mean, and the window "
        "maximum of the absolute angle from home (unsigned). The left-minus-right difference is on the asymmetry "
        "page. Recorded only in ledgers written since these columns were added{posture_note}.",
        (
            Quantity(
                "{foot}_hip_roll_mean_deg",
                f"Hip roll, window mean; {_FH}",
                "degrees (+ abduction)",
                per_foot=True,
                min_span=1.0,
            ),
            Quantity(
                "{foot}_hip_roll_max_abs_deg",
                f"Hip roll, window maximum of |angle from home|; {_FH}",
                "degrees",
                spread="max",
                per_foot=True,
                min_span=1.0,
            ),
        ),
    ),
)


_SIDED = r"(?:r|l|right|left|fr|fl|rr|rl)_"
_COMMAND = re.escape(_body.COMMAND_SUFFIX)
_BODY_NOTE = (
    " Recorded only in ledgers written since these columns were added (gait.body_telemetry; report only, no gate "
    "reads them){body_note}."
)
#: The pages drawn after the hip roll page, each from the ledger's body columns (``gait.body_telemetry``): the
#: commands, the tail and body posture, the energy and smoothness, the drift and slip.
BODY_PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "13_commands",
        "Commands: each actuator's window-mean command, and the actuators at rail and parked",
        "Each actuator's command, the deterministic policy's action clipped to [-1, 1] (+ toward the upper end of the "
        "actuator's ctrlrange), averaged over each episode's post-settle window, then over the evaluation's "
        "full-horizon episodes. A left-right pair shares a colour (right solid, left dashed); on the T. rex the "
        "mirror map signs both hip rolls -1, so a mirror-symmetric policy draws that pair as mirror images about 0 "
        "(neck_yaw, its own mirror, at 0). The command is the policy's, before the env's action filter (on the T. "
        "rex a 10 Hz first-order low-pass sits between it and ctrl). Dotted: +/-0.60, the tail screen's PARKED "
        "line; dashed: the rails at +/-1. Below, per evaluation, the full-horizon episodes with an actuator AT RAIL "
        "(more than 10% of its window steps at |command| >= 0.99, signed by the majority of those steps) and PARKED "
        "(not at rail, |window mean| >= 0.60), by actuator and sign, stacked: an episode naming several actuators "
        "is counted once for each, so a bar can exceed the evaluation's episodes. Descriptive classes (the tail "
        "screen's), never a verdict, never smoothed. The last panel is each actuator's own share of window steps at "
        "|command| >= 0.99 (<actuator>_saturated_share, the gate's per-actuator fraction, whose largest is "
        "saturated_actuator_fraction), so an actuator below the 10% rail is visible too." + _BODY_NOTE,
        (
            Quantity(
                f"<leg actuator>{_body.COMMAND_SUFFIX}",
                f"Leg actuators: window-mean command; {_FH}",
                "action units",
                spread=None,
                members=(f"re:{_SIDED}.+{_COMMAND}",),
                strip_suffix=_body.COMMAND_SUFFIX,
            ),
            Quantity(
                f"<tail actuator>{_body.COMMAND_SUFFIX}",
                f"Tail actuators: window-mean command; {_FH}",
                "action units",
                spread=None,
                members=(f"re:tail_.+{_COMMAND}",),
                strip_suffix=_body.COMMAND_SUFFIX,
            ),
            Quantity(
                f"<other actuator>{_body.COMMAND_SUFFIX}",
                f"Neck, head and other actuators: window-mean command; {_FH}",
                "action units",
                spread=None,
                members=(f"re:(?!tail_)(?!{_SIDED}).+{_COMMAND}",),
                strip_suffix=_body.COMMAND_SUFFIX,
            ),
            Quantity(
                "rail_named",
                "Full-horizon episodes per evaluation with an actuator at rail, by actuator and sign (rail_actuators)",
                "episodes, once per actuator",
                "actuators",
            ),
            Quantity(
                "parked_named",
                "Full-horizon episodes per evaluation with an actuator parked, by actuator and sign (parked_actuators)",
                "episodes, once per actuator",
                "actuators",
            ),
            Quantity(
                f"<actuator>{_body.SATURATED_SHARE_SUFFIX}",
                f"Each actuator's share of window steps at |command| >= {SATURATION_ABS:g}; {_FH}",
                "fraction of window steps",
                spread=None,
                members=(f"re:.+{re.escape(_body.SATURATED_SHARE_SUFFIX)}",),
                strip_suffix=_body.SATURATED_SHARE_SUFFIX,
            ),
        ),
    ),
    PageSpec(
        "14_tail_body",
        "Tail and body posture: the tail's chord and joints, the pelvis height, pitch and roll",
        "Over each episode's post-settle window, then the evaluation's full-horizon episodes. The tail-tip chord: the "
        "angle above horizontal of the line from the tail's base (its first hinge's anchor, carried by the pelvis) "
        "to the tail_tip site, + tip above the base. Each tail hinge's angle from home, signed so + raises the tail "
        "tip (pitch) or moves it to the animal's left (yaw). The root body's (the pelvis's) height above z = 0, and "
        "its pitch (+ nose up) and roll (+ left side up) about the heading: shaded, from the lowest episode's window "
        "minimum to the highest episode's window maximum." + _BODY_NOTE,
        (
            Quantity(
                "tail_tip_chord_mean_deg",
                f"Tail-tip chord angle, window mean; {_FH}",
                "deg (+ tip above base)",
                spread=None,
                band=("tail_tip_chord_min_deg", "tail_tip_chord_max_deg"),
                zero=True,
                min_span=2.0,
            ),
            Quantity(
                "tail_<n>_<pitch|yaw>_mean_deg",
                f"Tail hinges from home, window mean; {_FH}",
                "deg (pitch + tip up, yaw + tip left)",
                spread=None,
                members=(r"re:tail_\d+_(?:pitch|yaw)_mean_deg",),
                strip_suffix="_mean_deg",
                zero=True,
                min_span=2.0,
            ),
            Quantity(
                "root_height_<mean|min>_m",
                f"Root (pelvis) height: window mean and window minimum; {_FH}",
                "m",
                spread=None,
                members=tuple(_body.ROOT_HEIGHT_COLUMNS),
                min_span=0.02,
            ),
            Quantity(
                "root_pitch_mean_deg",
                f"Root pitch, window mean; {_FH}",
                "deg (+ nose up)",
                spread=None,
                band=tuple(_body.ROOT_PITCH_COLUMNS),  # type: ignore[arg-type]
                zero=True,
                min_span=1.0,
            ),
            Quantity(
                "root_roll_mean_deg",
                f"Root roll, window mean; {_FH}",
                "deg (+ left side up)",
                spread=None,
                band=("root_roll_min_deg", "root_roll_max_deg"),
                zero=True,
                min_span=1.0,
            ),
        ),
    ),
    PageSpec(
        "15_energy",
        "Energy and smoothness per actuator group: mechanical work, peak power, torque and command jitter",
        "From each actuator's force F and velocity v at every physics substep of each episode's post-settle window "
        "(p = F v, the mechanical power of any transmission), per group: legs (the actuators on the chains from the "
        "root to each foot), tail, neck and head (other: any actuator outside them). Absolute work sums |p| dt (the "
        "energy the servos move either way: holding chatter, tremor); net work sums p dt (+ the actuators deliver "
        "energy to the body, - they absorb it); positive and negative work are (abs + net) / 2 and (net - abs) / 2. "
        "Peak power: the largest substep sum of |p|. Torque RMS as a fraction of each actuator's force limit, "
        "comparable across groups whose limits differ 30-fold. Command jitter: the RMS step-to-step change of the "
        "group's commands, the policy's raw command as the evaluation's action_delta reads it (on the T. rex a 10 Hz "
        "first-order low-pass sits between it and ctrl, so the actuators see about 3 times less step-to-step change "
        "under K3's joint-space noise, measured). Last, each leg's absolute work." + _BODY_NOTE,
        tuple(
            Quantity(
                f"<group>_{suffix}",
                f"{title}; {_FH}",
                unit,
                spread=None,
                members=(rf"re:(?:{'|'.join(_BODY_GROUPS)})_{suffix}",),
                strip_suffix=f"_{suffix}",
                log=log,
                zero=zero,
            )
            for suffix, title, unit, log, zero in (
                ("work_abs_j", "Absolute mechanical work per group, per episode window", "J (log)", True, False),
                ("work_net_j", "Net mechanical work per group, per episode window", "J (+ delivered)", False, True),
                ("power_peak_w", "Peak mechanical power per group", "W (log)", True, False),
                ("torque_rms_frac", "Torque RMS per group, as a fraction of the force limit", "fraction", False, False),
                (
                    "command_delta_rms",
                    "Command jitter per group: RMS step-to-step change",
                    "action units",
                    False,
                    False,
                ),
            )
        )
        + (
            Quantity(
                f"<foot>_{_body.LEG_WORK_FIELD}",
                f"Absolute mechanical work per leg, per episode window; {_FH}",
                "J (log)",
                spread=None,
                members=(f"re:[A-Za-z0-9]+_{_body.LEG_WORK_FIELD}",),
                strip_suffix=f"_{_body.LEG_WORK_FIELD}",
                log=True,
            ),
        ),
    ),
    PageSpec(
        "16_drift_slip",
        "Drift and slip: the pelvis's displacement, path and yaw, and each foot's slip",
        "Over each episode's post-settle window, then the evaluation's full-horizon episodes. The root's net "
        "horizontal displacement split along the heading at the window's start (+ forward, + left); its path length "
        "beside the net displacement (the screen's window_displacement_m), so a sway the net hides shows; the signed "
        "yaw change (+ turning left; its magnitude is the screen's window_yaw_change_deg). Slip: the distance the "
        "loaded foot's contact points slide on the floor, from the contacts' tangential velocity (efc_vel), each "
        "substep weighted by its floor force, while the limb carries load; site travel: the foot's reference site's "
        "net horizontal travel (its maximum over the feet is the screen's max_foot_slide_m), so a back-and-forth "
        "slide reads slip well above travel." + _BODY_NOTE,
        (
            Quantity(
                "window_displacement_<fore_aft|lateral>_m",
                f"Root displacement over the window, fore-aft and lateral; {_FH}",
                "m (+ forward, + left)",
                spread=None,
                members=("window_displacement_fore_aft_m", "window_displacement_lateral_m"),
                strip_suffix="_m",
                zero=True,
                min_span=0.005,
            ),
            Quantity(
                "window_<path_length|displacement>_m",
                f"Root path length and net displacement over the window; {_FH}",
                "m",
                spread=None,
                members=("window_path_length_m", "window_displacement_m"),
                strip_suffix="_m",
                min_span=0.005,
            ),
            Quantity(
                "window_yaw_change_signed_deg",
                f"Signed yaw change over the window; {_FH}",
                "deg (+ left)",
                zero=True,
                min_span=1.0,
            ),
            Quantity(
                "<foot>_slip_m",
                f"Slip per foot over the window; {_FH}",
                "m (log)",
                spread=None,
                members=("re:[A-Za-z0-9]+_slip_m",),
                strip_suffix="_slip_m",
                log=True,
            ),
            Quantity(
                "<foot>_site_travel_m",
                f"Foot site net travel over the window; {_FH}",
                "m (log)",
                spread=None,
                members=("re:[A-Za-z0-9]+_site_travel_m",),
                strip_suffix="_site_travel_m",
                log=True,
            ),
        ),
    ),
)
#: The last page, after the exploration and K3 page and the normalization page: the four MjData-derived extras of
#: the sensor assessment (joint stops, base wrenches, centre of mass and capture point, centroidal angular momentum,
#: head rate), on one page of their own so the pages before it are the specification's.
DYNAMICS_PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "19_body_dynamics",
        "Body dynamics read from MjData: joint stops, base wrenches, balance margins, angular momentum, head rate",
        "No MuJoCo sensor: each is computed by the evaluation recorder from MjData. Joint stops (each limited tail "
        "hinge and leg joint; a joint never on a stop is not drawn): the share of window substeps its limit "
        "constraint pushes, and that constraint's mean torque about the joint's own axis (+ toward the upper end of "
        "its range, so a joint resting on its lower stop reads +; on the T. rex +q moves the foot to the animal's "
        "left on both hip rolls, so a mirror-symmetric pair on its two abduction stops reads opposite signs, and "
        "tail_1_yaw's + is the stop pushing the tip to the right, while the tail page's tail_1_yaw reads + tip "
        "left); commanded to the rail is the commands page's, "
        "carrying load on the mechanical stop is this. Base wrenches: what the tail (the neck with the head) exerts on "
        "its parent body about its first joint's anchor, from cfrc_int: the pitch moment (+ pitches the parent nose "
        "up) and the load it hangs on it. Balance margins (+ inside the support): the centre of mass's and the "
        "capture point's (c + v / sqrt(g / h), the CoM velocity from the centroidal momentum) window minimum to the "
        "toe and heel lines. The centroidal angular momentum's RMS about the heading axes. The head's angular-rate "
        "RMS, whole and about the heading axes." + _BODY_NOTE,
        (
            Quantity(
                "<joint>_stop_share",
                f"Joint stops: share of window substeps on the stop; {_FH}",
                "share",
                spread=None,
                members=("re:.+_stop_share",),
                strip_suffix="_stop_share",
                nonzero_only=True,
            ),
            Quantity(
                "<joint>_stop_torque_mean_nm",
                f"Joint stops: mean stop torque about the joint's axis; {_FH}",
                "N m (+ toward the range's upper end)",
                spread=None,
                members=("re:.+_stop_torque_mean_nm",),
                strip_suffix="_stop_torque_mean_nm",
                nonzero_only=True,
                zero=True,
            ),
            Quantity(
                "<base>_pitch_moment_mean_nm",
                f"Tail-base and neck-base pitch moment on the parent, window mean; {_FH}",
                "N m (+ parent nose up)",
                spread=None,
                members=("tail_base_pitch_moment_mean_nm", "neck_base_pitch_moment_mean_nm"),
                strip_suffix="_pitch_moment_mean_nm",
                zero=True,
            ),
            Quantity(
                "<base>_force_down_mean_n",
                f"Tail-base and neck-base load on the parent (downward), window mean; {_FH}",
                "N",
                spread=None,
                members=("tail_base_force_down_mean_n", "neck_base_force_down_mean_n"),
                strip_suffix="_force_down_mean_n",
            ),
            Quantity(
                "<com|capture>_<toe|heel>_margin_min_m",
                f"Centre of mass and capture point: window minimum margin to the toe and heel lines; {_FH}",
                "m (+ inside)",
                spread=None,
                members=(
                    "com_toe_margin_min_m",
                    "capture_toe_margin_min_m",
                    "com_heel_margin_min_m",
                    "capture_heel_margin_min_m",
                ),
                strip_suffix="_margin_min_m",
                zero=True,
            ),
            Quantity(
                "angular_momentum_<axis>_rms_nms",
                f"Centroidal angular momentum RMS about the heading axes; {_FH}",
                "N m s",
                spread=None,
                members=tuple(f"angular_momentum_{axis}_rms_nms" for axis in ("pitch", "roll", "yaw")),
                strip_suffix="_rms_nms",
            ),
            Quantity(
                "head_<axis>_rate_rms_dps",
                f"Head angular rate RMS, whole and about the heading axes; {_FH}",
                "deg/s",
                spread=None,
                members=tuple(_body.HEAD_RATE_COLUMNS),
                strip_suffix="_rms_dps",
            ),
        ),
    ),
)
#: The two pages drawn by their own figures between :data:`BODY_PAGES` and :data:`DYNAMICS_PAGES`.
EXPLORATION_PAGE = "17_exploration_k3"
NORMALIZATION_PAGE = "18_obs_normalization"


def page_names() -> list[str]:
    """Every page's name in the order a report draws them: :data:`PAGES`, ``10_policy_std``, :data:`POSTURE_PAGES`,
    :data:`BODY_PAGES`, ``17_exploration_k3``, ``18_obs_normalization``, :data:`DYNAMICS_PAGES` and
    ``20_gait_ledger``."""
    return (
        [spec.name for spec in PAGES]
        + ["10_policy_std"]
        + [spec.name for spec in (*POSTURE_PAGES, *BODY_PAGES)]
        + [EXPLORATION_PAGE, NORMALIZATION_PAGE]
        + [spec.name for spec in DYNAMICS_PAGES]
        + [GAIT_LEDGER_PAGE]
    )


@dataclass
class Page:
    """One rendered page."""

    name: str
    title: str
    caption: str
    png: bytes
