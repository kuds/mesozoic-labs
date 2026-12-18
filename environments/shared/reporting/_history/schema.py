"""Saved record names, column definitions and report-only thresholds."""

from __future__ import annotations

import re

from ...gait import body_telemetry as _body
from ...gait.constants import SATURATION_ABS
from ...gait.posture_telemetry import HEAD_POSTURE_COLUMNS, HIP_ROLL_FIELDS
from ...gait.stance_metrics import SATURATED_ACTUATOR_COLUMNS
from ...run_layout import EVAL_EPISODES_FILENAME as EVAL_EPISODES_FILENAME
from ...run_layout import POLICY_PROBE_FILENAME as POLICY_PROBE_FILENAME
from ...run_layout import STAGE_CONFIG_FILENAME as STAGE_CONFIG_FILENAME
from ...run_layout import TRAIN_EPISODES_FILENAME as TRAIN_EPISODES_FILENAME
from ...run_layout import TRAINING_HISTORY_HTML

#: The JSON summary's schema string.
SCHEMA = "mesozoic.training-history/v1"
PROGRESS_FILENAME = "progress.json"
PLANT_IDENTITY_FILENAME = "plant_identity.json"
#: The files a report writes into its output directory.
HTML_FILENAME = TRAINING_HISTORY_HTML
JSON_FILENAME = "training_history.json"

#: The screen bar whose failures are counted as saturation flags.
SATURATION_REASON = "max_actuator_saturation_fraction"
#: An evaluation is flagged when at least this many of its episodes fail :data:`SATURATION_REASON`.
SATURATION_FLAG_EPISODES = 5
#: This many flagged evaluations in a row are an alarm, at the last of them.
SATURATION_ALARM_IN_A_ROW = 2
#: The evaluation size the flag rule was set on (the stance4 and stance5 ledgers' 10 episodes).
SATURATION_RULE_EPISODES = 10
#: The ledger's saturating-actuator columns read here (``gait.stance_metrics.SATURATED_ACTUATOR_COLUMNS``): the
#: actuator behind each episode's max_actuator_saturation_fraction, that fraction, and the share of its saturated
#: window steps commanded positive.
ACTUATOR_COLUMN, ACTUATOR_FRACTION_COLUMN, ACTUATOR_SHARE_COLUMN = SATURATED_ACTUATOR_COLUMNS[:3]
#: A stage with no screen (no ``screen_v2_reasons``: locomote, follow_direction, recover) is flagged from its
#: report-window columns instead (``eval_diagnostics.SETTLED_SATURATION_COLUMNS``, the saturating actuator after
#: the reset transient): an episode whose ``settled_saturated_actuator_fraction`` exceeds this bar, every hold
#: gate's ``max_actuator_saturation_fraction`` bar.  Report only: no such stage's gate reads saturation.
SETTLED_PREFIX = "settled_"
SETTLED_FRACTION_COLUMN = f"{SETTLED_PREFIX}{ACTUATOR_FRACTION_COLUMN}"
REPORT_SATURATION_BAR = 0.10
#: A flagged episode whose row records no actuator: its window was unmeasured (a NaN fraction fails the bar), or the
#: row was written before the column existed (an empty fraction cell: a resumed run's earlier rows).
UNMEASURED_ACTUATOR = "(unmeasured)"
NOT_RECORDED_ACTUATOR = "(not recorded)"
#: The training-fall window: ``progress.json``'s ``training_rollouts.window_timesteps``.
TRAINING_WINDOW_TIMESTEPS = 262_144
#: The per-actuator std reads: at most this many periodic checkpoints (evenly spaced by step), within this budget.
POLICY_STD_MAX_PERIODIC = 12
POLICY_STD_BUDGET_S = 10.0
#: Two periodic checkpoints are joined by a solid line when their gap is at most this many times the run's spacing.
POLICY_STD_JOIN_GAP = 1.5

#: The probe's per-rollout, per-actuator arrays read (``policy_probe.rollout_action_shares``), each (rollouts,
#: actuators); ``rollout_rows`` (the buffer rows each was read over, 0 for none) beside them.
ROLLOUT_ARRAYS: tuple[str, ...] = (
    "rollout_action_clip_high_share",
    "rollout_action_clip_low_share",
    "rollout_action_saturated_share",
    "rollout_mu_beyond_high_share",
    "rollout_mu_beyond_low_share",
    "rollout_mu_mean",
    "rollout_mu_q50",
    "rollout_mu_q95",
)
#: The two shares drawn, each at the high bound (``+``) and the low one (``-``).
ROLLOUT_SHARES: dict[str, tuple[str, str]] = {
    "rollout_action_clip": ("rollout_action_clip_high_share", "rollout_action_clip_low_share"),
    "rollout_mu_beyond": ("rollout_mu_beyond_high_share", "rollout_mu_beyond_low_share"),
}
#: ``diagnostics.npz`` (``diagnostics.DiagnosticsCallback``): its per-actuator saturated shares per training rollout,
#: written for every model and both algorithms (PPO: per rollout buffer, the Gaussian sample before the clip; SAC:
#: per ``train_freq`` block, the tanh-squashed sample), so a run whose probe is absent (SAC) or built no bank still
#: has them.  Only these keys and ``timesteps`` are read.
DIAGNOSTICS_FILENAME = "diagnostics.npz"
DIAGNOSTICS_SHARES: dict[str, tuple[str, str]] = {
    "training_saturated": ("action_saturated_high_share", "action_saturated_low_share"),
}
#: Every drawn per-actuator, per-rollout share: the probe's and the diagnostics file's.
_SHARE_KEYS: dict[str, tuple[str, str]] = {**ROLLOUT_SHARES, **DIAGNOSTICS_SHARES}
#: An actuator's share at one bound is drawn by name once it reaches this at any rollout; the rest are summarised.
ROLLOUT_SHARE_LEVEL = 0.01
#: At most this many (actuator, bound) series are named per panel, the highest peak first.
ROLLOUT_NAMED_SERIES = 6

#: Floor contact is available independently of the pad and centre-of-pressure columns.
FLOOR_SUFFIXES: tuple[str, ...] = ("floor_load_share", "floor_duty")
#: Per-foot columns of ``eval_episodes.csv`` (``<foot>_<suffix>``) reduced per evaluation.
FOOT_SUFFIXES: tuple[str, ...] = (
    *FLOOR_SUFFIXES,
    "foot_cop_fore_aft",
    "sole_cop_fore_aft",
    "digit_share",
    "toe_margin_nm",
    "sole_tilt_deg",
    "sole_corner_lift_m",
    "shear_over_normal",
    "cone_use_mean",
    "cone_use_max",
)
#: The rails' per-episode numbers: each episode's maximum over the feet (the gate's own statistics).
RAIL_COLUMNS: tuple[str, ...] = (
    "max_sole_cop_fore_aft",
    "max_foot_cop_fore_aft",
    "max_sole_tilt_deg",
    "max_sole_corner_lift_m",
)
#: Whole-body columns reduced per evaluation.
BODY_COLUMNS: tuple[str, ...] = (
    *RAIL_COLUMNS,
    "floor_load_imbalance",
    "com_fore_aft_mean_m",
    "root_pitch_mean_deg",
    "xcom_toe_margin_min_m",
    "xcom_heel_margin_min_m",
    "actuator_force_frac_max",
)
#: The saturating-actuator columns reduced per evaluation like the body columns (the fraction is the screen's
#: ``max_actuator_saturation_fraction``; ``actuators_saturated`` counts the actuators with any saturated step).
SATURATION_COLUMNS: tuple[str, ...] = (ACTUATOR_FRACTION_COLUMN, SATURATED_ACTUATOR_COLUMNS[4])
#: The sagittal joints whose left-minus-right achieved offset ``eval_episodes.csv`` records.
LR_JOINTS: tuple[str, ...] = ("hip_pitch", "knee", "ankle")
_LR_COLUMN = re.compile(
    r"^leg_q_(?P<left>[A-Za-z0-9]+)_minus_(?P<right>[A-Za-z0-9]+)_(?P<joint>hip_pitch|knee|ankle)_deg$"
)
_FOOT_COLUMN = re.compile(r"^(?P<foot>[A-Za-z0-9]+)_(?:(?:foot|sole)_cop_fore_aft|floor_load_share|floor_duty)$")
#: The head posture columns reduced per evaluation (``gait.posture_telemetry``: ledger-only, written last).
POSTURE_COLUMNS: tuple[str, ...] = HEAD_POSTURE_COLUMNS
#: A foot's hip roll columns: ``<foot>_<field>`` for each of these.
HIP_ROLL_SUFFIXES: tuple[str, ...] = HIP_ROLL_FIELDS
_HIP_ROLL_COLUMN = re.compile(r"^(?P<foot>[A-Za-z0-9]+)_hip_roll_mean_deg$")
#: Why a head posture or hip roll column reads nan on every episode (:func:`unmeasured_posture_columns`).
POSTURE_UNMEASURED_REASON = "no finite posture sample, see body_layout.missing_reasons where recorded"
#: The asymmetry page's joints: the ledger's left-minus-right offsets, then the hip roll's, derived per episode
#: from its two legs' window means (:func:`hip_roll_pairs`).
LR_PAGE_JOINTS: tuple[str, ...] = (*LR_JOINTS, "hip_roll")
#: The declared bars recorded and drawn, from ``stage_config.json``'s ``curriculum``.
BAR_KEYS: tuple[str, ...] = (
    "max_sole_cop_fore_aft",
    "max_foot_cop_fore_aft",
    "max_sole_tilt_deg",
    "max_sole_corner_lift_m",
    "max_actuator_saturation_fraction",
    "min_clean_hold_lcb",
)
#: The fore-aft CoP band's reward settings (``reward_weights``), recorded when present.
BAND_PREFIX = "stance_cop_band_"
#: The band edges counted against: ``(count key, foot column suffix, lower key, upper key)``.
BAND_COUNTS: tuple[tuple[str, str, str, str], ...] = (
    ("foot_cop_outside_band", "foot_cop_fore_aft", "lower", "upper"),
    ("sole_cop_outside_pad_band", "sole_cop_fore_aft", "pad_lower", "pad_upper"),
)
#: Checkpoint counts in display order, shared by the JSON rows and HTML table.
COUNT_HEADERS = {
    "episodes": "episodes",
    "full_horizon": "full horizon",
    "screen_episodes": "screened",
    "clean": "clean",
    "falls": "falls",
    "saturation_episodes": "measured for saturation",
    "saturated": "sat. flags",
    "max_sole_cop_fore_aft_over_bar_n": "pad bar n",
    "max_sole_cop_fore_aft_over_bar": "over pad bar",
    "foot_cop_outside_band_n": "band n",
    "foot_cop_outside_band": "outside band",
    "sole_cop_outside_pad_band_n": "pad band n",
    "sole_cop_outside_pad_band": "outside pad band",
    "max_sole_tilt_deg_over_bar_n": "tilt bar n",
    "max_sole_tilt_deg_over_bar": "over tilt bar",
    "max_sole_corner_lift_m_over_bar_n": "lift bar n",
    "max_sole_corner_lift_m_over_bar": "over lift bar",
}
#: Actuators drawn on the std pages' first panel: each name stem containing one of these.
KEY_ACTUATORS: tuple[str, ...] = ("hip_pitch", "hip_roll", "knee", "ankle", "tail_3")
#: What the ledgers do not hold, said on every page set.
NOT_RECORDED: tuple[str, ...] = (
    "Hip roll and head posture: recorded per episode (<foot>_hip_roll_mean_deg, <foot>_hip_roll_max_abs_deg, "
    "head_tip_height_mean_m, head_tip_height_min_m, neck_pitch_mean_deg, head_pitch_mean_deg) only in ledgers "
    "written since those columns were added; an older run's are absent series. The left-minus-right hip roll is "
    "each episode's left leg's mean minus its right leg's, both + abduction. A model without a head-tip site or a "
    "neck or head pitch hinge reads nan there. No gate reads them.",
    "The evaluation episodes are the deterministic policy's, at yaw 0 on the evaluation env's own resets. The "
    "judge's perturbation panels (its joint-noise falls, K3) and its verdicts are not in these files: the outcomes "
    "page draws K3's inputs only from the judge files a caller names (--judged; the stance3, stance4, stance5 and "
    "stance5 replication judges' files, whose K3 is the same), as a readout of the stance5 replication judge's K3 "
    "criterion, never a verdict. The training falls are the stochastic training policy's.",
    "The saturating actuator and the saturation fraction itself are recorded per episode (saturated_actuator, "
    "saturated_actuator_fraction) only in ledgers written since those columns were added; an older run's are absent "
    "series, and its screen_v2_reasons lists max_actuator_saturation_fraction without naming the actuator. An episode "
    "names one actuator, the lowest index on a tie (saturated_actuator_ties counts the others); the other actuators "
    "that saturated are counted (actuators_saturated), not named.",
    "The CoP band is paid per window step on each loaded foot's CoP; these files keep each episode's window mean per "
    "foot only, so the outside-band count reads that mean against the band's edges.",
    "The commanded leg offsets (leg_dc_*) and the per-foot heel moment margin (<foot>_heel_margin_nm) are kept in "
    "gate_progress.npz only, not in eval_episodes.csv.",
    "Per-actuator std is read at saved checkpoints only; between them nothing is recorded here "
    "(policy_probe.npz holds it per update where the run kept that file; the exploration page reads it there).",
    "The body columns (commands, tail and body posture, energy, drift and slip, joint stops, the centre of mass and "
    "momentum, base wrenches, head rate) are recorded per episode only in ledgers written since they were added; an "
    "older run's are absent series, and a model without a part (no tail, no neck) reads nan there. K3 is read from "
    "the judge's files only (--judged): the k3_panel.json a run wrote before the in-run K3 panel was retired "
    "(2026-11-26) is not read. The normalization page reads only saved VecNormalize pickles.",
    "The per-rollout clip shares are the training rollouts' (sampled actions, and the policy's means at the same "
    "observations), from policy_probe.npz only where the run kept it and wrote its rollout_* arrays; an older run's "
    "are absent series. The JSON keeps each actuator's peak and last values; the per-rollout series are in the file.",
)


#: The stance5 replication judge's K3 criterion, as its criteria fix it before training (section "CRITERIA, PER
#: RUN", unchanged from stance3 and stance4), drawn as a readout of the judge's files, never as a verdict (the
#: replication's scorer, ``score_stance5r.py``, applies it).
K3_CRITERIA_FILE = "docs/investigations/stance_2026_10/stance5/replication/criteria.txt"
K3_CRITERION = (
    "K3, robustness at 6,291,456 and at final: joint-space noise falls at most 2 of 20, and own-sigma falls at most "
    "1 of 20"
)
#: K3's bars: the joint-space noise falls (``noise_matched_control_joint``) and the own-sigma falls
#: (``noise_matched_own``) allowed of :data:`K3_EPISODES` (spawns 3042-3061; a fall is an episode shorter than the
#: 1000-step horizon), and the checkpoints K3 reads (6,291,456 and the final).
K3_JOINT_MAX_FALLS = 2
K3_OWN_MAX_FALLS = 1
K3_EPISODES = 20
K3_HORIZON = 1000
K3_SLOT_STEPS = 6_291_456
#: The spawns K3's noise panels run on, as a judge records a panel's ``seeds`` range (the scorers' NOISE_SEEDS).
K3_SPAWNS: tuple[int, int] = (3042, 3061)
#: The judges whose files the readout reads, by the files' ``schema``: each round's criteria fix the same K3
#: (``docs/investigations/stance_2026_10/stance3/criteria.txt``, ``stance4/criteria.txt``, ``stance5/criteria.txt``
#: and :data:`K3_CRITERIA_FILE`).  A file of any other schema is skipped with the reason: its K3 need not be this one.
K3_JUDGE_SCHEMAS: dict[str, str] = {
    "stance3-judge/v1": "the stance3 judge",
    "stance4-judge/v1": "the stance4 judge",
    "stance5-judge/v1": "the stance5 judge",
    "stance5r-judge/v1": "the stance5 replication judge",
}
#: The judge files read: one per judged checkpoint, ``judge_<steps>.json`` or ``judge_final.json``.
_JUDGE_FILE = re.compile(r"^judge_(?P<slot>\d+|final)\.json$")

#: The stance3 line-2 exploration reference drawn beside the leg actuators' std (log_std >= ln 0.08 on hip pitch,
#: knee and ankle in the stance3 design): a reference line, not applied by any stage.
EXPLORATION_REFERENCE_STD = 0.08
#: Name prefixes identify mirror partners for styling only. BodyLayout supplies the leg group.
_SIDE = re.compile(r"^(?P<side>right|left|fr|fl|rr|rl|r|l)_(?P<rest>.+)$")
_PARTNER_SIDE = {"r": "l", "l": "r", "right": "left", "left": "right", "fr": "fl", "fl": "fr", "rr": "rl", "rl": "rr"}
_RIGHT_SIDES = ("r", "right", "fr", "rr")
#: The body columns of ``eval_episodes.csv`` (``gait.body_telemetry``) reduced per evaluation: every numeric one.
_BODY_GROUPS = (*_body.ENERGY_GROUPS, _body.OTHER_GROUP)
_BODY_COLUMN = re.compile(
    "|".join(
        [
            rf".+{re.escape(_body.COMMAND_SUFFIX)}",
            rf".+{re.escape(_body.SATURATED_SHARE_SUFFIX)}",
            "actuators_at_rail",
            "actuators_parked",
            r"tail_\d+_(?:pitch|yaw)_mean_deg",
            *(
                re.escape(column)
                for column in (
                    *_body.TAIL_CHORD_COLUMNS,
                    *_body.ROOT_HEIGHT_COLUMNS,
                    *_body.ROOT_PITCH_COLUMNS,
                    *_body.ROOT_ROLL_COLUMNS,
                    _body.ACTION_DELTA_COLUMN,
                    *_body.DRIFT_COLUMNS,
                    *_body.MARGIN_COLUMNS,
                    *_body.ANGULAR_MOMENTUM_COLUMNS,
                    *(f"{base}_{name}" for base in _body.WRENCH_BASES for name in _body.WRENCH_FIELDS),
                    *_body.HEAD_RATE_COLUMNS,
                )
            ),
            rf"(?:{'|'.join(_BODY_GROUPS)})_(?:{'|'.join(_body.ENERGY_FIELDS)})",
            rf"[A-Za-z0-9]+_{_body.LEG_WORK_FIELD}",
            rf"[A-Za-z0-9]+_(?:{'|'.join(_body.SLIP_FIELDS)})",
            rf".+_(?:{'|'.join(_body.STOP_FIELDS)})",
        ]
    )
)
#: The text columns naming each episode's at-rail and parked actuators, and the per-evaluation tallies made of them.
NAMED_CLASS_COLUMNS: dict[str, str] = {"rail_named": "rail_actuators", "parked_named": "parked_actuators"}
#: Why a body column reads nan on every episode.
BODY_UNMEASURED_REASON = "no finite body sample, see body_layout.missing_reasons where recorded"


#: The gait ledger (:func:`gait_ledger`): its page, and how many of the run's last evaluations its lines pool.
GAIT_LEDGER_PAGE = "20_gait_ledger"
GAIT_LEDGER_EVALUATIONS = 6
#: The ledger's signed whole-body columns (``gait.body_telemetry``), each with its unit and what + means.
GAIT_YAW_COLUMN = "window_yaw_change_signed_deg"
GAIT_LATERAL_COLUMN = "window_displacement_lateral_m"
GAIT_ROLL_COLUMN = "root_roll_mean_deg"
GAIT_SIGNED_COLUMNS: dict[str, tuple[str, str]] = {
    GAIT_YAW_COLUMN: ("deg", "+ = a left turn"),
    GAIT_LATERAL_COLUMN: ("m", "+ = left of the heading at the window's start"),
    GAIT_ROLL_COLUMN: ("deg", "+ = right side down"),
}
GAIT_HEAD_RATE_COLUMN = "head_angular_rate_rms_dps"
#: The per-leg columns read as a right-over-left ratio per episode: ``<foot>_<field>``.
GAIT_RATIO_FIELDS: tuple[str, ...] = (_body.LEG_WORK_FIELD, "slip_m")
#: What the window's signed yaw holds besides a veer, said wherever its value is printed.
GAIT_YAW_CAVEAT = "measured from the settle step to the episode end: magnitude includes target steering"
#: The report-only flags the ledger can evaluate, with the gait report's bars: VEER's same-sign share, ASYMMETRY's
#: leg power max/min (read as leg work over the same window), LEAN's |roll| in degrees and ON STOP's share.  Each bar
#: is a choice, set on three pilot seeds and three mirror-symmetric hand-built walks, never validated.
GAIT_LEDGER_BARS: dict[str, float] = {"VEER": 0.8, "ASYMMETRY": 1.3, "LEAN": 2.0, "ON STOP": 0.05}
#: The stage names the bars were set on (walking); another stage's ledger gets the numbers without flags.
GAIT_LEDGER_STAGES: tuple[str, ...] = ("locomote",)
#: Under this share of full-horizon episodes, every aggregate line says "survivors only".
GAIT_SURVIVOR_SHARE = 0.8
GAIT_LEDGER_NOTE = (
    "report only: no gate, checkpoint choice or training input reads this; flag bars are choices set on three "
    "seeds and three hand-built walks, not validated"
)
#: What a ledger cannot show (a rolled panel measures it).
GAIT_LEDGER_NOT_SHOWN = (
    "the target split, weave, landing peaks, step length and time, foot lift, scuffing, joint phase, per-stride "
    "ranges, servo authority and neck or head stops"
)


# ---------------------------------------------------------------------------------------------- gait ledger

#: Why a gait ledger column is not read.
_GAIT_MISSING = f"not in {EVAL_EPISODES_FILENAME}: a ledger written before the column, or a model that records none"
#: An episode whose saturated_actuator cell is empty because no actuator reached the bar (fraction 0).
GAIT_NONE_SATURATED = f"(none at |action| >= {SATURATION_ABS:g})"
_SIDE_NAMES = {
    "r": "right",
    "l": "left",
    "fr": "front right",
    "fl": "front left",
    "rr": "rear right",
    "rl": "rear left",
}
