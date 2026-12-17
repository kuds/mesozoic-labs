"""A stage's training history read back from its ledgers, drawn as pages of graphs (report only).

The episode ledgers (``eval_episodes.csv`` and ``train_episodes.csv``) and
``progress.json`` live in ``training/``, the stage and plant records in
``config/``, and the saved policies in ``checkpoints/``. StageLayout also
reads older flat stages. ``docs/TRAINING_ARTIFACT_PRESENTATION.md`` defines
the columns. This module reduces them per evaluation and draws them against
the training step, for one run or overlaid for several:

- the outcome counts: episodes, falls, clean episodes (``screen_v2_clean``),
  saturation-flagged episodes (``screen_v2_reasons`` naming
  ``max_actuator_saturation_fraction``) and the mean return;
- the saturation-flagged episodes by the actuator each names
  (``saturated_actuator``) and its sign (``saturated_actuator_positive_share``),
  and the saturation fraction itself (``saturated_actuator_fraction``);
- the rails' own per-episode numbers (``max_sole_cop_fore_aft``,
  ``max_foot_cop_fore_aft``, ``max_sole_tilt_deg``,
  ``max_sole_corner_lift_m``) and, per rail the stage declares a bar for, the
  count and fraction of full-horizon episodes over it
  (``<rail>_over_bar``, ``<rail>_over_bar_fraction``);
- each foot's floor load share and duty, and the absolute difference
  between the left and right sides' total shares;
- per foot, the signed whole-foot and pad (sole) centres of pressure
  fore-aft, the digit share, the toe moment margin, the shear and the
  friction-cone use, and the count of full-horizon episodes with either
  foot's window-mean CoP outside the reward band's edges;
- the whole-body balance (``com_fore_aft_mean_m``, ``root_pitch_mean_deg``,
  the XcoM's toe and heel margin minima) and ``actuator_force_frac_max``;
- each leg pair's achieved left-minus-right hip pitch, knee and ankle offsets
  (``leg_q_<left>_minus_<right>_<joint>_deg``) and the hip roll's, each
  episode's left leg's ``<left>_hip_roll_mean_deg`` minus its right's
  (both + abduction, so a mirror-symmetric posture reads 0);
- the head posture (``head_tip_height_mean_m``, ``head_tip_height_min_m``,
  ``neck_pitch_mean_deg``, ``head_pitch_mean_deg``) and, per foot, the hip
  roll (``<foot>_hip_roll_mean_deg``, ``<foot>_hip_roll_max_abs_deg``):
  report-only columns no gate reads (``gait.posture_telemetry``);
- the training falls per window of ``train_episodes.csv``;
- the per-actuator policy standard deviation ``exp(log_std)`` at the
  saved checkpoint zips;
- per training rollout, from ``policy_probe.npz``'s ``rollout_*`` arrays,
  each actuator's share of sampled actions clipped at a bound and of the
  policy's mean actions beyond one: the training-side twin of the
  deterministic evaluation's saturation;
- the body columns (``gait.body_telemetry``, report only): each actuator's
  window-mean command and the actuators at rail and parked
  (``13_commands``), the tail's chord and hinges and the pelvis's height,
  pitch and roll (``14_tail_body``), the mechanical work, peak power, torque
  and command jitter per actuator group (``15_energy``), the drift, path,
  yaw and slip (``16_drift_slip``), and the MjData-derived joint stops, base
  wrenches, balance margins, angular momentum and head rate
  (``19_body_dynamics``);
- the leg actuators' exploration std (``policy_probe.npz`` per update, else
  the checkpoint zips) beside K3's noise falls from the judge files named
  (``17_exploration_k3``);
- the observation normalization's drift per checkpoint, from the
  saved VecNormalize pickles and the probe's per-update statistics
  (``18_obs_normalization``);
- the gait ledger (``20_gait_ledger`` and the JSON's ``gait_ledger`` block,
  :func:`gait_ledger`): over the last :data:`GAIT_LEDGER_EVALUATIONS`
  evaluations and per evaluation, ``window_yaw_change_signed_deg`` (+ left;
  its same-sign share first, since its magnitude includes target steering),
  ``window_displacement_lateral_m``, the left-minus-right offsets, the
  right-over-left ``<foot>_leg_work_abs_j`` and ``<foot>_slip_m`` ratios,
  ``root_roll_mean_deg``, ``saturated_actuator`` and
  ``saturated_actuator_fraction``, each ``<joint>_stop_share`` and
  ``head_angular_rate_rms_dps``, with report-only flags whose bars are
  choices (on a locomote stage only).

The graphs reduce per-episode values over the evaluation's full-horizon episodes,
the set ``gate_progress.npz`` averages over. Outcome counts and the optional
robot drive, joint, part, power and temperature histories (HTML and JSON) include early
terminations. A missing file or column is an absent series, listed in the JSON
summary (``mesozoic.training-history/v1``), never an error.

An evaluation is *flagged* when at least :data:`SATURATION_FLAG_EPISODES` of
its episodes list ``max_actuator_saturation_fraction`` among their failed
screen bars, and :data:`SATURATION_ALARM_IN_A_ROW` flagged evaluations in a
row are an *alarm* (the stance4 and stance5 scorers' report-only rule, set on
evaluations of :data:`SATURATION_RULE_EPISODES` episodes).  Where the ledger
records ``saturated_actuator``, each flagged episode names its actuator, and an
alarm is labelled with the actuator its flagged episodes name most (counted
over its signs, with the sign most of them carry).

Counts are never smoothed, nor are the per-rollout shares.  A comparison
draws the counts as one strip per run (a cell per evaluation, coloured by the
count) and smooths only the continuous evaluation series, with each
evaluation's value drawn faintly behind.

Report only: it reads the stage directories and writes only the files its
caller names (``scripts/plot_training_history.py`` refuses an output inside a
run directory).  Nothing reads its output back.  From a checkpoint zip it reads
only the ``log_std`` tensor of ``policy.pth`` (``torch.load(...,
weights_only=True)``) and, for a named checkpoint, ``num_timesteps`` from the
JSON ``data`` member (:func:`~environments.shared.task_fingerprint.read_checkpoint_attribute`).
The only pickles it opens are the saved VecNormalize pickles,
through :class:`_StubUnpickler`, which resolves numpy's array helpers to
records of their arguments and the classes such a pickle names to inert
stand-ins, and refuses every other global: no numpy, SB3 or gymnasium code
runs while one loads, and the statistics it reads are decoded from their raw
bytes as plain numbers (:func:`_decoded`).  Figures are drawn on matplotlib
``Figure`` objects without pyplot, so no figure registry or interactive
backend is touched.
"""

from __future__ import annotations

import base64
import csv
import heapq
import html
import io
import logging
import math
import pickle
import re
import textwrap
import time
import zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

from ..file_io import atomic_write_json, atomic_write_text, read_json_object
from ..gait import body_telemetry as _body
from ..gait.constants import SATURATION_ABS
from ..gait.posture_telemetry import HEAD_POSTURE_COLUMNS, HIP_ROLL_FIELDS
from ..gait.stance_metrics import SATURATED_ACTUATOR_COLUMNS
from ..model_id import ModelId
from ..run_layout import RunLayout, StageLayout, stage_file

logger = logging.getLogger(__name__)

#: The JSON summary's schema string.
SCHEMA = "mesozoic.training-history/v1"
EVAL_EPISODES_FILENAME = "eval_episodes.csv"
TRAIN_EPISODES_FILENAME = "train_episodes.csv"
PROGRESS_FILENAME = "progress.json"
STAGE_CONFIG_FILENAME = "stage_config.json"
PLANT_IDENTITY_FILENAME = "plant_identity.json"
#: The policy probe's file (``policy_probe.py``); only its per-rollout ``rollout_*`` arrays are read.
POLICY_PROBE_FILENAME = "policy_probe.npz"
#: The files a report writes into its output directory.
HTML_FILENAME = "training_history.html"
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
POSTURE_UNMEASURED_REASON = "a model without that site or hinge reads nan there: gait.posture_telemetry"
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

# The categorical palette (fixed order, never cycled), chart ink and status red.
_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_MUTED = "#898781"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"
_SURFACE = "#fcfcfb"
_CRITICAL = "#d03b3b"
_HANDOFF = "#008300"
#: The palette less the handoff green, for lines drawn beside the handoff mark.
_OTHER_SERIES = tuple(colour for colour in _SERIES if colour != _HANDOFF)
_ZERO_CELL = "#ecebe6"
_GROUP_STYLES = ("-", "--", ":", "-.")
#: Sequential ramps for the count strips: blue (the clean count) and orange (every problem count), light to dark.
_RAMPS = {
    "blue": ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    "orange": ("#fde4d6", "#f9c3a6", "#f4a079", "#eb6834", "#c94f1d", "#9e3c14", "#70290c"),
}
#: The std page's colour per key actuator (blue, orange, aqua, yellow, violet).
_KEY_COLOURS = dict(zip(KEY_ACTUATORS, (_SERIES[0], _SERIES[1], _SERIES[2], _SERIES[3], _SERIES[6])))
#: At most this many runs on one comparison page (one categorical hue each).
MAX_RUNS = len(_SERIES)
#: The PNG resolution: 96 dpi draws a point size as a browser does (10.5 pt = 14 px), and the HTML shows each page
#: at its native width, never upscaled; it keeps a dozen reports of ten pages under about 30 MB.
DEFAULT_DPI = 96
#: A training-fall strip's colour scale tops out here (a window at or above it is the darkest cell).
TRAINING_FALL_CAP = 0.10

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
#: An actuator is a leg's when its name starts with a side (``r_``, ``l_``, ``right_``, ``left_``, ``fr_``, ``fl_``,
#: ``rr_``, ``rl_``) and it drives no arm, claw or shoulder; a side's partner is the mirror one.
_SIDE = re.compile(r"^(?P<side>right|left|fr|fl|rr|rl|r|l)_(?P<rest>.+)$")
_PARTNER_SIDE = {"r": "l", "l": "r", "right": "left", "left": "right", "fr": "fl", "fl": "fr", "rr": "rl", "rl": "rr"}
_RIGHT_SIDES = ("r", "right", "fr", "rr")
_NOT_LEG = re.compile(r"(?:shoulder|claw|arm|elbow|wrist)")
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
BODY_UNMEASURED_REASON = "a model without that part reads nan there: gait.body_telemetry, BodyLayout.reasons"
#: The VecNormalize pickles read for the normalization page (``<prefix>_vecnormalize_<steps>_steps.pkl`` and
#: ``<prefix>_final_vecnorm.pkl``, the pairs the judges load) and the probe's per-update statistics beside them.
_PERIODIC_VECNORM = re.compile(r"^(?P<prefix>.+)_vecnormalize_(?P<steps>\d+)_steps\.pkl$")
_FINAL_VECNORM = re.compile(r"^(?P<prefix>.+)_final_vecnorm\.pkl$")
#: An observation dimension whose variance is below this is flagged on the normalization page (a near-constant input
#: whose normalized value the epsilon dominates).
FLAT_VARIANCE = 1e-6
#: The probe's bank row whose normalized value the normalization page follows (the settled statue, the first seed).
NORMALIZATION_BANK_ROW = "statue_settled"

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


def _number(text: Any) -> float:
    """A finite float from a CSV cell or JSON value, else NaN."""
    if isinstance(text, bool):
        return math.nan
    try:
        value = float(text)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]] | None:
    """``(header, rows)`` of a CSV file, or ``None`` when it is absent or unreadable."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = [row for row in reader]
            return list(reader.fieldnames or []), rows
    except (OSError, UnicodeDecodeError, csv.Error):
        return None


def reason_keys(reasons: str | None) -> set[str]:
    """The bar names a ``screen_v2_reasons`` cell lists (``;``-joined, each optionally ``name: detail``)."""
    return {part.split(":", 1)[0].strip() for part in (reasons or "").split(";") if part.strip()}


def _stats(values: Sequence[float]) -> dict[str, float]:
    """Mean, standard deviation (ddof 0), minimum, maximum and count of the finite *values*."""
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if not array.size:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan, "n": 0.0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "n": float(array.size),
    }


def _ordered_feet(header: Sequence[str], pattern: re.Pattern[str]) -> list[str]:
    """Use the same right-left and front-rear order even if a ledger reorders the columns."""
    feet = {match["foot"] for column in header if (match := pattern.match(column))} - {"max", "min"}
    return [foot for foot in _SIDE_NAMES if foot in feet] + sorted(feet.difference(_SIDE_NAMES))


def foot_labels(header: Sequence[str]) -> list[str]:
    """Feet with a centre of pressure or floor readings."""
    return _ordered_feet(header, _FOOT_COLUMN)


def hip_roll_labels(header: Sequence[str]) -> list[str]:
    """The foot labels the header records a hip roll for (``<foot>_hip_roll_mean_deg``)."""
    return _ordered_feet(header, _HIP_ROLL_COLUMN)


def hip_roll_pairs(labels: Sequence[str]) -> list[tuple[str, str]]:
    """``(left, right)`` foot pairs among *labels*: labels that differ only in a last ``l`` / ``r`` (``l``/``r``,
    ``fl``/``fr``, ``rl``/``rr``), in the left labels' order, as ``eval_diagnostics.sagittal_leg_dc_pairs`` pairs
    the feet."""
    return [(left, left[:-1] + "r") for left in labels if left.endswith("l") and left[:-1] + "r" in labels]


def hip_roll_lr_column(left: str, right: str) -> str:
    """The derived per-episode column of a pair's left-minus-right hip roll (never a ledger column)."""
    return f"hip_roll_{left}_minus_{right}_deg"


def _lr_prefix(left: str, right: str) -> str:
    """Preserve a biped's bare joint keys. Each other pair names both sides even in a partial ledger."""
    return "" if (left, right) == ("l", "r") else f"{left}_minus_{right}_"


def _lr_prefixes(keys: Iterable[str]) -> list[str]:
    """Distinct pair prefixes in display order, with one set of empty panels for a ledger without offsets."""
    return sorted({key.removesuffix(joint) for key in keys for joint in LR_PAGE_JOINTS if key.endswith(joint)}) or [""]


def _lr_label(prefix: str) -> str:
    return {"fl_minus_fr_": "Front ", "rl_minus_rr_": "Rear "}.get(prefix, prefix.replace("_", " "))


def lr_columns(header: Sequence[str]) -> dict[str, str]:
    """All left-minus-right offsets in pair and joint order, including each pair's derived hip roll."""
    found: dict[str, str] = {}
    for column in header:
        match = _LR_COLUMN.match(column)
        if match is not None:
            prefix = _lr_prefix(match["left"], match["right"])
            found[prefix + match["joint"]] = column
    for left, right in hip_roll_pairs(hip_roll_labels(header)):
        found[_lr_prefix(left, right) + "hip_roll"] = hip_roll_lr_column(left, right)
    return {
        prefix + joint: found[prefix + joint]
        for prefix in _lr_prefixes(found)
        for joint in LR_PAGE_JOINTS
        if prefix + joint in found
    }


def reduced_columns(header: Sequence[str]) -> list[str]:
    """The per-episode columns of the header that are reduced per evaluation, in a fixed order.

    The derived left-minus-right hip roll columns (:func:`hip_roll_lr_column`) are not header columns; they are
    reduced beside these (:func:`reduce_evaluations`).
    """
    present = set(header)
    columns = [f"{foot}_{suffix}" for foot in foot_labels(header) for suffix in FOOT_SUFFIXES]
    columns += list(BODY_COLUMNS) + list(SATURATION_COLUMNS)
    columns += [column for column in lr_columns(header).values() if _LR_COLUMN.match(column)]
    columns += list(POSTURE_COLUMNS)
    columns += [f"{foot}_{suffix}" for foot in hip_roll_labels(header) for suffix in HIP_ROLL_SUFFIXES]
    columns += [column for column in body_columns(header) if column not in columns]
    return [column for column in columns if column in present]


def body_columns(header: Sequence[str]) -> list[str]:
    """The numeric body columns of *header* (``gait.body_telemetry``: commands, tail and body posture, energy, drift
    and slip, joint stops, the centre of mass and momentum, base wrenches, head rate), in header order."""
    return [column for column in header if _BODY_COLUMN.fullmatch(column) and column != "root_pitch_mean_deg"]


def named_classes(cell: str | None) -> list[str]:
    """The actuators a ``rail_actuators`` / ``parked_actuators`` cell names, as ``name sign`` labels
    (``"tail_3_pitch_act+;r_ankle_act-"`` -> ``["tail_3_pitch_act +", "r_ankle_act -"]``)."""
    labels = []
    for part in (cell or "").split(";"):
        part = part.strip()
        if part:
            labels.append(f"{part[:-1]} {part[-1]}" if part[-1] in "+-" else part)
    return labels


def unmeasured_body_columns(header: Sequence[str], rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The body columns of *header* that read nan (or empty) on every one of *rows*: what the model lacks
    (``BodyLayout.reasons``), drawn as absent with that reason.  Empty when there are no rows."""
    if not rows:
        return []
    return [
        column for column in body_columns(header) if not any(math.isfinite(_number(row.get(column))) for row in rows)
    ]


def unmeasured_posture_columns(header: Sequence[str], rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The head posture and hip roll columns of *header* that read nan (or empty) on every one of *rows*.

    A model without the head-tip site, a neck or head pitch hinge or a hip roll hinge writes nan in that column on
    every episode (``gait.posture_telemetry``), so the report draws it as absent with that reason, not as an empty
    line.  Empty when there are no rows.
    """
    if not rows:
        return []
    columns = list(POSTURE_COLUMNS) + [
        f"{foot}_{suffix}" for foot in hip_roll_labels(header) for suffix in HIP_ROLL_SUFFIXES
    ]
    present = set(header)
    return [
        column
        for column in columns
        if column in present and not any(math.isfinite(_number(row.get(column))) for row in rows)
    ]


def expected_columns(feet: Sequence[str]) -> list[str]:
    """The columns this report reads from ``eval_episodes.csv`` (per foot for *feet*)."""
    columns = ["timesteps", "return", "full_horizon", "cause", "screen_v2_clean", "screen_v2_reasons"]
    columns += [f"{foot}_{suffix}" for foot in feet for suffix in FOOT_SUFFIXES]
    columns += list(BODY_COLUMNS) + [ACTUATOR_COLUMN, ACTUATOR_FRACTION_COLUMN, ACTUATOR_SHARE_COLUMN]
    columns += list(POSTURE_COLUMNS) + [f"{foot}_{suffix}" for foot in feet for suffix in HIP_ROLL_SUFFIXES]
    return columns


def saturation_sign(share: float) -> str:
    """``+`` when every saturated window step of the named actuator was commanded positive, ``-`` when none was, else
    ``+/-`` (both; also an unreadable share)."""
    return "+" if share == 1.0 else "-" if share == 0.0 else "+/-"


def named_actuator(row: Mapping[str, str], prefix: str = "") -> str:
    """The actuator a saturation-flagged row names, with its sign (``tail_3_pitch_act +``), or why it names none.

    :data:`NOT_RECORDED_ACTUATOR` when the row's fraction cell is empty (the
    row predates the column), :data:`UNMEASURED_ACTUATOR` when it names no
    actuator (an unmeasured window reads NaN, which fails the bar).  *prefix*
    ``settled_`` reads the report-window columns (:data:`SETTLED_PREFIX`).
    """
    if not (row.get(f"{prefix}{ACTUATOR_FRACTION_COLUMN}") or "").strip():
        return NOT_RECORDED_ACTUATOR
    name = (row.get(f"{prefix}{ACTUATOR_COLUMN}") or "").strip()
    if not name:
        return UNMEASURED_ACTUATOR
    return f"{name} {saturation_sign(_number(row.get(f'{prefix}{ACTUATOR_SHARE_COLUMN}')))}"


def tally(counts: Iterable[Mapping[str, int] | None]) -> dict[str, int]:
    """The per-label sums of *counts*, most first (then by label); ``None`` entries are skipped."""
    total: dict[str, int] = {}
    for entry in counts:
        for label, count in (entry or {}).items():
            total[label] = total.get(label, 0) + int(count)
    return dict(sorted(total.items(), key=lambda item: (-item[1], item[0])))


def _label_parts(label: str) -> tuple[str, str]:
    """A :func:`named_actuator` label's actuator and sign (``("tail_3_pitch_act", "+")``); no sign when it names none."""
    if label in (UNMEASURED_ACTUATOR, NOT_RECORDED_ACTUATOR):
        return label, ""
    name, _, sign = label.rpartition(" ")
    return name, sign


def most_named(counts: Mapping[str, int] | None) -> str | None:
    """The actuator most of *counts*' episodes name, with the sign most of those carry, or ``None`` when there is none.

    Counted by actuator over its signs, so an actuator whose episodes split
    between ``+`` and ``+/-`` is not outnumbered by a rival of one sign.  A tie
    goes to a named actuator before :data:`UNMEASURED_ACTUATOR` and
    :data:`NOT_RECORDED_ACTUATOR`, then to the first by name; the sign is the
    class most of its episodes carry, ``+/-`` on a tie.
    """
    by_name: dict[str, dict[str, int]] = {}
    for label, count in (counts or {}).items():
        if int(count) > 0:
            name, sign = _label_parts(label)
            by_name.setdefault(name, {})[sign] = by_name.get(name, {}).get(sign, 0) + int(count)
    if not by_name:
        return None
    unnamed = (UNMEASURED_ACTUATOR, NOT_RECORDED_ACTUATOR)
    name = min(by_name, key=lambda key: (-sum(by_name[key].values()), key in unnamed, key))
    if name in unnamed:
        return name
    signs = by_name[name]
    leaders = [sign for sign, count in signs.items() if count == max(signs.values())]
    return f"{name} {leaders[0] if len(leaders) == 1 else '+/-'}"


def _full_horizon_rows(
    header: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> tuple[list[int], list[list[Mapping[str, str]]], list[list[Mapping[str, str]]], list[float], bool]:
    """Per evaluation step: its rows, its full-horizon rows and its fall count; and whether falls are known.

    An episode's full horizon comes from ``full_horizon``, else from ``cause``
    (``truncated``); with neither, every row is kept as the reduced set and the
    fall count is NaN.
    """
    present = set(header)
    by_step: dict[int, list[Mapping[str, str]]] = {}
    for row in rows:
        step = _number(row.get("timesteps"))
        if math.isfinite(step):
            by_step.setdefault(int(step), []).append(row)
    steps = sorted(by_step)

    def full_horizon(row: Mapping[str, str]) -> bool | None:
        if "full_horizon" in present:
            value = _number(row.get("full_horizon"))
            if math.isfinite(value):
                return value == 1.0
        if "cause" in present and (row.get("cause") or "").strip():
            return (row.get("cause") or "").strip() == "truncated"
        return None

    groups, fh_rows, falls = [], [], []
    for step in steps:
        group = by_step[step]
        flags = [full_horizon(row) for row in group]
        known = [flag for flag in flags if flag is not None]
        groups.append(group)
        falls.append(float(sum(1 for flag in known if not flag)) if known else math.nan)
        fh_rows.append([row for row, flag in zip(group, flags) if flag] if known else list(group))
    return steps, groups, fh_rows, falls, "full_horizon" in present or "cause" in present


def _over_bar(fh_rows: Sequence[Sequence[Mapping[str, str]]], column: str, bar: float) -> tuple[np.ndarray, ...]:
    """Per evaluation: the full-horizon episodes with *column* above *bar*, and those that measured it."""
    over, measured = [], []
    for group in fh_rows:
        values = [_number(row.get(column)) for row in group]
        finite = [value for value in values if math.isfinite(value)]
        over.append(float(sum(1 for value in finite if value > bar)))
        measured.append(float(len(finite)))
    over_array, measured_array = np.asarray(over, dtype=float), np.asarray(measured, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(measured_array > 0, over_array / np.where(measured_array > 0, measured_array, 1.0), np.nan)
    return over_array, measured_array, fraction


def reduce_evaluations(
    header: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    *,
    bars: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """Per evaluation (one ``timesteps`` value) of ``eval_episodes.csv``'s rows.

    Returns ``timesteps`` (int), the counts ``episodes``, ``full_horizon``,
    ``falls`` (episodes shorter than the horizon), ``clean``
    (``screen_v2_clean`` 1 over the episodes the screen judged), ``saturated``
    (judged episodes listing :data:`SATURATION_REASON`) and ``mean_return`` as
    arrays, NaN where the evaluation could not supply them; with the ledger's
    ``saturated_actuator`` beside ``screen_v2_reasons``, ``flagged_actuators``:
    per evaluation those flagged episodes counted by :func:`named_actuator`
    (``None`` where the screen judged none); per rail of
    :data:`RAIL_COLUMNS` whose bar *bars* declares, ``<rail>_over_bar`` (the
    full-horizon episodes whose own value exceeds the bar) and
    ``<rail>_over_bar_fraction`` (over those that measured it); and
    ``columns``: per reduced column its ``mean``, ``std``, ``min``, ``max``
    and ``n`` over the evaluation's full-horizon episodes, with, per foot
    pair recording a hip roll, the left-minus-right hip roll
    (:func:`hip_roll_lr_column`: each episode's left leg's
    ``<foot>_hip_roll_mean_deg`` minus its right leg's).  A count whose
    column is absent is left out.
    """
    present = set(header)
    steps, groups, fh_rows, falls, fh_known = _full_horizon_rows(header, rows)
    out: dict[str, Any] = {"timesteps": np.asarray(steps, dtype=np.int64), "columns": {}}
    if not steps:
        return out
    episodes, clean, saturated, mean_return = [], [], [], []
    named: list[dict[str, int] | None] = []
    for group in groups:
        episodes.append(float(len(group)))
        judged = group
        if "screen_v2_clean" in present:
            values = [_number(row.get("screen_v2_clean")) for row in group]
            judged = [row for row, value in zip(group, values) if math.isfinite(value)]
            clean.append(float(sum(1 for value in values if value == 1.0)) if judged else math.nan)
        if "screen_v2_reasons" in present:
            saturated.append(
                float(sum(1 for row in judged if SATURATION_REASON in reason_keys(row.get("screen_v2_reasons"))))
                if judged
                else math.nan
            )
            if ACTUATOR_COLUMN in present:
                flagged = [row for row in judged if SATURATION_REASON in reason_keys(row.get("screen_v2_reasons"))]
                named.append(tally([{named_actuator(row): 1} for row in flagged]) if judged else None)
        elif SETTLED_FRACTION_COLUMN in present:
            # No screen: flag from the report window, over every episode that measured it.
            fractions = [_number(row.get(SETTLED_FRACTION_COLUMN)) for row in group]
            measured = [row for row, value in zip(group, fractions) if math.isfinite(value)]
            flagged = [row for row, value in zip(group, fractions) if value > REPORT_SATURATION_BAR]
            saturated.append(float(len(flagged)) if measured else math.nan)
            named.append(tally([{named_actuator(row, SETTLED_PREFIX): 1} for row in flagged]) if measured else None)
        if "return" in present:
            mean_return.append(_stats([_number(row.get("return")) for row in group])["mean"])
    out["episodes"] = np.asarray(episodes, dtype=float)
    if fh_known:
        out["falls"] = np.asarray(falls, dtype=float)
        out["full_horizon"] = np.asarray([float(len(group)) for group in fh_rows], dtype=float)
    if "screen_v2_clean" in present:
        out["clean"] = np.asarray(clean, dtype=float)
    if "screen_v2_reasons" in present:
        out["saturated"] = np.asarray(saturated, dtype=float)
        if ACTUATOR_COLUMN in present:
            out["flagged_actuators"] = named
    elif SETTLED_FRACTION_COLUMN in present:
        out["saturated"] = np.asarray(saturated, dtype=float)
        out["flagged_actuators"] = named
        out["saturation_source"] = SETTLED_FRACTION_COLUMN
    if "return" in present:
        out["mean_return"] = np.asarray(mean_return, dtype=float)
    for rail in RAIL_COLUMNS:
        bar = (bars or {}).get(rail)
        if rail in present and bar is not None and math.isfinite(bar):
            over, _, fraction = _over_bar(fh_rows, rail, float(bar))
            out[f"{rail}_over_bar"] = over
            out[f"{rail}_over_bar_fraction"] = fraction
    for column in reduced_columns(header):
        stats = [_stats([_number(row.get(column)) for row in group]) for group in fh_rows]
        out["columns"][column] = {key: np.asarray([s[key] for s in stats], dtype=float) for key in stats[0]}
    for left, right in hip_roll_pairs(hip_roll_labels(header)):
        stats = [
            _stats(
                [
                    _number(row.get(f"{left}_hip_roll_mean_deg")) - _number(row.get(f"{right}_hip_roll_mean_deg"))
                    for row in group
                ]
            )
            for group in fh_rows
        ]
        derived = hip_roll_lr_column(left, right)
        out["columns"][derived] = {key: np.asarray([s[key] for s in stats], dtype=float) for key in stats[0]}
    # The full-horizon episodes per evaluation with an actuator at rail (parked), by actuator and sign.
    for key, column in NAMED_CLASS_COLUMNS.items():
        if column in present:
            # Empty labels can mean either measured zero or no usable command window.
            count_column = "actuators_at_rail" if key == "rail_named" else "actuators_parked"
            labels = [
                [
                    named_classes(row.get(column))
                    for row in group
                    if count_column not in present or math.isfinite(_number(row.get(count_column)))
                ]
                for group in fh_rows
            ]
            out[key] = [tally({label: 1} for names in group for label in names) if group else None for group in labels]
            out[key.replace("_named", "_episodes")] = np.asarray(
                [sum(bool(names) for names in group) if group else math.nan for group in labels], dtype=float
            )
    return out


def band_counts(
    fh_rows: Sequence[Sequence[Mapping[str, str]]], feet: Sequence[str], edges: Mapping[str, float]
) -> dict[str, np.ndarray]:
    """Per evaluation, the full-horizon episodes with either foot's window-mean CoP outside the band's edges.

    ``foot_cop_outside_band`` reads ``<foot>_foot_cop_fore_aft`` against
    ``edges["lower"]``/``edges["upper"]``, ``sole_cop_outside_pad_band``
    ``<foot>_sole_cop_fore_aft`` against ``pad_lower``/``pad_upper``.  A foot
    with no value (unloaded over the window) is not outside.  A count is left
    out when its edges are not in *edges*.
    """
    out: dict[str, np.ndarray] = {}
    for key, suffix, low_key, high_key in BAND_COUNTS:
        low, high = edges.get(low_key, math.nan), edges.get(high_key, math.nan)
        if not (math.isfinite(low) and math.isfinite(high)) or not feet:
            continue
        counts = []
        for group in fh_rows:
            outside = 0
            for row in group:
                values = [_number(row.get(f"{foot}_{suffix}")) for foot in feet]
                outside += any(math.isfinite(value) and not low <= value <= high for value in values)
            counts.append(float(outside))
        out[key] = np.asarray(counts, dtype=float)
    return out


def reduce_training(
    header: Sequence[str], rows: Sequence[Mapping[str, str]], *, window: int = TRAINING_WINDOW_TIMESTEPS
) -> dict[str, Any] | None:
    """Training episodes and falls per window of ``train_episodes.csv``, or ``None`` without its columns.

    Window *k* holds the episodes that ended at a step in ``(k * window, (k + 1) * window]``;
    ``window_end`` is its upper edge, except the last window's, which is its
    last episode's step (the run stopped inside it).  A fall is an episode that
    did not reach the time limit (``cause`` not ``truncated``), as the ledger's
    own summaries count it.
    """
    if "timesteps" not in header or "cause" not in header:
        return None
    counts: dict[int, list[int]] = {}
    last = 0
    for row in rows:
        step = _number(row.get("timesteps"))
        cause = (row.get("cause") or "").strip()
        if not math.isfinite(step) or not cause:
            continue
        index = max(0, int(math.ceil(step / window)) - 1)
        entry = counts.setdefault(index, [0, 0])
        entry[0] += 1
        entry[1] += int(cause != "truncated")
        last = max(last, int(step))
    if not counts:
        return None
    indices = range(min(counts), max(counts) + 1)
    episodes = np.asarray([counts.get(k, [0, 0])[0] for k in indices], dtype=float)
    falls = np.asarray([counts.get(k, [0, 0])[1] for k in indices], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(episodes > 0, falls / np.where(episodes > 0, episodes, 1.0), np.nan)
    ends = np.asarray([(k + 1) * window for k in indices], dtype=np.int64)
    ends[-1] = min(int(ends[-1]), last)
    return {
        "window_timesteps": int(window),
        "window_end": ends,
        "last_episode_step": int(last),
        "episodes": episodes,
        "falls": falls,
        "fall_fraction": fraction,
    }


def saturation_alarms(
    timesteps: Sequence[int],
    saturated: Sequence[float],
    *,
    flag_episodes: int = SATURATION_FLAG_EPISODES,
    in_a_row: int = SATURATION_ALARM_IN_A_ROW,
    episodes: Sequence[float] | None = None,
) -> dict[str, Any]:
    """The saturation flags and alarms of one run's evaluations (report only).

    An evaluation is flagged when at least *flag_episodes* of its episodes list
    :data:`SATURATION_REASON`; a run of at least *in_a_row* flagged evaluations
    in a row (adjacent evaluations of the ledger) is an alarm, raised at its
    *in_a_row*-th evaluation.  An evaluation with an unknown count (NaN) is not
    flagged and ends a run.  The same rule as the stance4 and stance5
    scorers' ``saturation_alarm``, which was set on evaluations of
    :data:`SATURATION_RULE_EPISODES` episodes: with *episodes* given, the
    result lists the evaluation sizes seen and says when any differs.
    """
    evaluations = [(int(step), float(count)) for step, count in zip(timesteps, saturated)]
    flagged = [step for step, count in evaluations if math.isfinite(count) and count >= flag_episodes]
    runs: list[dict[str, int]] = []
    current: list[int] = []
    for step, count in [*evaluations, (None, math.nan)]:
        if step is not None and math.isfinite(count) and count >= flag_episodes:
            current.append(step)
            continue
        if len(current) >= in_a_row:
            runs.append(
                {"from": current[0], "to": current[-1], "evaluations": len(current), "alarm_at": current[in_a_row - 1]}
            )
        current = []
    first_any = next((step for step, count in evaluations if math.isfinite(count) and count > 0), None)
    result: dict[str, Any] = {
        "rule": (
            f"an evaluation is flagged when >= {flag_episodes} of its episodes list {SATURATION_REASON} in "
            f"screen_v2_reasons (the scorers' rule, set on {SATURATION_RULE_EPISODES}-episode evaluations); "
            f"{in_a_row} flagged evaluations in a row (adjacent evaluations) are an alarm, raised at evaluation "
            f"{in_a_row} of the run"
        ),
        "flag_episodes": int(flag_episodes),
        "in_a_row": int(in_a_row),
        "evaluations": len(evaluations),
        "first_saturated_episode_at": first_any,
        "first_flagged_at": flagged[0] if flagged else None,
        "flagged": flagged,
        "alarm": bool(runs),
        "runs": runs,
        "first_alarm_at": runs[0]["alarm_at"] if runs else None,
    }
    if episodes is not None:
        sizes = sorted({int(n) for n in episodes if math.isfinite(n)})
        result["episodes_per_evaluation"] = sizes
        if any(size != SATURATION_RULE_EPISODES for size in sizes):
            result["note"] = (
                f"the rule was set on {SATURATION_RULE_EPISODES}-episode evaluations; these hold "
                f"{', '.join(str(size) for size in sizes)}, and the >= {flag_episodes} threshold is applied unchanged"
            )
    return result


def checkpoint_kind(path: Path) -> tuple[str, int | None] | None:
    """``(kind, step from the name)`` of a checkpoint zip, or ``None`` for any other file.

    ``robust_best_model.zip`` and ``best_model.zip`` are ``robust_best`` and
    ``best``; ``<label>_final.zip`` is ``final``; a periodic checkpoint
    ``<label>_<steps>_steps.zip`` is ``periodic`` with its step.
    """
    from ..policy_loading import _PERIODIC_CHECKPOINT_RE

    if path.suffix != ".zip":
        return None
    stem = path.stem
    if stem == "robust_best_model":
        return "robust_best", None
    if stem == "best_model":
        return "best", None
    if stem.endswith("_final"):
        return "final", None
    match = _PERIODIC_CHECKPOINT_RE.fullmatch(stem)
    if match is not None:
        return "periodic", int(match.group(2))
    return None


def read_log_std(path: Path) -> np.ndarray | None:
    """``exp(log_std)`` of a checkpoint zip's ``policy.pth``, or ``None`` when its state dict has no ``log_std``.

    Only ``policy.pth`` is read, with ``torch.load(..., weights_only=True)``,
    which refuses any pickled object but tensors and plain containers.
    """
    import torch

    with zipfile.ZipFile(path) as archive:
        payload = archive.read("policy.pth")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    log_std = state.get("log_std") if isinstance(state, Mapping) else None
    if log_std is None:
        return None
    std: np.ndarray = np.exp(np.asarray(log_std.detach().cpu().numpy(), dtype=float).reshape(-1))
    return std


def _spaced(items: Sequence[Any], count: int) -> list[Any]:
    """At most *count* of *items*, evenly spaced, the first and last included."""
    if len(items) <= count:
        return list(items)
    picks = sorted({int(round(i)) for i in np.linspace(0, len(items) - 1, count)})
    return [items[i] for i in picks]


def list_checkpoints(models_dir: Path, *, progress: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every checkpoint zip kept in *models_dir*: ``{"name", "kind", "timesteps", "step_source"}``, by step.

    A periodic checkpoint's step is its name's; a named one's is
    ``num_timesteps`` from the zip's JSON ``data`` member, else
    ``progress.json``'s ``checkpoints`` record, else ``None``.
    """
    from ..task_fingerprint import read_checkpoint_attribute

    if not models_dir.is_dir():
        return []
    recorded = (progress or {}).get("checkpoints") if isinstance(progress, Mapping) else None
    recorded = recorded if isinstance(recorded, Mapping) else {}
    found: list[dict[str, Any]] = []
    for path in sorted(models_dir.iterdir()):
        kind = checkpoint_kind(path) if path.is_file() else None
        if kind is None:
            continue
        step, source = kind[1], "file name"
        if kind[0] != "periodic":
            step = read_checkpoint_attribute(path, "num_timesteps")
            source = "zip data (JSON num_timesteps)"
            if isinstance(step, bool) or not isinstance(step, int):
                fallback = recorded.get(f"{kind[0]}_model_timesteps") if kind[0] != "final" else None
                step = fallback if isinstance(fallback, int) and not isinstance(fallback, bool) else None
                source = "progress.json checkpoints" if step is not None else "unknown"
        found.append({"name": path.name, "kind": kind[0], "timesteps": step, "step_source": source, "path": path})
    found.sort(key=lambda c: (c["timesteps"] is None, c["timesteps"] or 0, c["name"]))
    return found


def read_policy_std(
    models_dir: Path,
    *,
    progress: Mapping[str, Any] | None = None,
    max_periodic: int = POLICY_STD_MAX_PERIODIC,
    budget_s: float = POLICY_STD_BUDGET_S,
) -> dict[str, Any]:
    """The per-actuator policy std at the checkpoints in *models_dir* (design section 3.6).

    The named checkpoints are read first (``robust_best``, ``best``, ``final``),
    then at most *max_periodic* periodic ones evenly spaced by step.  The reads
    stop after *budget_s* seconds of wall clock.  Steps as
    :func:`list_checkpoints` gives them.  ``available`` counts the checkpoints
    chosen, ``read`` those read.
    """
    result: dict[str, Any] = {"available": 0, "read": 0, "checkpoints": [], "skipped": None, "errors": []}
    if not models_dir.is_dir():
        result["skipped"] = f"no {models_dir.name}/ directory"
        return result
    kept = list_checkpoints(models_dir, progress=progress)
    order = {"robust_best": 0, "best": 1, "final": 2}
    named = sorted((c for c in kept if c["kind"] != "periodic"), key=lambda c: (order[c["kind"]], c["name"]))
    periodic = [c for c in kept if c["kind"] == "periodic"]
    chosen = named + _spaced(periodic, max_periodic)
    result["available"] = len(chosen)
    if not chosen:
        result["skipped"] = f"no checkpoint zip in {models_dir.name}/"
        return result
    try:
        import torch  # noqa: F401
    except ImportError:
        result["skipped"] = "torch is not importable"
        return result
    started = time.monotonic()
    for entry in chosen:
        if time.monotonic() - started > budget_s:
            result["skipped"] = f"stopped after {budget_s:g} s of reads"
            break
        try:
            std = read_log_std(entry["path"])
        except Exception as exc:  # noqa: BLE001 - a bad zip costs its own point only
            result["errors"].append(f"{entry['name']}: {type(exc).__name__}: {exc}")
            continue
        if std is None:
            result["errors"].append(f"{entry['name']}: policy.pth has no log_std (not a Gaussian PPO policy)")
            continue
        point = {key: value for key, value in entry.items() if key != "path"}
        point["std"] = std
        result["checkpoints"].append(point)
        result["read"] += 1
    result["checkpoints"].sort(key=lambda c: (c["timesteps"] is None, c["timesteps"] or 0, c["name"]))
    return result


def read_rollout_shares(path: Path) -> dict[str, np.ndarray] | None:
    """``policy_probe.npz``'s per-rollout arrays (``timesteps``, ``rollout_rows`` and :data:`ROLLOUT_ARRAYS`).

    ``None`` when the file holds no ``rollout_*`` arrays (written before
    them).  A rollout read over no buffer row (a resumed session's rows from
    before the arrays) is NaN.  Only those keys are read; nothing is
    unpickled.
    """
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in ("update_timesteps", "rollout_rows", *ROLLOUT_ARRAYS)):
            return None
        shares = {key: np.asarray(data[key], dtype=float) for key in ROLLOUT_ARRAYS}
        shares["timesteps"] = np.asarray(data["update_timesteps"], dtype=np.int64)
        shares["rollout_rows"] = np.asarray(data["rollout_rows"], dtype=np.int64)
    return shares


def read_training_saturation(path: Path) -> dict[str, np.ndarray] | None:
    """``diagnostics.npz``'s per-rollout, per-actuator saturated shares (:data:`DIAGNOSTICS_SHARES`).

    ``timesteps``, the two (rollouts, actuators) arrays, and ``rollout_rows``
    (1 where the rollout's row is measured, 0 for a NaN row: a resumed file's
    rows from before the arrays).  ``None`` when the file holds neither (a run
    from before them) or they do not align with ``timesteps``.  Nothing is
    unpickled.
    """
    keys = DIAGNOSTICS_SHARES["training_saturated"]
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in ("timesteps", *keys)):
            return None
        shares = {key: np.asarray(data[key], dtype=float) for key in keys}
        steps = np.asarray(data["timesteps"], dtype=np.int64)
    if any(values.ndim != 2 or len(values) != len(steps) for values in shares.values()):
        return None
    shares["timesteps"] = steps
    shares["rollout_rows"] = np.isfinite(shares[keys[0]]).all(axis=1).astype(np.int64)
    return shares


def read_probe_series(path: Path) -> dict[str, np.ndarray]:
    """``policy_probe.npz``'s per-update std and normalizer statistics, and its state bank, as far as the file holds
    them: ``timesteps`` and ``std`` (U, nu), ``obs_mean`` and ``obs_var`` (U, obs; float32 casts), ``bank_raw_obs``,
    ``bank_labels``, ``bank_seeds``.  Nothing is unpickled; an absent key is left out."""
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        if "update_timesteps" in data.files:
            out["timesteps"] = np.asarray(data["update_timesteps"], dtype=np.int64)
        for key, name in (
            ("std_per_actuator", "std"),
            ("obs_rms_mean", "obs_mean"),
            ("obs_rms_var", "obs_var"),
            ("bank_raw_obs", "bank_raw_obs"),
        ):
            if key in data.files:
                out[name] = np.asarray(data[key], dtype=np.float64)
        for key in ("bank_labels", "bank_seeds"):
            if key in data.files:
                out[key] = np.asarray(data[key])
    return out


def _mapping(value: Any) -> Mapping[str, Any]:
    """*value* when it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def _number_list(value: Any) -> list[float] | None:
    """*value* as a list of finite floats (a sigma vector), else ``None``."""
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        return None
    numbers = [float(item) for item in value]
    return numbers if all(math.isfinite(item) for item in numbers) else None


# ---------------------------------------------------------------------------------------------- normalization


class _Inert:
    """A stand-in for a class a VecNormalize pickle names (SB3's ``VecNormalize`` and ``RunningMeanStd``,
    gymnasium's ``Box``, numpy's random generator parts): it keeps the arguments and state it is given and runs no
    code."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            state = {**(state[0] or {}), **state[1]}  # (dict, slots) state
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _stub(name: str) -> type:
    return type(name, (_Inert,), {})


class _NumpyData(_Inert):
    """numpy data a pickle describes, kept as data: none of it reaches numpy's own unpickling.

    numpy's ``ndarray.__setstate__``, ``_frombuffer`` and dtype ``__setstate__``
    trust the pickle: called as a pickle names them, a dtype state whose flags
    deny the object field it declares, or ``numpy.ndarray(shape, object,
    buffer)``, builds an array of object pointers forged from the pickle's
    bytes, and reading it crashes the process (measured, 2026-10-25).  So the
    stub unpickler resolves numpy's helpers to these records, and the report
    decodes only the values it reads (:func:`_decoded`), from their raw bytes,
    through :data:`_DECODABLE_DTYPES`.
    """


class _DtypeData(_NumpyData):
    """``numpy.dtype(code, align, copy)`` and its state ``(version, byte order, sub-array, names, fields, ...)``."""


class _ArrayData(_NumpyData):
    """numpy's ``_reconstruct(ndarray, shape, typecode)`` and its state ``(version, shape, dtype, Fortran, bytes)``."""


class _BufferData(_NumpyData):
    """numpy's ``_frombuffer(buffer, dtype, shape, order[, axis_order])`` (a protocol-5 pickle's array)."""


class _ScalarData(_NumpyData):
    """numpy's ``scalar(dtype, bytes)``."""


#: The dtypes a decoded value may have: plain booleans, integers and floats; never an object, a structure or a
#: sub-array.
_DECODABLE_DTYPES = frozenset({"b1", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"})


def _refused(what: str) -> pickle.UnpicklingError:
    return pickle.UnpicklingError(f"refused: {what}")


def _decoded_dtype(data: Any) -> np.dtype:
    """The plain numeric dtype *data* (a :class:`_DtypeData`) describes; refused otherwise."""
    if not isinstance(data, _DtypeData):
        raise _refused(f"a {type(data).__name__} where a numpy dtype belongs")
    code = data._args[0] if data._args else None
    if not isinstance(code, str) or code not in _DECODABLE_DTYPES:
        raise _refused(f"dtype {code!r} is not a plain number")
    state = getattr(data, "_state", None)
    order = "|"
    if state is not None:
        if not isinstance(state, tuple) or len(state) < 5 or any(part is not None for part in state[2:5]):
            raise _refused(f"dtype {code!r} with a sub-array or fields")
        order = state[1]
    if order not in ("<", ">", "|", "="):
        raise _refused(f"dtype byte order {order!r}")
    return np.dtype(f"{order}{code}" if order in ("<", ">") else code)


def _decoded_shape(shape: Any) -> tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        shape = (shape,)
    if not isinstance(shape, tuple) or not all(
        isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in shape
    ):
        raise _refused(f"array shape {shape!r}")
    return shape


def _from_bytes(raw: Any, dtype: np.dtype, shape: tuple[int, ...], order: Literal["C", "F"]) -> np.ndarray:
    """A copy of the array *raw* holds; refused unless it is exactly ``prod(shape)`` items of *dtype*."""
    if not isinstance(raw, (bytes, bytearray)):
        raise _refused(f"array data of type {type(raw).__name__}")
    count = math.prod(shape)
    if len(raw) != count * dtype.itemsize:
        raise _refused(f"{len(raw)} bytes for {count} items of {dtype.str}")
    if count == 0:
        return np.zeros(shape, dtype=dtype)
    array: np.ndarray = np.frombuffer(bytes(raw), dtype=dtype).reshape(shape, order=order).copy()
    return array


def _decoded(value: Any) -> Any:
    """A value the report reads from a VecNormalize pickle: a numpy array or scalar decoded from its raw bytes
    (:data:`_DECODABLE_DTYPES` only), a Python number or ``None`` as it is; anything else is refused."""
    if isinstance(value, _ArrayData):
        state = getattr(value, "_state", None)
        if not isinstance(state, tuple) or len(state) != 5:
            raise _refused("an array state that is not (version, shape, dtype, Fortran, bytes)")
        _version, shape, dtype, fortran, raw = state
        return _from_bytes(raw, _decoded_dtype(dtype), _decoded_shape(shape), "F" if fortran else "C")
    if isinstance(value, _BufferData):
        if len(value._args) not in (4, 5):
            raise _refused("a protocol-5 array that is not (buffer, dtype, shape, order[, axis order])")
        raw, dtype, shape, order, *axes = value._args
        decoded_shape = _decoded_shape(shape)
        if order == "K" and axes and axes[0] is not None:
            axis_order = _decoded_shape(axes[0])
            if sorted(axis_order) != list(range(len(decoded_shape))):
                raise _refused(f"axis order {axis_order!r}")
            return _from_bytes(raw, _decoded_dtype(dtype), decoded_shape, "C").transpose(axis_order)
        if order not in ("C", "F"):
            raise _refused(f"array order {order!r}")
        return _from_bytes(raw, _decoded_dtype(dtype), decoded_shape, order)
    if isinstance(value, _ScalarData):
        if len(value._args) != 2:
            raise _refused("a numpy scalar that is not (dtype, bytes)")
        return _from_bytes(value._args[1], _decoded_dtype(value._args[0]), (1,), "C")[0]
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return value
    raise _refused(f"a {type(value).__name__} where a number or a numeric array belongs")


#: What a VecNormalize pickle may name, and what it gets: records of numpy's dtype, array, protocol-5 buffer and
#: scalar reconstruction (:class:`_NumpyData`, decoded only where the report reads them), and an inert stand-in for
#: everything else (measured on SB3 2.9's pickles: VecNormalize, RunningMeanStd, the Box of its observation space
#: and that Box's numpy Generator, PCG64 and SeedSequence).  No numpy, SB3 or gymnasium code runs while a pickle
#: loads; anything else is refused.
_PICKLE_ALLOWED: dict[tuple[str, str], Any] = {
    ("numpy", "dtype"): _DtypeData,
    ("numpy", "ndarray"): _stub("ndarray"),
    **{(module, "_reconstruct"): _ArrayData for module in ("numpy._core.multiarray", "numpy.core.multiarray")},
    **{(module, "scalar"): _ScalarData for module in ("numpy._core.multiarray", "numpy.core.multiarray")},
    **{(module, "_frombuffer"): _BufferData for module in ("numpy._core.numeric", "numpy.core.numeric")},
    ("numpy.random._pickle", "__generator_ctor"): _stub("Generator"),
    ("numpy.random._pickle", "__bit_generator_ctor"): _stub("BitGenerator"),
    ("numpy.random._pickle", "__randomstate_ctor"): _stub("RandomState"),
    ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"): _stub("SeedSequence"),
    ("numpy.random.bit_generator", "SeedSequence"): _stub("SeedSequence"),
    ("numpy.random._pcg64", "PCG64"): _stub("PCG64"),
    ("numpy.random._mt19937", "MT19937"): _stub("MT19937"),
    ("numpy.random._generator", "Generator"): _stub("Generator"),
    ("stable_baselines3.common.vec_env.vec_normalize", "VecNormalize"): _stub("VecNormalize"),
    ("stable_baselines3.common.running_mean_std", "RunningMeanStd"): _stub("RunningMeanStd"),
    ("environments.shared.mirror_kl_ppo", "SymmetricRunningMeanStd"): _stub("SymmetricRunningMeanStd"),
    ("gymnasium.spaces.box", "Box"): _stub("Box"),
}


class _StubUnpickler(pickle.Unpickler):
    """An unpickler that resolves only :data:`_PICKLE_ALLOWED`: records of numpy's reconstruction helpers, and
    inert stand-ins for the classes a VecNormalize pickle names.  Nothing is imported or run from numpy, SB3 or
    gymnasium while it loads, and no other global (``os.system``, ``builtins.eval``, ...) can be named: it raises
    ``pickle.UnpicklingError``."""

    def find_class(self, module: str, name: str) -> Any:
        found = _PICKLE_ALLOWED.get((module, name))
        if found is None:
            raise pickle.UnpicklingError(f"refused: {module}.{name} is not a VecNormalize pickle's class")
        return found


def read_vecnormalize_stats(path: Path) -> dict[str, Any]:
    """A VecNormalize pickle's observation statistics through :class:`_StubUnpickler`: float64 ``mean`` and ``var``,
    ``count``, ``epsilon`` and ``clip_obs``, each decoded from its raw bytes as a plain number (:func:`_decoded`).
    Raises on a refused class or value, or a pickle that holds none of them."""
    with path.open("rb") as handle:
        wrapper = _StubUnpickler(handle).load()
    rms = getattr(wrapper, "obs_rms", None)
    mean, var = _decoded(getattr(rms, "mean", None)), _decoded(getattr(rms, "var", None))
    if mean is None or var is None:
        raise ValueError(f"{path.name}: no obs_rms mean and var (a dict observation, or not a VecNormalize)")
    return {
        "mean": np.asarray(mean, dtype=np.float64),
        "var": np.asarray(var, dtype=np.float64),
        "count": float(np.asarray(_decoded(getattr(rms, "count", math.nan)), dtype=np.float64)),
        "epsilon": float(_decoded(getattr(wrapper, "epsilon", 1e-8))),
        "clip_obs": float(_decoded(getattr(wrapper, "clip_obs", 10.0))),
    }


def list_vecnormalize_pickles(models_dir: Path, final_step: int | None) -> list[dict[str, Any]]:
    """The periodic and final VecNormalize pickles in *models_dir*: ``{"name", "kind", "timesteps", "path"}`` by step,
    the final one (at *final_step*, else after every periodic one) last."""
    if not models_dir.is_dir():
        return []
    found = []
    for path in sorted(models_dir.iterdir()):
        periodic, final = _PERIODIC_VECNORM.fullmatch(path.name), _FINAL_VECNORM.fullmatch(path.name)
        if periodic is not None:
            found.append(
                {"name": path.name, "kind": "periodic", "timesteps": int(periodic.group("steps")), "path": path}
            )
        elif final is not None:
            found.append({"name": path.name, "kind": "final", "timesteps": final_step, "path": path})
    found.sort(key=lambda c: (c["kind"] == "final", c["timesteps"] if c["timesteps"] is not None else 0, c["name"]))
    return found


def _shift(mean: np.ndarray, reference_mean: np.ndarray, reference_var: np.ndarray, epsilon: float) -> np.ndarray:
    """A fixed raw input's change in normalized units: ``(mean - reference_mean) / sqrt(reference_var + epsilon)``."""
    shift: np.ndarray = (mean - reference_mean) / np.sqrt(reference_var + epsilon)
    return shift


def _scale(var: np.ndarray, reference_var: np.ndarray, epsilon: float) -> np.ndarray:
    """The normalization's change of scale, ``0.5 ln((var + epsilon) / (reference_var + epsilon))``."""
    scale: np.ndarray = 0.5 * np.log((var + epsilon) / (reference_var + epsilon))
    return scale


def observation_labels(model_id: ModelId | None, width: int) -> tuple[list[str], str]:
    """Each observation dimension's name from the checkout's ``configs/<species>/<embodiment>/mirror_map.json``
    (``observation[i].name``), else ``obs[<index>]``, and where the names came from."""
    fallback = [f"obs[{index}]" for index in range(width)]
    if model_id is None:
        return fallback, "index (no model recorded)"
    from ..paths import REPOSITORY_ROOT

    path = REPOSITORY_ROOT / "configs" / model_id.species / model_id.embodiment / "mirror_map.json"
    record = read_json_object(path)
    entries = (record or {}).get("observation")
    if not isinstance(entries, list) or len(entries) != width:
        return fallback, "index (no mirror_map.json of this width)"
    names = [str(entry.get("name")) if isinstance(entry, Mapping) else fallback[i] for i, entry in enumerate(entries)]
    return names, f"{path.relative_to(REPOSITORY_ROOT).as_posix()} observation names"


def obs_normalization(
    models_dir: Path,
    *,
    final_step: int | None,
    probe: Mapping[str, np.ndarray] | None,
    model_id: ModelId | None,
) -> dict[str, Any]:
    """The observation normalization's drift per checkpoint (page ``18_obs_normalization``; report only).

    From each periodic and the final VecNormalize pickle (:func:`read_vecnormalize_stats`, float64), per
    checkpoint *k* and observation dimension: ``shift_prev`` (:func:`_shift` against checkpoint *k - 1*),
    ``scale_prev`` (:func:`_scale`), and ``shift_final`` / ``scale_final`` against the final pickle; their maximum
    and median over the dimensions; the three dimensions whose ``|shift_prev|`` peaks highest over the run, by
    name; dimensions whose variance is under :data:`FLAT_VARIANCE`; and the probe bank's settled-statue
    observation as each checkpoint's normalization sees it, ``clip((o - mean) / sqrt(var + epsilon))``, its
    change from the checkpoint before (max and Euclidean norms).  From ``policy_probe.npz`` (float32, every PPO
    update): the same ``shift_final`` against the final pickle (else the last row), and at each pickle's step
    that is a probe row, whether the pickle cast to float32 equals that row (the two read one object with no env
    step between; reported, never raised).
    """
    out: dict[str, Any] = {"checkpoints": [], "probe": None, "errors": []}
    entries = list_vecnormalize_pickles(models_dir, final_step)
    stats: list[dict[str, Any]] = []
    for entry in entries:
        try:
            stats.append({**{k: v for k, v in entry.items() if k != "path"}, **read_vecnormalize_stats(entry["path"])})
        except Exception as exc:  # noqa: BLE001 - a bad pickle costs its own point only
            out["errors"].append(f"{entry['name']}: {type(exc).__name__}: {exc}")
    widths = {int(np.asarray(s["mean"]).size) for s in stats}
    if len(widths) > 1:
        out["errors"].append(f"pickles of different widths {sorted(widths)}: not compared")
        stats = []
    width = (
        widths.pop() if len(widths) == 1 else int(np.asarray((probe or {}).get("obs_mean", np.zeros((0, 0)))).shape[-1])
    )
    labels, label_source = observation_labels(model_id, width) if width else ([], "none")
    out["labels_source"] = label_source
    out["source"] = "VecNormalize pickles (float64)" if stats else None
    bank = None
    if probe is not None and "bank_raw_obs" in probe and "bank_labels" in probe:
        rows = [i for i, label in enumerate(probe["bank_labels"].tolist()) if str(label) == NORMALIZATION_BANK_ROW]
        if rows and probe["bank_raw_obs"].shape[-1] == width:
            bank = np.asarray(probe["bank_raw_obs"][rows[0]], dtype=np.float64)
    out["bank_row"] = NORMALIZATION_BANK_ROW if bank is not None else None
    final = next((s for s in stats if s["kind"] == "final"), None)
    reference = final or (stats[-1] if stats else None)
    peak = np.zeros(width) if stats else None
    previous_bank = None
    for index, s in enumerate(stats):
        eps = float(s["epsilon"])
        point: dict[str, Any] = {
            "name": s["name"],
            "kind": s["kind"],
            "timesteps": s["timesteps"],
            "count": s["count"],
            "epsilon": eps,
            "clip_obs": s["clip_obs"],
            "flat_dims": [labels[d] for d in np.flatnonzero(np.asarray(s["var"]) < FLAT_VARIANCE).tolist()],
        }
        if index > 0:
            before = stats[index - 1]
            shift = np.abs(_shift(s["mean"], before["mean"], before["var"], eps))
            scale = np.abs(_scale(s["var"], before["var"], eps))
            point.update(
                shift_prev_max=float(shift.max()),
                shift_prev_median=float(np.median(shift)),
                scale_prev_max=float(scale.max()),
                scale_prev_median=float(np.median(scale)),
                shift_prev_top=[
                    {"dim": labels[d], "shift": float(shift[d])} for d in np.argsort(-shift, kind="stable")[:3].tolist()
                ],
            )
            assert peak is not None
            peak = np.maximum(peak, shift)
        if reference is not None:
            shift_final = np.abs(_shift(s["mean"], reference["mean"], reference["var"], eps))
            scale_final = np.abs(_scale(s["var"], reference["var"], eps))
            point.update(shift_final_max=float(shift_final.max()), scale_final_max=float(scale_final.max()))
        if bank is not None:
            seen = np.clip((bank - s["mean"]) / np.sqrt(s["var"] + eps), -s["clip_obs"], s["clip_obs"])
            if previous_bank is not None:
                change = seen - previous_bank
                point.update(bank_change_inf=float(np.abs(change).max()), bank_change_l2=float(np.linalg.norm(change)))
            previous_bank = seen
        out["checkpoints"].append(point)
    if peak is not None and len(stats) > 1:
        out["most_drifting_dims"] = [
            {"dim": labels[d], "shift_prev_peak": float(peak[d])} for d in np.argsort(-peak, kind="stable")[:3].tolist()
        ]
    if probe is not None and "obs_mean" in probe and "obs_var" in probe and "timesteps" in probe:
        means, variances, steps = probe["obs_mean"], probe["obs_var"], probe["timesteps"]
        eps = float(reference["epsilon"]) if reference is not None else 1e-8
        if means.ndim == 2 and means.shape[0] == steps.size and means.shape[1] == width and steps.size:
            ref_mean = reference["mean"] if reference is not None else means[-1]
            ref_var = reference["var"] if reference is not None else variances[-1]
            dense = np.abs(_shift(means, ref_mean[None, :], ref_var[None, :], eps)).max(axis=1)
            checks = []
            for s in stats:
                hits = np.flatnonzero(steps == s["timesteps"]) if s["timesteps"] is not None else np.zeros(0, int)
                if hits.size:
                    row = int(hits[-1])
                    equal = bool(
                        np.array_equal(np.asarray(s["mean"], dtype=np.float32), means[row].astype(np.float32))
                        and np.array_equal(np.asarray(s["var"], dtype=np.float32), variances[row].astype(np.float32))
                    )
                    checks.append({"name": s["name"], "timesteps": s["timesteps"], "equal_float32": equal})
            out["probe"] = {
                "source": "policy_probe.npz obs_rms_mean / obs_rms_var (float32 casts, every PPO update)",
                "reference": "the final pickle"
                if final is not None
                else ("the last pickle" if stats else "its last row"),
                "epsilon": eps,
                "timesteps": steps,
                "shift_final_max": dense,
                "pickle_checks": checks,
                "pickle_checks_equal": sum(1 for c in checks if c["equal_float32"]),
            }
    if not stats and out["probe"] is None:
        out["why"] = "no VecNormalize pickle and no policy_probe.npz statistics"
    return out


def _row_max(values: np.ndarray) -> np.ndarray:
    """(U, k) -> (U,): each row's largest finite value, NaN where none is finite."""
    finite = np.isfinite(values)
    largest: np.ndarray = np.where(finite.any(axis=1), np.where(finite, values, -np.inf).max(axis=1), np.nan)
    return largest


def rollout_series(
    shares: Mapping[str, np.ndarray], names: Sequence[str], key: str, *, level: float = ROLLOUT_SHARE_LEVEL
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray | None, int]:
    """One drawn share (:data:`ROLLOUT_SHARES` *key*) split into named series and a summary of the rest.

    Each actuator at each bound (``<name> +`` the high bound, ``<name> -``
    the low one) whose share reaches *level* at some rollout is named, the
    highest peak first (then by actuator and bound), at most
    :data:`ROLLOUT_NAMED_SERIES`.  Returns the named ``(label, series)``,
    the per-rollout maximum over every other series (``None`` when none is
    left) and how many actuators those others cover.
    """
    high, low = (np.asarray(shares[k], dtype=float) for k in _SHARE_KEYS[key])
    candidates: list[tuple[float, int, int, str, np.ndarray]] = []
    for index, name in enumerate(names):
        for side, (sign, values) in enumerate((("+", high[:, index]), ("-", low[:, index]))):
            finite = values[np.isfinite(values)]
            peak = float(finite.max()) if finite.size else math.nan
            candidates.append((peak, index, side, f"{name} {sign}", values))
    over = sorted((c for c in candidates if math.isfinite(c[0]) and c[0] >= level), key=lambda c: (-c[0], c[1], c[2]))
    named = over[:ROLLOUT_NAMED_SERIES]
    rest = [c for c in candidates if not any(c is n for n in named)]
    if not rest:
        return [(c[3], c[4]) for c in named], None, 0
    others = _row_max(np.column_stack([c[4] for c in rest]))
    return [(c[3], c[4]) for c in named], others, len({c[1] for c in rest})


def training_saturation_summary(run: "RunHistory") -> dict[str, Any]:
    """The JSON's ``training_saturation``: per actuator, the peak and last measured share at each bound."""
    shares = run.training_saturation
    if shares is None:
        return {"recorded": False, "why": run.training_saturation_why}
    high_key, low_key = DIAGNOSTICS_SHARES["training_saturated"]
    measured = np.flatnonzero(shares["rollout_rows"] > 0)
    last = int(measured[-1]) if measured.size else None
    per_actuator: dict[str, Any] = {}
    for index, name in enumerate(run.training_saturation_actuators):
        entry: dict[str, Any] = {}
        for sign, key in (("+", high_key), ("-", low_key)):
            values = shares[key][:, index]
            finite = values[np.isfinite(values)]
            entry[f"max{sign}"] = float(finite.max()) if finite.size else None
            entry[f"last{sign}"] = float(values[last]) if last is not None else None
        per_actuator[name] = entry
    return {
        "recorded": True,
        "source": f"{DIAGNOSTICS_FILENAME} {high_key} / {low_key}",
        "threshold": SATURATION_ABS,
        "rollouts": int(len(shares["timesteps"])),
        "rollouts_measured": int(measured.size),
        "per_actuator": per_actuator,
    }


def rollout_summary(run: "RunHistory", *, level: float = ROLLOUT_SHARE_LEVEL) -> dict[str, Any]:
    """The JSON's ``rollout_shares``: per actuator, each array's peak and last measured value, and the named series."""
    shares = run.rollout_shares
    if shares is None:
        return {"recorded": False, "why": run.rollout_why}
    rows = shares["rollout_rows"]
    measured = np.flatnonzero(rows > 0)
    steps = shares["timesteps"]
    names = run.rollout_actuators
    last = int(measured[-1]) if measured.size else None
    per_actuator: dict[str, Any] = {}
    for index, name in enumerate(names):
        entry: dict[str, Any] = {"max": {}, "last": {}, "first_at_level": {}}
        for key in ROLLOUT_ARRAYS:
            short = key[len("rollout_") :]
            values = shares[key][:, index]
            finite = values[np.isfinite(values)]
            if key.endswith("_share"):
                entry["max"][short] = float(finite.max()) if finite.size else None
            entry["last"][short] = float(values[last]) if last is not None else None
        for drawn, (high, low) in ROLLOUT_SHARES.items():
            either = np.maximum(shares[high][:, index], shares[low][:, index])
            hits = np.flatnonzero(np.isfinite(either) & (either >= level))
            entry["first_at_level"][drawn[len("rollout_") :]] = int(steps[hits[0]]) if hits.size else None
        per_actuator[name] = entry
    return {
        "recorded": True,
        "source": POLICY_PROBE_FILENAME,
        "rollouts": int(len(steps)),
        "rollouts_measured": int(measured.size),
        "rows_per_rollout": sorted({int(r) for r in rows[measured]}),
        "first_timesteps": int(steps[measured[0]]) if measured.size else None,
        "last_timesteps": int(steps[last]) if last is not None else None,
        "level": level,
        "actuator_names_source": run.rollout_actuator_source,
        "named": {
            key[len("rollout_") :]: [label for label, _ in rollout_series(shares, names, key, level=level)[0]]
            for key in ROLLOUT_SHARES
        },
        "per_actuator": per_actuator,
    }


def plant_check(stage: Path, model_id: ModelId | None, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Whether the checkout's physics is the run's: the stage's ``plant_identity.json`` against the manifest.

    Reads ``physics_sha256`` and ``physics_revision`` from the stage's
    ``plant_identity.json`` (else ``stage_config.json``'s ``plant_identity``)
    and the checkout's ``configs/plant_manifest.generated.json`` entry for
    *model_id*.  ``status`` is ``match``, ``differs`` or ``unchecked`` (with
    ``why``).
    """
    from ..paths import REPOSITORY_ROOT

    identity = read_json_object(stage_file(stage, PLANT_IDENTITY_FILENAME))
    source = PLANT_IDENTITY_FILENAME
    recorded = (record or {}).get("plant_identity")
    if identity is None and isinstance(recorded, Mapping):
        identity, source = dict(recorded), f"{STAGE_CONFIG_FILENAME} plant_identity"
    if identity is None:
        return {"status": "unchecked", "why": f"the stage records no {PLANT_IDENTITY_FILENAME}"}
    if model_id is None:
        return {"status": "unchecked", "why": "no model recorded"}
    manifest = read_json_object(REPOSITORY_ROOT / "configs" / "plant_manifest.generated.json") or {}
    entry = ((manifest.get("plants") or {}).get(model_id.species) or {}).get(model_id.embodiment)
    physics = entry.get("physics") if isinstance(entry, Mapping) else None
    if not isinstance(physics, Mapping):
        return {"status": "unchecked", "why": "the checkout's plant manifest has no entry for this model"}
    run = {"physics_sha256": identity.get("physics_sha256"), "physics_revision": identity.get("physics_revision")}
    checkout = {"physics_sha256": physics.get("sha256"), "physics_revision": physics.get("revision")}
    status = "match" if run["physics_sha256"] and run["physics_sha256"] == checkout["physics_sha256"] else "differs"
    return {"status": status, "source": source, "run": run, "checkout": checkout}


def actuator_names(
    model_id: ModelId | None, count: int, *, plant: Mapping[str, Any] | None = None
) -> tuple[list[str] | None, str]:
    """The env's actuator names in action order, from the checkout's MJCF of *model_id*, and where they came from.

    ``(None, why)`` when the model is unknown, MuJoCo is not importable, the
    MJCF does not compile, its actuator count is not *count*, or *plant*
    (:func:`plant_check`) says the checkout's physics differs from the run's:
    the actuators are then labelled by index.
    """
    if model_id is None:
        return None, "no model recorded"
    if plant is not None and plant.get("status") == "differs":
        run, checkout = plant.get("run") or {}, plant.get("checkout") or {}
        return None, (
            f"the checkout's physics (revision {checkout.get('physics_revision')}) differs from the run's "
            f"{plant.get('source', PLANT_IDENTITY_FILENAME)} (revision {run.get('physics_revision')}); actuators "
            "are labelled by index"
        )
    try:
        import mujoco

        from ..paths import ENVIRONMENTS_ROOT

        path = model_id.asset_path(ENVIRONMENTS_ROOT)
        model = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:  # noqa: BLE001 - names are a label only
        return None, f"no actuator names ({type(exc).__name__}: {exc})"
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator[{i}]" for i in range(model.nu)]
    if len(names) != count:
        return None, f"the checkout's MJCF has {len(names)} actuators, the policy {count}"
    source = f"the checkout's MJCF ({path.relative_to(ENVIRONMENTS_ROOT.parent).as_posix()}), in actuator order"
    if plant is None or plant.get("status") != "match":
        why = (plant or {}).get("why", "no plant identity checked")
        return names, f"{source}; unchecked against the run's plant ({why})"
    return names, f"{source}; its physics sha256 matches the run's {plant.get('source', PLANT_IDENTITY_FILENAME)}"


def _bars(record: Mapping[str, Any]) -> dict[str, float | None]:
    curriculum = record.get("curriculum")
    curriculum = curriculum if isinstance(curriculum, Mapping) else {}
    return {key: (_number(curriculum.get(key)) if key in curriculum else None) for key in BAR_KEYS}


def _band(record: Mapping[str, Any]) -> dict[str, float] | None:
    for block in (record.get("reward_weights"), (record.get("task_fingerprint") or {}).get("env")):
        if isinstance(block, Mapping):
            band = {key: _number(value) for key, value in block.items() if str(key).startswith(BAND_PREFIX)}
            if band:
                return dict(sorted(band.items()))
    return None


def _head_target(record: Mapping[str, Any]) -> float | None:
    """The head_clearance reward's target height (m) the stage records (``reward_weights``), else ``None``."""
    weights = record.get("reward_weights")
    value = _number(weights.get("head_clearance_target")) if isinstance(weights, Mapping) else math.nan
    return value if math.isfinite(value) else None


def _edges(band: Mapping[str, float] | None) -> dict[str, float]:
    """The band's four edges (``lower``, ``upper``, ``pad_lower``, ``pad_upper``) that are finite."""
    edges = {
        name: (band or {}).get(f"{BAND_PREFIX}{name}", math.nan)
        for name in ("lower", "upper", "pad_lower", "pad_upper")
    }
    return {name: float(value) for name, value in edges.items() if math.isfinite(value)}


@dataclass
class RunHistory:
    """One stage directory's reduced training history."""

    stage_dir: Path
    label: str
    group: str | None = None
    files: dict[str, bool] = field(default_factory=dict)
    model_id: ModelId | None = None
    model_display: str | None = None
    seed: int | None = None
    run_id: str | None = None
    status: str | None = None
    progress_timesteps: int | None = None
    progress_written_at: str | None = None
    feet: list[str] = field(default_factory=list)
    #: The feet the ledger records a hip roll for (``<foot>_hip_roll_mean_deg``).
    hip_roll_feet: list[str] = field(default_factory=list)
    lr: dict[str, str] = field(default_factory=dict)
    evaluations: dict[str, Any] = field(
        default_factory=lambda: {"timesteps": np.zeros(0, dtype=np.int64), "columns": {}}
    )
    training: dict[str, Any] | None = None
    saturation: dict[str, Any] = field(default_factory=dict)
    bars: dict[str, float | None] = field(default_factory=dict)
    band: dict[str, float] | None = None
    #: The head_clearance reward's target height (``reward_weights.head_clearance_target``), when recorded.
    head_target: float | None = None
    #: The head posture and hip roll columns the ledger holds but reads nan on every episode: what the model has no
    #: site or hinge for (``gait.posture_telemetry``), drawn as absent with that reason.
    posture_unmeasured: list[str] = field(default_factory=list)
    #: The body columns the ledger holds but reads nan on every episode: what the model has no part for
    #: (``gait.body_telemetry``'s ``BodyLayout.reasons``), drawn as absent with that reason.
    body_unmeasured: list[str] = field(default_factory=list)
    #: The judge's K3 inputs read from the judge files a caller named (:func:`read_judge_k3`); ``None``: none named.
    k3: dict[str, Any] | None = None
    #: ``policy_probe.npz``'s per-update std and normalizer statistics and its bank (:func:`read_probe_series`).
    probe: dict[str, np.ndarray] | None = field(default=None, repr=False)
    #: The probe's actuator names (or ``actuator[<i>]``) and where they came from.
    probe_actuators: list[str] = field(default_factory=list)
    probe_actuator_source: str = ""
    #: The normalization's drift per checkpoint (:func:`obs_normalization`).
    obs_norm: dict[str, Any] = field(default_factory=dict, repr=False)
    #: The edges the outside-band counts read: the run's own band, else a reference (``band_edges_source`` says).
    band_edges: dict[str, float] = field(default_factory=dict)
    band_edges_source: str | None = None
    checkpoint_steps: dict[str, int | None] = field(default_factory=dict)
    saved_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    policy_std: dict[str, Any] = field(default_factory=dict)
    plant: dict[str, Any] = field(default_factory=dict)
    actuators: list[str] | None = None
    actuator_source: str = ""
    #: ``policy_probe.npz``'s per-rollout arrays (:func:`read_rollout_shares`; never serialised whole), why they are
    #: absent, and the actuators they are labelled with (names, else ``actuator[<index>]``) and where those came from.
    rollout_shares: dict[str, np.ndarray] | None = field(default=None, repr=False)
    rollout_why: str | None = None
    rollout_actuators: list[str] = field(default_factory=list)
    rollout_actuator_source: str = ""
    #: ``diagnostics.npz``'s per-actuator saturated shares (:func:`read_training_saturation`), why they are absent,
    #: and the actuators they are labelled with.
    training_saturation: dict[str, np.ndarray] | None = field(default=None, repr=False)
    training_saturation_why: str | None = None
    training_saturation_actuators: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    #: Per evaluation, its full-horizon rows of eval_episodes.csv (kept for the band counts and the gait ledger; never
    #: serialised).
    fh_rows: list[list[Mapping[str, str]]] = field(default_factory=list, repr=False)
    #: Whether the ledger records each episode's full horizon (``full_horizon`` or ``cause``), and its header: both
    #: as :func:`_full_horizon_rows` and the reader returned them (the gait ledger reads them; never serialised).
    fh_known: bool = False
    ledger_header: list[str] = field(default_factory=list, repr=False)
    #: The stage's name (``stage_config.json``'s ``name``), when recorded.
    stage_name: str | None = None
    #: The gait ledger's block (:func:`gait_ledger`), filled by :func:`load_run_history` (:func:`ledger_of` reads it).
    gait_ledger: dict[str, Any] = field(default_factory=dict, repr=False)
    robot_health: list[dict[str, Any]] = field(default_factory=list, repr=False)

    @property
    def band_active(self) -> bool:
        """True when the run's reward pays the fore-aft CoP band (``stance_cop_band_weight`` above 0)."""
        weight = (self.band or {}).get(f"{BAND_PREFIX}weight", math.nan)
        return math.isfinite(weight) and weight > 0.0

    @property
    def steps(self) -> np.ndarray:
        """The evaluation steps."""
        return np.asarray(self.evaluations.get("timesteps", np.zeros(0, dtype=np.int64)))

    @property
    def last_step(self) -> int:
        """The latest step this run's files show: an evaluation, a training episode, a checkpoint, progress.json or a
        judged checkpoint."""
        candidates = [int(self.steps[-1])] if self.steps.size else []
        if self.training is not None:
            candidates.append(int(self.training["window_end"][-1]))
        candidates += [step for step in self.checkpoint_steps.values() if isinstance(step, int)]
        candidates += [c["timesteps"] for c in self.saved_checkpoints if isinstance(c.get("timesteps"), int)]
        if self.progress_timesteps is not None:
            candidates.append(self.progress_timesteps)
        if self.rollout_shares is not None and self.rollout_shares["timesteps"].size:
            candidates.append(int(self.rollout_shares["timesteps"].max()))
        candidates += [p["timesteps"] for p in (self.k3 or {}).get("checkpoints", []) if p.get("timesteps") is not None]
        return max(candidates) if candidates else 0

    @property
    def final_step(self) -> int | None:
        """The final checkpoint's step, else the step ``progress.json`` recorded once the stage ended."""
        if self.checkpoint_steps.get("final") is not None:
            return self.checkpoint_steps["final"]
        if self.status == "ended":
            return self.progress_timesteps
        return None

    @property
    def episodes_per_evaluation(self) -> list[int]:
        """The evaluation sizes seen, sorted."""
        episodes = self.series("episodes")
        return [] if episodes is None else sorted({int(n) for n in episodes if math.isfinite(n)})

    def column(self, column: str, stat: str = "mean") -> np.ndarray | None:
        """One reduced statistic of a column, or ``None`` when the column is absent."""
        entry = self.evaluations.get("columns", {}).get(column)
        return None if entry is None else entry[stat]

    def series(self, name: str) -> np.ndarray | None:
        """A per-evaluation count (``clean``, ``falls``, ...), or ``None`` when absent."""
        value = self.evaluations.get(name)
        return None if value is None else np.asarray(value, dtype=float)


def set_band_edges(run: RunHistory, edges: Mapping[str, float], source: str) -> None:
    """Count *run*'s full-horizon episodes outside *edges* (``lower``, ``upper``, ``pad_lower``, ``pad_upper``)."""
    for key, *_ in BAND_COUNTS:
        run.evaluations.pop(key, None)
    run.band_edges = {name: float(value) for name, value in edges.items() if math.isfinite(value)}
    run.band_edges_source = source if run.band_edges else None
    if run.band_edges and run.fh_rows:
        counts = band_counts(run.fh_rows, run.feet, run.band_edges)
        for key, suffix, *_ in BAND_COUNTS:
            if key in counts and any(run.column(f"{foot}_{suffix}") is not None for foot in run.feet):
                run.evaluations[key] = counts[key]


def reference_band(runs: Sequence[RunHistory]) -> dict[str, float] | None:
    """The band edges every run that pays the band shares, or ``None`` (none pays it, or they differ)."""
    found = {tuple(sorted(_edges(run.band).items())) for run in runs if run.band_active and _edges(run.band)}
    return dict(found.pop()) if len(found) == 1 else None


def apply_reference_band(runs: Sequence[RunHistory], edges: Mapping[str, float] | None = None) -> None:
    """Give each run without band edges of its own the *edges* (default: :func:`reference_band`) to count against."""
    edges = dict(edges) if edges is not None else reference_band(runs)
    if not edges:
        return
    text = ", ".join(f"{name} {value:+g}" for name, value in edges.items())
    for run in runs:
        if not run.band_edges:
            set_band_edges(run, edges, f"reference edges ({text}); this run does not pay the band")


def _robot_rows(run: RunHistory, path: Path, identity: str) -> Iterable[tuple[int, str, dict[str, Any]]]:
    """Stream one optional ledger in evaluation order. A broken file leaves the others readable."""
    filename = path.name
    if not path.is_file():
        return
    run.files[filename] = True
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                step = int(row["timesteps"])
                if not row.get(identity) or not (row.get("episode") or "").isdigit():
                    raise ValueError(f"Missing {identity} or invalid episode at step {step}")
                yield step, filename, row
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        run.errors.append(f"{filename}: {exc}")


def _robot_health_history(run: RunHistory, training: Path) -> list[dict[str, Any]]:
    """Join the optional ledgers by timestep, keeping one evaluation in memory even across a v1 resume."""
    if run.model_id is not None and run.model_id.embodiment != "robot":
        return []
    from ..robot_eval import (
        ROBOT_JOINT_FILENAME,
        ROBOT_LEDGER_FILENAME,
        ROBOT_PART_FILENAME,
        ROBOT_POWER_FILENAME,
        summarize_panel,
    )

    files = {
        ROBOT_LEDGER_FILENAME: "actuator",
        ROBOT_JOINT_FILENAME: "joint",
        ROBOT_PART_FILENAME: "part",
        ROBOT_POWER_FILENAME: "power_status",
    }
    if not any((training / name).is_file() for name in files):
        return []
    counts = {int(step): int(n) for step, n in zip(run.steps, run.evaluations.get("episodes", []))}
    panels: dict[int, list[dict[str, Any]]] = {}
    streams = (_robot_rows(run, training / name, identity) for name, identity in files.items())
    merged = heapq.merge(*streams, key=lambda item: item[0])
    for step, group in groupby(merged, key=lambda item: item[0]):
        # A resumed run can change the hardware references. Keep legacy rows
        # unbound and never pool estimates from distinct profiles, even when
        # ledgers disagree at the same step (e.g. a partial checkpoint flush).
        profiles: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for _, name, row in group:
            digest = row.get("hardware_digest") or ""
            if digest not in profiles:
                profiles[digest] = {filename: [] for filename in files}
            profiles[digest][name].append(row)
        panels[step] = []
        for records in profiles.values():
            count = counts.get(step) or len({r["episode"] for rows in records.values() for r in rows})
            try:
                panel = summarize_panel(
                    records[ROBOT_LEDGER_FILENAME],
                    episodes=count,
                    joints=records[ROBOT_JOINT_FILENAME],
                    parts=records[ROBOT_PART_FILENAME],
                    power=records[ROBOT_POWER_FILENAME],
                )
            except (KeyError, TypeError, ValueError) as exc:
                run.errors.append(f"Robot evaluation at {step}: {exc}")
                # A damaged drive row must not hide valid readings from the other ledgers.
                panel = summarize_panel(
                    [],
                    episodes=count,
                    joints=records[ROBOT_JOINT_FILENAME],
                    parts=records[ROBOT_PART_FILENAME],
                    power=records[ROBOT_POWER_FILENAME],
                )
            panels[step].append(panel)
    for step in counts.keys() - panels.keys():
        panels[step] = [summarize_panel([], episodes=counts[step])]
    return [{"timesteps": step, **panel} for step in sorted(panels) for panel in panels[step]]


def load_run_history(
    stage_dir: "str | Path",
    *,
    label: str | None = None,
    group: str | None = None,
    read_std: bool = True,
    training_window: int = TRAINING_WINDOW_TIMESTEPS,
    judged: "str | Path | None" = None,
    gait_evaluations: int = GAIT_LEDGER_EVALUATIONS,
) -> RunHistory:
    """Read and reduce one stage directory's files; a missing file or column is recorded as absent, never raised.

    *judged*: a directory of the run's judge files (``judge_<steps>.json``, ``judge_final.json``), read for K3's
    inputs (:func:`read_judge_k3`), drawn as a readout of the stance5 replication judge's K3 criterion on the outcomes
    page.  *gait_evaluations*: how many of the last evaluations the gait ledger's lines pool (:func:`gait_ledger`).
    """
    stage = Path(stage_dir)
    layout = StageLayout(stage)
    run = RunHistory(
        stage_dir=stage, label=label or RunLayout.for_stage(stage.resolve()).run_dir.name or stage.name, group=group
    )
    names = (
        EVAL_EPISODES_FILENAME,
        TRAIN_EPISODES_FILENAME,
        STAGE_CONFIG_FILENAME,
        PROGRESS_FILENAME,
        PLANT_IDENTITY_FILENAME,
    )
    run.files = {name: layout.file(name).is_file() for name in names}
    run.files[f"{layout.checkpoints.name}/"] = layout.checkpoints.is_dir()
    run.absent += [name for name, present in run.files.items() if not present]

    record = read_json_object(layout.file(STAGE_CONFIG_FILENAME)) or {}
    progress = read_json_object(layout.file(PROGRESS_FILENAME)) or {}
    species, embodiment = record.get("species", progress.get("species")), record.get("embodiment")
    embodiment = embodiment if embodiment is not None else progress.get("embodiment")
    if isinstance(species, str) and isinstance(embodiment, str):
        run.model_id = ModelId(species, embodiment)
        try:
            from ..species_names import model_display_name

            run.model_display = model_display_name(run.model_id)
        except Exception:  # noqa: BLE001 - a display name only
            run.model_display = f"{species} ({embodiment})"
    run_block: Mapping[str, Any] = record["run"] if isinstance(record.get("run"), Mapping) else {}
    seed = run_block.get("seed", progress.get("seed"))
    run.seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else None
    run_id = progress.get("run_id") or run_block.get("label")
    run.run_id = run_id if isinstance(run_id, str) else None
    run.status = progress.get("status") if isinstance(progress.get("status"), str) else None
    timesteps = progress.get("timesteps")
    run.progress_timesteps = timesteps if isinstance(timesteps, int) and not isinstance(timesteps, bool) else None
    written = progress.get("written_at")
    run.progress_written_at = written if isinstance(written, str) else None
    run.bars = _bars(record)
    from ..curriculum.gate_schema import RENAMED_CURRICULUM_KEYS, renamed_curriculum_key_message

    # A [curriculum] key decision D-D82 renamed (its third change, R3) is never read as its replacement, so its bar
    # is absent, and the page says why (the block read as _bars reads it).
    recorded_curriculum = record.get("curriculum")
    recorded_keys = set(recorded_curriculum) if isinstance(recorded_curriculum, Mapping) else set()
    run.absent += [
        f"stage_config.json: {renamed_curriculum_key_message(key)}"
        for key in sorted(recorded_keys & set(RENAMED_CURRICULUM_KEYS))
    ]
    run.band = _band(record)
    run.head_target = _head_target(record)
    stage_name = record.get("name")
    run.stage_name = stage_name if isinstance(stage_name, str) and stage_name.strip() else None
    if not record:
        run.absent.append("stage_config.json: no bars or band recorded")

    table = _read_csv(layout.file(EVAL_EPISODES_FILENAME))
    if table is not None:
        header, rows = table
        run.feet = foot_labels(header)
        run.hip_roll_feet = hip_roll_labels(header)
        run.lr = lr_columns(header)
        run.evaluations = reduce_evaluations(header, rows, bars=run.bars)
        run.posture_unmeasured = unmeasured_posture_columns(header, rows)
        run.body_unmeasured = unmeasured_body_columns(header, rows)
        _, _, run.fh_rows, _, run.fh_known = _full_horizon_rows(header, rows)
        run.ledger_header = list(header)
        if not body_columns(header):
            run.absent.append(
                f"{EVAL_EPISODES_FILENAME}: the body columns (commands, tail and body posture, energy, drift and slip, "
                "joint stops, centre of mass and momentum, base wrenches, head rate): an older ledger, or a model "
                "whose evaluation runs no recorder"
            )
        elif run.body_unmeasured:
            run.absent.append(
                f"{EVAL_EPISODES_FILENAME}: {len(run.body_unmeasured)} body columns are nan on every episode "
                f"({BODY_UNMEASURED_REASON}): {', '.join(run.body_unmeasured)}"
            )
        run.absent += [
            f"{EVAL_EPISODES_FILENAME}: column {column}"
            for column in expected_columns(run.feet or run.hip_roll_feet or ["r", "l"])
            if column not in header
        ]
        for prefix in _lr_prefixes(run.lr):
            run.absent += [
                f"{EVAL_EPISODES_FILENAME}: {_lr_label(prefix)}left-minus-right {joint} (leg_q_*_minus_*_{joint}_deg)"
                for joint in LR_JOINTS
                if prefix + joint not in run.lr
            ]
            if prefix + "hip_roll" not in run.lr:
                run.absent.append(
                    f"{EVAL_EPISODES_FILENAME}: {_lr_label(prefix)}left-minus-right hip roll "
                    "(no <left>/<right>_hip_roll_mean_deg)"
                )
        run.absent += [
            f"{EVAL_EPISODES_FILENAME}: column {column} is nan on every episode ({POSTURE_UNMEASURED_REASON})"
            for column in run.posture_unmeasured
        ]
        if not run.steps.size:
            run.absent.append(f"{EVAL_EPISODES_FILENAME}: no row with a timesteps value")
    elif run.files[EVAL_EPISODES_FILENAME]:
        run.errors.append(f"{EVAL_EPISODES_FILENAME} could not be read")
    if _edges(run.band):
        state = "paid" if run.band_active else "not paid: weight 0"
        set_band_edges(run, _edges(run.band), f"the run's own band ({STAGE_CONFIG_FILENAME}; {state})")
    saturated = run.series("saturated")
    if saturated is not None:
        episodes = run.series("episodes")
        run.saturation = saturation_alarms(
            run.steps.tolist(), saturated.tolist(), episodes=None if episodes is None else episodes.tolist()
        )
        if run.evaluations.get("saturation_source") == SETTLED_FRACTION_COLUMN:
            run.saturation["rule"] = run.saturation["rule"].replace(
                f"list {SATURATION_REASON} in screen_v2_reasons",
                f"have {SETTLED_FRACTION_COLUMN} > {REPORT_SATURATION_BAR:g} (no screen on this stage: the "
                "report window after the reset transient, eval_diagnostics.REPORT_SETTLE_S)",
            )
            run.saturation["source"] = SETTLED_FRACTION_COLUMN
        name_alarms(run)
    else:
        run.saturation = {"computed": False, "why": f"no screen_v2_reasons or {SETTLED_FRACTION_COLUMN} column"}

    table = _read_csv(layout.file(TRAIN_EPISODES_FILENAME))
    if table is not None:
        run.training = reduce_training(*table, window=training_window)
        if run.training is None:
            run.absent.append(f"{TRAIN_EPISODES_FILENAME}: no timesteps/cause rows")

    run.saved_checkpoints = [
        {key: value for key, value in entry.items() if key != "path"}
        for entry in list_checkpoints(layout.checkpoints, progress=progress)
    ]
    for entry in run.saved_checkpoints:
        if entry["kind"] != "periodic":
            run.checkpoint_steps.setdefault(entry["kind"], entry["timesteps"])
    run.plant = plant_check(stage, run.model_id, record)
    if read_std:
        run.policy_std = read_policy_std(layout.checkpoints, progress=progress)
        if run.policy_std.get("skipped"):
            run.absent.append(f"policy std: {run.policy_std['skipped']}")
        run.errors += run.policy_std.get("errors", [])
        widths = {len(entry["std"]) for entry in run.policy_std["checkpoints"]}
        if len(widths) == 1:
            run.actuators, run.actuator_source = actuator_names(run.model_id, widths.pop(), plant=run.plant)
        elif widths:
            run.actuator_source = f"checkpoints of different widths {sorted(widths)}"
    else:
        run.policy_std = {"available": 0, "read": 0, "checkpoints": [], "skipped": "not requested", "errors": []}
    probe = layout.file(POLICY_PROBE_FILENAME)
    if not probe.is_file():
        run.rollout_why = f"no {POLICY_PROBE_FILENAME}"
    else:
        try:
            run.rollout_shares = read_rollout_shares(probe)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is an absent series
            run.errors.append(f"{POLICY_PROBE_FILENAME}: {type(exc).__name__}: {exc}")
            run.rollout_why = f"{POLICY_PROBE_FILENAME} could not be read"
        else:
            if run.rollout_shares is None:
                run.rollout_why = f"{POLICY_PROBE_FILENAME} has no rollout_* arrays (written before them)"
    if probe.is_file():
        try:
            run.probe = read_probe_series(probe)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is an absent series
            run.errors.append(f"{POLICY_PROBE_FILENAME} (std and statistics): {type(exc).__name__}: {exc}")
    if run.probe is not None and "std" in run.probe and run.probe["std"].ndim == 2:
        width = int(run.probe["std"].shape[1])
        if run.actuators is not None and len(run.actuators) == width:
            run.probe_actuators, run.probe_actuator_source = list(run.actuators), run.actuator_source
        else:
            found, run.probe_actuator_source = actuator_names(run.model_id, width, plant=run.plant)
            run.probe_actuators = found or [f"actuator[{i}]" for i in range(width)]
    if run.rollout_shares is not None:
        width = int(run.rollout_shares[ROLLOUT_ARRAYS[0]].shape[1])
        if run.actuators is not None and len(run.actuators) == width:
            labels, run.rollout_actuator_source = list(run.actuators), run.actuator_source
        else:
            found, run.rollout_actuator_source = actuator_names(run.model_id, width, plant=run.plant)
            labels = found or []
        run.rollout_actuators = labels if labels else [f"actuator[{i}]" for i in range(width)]
    else:
        run.absent.append(f"rollout clip shares: {run.rollout_why}")
    diagnostics = layout.file(DIAGNOSTICS_FILENAME)
    if not diagnostics.is_file():
        run.training_saturation_why = f"no {DIAGNOSTICS_FILENAME}"
    else:
        try:
            run.training_saturation = read_training_saturation(diagnostics)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is an absent series
            run.errors.append(f"{DIAGNOSTICS_FILENAME}: {type(exc).__name__}: {exc}")
            run.training_saturation_why = f"{DIAGNOSTICS_FILENAME} could not be read"
        else:
            if run.training_saturation is None:
                run.training_saturation_why = (
                    f"{DIAGNOSTICS_FILENAME} has no per-actuator saturated shares (written before them)"
                )
    if run.training_saturation is not None:
        width = int(run.training_saturation[DIAGNOSTICS_SHARES["training_saturated"][0]].shape[1])
        if run.actuators is not None and len(run.actuators) == width:
            labels = list(run.actuators)
        else:
            labels = actuator_names(run.model_id, width, plant=run.plant)[0] or []
        run.training_saturation_actuators = labels if labels else [f"actuator[{i}]" for i in range(width)]
    else:
        run.absent.append(f"training saturation shares: {run.training_saturation_why}")
    checkpoints: Mapping[str, Any] = progress["checkpoints"] if isinstance(progress.get("checkpoints"), Mapping) else {}
    for kind in ("robust_best", "best"):
        step = checkpoints.get(f"{kind}_model_timesteps")
        if run.checkpoint_steps.get(kind) is None and isinstance(step, int) and not isinstance(step, bool):
            run.checkpoint_steps[kind] = step
    if judged is not None:
        run.k3 = read_judge_k3(Path(judged), seed=run.seed, final_step=run.final_step)
        if run.k3.get("why"):
            run.errors.append(f"judge K3: {run.k3['why']}")
    try:
        run.obs_norm = obs_normalization(
            layout.checkpoints, final_step=run.final_step, probe=run.probe, model_id=run.model_id
        )
    except Exception as exc:  # noqa: BLE001 - a report must not fail on one page's input
        run.obs_norm = {"checkpoints": [], "probe": None, "errors": [f"{type(exc).__name__}: {exc}"]}
    run.errors += [f"normalization: {error}" for error in run.obs_norm.get("errors", [])]
    if run.obs_norm.get("why"):
        run.absent.append(f"normalization drift: {run.obs_norm['why']}")
    run.gait_ledger = _safe_gait_ledger(run, gait_evaluations)
    run.robot_health = _robot_health_history(run, layout.training)
    return run


def name_alarms(run: RunHistory) -> None:
    """Label each of *run*'s alarms with the actuators its flagged evaluations' flagged episodes name.

    Each ``run.saturation["runs"]`` entry gets ``actuators`` (the
    :func:`named_actuator` counts over its evaluations, most first) and
    ``named`` (:func:`most_named`: the actuator, over its signs); nothing when
    the ledger records no ``saturated_actuator``.
    """
    named = run.evaluations.get("flagged_actuators")
    if named is None:
        return
    for entry in run.saturation.get("runs", []):
        inside = [counts for step, counts in zip(run.steps.tolist(), named) if entry["from"] <= step <= entry["to"]]
        entry["actuators"] = tally(inside)
        entry["named"] = most_named(entry["actuators"])


# ---------------------------------------------------------------------------------------------- judge K3


def _whole(value: Any) -> int | None:
    """*value* as a whole number (an int, not a bool), else ``None``."""
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _judge_point(path: Path, *, seed: int | None, final_step: int | None) -> tuple[dict[str, Any] | None, str]:
    """One judge file's K3 inputs, or ``(None, why it is not read)``."""
    match = _JUDGE_FILE.match(path.name)
    assert match is not None
    record = read_json_object(path)
    if record is None:
        return None, "unreadable (not a JSON object)"
    schema = record.get("schema")
    if schema not in K3_JUDGE_SCHEMAS:
        return None, f"judge schema {schema!r}: its K3 is not the one drawn here (read: {', '.join(K3_JUDGE_SCHEMAS)})"
    if record.get("mode", "full") != "full" or record.get("smoke") is True or record.get("noise_run") is False:
        return None, f"not a full noise run (mode {record.get('mode')!r}, smoke {record.get('smoke')!r})"
    judged_seed = _whole(record.get("seed"))
    if seed is not None and judged_seed is not None and judged_seed != seed:
        return None, f"judged seed {judged_seed}, not the run's {seed}"
    blocks = {}
    issues: list[str] = []
    for name, key in (("joint", "noise_matched_control_joint"), ("own", "noise_matched_own")):
        block = record.get(key)
        falls = _whole(block.get("falls")) if isinstance(block, Mapping) else None
        episodes = _whole(block.get("n")) if isinstance(block, Mapping) else None
        if falls is None or episodes is None or not isinstance(block, Mapping):
            return None, f"no {key} falls and n"
        blocks[name] = (falls, episodes)
        issue = _k3_panel_issue(block, falls)
        if issue:
            issues.append(f"{key}: {issue}")
    slot = match.group("slot")
    steps: int | None
    if slot == "final":
        checks = record.get("checks")
        recorded = _whole(checks.get("checkpoint_num_timesteps")) if isinstance(checks, Mapping) else None
        steps = recorded if recorded is not None else final_step
    else:
        steps = int(slot)
    k3_slot = slot == "final" or steps == K3_SLOT_STEPS
    (joint, joint_n), (own, own_n) = blocks["joint"], blocks["own"]
    point: dict[str, Any] = {
        "file": path.name,
        "schema": schema,
        "judge": K3_JUDGE_SCHEMAS[schema],
        "slot": slot,
        "timesteps": steps,
        "k3_slot": k3_slot,
        "joint_falls": joint,
        "joint_episodes": joint_n,
        "own_falls": own,
        "own_episodes": own_n,
        # exp(log_std) of the judged checkpoint, the own-sigma test's noise: the leg std at this point, exactly.
        "own_sigma": _number_list(_mapping(record.get("noise_matched_own")).get("sigma_vector")),
    }
    if issues:
        point["panel_issues"] = issues
    if k3_slot and issues:  # K3's bars are set on its 20 episodes on spawns 3042-3061, as the scorers require
        point["joint_within_bar"] = point["own_within_bar"] = None
        point["within_bar_withheld"] = "; ".join(issues)
    elif k3_slot:
        point["joint_within_bar"] = joint <= K3_JOINT_MAX_FALLS
        point["own_within_bar"] = own <= K3_OWN_MAX_FALLS
    return point, ""


def _k3_panel_issue(block: Mapping[str, Any], falls: int) -> str:
    """Why a judge's noise panel is not the one K3's bars are set on, as the scorers check it, else ``""``.

    :data:`K3_EPISODES` episodes (``n``) on :data:`K3_SPAWNS` (the panel's ``seeds`` range, where recorded), and,
    where the panel lists its episodes (``episodes_detail``), those spawns in order with ``falls`` the count of
    episodes short of the horizon (``reached_horizon`` false: the scorers' own count).
    """
    episodes = _whole(block.get("n"))
    if episodes != K3_EPISODES:
        return f"n {episodes}, not K3's {K3_EPISODES}"
    seeds = block.get("seeds")
    if seeds is not None and (not isinstance(seeds, list) or tuple(seeds) != K3_SPAWNS):
        return f"spawns {seeds!r}, not K3's {K3_SPAWNS[0]}-{K3_SPAWNS[1]}"
    detail = block.get("episodes_detail")
    if isinstance(detail, list):
        rows = [row for row in detail if isinstance(row, Mapping)]
        if len(rows) != len(detail) or [row.get("seed") for row in rows] != list(range(K3_SPAWNS[0], K3_SPAWNS[1] + 1)):
            return f"its episodes are not spawns {K3_SPAWNS[0]}-{K3_SPAWNS[1]} in order"
        short = sum(1 for row in rows if not row.get("reached_horizon"))
        if short != falls:
            return f"falls {falls}, but {short} of its episodes stop short of the horizon"
    return ""


def read_judge_k3(directory: Path, *, seed: int | None = None, final_step: int | None = None) -> dict[str, Any]:
    """K3's inputs from *directory*'s judge files, read against the stance5 replication judge's K3: a readout.

    One point per ``judge_<steps>.json`` and ``judge_final.json`` (the judge's
    files per judged checkpoint; its other panels, ``judge_best.json``,
    ``judge_quick_<steps>.json`` and the like, are listed as not read): the
    joint-space noise falls (``noise_matched_control_joint``: ``falls`` of
    ``n``) and the own-sigma falls (``noise_matched_own``).  The final slot
    sits at the judge's recorded ``checks.checkpoint_num_timesteps``, else at
    *final_step*.  A file of a judge whose K3 is not this one (a schema not
    in :data:`K3_JUDGE_SCHEMAS`), that is not a full noise run, records
    another seed than *seed*, or lacks the two blocks is skipped with the
    reason.  At K3's checkpoints (:data:`K3_SLOT_STEPS` and the final) each
    test says whether it is within its bar (:data:`K3_JOINT_MAX_FALLS`,
    :data:`K3_OWN_MAX_FALLS`), withheld (``None``, with
    ``within_bar_withheld``) when either panel is not K3's 20 episodes on
    spawns 3042-3061 (:func:`_k3_panel_issue`): a readout of the criterion
    on the judge's own numbers; whether a run holds is the scorer's to say
    (its missing-file, refusal and run-handling rules are not applied here).
    """
    out: dict[str, Any] = {
        "source": str(directory),
        "criterion": K3_CRITERION,
        "criteria_file": K3_CRITERIA_FILE,
        "bars": {"joint_space_falls_max": K3_JOINT_MAX_FALLS, "own_sigma_falls_max": K3_OWN_MAX_FALLS},
        "episodes": K3_EPISODES,
        "k3_checkpoints": [K3_SLOT_STEPS, "final"],
        "readout": "the judge's recorded falls against K3's bars, never a verdict",
        "judge_schemas_accepted": dict(K3_JUDGE_SCHEMAS),
        "schemas": [],
        "checkpoints": [],
        "skipped": [],
        "not_read": [],
    }
    if not directory.is_dir():
        out["why"] = f"no such directory: {directory}"
        return out
    points: list[dict[str, Any]] = []
    for path in sorted(directory.glob("judge_*.json")):
        if _JUDGE_FILE.match(path.name) is None:
            out["not_read"].append(path.name)
            continue
        try:
            point, why = _judge_point(path, seed=seed, final_step=final_step)
        except Exception as exc:  # noqa: BLE001 - a bad file costs its own point only
            point, why = None, f"{type(exc).__name__}: {exc}"
        if point is None:
            out["skipped"].append({"file": path.name, "why": why})
        else:
            points.append(point)
    points.sort(key=lambda p: (p["timesteps"] is None, p["timesteps"] or 0, p["file"]))
    out["checkpoints"] = points
    out["schemas"] = sorted({p["schema"] for p in points})
    sizes = sorted({p[key] for p in points for key in ("joint_episodes", "own_episodes")})
    if any(size != K3_EPISODES for size in sizes):
        out["note"] = f"K3's bars are set on {K3_EPISODES} episodes; these files hold {sizes}, read unchanged"
    if not points:
        out["why"] = f"no judge_<steps>.json or judge_final.json with both noise panels in {directory}"
    return out


def k3_point(run: "RunHistory", step: int) -> dict[str, Any] | None:
    """The judge's K3 point at exactly *step*, or ``None``."""
    return next((p for p in (run.k3 or {}).get("checkpoints", []) if p.get("timesteps") == step), None)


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


def gait_ledger_specs(header: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The gait ledger's metrics *header* holds, in page order, and the ones it lacks with why.

    Each metric: ``key``, ``kind`` (``signed``: a median with the episodes on each side; ``ratio``: right over left
    per episode; ``named``: the episodes by the actuator they name; ``plain``), ``columns``, ``unit`` and ``sign``.
    """
    present = set(header)
    specs: list[dict[str, Any]] = []
    absent: dict[str, str] = {}

    def add(key: str, kind: str, columns: Sequence[str], unit: str, sign: str = "") -> None:
        if all(column in present for column in columns):
            specs.append({"key": key, "kind": kind, "columns": list(columns), "unit": unit, "sign": sign})
        else:
            absent[key] = _GAIT_MISSING

    for column in (GAIT_YAW_COLUMN, GAIT_LATERAL_COLUMN):
        add(column, "signed", [column], *GAIT_SIGNED_COLUMNS[column])
    offsets = [column for column in lr_columns(header).values() if _LR_COLUMN.match(column)]
    for column in offsets:
        add(column, "signed", [column], "deg", "+ = the left joint's mean angle from home above the right's")
    if not offsets:
        absent["leg_q_<left>_minus_<right>_<joint>_deg"] = _GAIT_MISSING
    for suffix in GAIT_RATIO_FIELDS:
        labels = [column[: -len(suffix) - 1] for column in header if re.fullmatch(rf"[A-Za-z0-9]+_{suffix}", column)]
        pairs = hip_roll_pairs(labels)
        for left, right in pairs:
            add(f"{right}_over_{left}_{suffix}", "ratio", [f"{right}_{suffix}", f"{left}_{suffix}"], "ratio")
        if not pairs:
            absent[f"<right>_over_<left>_{suffix}"] = _GAIT_MISSING
    add(GAIT_ROLL_COLUMN, "signed", [GAIT_ROLL_COLUMN], *GAIT_SIGNED_COLUMNS[GAIT_ROLL_COLUMN])
    add(ACTUATOR_COLUMN, "named", [ACTUATOR_COLUMN], "episodes")
    add(ACTUATOR_FRACTION_COLUMN, "plain", [ACTUATOR_FRACTION_COLUMN], "share of window steps")
    stops = [column for column in header if column.endswith("_stop_share")]
    for column in stops:
        add(column, "plain", [column], "share of window substeps")
    if not stops:
        absent["<joint>_stop_share"] = _GAIT_MISSING
    add(GAIT_HEAD_RATE_COLUMN, "plain", [GAIT_HEAD_RATE_COLUMN], "deg/s")
    return specs, absent


def _gait_values(rows: Sequence[Mapping[str, str]], spec: Mapping[str, Any]) -> np.ndarray:
    """One value per row: the column's, or for a ratio right over left (NaN unless both are finite, left above 0)."""
    first = np.asarray([_number(row.get(spec["columns"][0])) for row in rows], dtype=float)
    if spec["kind"] != "ratio":
        return first
    left = np.asarray([_number(row.get(spec["columns"][1])) for row in rows], dtype=float)
    ok = np.isfinite(first) & np.isfinite(left) & (left > 0.0) & (first >= 0.0)
    out = np.full(first.shape, np.nan)
    np.divide(first, left, out=out, where=ok)
    return out


def _gait_stats(values: np.ndarray, kind: str) -> dict[str, Any]:
    """Median, minimum, maximum and n of the finite *values*; a signed metric's episodes on each side and its
    same-sign share (those with the median's sign, over n); a ratio's episodes with each side larger and its
    max/min (the median or its inverse, whichever is at least 1)."""
    finite = values[np.isfinite(values)]
    n = int(finite.size)
    median = float(np.median(finite)) if n else math.nan
    out: dict[str, Any] = {
        "n": n,
        "median": median,
        "min": float(finite.min()) if n else math.nan,
        "max": float(finite.max()) if n else math.nan,
    }
    if kind == "signed":
        negative, positive = int((finite < 0.0).sum()), int((finite > 0.0).sum())
        agree = positive if median > 0.0 else negative if median < 0.0 else 0
        out.update(negative=negative, positive=positive, same_sign=agree / n if n and median != 0.0 else math.nan)
    elif kind == "ratio":
        out.update(
            right_larger=int((finite > 1.0).sum()),
            left_larger=int((finite < 1.0).sum()),
            max_over_min=max(median, 1.0 / median) if median > 0.0 else math.nan,
        )
    return out


def _saturated_label(row: Mapping[str, str]) -> str:
    """:func:`named_actuator` without its sign: the actuator a row's saturated_actuator names, or why it names none
    (:data:`GAIT_NONE_SATURATED` when no actuator reached the bar, its fraction 0)."""
    label = named_actuator(row)
    if label == UNMEASURED_ACTUATOR and _number(row.get(ACTUATOR_FRACTION_COLUMN)) == 0.0:
        return GAIT_NONE_SATURATED
    return _label_parts(label)[0]


def _side_name(label: str) -> str:
    return _SIDE_NAMES.get(label, label)


def _agree(entry: Mapping[str, Any]) -> int:
    """A signed metric's episodes with its median's sign."""
    median = entry["median"]
    return int(entry["positive"] if median > 0.0 else entry["negative"] if median < 0.0 else 0)


def _met(steps: Sequence[int], ok: Sequence[bool]) -> tuple[int, int | None]:
    """How many evaluations meet a condition, and the first step of the unbroken run of them that ends at the last
    evaluation (``None`` when the last does not meet it)."""
    since: int | None = None
    for step, good in zip(steps, ok):
        since = (since if since is not None else int(step)) if good else None
    return int(sum(bool(good) for good in ok)), since


def _met_text(met: int, total: int, since: int | None, first: int) -> str:
    if since is None:
        return f"; met at {met} of {total} evaluations, not at the last"
    if since == first:
        return f"; met at every evaluation ({total})"
    return f"; met at {met} of {total} evaluations, every one since {_fmt_steps(since)}"


def _gait_flag(
    flag: str,
    group: str,
    metric: str,
    side: str | None,
    value: float,
    rule: str,
    ok: Sequence[bool],
    steps: list[int],
    leg: str | None = None,
) -> dict[str, Any]:
    """One flag: *side* in words (``right``, ``left``, ``right side down``), *leg* the foot label it names."""
    bar = GAIT_LEDGER_BARS[flag]
    fired = math.isfinite(value) and (value >= bar if flag == "VEER" else value > bar)
    met, since = _met(steps, ok)
    return {
        "id": flag,
        "group": group,
        "metric": metric,
        "side": side,
        "leg": leg,
        "value": value,
        "threshold": bar,
        "rule": rule,
        "bar": "a choice, set on three seeds and three hand-built walks; not validated",
        "fired": bool(fired),
        "evaluations_met": met,
        "met_since": since,
        "text": "",
    }


def _gait_flags(block: dict[str, Any], steps: list[int]) -> list[dict[str, Any]]:
    """The report-only flags the ledger's window supports, each with its value, bar and rule, fired or not."""
    metrics, trend = block["metrics"], block["trend"]
    flags: list[dict[str, Any]] = []

    def per(key: str, name: str) -> list[float]:
        return [float(v) for v in trend[key][name]]

    yaw = metrics.get(GAIT_YAW_COLUMN)
    if yaw is not None and math.isfinite(yaw["median"]) and yaw["median"] != 0.0:
        sign = math.copysign(1.0, yaw["median"])
        ok = [
            math.isfinite(s) and s >= GAIT_LEDGER_BARS["VEER"] and m * sign > 0
            for m, s in zip(per(GAIT_YAW_COLUMN, "median"), per(GAIT_YAW_COLUMN, "same_sign"))
        ]
        flags.append(
            _gait_flag(
                "VEER",
                "DIRECTION",
                GAIT_YAW_COLUMN,
                "right" if sign < 0 else "left",
                yaw["same_sign"],
                f"same-sign share of {GAIT_YAW_COLUMN} over the window's episodes >= {GAIT_LEDGER_BARS['VEER']:g}, "
                "only that half of the gait report's VEER bar: its turn-rate half (per 10 leg lengths, after the "
                "target) needs a leg length and the target split, which these files do not hold, so a consistent "
                "turn of any size fires it",
                ok,
                steps,
            )
        )
    for key, entry in metrics.items():
        if entry.get("kind") != "ratio" or not key.endswith(_body.LEG_WORK_FIELD):
            continue
        median = entry["median"]
        if not (math.isfinite(median) and median > 0.0):
            continue
        right, left = (column[: -len(_body.LEG_WORK_FIELD) - 1] for column in entry["columns"])
        larger = 1.0 if median >= 1.0 else -1.0
        ok = [
            math.isfinite(m) and m > 0.0 and max(m, 1.0 / m) > GAIT_LEDGER_BARS["ASYMMETRY"] and (m - 1.0) * larger > 0
            for m in per(key, "median")
        ]
        leg = right if larger > 0 else left
        flags.append(
            _gait_flag(
                "ASYMMETRY",
                "ASYMMETRY",
                key,
                _side_name(leg),
                entry["max_over_min"],
                f"max/min of the median per-episode {right}/{left} {_body.LEG_WORK_FIELD} > "
                f"{GAIT_LEDGER_BARS['ASYMMETRY']:g}: a proxy for the gait report's POWER bar, which is set on the sum "
                "of per-actuator medians of mean |power| over hip pitch, hip roll, knee and ankle on a rolled panel; "
                f"the ledger's <foot>_{_body.LEG_WORK_FIELD} sums |power| dt of every actuator on the chain from the "
                "root to that foot over the window, so the two ratios need not agree",
                ok,
                steps,
                leg=leg,
            )
        )
    roll = metrics.get(GAIT_ROLL_COLUMN)
    if roll is not None and math.isfinite(roll["median"]):
        sign = 1.0 if roll["median"] >= 0.0 else -1.0
        ok = [
            math.isfinite(m) and abs(m) > GAIT_LEDGER_BARS["LEAN"] and m * sign > 0
            for m in per(GAIT_ROLL_COLUMN, "median")
        ]
        flags.append(
            _gait_flag(
                "LEAN",
                "POSTURE",
                GAIT_ROLL_COLUMN,
                "right side down" if sign > 0 else "left side down",
                abs(roll["median"]),
                f"|median {GAIT_ROLL_COLUMN}| > {GAIT_LEDGER_BARS['LEAN']:g} deg",
                ok,
                steps,
            )
        )
    stops = {
        key: entry for key, entry in metrics.items() if key.endswith("_stop_share") and math.isfinite(entry["median"])
    }
    rule = (
        f"median <joint>_stop_share > {GAIT_LEDGER_BARS['ON STOP']:g}: the gait report's ON STOP bar is on the share of "
        "steps with any substep on the stop, which is never below this share of substeps, so a substep share over the "
        "bar puts the step share over it too"
    )
    over = [key for key, entry in stops.items() if entry["median"] > GAIT_LEDGER_BARS["ON STOP"]]
    # None over the bar: the one with the largest median, ties broken by the largest single episode.
    for key in over or ([max(stops, key=lambda k: (stops[k]["median"], stops[k]["max"]))] if stops else []):
        ok = [math.isfinite(m) and m > GAIT_LEDGER_BARS["ON STOP"] for m in per(key, "median")]
        flags.append(_gait_flag("ON STOP", "POSTURE", key, None, stops[key]["median"], rule, ok, steps))
    return flags


def _gait_lines(block: dict[str, Any], run: RunHistory) -> list[str]:
    """The ledger's text lines: the window, each fired flag, the context numbers, what was not flagged or held."""
    metrics, window = block["metrics"], block["window"]
    steps = block["trend"]["timesteps"]
    total, first = len(steps), int(steps[0])
    survivors = (
        f" [survivors only, {window['full_horizon_episodes']} of {window['episodes']}]"
        if window["survivors_only"]
        else ""
    )
    species = run.model_id.species if run.model_id is not None else None
    other = "" if species == "tyrannosaurus_rex" else "; bar set on T. rex"
    lines = [f"GAIT LEDGER ({GAIT_LEDGER_NOTE})"]
    held = (
        f"last {window['evaluations']} evaluations, {window['from_timesteps']:,} to {window['to_timesteps']:,} steps: "
        f"{window['full_horizon_episodes']} full-horizon episodes of {window['episodes']}"
    )
    if window["evaluations"] < block["evaluations_requested"]:
        held += f" (the run has {window['evaluations']} evaluations, fewer than {block['evaluations_requested']})"
    if not window["full_horizon_known"]:
        held += "; the ledger records no full horizon, so every episode is read"
    lines.append(held + survivors)
    if not window["full_horizon_episodes"]:
        lines.append(
            f"no full-horizon episode in the last {window['evaluations']} evaluations: no window value and no flag "
            "(the trend still reads each earlier evaluation)"
        )
    quiet: list[str] = []
    for flag in block["flags"]:
        key, value = flag["metric"], flag["value"]
        entry = metrics[key]
        trend = _met_text(flag["evaluations_met"], total, flag["met_since"], first)
        if flag["id"] == "VEER":
            agree = entry["negative"] if flag["side"] == "right" else entry["positive"]
            text = (
                f"VEER: turns {flag['side']} in {agree} of {entry['n']} full-horizon episodes, median "
                f"{abs(entry['median']):.1f} deg {flag['side']} ({key} {entry['median']:+.1f} deg, + = left; same-sign "
                f"{value:.2f}; bar >= {flag['threshold']:g} on the same-sign share only, no turn-rate bar, a "
                f"choice{other}){trend}; {GAIT_YAW_CAVEAT}"
            )
            quiet_text = f"VEER (same-sign {value:.2f}; bar {flag['threshold']:g})"
        elif flag["id"] == "ASYMMETRY":
            right, left = (column[: -len(_body.LEG_WORK_FIELD) - 1] for column in entry["columns"])
            larger = flag["leg"]
            smaller = left if larger == right else right
            count = entry["right_larger"] if larger == right else entry["left_larger"]
            text = (
                f"ASYMMETRY: {_side_name(larger)} leg does {value:.2f}x the {_side_name(smaller)} leg's absolute "
                f"mechanical work, larger in {count} of {entry['n']} episodes ({right}/{left} "
                f"{_body.LEG_WORK_FIELD} {entry['median']:.2f}; bar max/min > {flag['threshold']:g}, a choice{other})"
                f"{trend}"
            )
            quiet_text = (
                f"ASYMMETRY ({right}/{left} {_body.LEG_WORK_FIELD} {entry['median']:.2f}; bar {flag['threshold']:g})"
            )
        elif flag["id"] == "LEAN":
            agree = entry["positive"] if entry["median"] > 0 else entry["negative"]
            text = (
                f"LEAN: pelvis rolled {value:.1f} deg, {flag['side']}, same sign in {agree} of {entry['n']} episodes "
                f"({key} {entry['median']:+.2f} deg, + = right side down; bar |median| > {flag['threshold']:g} deg, a "
                f"choice{other}){trend}"
            )
            quiet_text = f"LEAN ({key} {entry['median']:+.2f} deg; bar {flag['threshold']:g})"
        else:
            joint = key[: -len("_stop_share")]
            text = (
                f"ON STOP: {joint} on its joint stop on {100.0 * value:.1f}% of window substeps (median {key} "
                f"{value:.3f}; bar {flag['threshold']:g} on the share of steps, a choice{other}){trend}"
            )
            if value > 0.0:
                quiet_text = f"ON STOP (largest {key} {value:.3f}; bar {flag['threshold']:g})"
            elif entry["max"] > 0.0:
                quiet_text = (
                    f"ON STOP (every <joint>_stop_share median 0; largest in any one episode {key} "
                    f"{entry['max']:.3f}; bar {flag['threshold']:g})"
                )
            else:
                quiet_text = f"ON STOP (every <joint>_stop_share 0 over the window; bar {flag['threshold']:g})"
        flag["text"] = text + survivors
        if flag["fired"]:
            lines.append(flag["text"])
        else:
            quiet.append(quiet_text)
    yaw = metrics.get(GAIT_YAW_COLUMN)
    if yaw is not None and not any(flag["id"] == "VEER" and flag["fired"] for flag in block["flags"]):
        lines.append(
            f"context: {GAIT_YAW_COLUMN} median {yaw['median']:+.1f} deg (+ = left), right in {yaw['negative']} and "
            f"left in {yaw['positive']} of {yaw['n']}; {GAIT_YAW_CAVEAT}{survivors}"
        )
    lateral = metrics.get(GAIT_LATERAL_COLUMN)
    if lateral is not None:
        lines.append(
            f"context: {GAIT_LATERAL_COLUMN} median {lateral['median']:+.2f} m (+ = left), right in "
            f"{lateral['negative']} and left in {lateral['positive']} of {lateral['n']}; no bar{survivors}"
        )
    offsets = [(key, entry) for key, entry in metrics.items() if _LR_COLUMN.match(key)]
    if offsets:
        parts = [
            f"{key} {entry['median']:+.1f} (same sign in {_agree(entry)} of {entry['n']})" for key, entry in offsets
        ]
        lines.append(
            f"context: left minus right mean angle from home, deg (+ = left above right): {', '.join(parts)}; no "
            f"bar{survivors}"
        )
    for _key, entry in metrics.items():
        if entry.get("kind") != "ratio":
            continue
        right_col, left_col = entry["columns"]
        suffix = right_col.split("_", 1)[1]
        right, left = right_col[: -len(suffix) - 1], left_col[: -len(suffix) - 1]
        work = suffix == _body.LEG_WORK_FIELD
        values = [
            f"{entry[side]:,.0f} J" if work else f"{entry[side]:.3f} m" for side in ("right_median", "left_median")
        ]
        lines.append(
            f"context: {right}/{left} {suffix} {entry['median']:.2f} (medians {right_col} {values[0]}, {left_col} "
            f"{values[1]}; {right} larger in {entry['right_larger']} of {entry['n']})"
            + ("; its bar is ASYMMETRY's" if work else "; no bar")
            + survivors
        )
    roll = metrics.get(GAIT_ROLL_COLUMN)
    if roll is not None:
        lines.append(
            f"context: {GAIT_ROLL_COLUMN} median {roll['median']:+.2f} deg (+ = right side down), min {roll['min']:+.2f}, "
            f"max {roll['max']:+.2f}, of {roll['n']}{survivors}"
        )
    named = metrics.get(ACTUATOR_COLUMN)
    fraction = metrics.get(ACTUATOR_FRACTION_COLUMN)
    if named is not None or fraction is not None:
        text = "context: "
        if named is not None:
            top = named.get("most_named")
            ties = list(named.get("most_named_ties") or [])
            counts = named.get("named") or {}
            if top:
                text += (
                    f"{ACTUATOR_COLUMN} {' and '.join([top, *ties])} in {named['most_named_episodes']} "
                    f"{'each ' if ties else ''}of {named['episodes']} episodes"
                )
            elif counts and set(counts) == {NOT_RECORDED_ACTUATOR}:
                text += (
                    f"{ACTUATOR_COLUMN} not recorded ({ACTUATOR_FRACTION_COLUMN} empty or absent on all "
                    f"{named['episodes']} episodes)"
                )
            else:
                held_counts = "; ".join(f"{label} {count}" for label, count in counts.items()) or "no episode"
                text += f"{ACTUATOR_COLUMN} names no actuator in any of {named['episodes']} episodes: {held_counts}"
        if fraction is not None:
            text += "; " if named is not None else ""
            text += (
                f"{ACTUATOR_FRACTION_COLUMN} median {fraction['median']:.3f}, max {fraction['max']:.3f} (the named "
                f"actuator's share of window steps at |action| >= {SATURATION_ABS:g})"
            )
        bar = run.bars.get("max_actuator_saturation_fraction")
        text += (
            f"; no gait bar (the stage's screen bar max_actuator_saturation_fraction is {bar:g})"
            if bar is not None and math.isfinite(bar)
            else "; no bar"
        )
        lines.append(text + survivors)
    head = metrics.get(GAIT_HEAD_RATE_COLUMN)
    if head is not None:
        lines.append(f"context: {GAIT_HEAD_RATE_COLUMN} median {head['median']:.1f} deg/s; no bar{survivors}")
    if not block["flags_evaluated"]:
        if window["full_horizon_episodes"]:  # an empty window's own line already says so
            lines.append(f"Flags not evaluated: {block['flags_why']}")
    elif quiet:
        lines.append(f"Not flagged: {', '.join(quiet)}")
    if block["absent"]:
        lines.append("Absent: " + "; ".join(f"{key} ({why})" for key, why in block["absent"].items()))
    lines.append(f"Not in these files: {GAIT_LEDGER_NOT_SHOWN} (a rolled gait panel measures them)")
    return lines


def gait_ledger(run: RunHistory, *, evaluations: int = GAIT_LEDGER_EVALUATIONS) -> dict[str, Any]:
    """The run's gait ledger: the gait columns of ``eval_episodes.csv``, report only, as the JSON's ``gait_ledger``.

    Read from the evaluations :func:`load_run_history` already reduced (``RunHistory.fh_rows``: each evaluation's
    full-horizon episodes, the set every page reduces over): no other reader, no other horizon rule.  Over the last
    *evaluations* evaluations, pooled, and per evaluation (``trend``), each metric of :func:`gait_ledger_specs`:
    the signed window yaw (:data:`GAIT_YAW_COLUMN`, + left; measured from the settle step, so its magnitude
    includes target steering and the line leads with its same-sign share), the lateral displacement, the
    left-minus-right sagittal offsets, the right-over-left ratios of ``<foot>_leg_work_abs_j`` and ``<foot>_slip_m``
    (per episode, then the median), the pelvis roll (+ right side down), ``saturated_actuator`` and
    ``saturated_actuator_fraction``, each ``<joint>_stop_share`` and ``head_angular_rate_rms_dps``.  Report-only
    flags (:data:`GAIT_LEDGER_BARS`, each bar a choice) on a locomote stage only.  A column the ledger lacks is
    listed under ``absent`` with why; a run with no full-horizon evaluation episode gets ``computed: false`` and
    why, and a window with none (earlier evaluations had some) keeps the trend, with no window value or flag, and
    says so.  Nothing reads this back.
    """
    requested = max(1, int(evaluations))
    block: dict[str, Any] = {
        "report_only": GAIT_LEDGER_NOTE,
        "page": f"{GAIT_LEDGER_PAGE}.png",
        "source": f"{EVAL_EPISODES_FILENAME}: each evaluation's full-horizon episodes, as every page reduces them",
        "evaluations_requested": requested,
        "stage": run.stage_name,
        "computed": False,
        "why": None,
        "window": None,
        "metrics": {},
        "absent": {},
        "flags_evaluated": False,
        "flags_why": None,
        "flags": [],
        "lines": [],
        "trend": {},
        "caveats": {
            GAIT_YAW_COLUMN: f"{GAIT_YAW_COLUMN} is the root's unwrapped yaw at the episode end minus its yaw "
            f"at the settle step, + left (gait.body_telemetry): it includes any turn toward the task's target "
            f"and the tail of the start-up, so {GAIT_YAW_CAVEAT}"
        },
        "not_shown": GAIT_LEDGER_NOT_SHOWN,
    }
    steps = [int(step) for step in run.steps.tolist()]
    if not steps:
        held = run.files.get(EVAL_EPISODES_FILENAME)
        block["why"] = "no evaluation recorded" + ("" if held else f" (no {EVAL_EPISODES_FILENAME})")
    elif len(run.fh_rows) != len(steps):
        block["why"] = "the evaluations' full-horizon rows were not kept (a history not read by load_run_history)"
    elif not any(run.fh_rows):
        block["why"] = "no full-horizon evaluation episode: every evaluation episode ended early"
    if block["why"]:
        block["lines"] = [f"GAIT LEDGER ({GAIT_LEDGER_NOTE})", f"not computed: {block['why']}"]
        return block
    specs, absent = gait_ledger_specs(run.ledger_header)
    used = min(requested, len(steps))
    window_rows = [row for group in run.fh_rows[-used:] for row in group]
    episodes = run.series("episodes")
    known = run.fh_known
    total = int(np.nansum(episodes[-used:])) if episodes is not None else len(window_rows)
    block["window"] = {
        "evaluations": used,
        "from_timesteps": steps[-used],
        "to_timesteps": steps[-1],
        "evaluation_timesteps": steps[-used:],
        "episodes": total,
        "full_horizon_episodes": len(window_rows),
        "full_horizon_known": known,
        "survivors_only": bool(known and len(window_rows) < GAIT_SURVIVOR_SHARE * total),
    }
    trend: dict[str, Any] = {"timesteps": steps, "full_horizon_episodes": [len(group) for group in run.fh_rows]}
    for spec in specs:
        key, kind = spec["key"], spec["kind"]
        if kind == "named":
            if not window_rows:
                continue
            counts = tally([{_saturated_label(row): 1} for row in window_rows])
            ranked = [
                label
                for label in counts
                if label not in (GAIT_NONE_SATURATED, UNMEASURED_ACTUATOR, NOT_RECORDED_ACTUATOR)
            ]
            block["metrics"][key] = {
                "kind": kind,
                "columns": spec["columns"],
                "episodes": len(window_rows),
                "named": counts,
                "most_named": ranked[0] if ranked else None,
                "most_named_episodes": counts[ranked[0]] if ranked else 0,
                # Every other actuator named as often as the first (tally orders ties by name).
                "most_named_ties": [label for label in ranked[1:] if counts[label] == counts[ranked[0]]],
            }
            continue
        stats = [_gait_stats(_gait_values(group, spec), kind) for group in run.fh_rows]
        trend[key] = {name: [s[name] for s in stats] for name in stats[0] if name not in ("min", "max")}
        if not window_rows:
            continue  # the trend only: the lines say the window holds no full-horizon episode
        pooled = _gait_stats(_gait_values(window_rows, spec), kind)
        if not pooled["n"]:
            unmeasured = any(column in run.body_unmeasured for column in spec["columns"])
            absent[key] = (
                f"nan on every episode ({BODY_UNMEASURED_REASON})"
                if unmeasured
                else f"no finite value over the window's {len(window_rows)} full-horizon episodes"
            )
            continue
        pooled.update(kind=kind, unit=spec["unit"], sign=spec["sign"], columns=spec["columns"])
        if kind == "ratio":
            for side, column in zip(("right_median", "left_median"), spec["columns"]):
                values = np.asarray([_number(row.get(column)) for row in window_rows], dtype=float)
                pooled[side] = float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else math.nan
        block["metrics"][key] = pooled
    block["absent"] = absent
    block["trend"] = trend
    if not window_rows:
        block["flags_why"] = f"no full-horizon episode in the last {used} evaluations"
    elif run.stage_name is not None and run.stage_name not in GAIT_LEDGER_STAGES:
        block["flags_why"] = (
            f"the bars were set on walking ({', '.join(GAIT_LEDGER_STAGES)}), and this stage is {run.stage_name!r}"
        )
    else:
        block["flags_evaluated"] = True
        block["flags_why"] = None if run.stage_name is not None else "the stage records no name; read as walking"
        block["flags"] = _gait_flags(block, steps)
    block["computed"] = True
    block["lines"] = _gait_lines(block, run)
    return block


def _safe_gait_ledger(run: RunHistory, evaluations: int) -> dict[str, Any]:
    """:func:`gait_ledger`, or on any exception a not-computed block saying why (also listed in *run*'s errors): a
    report never fails on this block."""
    try:
        return gait_ledger(run, evaluations=evaluations)
    except Exception as exc:  # noqa: BLE001 - a report must not fail on one block's input
        why = f"{type(exc).__name__}: {exc}"
        run.errors.append(f"gait ledger: {why}")
        return {
            "report_only": GAIT_LEDGER_NOTE,
            "computed": False,
            "why": why,
            "lines": [f"GAIT LEDGER ({GAIT_LEDGER_NOTE})", f"not computed: {why}"],
        }


def ledger_of(run: RunHistory) -> dict[str, Any]:
    """*run*'s gait ledger block: the one :func:`load_run_history` computed, else computed now (guarded) at the
    default window."""
    if not run.gait_ledger:
        run.gait_ledger = _safe_gait_ledger(run, GAIT_LEDGER_EVALUATIONS)
    return run.gait_ledger


# ---------------------------------------------------------------------------------------------- marks


def resolve_marks(marks: Iterable["int | str"], runs: Sequence[RunHistory]) -> list[int]:
    """The marked steps, sorted: integers as given, and ``final`` as each run's final step (when it has one)."""
    steps: set[int] = set()
    for mark in marks:
        if isinstance(mark, str) and mark.strip().lower() == "final":
            steps.update(step for run in runs if (step := run.final_step) is not None)
        else:
            steps.add(int(mark))
    return sorted(steps)


# ---------------------------------------------------------------------------------------------- JSON


def _sig(value: Any) -> Any:
    """A JSON value: six significant digits, NaN and infinities as ``null``, arrays as lists."""
    if isinstance(value, np.ndarray):
        return [_sig(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_sig(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _sig(item) for key, item in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return float(f"{number:.6g}") if math.isfinite(number) else None
    return value


def _at(run: RunHistory, step: int) -> int | None:
    """The index of the evaluation at *step*, or ``None``."""
    hits = np.flatnonzero(run.steps == step)
    return int(hits[0]) if hits.size else None


#: The checkpoint table's per-evaluation counts, in column order.
TABLE_COUNTS: tuple[str, ...] = (
    "episodes",
    "full_horizon",
    "clean",
    "falls",
    "saturated",
    "max_sole_cop_fore_aft_over_bar",
    "foot_cop_outside_band",
    "sole_cop_outside_pad_band",
    "max_sole_tilt_deg_over_bar",
    "max_sole_corner_lift_m_over_bar",
)


def checkpoint_rows(run: RunHistory, marks: Sequence[int]) -> list[dict[str, Any]]:
    """The values at the marked steps, ``robust_best``, ``best`` and the last evaluation, one row each.

    A row reads the evaluation at exactly that step; a mark with no evaluation
    there (the final checkpoint, after the last evaluation) reads the last
    evaluation at or before it and says so.  The std columns read the
    checkpoint saved at that step when one was read.  ``flagged_actuators`` is
    the evaluation's flagged episodes by the actuator they name (where the
    ledger records it), so the finished models (``final``, ``best``,
    ``robust_best``) are read from their own evaluation's rows.
    """
    if not run.steps.size:
        return []
    final = run.final_step
    wanted: list[tuple[str, int, str]] = [
        (f"J {step:,}" + (" (final)" if step == final else ""), step, "final" if step == final else "periodic")
        for step in marks
        if step <= run.last_step
    ]
    for kind in ("robust_best", "best"):
        step = run.checkpoint_steps.get(kind)
        if isinstance(step, int):
            wanted.append((kind, step, kind))
    wanted.append(("last evaluation", int(run.steps[-1]), "periodic"))
    points = run.policy_std.get("checkpoints", [])
    rows = []
    for name, step, prefer in wanted:
        index = _at(run, step)
        note = ""
        if index is None:
            earlier = np.flatnonzero(run.steps <= step)
            if not earlier.size:
                continue
            index = int(earlier[-1])
            note = f"evaluation at {int(run.steps[index]):,} (none at this step)"
        row: dict[str, Any] = {"at": name, "timesteps": step, "evaluation_timesteps": int(run.steps[index])}
        if note:
            row["note"] = note
        for count in TABLE_COUNTS:
            series = run.series(count)
            if series is not None:
                row[count] = series[index]
        named = run.evaluations.get("flagged_actuators")
        if named is not None:
            row["flagged_actuators"] = named[index]
        for column in [
            f"{foot}_{suffix}"
            for foot in run.feet
            for suffix in ("foot_cop_fore_aft", "sole_cop_fore_aft", *FLOOR_SUFFIXES)
        ]:
            values = run.column(column)
            if values is not None:
                row[column] = values[index]
        for column in (
            "max_sole_cop_fore_aft",
            "max_sole_tilt_deg",
            "max_sole_corner_lift_m",
            ACTUATOR_FRACTION_COLUMN,
        ):
            for stat, suffix in (("mean", ""), ("max", "_worst")):
                values = run.column(column, stat)
                if values is not None:
                    row[f"{column}{suffix}"] = values[index]
        for column in ("actuator_force_frac_max", "com_fore_aft_mean_m", "floor_load_imbalance", *POSTURE_COLUMNS):
            values = run.column(column)
            if values is not None:
                row[column] = values[index]
        lowest = run.column("head_tip_height_min_m", "min")
        if lowest is not None:
            row["head_tip_height_min_m_worst"] = lowest[index]
        for key, column in run.lr.items():
            values = run.column(column)
            if values is not None:
                row[f"l_minus_r_{key}_deg" if key in LR_PAGE_JOINTS else f"{key}_deg"] = values[index]
        judged = k3_point(run, step)
        if judged is not None:
            row["judge_joint_falls"] = judged["joint_falls"]
            row["judge_own_falls"] = judged["own_falls"]
        for column in ("tail_tip_chord_mean_deg", "legs_work_abs_j"):
            values = run.column(column)
            if values is not None:
                row[column] = values[index]
        at_step = [point for point in points if point["timesteps"] == step]
        entry = next((point for point in at_step if point["kind"] == prefer), at_step[0] if at_step else None)
        if entry is not None and run.actuators:
            row["std_checkpoint"] = entry["name"]
            for i, name_ in enumerate(run.actuators):
                if any(key in name_ for key in KEY_ACTUATORS):
                    row[f"std_{_stem(name_)}"] = entry["std"][i]
        rows.append(row)
    return rows


def run_record(run: RunHistory, marks: Sequence[int]) -> dict[str, Any]:
    """One run's block of the JSON summary."""
    evaluations: dict[str, Any] = {key: value for key, value in run.evaluations.items() if key != "columns"}
    evaluations["columns"] = run.evaluations.get("columns", {})
    std = dict(run.policy_std)
    std["actuators"] = run.actuators
    std["actuator_names_source"] = run.actuator_source
    record: dict[str, Any] = _sig(
        {
            "label": run.label,
            "group": run.group,
            "stage_dir": str(run.stage_dir),
            "files": run.files,
            "model": ({**run.model_id.record(), "display": run.model_display} if run.model_id is not None else None),
            "seed": run.seed,
            "run_id": run.run_id,
            "status": run.status,
            "progress_timesteps": run.progress_timesteps,
            "progress_written_at": run.progress_written_at,
            "last_step": run.last_step,
            "final_step": run.final_step,
            "episodes_per_evaluation": run.episodes_per_evaluation,
            "bars": run.bars,
            "band": run.band,
            "band_active": run.band_active,
            "band_edges_counted": run.band_edges,
            "band_edges_source": run.band_edges_source,
            "feet": run.feet,
            "hip_roll_feet": run.hip_roll_feet,
            "head_clearance_target": run.head_target,
            "left_minus_right_columns": run.lr,
            "evaluations": evaluations,
            "training": run.training,
            "saturation": run.saturation,
            "checkpoint_steps": run.checkpoint_steps,
            "saved_checkpoints": run.saved_checkpoints,
            "plant": run.plant,
            "policy_std": std,
            "rollout_shares": rollout_summary(run),
            "training_saturation": training_saturation_summary(run),
            "checkpoint_table": checkpoint_rows(run, marks),
            "judge_k3": run.k3,
            "exploration": exploration_summary(run),
            "obs_normalization": _normalization_record(run),
            "gait_ledger": ledger_of(run),
            **({"robot_health": run.robot_health} if run.robot_health else {}),
            "body_unmeasured": run.body_unmeasured,
            "absent": run.absent,
            "errors": run.errors,
        }
    )
    return record


def _normalization_record(run: RunHistory) -> dict[str, Any]:
    """The JSON's ``obs_normalization``: every checkpoint's summary, the probe's check and the dense series' range
    (the per-update series stays in policy_probe.npz)."""
    record = {key: value for key, value in (run.obs_norm or {}).items() if key != "probe"}
    probe = (run.obs_norm or {}).get("probe")
    if probe is not None:
        dense = np.asarray(probe["shift_final_max"], dtype=float)
        steps = np.asarray(probe["timesteps"])
        record["probe"] = {
            **{key: value for key, value in probe.items() if key not in ("timesteps", "shift_final_max")},
            "updates": int(steps.size),
            "first_timesteps": int(steps[0]) if steps.size else None,
            "last_timesteps": int(steps[-1]) if steps.size else None,
            "shift_final_max_first": float(dense[0]) if dense.size else None,
        }
    return record


def summary(runs: Sequence[RunHistory], *, title: str, marks: Sequence["int | str"], smooth: int) -> dict[str, Any]:
    """The JSON summary (``mesozoic.training-history/v1``) of *runs*."""
    resolved = resolve_marks(marks, runs)
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "title": title,
        "report_only": "reads the stage directories only; nothing reads this file back",
        "marks": {"requested": [str(mark) for mark in marks], "resolved": resolved},
        "rules": {
            "counts": "episodes, full_horizon, falls (shorter than the horizon), clean and saturated over all the "
            "evaluation's episodes; clean and saturated over the episodes the screen judged",
            "columns": "each per-episode column's mean, std (ddof 0), min, max and n over the evaluation's "
            "full-horizon episodes",
            "floor_support": "Each foot's share of post-settle floor load and fraction of steps down. "
            "Imbalance is the absolute difference between the left and right sides' total load shares.",
            "over_bar": "<rail>_over_bar: the evaluation's full-horizon episodes whose own <rail> value (the episode's "
            "maximum over the feet; for the CoP rails the window mean of |CoP| with an unloaded step counted as 1) "
            "exceeds the stage's declared bar; <rail>_over_bar_fraction: that count over the full-horizon episodes "
            "that measured the rail",
            "outside_band": "foot_cop_outside_band (sole_cop_outside_pad_band): the evaluation's full-horizon "
            "episodes with either foot's window-mean whole-foot (pad) CoP outside the band's edges, an unloaded foot "
            "not counted; the edges are the run's own or, where it records none, the reference edges "
            "band_edges_source names",
            "saturation": saturation_alarms([], [])["rule"],
            "flagged_actuators": "per evaluation, the saturation-flagged episodes (as counted for saturated) by the "
            "actuator each names: eval_episodes.csv's saturated_actuator, the actuator with the largest fraction of "
            f"post-settle window steps at |action| >= {SATURATION_ABS:g} (the lowest index on a tie), with its sign: + "
            "when every one of its saturated steps was commanded positive, - when none was, +/- when both; "
            f"{UNMEASURED_ACTUATOR} an unmeasured window, {NOT_RECORDED_ACTUATOR} a row written before the column. "
            "Each alarm lists the counts over its flagged evaluations and names the actuator most of them name, counted "
            "over its signs (a named actuator before (unmeasured) and (not recorded), then the first by name, on a "
            "tie), with the sign most of its episodes carry (+/- on a tie)",
            "training_falls": f"train_episodes.csv episodes whose cause is not truncated, per window of "
            f"{TRAINING_WINDOW_TIMESTEPS:,} steps (k w, (k + 1) w]; the last window ends at its last episode",
            "rollout_shares": f"from {POLICY_PROBE_FILENAME}, per training rollout (the buffer the next PPO update "
            "trains on, read before it) and per actuator: action_clip_high_share and action_clip_low_share, the "
            "sampled actions above the action space's high bound and below its low one (env.step clips them; the "
            "buffer keeps them unclipped); action_saturated_share, the clipped sample at |action| >= "
            f"{SATURATION_ABS:g}; mu_beyond_high_share and mu_beyond_low_share, the policy's mean action at the same "
            "observations beyond each bound; mu_mean, mu_q50 and mu_q95, that mean's average, median and 95th "
            "percentile. Each actuator's peak share and its values at the last measured rollout; first_at_level, the "
            "first rollout whose share at either bound reaches level; named, the (actuator, bound) series the "
            f"pages draw by name (at most {ROLLOUT_NAMED_SERIES}, the highest peak first). Never smoothed",
            "posture": "head_tip_height_mean_m and head_tip_height_min_m: each episode's post-settle window mean and "
            "minimum of the head tip's height (m above z = 0); neck_pitch_mean_deg and head_pitch_mean_deg: the window "
            "means of the neck's pitch (its pitch hinges summed) and the head's, from home, + nose down; "
            "<foot>_hip_roll_mean_deg: the window mean of the leg's hip roll from home, + abduction on either side, and "
            "<foot>_hip_roll_max_abs_deg its window maximum of |angle from home|; left-minus-right hip roll: per "
            "episode, the left leg's mean minus the right's. Reduced like every other column; no gate reads them",
            "judge_k3": f"from the judge files named per run (--judged): per judged checkpoint, the joint-space noise "
            f"falls (noise_matched_control_joint) and the own-sigma falls (noise_matched_own) of the judge's "
            f"{K3_EPISODES} episodes, against the stance5 replication judge's K3 ({K3_CRITERIA_FILE}: "
            f"{K3_CRITERION}; the same K3 as stance3's, stance4's and stance5's). Files of those judges only "
            f"({', '.join(K3_JUDGE_SCHEMAS)}); within_bar at K3's checkpoints only, withheld (null) where a panel is "
            f"not {K3_EPISODES} episodes on spawns {K3_SPAWNS[0]}-{K3_SPAWNS[1]}. A readout of the judge's records, "
            "never a verdict: the scorer decides whether a run holds",
            "body": "the body columns of eval_episodes.csv (gait.body_telemetry): each actuator's window-mean command, "
            "the at-rail and parked actuators (rail_named, parked_named: per evaluation, the full-horizon episodes by "
            "actuator and sign; rail_episodes, parked_episodes: those with any), the tail's hinges and chord, the root's "
            "height, pitch and roll, the mechanical work, peak power, torque and command jitter per actuator group, the "
            "drift, path, yaw and slip, the joint stops, the centre of mass's and capture point's margins, the "
            "centroidal angular momentum, the tail-base and neck-base wrench and the head's rate; reduced like every "
            "other column. Report only; no gate reads them",
            "exploration": f"the leg actuators' exp(log_std) from {POLICY_PROBE_FILENAME} (every PPO update), else "
            "from the checkpoint zips; leg_std_at_k3: each leg actuator's std at each judged K3 point (judge_k3), "
            "the judge's noise_matched_own sigma_vector where recorded, else the last update at or before it; the "
            f"reference {EXPLORATION_REFERENCE_STD:g} is the stance3 design's line-2 floor, not applied",
            "obs_normalization": "per periodic and final VecNormalize pickle (read through a stub unpickler: numpy's "
            "array helpers and inert stand-ins only), per observation dimension: shift = (mean_k - mean_ref) / "
            "sqrt(var_ref + eps) and scale = 0.5 ln((var_k + eps) / (var_ref + eps)) against the checkpoint before "
            "(_prev) and the final pickle (_final), their max and median over the dimensions; the probe bank's "
            f"{NORMALIZATION_BANK_ROW} row's clipped normalized value's change between checkpoints; the probe's "
            "float32 rows against the pickles at shared steps",
            "gait_ledger": "per run, from the same full-horizon episodes (no other reader or horizon rule), pooled "
            f"over the last {GAIT_LEDGER_EVALUATIONS} evaluations (the block's window says how many were read) and "
            f"per evaluation (trend): the median, min, max and n of {GAIT_YAW_COLUMN} (+ left; measured from the "
            f"settle step, so {GAIT_YAW_CAVEAT}), {GAIT_LATERAL_COLUMN} (+ left), each "
            "leg_q_<left>_minus_<right>_<joint>_deg, the right-over-left ratio of each leg pair's "
            f"<foot>_{_body.LEG_WORK_FIELD} and <foot>_slip_m (per episode, then the median), {GAIT_ROLL_COLUMN} "
            f"(+ right side down), {ACTUATOR_FRACTION_COLUMN}, each <joint>_stop_share and {GAIT_HEAD_RATE_COLUMN}; a "
            "signed column's episodes on each side and its same-sign share (the episodes with the median's sign, over "
            f"n); the episodes by the {ACTUATOR_COLUMN} each names. Report-only flags with the gait report's bars "
            f"(VEER same-sign >= {GAIT_LEDGER_BARS['VEER']:g}, the same-sign half only, with no turn-rate bar; "
            f"ASYMMETRY leg work max/min > {GAIT_LEDGER_BARS['ASYMMETRY']:g}, a proxy for the leg-power bar; LEAN "
            f"|roll| > {GAIT_LEDGER_BARS['LEAN']:g} deg; ON STOP "
            f"<joint>_stop_share > {GAIT_LEDGER_BARS['ON STOP']:g}), each a choice set on three seeds and three "
            f"hand-built walks, on a locomote stage only; under {GAIT_SURVIVOR_SHARE:.0%} full-horizon episodes "
            "every line says survivors only",
            "comparison_smoothing_evaluations": smooth,
            "comparison_smoothing": "comparisons draw the continuous series as a centred rolling mean over that many "
            "evaluations, each evaluation's value faint behind it; counts are never smoothed",
            "numbers": "six significant digits; null where not measured",
        },
        "not_recorded": list(NOT_RECORDED),
        "runs": [run_record(run, resolved) for run in runs],
    }


# ---------------------------------------------------------------------------------------------- figures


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


def _stem(name: str) -> str:
    return name[: -len("_act")] if name.endswith("_act") else name


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """A centred rolling mean over *window* evaluations of the finite values, the window cut at the ends.

    NaN where the window holds no finite value; the output is as long as the input.
    """
    values = np.asarray(values, dtype=float)
    if window <= 1 or values.size == 0:
        return values
    finite = np.isfinite(values)
    total = np.concatenate(([0.0], np.cumsum(np.where(finite, values, 0.0))))
    count = np.concatenate(([0.0], np.cumsum(finite.astype(float))))
    index = np.arange(values.size)
    low = np.clip(index - (window - 1) // 2, 0, values.size)
    high = np.clip(index + window // 2 + 1, 0, values.size)
    sums, counts = total[high] - total[low], count[high] - count[low]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), np.nan)


def _quantity_feet(run: RunHistory, quantity: Quantity) -> list[str]:
    """Feet with hip roll for hip roll keys, otherwise feet with floor or centre-of-pressure readings."""
    return run.hip_roll_feet if "hip_roll" in quantity.key else run.feet


def _side(label: str) -> tuple[str | None, str]:
    """``(side, rest)`` of a label with a side prefix (``r_hip_pitch_act`` -> ``("r", "hip_pitch_act")``; a bare foot
    label ``r`` -> ``("r", "")``), else ``(None, label)``."""
    if label in _PARTNER_SIDE:
        return label, ""
    match = _SIDE.match(label)
    return (match.group("side"), match.group("rest")) if match else (None, label)


def member_columns(runs: Sequence[RunHistory], quantity: Quantity) -> list[str]:
    """The columns a multi-column quantity draws for *runs*: its members resolved against each run's reduced
    columns, in first-seen order; with ``nonzero_only``, those finite and non-zero at some evaluation of some run."""
    found: list[str] = []
    for run in runs:
        held = list(run.evaluations.get("columns", {}))
        for member in quantity.members:
            if member.startswith("re:"):
                pattern = re.compile(member[3:])
                matches = [column for column in held if pattern.fullmatch(column)]
            else:
                matches = [member] if member in held else []
            found += [column for column in matches if column not in found]
    if quantity.nonzero_only:

        def nonzero(column: str) -> bool:
            for run in runs:
                values = run.column(column)
                if values is not None and np.any(np.isfinite(values) & (values != 0.0)):
                    return True
            return False

        found = [column for column in found if nonzero(column)]
    return found


def member_label(quantity: Quantity, column: str) -> str:
    """A member column's label: its name without the quantity's ``strip_suffix``."""
    suffix = quantity.strip_suffix
    return column[: -len(suffix)] if suffix and column.endswith(suffix) else column


def member_styles(labels: Sequence[str]) -> dict[str, tuple[str, Any]]:
    """``{label: (colour, linestyle)}``: a left-right pair shares a colour (right solid, left dashed), every other
    label its own colour, in order; past the palette, the colours repeat with a dotted line."""
    colours: dict[str, str] = {}
    styles: dict[str, tuple[str, Any]] = {}
    for label in labels:
        side, rest = _side(label)
        key = rest if side is not None else label
        if key not in colours:
            index = len(colours)
            colours[key] = _OTHER_SERIES[index % len(_OTHER_SERIES)]
            repeat = index // len(_OTHER_SERIES)
        else:
            repeat = 0
        style: Any = "--" if side is not None and side not in _RIGHT_SIDES else ("-" if not repeat else ":")
        styles[label] = (colours[key], style)
    return styles


def _values(
    run: RunHistory, quantity: Quantity, foot: str | None, stat: str = "mean", member: str | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(x in millions of steps, y)`` of one quantity for one run (one member column of a multi-column one), or
    ``None`` when absent."""
    if member is not None:
        values = run.column(member, stat)
        return None if values is None else (run.steps / 1e6, values * quantity.scale)
    if quantity.kind == "training":
        if run.training is None:
            return None
        return run.training["window_end"] / 1e6, np.asarray(run.training[quantity.key], dtype=float)
    if quantity.kind in ("count", "series"):
        series = run.series(quantity.key)
        return None if series is None else (run.steps / 1e6, series)
    key = quantity.key
    if key.startswith("lr:"):
        column = run.lr.get(key[3:])
        if column is None:
            return None
        key = column
    elif foot is not None:
        key = key.format(foot=foot)
    values = run.column(key, stat)
    return None if values is None else (run.steps / 1e6, values * quantity.scale)


def _common(values: Iterable[float | None]) -> list[float]:
    return sorted({float(v) for v in values if v is not None and math.isfinite(v)})


def _fmt_steps(step: float) -> str:
    """A step count as millions, ``4.19M``."""
    return f"{step / 1e6:.2f}M" if step >= 1e6 else f"{step / 1e3:.0f}k"


def _band_text(runs: Sequence[RunHistory], lower: str, upper: str) -> str:
    """The band edges counted, as ``[-0.6, +0.4]``, or why there are none."""
    pairs = {(run.band_edges.get(lower), run.band_edges.get(upper)) for run in runs if run.band_edges}
    pairs = {pair for pair in pairs if None not in pair}
    if not pairs:
        return "(no band edges recorded: none counted)"
    if len(pairs) > 1:
        return "(each run's own edges)"
    low, high = pairs.pop()
    suffix = ""
    if any(run.band_edges_source and "reference" in run.band_edges_source for run in runs):
        suffix = (
            "; this run does not pay the band (reference edges)"
            if len(runs) == 1
            else "; runs that do not pay the band are counted against the same edges"
        )
    return f"[{low:+g}, {high:+g}]{suffix}"


def _bar_text(runs: Sequence[RunHistory], key: str, scale: float = 1.0, unit: str = "") -> str:
    values = _common(run.bars.get(key) for run in runs)
    if not values:
        return "the bar (none declared)"
    if len(values) > 1:
        return "each run's bar"
    value = values[0]
    if scale != 1.0:
        return f"{value * scale:g} {unit} ({value:g} m)"
    return f"{value:g}{(' ' + unit) if unit else ''}"


def _quantity_title(quantity: Quantity, runs: Sequence[RunHistory]) -> str:
    rail = quantity.key[: -len("_over_bar")] if quantity.key.endswith("_over_bar") else None
    bar = ""
    if rail == "max_sole_corner_lift_m":
        bar = _bar_text(runs, rail, 1000.0, "mm")
    elif rail == "max_sole_tilt_deg":
        bar = _bar_text(runs, rail, unit="degrees")
    elif rail is not None:
        bar = _bar_text(runs, rail)
    return quantity.title.format(
        bar=bar,
        band=_band_text(runs, "lower", "upper"),
        pad_band=_band_text(runs, "pad_lower", "pad_upper"),
        foot="{foot}",
        judges=_judges_text(runs),
    )


def _judges_text(runs: Sequence[RunHistory]) -> str:
    """Whose judge files the K3 readout read (``files of the stance5 judge``), or ``no judge files``."""
    read = {schema for run in runs for schema in (run.k3 or {}).get("schemas", [])}
    names = [name for schema, name in K3_JUDGE_SCHEMAS.items() if schema in read]
    if not names:
        return "no judge files"
    return "files of " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


def _reference_lines(runs: Sequence[RunHistory], quantity: Quantity) -> list[tuple[float, str, str]]:
    """``(y, label, linestyle)`` of the bars, band edges, limits and zero lines a panel draws."""
    lines: list[tuple[float, str, str]] = []
    key = quantity.key

    def band_lines(lower: str, upper: str, what: str) -> None:
        edged = [run for run in runs if run.band_edges]
        for name in (lower, upper):
            for value in _common(run.band_edges.get(name) for run in edged):
                paid = any(run.band_active for run in edged)
                lines.append((value, f"{what} {value:+g}" + ("" if paid else " (not paid)"), ":"))

    if key == "{foot}_foot_cop_fore_aft":
        band_lines("lower", "upper", "band edge")
    elif key == "{foot}_sole_cop_fore_aft":
        band_lines("pad_lower", "pad_upper", "pad band edge")
    elif key in ("max_sole_cop_fore_aft", "max_foot_cop_fore_aft", "max_sole_tilt_deg", "max_sole_corner_lift_m"):
        for value in _common(run.bars.get(key) for run in runs):
            if key == "max_sole_corner_lift_m":
                text = f"bar {value * quantity.scale:g} mm ({value:g} m)"
            elif key == "max_sole_tilt_deg":
                text = f"bar {value:g} degrees"
            else:
                text = f"{key} bar {value:g}"
            lines.append((value * quantity.scale, text, "--"))
    elif key in ("saturated", "flagged_actuators"):
        lines.append((float(SATURATION_FLAG_EPISODES), f"flag: >= {SATURATION_FLAG_EPISODES} episodes", "--"))
    elif key == ACTUATOR_FRACTION_COLUMN:
        for value in _common(run.bars.get(SATURATION_REASON) for run in runs):
            lines.append((value, f"{SATURATION_REASON} bar {value:g}", "--"))
    elif key == "actuator_force_frac_max":
        lines.append((1.0, "limit 1.0", "--"))
    elif key in ROLLOUT_SHARES:
        lines.append((ROLLOUT_SHARE_LEVEL, f"named from {ROLLOUT_SHARE_LEVEL:g}", ":"))
    elif key in ("head_tip_height_mean_m", "head_tip_height_min_m"):
        for value in _common(run.head_target for run in runs):
            lines.append((value, f"head_clearance reward target {value:g} m", ":"))
    elif key == "k3":
        # One short label for both bars, above the upper one: the own-sigma bar sits one fall under the joint-space
        # bar, so two labels overprint once the falls axis spans more than a few falls.
        bars = f"K3 bars: joint <= {K3_JOINT_MAX_FALLS} (dashed), own <= {K3_OWN_MAX_FALLS} (dotted)"
        lines.append((float(K3_JOINT_MAX_FALLS), bars, "--"))
        lines.append((float(K3_OWN_MAX_FALLS), "", ":"))
    if key.endswith(_body.COMMAND_SUFFIX) and quantity.members:
        lines += [
            (_body.PARKED_COMMAND_ABS, f"parked +/-{_body.PARKED_COMMAND_ABS:g}", ":"),
            (-_body.PARKED_COMMAND_ABS, "", ":"),
            (1.0, "rail +/-1", "--"),
            (-1.0, "", "--"),
            (0.0, "", "-"),
        ]
    lines += list(quantity.lines)
    if quantity.zero:
        lines.append((0.0, "", "-"))
    if key in ("neck_pitch_mean_deg", "head_pitch_mean_deg", "{foot}_hip_roll_mean_deg"):
        lines.append((0.0, "", "-"))
    if key.endswith(("_fore_aft", "margin_min_m", "com_fore_aft_mean_m", "shear_over_normal")) and not key.startswith(
        "max_"
    ):
        lines.append((0.0, "", "-"))
    elif key.startswith("lr:"):
        lines.append((0.0, "", "-"))
    return lines


# Layout, in inches: every page's axes span the same x range, so a step falls at the same place on every page.
_LEFT_IN = 1.0
_RIGHT_IN = 2.8
_TICKS_IN = 0.34
_HEAD_IN = 0.16
_HEAD_LINE_IN = 0.2
_MARK_ROW_IN = 0.26
_LINE_IN = 2.0
#: A comparison's panel per column of a multi-column quantity (many to a page): lower than a line panel.
_MEMBER_IN = 1.5
_COUNT_IN = 1.4
_STRIP_ROW_IN = 0.25
_TITLE_PT = 10.5
_TICK_PT = 9.5


def _wrap(text: str, width_in: float, size: float = _TITLE_PT) -> str:
    return textwrap.fill(text, width=max(20, int(width_in * 72 / (size * 0.56))))


@dataclass
class _Panel:
    quantity: Quantity | None
    foot: str | None
    title: str
    unit: str
    height: float
    strip: bool = False
    #: One member column of a multi-column quantity (a comparison's panel per column).
    member: str | None = None


def _new_figure(
    panels: Sequence[_Panel],
    *,
    width: float,
    dpi: int,
    title: str,
    legend_rows: int,
    columns: int = 1,
    left: float = _LEFT_IN,
    right: float = _RIGHT_IN,
) -> tuple[Any, list[Any]]:
    """A figure of *panels* stacked (or in *columns*) at fixed margins in inches; returns it and the axes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    gap = 0.75 if columns > 1 else 0.0
    axes_width = (width - left - right - gap * (columns - 1)) / columns
    rows = [panels[i : i + columns] for i in range(0, len(panels), columns)]
    heads = [_HEAD_IN + _HEAD_LINE_IN * max(_wrap(p.title, axes_width).count("\n") + 1 for p in row) for row in rows]
    title = "\n".join(_wrap(line, width - left - 0.3, 12.0) for line in title.split("\n"))
    title_in = 0.2 + 0.24 * (title.count("\n") + 1)
    bottom_in = 0.5 + 0.24 * legend_rows
    heights = [max(p.height for p in row) for row in rows]
    total = title_in + _MARK_ROW_IN + sum(h + head + _TICKS_IN for h, head in zip(heights, heads)) + bottom_in
    figure = Figure(figsize=(width, total), dpi=dpi)
    FigureCanvasAgg(figure)
    figure.patch.set_facecolor("white")
    figure.text(left / width, 1 - 0.14 / total, title, ha="left", va="top", fontsize=12, color=_INK)
    axes: list[Any] = []
    y = total - title_in - _MARK_ROW_IN
    for row, height, head in zip(rows, heights, heads):
        y -= head + height
        for column, _panel in enumerate(row):
            x = left + column * (axes_width + gap)
            axis = figure.add_axes(
                (x / width, y / total, axes_width / width, height / total), sharex=axes[0] if axes else None
            )
            axes.append(axis)
        y -= _TICKS_IN
    # Read by _colourbar and _figure_legend.
    figure._history_layout = {  # type: ignore[attr-defined]
        "width": width,
        "height": total,
        "left": left,
        "right": right,
        "bottom": bottom_in,
    }
    return figure, axes


def _style_axis(axis: Any, panel: _Panel, *, top: bool) -> None:
    width_in = axis.get_position().width * axis.figure.get_figwidth()
    axis.set_title(
        _wrap(panel.title, width_in),
        loc="left",
        fontsize=_TITLE_PT,
        color=_INK,
        pad=(4 + _MARK_ROW_IN * 72) if top else 5,
    )
    if not panel.strip:
        axis.set_ylabel(panel.unit, fontsize=_TICK_PT, color=_INK_2)
    axis.grid(True, color=_GRID, linewidth=0.7, axis="x" if panel.strip else "both")
    axis.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(_AXIS)
    axis.tick_params(colors=_INK_2, labelsize=_TICK_PT, labelbottom=True)


def _no_value_note(context: "_Context", quantity: Quantity, foot: str | None, member: str | None = None) -> str | None:
    """Why a column quantity the files hold draws no line (nan at every evaluation), or ``None``: not held.

    A head posture or hip roll column that reads nan on every episode
    (:attr:`RunHistory.posture_unmeasured`) is what the model has no site or
    hinge for, and a body column (:attr:`RunHistory.body_unmeasured`) what
    it has no part for; any other held column has no full-horizon episode
    with a finite value.
    """
    if quantity.kind != "column" or quantity.key.startswith("lr:"):
        return None
    if quantity.members:
        names = [member] if member is not None else member_columns(context.runs, quantity)
        if not names and quantity.nonzero_only:
            unfiltered = member_columns(context.runs, replace(quantity, nonzero_only=False))
            if unfiltered:
                return f"0 at every evaluation in these files ({quantity.key}: {len(unfiltered)} columns)"
        if not names:
            return None
        if all(any(name in run.body_unmeasured for run in context.runs) for name in names):
            return f"nan on every episode ({quantity.key}): the model has no such part (gait.body_telemetry)"
        return f"no finite value over the full-horizon episodes in these files ({quantity.key})"
    if foot is not None:
        names = [quantity.key.replace("{foot}", foot)]
    elif quantity.per_foot:
        names = [quantity.key.replace("{foot}", f) for run in context.runs for f in _quantity_feet(run, quantity)]
    else:
        names = [quantity.key]
    held = [
        name for name in dict.fromkeys(names) if any(name in run.evaluations.get("columns", {}) for run in context.runs)
    ]
    if not held:
        return None
    shown = ", ".join(held) if foot is not None or not quantity.per_foot else quantity.key.replace("{foot}", "<foot>")
    if all(any(name in run.posture_unmeasured for run in context.runs) for name in held):
        return f"nan on every episode ({shown}): the model has no such site or hinge (gait.posture_telemetry)"
    if all(any(name in run.body_unmeasured for run in context.runs) for name in held):
        return f"nan on every episode ({shown}): the model has no such part (gait.body_telemetry)"
    return f"no finite value over the full-horizon episodes in these files ({shown})"


def _hold_span(axis: Any, span: float) -> None:
    """At least *span* of y around what the panel draws, centred, with plain tick labels (no offset)."""
    low, high = axis.get_ylim()
    if high - low < span:
        middle = 0.5 * (low + high)
        axis.set_ylim(middle - 0.5 * span, middle + 0.5 * span)
    axis.ticklabel_format(axis="y", useOffset=False)


def _absent(axis: Any, text: str) -> None:
    """*text* centred on *axis*, wrapped to the axis's own width (matplotlib's ``wrap`` wraps to the figure's, so a
    long note ran over the y-axis label)."""
    width_in = axis.get_position().width * axis.figure.get_figwidth()
    axis.text(
        0.5,
        0.5,
        _wrap(text, 0.94 * width_in, 9.5),
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        color=_MUTED,
    )


@dataclass
class _Context:
    runs: Sequence[RunHistory]
    marks: Sequence[int]
    comparison: bool
    smooth: int
    xmax: float
    colours: list[str]
    styles: list[Any]
    colour_note: str = ""
    #: The colour of each label ``flagged_actuators`` names, over every run (:func:`_named_colours`).
    named_colours: dict[str, str] = field(default_factory=dict)
    #: The same for the other per-evaluation actuator tallies (``rail_named``, ``parked_named``), by key.
    label_colours: dict[str, dict[str, str]] = field(default_factory=dict)

    def colours_for(self, key: str) -> dict[str, str]:
        """The label colours of the actuator tally *key*."""
        return self.named_colours if key == "flagged_actuators" else self.label_colours.get(key, {})


def _strip_cmap(ramp: str, top: int) -> tuple[Any, Any]:
    """A discrete colour map for counts 0..*top*: 0 neutral, then the ramp light to dark."""
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

    steps = _RAMPS[ramp]
    ramp_map = LinearSegmentedColormap.from_list(ramp, steps)
    # Zero is neutral: light on a problem count (nothing wrong), a darker grey on the clean count (none clean).
    zero = _ZERO_CELL if ramp == "orange" else "#cfccc2"
    colours = [zero] + [ramp_map(i / max(1, top - 1)) for i in range(top)]
    return ListedColormap(colours), BoundaryNorm(np.arange(-0.5, top + 1.0, 1.0), top + 1)


def _training_cmap() -> tuple[Any, Any]:
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    return LinearSegmentedColormap.from_list("training", (_ZERO_CELL, *_RAMPS["orange"])), Normalize(
        0.0, TRAINING_FALL_CAP, clip=True
    )


def _spacing(x: np.ndarray, default: float) -> float:
    gaps = np.diff(np.asarray(x, dtype=float))
    gaps = gaps[gaps > 0]
    return float(np.median(gaps)) if gaps.size else default


def _draw_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, one cell per evaluation (per window for training falls), coloured by the count."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory

    training = quantity.kind == "training"
    sizes = [n for run in context.runs for n in run.episodes_per_evaluation]
    top = max(sizes) if sizes else 10
    cmap, norm = _training_cmap() if training else _strip_cmap(quantity.ramp, top)
    drawn = False
    for row, run in enumerate(context.runs):
        values = _values(run, quantity, None)
        drawn = drawn or values is not None
        if values is None or (quantity.key == "saturated" and not np.isfinite(values[1]).any()):
            axis.text(
                0.005,
                row,
                "not recorded" if values is None else "no evaluation measured",
                transform=blended_transform_factory(axis.transAxes, axis.transData),
                va="center",
                fontsize=8.5,
                color=_MUTED,
            )
            continue
        x, y = values
        finite = np.isfinite(y)
        if training and run.training is not None:
            # Windows are contiguous: each starts where the one before ends (the last ends at its last episode).
            starts = np.concatenate(([max(0.0, x[0] - run.training["window_timesteps"] / 1e6)], x[:-1]))
            widths = x - starts
            axis.bar(
                starts[finite],
                0.8,
                width=widths[finite],
                bottom=row - 0.4,
                align="edge",
                color=cmap(norm(y[finite])),
                linewidth=0,
            )
        else:
            width = _spacing(x, 0.1)
            axis.bar(
                x[finite], 0.8, width=width, bottom=row - 0.4, align="center", color=cmap(norm(y[finite])), linewidth=0
            )
        if quantity.annotate:
            for xi, yi in zip(x[finite], y[finite]):
                if yi > 0:
                    colour = "white" if yi >= 0.5 * top else _INK
                    axis.text(xi, row, f"{yi:g}", ha="center", va="center", fontsize=7.5, color=colour)
        if quantity.key == "saturated":
            width = _spacing(x, 0.1)
            for step in run.saturation.get("flagged", []):
                axis.add_patch(
                    Rectangle(
                        (step / 1e6 - width / 2, row - 0.4),
                        width,
                        0.8,
                        fill=False,
                        edgecolor=_INK,
                        linewidth=0.8,
                        zorder=3,
                    )
                )
            for entry in run.saturation.get("runs", []):
                axis.plot(
                    entry["alarm_at"] / 1e6,
                    row,
                    marker="v",
                    markersize=7,
                    markerfacecolor="white",
                    markeredgecolor=_INK,
                    markeredgewidth=1.0,
                    linestyle="none",
                    zorder=4,
                )
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    # Row names on the right, in ink, each beside a swatch of the run's line.
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    _colourbar(axis, cmap, norm, training=training, top=top)
    return drawn


def _colourbar(axis: Any, cmap: Any, norm: Any, *, training: bool, top: int, over: bool = False) -> None:
    """A colour key beside *axis*; *over*: the top count is a cap (labelled ``>= top``)."""
    from matplotlib.cm import ScalarMappable

    figure = axis.figure
    layout = figure._history_layout
    box = axis.get_position()
    x = box.x1 + 1.9 / layout["width"]
    cax = figure.add_axes((x, box.y0, 0.11 / layout["width"], box.height))
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.outline.set_visible(False)
    cax.tick_params(labelsize=8, colors=_INK_2, length=2)
    if training:
        bar.set_ticks([0.0, TRAINING_FALL_CAP / 2, TRAINING_FALL_CAP])
        bar.set_ticklabels(["0", f"{TRAINING_FALL_CAP / 2:g}", f">= {TRAINING_FALL_CAP:g}"])
    else:
        ticks = list(range(0, top + 1, 2 if top > 6 else 1))
        bar.set_ticks(ticks)
        bar.set_ticklabels([f">= {t}" if over and t == top else str(t) for t in ticks])
    cax.set_title("fraction" if training else "episodes", fontsize=8, color=_INK_2, loc="left")


def _draw_members_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One run's member columns of a multi-column quantity, one line each (a left-right pair in one colour)."""
    run = context.runs[0]
    columns = member_columns([run], quantity)
    styles = member_styles([member_label(quantity, column) for column in columns])
    drawn = False
    for column in columns:
        values = _values(run, quantity, None, member=column)
        if values is None or not np.isfinite(values[1]).any():
            continue
        x, y = values
        if quantity.log and not (np.isfinite(y) & (y > 0)).any():
            continue
        label = member_label(quantity, column)
        colour, style = styles[label]
        axis.plot(
            x,
            y,
            color=colour,
            linestyle=style,
            linewidth=1.6,
            label=label,
            marker="o" if x.size < 40 else None,
            markersize=3,
        )
        drawn = True
    return drawn


def _draw_line_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    if quantity.members:
        return _draw_members_single(axis, context, quantity)
    run = context.runs[0]
    feet: list[str | None] = list(_quantity_feet(run, quantity)) if quantity.per_foot else [None]
    drawn = False
    for foot_index, which in enumerate(feet):
        values = _values(run, quantity, which)
        if values is None or not np.isfinite(values[1]).any():
            continue  # absent, or nan at every evaluation: said on the panel (_no_value_note), not an empty line
        x, y = values
        drawn = True
        colour = _SERIES[foot_index % len(_SERIES)] if quantity.per_foot else _SERIES[0]
        label = f"foot {which}" if which is not None else ("mean" if quantity.spread else None)
        axis.plot(x, y, color=colour, linewidth=1.7, label=label, marker="o" if x.size < 40 else None, markersize=3)
        if quantity.band is not None:
            low = run.column(quantity.band[0], "min")
            high = run.column(quantity.band[1], "max")
            if low is not None and high is not None:
                axis.fill_between(
                    x,
                    low * quantity.scale,
                    high * quantity.scale,
                    color=colour,
                    alpha=0.15,
                    linewidth=0,
                    label="episodes' window min-max",
                )
        if quantity.spread == "std":
            spread = _values(run, quantity, which, "std")
            if spread is not None:
                axis.fill_between(x, y - spread[1], y + spread[1], color=colour, alpha=0.15, linewidth=0)
        elif quantity.spread in ("max", "min"):
            worst = _values(run, quantity, which, quantity.spread)
            if worst is not None:
                axis.plot(
                    x,
                    worst[1],
                    color=colour,
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.85,
                    label=f"worst episode{f' ({which})' if which else ''}",
                )
    return drawn


def _draw_count_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    run = context.runs[0]
    values = _values(run, quantity, None)
    if values is None:
        return False
    x, y = values
    axis.plot(x, y, color=_SERIES[0], linewidth=1.3, marker="o", markersize=3.2, label="_nolegend_")
    finite = y[np.isfinite(y)]
    peak = float(finite.max()) if finite.size else 0.0
    episodes = max(run.episodes_per_evaluation or [10])
    if quantity.key in ("clean", "saturated"):
        axis.set_ylim(-0.4, episodes + 0.4)
    else:
        axis.set_ylim(-0.3, max(3.0, peak + 1.0))
    if quantity.annotate:
        for xi, yi in zip(x, y):
            if np.isfinite(yi) and yi > 0:
                axis.annotate(
                    f"{yi:g}",
                    (xi, yi),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=_INK,
                )
    if quantity.key == "saturated":
        if not finite.size:
            _absent(axis, "no evaluation measured")
            return True
        hits = [i for step in run.saturation.get("flagged", []) if (i := _at(run, step)) is not None]
        axis.plot(
            x[hits], y[hits], linestyle="none", marker="o", markersize=5, color=_CRITICAL, label="flagged evaluation"
        )
    return True


def _named_label(context: _Context, label: str, key: str = "flagged_actuators") -> str:
    """The legend label a named actuator is drawn under: its own, or :data:`_OTHER_ACTUATORS` past the coloured ones."""
    return _OTHER_ACTUATORS if context.colours_for(key).get(label) == _MUTED else label


#: What an actuator tally's empty panel says.
_NONE_NAMED = {
    "flagged_actuators": "no saturation-flagged episode in measured evaluations",
    "rail_named": "no full-horizon episode with an actuator at rail in measured evaluations",
    "parked_named": "no full-horizon episode with an actuator parked in measured evaluations",
}


def _draw_actuators_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """Per evaluation, its episodes stacked by the actuator each names (raw counts, a bar per evaluation)."""
    run = context.runs[0]
    named = run.evaluations.get(quantity.key)
    if named is None:
        return False
    colours = context.colours_for(quantity.key)
    x = run.steps / 1e6
    width = 0.8 * _spacing(x, 0.1)
    bottom = np.zeros(len(named))
    totals = tally(named)
    drawn: set[str] = set()
    for label in colours:
        heights = np.asarray([float((counts or {}).get(label, 0)) for counts in named])
        some = heights > 0
        if not some.any():
            continue
        shown = _named_label(context, label, quantity.key)
        legend = f"{shown} ({totals[label]})" if shown == label else shown
        axis.bar(
            x[some],
            heights[some],
            width=width,
            bottom=bottom[some],
            color=colours[label],
            linewidth=0,
            label=legend if shown not in drawn else "_nolegend_",
        )
        drawn.add(shown)
        bottom += heights
    episodes = max(run.episodes_per_evaluation or [10])
    axis.set_ylim(-0.4, max(episodes, float(bottom.max()) if bottom.size else 0.0) + 0.4)
    if not drawn:
        measured = any(counts is not None for counts in named)
        _absent(axis, _NONE_NAMED[quantity.key] if measured else "no evaluation measured")
    return True


def _draw_actuator_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, a cell per evaluation with flagged episodes, coloured by the actuator most of them name."""
    from matplotlib.transforms import blended_transform_factory

    drawn = False
    colours = context.colours_for(quantity.key)
    for row, run in enumerate(context.runs):
        named = run.evaluations.get(quantity.key)
        drawn = drawn or named is not None
        if named is None or not any(counts is not None for counts in named):
            axis.text(
                0.005,
                row,
                "not recorded" if named is None else "no evaluation measured",
                transform=blended_transform_factory(axis.transAxes, axis.transData),
                va="center",
                fontsize=8.5,
                color=_MUTED,
            )
            continue
        x = run.steps / 1e6
        width = _spacing(x, 0.1)
        for xi, counts in zip(x, named):
            label = most_named(counts)
            if label is None:
                continue
            axis.bar(xi, 0.8, width=width, bottom=row - 0.4, color=colours.get(label, _MUTED), linewidth=0)
        for entry in run.saturation.get("runs", []) if quantity.key == "flagged_actuators" else []:
            axis.plot(
                entry["alarm_at"] / 1e6,
                row,
                marker="v",
                markersize=7,
                markerfacecolor="white",
                markeredgecolor=_INK,
                markeredgewidth=1.0,
                linestyle="none",
                zorder=4,
            )
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    return drawn


def _k3_points(run: RunHistory) -> list[dict[str, Any]]:
    """The judge's K3 points of *run* that sit at a step (the final one needs the judge's or the run's step)."""
    return [p for p in (run.k3 or {}).get("checkpoints", []) if p.get("timesteps") is not None]


def _draw_k3_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """The judge's joint-space (circles) and own-sigma (squares) falls per judged checkpoint, K3's filled."""
    points = _k3_points(context.runs[0])
    if not points:
        return False
    x = np.asarray([p["timesteps"] for p in points], dtype=float) / 1e6
    slot = np.asarray([p["k3_slot"] for p in points], dtype=bool)
    top = 0.0
    for key, marker, colour, size, name in (
        ("joint_falls", "o", _SERIES[0], 7.5, "joint-space noise falls"),
        ("own_falls", "s", _SERIES[1], 4.5, "own-sigma falls"),
    ):
        y = np.asarray([p[key] for p in points], dtype=float)
        top = max(top, float(y.max()))
        axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.5, label="_nolegend_")
        axis.plot(
            x[slot], y[slot], linestyle="none", marker=marker, markersize=size, color=colour, label=f"{name} (K3)"
        )
        axis.plot(
            x[~slot],
            y[~slot],
            linestyle="none",
            marker=marker,
            markersize=size,
            markerfacecolor="white",
            markeredgecolor=colour,
            label=f"{name} (report only)",
        )
    for xi, point in zip(x[slot], [p for p, k in zip(points, slot) if k]):
        axis.annotate(
            f"{point['joint_falls']}/{point['own_falls']}",
            (xi, max(point["joint_falls"], point["own_falls"])),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=_INK,
            zorder=6,  # over the marks and the bars' label: a J, alarm or checkpoint line through K3's step stays behind
            bbox={"facecolor": _SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 0.6},
        )
    axis.set_ylim(-0.6, max(float(K3_JOINT_MAX_FALLS) + 2.0, top + 2.0))
    return True


def _draw_k3_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, a cell per judged checkpoint (``joint/own`` written in it), K3's checkpoints outlined."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory

    cap = K3_JOINT_MAX_FALLS + 3  # the colour tops out a little over K3's bar; the counts are written in the cells
    cmap, norm = _strip_cmap("orange", cap)
    every = np.concatenate([np.asarray([p["timesteps"] for p in _k3_points(run)], dtype=float) for run in context.runs])
    width = 0.45 * _spacing(every / 1e6, 0.5) if every.size else 0.5
    drawn = False
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        points = _k3_points(run)
        if not points:
            axis.text(0.005, row, "no judge files", transform=transform, va="center", fontsize=8.5, color=_MUTED)
            continue
        drawn = True
        for point in points:
            xi = point["timesteps"] / 1e6
            shade = cmap(norm(min(point["joint_falls"], cap)))
            axis.bar(xi, 0.8, width=width, bottom=row - 0.4, color=shade, linewidth=0)
            if point["k3_slot"]:
                axis.add_patch(
                    Rectangle(
                        (xi - width / 2, row - 0.4), width, 0.8, fill=False, edgecolor=_INK, linewidth=1.0, zorder=3
                    )
                )
            colour = "white" if point["joint_falls"] >= 0.6 * cap else _INK
            axis.text(
                xi,
                row,
                f"{point['joint_falls']}/{point['own_falls']}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=colour,
            )
    if every.size:  # the last cell (K3's final, as a rule) whole, not cut at the axes' right edge (x is shared)
        axis.set_xlim(right=max(axis.get_xlim()[1], float(every.max()) / 1e6 + 0.55 * width))
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    _colourbar(axis, cmap, norm, training=False, top=cap, over=True)
    return drawn


def _share_source(run: RunHistory, key: str) -> tuple[dict[str, np.ndarray] | None, list[str]]:
    """The per-rollout arrays a share panel *key* draws, and their actuator labels: the probe's or diagnostics'."""
    if key in DIAGNOSTICS_SHARES:
        return run.training_saturation, run.training_saturation_actuators
    return run.rollout_shares, run.rollout_actuators


def _rollout_gap(run: RunHistory, key: str = "rollout_action_clip") -> str:
    """The rollouts of *run* its ``rollout_*`` arrays did not measure (0 buffer rows), in words; ``""`` for none.

    The leading ones are a resumed session's rows from a file written before the arrays; a later one is a rollout
    whose buffer pass failed.  *key* picks the arrays (:func:`_share_source`).
    """
    shares, _names = _share_source(run, key)
    if shares is None:
        return ""
    measured = np.flatnonzero(shares["rollout_rows"] > 0)
    if not measured.size:
        return "no rollout measured"
    leading = int(measured[0])
    later = len(shares["rollout_rows"]) - leading - measured.size
    gaps = [f"not measured before {_fmt_steps(int(shares['timesteps'][leading]))}"] if leading else []
    if later:
        gaps.append(f"{later} later rollout{'s' if later > 1 else ''} not measured")
    return "; ".join(gaps)


def _rollout_axis(axis: Any, peak: float) -> None:
    """A share axis from 0 to a little above *peak*: at least 0.05, at most 1."""
    axis.set_ylim(0.0, min(1.0, max(0.05, 1.15 * peak)) if math.isfinite(peak) else 0.05)


def _rollout_colours(context: _Context, labels: Sequence[str]) -> dict[str, str]:
    """A colour per actuator the named *labels* draw: its flagged-episode colour where it has one, else a free one.

    A free colour is one no flagged label on the page holds, so a colour names one actuator across the page; when
    the flagged labels hold them all, one this panel does not use (which some flagged label above also holds),
    then the mid grey.
    """
    colours: dict[str, str] = {}
    for label in labels:
        name = label.rsplit(" ", 1)[0]
        flagged = [context.named_colours.get(f"{name} {sign}") for sign in ("+", "-", "+/-")]
        colours.setdefault(name, next((c for c in flagged if c is not None and c != _MUTED), ""))
    taken = set(context.named_colours.values())
    free = [colour for colour in _NAMED_SERIES if colour not in taken]
    free += [colour for colour in _NAMED_SERIES if colour in taken and colour not in colours.values()]
    spare = iter(free)
    return {name: colour or next(spare, _MUTED) for name, colour in colours.items()}


def _draw_rollout_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One run's named (actuator, bound) shares per rollout (+ solid, - dashed) and the rest's maximum in grey."""
    run = context.runs[0]
    shares, labels = _share_source(run, quantity.key)
    if shares is None:
        return False
    x = shares["timesteps"] / 1e6
    named, others, count = rollout_series(shares, labels, quantity.key)
    colours = _rollout_colours(context, [label for label, _ in named])
    peak = 0.0
    for label, values in named:
        name, sign = label.rsplit(" ", 1)
        axis.plot(x, values, color=colours[name], linestyle="-" if sign == "+" else "--", linewidth=1.4, label=label)
        peak = max(peak, float(np.nanmax(values)))
    if others is not None:
        what = "the rest, largest" if named else f"all {count} actuators, largest"
        axis.plot(x, others, color=_MUTED, linewidth=1.0, label=what)
        finite = others[np.isfinite(others)]
        peak = max(peak, float(finite.max()) if finite.size else 0.0)
    _rollout_axis(axis, peak)
    gap = _rollout_gap(run, quantity.key)
    if gap:
        axis.text(0.006, 0.94, gap, transform=axis.transAxes, fontsize=8.5, va="top", color=_MUTED)
    if not named and np.any(shares["rollout_rows"] > 0):
        axis.text(
            0.5,
            0.6,
            f"no actuator reaches {ROLLOUT_SHARE_LEVEL:g} at either bound in any measured rollout",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color=_MUTED,
        )
    return True


def _draw_rollout_compare(axis: Any, context: _Context, quantity: Quantity) -> list[tuple]:
    """Each run's largest actuator share per rollout, its two bounds summed (never smoothed), with its peak's actuator."""
    ends: list[tuple] = []
    peak = 0.0
    unrecorded = [run.label for run in context.runs if _share_source(run, quantity.key)[0] is None]
    notes = [f"not recorded: {', '.join(unrecorded)}"] if unrecorded else []
    notes += [f"{run.label}: {gap}" for run in context.runs if (gap := _rollout_gap(run, quantity.key))]
    for row, note in enumerate(notes):
        axis.text(0.006, 0.94 - 0.09 * row, note, transform=axis.transAxes, fontsize=8.5, va="top", color=_MUTED)
    for index, run in enumerate(context.runs):
        shares, labels = _share_source(run, quantity.key)
        if shares is None:
            continue
        high, low = (np.asarray(shares[key], dtype=float) for key in _SHARE_KEYS[quantity.key])
        values = _row_max(high + low)
        x = shares["timesteps"] / 1e6
        colour, style = context.colours[index], context.styles[index]
        axis.plot(x, values, color=colour, linestyle=style, linewidth=1.3, label="_nolegend_")
        finite = np.flatnonzero(np.isfinite(values))
        if not finite.size:
            continue
        top = int(finite[np.argmax(values[finite])])
        peak = max(peak, float(values[top]))
        # The actuator the line traces at its peak rollout (the lowest index on a tie), once it reaches the level.
        actuator = labels[int(np.nanargmax(high[top] + low[top]))]
        named = f" ({actuator})" if values[top] >= ROLLOUT_SHARE_LEVEL else ""
        ends.append((float(x[finite[-1]]), float(values[finite[-1]]), f"{run.label}{named}", colour, style))
    if ends:
        _rollout_axis(axis, peak)
    return ends


def _named_handles(context: _Context, key: str = "flagged_actuators") -> tuple[list[Any], list[str]]:
    """The key of the actuator colours a comparison's strips draw, for the figure legend (the strip has no room)."""
    from matplotlib.patches import Patch

    drawn = {most_named(counts) for run in context.runs for counts in run.evaluations.get(key) or []}
    shown: dict[str, str] = {}
    for label, colour in context.colours_for(key).items():
        if label in drawn:
            shown.setdefault(_named_label(context, label, key), colour)
    prefix = {"flagged_actuators": "flagged", "rail_named": "at rail", "parked_named": "parked"}.get(key, key)
    return [Patch(color=colour) for colour in shown.values()], [f"{prefix}: {label}" for label in shown]


def _draw_training_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    run = context.runs[0]
    values = _values(run, quantity, None)
    if values is None:
        return False
    x, y = values
    axis.plot(x, y, color=_SERIES[0], linewidth=1.3, marker="o", markersize=3, label="_nolegend_")
    rest = y[1:][np.isfinite(y[1:])]
    top = max(0.02, 1.2 * float(rest.max())) if rest.size else 1.0
    axis.set_ylim(0.0, top)
    if y.size and np.isfinite(y[0]) and y[0] > top:
        axis.annotate(
            f"first window {y[0]:.2f} (start-up; off scale)",
            (x[0], top),
            xytext=(8, -2),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8.5,
            color=_INK_2,
        )
        axis.plot([x[0]], [top], marker="^", color=_SERIES[0], clip_on=False, markersize=6)
    return True


def _draw_line_compare(
    axis: Any, context: _Context, quantity: Quantity, foot: str | None, member: str | None = None
) -> list[tuple]:
    """Each run's smoothed line (raw values faint behind); returns the end-label entries."""
    ends: list[tuple] = []
    for index, run in enumerate(context.runs):
        values = _values(run, quantity, foot, member=member)
        if values is None or not np.isfinite(values[1]).any():
            continue  # absent, or nan at every evaluation: no line and no end label
        x, y = values
        if quantity.log and not (np.isfinite(y) & (y > 0)).any():
            continue  # nothing a log axis can draw
        colour, style = context.colours[index], context.styles[index]
        axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.22, label="_nolegend_")
        smooth = _smooth(y, context.smooth)
        axis.plot(x, smooth, color=colour, linestyle=style, linewidth=1.8, label="_nolegend_")
        finite = np.flatnonzero(np.isfinite(smooth))
        if finite.size:
            ends.append((float(x[finite[-1]]), float(smooth[finite[-1]]), run.label, colour, style))
    return ends


def _end_labels(axis: Any, ends: Sequence[tuple]) -> None:
    """Each run's name at the right of the axes, at its line's last value, nudged apart."""
    if not ends:
        return
    # The lines and reference lines only request an autoscale, applied lazily: settle the view limits before the
    # transform reads them, or a label sits where the line would be under the limits before them.
    axis.autoscale_view()
    to_axes = axis.transScale + axis.transLimits
    height_in = axis.get_position().height * axis.figure.get_figheight()
    gap = 0.16 / height_in
    entries = sorted(
        ((float(to_axes.transform((x, y))[1]), label, colour, style) for x, y, label, colour, style in ends),
        key=lambda e: e[0],
    )
    positions = [min(1.02, max(-0.02, e[0])) for e in entries]
    for k in range(1, len(positions)):
        positions[k] = max(positions[k], positions[k - 1] + gap)
    overflow = positions[-1] - 1.04
    if overflow > 0:
        positions = [p - overflow for p in positions]
        for k in range(len(positions) - 2, -1, -1):
            positions[k] = min(positions[k], positions[k + 1] - gap)
    for (_, label, colour, style), y in zip(entries, positions):
        axis.plot(
            [1.008, 1.04], [y, y], transform=axis.transAxes, color=colour, linestyle=style, linewidth=2.0, clip_on=False
        )
        axis.text(1.048, y, label, transform=axis.transAxes, va="center", ha="left", fontsize=8.5, color=_INK)


def _draw_references(axis: Any, context: _Context, quantity: Quantity) -> None:
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for level, label, style in _reference_lines(context.runs, quantity):
        colour = _AXIS if style == "-" else _INK_2
        axis.axhline(level, color=colour, linestyle=style, linewidth=1.1 if style != "-" else 0.9, zorder=1)
        if label:
            axis.text(
                0.006,
                level,
                label,
                transform=transform,
                ha="left",
                va="bottom",
                fontsize=8.5,
                color=_INK_2,
                zorder=5,
                bbox={"facecolor": _SURFACE, "alpha": 0.8, "edgecolor": "none", "pad": 0.6},
            )


def _draw_marks(axis: Any, context: _Context, *, top: bool, strip: bool = False) -> None:
    """The J checkpoints, the handoff and best checkpoints (one run), the checkpoints kept and the alarms.

    One run's pages mark every alarm (each run of flagged evaluations); a
    comparison's line panels mark each run's first, in its colour (its strips
    mark every alarm in the run's row).
    """
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(axis.transData, axis.transAxes)
    # A half-width panel (the std comparison) has no room for "J 4.19M" beside "J 5.24M".
    wide = axis.get_position().width * axis.figure.get_figwidth() > 6.0
    for step in context.marks:
        x = step / 1e6
        if x <= context.xmax * 1.001:
            axis.axvline(x, color=_INK_2, linewidth=1.0, alpha=0.85, zorder=2.5)
            if top:
                axis.text(
                    x,
                    1.012,
                    f"J {_fmt_steps(step)}" if wide else f"J{step / 1e6:.1f}",
                    transform=transform,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=_INK,
                    fontweight="bold",
                )
    if not context.comparison:
        run = context.runs[0]
        for kind, style in (("robust_best", "--"), ("best", ":")):
            saved = run.checkpoint_steps.get(kind)
            if isinstance(saved, int) and (kind == "robust_best" or saved != run.checkpoint_steps.get("robust_best")):
                axis.axvline(saved / 1e6, color=_HANDOFF, linestyle=style, linewidth=1.3, zorder=1)
        kept = [c["timesteps"] / 1e6 for c in run.saved_checkpoints if isinstance(c.get("timesteps"), int)]
        if kept:
            axis.plot(
                kept,
                [0.0] * len(kept),
                transform=transform,
                linestyle="none",
                marker="^",
                markersize=6,
                color=_INK_2,
                clip_on=False,
                zorder=4,
            )
    if strip:
        return
    for index, run in enumerate(context.runs):
        alarms = run.saturation.get("runs", []) if run.saturation.get("alarm") else []
        for number, entry in enumerate(alarms[:1] if context.comparison else alarms):
            x = entry["alarm_at"] / 1e6
            colour = context.colours[index] if context.comparison else _CRITICAL
            axis.axvline(x, color=colour, linestyle=(0, (1.5, 1.5)), linewidth=1.9, zorder=2)
            if top:
                text = f"{run.label} alarm" if context.comparison else ("first alarm" if number == 0 else "alarm")
                named = f"\n({entry['named']})" if entry.get("named") else ""
                axis.text(
                    x,
                    0.97,
                    f"{text} {_fmt_steps(entry['alarm_at'])}{named} ",
                    transform=transform,
                    rotation=90,
                    ha="right",
                    va="top",
                    fontsize=8,
                    color=_INK_2,
                    zorder=5,
                    bbox={"facecolor": _SURFACE, "alpha": 0.75, "edgecolor": "none", "pad": 0.4},
                )


def _legend(axis: Any) -> None:
    """The panel's own legend, in the right margin, so that it hides no data."""
    handles, labels = axis.get_legend_handles_labels()
    if labels:
        axis.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.008, 1.0), frameon=False, borderaxespad=0.0)


def _run_handles(context: _Context) -> tuple[list[Any], list[str]]:
    from matplotlib.lines import Line2D

    handles: list[Any] = []
    labels: list[str] = []
    for index, run in enumerate(context.runs):
        handles.append(Line2D([], [], color=context.colours[index], linestyle=context.styles[index], linewidth=2))
        named = (run.saturation.get("runs") or [{}])[0].get("named") if run.saturation.get("alarm") else None
        labels.append(
            f"{run.label}" + (f" ({run.group})" if run.group else "") + (f"; first alarm: {named}" if named else "")
        )
    handles.append(Line2D([], [], color=_INK_2, linewidth=1.0))
    labels.append("J checkpoint")
    if any(run.saturation.get("alarm") for run in context.runs):
        handles.append(Line2D([], [], color=_INK_2, linestyle=(0, (1.5, 1.5)), linewidth=1.9))
        labels.append("first saturation alarm (run colour); strip triangles: every alarm")
    return handles, labels


def _single_handles(context: _Context) -> tuple[list[Any], list[str]]:
    from matplotlib.lines import Line2D

    run = context.runs[0]
    handles: list[Any] = [Line2D([], [], color=_INK_2, linewidth=1.0)]
    labels = ["J checkpoint"]
    if isinstance(run.checkpoint_steps.get("robust_best"), int):
        handles.append(Line2D([], [], color=_HANDOFF, linestyle="--", linewidth=1.3))
        labels.append(f"robust_best (handoff) {run.checkpoint_steps['robust_best']:,}")
    best = run.checkpoint_steps.get("best")
    if isinstance(best, int) and best != run.checkpoint_steps.get("robust_best"):
        handles.append(Line2D([], [], color=_HANDOFF, linestyle=":", linewidth=1.3))
        labels.append(f"best {best:,}")
    if run.saturation.get("alarm"):
        handles.append(Line2D([], [], color=_CRITICAL, linestyle=(0, (1.5, 1.5)), linewidth=1.9))
        count = len(run.saturation["runs"])
        named = run.saturation["runs"][0].get("named")
        labels.append(
            f"saturation alarm (first {run.saturation['first_alarm_at']:,}"
            + (f", {named}" if named else "")
            + (f"; {count} runs of flagged evaluations)" if count > 1 else ")")
        )
    if run.saved_checkpoints:
        handles.append(Line2D([], [], linestyle="none", marker="^", color=_INK_2, markersize=6))
        labels.append(f"saved checkpoint ({len(run.saved_checkpoints)})")
    return handles, labels


def _figure_legend(figure: Any, handles: list[Any], labels: list[str], ncol: int) -> None:
    layout = figure._history_layout
    figure.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(layout["left"] / layout["width"], 0.06 / layout["height"]),
        ncol=ncol,
        fontsize=9,
        frameon=False,
    )


def _png(figure: Any, dpi: int) -> bytes:
    """The figure as PNG bytes, quantised to a 256-colour palette when Pillow is importable (line art keeps)."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    data = buffer.getvalue()
    try:
        from PIL import Image
    except ImportError:
        return data
    image = Image.open(io.BytesIO(data)).convert("RGB")
    quantised = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    quantised.save(out, format="PNG", optimize=True)
    return out.getvalue() if len(out.getvalue()) < len(data) else data


@dataclass
class Page:
    """One rendered page."""

    name: str
    title: str
    caption: str
    png: bytes


def _panels(spec: PageSpec, context: _Context) -> list[_Panel]:
    panels: list[_Panel] = []
    for quantity in spec.quantities:
        if quantity.kind == "k3" and not any(_k3_points(run) for run in context.runs):
            continue  # drawn only from the judge files a caller named
        title = _quantity_title(quantity, context.runs)
        strip = context.comparison and quantity.kind in ("count", "training", "actuators", "k3")
        if strip:
            height = _STRIP_ROW_IN * len(context.runs) + 0.3
        elif quantity.kind in ("count", "training", "actuators", "k3"):
            height = _COUNT_IN
        else:
            height = _LINE_IN
        if context.comparison and quantity.kind == "rollout":
            title += " [each run's largest actuator share per rollout, its two bounds summed, never smoothed]"
        elif context.comparison and quantity.kind in ("column", "series"):
            spacing = _spacing(np.concatenate([run.steps for run in context.runs]), 0.0) if context.runs else 0.0
            title += (
                f" [centred rolling mean over {context.smooth} evaluations"
                + (f", about {_fmt_steps(spacing * context.smooth)} steps" if spacing else "")
                + "; faint: each evaluation]"
                if context.smooth > 1
                else ""
            )
        elif not context.comparison and quantity.spread in _SPREAD_NOTES and quantity.kind == "column":
            title += _SPREAD_NOTES[quantity.spread]
        if strip and quantity.kind == "k3":
            title += (
                " [one cell per judged checkpoint, joint-space/own-sigma falls written in it and coloured by the "
                "joint-space falls; outlined: the checkpoints K3 reads]"
            )
        elif strip and quantity.kind == "training":
            title += f" [one cell per window; colour capped at {TRAINING_FALL_CAP:g}]"
        elif strip and quantity.kind == "actuators":
            which = {"rail_named": "an episode at rail", "parked_named": "an episode parked"}.get(
                quantity.key, "a flagged episode"
            )
            title += f" [one cell per evaluation with {which}, coloured by the actuator most of them name]"
        elif strip:
            title += " [one cell per evaluation, never smoothed]"
        if quantity.key.startswith("lr:"):
            for prefix in _lr_prefixes(key for run in context.runs for key in run.lr):
                paired = replace(quantity, key=f"lr:{prefix}{quantity.key[3:]}")
                pair_title = _lr_label(prefix) + title[0].lower() + title[1:] if prefix else title
                panels.append(_Panel(paired, None, pair_title, quantity.unit, height))
        elif quantity.members and context.comparison:
            columns: list[str | None] = [*member_columns(context.runs, quantity)] or [None]
            panels += [
                _Panel(
                    quantity,
                    None,
                    f"{member_label(quantity, column)}: {title}" if column is not None else title,
                    quantity.unit,
                    _MEMBER_IN,
                    member=column,
                )
                for column in columns
            ]
        elif quantity.members:
            count = len(member_columns(context.runs, quantity))
            panels.append(_Panel(quantity, None, title, quantity.unit, max(height, 0.19 * count + 0.4)))
        elif quantity.per_foot and context.comparison:
            feet: list[str] = []
            for run in context.runs:
                feet += [foot for foot in _quantity_feet(run, quantity) if foot not in feet]
            panels += [
                _Panel(quantity, foot, f"Foot {foot}: {title}", quantity.unit, height) for foot in (feet or ["r", "l"])
            ]
        else:
            panels.append(_Panel(quantity, None, title, quantity.unit, height, strip))
    return panels


def _page_figure(spec: PageSpec, context: _Context, *, title: str, dpi: int, width: float) -> Any:
    panels = _panels(spec, context)
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels))
    if context.comparison and any(quantity.kind == "actuators" for quantity in spec.quantities):
        for tallied in spec.quantities:
            if tallied.kind == "actuators":
                named_handles, named_labels = _named_handles(context, tallied.key)
                handles, labels = handles + named_handles, labels + named_labels
        ncol = min(3, len(labels))  # the actuator names are long: three columns fit the page's width
    figure, axes = _new_figure(
        panels, width=width, dpi=dpi, title=f"{title}\n{spec.title}", legend_rows=math.ceil(len(labels) / ncol)
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        quantity = panel.quantity
        assert quantity is not None
        _style_axis(axis, panel, top=index == 0)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
        ends: list[tuple] = []
        if panel.strip and quantity.kind == "actuators":
            drawn = _draw_actuator_strips(axis, context, quantity)
        elif panel.strip and quantity.kind == "k3":
            drawn = _draw_k3_strips(axis, context, quantity)
        elif quantity.kind == "k3":
            drawn = _draw_k3_single(axis, context, quantity)
        elif panel.strip:
            drawn = _draw_strips(axis, context, quantity)
        elif quantity.kind == "rollout" and context.comparison:
            ends = _draw_rollout_compare(axis, context, quantity)
            drawn = bool(ends)
        elif quantity.kind == "rollout":
            drawn = _draw_rollout_single(axis, context, quantity)
        elif context.comparison:
            ends = _draw_line_compare(axis, context, quantity, panel.foot, panel.member)
            drawn = bool(ends)
        elif quantity.kind == "count":
            drawn = _draw_count_single(axis, context, quantity)
        elif quantity.kind == "actuators":
            drawn = _draw_actuators_single(axis, context, quantity)
        elif quantity.kind == "training":
            drawn = _draw_training_single(axis, context, quantity)
        else:
            drawn = _draw_line_single(axis, context, quantity)
        if not drawn:
            column = (
                NAMED_CLASS_COLUMNS.get(quantity.key, ACTUATOR_COLUMN)
                if quantity.kind == "actuators"
                else f"{DIAGNOSTICS_FILENAME} {' / '.join(DIAGNOSTICS_SHARES[quantity.key])}"
                if quantity.kind == "rollout" and quantity.key in DIAGNOSTICS_SHARES
                else f"{POLICY_PROBE_FILENAME} {quantity.key}_*"
                if quantity.kind == "rollout"
                else "the left and right <foot>_hip_roll_mean_deg"
                if quantity.key.startswith("lr:") and quantity.key.endswith("hip_roll")
                else panel.member or quantity.key.replace("{foot}", panel.foot or "<foot>")
            )
            _absent(
                axis,
                _no_value_note(context, quantity, panel.foot, panel.member)
                or f"not recorded in these files ({column})",
            )
        elif not panel.strip:
            _draw_references(axis, context, quantity)
            if quantity.key == "actuator_force_frac_max":
                axis.set_ylim(0.0, 1.08)
            if quantity.log:
                axis.set_yscale("log")
                _log_ticks_auto(axis)
            elif quantity.min_span > 0:
                _hold_span(axis, quantity.min_span)
        _draw_marks(axis, context, top=index == 0, strip=panel.strip)
        if context.comparison:
            _end_labels(axis, ends)
        else:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _log_ticks(axis: Any) -> None:
    """Plain decimal tick labels on a log axis (``0.2``, not ``2x10^-1``)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    axis.yaxis.set_minor_formatter(NullFormatter())


def _log_ticks_auto(axis: Any) -> None:
    """:func:`_log_ticks`, or one tick per decade when the axis spans more than two decades (no crowding)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.autoscale_view()
    low, high = axis.get_ylim()
    if low > 0 and high / low > 100.0:
        axis.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    else:
        _log_ticks(axis)


def _std_segments(points: Sequence[Mapping[str, Any]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Index pairs to join: solid between adjacent periodic checkpoints at most :data:`POLICY_STD_JOIN_GAP` times
    the run's periodic spacing apart, a faint dotted connector across every other gap."""
    steps = [p["timesteps"] for p in points]
    periodic = [s for p, s in zip(points, steps) if p["kind"] == "periodic"]
    spacing = _spacing(np.asarray(periodic, dtype=float), 0.0) if len(periodic) > 1 else 0.0
    solid, dotted = [], []
    for i in range(len(points) - 1):
        both = points[i]["kind"] == "periodic" and points[i + 1]["kind"] == "periodic"
        if both and spacing > 0 and steps[i + 1] - steps[i] <= POLICY_STD_JOIN_GAP * spacing:
            solid.append((i, i + 1))
        else:
            dotted.append((i, i + 1))
    return solid, dotted


def _plot_std(
    axis: Any, points: Sequence[Mapping[str, Any]], values: np.ndarray, colour: str, style: Any, label: str | None
) -> None:
    markers = {"periodic": "o", "robust_best": "D", "best": "^", "final": "s"}
    x = np.asarray([p["timesteps"] for p in points], dtype=float) / 1e6
    solid, dotted = _std_segments(points)
    for i, j in dotted:
        axis.plot(x[[i, j]], values[[i, j]], color=colour, linestyle=":", linewidth=0.9, alpha=0.5)
    first = True
    for i, j in solid:
        axis.plot(
            x[[i, j]],
            values[[i, j]],
            color=colour,
            linestyle=style,
            linewidth=1.6,
            label=label if first else "_nolegend_",
        )
        first = False
    for kind, marker in markers.items():
        picks = [k for k, p in enumerate(points) if p["kind"] == kind]
        axis.plot(
            x[picks],
            values[picks],
            linestyle="none",
            marker=marker,
            markersize=5,
            color=colour,
            label=label if first and picks else "_nolegend_",
        )
        first = first and not picks


def _pairs(names: Sequence[str]) -> dict[str, tuple[int | None, int | None]]:
    """``{joint: (right index, left index)}`` of the actuator names (``r_``/``l_`` or ``right_``/``left_``)."""
    found: dict[str, list[int | None]] = {}
    for i, name in enumerate(names):
        stem = _stem(name)
        match = re.match(r"^(r|l|right|left)_(.+)$", stem)
        joint = match.group(2) if match else stem
        entry = found.setdefault(joint, [None, None])
        side = 1 if match and match.group(1) in ("l", "left") else 0
        entry[side] = i
    return {joint: (entry[0], entry[1]) for joint, entry in found.items()}


def _left_equals_right(stds: np.ndarray, pairs: Mapping[str, tuple[int | None, int | None]]) -> bool | None:
    """True when every left actuator's std equals its right one's at every checkpoint; ``None`` with no pair."""
    both = [(right, left) for right, left in pairs.values() if right is not None and left is not None]
    if not both or not stds.size:
        return None
    return all(np.allclose(stds[:, right], stds[:, left], rtol=1e-6, atol=0.0) for right, left in both)


def _std_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Per-actuator std at the checkpoints: one run's actuators, or one panel per key actuator across runs."""
    from matplotlib.lines import Line2D

    names = next((run.actuators for run in context.runs if run.actuators), None)
    markers = {"periodic": "o", "robust_best": "D", "best": "^", "final": "s"}
    marker_handles = [Line2D([], [], linestyle="none", marker=m, color=_INK_2) for m in markers.values()]
    marker_labels = [f"{kind} checkpoint" for kind in markers]
    connector = "solid: adjacent periodic checkpoints; dotted: a longer gap (nothing read between)"
    if not context.comparison or names is None:
        run = context.runs[0]
        points = [p for p in run.policy_std.get("checkpoints", []) if p["timesteps"] is not None]
        stds = np.asarray([p["std"] for p in points], dtype=float) if points else np.zeros((0, 0))
        labels = (
            [_stem(n) for n in run.actuators]
            if run.actuators
            else [f"actuator {i}" for i in range(stds.shape[1] if stds.size else 0)]
        )
        pairs = _pairs(labels) if run.actuators else {}
        equal = _left_equals_right(stds, pairs)
        read = f"std from {run.policy_std.get('read', 0)} of {run.policy_std.get('available', 0)} checkpoints"
        side_note = (
            "left = right at every checkpoint read, so one line per pair"
            if equal
            else "right solid, left dashed"
            if equal is False
            else ""
        )
        key = [i for i, n in enumerate(labels) if any(k in n for k in KEY_ACTUATORS)] if run.actuators else []
        rest = [i for i in range(len(labels)) if i not in key]
        groups = (
            (key, f"Legs and tail_3 ({side_note}; colour per joint); {read}"),
            (rest, f"The other actuators ({side_note}); {read}" if side_note else f"The other actuators; {read}"),
        )
        panels = [_Panel(None, None, heading, "std (action units, log)", 3.0) for _, heading in groups]
        handles, legend_labels = _single_handles(context)
        handles += marker_handles
        legend_labels += marker_labels
        ncol = 4
        figure, axes = _new_figure(
            panels,
            width=width,
            dpi=dpi,
            title=f"{title}\nPer-actuator policy std, exp(log_std), at the checkpoints ({connector})",
            legend_rows=math.ceil(len(legend_labels) / ncol),
        )
        for axis_index, (axis, panel, (indices, _)) in enumerate(zip(axes, panels, groups)):
            _style_axis(axis, panel, top=axis_index == 0)
            axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
            if not points or not indices:
                _absent(axis, "no per-actuator std: " + (run.policy_std.get("skipped") or "no actuator names"))
                _draw_marks(axis, context, top=axis_index == 0)
                continue
            joints: list[str] = []
            for i in indices:
                stem = labels[i]
                is_left = bool(re.match(r"^(l|left)_", stem))
                joint = re.sub(r"^(r|l|right|left)_", "", stem)
                if is_left and equal:
                    continue
                if joint not in joints:
                    joints.append(joint)
                fixed = next((k for k in KEY_ACTUATORS if k in joint), None) if axis_index == 0 else None
                colour = _KEY_COLOURS[fixed] if fixed else _OTHER_SERIES[joints.index(joint) % len(_OTHER_SERIES)]
                pair = pairs.get(joint, (None, None))
                label = f"{joint} (r = l)" if equal and None not in pair else stem
                _plot_std(axis, points, stds[:, i], colour, "--" if is_left else "-", label)
            axis.set_yscale("log")
            _log_ticks(axis)
            _draw_marks(axis, context, top=axis_index == 0)
            _legend(axis)
        axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
        _figure_legend(figure, handles, legend_labels, ncol)
        return figure

    pairs = _pairs([_stem(n) for n in names])
    all_stds = [
        np.asarray([p["std"] for p in run.policy_std.get("checkpoints", [])], dtype=float)
        for run in context.runs
        if run.actuators == names and run.policy_std.get("checkpoints")
    ]
    verdicts = [_left_equals_right(stds, pairs) for stds in all_stds]
    equal = bool(verdicts) and all(v is True for v in verdicts)

    def order(index: int) -> tuple[int, int, int]:
        stem = _stem(names[index])
        joint = next(i for i, k in enumerate(KEY_ACTUATORS) if k in stem)
        return joint, 1 if re.match(r"^(l|left)_", stem) else 0, index

    chosen = sorted(
        (
            i
            for i, n in enumerate(names)
            if any(k in n for k in KEY_ACTUATORS) and not (equal and re.match(r"^(l|left)_", _stem(n)))
        ),
        key=order,
    )
    reads = "; ".join(
        f"{run.label} {run.policy_std.get('read', 0)}/{run.policy_std.get('available', 0)}" for run in context.runs
    )
    panels = [
        _Panel(None, None, _stem(names[i]) + (" (left = right in every run)" if equal else ""), "std (log)", 2.2)
        for i in chosen
    ]
    handles, labels = _run_handles(context)
    handles += marker_handles
    labels += marker_labels
    ncol = 4
    figure, axes = _new_figure(
        panels,
        width=width,
        dpi=dpi,
        title=f"{title}\nPer-actuator policy std, exp(log_std), at each run's checkpoints ({connector})\n"
        f"std from checkpoints read/available: {reads}",
        legend_rows=math.ceil(len(labels) / ncol),
        columns=2,
        right=0.4,
    )
    for position, (axis, panel, index) in enumerate(zip(axes, panels, chosen)):
        _style_axis(axis, panel, top=position < 2)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
        for run_index, run in enumerate(context.runs):
            points = [p for p in run.policy_std.get("checkpoints", []) if p["timesteps"] is not None]
            if not points or run.actuators != names:
                continue
            values = np.asarray([p["std"][index] for p in points], dtype=float)
            _plot_std(axis, points, values, context.colours[run_index], context.styles[run_index], None)
        axis.set_yscale("log")
        _log_ticks(axis)
        _draw_marks(axis, context, top=position < 2)
    for axis in axes[-2:]:
        axis.set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure


# ---------------------------------------------------------------------------------------------- exploration and K3


def leg_actuator_indices(names: Sequence[str]) -> list[int]:
    """The leg actuators among *names*: a side prefix (:data:`_SIDE`) and no arm, claw or shoulder in the name."""
    return [index for index, name in enumerate(names) if _SIDE.match(name) and not _NOT_LEG.search(name)]


def exploration_std(run: RunHistory) -> dict[str, Any] | None:
    """The leg actuators' exploration std over training: ``policy_probe.npz``'s per-update ``std_per_actuator``,
    else the checkpoint zips' ``exp(log_std)`` (:func:`read_policy_std`); ``None`` without either or names.

    Returns ``source``, ``timesteps`` (U,), ``std`` (U, legs), ``names`` (the leg actuators), ``tied`` (each
    left-right pair bitwise equal at every point, as the mirror-symmetric PPO keeps them), and ``width`` and
    ``leg_indices`` (the action's width and the leg actuators' places in it).
    """
    probe = run.probe or {}
    if "std" in probe and "timesteps" in probe and run.probe_actuators:
        names, std, steps = run.probe_actuators, probe["std"], probe["timesteps"]
        source = f"{POLICY_PROBE_FILENAME} std_per_actuator (every PPO update; float32)"
    else:
        points = [p for p in run.policy_std.get("checkpoints", []) if p.get("timesteps") is not None]
        if not points or not run.actuators:
            return None
        names, std = run.actuators, np.asarray([p["std"] for p in points], dtype=float)
        steps = np.asarray([p["timesteps"] for p in points], dtype=np.int64)
        source = f"the checkpoint zips' exp(log_std) ({len(points)} checkpoints; no {POLICY_PROBE_FILENAME})"
    legs = leg_actuator_indices(names)
    if not legs or std.ndim != 2 or std.shape[1] != len(names):
        return None
    leg_names = [_stem(str(names[i])) for i in legs]
    pairs = []
    for name in leg_names:
        side, rest = _side(name)
        partner = f"{_PARTNER_SIDE[side]}_{rest}" if side is not None else None
        if side in _RIGHT_SIDES and partner in leg_names:
            pairs.append((leg_names.index(name), leg_names.index(partner)))
    values = std[:, legs]
    tied = bool(pairs) and all(np.array_equal(values[:, a], values[:, b]) for a, b in pairs)
    return {
        "source": source,
        "timesteps": steps,
        "std": values,
        "names": leg_names,
        "tied": tied,
        "width": len(names),
        "leg_indices": list(legs),
    }


def exploration_why(run: RunHistory) -> str:
    """Why :func:`exploration_std` has nothing for *run*."""
    probe = run.probe or {}
    if "std" in probe and "timesteps" in probe:
        names, source = run.probe_actuators, run.probe_actuator_source
    elif run.policy_std.get("checkpoints"):
        names, source = run.actuators or [], run.actuator_source
    else:
        return f"no leg actuator std: no {POLICY_PROBE_FILENAME} std_per_actuator and no checkpoint zip's log_std read"
    if not leg_actuator_indices(names):
        return f"no leg actuator named among the actuators ({source or 'no actuator names'})"
    return "no leg actuator std"


def exploration_summary(run: RunHistory) -> dict[str, Any]:
    """The JSON's ``exploration``: the leg actuators' std source, and at each judged K3 point (``source``
    ``judge``) each leg actuator's std: the point's own sigma (``own_sigma``, the judge's ``noise_matched_own``
    ``sigma_vector``, exp(log_std) of the very weights K3 rolled), else the last update (or checkpoint) at or before
    it, which at a final point is the update before the last ``train()``.  ``std_source`` says which."""
    found = exploration_std(run)
    if found is None:
        return {"recorded": False, "why": exploration_why(run)}
    steps, std = found["timesteps"], found["std"]
    at_k3 = []
    for point in _k3_points(run):
        own = point.get("own_sigma")
        entry: dict[str, Any] = {
            "source": "judge",
            "timesteps": int(point["timesteps"]),
            "kind": point.get("kind") or point.get("slot"),
        }
        if isinstance(own, list) and len(own) == found["width"]:
            entry["std_source"] = "the judge's noise_matched_own sigma_vector"
            entry["std_timesteps"] = int(point["timesteps"])
            entry["std"] = {name: float(own[column]) for name, column in zip(found["names"], found["leg_indices"])}
        else:
            earlier = np.flatnonzero(steps <= int(point["timesteps"]))
            if not earlier.size:
                continue
            index = int(earlier[-1])
            entry["std_source"] = found["source"]
            entry["std_timesteps"] = int(steps[index])
            entry["std"] = {name: float(std[index, column]) for column, name in enumerate(found["names"])}
        at_k3.append(entry)
    return {
        "recorded": True,
        "source": found["source"],
        "leg_actuators": found["names"],
        "pairs_tied": found["tied"],
        "points": int(steps.size),
        "reference": EXPLORATION_REFERENCE_STD,
        "leg_std_at_k3": at_k3,
    }


def _draw_exploration_std(axis: Any, context: _Context) -> str | None:
    """The leg actuators' std on a log axis (one run: a colour per joint, right solid, left dashed, a tied pair once;
    a comparison: each run's mean leg std), with the stance3 reference; returns why nothing was drawn, or ``None``."""
    drawn = False
    if not context.comparison:
        found = exploration_std(context.runs[0])
        if found is None:
            return exploration_why(context.runs[0])
        x = found["timesteps"] / 1e6
        styles = member_styles(found["names"])
        for column, name in enumerate(found["names"]):
            side, rest = _side(name)
            if found["tied"] and side is not None and side not in _RIGHT_SIDES:
                continue  # tied to its right partner: drawn once
            colour, style = styles[name]
            label = f"{rest} (r = l, tied)" if found["tied"] and side is not None else name
            dense = x.size > 40
            axis.plot(
                x,
                found["std"][:, column],
                color=colour,
                linestyle=style,
                linewidth=1.3 if dense else 1.6,
                marker=None if dense else "o",
                markersize=3,
                label=label,
            )
            drawn = True
    else:
        for index, run in enumerate(context.runs):
            found = exploration_std(run)
            if found is None:
                continue
            axis.plot(
                found["timesteps"] / 1e6,
                found["std"].mean(axis=1),
                color=context.colours[index],
                linestyle=context.styles[index],
                linewidth=1.5,
                label=run.label,
            )
            drawn = True
    if not drawn:
        return "; ".join(sorted({f"{run.label}: {exploration_why(run)}" for run in context.runs}))
    axis.axhline(EXPLORATION_REFERENCE_STD, color=_INK_2, linestyle="--", linewidth=1.1, zorder=1)
    from matplotlib.transforms import blended_transform_factory

    axis.text(
        0.006,
        EXPLORATION_REFERENCE_STD,
        f"stance3 line-2 floor {EXPLORATION_REFERENCE_STD:g} (not applied)",
        transform=blended_transform_factory(axis.transAxes, axis.transData),
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=_INK_2,
        bbox={"facecolor": _SURFACE, "alpha": 0.8, "edgecolor": "none", "pad": 0.6},
    )
    axis.set_yscale("log")
    _log_ticks_auto(axis)
    return None


def _draw_k3_falls(axis: Any, context: _Context) -> str | None:
    """Joint-space (diamonds) and own-sigma (crosses) falls per judged checkpoint, from the judge files named:
    filled markers with a dark edge; K3's bars (in the legend) where a point is 20 episodes, the K3 checkpoints
    annotated ``joint/own`` (stacked at one step).  Returns why nothing was drawn, or ``None``."""
    top, drawn, bars = 0.0, False, False
    for index, run in enumerate(context.runs):
        colours = (
            (_SERIES[0], _SERIES[1]) if not context.comparison else (context.colours[index], context.colours[index])
        )
        who = f"{run.label}: " if context.comparison else ""
        judged = _k3_points(run)
        if judged:
            x = np.asarray([p["timesteps"] for p in judged], dtype=float) / 1e6
            for key, marker, colour, name in (
                ("joint_falls", "D", colours[0], "judge joint-space falls"),
                ("own_falls", "P", colours[1], "judge own-sigma falls"),
            ):
                y = np.asarray([p[key] for p in judged], dtype=float)
                axis.plot(
                    x,
                    y,
                    linestyle="none",
                    marker=marker,
                    markersize=8,
                    markerfacecolor=colour,
                    markeredgecolor=_INK,
                    markeredgewidth=0.9,
                    zorder=5,
                    label=f"{who}{name}",
                )
                top = max(top, float(y.max()))
            drawn = True
            bars = bars or any(p.get("joint_episodes") == K3_EPISODES for p in judged)
        if not context.comparison:
            # Two judged points at one step are stacked above the higher of their marks.
            labelled = [
                p
                for p in judged
                if p.get("k3_slot") and p.get("joint_falls") is not None and p.get("own_falls") is not None
            ]
            anchor: dict[int, int] = {}
            for p in labelled:
                step = int(p["timesteps"])
                anchor[step] = max(anchor.get(step, 0), int(p["joint_falls"]), int(p["own_falls"]))
            level: dict[int, int] = {}
            for p in labelled:
                step = int(p["timesteps"])
                # At the right edge the label ends at its step, clear of the legend beside the axis.
                edge = context.xmax > 0 and step / 1e6 >= 0.96 * context.xmax
                axis.annotate(
                    f"{p['joint_falls']}/{p['own_falls']}",
                    (step / 1e6, anchor[step]),
                    xytext=(4 if edge else 0, 8 + 13 * level.get(step, 0)),
                    textcoords="offset points",
                    ha="right" if edge else "center",
                    va="bottom",
                    fontsize=8,
                    color=_INK,
                    zorder=6,
                    bbox={"facecolor": _SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 0.6},
                )
                level[step] = level.get(step, 0) + 1
            top = max([top, *(value + 0.6 * (level[step] - 1) for step, value in anchor.items())])
    if not drawn:
        return "no K3 source: no judge files named (--judged)"
    if bars:
        # In the legend, not written on the axis, where the markers at 2 falls would cover it.
        axis.axhline(
            float(K3_JOINT_MAX_FALLS),
            color=_INK_2,
            linestyle="--",
            linewidth=1.1,
            zorder=1,
            label=f"K3 bar: joint-space <= {K3_JOINT_MAX_FALLS} of {K3_EPISODES}",
        )
        axis.axhline(
            float(K3_OWN_MAX_FALLS),
            color=_INK_2,
            linestyle=":",
            linewidth=1.1,
            zorder=1,
            label=f"K3 bar: own-sigma <= {K3_OWN_MAX_FALLS} of {K3_EPISODES}",
        )
    axis.set_ylim(-0.6, max(float(K3_JOINT_MAX_FALLS) + 2.0, top + 2.0))
    return None


def _two_panel_figure(
    context: _Context, *, title: str, subtitle: str, panels: Sequence[_Panel], dpi: int, width: float
) -> tuple[Any, list[Any]]:
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels))
    figure, axes = _new_figure(
        panels, width=width, dpi=dpi, title=f"{title}\n{subtitle}", legend_rows=math.ceil(len(labels) / ncol)
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        _style_axis(axis, panel, top=index == 0)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
    figure._history_legend = (handles, labels, ncol)  # type: ignore[attr-defined]
    return figure, axes


def _exploration_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Page ``17_exploration_k3``: the leg actuators' exploration std over training above K3's noise falls."""
    panels = [
        _Panel(
            None,
            None,
            "Leg actuators' exploration std, exp(log_std)"
            + (": each run's mean over the leg actuators" if context.comparison else "")
            + " (log); dashed: the stance3 line-2 reference, not applied",
            "std (action units, log)",
            3.0,
        ),
        _Panel(
            None,
            None,
            "K3's noise falls of 20 at each judged checkpoint, from the judge files (--judged), a readout of the "
            "stance5 replication judge's K3 criterion, never a verdict",
            "falls",
            2.2,
        ),
    ]
    figure, axes = _two_panel_figure(
        context,
        title=title,
        subtitle="Exploration std beside K3: the policy's own noise and its robustness to K3's two noise tests",
        panels=panels,
        dpi=dpi,
        width=width,
    )
    for index, (axis, draw) in enumerate(zip(axes, (_draw_exploration_std, _draw_k3_falls))):
        why = draw(axis, context)
        if why:
            _absent(axis, why)
        _draw_marks(axis, context, top=index == 0)
        if context.comparison or index == 1 or why is None:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    handles, labels, ncol = figure._history_legend
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _draw_normalization(axis: Any, context: _Context, keys: Sequence[tuple[str, str, Any]], dense: bool) -> bool:
    """Per checkpoint, each of *keys* ``(field, label, marker)`` of the runs' ``obs_norm`` (log y); with *dense*, the
    probe's per-update ``shift_final_max`` faint behind."""
    drawn = False
    for index, run in enumerate(context.runs):
        points = [p for p in (run.obs_norm or {}).get("checkpoints", []) if p.get("timesteps") is not None]
        for name_key, label, marker in keys:
            have = [p for p in points if p.get(name_key) is not None and p[name_key] > 0]
            if not have:
                continue
            x = np.asarray([p["timesteps"] for p in have], dtype=float) / 1e6
            y = np.asarray([p[name_key] for p in have], dtype=float)
            colour = context.colours[index] if context.comparison else _SERIES[keys.index((name_key, label, marker))]
            name = f"{run.label}: {label}" if context.comparison else label
            axis.plot(x, y, color=colour, linewidth=1.4, marker=marker, markersize=4, label=name)
            drawn = True
        probe = (run.obs_norm or {}).get("probe")
        if dense and probe is not None and np.asarray(probe["shift_final_max"]).size:
            y = np.asarray(probe["shift_final_max"], dtype=float)
            ok = np.isfinite(y) & (y > 0)
            if ok.any():
                colour = context.colours[index] if context.comparison else _MUTED
                axis.plot(
                    np.asarray(probe["timesteps"], dtype=float)[ok] / 1e6,
                    y[ok],
                    color=colour,
                    linewidth=0.9,
                    alpha=0.55,
                    label=("policy_probe.npz per update (float32)" if not context.comparison else "_nolegend_"),
                )
                drawn = True
    if drawn:
        axis.set_yscale("log")
        _log_ticks_auto(axis)
    return drawn


def _normalization_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Page ``18_obs_normalization``: the observation normalization's drift per checkpoint."""
    top = [
        (f"{run.label}: " if context.comparison else "")
        + ", ".join(f"{d['dim']} {d['shift_prev_peak']:.3g}" for d in run.obs_norm["most_drifting_dims"])
        for run in context.runs
        if (run.obs_norm or {}).get("most_drifting_dims")
    ]
    drifting = "; the most drifting dimensions (peak |shift|): " + "; ".join(top) if top else ""
    panels = [
        _Panel(
            None,
            None,
            "Change from the checkpoint before, in normalized units: max and median over the observation dimensions "
            "of |mean_k - mean_k-1| / sqrt(var_k-1 + eps) (log)" + drifting,
            "normalized units (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            "Scale change from the checkpoint before: max and median over the dimensions of "
            "|0.5 ln((var_k + eps) / (var_k-1 + eps))| (log)",
            "|log scale| (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            "Distance from the end: max over the dimensions of the shift and the scale change against the final pickle "
            "(else the last one kept); faint: the same shift from policy_probe.npz at every PPO update (float32)",
            "normalized units (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            f"The probe's {NORMALIZATION_BANK_ROW} observation as each checkpoint's normalization sees it: its change "
            "from the checkpoint before, max and Euclidean norms over the clipped normalized input (log)",
            "normalized units (log)",
            2.2,
        ),
    ]
    figure, axes = _two_panel_figure(
        context,
        title=title,
        subtitle="Observation normalization drift per checkpoint, from the saved VecNormalize pickles (float64)",
        panels=panels,
        dpi=dpi,
        width=width,
    )
    specs: tuple[tuple[tuple[tuple[str, str, Any], ...], bool], ...] = (
        ((("shift_prev_max", "max over dims", "o"), ("shift_prev_median", "median over dims", "s")), False),
        ((("scale_prev_max", "max over dims", "o"), ("scale_prev_median", "median over dims", "s")), False),
        ((("shift_final_max", "shift, max over dims", "o"), ("scale_final_max", "scale, max over dims", "s")), True),
        ((("bank_change_inf", "max norm", "o"), ("bank_change_l2", "Euclidean norm", "s")), False),
    )
    reasons = sorted({str(run.obs_norm.get("why")) for run in context.runs if (run.obs_norm or {}).get("why")})
    for index, (axis, (keys, dense)) in enumerate(zip(axes, specs)):
        if not _draw_normalization(axis, context, keys, dense):
            _absent(
                axis,
                "; ".join(reasons)
                or "fewer than two saved VecNormalize pickles (or no probe bank row): nothing to compare",
            )
        _draw_marks(axis, context, top=index == 0)
        _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    handles, labels, ncol = figure._history_legend
    _figure_legend(figure, handles, labels, ncol)
    return figure


#: The gait page's line text: a fired flag in the status red, the context and notes in the secondary ink.
_GAIT_TEXT_PT = 9.0
_GAIT_LINE_IN = 0.165
_GAIT_MEMBER_STYLES = ("-", "--", ":", "-.")
#: The single-run stop panel draws at most this many joints (highest peak first) so its legend fits the panel.
_GAIT_STOP_JOINTS = 6


def _gait_trend(ledger: Mapping[str, Any], key: str, name: str = "median") -> tuple[np.ndarray, np.ndarray] | None:
    """``(steps in millions, values)`` of one per-evaluation series of a gait ledger, or ``None`` with no finite
    value."""
    trend = ledger.get("trend") or {}
    entry = trend.get(key)
    if not isinstance(entry, Mapping) or name not in entry:
        return None
    y = np.asarray(entry[name], dtype=float)
    if not np.isfinite(y).any():
        return None
    return np.asarray(trend["timesteps"], dtype=float) / 1e6, y


def _gait_keys(ledgers: Sequence[Mapping[str, Any]], test: Any) -> list[str]:
    """The trend keys of any ledger that pass *test*, in the first ledger's order."""
    keys: list[str] = []
    for ledger in ledgers:
        keys += [key for key in (ledger.get("trend") or {}) if key != "timesteps" and test(key) and key not in keys]
    return keys


def _gait_absent(ledgers: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> str:
    """Why a gait panel draws nothing: the first ledger's reason for one of *keys*, or its not-computed reason."""
    for ledger in ledgers:
        if not ledger.get("computed"):
            return f"not computed: {ledger.get('why')}"
        for key in keys:
            if key in (ledger.get("absent") or {}):
                return f"{key}: {ledger['absent'][key]}"
    return f"not recorded in these files ({', '.join(keys)})"


def _gait_ledger_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Page ``20_gait_ledger``: the gait ledger's lines above its per-evaluation trends (report only)."""
    ledgers = [ledger_of(run) for run in context.runs]
    text_width = width - _LEFT_IN - 0.4
    lines: list[tuple[str, str]] = []
    for index, (run, ledger) in enumerate(zip(context.runs, ledgers)):
        fired = {flag["text"] for flag in ledger.get("flags", []) if flag.get("fired")}
        if context.comparison:
            lines.append((f"{run.label}:", _INK))
        for number, line in enumerate(ledger.get("lines") or []):
            if context.comparison and number == 0 and index > 0:
                continue  # the report-only header once
            muted = line.startswith(("context", "Not ", "Absent", "Flags not", "GAIT LEDGER"))
            colour = _CRITICAL if line in fired else _INK_2 if muted else _INK
            for part in _wrap(line, text_width, _GAIT_TEXT_PT).split("\n"):
                lines.append((part, colour))
    requested = sorted({int(ledger.get("evaluations_requested") or GAIT_LEDGER_EVALUATIONS) for ledger in ledgers})
    window = "/".join(str(k) for k in requested)
    single = not context.comparison
    yaw = GAIT_YAW_COLUMN
    run_note = "" if single else " Runs: smoothed, each evaluation faint behind; the run's name at its line's end."
    panels = [
        _Panel(
            None,
            None,
            f"The ledger's gait lines over the last {window} evaluations (red: a report-only flag; its bar is a choice)",
            "",
            _GAIT_LINE_IN * max(1, len(lines)) + 0.1,
        ),
        _Panel(
            None,
            None,
            f"{yaw}: median over each evaluation's full-horizon episodes"
            + ("; dots: each episode" if single else "")
            + f"; shaded: the last {window} evaluations the lines pool; {GAIT_YAW_CAVEAT}."
            + run_note,
            "deg (+ left turn)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"Share of each evaluation's full-horizon episodes turning right ({yaw} < 0); dashed: VEER's bar, a choice "
            f"(a same-sign share >= {GAIT_LEDGER_BARS['VEER']:g} either way). Never smoothed",
            "share",
            _COUNT_IN,
        ),
        _Panel(None, None, f"{GAIT_LATERAL_COLUMN}: median." + run_note, "m (+ left)", _MEMBER_IN),
        _Panel(
            None,
            None,
            "leg_q_<left>_minus_<right>_<joint>_deg (the window-mean angle from home, left minus right): median"
            + ("" if single else " (solid hip pitch, dashed knee, dotted ankle)")
            + "."
            + run_note,
            "deg (+ left above right)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"Right over left, per episode then the median (log): <foot>_{_body.LEG_WORK_FIELD}"
            + (" (solid)" if not single else "")
            + " and <foot>_slip_m"
            + (" (dashed)" if not single else "")
            + f"; dashed grey: ASYMMETRY's bar on leg work, a choice (max/min > {GAIT_LEDGER_BARS['ASYMMETRY']:g})."
            + run_note,
            "right / left (log)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"{GAIT_ROLL_COLUMN}: median; dashed: LEAN's bar, a choice (|median| > {GAIT_LEDGER_BARS['LEAN']:g} deg)."
            + run_note,
            "deg (+ right side down)",
            _MEMBER_IN,
        ),
        _Panel(
            None,
            None,
            f"{ACTUATOR_FRACTION_COLUMN}: median (the named actuator's share of window steps at |action| >= "
            f"{SATURATION_ABS:g}); the {ACTUATOR_COLUMN} most named over the window in the legend." + run_note,
            "share",
            _MEMBER_IN,
        ),
        _Panel(
            None,
            None,
            "<joint>_stop_share: median"
            + (
                f", the joints above 0 at some evaluation (at most {_GAIT_STOP_JOINTS}, highest peak first)"
                if single
                else ", each run's largest joint"
            )
            + f"; dashed: ON STOP's bar, a choice ({GAIT_LEDGER_BARS['ON STOP']:g}, set on the share of steps, which "
            "is never below this share of substeps)." + run_note,
            "share of substeps",
            _MEMBER_IN,
        ),
        _Panel(None, None, f"{GAIT_HEAD_RATE_COLUMN}: median." + run_note, "deg/s", _MEMBER_IN),
    ]
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels))
    figure, axes = _new_figure(
        panels,
        width=width,
        dpi=dpi,
        title=f"{title}\nGait ledger: the gait columns of eval_episodes.csv over training (report only; no rollout)",
        legend_rows=math.ceil(len(labels) / ncol),
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        _style_axis(axis, panel, top=index == 1)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
    text_axis = axes[0]
    text_axis.set_axis_off()
    height = panels[0].height
    for number, (line, colour) in enumerate(lines):
        top = 1.0 - (number * _GAIT_LINE_IN + 0.04) / height
        text_axis.text(
            0.0, top, line, transform=text_axis.transAxes, ha="left", va="top", fontsize=_GAIT_TEXT_PT, color=colour
        )

    def plot_line(
        axis: Any, index: int, x: np.ndarray, y: np.ndarray, colour: str, style: Any, label: str | None
    ) -> tuple:
        if context.comparison:
            axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.22, label="_nolegend_")
            y = _smooth(y, context.smooth)
            axis.plot(x, y, color=colour, linestyle=style, linewidth=1.8, label="_nolegend_")
        else:
            axis.plot(
                x,
                y,
                color=colour,
                linestyle=style,
                linewidth=1.7,
                label=label,
                marker="o" if x.size < 40 else None,
                markersize=3,
            )
        finite = np.flatnonzero(np.isfinite(y))
        return (
            (float(x[finite[-1]]), float(y[finite[-1]]), context.runs[index].label, colour, style)
            if finite.size
            else ()
        )

    def shade(axis: Any) -> None:
        for ledger in ledgers:
            window_block = ledger.get("window") or {}
            if window_block:
                axis.axvspan(
                    window_block["from_timesteps"] / 1e6,
                    window_block["to_timesteps"] / 1e6,
                    color=_GRID,
                    alpha=0.55,
                    linewidth=0,
                    zorder=0,
                )

    def bar_lines(axis: Any, levels: Sequence[float], text: str) -> None:
        for number, level in enumerate(levels):
            axis.axhline(
                level,
                color=_INK_2,
                linestyle="--",
                linewidth=1.1,
                zorder=1,
                label=text if number == 0 else "_nolegend_",
            )

    def colour_of(index: int, member: int) -> tuple[str, Any]:
        if context.comparison:
            return context.colours[index], _GAIT_MEMBER_STYLES[member % len(_GAIT_MEMBER_STYLES)]
        return _SERIES[member % len(_SERIES)], "-"

    def draw(axis: Any, keys: Sequence[str], name: str = "median", member_styles: bool = False) -> list[tuple]:
        ends: list[tuple] = []
        for index, ledger in enumerate(ledgers):
            labelled = False
            for member, key in enumerate(keys):
                series = _gait_trend(ledger, key, name)
                if series is None:
                    continue
                colour, style = colour_of(index, member if (member_styles or single) else 0)
                if not member_styles and not single:
                    style = context.styles[index]
                end = plot_line(axis, index, *series, colour, style, key if single else None)
                if end and (single or not labelled):  # a comparison names each run once
                    ends.append(end)
                    labelled = True
        return ends

    drawn_axes = axes[1:]
    yaw_axis, share_axis, lateral_axis, offset_axis, ratio_axis, roll_axis, sat_axis, stop_axis, head_axis = drawn_axes
    results: list[tuple[Any, list[tuple], Sequence[str]]] = []
    # The signed yaw: each episode's dots behind one run's median.
    if single and ledgers[0].get("computed") and yaw in (ledgers[0].get("trend") or {}):
        run = context.runs[0]
        xs = [step / 1e6 for step, group in zip(run.steps.tolist(), run.fh_rows) for _ in group]
        ys = [_number(row.get(yaw)) for group in run.fh_rows for row in group]
        yaw_axis.scatter(xs, ys, s=5, color=_MUTED, alpha=0.5, linewidths=0, label="each episode", zorder=2)
    results.append((yaw_axis, draw(yaw_axis, [yaw]), [yaw]))
    # The share turning right, never smoothed.
    ends: list[tuple] = []
    for index, ledger in enumerate(ledgers):
        negative = _gait_trend(ledger, yaw, "negative")
        n = _gait_trend(ledger, yaw, "n")
        if negative is None or n is None:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(n[1] > 0, negative[1] / np.where(n[1] > 0, n[1], 1.0), np.nan)
        colour = context.colours[index] if context.comparison else _SERIES[1]
        style = context.styles[index] if context.comparison else "-"
        share_axis.plot(
            negative[0],
            share,
            color=colour,
            linestyle=style,
            linewidth=1.7,
            label="turning right" if single else "_nolegend_",
            marker="o" if share.size < 40 else None,
            markersize=3,
        )
        finite = np.flatnonzero(np.isfinite(share))
        if finite.size:
            ends.append(
                (float(negative[0][finite[-1]]), float(share[finite[-1]]), context.runs[index].label, colour, style)
            )
    if ends:
        bar_lines(share_axis, [GAIT_LEDGER_BARS["VEER"], 1.0 - GAIT_LEDGER_BARS["VEER"]], "VEER bar (a choice)")
        share_axis.set_ylim(-0.04, 1.04)
    results.append((share_axis, ends, [yaw]))
    results.append((lateral_axis, draw(lateral_axis, [GAIT_LATERAL_COLUMN]), [GAIT_LATERAL_COLUMN]))
    offsets = _gait_keys(ledgers, lambda key: _LR_COLUMN.match(key) is not None)
    results.append(
        (
            offset_axis,
            draw(offset_axis, offsets, member_styles=True),
            offsets or ["leg_q_<left>_minus_<right>_<joint>_deg"],
        )
    )
    ratios = _gait_keys(ledgers, lambda key: "_over_" in key)
    ratio_ends = draw(ratio_axis, ratios, member_styles=True)
    if ratio_ends:
        ratio_axis.set_yscale("log")
        ratio_axis.axhline(1.0, color=_AXIS, linewidth=0.9, zorder=1)
        bar = GAIT_LEDGER_BARS["ASYMMETRY"]
        bar_lines(ratio_axis, [bar, 1.0 / bar], "ASYMMETRY bar on leg work (a choice)")
        _log_ticks_auto(ratio_axis)
    results.append((ratio_axis, ratio_ends, ratios or [f"<right>_over_<left>_{_body.LEG_WORK_FIELD}"]))
    roll_ends = draw(roll_axis, [GAIT_ROLL_COLUMN])
    if roll_ends:
        bar_lines(roll_axis, [GAIT_LEDGER_BARS["LEAN"], -GAIT_LEDGER_BARS["LEAN"]], "LEAN bar (a choice)")
    results.append((roll_axis, roll_ends, [GAIT_ROLL_COLUMN]))
    sat_ends = draw(sat_axis, [ACTUATOR_FRACTION_COLUMN])
    if sat_ends and single:
        named = (ledgers[0].get("metrics") or {}).get(ACTUATOR_COLUMN) or {}
        if named.get("most_named"):
            ties = list(named.get("most_named_ties") or [])
            sat_axis.plot(  # one actuator a line: the legend sits in the right margin
                [],
                [],
                linestyle="none",
                label=f"most named ({named['most_named_episodes']} {'each ' if ties else ''}of {named['episodes']}):\n"
                + "\n".join([named["most_named"], *ties]),
            )
    results.append((sat_axis, sat_ends, [ACTUATOR_FRACTION_COLUMN]))
    stops = _gait_keys(ledgers, lambda key: key.endswith("_stop_share"))
    stop_ends: list[tuple] = []
    if single:
        peaks = {key: float(np.nanmax(s[1])) for key in stops if (s := _gait_trend(ledgers[0], key)) is not None}
        # The joints above 0 at some evaluation, highest peak first; at most one colour each, the rest named.
        moving = sorted((key for key, peak in peaks.items() if peak > 0.0), key=lambda key: -peaks[key])
        stop_ends = draw(stop_axis, moving[:_GAIT_STOP_JOINTS])
        if len(moving) > _GAIT_STOP_JOINTS:
            stop_axis.plot(
                [],
                [],
                linestyle="none",
                label=f"+{len(moving) - _GAIT_STOP_JOINTS} more above 0 (JSON trend)",
            )
        stop_note = f"0 at every evaluation ({len(stops)} <joint>_stop_share columns)" if stops and not moving else None
    else:
        for index, ledger in enumerate(ledgers):
            series = [s for key in stops if (s := _gait_trend(ledger, key)) is not None]
            if not series:
                continue
            x = series[0][0]
            y = np.fmax.reduce(np.vstack([s[1] for s in series]), axis=0)  # nan where every joint is nan
            end = plot_line(stop_axis, index, x, y, context.colours[index], context.styles[index], None)
            if end:
                stop_ends.append(end)
        stop_note = None
    if stop_ends:
        bar_lines(stop_axis, [GAIT_LEDGER_BARS["ON STOP"]], "ON STOP bar (a choice)")
    results.append((stop_axis, stop_ends, stops or ["<joint>_stop_share"]))
    results.append((head_axis, draw(head_axis, [GAIT_HEAD_RATE_COLUMN]), [GAIT_HEAD_RATE_COLUMN]))
    for number, (axis, axis_ends, keys) in enumerate(results):
        if axis_ends:
            shade(axis)
            if axis not in (share_axis, ratio_axis, stop_axis, sat_axis, head_axis):
                axis.axhline(0.0, color=_AXIS, linewidth=0.9, zorder=1)
        elif axis is stop_axis and stop_note:
            _absent(axis, stop_note)
        else:
            _absent(axis, _gait_absent(ledgers, keys))
        _draw_marks(axis, context, top=number == 0)
        if context.comparison:
            _end_labels(axis, axis_ends)
        else:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _colours(runs: Sequence[RunHistory]) -> tuple[list[str], str]:
    """One colour per run: by seed when every run records one and no (seed, group) repeats, else by position."""
    seeds = [run.seed for run in runs]
    keys = [(run.seed, run.group) for run in runs]
    if all(seed is not None for seed in seeds) and len(set(keys)) == len(keys) and len(set(seeds)) <= len(_SERIES):
        order = sorted(set(seeds))  # type: ignore[type-var]
        return [_SERIES[order.index(seed)] for seed in seeds], "colour per seed, line style per group"
    return [_SERIES[i % len(_SERIES)] for i in range(len(runs))], "colour per run, line style per group"


#: The actuators drawn in their own colour (the most-named first); the rest share :data:`_OTHER_ACTUATORS`' grey.
NAMED_COLOURS = 6
_OTHER_ACTUATORS = "other actuators"
#: The named actuators' colours: the palette less the handoff green and the alarm red, from its far end, so the
#: most-named actuator is not the first runs' blue or orange.
_NAMED_SERIES = tuple(reversed(_OTHER_SERIES[:-1]))


def _named_colours(runs: Sequence[RunHistory], key: str = "flagged_actuators") -> dict[str, str]:
    """A fixed colour per label the runs' flagged episodes name, by how many name it over every run (then by label).

    The first :data:`NAMED_COLOURS` take :data:`_NAMED_SERIES` in order (never
    cycled) and the rest share a mid grey; :data:`UNMEASURED_ACTUATOR` is a
    dark grey and :data:`NOT_RECORDED_ACTUATOR` a light one.  A label only
    :func:`most_named` gives (``+/-`` for an actuator's ``+`` and ``-``
    episodes tied in one evaluation) comes after the counted ones.
    """
    named = [entry for run in runs for entry in run.evaluations.get(key) or []]
    counts = tally(named)
    unnamed = {UNMEASURED_ACTUATOR: _INK_2, NOT_RECORDED_ACTUATOR: _AXIS}
    ranked = [label for label in counts if label not in unnamed]
    ranked += sorted({label for entry in named if (label := most_named(entry)) is not None} - set(counts))
    colours = {label: _NAMED_SERIES[i] if i < NAMED_COLOURS else _MUTED for i, label in enumerate(ranked)}
    colours.update({label: colour for label, colour in unnamed.items() if label in counts})
    return colours


def _make_context(runs: Sequence[RunHistory], *, marks: Sequence[int], smooth: int) -> _Context:
    """The drawing context of *runs*: one run's pages, or a comparison (colours, line styles, smoothing)."""
    if len(runs) > MAX_RUNS:
        raise ValueError(f"at most {MAX_RUNS} runs per comparison (one categorical colour each), not {len(runs)}")
    comparison = len(runs) > 1
    groups: list[str] = []
    for run in runs:
        if (run.group or "") not in groups:
            groups.append(run.group or "")
    colours, colour_note = _colours(runs)
    return _Context(
        runs=runs,
        marks=marks,
        comparison=comparison,
        smooth=max(1, int(smooth)) if comparison else 1,
        xmax=max((run.last_step for run in runs), default=0) / 1e6,
        colours=colours,
        styles=[_GROUP_STYLES[groups.index(run.group or "") % len(_GROUP_STYLES)] for run in runs],
        colour_note=colour_note,
        named_colours=_named_colours(runs),
        label_colours={key: _named_colours(runs, key) for key in NAMED_CLASS_COLUMNS},
    )


def render_pages(
    runs: Sequence[RunHistory],
    *,
    title: str,
    marks: Sequence[int],
    smooth: int = 5,
    dpi: int = DEFAULT_DPI,
    width: float = 12.0,
) -> tuple[list[Page], list[str]]:
    """Every page of *runs*: one run's page set, or the comparison set when there are several.

    Returns the pages and the errors (one per page that failed; a failure costs that page only).
    """
    import matplotlib

    context = _make_context(runs, marks=marks, smooth=smooth)
    comparison, colour_note = context.comparison, context.colour_note
    sizes = sorted({n for run in runs for n in run.episodes_per_evaluation})
    episodes = (
        "no evaluation recorded"
        if not sizes
        else f"{sizes[0]} episodes per evaluation"
        if len(sizes) == 1
        else f"{sizes[0]} to {sizes[-1]} episodes per evaluation"
    )
    odd = [size for size in sizes if size != SATURATION_RULE_EPISODES]
    saturation_note = f"; these evaluations hold {', '.join(map(str, sizes))}" if odd else ""
    unnamed = [run.label for run in runs if run.evaluations.get("flagged_actuators") is None]
    named_note = (
        ""
        if not unnamed
        else f" ({'this ledger' if len(runs) == 1 else ', '.join(unnamed)} "
        f"{'records' if len(runs) == 1 or len(unnamed) == 1 else 'record'} no {ACTUATOR_COLUMN} beside "
        "screen_v2_reasons: an older ledger, or no screen, so no actuator is named)"
    )
    unrecorded = [run.label for run in runs if run.rollout_shares is None]
    rollout_note = (
        ""
        if not unrecorded
        else f" ({'this run' if len(runs) == 1 else ', '.join(unrecorded)}: no {POLICY_PROBE_FILENAME} rollout_* "
        "arrays, an older run or no probe, so those panels are absent)"
    )
    gaps = [run.label for run in runs if _rollout_gap(run)]
    if gaps:
        rollout_note += (
            f" ({'this run' if len(runs) == 1 else ', '.join(gaps)}: some rollouts not measured, said on the panel: "
            f"a resume kept rows from a {POLICY_PROBE_FILENAME} written before the arrays, or a buffer pass failed)"
        )
    untrained = [run.label for run in runs if run.training_saturation is None]
    training_note = (
        ""
        if not untrained
        else f" ({'this run' if len(runs) == 1 else ', '.join(untrained)}: no per-actuator shares in "
        f"{DIAGNOSTICS_FILENAME}, a run from before them, so that panel is absent)"
    )
    unposed = [run.label for run in runs if "head_tip_height_mean_m" not in run.evaluations.get("columns", {})]
    posture_parts = []
    if unposed:
        posture_parts.append(
            f"{'this ledger' if len(runs) == 1 else ', '.join(unposed)} "
            f"{'records' if len(runs) == 1 or len(unposed) == 1 else 'record'} none: an older ledger, or a model "
            "whose evaluation runs no recorder, so "
            + (
                "those panels are absent"
                if len(runs) == 1
                else f"{'its' if len(unposed) == 1 else 'their'} series are absent"
            )
        )
    posture_parts += [
        f"{'this ledger' if len(runs) == 1 else run.label} reads nan on every episode in "
        f"{', '.join(run.posture_unmeasured)} ({POSTURE_UNMEASURED_REASON}), drawn as absent"
        for run in runs
        if run.posture_unmeasured
    ]
    posture_note = f" ({'; '.join(posture_parts)})" if posture_parts else ""
    judged = [run for run in runs if _k3_points(run)]
    k3_note = (
        ""
        if not judged
        else " The last panel is a readout of the stance5 replication judge's K3 criterion from the judge files named "
        f"for {'this run' if len(runs) == 1 else ', '.join(run.label for run in judged)} ({_judges_text(judged)}; "
        f"{K3_CRITERIA_FILE}: {K3_CRITERION}, the same K3 as stance3's to stance5's): the judge's own perturbation "
        "panels on spawns 3042-3061 at each judged checkpoint, not these deterministic evaluations, and never a "
        "verdict (the scorer decides whether a run holds)."
    )
    unbodied = [run.label for run in runs if not body_columns(list(run.evaluations.get("columns", {})))]
    body_parts = []
    if unbodied:
        body_parts.append(
            f"{'this ledger' if len(runs) == 1 else ', '.join(unbodied)} "
            f"{'records' if len(runs) == 1 or len(unbodied) == 1 else 'record'} none: an older ledger, or a model whose "
            "evaluation runs no recorder, so "
            + (
                "those panels are absent"
                if len(runs) == 1
                else f"{'its' if len(unbodied) == 1 else 'their'} series are absent"
            )
        )
    body_parts += [
        f"{'this ledger' if len(runs) == 1 else run.label} reads nan on every episode in {len(run.body_unmeasured)} body "
        f"columns ({BODY_UNMEASURED_REASON}), drawn as absent and listed in the JSON's absent"
        for run in runs
        if run.body_unmeasured
    ]
    body_note = f" ({'; '.join(body_parts)})" if body_parts else ""
    targets = _common(run.head_target for run in runs)
    fields = {
        "episodes": episodes,
        "rollout_note": rollout_note,
        "training_note": training_note,
        "band": _band_text(runs, "lower", "upper"),
        "pad_band": _band_text(runs, "pad_lower", "pad_upper"),
        "saturation_note": saturation_note,
        "named_note": named_note,
        "posture_note": posture_note,
        "k3_note": k3_note,
        "body_note": body_note,
        "head_target": ("none recorded" if not targets else ", ".join(f"{value:g} m" for value in targets)),
    }
    pages: list[Page] = []
    errors: list[str] = []

    def draw(spec: PageSpec) -> None:
        try:
            figure = _page_figure(spec, context, title=title, dpi=dpi, width=width)
            caption = spec.caption.format(**fields)
            if comparison:
                caption += f" Runs: {colour_note}; each run's name sits at its line's end."
            pages.append(Page(spec.name, spec.title, caption, _png(figure, dpi)))
        except Exception as exc:  # noqa: BLE001 - a failure costs this page only
            logger.warning("training history page %s failed: %s", spec.name, exc)
            errors.append(f"{spec.name}: {type(exc).__name__}: {exc}")

    with matplotlib.rc_context({"font.family": "DejaVu Sans", "figure.facecolor": "white"}):
        for spec in PAGES:
            draw(spec)
        try:
            figure = _std_figure(context, title=title, dpi=dpi, width=width)
            sources = sorted({run.actuator_source for run in runs if run.actuator_source})
            caption = (
                "exp(log_std) of each checkpoint's policy.pth (robust_best, best, final and up to "
                f"{POLICY_STD_MAX_PERIODIC} saved periodic checkpoints), in action units, log scale. Solid "
                "lines join adjacent periodic checkpoints only; a dotted connector crosses a longer gap, where "
                "nothing was read. Actuator names: " + ("; ".join(sources) or "none") + "."
            )
            pages.append(Page("10_policy_std", "Per-actuator policy std", caption, _png(figure, dpi)))
        except Exception as exc:  # noqa: BLE001
            logger.warning("training history page 10_policy_std failed: %s", exc)
            errors.append(f"10_policy_std: {type(exc).__name__}: {exc}")
        for spec in (*POSTURE_PAGES, *BODY_PAGES):
            draw(spec)
        for name, page_title, figure_of, caption in (
            (
                EXPLORATION_PAGE,
                "Exploration std of the leg actuators beside K3",
                _exploration_figure,
                "Above: each leg actuator's exploration noise exp(log_std), from policy_probe.npz at every PPO update "
                "where the run kept it (float32), else from the saved checkpoint zips (at most "
                f"{POLICY_STD_MAX_PERIODIC} periodic and the named ones); a left-right pair in one colour (right "
                "solid, left dashed), drawn once when the two are bitwise equal throughout (the mirror-symmetric "
                f"PPO ties them); dashed: {EXPLORATION_REFERENCE_STD:g}, the stance3 design's line-2 floor on hip "
                "pitch, knee and ankle, a reference only (no stage applies it). Below: K3's two noise tests at each "
                "checkpoint judged in the judge files named (--judged): joint-space falls (diamonds) and own-sigma "
                "falls (crosses) of 20; K3's bars (joint <= 2, own <= 1, in the legend) where a point has 20 "
                "episodes, and joint/own written at K3's checkpoints (6,291,456 and the final). A readout of the "
                "stance5 replication judge's K3 criterion, never a verdict: the offline judge's K3 is the K3 of "
                "record. The JSON's exploration.leg_std_at_k3 gives each leg actuator's std at every judged K3 point: "
                "the point's own sigma (the judge's noise_matched_own sigma_vector) where it is recorded, else the "
                "last update at or before it (at a final point, the update before the last train()), its std_source "
                "saying which.",
            ),
            (
                NORMALIZATION_PAGE,
                "Observation normalization drift per checkpoint",
                _normalization_figure,
                "From each periodic and the final VecNormalize pickle (the pairs the judges load), read "
                "through a stub unpickler that resolves numpy's array helpers to records and SB3's and gymnasium's "
                "classes to inert stand-ins, runs none of their code and decodes the statistics from their raw bytes "
                "as plain numbers (nothing else is unpickled): per checkpoint and observation dimension, the change "
                "of a fixed raw input in normalized units against the checkpoint before (shift) and the change of "
                "scale, their maximum and median over the dimensions (the flat ones, which never move, included), "
                "both against the final pickle too, and the "
                f"probe bank's {NORMALIZATION_BANK_ROW} observation as each normalization sees it; policy_probe.npz's "
                "per-update statistics (float32) give the dense distance from the final pickle. A checkpoint "
                "retention pruned is simply absent; without pickles the probe's rows alone are drawn. The JSON's "
                "obs_normalization names the three most drifting dimensions (by the checkpoint's mirror_map.json "
                f"observation names), the dimensions with variance under {FLAT_VARIANCE:g}, and whether each pickle "
                "cast to float32 equals the probe row at its step.",
            ),
        ):
            try:
                figure = figure_of(context, title=title, dpi=dpi, width=width)
                text = caption + (f" Runs: {colour_note}." if comparison else "")
                pages.append(Page(name, page_title, text, _png(figure, dpi)))
            except Exception as exc:  # noqa: BLE001 - a failure costs this page only
                logger.warning("training history page %s failed: %s", name, exc)
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        for spec in DYNAMICS_PAGES:
            draw(spec)
        try:
            figure = _gait_ledger_figure(context, title=title, dpi=dpi, width=width)
            caption = (
                "From eval_episodes.csv's full-horizon episodes, as every page reduces them: no rollout and no other "
                "reader. Above, the gait ledger's lines over the run's last evaluations (the JSON's gait_ledger block "
                "holds every number, its trend and its rules): the window's signed yaw (window_yaw_change_signed_deg, "
                "+ left), led by its same-sign share because it runs from the settle step to the episode end and so "
                "includes steering toward the task's target and the tail of the start-up (magnitude includes target "
                "steering); the lateral displacement (+ left); the left-minus-right hip pitch, knee and ankle; the "
                "right-over-left ratios of <foot>_leg_work_abs_j and <foot>_slip_m, per episode then the median; the "
                "pelvis roll (+ right side down); the actuator saturated_actuator names and saturated_actuator_fraction; "
                "each <joint>_stop_share (a share of substeps); head_angular_rate_rms_dps. Below, each per evaluation "
                "(its median). Report only: no gate, checkpoint choice or training input reads it. The flags (VEER, "
                "ASYMMETRY, LEAN, ON STOP) use the gait "
                "report's bars where these files hold the quantity, each a choice set on three seeds and three "
                "hand-built walks, not validated, and are evaluated on a locomote stage only. Not in these files: "
                f"{GAIT_LEDGER_NOT_SHOWN}; a rolled gait panel measures them."
                + (f" Runs: {colour_note}." if comparison else "")
            )
            pages.append(Page(GAIT_LEDGER_PAGE, "Gait ledger", caption, _png(figure, dpi)))
        except Exception as exc:  # noqa: BLE001 - a failure costs this page only
            logger.warning("training history page %s failed: %s", GAIT_LEDGER_PAGE, exc)
            errors.append(f"{GAIT_LEDGER_PAGE}: {type(exc).__name__}: {exc}")
    return pages, errors


# ---------------------------------------------------------------------------------------------- HTML

_CSS = """
:root { --bg:#f9f9f7; --card:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --line:#e1e0d9;
  --accent:#2a78d6; --bad:#d03b3b; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0d0d0d; --card:#1a1a19;
  --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --line:#2c2c2a; --accent:#3987e5; --bad:#e66767;
  color-scheme: dark; } }
:root[data-theme="dark"] { --bg:#0d0d0d; --card:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781;
  --line:#2c2c2a; --accent:#3987e5; --bad:#e66767; color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1260px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; } h3 { font-size:15px; margin:20px 0 6px; }
p, li { color:var(--ink2); max-width:80ch; }
.sub { color:var(--ink2); margin:0 0 16px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:4px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--ink2); font-weight:600; }
.alarm { color:var(--bad); font-weight:600; }
figure { margin:20px 0; background:#ffffff; border:1px solid var(--line); border-radius:8px; padding:8px; }
figure img { max-width:100%; height:auto; display:block; margin:0 auto; }
figcaption { color:#52514e; font-size:13.5px; padding:6px 4px 2px; max-width:110ch; }
code { font-size:12.5px; }
nav a { color:var(--accent); margin-right:12px; font-size:13.5px; }
"""


def _std_order(key: str) -> tuple[int, int, str]:
    """A std column's place: by joint in :data:`KEY_ACTUATORS`' order, right before left."""
    stem = key[len("std_") :]
    joint = next((i for i, k in enumerate(KEY_ACTUATORS) if k in stem), len(KEY_ACTUATORS))
    return joint, 1 if re.match(r"^(l|left)_", stem) else 0, stem


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "–"
        if abs(value) >= 1000 or (value == int(value) and abs(value) >= 1):
            return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:g}"
        return f"{value:.{digits}g}"
    if isinstance(value, int):
        return f"{value:,}"
    return html.escape(str(value))


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


#: The checkpoint table's columns after the counts: ``(row key, header, scale)``; the per-foot ones are added per run.
_TABLE_VALUES: tuple[tuple[str, str, float], ...] = (
    (ACTUATOR_FRACTION_COLUMN, "sat. fraction", 1.0),
    (f"{ACTUATOR_FRACTION_COLUMN}_worst", "sat. fraction worst", 1.0),
    ("max_sole_cop_fore_aft", "pad rail mean", 1.0),
    ("max_sole_cop_fore_aft_worst", "pad rail worst", 1.0),
    ("max_sole_tilt_deg", "tilt", 1.0),
    ("max_sole_tilt_deg_worst", "tilt worst", 1.0),
    ("max_sole_corner_lift_m", "lift mm", 1000.0),
    ("max_sole_corner_lift_m_worst", "lift worst mm", 1000.0),
)
_COUNT_HEADERS = {
    "episodes": "episodes",
    "full_horizon": "full horizon",
    "clean": "clean",
    "falls": "falls",
    "saturated": "sat. flags",
    "max_sole_cop_fore_aft_over_bar": "over pad bar",
    "foot_cop_outside_band": "outside band",
    "sole_cop_outside_pad_band": "outside pad band",
    "max_sole_tilt_deg_over_bar": "over tilt bar",
    "max_sole_corner_lift_m_over_bar": "over lift bar",
}


#: The checkpoint table's head posture and judge columns: ``(row key, header)``, shown where a row has them.
_POSTURE_HEADERS: tuple[tuple[str, str], ...] = (
    ("head_tip_height_mean_m", "head tip m"),
    ("head_tip_height_min_m_worst", "head tip lowest m"),
    ("neck_pitch_mean_deg", "neck pitch"),
    ("head_pitch_mean_deg", "head pitch"),
)
_JUDGE_HEADERS: tuple[tuple[str, str], ...] = (
    ("judge_joint_falls", "judge joint"),
    ("judge_own_falls", "judge own"),
    ("tail_tip_chord_mean_deg", "tail chord deg"),
    ("legs_work_abs_j", "legs work J"),
)


def _normalization_table(run: Mapping[str, Any]) -> str:
    """The run's normalization drift per checkpoint as HTML (the page's numbers and the three most drifting dims)."""
    record = run.get("obs_normalization")
    if not isinstance(record, Mapping) or not record.get("checkpoints"):
        return ""
    rows = [
        [
            html.escape(str(point.get("name"))),
            _fmt(point.get("timesteps")),
            _fmt(point.get("shift_prev_max")),
            _fmt(point.get("shift_prev_median")),
            _fmt(point.get("scale_prev_max")),
            _fmt(point.get("shift_final_max")),
            _fmt(point.get("bank_change_inf")),
            html.escape(", ".join(f"{d['dim']} {d['shift']:.3g}" for d in point.get("shift_prev_top") or []) or "–"),
        ]
        for point in record["checkpoints"]
    ]
    probe = record.get("probe") or {}
    note = (
        f" The probe's rows equal the pickles cast to float32 at {probe.get('pickle_checks_equal')} of "
        f"{len(probe.get('pickle_checks') or [])} shared steps."
        if probe
        else ""
    )
    return (
        f"<h3>{html.escape(str(run['label']))}: observation normalization drift</h3><p>Observation names: "
        f"{html.escape(str(record.get('labels_source')))}.{html.escape(note)}</p>"
        + _table(
            ["pickle", "step", "shift max", "shift median", "scale max", "from final", "statue row max", "top dims"],
            rows,
        )
    )


def _k3_table(run: Mapping[str, Any]) -> str:
    """The run's judge K3 readout as HTML: the source, each judged checkpoint's falls, K3's checkpoints marked."""
    k3 = run.get("judge_k3")
    if not isinstance(k3, Mapping):
        return ""
    rows = []
    for point in k3.get("checkpoints") or []:
        within = ""
        if point.get("k3_slot") and point.get("within_bar_withheld"):
            within = f"withheld: {point['within_bar_withheld']}"
        elif point.get("k3_slot"):
            within = "; ".join(
                f"{name} {'within' if point.get(key) else 'over'}"
                for name, key in (("joint", "joint_within_bar"), ("own", "own_within_bar"))
            )
        rows.append(
            [
                html.escape(str(point.get("file"))),
                html.escape(str(point.get("judge") or point.get("schema"))),
                _fmt(point.get("timesteps")),
                "K3" if point.get("k3_slot") else "report only",
                f"{point.get('joint_falls')} / {point.get('joint_episodes')}",
                f"{point.get('own_falls')} / {point.get('own_episodes')}",
                html.escape(within or "–"),
            ]
        )
    skipped = "; ".join(f"{entry['file']}: {entry['why']}" for entry in k3.get("skipped") or [])
    parts = [
        f"<h3>{html.escape(str(run['label']))}: judge K3 readout</h3>",
        f"<p>From <code>{html.escape(str(k3.get('source')))}</code>. K3, the stance5 replication judge's criterion "
        f"({html.escape(str(k3.get('criteria_file')))}; the same K3 as stance3's to stance5's): "
        f"{html.escape(str(k3.get('criterion')))}. A readout of the judge's records against K3's bars, never a "
        "verdict: the scorer decides whether a run holds, under the criteria's missing-file and run-handling rules, "
        "which are not applied here."
        + (f" Skipped: {html.escape(skipped)}." if skipped else "")
        + (f" {html.escape(str(k3['why']))}." if k3.get("why") else "")
        + "</p>",
    ]
    if rows:
        parts.append(
            _table(
                ["judge file", "judge", "checkpoint", "read by", "joint-space falls", "own-sigma falls", "K3 bars"],
                rows,
            )
        )
    return "".join(parts)


def _fmt_named(counts: Any) -> str:
    """A ``flagged_actuators`` entry as table text: ``tail_3_pitch_act + 5; r_ankle_act - 1``, ``none`` or ``–``."""
    if not isinstance(counts, Mapping):
        return "–"
    if not counts:
        return "none"
    return html.escape("; ".join(f"{label} {count}" for label, count in counts.items()))


def _robot_health_table(run: Mapping[str, Any]) -> str:
    """Start a separate set of comparison tables when the hardware profile changes."""
    sections = [f"<h3>{html.escape(str(run['label']))}</h3>"]
    for digest, panels in groupby(run["robot_health"][-6:], key=lambda row: row.get("hardware_digest")):
        if digest:
            sections.append(f"<p>Hardware profile <code>{_fmt(digest)}</code></p>")
        else:
            sections.append("<p>Hardware profile unavailable or predates profile tracking.</p>")
        sections.append(_robot_profile_tables(list(panels)))
    return "".join(sections)


def _robot_profile_tables(panels: Sequence[Mapping[str, Any]]) -> str:
    """Show the drive with the worst limit exposure and the highest RMS drive separately."""
    drive_fields = {
        "actuator": "worst drive",
        "episode": "episode",
        "outcome": "outcome",
        "family": "command",
        "speed_band": "speed band (m/s)",
        "peak_fraction": "peak / cap",
        "first_near_limit_s": "first hit (s)",
        "near_limit_ms": "near limit (ms)",
        "longest_near_limit_ms": "longest (ms)",
    }
    headers = ["step", "measured / total", "affected", *drive_fields.values(), "highest RMS drive", "RMS (N·m)"]
    rows = []
    for panel in panels:
        worst = panel.get("worst") or {}
        rows.append(
            [
                _fmt(panel["timesteps"]),
                f"{_fmt(panel['measured'])} / {_fmt(panel['episodes'])}",
                _fmt(panel["affected"]) if panel["measured"] else "unavailable",
                *[_fmt(worst.get(field)) for field in drive_fields],
                _fmt(panel.get("rms_actuator")),
                _fmt(panel.get("peak_rms_nm")),
            ]
        )
    return (
        _table(headers, rows) + _robot_load_table(panels) + _robot_reference_table(panels) + _robot_power_table(panels)
    )


def _robot_extreme(entry: Mapping[str, Any] | None, *, percent: bool = False) -> str:
    """Keep the source episode and component alongside each independent extreme."""
    if not entry or entry.get("value") is None:
        return "unknown"
    value = entry["value"]
    number = _fmt(value * 100) + "%" if percent else _fmt(value)
    return f"{number}<br><small>{_fmt(entry['name'])} · ep. {_fmt(entry['episode'])}</small>"


def _robot_load_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Name the component and episode separately for each extreme, keeping absent ratings unknown."""
    if not any(panel.get("loads") for panel in panels):
        return ""
    fields = {
        "demand_peak_nm": "peak demand (N·m)",
        "simulation_headroom": "simulation headroom",
        "motoring_headroom": "motoring headroom (provisional)",
        "rolling_1s_rms_nm": "1 s RMS (N·m)",
        "rolling_1s_headroom": "1 s headroom (provisional)",
        "rolling_5s_rms_nm": "5 s RMS (N·m)",
        "rolling_5s_headroom": "5 s headroom (provisional)",
        "min_travel_deg": "nearest stop (°)",
        "peak_stop_nm": "peak stop torque (N·m)",
        "pushrod_peak_n": "pushrod (N)",
        "bearing_radial_peak_n": "radial bearing load (N)",
        "bending_peak_nm": "bending (N·m)",
        "part_headroom": "part headroom",
    }
    headers = ["step", *fields.values(), "outside speed curve", "measured rows", "rated / measured part rows"]
    rows = []
    for panel in panels:
        loads = panel.get("loads") or {}
        cells = [_fmt(panel["timesteps"])]
        cells.extend(_robot_extreme(loads.get(key), percent=key.endswith("_headroom")) for key in fields)
        count = loads.get("motoring_out_of_range")
        cells.append(_fmt(count) if count is not None else "unknown")
        cells.append(f"{_fmt(loads.get('drives_measured'))} drives<br>{_fmt(loads.get('joints_measured'))} joints")
        cells.append(f"{_fmt(loads.get('parts_rated'))} / {_fmt(loads.get('parts_measured'))}")
        rows.append(cells)
    return (
        "<h4>Drive and part margins</h4><p>Each column shows its own worst case. Negative simulation headroom "
        "means demand exceeded the active cap. The 1 s and 5 s comparisons use provisional continuous ratings. "
        "Part loads are estimates. See the part ledger for geometry and load assumptions. "
        "Part headroom requires a matching load rating. Unknown means a measurement, complete window or rating "
        "was unavailable. These estimates cannot establish hardware safety.</p>" + _table(headers, rows)
    )


def _robot_reference_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Separate the vendor scenario from estimates based on bench calibration."""
    fields = {
        "reference_copper_mean_w": "mean copper loss (W)",
        "reference_phase_rms_a": "phase RMS (A)",
        "reference_above_rated_speed_ms": "above rated speed (ms)",
    }
    rows = []
    for panel in panels:
        loads = panel.get("loads") or {}
        if any(loads.get(key) for key in fields):
            rows.append([_fmt(panel["timesteps"]), *[_robot_extreme(loads.get(key)) for key in fields]])
    if not rows:
        return ""
    return (
        "<h4>Vendor datasheet scenario (provisional)</h4><p>Approximate values for screening only. "
        "Hardware estimates require independent bench calibration.</p>" + _table(["step", *fields.values()], rows)
    )


def _robot_power_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Show electrical and thermal estimates only for runs that report their coverage."""
    if not any(panel.get("power") for panel in panels):
        return ""
    fields = {
        "peak_bus_a": "peak discharge (A)",
        "peak_regen_a": "peak regen (A)",
        "peak_sag_v": "peak sag (V)",
        "energy_wh": "max net energy per episode (Wh)",
        "phase_peak_a": "peak phase (A)",
        "case_peak_c": "peak case (°C)",
        "case_headroom_c": "case headroom (°C)",
        "winding_peak_c": "peak winding (°C)",
        "winding_headroom_c": "winding headroom (°C)",
    }
    headers = ["step", "status", "profile", "bus episodes / total", "drive rows", *fields.values()]
    rows = []
    for panel in panels:
        power = panel.get("power") or {}
        status = _fmt(power.get("status") or "unknown")
        if reason := power.get("reason"):
            status += f"<br><small>{_fmt(reason)}</small>"
        profile = power.get("profile_id") or "unknown"
        coverage = "<br>".join(
            f"{_fmt(power.get(key))} {label}"
            for key, label in (("drives_measured", "phase"), ("case_measured", "case"), ("winding_measured", "winding"))
        )
        rows.append(
            [
                _fmt(panel["timesteps"]),
                status,
                f'<abbr title="{_fmt(profile)}">{_fmt(profile[:12])}…</abbr>' if len(profile) > 12 else _fmt(profile),
                f"{_fmt(power.get('bus_measured'))} / {_fmt(panel['episodes'])}",
                coverage,
                *[_robot_extreme(power.get(key)) for key in fields],
            ]
        )
    return (
        "<h4>Power and temperature</h4><p>Estimates use simulated loads and require bench calibration. "
        "Each episode starts at ambient temperature. Negative headroom means the estimated temperature "
        "exceeded the limit. Unknown values lack calibration, measurements or limits. "
        "Bus estimates come from <code>eval_robot_power.csv</code>.</p>" + _table(headers, rows)
    )


def render_html(document: Mapping[str, Any], pages: Sequence[Page], *, json_name: str = JSON_FILENAME) -> str:
    """A self-contained HTML page: the runs, their checkpoint tables, the notes and every page as a base64 PNG."""
    runs = document["runs"]
    title = str(document["title"])
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_CSS}</style></head><body><main>",
        f"<h1>{html.escape(title)}</h1>",
        '<p class="sub">Training history read back from each stage directory\'s ledgers '
        "(eval_episodes.csv, train_episodes.csv, stage_config.json, progress.json, plant_identity.json, checkpoint files)"
        + (", and the judge files named per run (--judged)" if any(run.get("judge_k3") for run in runs) else "")
        + ". "
        f"Report only: nothing reads this page back. Generated {html.escape(document['generated_at'])}; the numbers "
        f"are in <code>{html.escape(json_name)}</code> ({html.escape(SCHEMA)}).</p>",
        "<nav>" + "".join(f'<a href="#{p.name}">{html.escape(p.title)}</a>' for p in pages) + "</nav>",
        "<h2>Runs</h2>",
    ]
    rows = []
    for run in runs:
        sat = run.get("saturation") or {}
        alarm = sat.get("first_alarm_at")
        measured = any(value is not None for value in run["evaluations"].get("saturated", []))
        named = ((sat.get("runs") or [{}])[0] or {}).get("named")
        rows.append(
            [
                html.escape(str(run["label"])),
                html.escape(str(run.get("group") or "")),
                html.escape(str((run.get("model") or {}).get("display") or "–")),
                _fmt(run.get("seed")),
                html.escape(str(run.get("status") or "unknown")),
                _fmt((run["evaluations"].get("timesteps") or [None])[-1]),
                _fmt(run.get("final_step")),
                html.escape(", ".join(str(n) for n in run.get("episodes_per_evaluation") or []) or "–"),
                _fmt(sat.get("first_saturated_episode_at")),
                _fmt(sat.get("first_flagged_at")),
                (
                    f'<span class="alarm">{_fmt(alarm)}{f" ({html.escape(named)})" if named else ""}</span>'
                    if alarm is not None
                    else "none"
                    if measured
                    else "unmeasured"
                ),
                "yes" if run.get("band_active") else "no",
            ]
        )
    parts.append(
        _table(
            [
                "run",
                "group",
                "model",
                "seed",
                "status",
                "last evaluation",
                "final",
                "episodes per evaluation",
                "first saturated episode",
                "first flagged evaluation",
                "saturation alarm",
                "CoP band paid",
            ],
            rows,
        )
    )
    parts.append(
        "<p>Stage directories: "
        + "; ".join(
            f"<code>{html.escape(str(run['label']))}</code> = <code>{html.escape(run['stage_dir'])}</code>"
            for run in runs
        )
        + f". Marked checkpoints (J): {', '.join(f'{s:,}' for s in document['marks']['resolved']) or 'none'}.</p>"
    )
    parts.append("<h2>At the marked, best and last checkpoints</h2>")
    parts.append(
        "<p>Each row reads the evaluation at exactly that step (the final checkpoint, saved after the last "
        "evaluation, reads the last one). The counts are episodes of that evaluation: <i>over pad bar</i>, "
        "<i>over tilt bar</i> and <i>over lift bar</i> count full-horizon episodes whose own rail value exceeds the "
        "stage's bar; <i>outside band</i> and <i>outside pad band</i> count full-horizon episodes with either foot's "
        "window-mean CoP outside the band's edges; <i>flagged by actuator</i> counts the saturation-flagged episodes by "
        "the actuator each names and its sign (+ every saturated step at +1, - at -1, +/- both), so the final, best "
        "and robust_best checkpoints are read from their own evaluation's rows. The rail and saturation-fraction "
        "columns are the mean and the worst full-horizon episode. "
        "CoP in half-lengths (+ toe), tilt in degrees, lift in mm, left minus right in degrees (hip roll: each leg "
        "+ abduction), the head tip in m (its window mean, and the lowest episode's window minimum), the neck and "
        "head pitch in degrees (+ nose down), std in action units at the checkpoint saved at that step. <i>judge "
        "joint</i> and <i>judge own</i> are the judge's joint-space and own-sigma noise falls (of 20) at a "
        "checkpoint judged at exactly that step, from the judge files named for the run: a readout, never a "
        "verdict.</p>"
    )
    for run in runs:
        table = run.get("checkpoint_table") or []
        if not table:
            continue
        feet = run.get("feet") or []
        present = {key for row in table for key in row}
        cols: list[tuple[str, str, float]] = [
            (key, header, 1.0) for key, header in _COUNT_HEADERS.items() if key in present
        ]
        cols += [("flagged_actuators", "flagged by actuator", 1.0)] if "flagged_actuators" in present else []
        cols += [(key, header, scale) for key, header, scale in _TABLE_VALUES if key in present]
        for suffix, label in (
            ("foot_cop_fore_aft", "foot CoP"),
            ("sole_cop_fore_aft", "pad CoP"),
            ("floor_load_share", "load share"),
            ("floor_duty", "floor duty"),
        ):
            cols += [(f"{f}_{suffix}", f"{label} {f}", 1.0) for f in feet if f"{f}_{suffix}" in present]
        if "floor_load_imbalance" in present:
            cols.append(("floor_load_imbalance", "load imbalance", 1.0))
        for prefix in _lr_prefixes(run.get("left_minus_right_columns") or {}):
            for joint in LR_PAGE_JOINTS:
                field = f"{prefix or 'l_minus_r_'}{joint}_deg"
                if field in present:
                    cols.append((field, f"{_lr_label(prefix)}L-R {joint.replace('_', ' ')}", 1.0))
        cols += [("actuator_force_frac_max", "force frac", 1.0)]
        cols += [(key, header, 1.0) for key, header in _POSTURE_HEADERS if key in present]
        cols += [(key, header, 1.0) for key, header in _JUDGE_HEADERS if key in present]
        std_cols = sorted(
            {k for row in table for k in row if k.startswith("std_") and k != "std_checkpoint"}, key=_std_order
        )
        headers = ["at", "evaluation"] + [c[1] for c in cols] + [k[4:] + " std" for k in std_cols]
        body = []
        for row in table:
            cells = [html.escape(row["at"]), _fmt(row["evaluation_timesteps"])]
            for key, _, scale in cols:
                value = row.get(key)
                if key == "flagged_actuators":
                    cells.append(_fmt_named(value))
                    continue
                cells.append(_fmt(value * scale if isinstance(value, (int, float)) else value))
            cells += [_fmt(row.get(k)) for k in std_cols]
            body.append(cells)
        parts.append(f"<h3>{html.escape(str(run['label']))}</h3>")
        parts.append(_table(headers, body))
    parts += [_k3_table(run) for run in runs if run.get("judge_k3")]
    parts += [_normalization_table(run) for run in runs]
    parts.append(
        "<h2>Gait ledger</h2><p>From the same full-horizon episodes, over each run's last evaluations (page "
        f"<code>{GAIT_LEDGER_PAGE}</code>; every number in the JSON's <code>gait_ledger</code>). Report only: no gate "
        "reads it, and each flag's bar is a choice, not validated.</p>"
    )
    for run in runs:
        ledger = run.get("gait_ledger") or {}
        items = "".join(f"<li>{html.escape(str(line))}</li>" for line in ledger.get("lines") or [])
        parts.append(f"<h3>{html.escape(str(run['label']))}</h3><ul>{items or '<li>none</li>'}</ul>")
    robot_runs = [run for run in runs if run.get("robot_health")]
    if robot_runs:
        parts.append(
            "<h2>Robot drive loads</h2><p>The last six evaluations include startup and early terminations. "
            "Affected episodes reached at least 99% of a simulated drive limit on a physics step. "
            "The worst drive had the longest uninterrupted exposure in a single episode. "
            "The JSON contains the full history from <code>eval_robot_health.csv</code> and any joint "
            "and part ledgers.</p>"
        )
        parts.extend(_robot_health_table(run) for run in robot_runs)
    parts.append("<h2>What these pages do not show</h2><ul>")
    parts += [f"<li>{html.escape(note)}</li>" for note in document["not_recorded"]]
    parts.append("</ul><h2>How the numbers are reduced</h2><ul>")
    parts += [
        f"<li><b>{html.escape(key)}</b>: {html.escape(str(value))}</li>" for key, value in document["rules"].items()
    ]
    parts.append("</ul>")
    bars_rows = []
    for run in runs:
        bars = run.get("bars") or {}
        band = run.get("band") or {}
        bars_rows.append(
            [html.escape(str(run["label"]))]
            + [_fmt(bars.get(k)) for k in BAR_KEYS]
            + [_fmt(band.get(f"{BAND_PREFIX}{k}")) for k in ("weight", "lower", "upper", "pad_lower", "pad_upper")]
            + [html.escape(str(run.get("band_edges_source") or "none"))]
        )
    parts.append("<h3>Declared bars (stage_config.json curriculum) and the CoP band (reward_weights)</h3>")
    parts.append(
        _table(
            [
                "run",
                *BAR_KEYS,
                "band weight",
                "band lower",
                "band upper",
                "pad band lower",
                "pad band upper",
                "edges counted",
            ],
            bars_rows,
        )
    )
    plant_rows = []
    for run in runs:
        plant = run.get("plant") or {}
        names = (run.get("policy_std") or {}).get("actuator_names_source") or "–"
        plant_rows.append(
            f"<li><code>{html.escape(str(run['label']))}</code>: plant {html.escape(str(plant.get('status')))}"
            + (f" ({html.escape(str(plant['why']))})" if plant.get("why") else "")
            + f"; actuator names: {html.escape(str(names))}</li>"
        )
    parts.append("<h3>Plant and actuator names</h3><ul>" + "".join(plant_rows) + "</ul>")
    absent_rows = [
        f"<li><code>{html.escape(str(run['label']))}</code>: {html.escape('; '.join(run.get('absent') or []) or 'nothing')}"
        + (f' <span class="alarm">errors: {html.escape("; ".join(run["errors"]))}</span>' if run.get("errors") else "")
        + "</li>"
        for run in runs
    ]
    parts.append("<h3>Absent from these files</h3><ul>" + "".join(absent_rows) + "</ul>")
    parts.append("<h2>Pages</h2>")
    for page in pages:
        encoded = base64.b64encode(page.png).decode("ascii")
        parts.append(
            f'<figure id="{page.name}"><img alt="{html.escape(page.title)}" src="data:image/png;base64,{encoded}">'
            f"<figcaption><b>{html.escape(page.title)}.</b> {html.escape(page.caption)}</figcaption></figure>"
        )
    parts.append("</main></body></html>")
    return "\n".join(parts)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* through a temp file in its directory and ``os.replace``."""
    from ..file_io import atomic_write_bytes

    atomic_write_bytes(path, data)


def write_report(
    runs: Sequence[RunHistory],
    out_dir: "str | Path",
    *,
    title: str,
    marks: Sequence["int | str"] = (),
    smooth: int = 5,
    dpi: int = DEFAULT_DPI,
) -> dict[str, Any]:
    """Write *out_dir*'s PNG pages, the HTML page embedding them and the JSON summary; returns what was written.

    The caller has checked that *out_dir* is outside every run directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    document = summary(runs, title=title, marks=marks, smooth=smooth)
    pages, errors = render_pages(runs, title=title, marks=document["marks"]["resolved"], smooth=smooth, dpi=dpi)
    document["errors"] = errors
    document["pages"] = [f"{page.name}.png" for page in pages]
    written = []
    for page in pages:
        path = out / f"{page.name}.png"
        _atomic_write_bytes(path, page.png)
        written.append(path)
    atomic_write_json(out / JSON_FILENAME, document, indent=None, allow_nan=False)
    atomic_write_text(out / HTML_FILENAME, render_html(document, pages))
    return {
        "html": out / HTML_FILENAME,
        "json": out / JSON_FILENAME,
        "pngs": written,
        "errors": errors,
        "document": document,
    }
