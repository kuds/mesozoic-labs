"""A stage's training history read back from its ledgers, drawn as pages of graphs (report only).

This module coordinates reading, summarizing and rendering a report.
The readers, ledger reductions, page definitions, charts and HTML exporter
live in ``reporting._history``. Their existing entry points remain available
here to scripts, notebooks and training callbacks.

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
  (``13_commands``), the tail's chord and hinges and the root body's elevation,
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

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..file_io import atomic_write_bytes as _atomic_write_bytes
from ..file_io import atomic_write_json, atomic_write_text, read_json_object
from ..gait import body_telemetry as _body
from ..gait.constants import SATURATION_ABS
from ..gait.stance_metrics import SATURATED_ACTUATOR_COLUMNS as SATURATED_ACTUATOR_COLUMNS
from ..model_id import ModelId
from ..policy_loading import checkpoint_kind as checkpoint_kind
from ..run_layout import RunLayout, StageLayout
from ._history.charts import _CRITICAL as _CRITICAL
from ._history.charts import _MUTED as _MUTED
from ._history.charts import _NAMED_SERIES as _NAMED_SERIES
from ._history.charts import (
    DEFAULT_DPI,
    _band_text,
    _common,
    _Context,
    _judges_text,
    _make_context,
    _page_figure,
    _png,
    _rollout_gap,
)
from ._history.charts import MAX_RUNS as MAX_RUNS
from ._history.charts import NAMED_COLOURS as NAMED_COLOURS
from ._history.charts import TRAINING_FALL_CAP as TRAINING_FALL_CAP
from ._history.charts import _absent as _absent
from ._history.charts import _named_colours as _named_colours
from ._history.charts import _panels as _panels
from ._history.charts import _rollout_colours as _rollout_colours
from ._history.charts import _smooth as _smooth
from ._history.charts import member_columns as member_columns
from ._history.charts import member_label as member_label
from ._history.charts import member_styles as member_styles
from ._history.checkpoints import (
    list_checkpoints,
    read_policy_std,
    read_probe_series,
    read_rollout_shares,
    read_training_saturation,
)
from ._history.checkpoints import read_log_std as read_log_std
from ._history.diagnostic_charts import _GAIT_STOP_JOINTS as _GAIT_STOP_JOINTS
from ._history.diagnostic_charts import (
    _exploration_figure,
    _normalization_figure,
    _std_figure,
)
from ._history.diagnostic_charts import _std_segments as _std_segments
from ._history.diagnostic_charts import draw_gait_ledger as _draw_gait_ledger
from ._history.gait import _gait_flag as _gait_flag
from ._history.gait import _met as _met
from ._history.gait import gait_ledger
from ._history.gait import gait_ledger_specs as gait_ledger_specs
from ._history.html_report import _k3_table as _k3_table
from ._history.html_report import render_html
from ._history.ledgers import (
    _full_horizon_rows,
    _lr_label,
    _lr_prefixes,
    _read_csv,
    body_columns,
    expected_columns,
    foot_labels,
    hip_roll_labels,
    lr_columns,
    reduce_evaluations,
    reduce_training,
    saturation_alarms,
    unmeasured_body_columns,
    unmeasured_posture_columns,
)
from ._history.ledgers import _number as _number
from ._history.ledgers import band_counts as band_counts
from ._history.ledgers import hip_roll_lr_column as hip_roll_lr_column
from ._history.ledgers import hip_roll_pairs as hip_roll_pairs
from ._history.ledgers import most_named as most_named
from ._history.ledgers import named_actuator as named_actuator
from ._history.ledgers import named_classes as named_classes
from ._history.ledgers import reason_keys as reason_keys
from ._history.ledgers import reduced_columns as reduced_columns
from ._history.ledgers import saturation_sign as saturation_sign
from ._history.ledgers import tally as tally
from ._history.normalization import _PICKLE_ALLOWED as _PICKLE_ALLOWED
from ._history.normalization import (
    FLAT_VARIANCE,
    NORMALIZATION_BANK_ROW,
    obs_normalization,
)
from ._history.normalization import _ArrayData as _ArrayData
from ._history.normalization import _decoded as _decoded
from ._history.normalization import _StubUnpickler as _StubUnpickler
from ._history.normalization import list_vecnormalize_pickles as list_vecnormalize_pickles
from ._history.normalization import observation_labels as observation_labels
from ._history.normalization import read_vecnormalize_stats as read_vecnormalize_stats
from ._history.pages import (
    BODY_PAGES,
    DYNAMICS_PAGES,
    EXPLORATION_PAGE,
    NORMALIZATION_PAGE,
    PAGES,
    POSTURE_PAGES,
    Page,
    PageSpec,
)
from ._history.pages import Quantity as Quantity
from ._history.pages import page_names as page_names
from ._history.records import TABLE_COUNTS as TABLE_COUNTS
from ._history.records import (
    RunHistory,
    _band,
    _bars,
    _edges,
    _head_target,
    _k3_points,
    _normalization_record,
    _robot_health_history,
    _sig,
    checkpoint_rows,
    exploration_summary,
    load_body_metadata,
    name_alarms,
    plant_check,
    read_judge_k3,
    resolve_marks,
    rollout_summary,
    set_band_edges,
    training_saturation_summary,
)
from ._history.records import _left_equals_right as _left_equals_right
from ._history.records import _pairs as _pairs
from ._history.records import actuator_names as actuator_names
from ._history.records import apply_reference_band as apply_reference_band
from ._history.records import exploration_std as exploration_std
from ._history.records import exploration_why as exploration_why
from ._history.records import leg_actuator_indices as leg_actuator_indices
from ._history.records import reference_band as reference_band
from ._history.records import rollout_series as _rollout_series
from ._history.schema import (
    ACTUATOR_COLUMN,
    ACTUATOR_FRACTION_COLUMN,
    BODY_UNMEASURED_REASON,
    DIAGNOSTICS_FILENAME,
    DIAGNOSTICS_SHARES,
    EVAL_EPISODES_FILENAME,
    EXPLORATION_REFERENCE_STD,
    GAIT_HEAD_RATE_COLUMN,
    GAIT_LATERAL_COLUMN,
    GAIT_LEDGER_BARS,
    GAIT_LEDGER_EVALUATIONS,
    GAIT_LEDGER_NOT_SHOWN,
    GAIT_LEDGER_NOTE,
    GAIT_LEDGER_PAGE,
    GAIT_ROLL_COLUMN,
    GAIT_SURVIVOR_SHARE,
    GAIT_YAW_CAVEAT,
    GAIT_YAW_COLUMN,
    HTML_FILENAME,
    JSON_FILENAME,
    K3_CRITERIA_FILE,
    K3_CRITERION,
    K3_EPISODES,
    K3_JUDGE_SCHEMAS,
    K3_SPAWNS,
    LR_JOINTS,
    NOT_RECORDED,
    NOT_RECORDED_ACTUATOR,
    PLANT_IDENTITY_FILENAME,
    POLICY_PROBE_FILENAME,
    POLICY_STD_MAX_PERIODIC,
    POSTURE_UNMEASURED_REASON,
    PROGRESS_FILENAME,
    REPORT_SATURATION_BAR,
    ROLLOUT_ARRAYS,
    ROLLOUT_NAMED_SERIES,
    ROLLOUT_SHARE_LEVEL,
    SATURATION_REASON,
    SATURATION_RULE_EPISODES,
    SCHEMA,
    SETTLED_FRACTION_COLUMN,
    STAGE_CONFIG_FILENAME,
    TRAIN_EPISODES_FILENAME,
    TRAINING_WINDOW_TIMESTEPS,
    UNMEASURED_ACTUATOR,
)
from ._history.schema import ACTUATOR_SHARE_COLUMN as ACTUATOR_SHARE_COLUMN
from ._history.schema import BAND_COUNTS as BAND_COUNTS
from ._history.schema import BAND_PREFIX as BAND_PREFIX
from ._history.schema import BAR_KEYS as BAR_KEYS
from ._history.schema import BODY_COLUMNS as BODY_COLUMNS
from ._history.schema import FLOOR_SUFFIXES as FLOOR_SUFFIXES
from ._history.schema import FOOT_SUFFIXES as FOOT_SUFFIXES
from ._history.schema import GAIT_LEDGER_STAGES as GAIT_LEDGER_STAGES
from ._history.schema import GAIT_NONE_SATURATED as GAIT_NONE_SATURATED
from ._history.schema import GAIT_RATIO_FIELDS as GAIT_RATIO_FIELDS
from ._history.schema import GAIT_SIGNED_COLUMNS as GAIT_SIGNED_COLUMNS
from ._history.schema import HIP_ROLL_SUFFIXES as HIP_ROLL_SUFFIXES
from ._history.schema import K3_JOINT_MAX_FALLS as K3_JOINT_MAX_FALLS
from ._history.schema import K3_OWN_MAX_FALLS as K3_OWN_MAX_FALLS
from ._history.schema import K3_SLOT_STEPS as K3_SLOT_STEPS
from ._history.schema import KEY_ACTUATORS as KEY_ACTUATORS
from ._history.schema import LR_PAGE_JOINTS as LR_PAGE_JOINTS
from ._history.schema import NAMED_CLASS_COLUMNS as NAMED_CLASS_COLUMNS
from ._history.schema import POLICY_STD_BUDGET_S as POLICY_STD_BUDGET_S
from ._history.schema import POLICY_STD_JOIN_GAP as POLICY_STD_JOIN_GAP
from ._history.schema import POSTURE_COLUMNS as POSTURE_COLUMNS
from ._history.schema import RAIL_COLUMNS as RAIL_COLUMNS
from ._history.schema import ROLLOUT_SHARES as ROLLOUT_SHARES
from ._history.schema import SATURATION_ALARM_IN_A_ROW as SATURATION_ALARM_IN_A_ROW
from ._history.schema import SATURATION_COLUMNS as SATURATION_COLUMNS
from ._history.schema import SATURATION_FLAG_EPISODES as SATURATION_FLAG_EPISODES
from ._history.schema import SETTLED_PREFIX as SETTLED_PREFIX

logger = logging.getLogger(__name__)


def rollout_series(
    shares: Mapping[str, np.ndarray], names: Sequence[str], key: str, *, level: float = ROLLOUT_SHARE_LEVEL
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray | None, int]:
    """Name up to ROLLOUT_NAMED_SERIES actuator shares and summarize the remainder."""
    return _rollout_series(shares, names, key, level=level, limit=ROLLOUT_NAMED_SERIES)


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
    run.plant = plant_check(stage, run.model_id, record)
    run.ledger_header = list(table[0]) if table is not None else []
    load_body_metadata(run, layout.file("evaluations.npz"))
    if table is not None:
        header, rows = table
        run.feet = foot_labels(header)
        run.hip_roll_feet = hip_roll_labels(header)
        run.lr = lr_columns(header)
        run.evaluations = reduce_evaluations(header, rows, bars=run.bars, horizon=run.horizon_steps)
        run.posture_unmeasured = unmeasured_posture_columns(header, rows)
        run.body_unmeasured = unmeasured_body_columns(header, rows)
        _, _, run.fh_rows, _, run.fh_known = _full_horizon_rows(header, rows, horizon=run.horizon_steps)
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
        episodes = run.series("saturation_episodes")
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
    if read_std:
        run.policy_std = read_policy_std(layout.checkpoints, progress=progress)
        if run.policy_std.get("skipped"):
            run.absent.append(f"policy std: {run.policy_std['skipped']}")
        run.errors += run.policy_std.get("errors", [])
        widths = {len(entry["std"]) for entry in run.policy_std["checkpoints"]}
        if len(widths) == 1:
            run.actuators, run.actuator_source = run.action_labels(widths.pop())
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
            found, run.probe_actuator_source = run.action_labels(width)
            run.probe_actuators = found or [f"actuator[{i}]" for i in range(width)]
    if run.rollout_shares is not None:
        width = int(run.rollout_shares[ROLLOUT_ARRAYS[0]].shape[1])
        if run.actuators is not None and len(run.actuators) == width:
            labels, run.rollout_actuator_source = list(run.actuators), run.actuator_source
        else:
            found, run.rollout_actuator_source = run.action_labels(width)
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
            labels = run.action_labels(width)[0] or []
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
            "evaluation_role": "in_training_screen",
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
            "body_layout": {
                "source": run.body_source,
                "root_body": run.root_body,
                "actuator_groups": run.actuator_groups,
                "missing_reasons": run.missing_reasons,
            },
            "horizon_steps": run.horizon_steps,
            "control_dt_s": run.control_dt_s,
            "settle_steps": run.settle_steps,
            "horizon_s": run.horizon_steps * run.control_dt_s if run.horizon_steps and run.control_dt_s else None,
            "absent": run.absent,
            "errors": run.errors,
        }
    )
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
            "counts": "Full-horizon and fall counts use all evaluation episodes. Clean counts use screen_episodes. "
            "Saturation counts use saturation_episodes. The return mean requires a finite observation for every episode "
            "(mean_return_n equals episodes).",
            "columns": "each per-episode column's mean, std (ddof 0), min, max and n over the evaluation's "
            "full-horizon episodes",
            "floor_support": "Each foot's share of post-settle floor load and fraction of steps down. "
            "Imbalance is the absolute difference between the left and right sides' total load shares.",
            "over_bar": "<rail>_over_bar: the evaluation's full-horizon episodes whose own <rail> value (the episode's "
            "maximum over the feet; for the CoP rails the window mean of |CoP| with an unloaded step counted as 1) "
            "exceeds the stage's declared bar; <rail>_over_bar_fraction: that count over the full-horizon episodes "
            "that measured the rail (<rail>_over_bar_n)",
            "outside_band": "foot_cop_outside_band (sole_cop_outside_pad_band): the evaluation's full-horizon "
            "episodes with either foot's window-mean whole-foot (pad) CoP outside the band's edges, an unloaded foot "
            "not counted. The _n field counts episodes with at least one measured foot. The edges are the run's "
            "own or, where it records none, the reference edges "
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
            "training_falls": f"train_episodes.csv falls, excluding timeouts, successes and terrain exits, per window of "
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
            f"falls (noise_matched_control_joint) and the own-sigma falls (noise_matched_own), with each denominator. "
            f"Only verified points are drawn against the stance5 replication judge's K3 ({K3_CRITERIA_FILE}: "
            f"{K3_CRITERION}; the same K3 as stance3's, stance4's and stance5's). Files of those judges only "
            f"({', '.join(K3_JUDGE_SCHEMAS)}); within_bar at K3's checkpoints only, withheld (null) where a panel is "
            f"not {K3_EPISODES} episodes on spawns {K3_SPAWNS[0]}-{K3_SPAWNS[1]}, has inconsistent counts, "
            "or lacks a matching training seed and checkpoint step. A readout of the judge's records, "
            "never a verdict: the scorer decides whether a run holds",
            "body": "the body columns of eval_episodes.csv (gait.body_telemetry): each actuator's window-mean command, "
            "the at-rail and parked actuators (rail_named, parked_named: per evaluation, the full-horizon episodes by "
            "actuator and sign; rail_episodes, parked_episodes: those with any), the tail's hinges and chord, the root's "
            "world elevation (m), pitch and roll (deg), mechanical work (J), episode peak absolute power (W), "
            "relative force and clipped command jitter (action units per control step) per actuator group. "
            "Displacement and XY path (m), yaw (deg) and slip (m) use the window from settle_steps to episode end. "
            "The remaining measurements include joint stops, centre of mass and capture point margins, "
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


def _gait_ledger_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Supply the current ledger for every run, including its absence reason on a failed reduction."""
    ledgers = [ledger_of(run) for run in context.runs]
    return _draw_gait_ledger(context, ledgers, title=title, dpi=dpi, width=width)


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
    measured = sorted({n for run in runs for n in run.saturation.get("episodes_per_evaluation", ())})
    saturation_note = (
        f"; measured episode counts {', '.join(map(str, measured))}"
        if any(size != SATURATION_RULE_EPISODES for size in measured)
        else ""
    )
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
    if any(run.actuator_groups for run in runs):
        body_parts.append(
            "Root body and actuator groups from "
            + ", ".join(f"{run.label} ({run.root_body or 'unnamed root'}, {run.body_source})" for run in runs)
        )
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
                "falls (crosses) on verified 20-episode panels only. The legend gives the two thresholds. "
                "Counts at 6,291,456 and the final are written as joint/own. A readout of the "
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
                "root roll (+ right side down); the actuator saturated_actuator names and saturated_actuator_fraction; "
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
