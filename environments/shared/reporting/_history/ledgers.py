"""Reduce training and evaluation episode ledgers to per-step counts and measurements."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ...episode_outcome import is_fall_cause, recorded_cause, survived_horizon, valid_episode_length
from ...evaluation_history import recorded_panel_stats, valid_screen_step
from ...result_metrics import episode_mean_std
from .schema import (
    _BODY_COLUMN,
    _FOOT_COLUMN,
    _HIP_ROLL_COLUMN,
    _LR_COLUMN,
    _SIDE_NAMES,
    ACTUATOR_COLUMN,
    ACTUATOR_FRACTION_COLUMN,
    ACTUATOR_SHARE_COLUMN,
    BAND_COUNTS,
    BODY_COLUMNS,
    FOOT_SUFFIXES,
    HIP_ROLL_SUFFIXES,
    LR_PAGE_JOINTS,
    NAMED_CLASS_COLUMNS,
    NOT_RECORDED_ACTUATOR,
    POSTURE_COLUMNS,
    RAIL_COLUMNS,
    REPORT_SATURATION_BAR,
    SATURATION_ALARM_IN_A_ROW,
    SATURATION_COLUMNS,
    SATURATION_FLAG_EPISODES,
    SATURATION_REASON,
    SATURATION_RULE_EPISODES,
    SETTLED_FRACTION_COLUMN,
    SETTLED_PREFIX,
    TRAINING_WINDOW_TIMESTEPS,
    UNMEASURED_ACTUATOR,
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
    mean, std = episode_mean_std(array.tolist())
    return {
        "mean": mean,
        "std": std,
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
    header: Sequence[str], rows: Sequence[Mapping[str, str]], *, horizon: int | None = None
) -> tuple[list[int], list[list[Mapping[str, str]]], list[list[Mapping[str, str]]], list[float], bool]:
    """Per evaluation step: its rows, its full-horizon rows and its fall count; and whether falls are known.

    A terminal cause overrides a length-only ``full_horizon`` flag from an
    older ledger. Cross-check the length when both it and the horizon are recorded.
    When a cause column exists, an unknown cause cannot be resolved from a
    length-only flag. Older ledgers with just a flag retain that observation.
    """
    present = set(header)
    by_step: dict[int, list[Mapping[str, str]]] = {}
    for row in rows:
        step = _number(row.get("timesteps"))
        if valid_screen_step(step):
            by_step.setdefault(int(step), []).append(row)
    steps = sorted(by_step)

    def full_horizon(row: Mapping[str, str]) -> bool | None:
        cause = recorded_cause(row.get("cause")) if "cause" in present else ""
        if "cause" in present and not cause:
            return None
        length = _number(row.get("length"))
        if "length" in present and not valid_episode_length(length, horizon):
            return None
        if horizon is not None and "length" in present and cause:
            return survived_horizon(length, horizon, terminated=cause != "truncated")
        if cause and cause != "truncated":
            return False
        if "full_horizon" in present:
            value = _number(row.get("full_horizon"))
            if value in (0, 1):
                return value == 1.0
        return True if cause else None

    groups, fh_rows, falls = [], [], []
    for step in steps:
        group = by_step[step]
        flags = [full_horizon(row) for row in group]
        known = [flag for flag in flags if flag is not None]
        groups.append(group)
        n_falls = 0
        for row, flag in zip(group, flags):
            cause = recorded_cause(row.get("cause")) if "cause" in present else ""
            n_falls += int(is_fall_cause(cause) if cause else flag is False)
        falls.append(float(n_falls) if len(known) == len(group) else math.nan)
        fh_rows.append([row for row, flag in zip(group, flags) if flag])
    return steps, groups, fh_rows, falls, "full_horizon" in present or "cause" in present


def _over_bar(fh_rows: Sequence[Sequence[Mapping[str, str]]], column: str, bar: float) -> tuple[np.ndarray, ...]:
    """Per evaluation: the full-horizon episodes with *column* above *bar*, and those that measured it."""
    over, measured = [], []
    for group in fh_rows:
        values = [_number(row.get(column)) for row in group]
        finite = [value for value in values if math.isfinite(value)]
        over.append(float(sum(1 for value in finite if value > bar)) if finite else math.nan)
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
    horizon: int | None = None,
) -> dict[str, Any]:
    """Per evaluation (one ``timesteps`` value) of ``eval_episodes.csv``'s rows.

    Returns ``timesteps`` (int), the counts ``episodes``, ``full_horizon``,
    ``falls`` (by cause where recorded), ``clean``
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
    steps, groups, fh_rows, falls, fh_known = _full_horizon_rows(header, rows, horizon=horizon)
    out: dict[str, Any] = {"timesteps": np.asarray(steps, dtype=np.int64), "columns": {}}
    if not steps:
        return out
    episodes, clean, saturated, mean_return = [], [], [], []
    screened, saturation_n, return_n = [], [], []
    named: list[dict[str, int] | None] = []
    for group in groups:
        episodes.append(float(len(group)))
        judged = group
        if "screen_v2_clean" in present:
            values = [_number(row.get("screen_v2_clean")) for row in group]
            judged = [row for row, value in zip(group, values) if value in (0, 1)]
            screened.append(len(judged))
            clean.append(float(sum(1 for value in values if value == 1.0)) if judged else math.nan)
        if "screen_v2_reasons" in present:
            saturation_n.append(len(judged))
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
            saturation_n.append(len(measured))
            flagged = [row for row, value in zip(group, fractions) if value > REPORT_SATURATION_BAR]
            saturated.append(float(len(flagged)) if measured else math.nan)
            named.append(tally([{named_actuator(row, SETTLED_PREFIX): 1} for row in flagged]) if measured else None)
        if "return" in present:
            returns = np.asarray([_number(row.get("return")) for row in group])
            mean_return.append(recorded_panel_stats(returns)[0])
            return_n.append(int(np.isfinite(returns).sum()))
    out["episodes"] = np.asarray(episodes, dtype=float)
    if fh_known:
        out["falls"] = np.asarray(falls, dtype=float)
        out["full_horizon"] = np.asarray(
            [len(group) if math.isfinite(n) else math.nan for group, n in zip(fh_rows, falls)], dtype=float
        )
    if "screen_v2_clean" in present:
        out["clean"] = np.asarray(clean, dtype=float)
        out["screen_episodes"] = np.asarray(screened)
    if saturation_n:
        out["saturation_episodes"] = np.asarray(saturation_n)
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
        out["mean_return_n"] = np.asarray(return_n)
    for rail in RAIL_COLUMNS:
        bar = (bars or {}).get(rail)
        if rail in present and bar is not None and math.isfinite(bar):
            over, rail_n, fraction = _over_bar(fh_rows, rail, float(bar))
            out[f"{rail}_over_bar"] = over
            out[f"{rail}_over_bar_n"] = rail_n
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
    with no value (unloaded over the window) supplies no evidence. Each episode
    with at least one finite reading contributes to the measured count. A
    count is left out when its edges are not in *edges*.
    """
    out: dict[str, np.ndarray] = {}
    for key, suffix, low_key, high_key in BAND_COUNTS:
        low, high = edges.get(low_key, math.nan), edges.get(high_key, math.nan)
        if not (math.isfinite(low) and math.isfinite(high)) or not feet:
            continue
        counts, measured = [], []
        for group in fh_rows:
            outside = n = 0
            for row in group:
                values = [_number(row.get(f"{foot}_{suffix}")) for foot in feet]
                finite = [value for value in values if math.isfinite(value)]
                if finite:
                    n += 1
                    outside += any(not low <= value <= high for value in finite)
            counts.append(float(outside) if n else math.nan)
            measured.append(n)
        out[key] = np.asarray(counts, dtype=float)
        out[f"{key}_n"] = np.asarray(measured)
    return out


def reduce_training(
    header: Sequence[str], rows: Sequence[Mapping[str, str]], *, window: int = TRAINING_WINDOW_TIMESTEPS
) -> dict[str, Any] | None:
    """Training episodes and falls per window of ``train_episodes.csv``, or ``None`` without its columns.

    Window *k* holds the episodes that ended at a step in ``(k * window, (k + 1) * window]``;
    ``window_end`` is its upper edge, except the last window's, which is its
    last episode's step (the run stopped inside it). As in the ledger's own
    summaries, timeouts, successes and terrain exits do not count as falls.
    A missing cause leaves the episode count intact and the fall rate unknown.
    """
    if "timesteps" not in header or "cause" not in header:
        return None
    counts: dict[int, list[float]] = {}
    last = 0
    for row in rows:
        step = _number(row.get("timesteps"))
        cause = recorded_cause(row.get("cause"))
        if not math.isfinite(step):
            continue
        index = max(0, int(math.ceil(step / window)) - 1)
        entry = counts.setdefault(index, [0, 0])
        entry[0] += 1
        entry[1] += int(is_fall_cause(cause)) if cause else math.nan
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
                f"the rule was set on {SATURATION_RULE_EPISODES}-episode evaluations; measured episode counts are "
                f"{', '.join(str(size) for size in sizes)}, and the >= {flag_episodes} threshold is applied unchanged"
            )
    return result
