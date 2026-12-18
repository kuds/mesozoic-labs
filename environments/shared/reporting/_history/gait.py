"""Derive gait trends and flags from full-horizon evaluations in a training history."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from ...gait import body_telemetry as _body
from ...gait.constants import SATURATION_ABS
from .ledgers import (
    _label_parts,
    _number,
    hip_roll_pairs,
    lr_columns,
    named_actuator,
    tally,
)
from .records import (
    RunHistory,
    _fmt_steps,
)
from .schema import (
    _GAIT_MISSING,
    _LR_COLUMN,
    _SIDE_NAMES,
    ACTUATOR_COLUMN,
    ACTUATOR_FRACTION_COLUMN,
    BODY_UNMEASURED_REASON,
    EVAL_EPISODES_FILENAME,
    GAIT_HEAD_RATE_COLUMN,
    GAIT_LATERAL_COLUMN,
    GAIT_LEDGER_BARS,
    GAIT_LEDGER_EVALUATIONS,
    GAIT_LEDGER_NOT_SHOWN,
    GAIT_LEDGER_NOTE,
    GAIT_LEDGER_PAGE,
    GAIT_LEDGER_STAGES,
    GAIT_NONE_SATURATED,
    GAIT_RATIO_FIELDS,
    GAIT_ROLL_COLUMN,
    GAIT_SIGNED_COLUMNS,
    GAIT_SURVIVOR_SHARE,
    GAIT_YAW_CAVEAT,
    GAIT_YAW_COLUMN,
    NOT_RECORDED_ACTUATOR,
    UNMEASURED_ACTUATOR,
)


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
        held += "; some episodes lack survival data and are excluded"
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
                f"LEAN: root rolled {value:.1f} deg, {flag['side']}, same sign in {agree} of {entry['n']} episodes "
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
    (per episode, then the median), the root roll (+ right side down), ``saturated_actuator`` and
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
    elif not run.fh_known:
        block["why"] = "no episode horizon flags or terminal causes recorded"
    elif not any(run.fh_rows):
        block["why"] = "no full-horizon evaluation episode with recorded survival"
    if block["why"]:
        block["lines"] = [f"GAIT LEDGER ({GAIT_LEDGER_NOTE})", f"not computed: {block['why']}"]
        return block
    specs, absent = gait_ledger_specs(run.ledger_header)
    used = min(requested, len(steps))
    window_rows = [row for group in run.fh_rows[-used:] for row in group]
    episodes = run.series("episodes")
    full_horizon = run.series("full_horizon")
    known = full_horizon is not None and bool(np.isfinite(full_horizon[-used:]).all())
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
