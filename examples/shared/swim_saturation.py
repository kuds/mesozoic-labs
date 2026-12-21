"""Report command limits per decision and fin torque limits per integration substep."""

from collections import defaultdict
from math import isclose
from statistics import fmean

import numpy as np

from environments.shared.action_statistics import OSCILLATION_FIELDS, action_oscillation
from environments.shared.actuator_bounds import CLIP_EPS
from environments.shared.gait.constants import SATURATION_ABS
from environments.shared.gait.reductions import saturated_steps

from .swim_screen import DECISION_S

_ACTION = "_saturated_share"
_MOTOR = "_force_command_saturated_share"
_CAP = "_force_cap_share"
_TOUCHED = "_force_cap_decision_share"
_BUDGET = "jet_budget_saturated_share"
_CLIPPED = "jet_clipped_share"


def _count_key(column: str) -> str:
    return column.removesuffix("_share") + "_count"


def _rates(names, suffix: str, counts: np.ndarray, total: int, group: str = "") -> dict:
    result: dict = {}
    for name, hits in zip(names, counts, strict=True):
        key = f"{name}{suffix}"
        result[_count_key(key)] = int(hits)
        result[key] = int(hits) / total
    if group:
        top = int(np.argmax(counts))
        result[f"saturated_{group}"] = names[top] if counts[top] else ""
        result[f"saturated_{group}_fraction"] = int(counts[top]) / total
    return result


def oscillation_metrics(actions, completed: int, *, settle_s: float = 0.0) -> dict[str, float | None]:
    """Only completed decision intervals can contribute to a full second."""
    start = round(settle_s / DECISION_S)
    values = action_oscillation(np.asarray(actions[start:completed]), round(1 / DECISION_S))
    return {key: value if np.isfinite(value) else None for key, value in values.items()}


def action_saturation(names, actions) -> dict:
    """One recorded action per completed decision, or per attempted decision for a PPO rollout."""
    mask = saturated_steps(actions)
    if mask is None:
        return {}
    return _rates(names, _ACTION, mask.sum(axis=0), len(mask), "action")


def servo_saturation(names, fractions, decision_s: float, timestep_s: float) -> dict:
    """Recover exact integer substep counts per servo, counting decisions with any cap separately."""
    parts = np.asarray(fractions, dtype=float)
    per_decision = round(decision_s / timestep_s)
    hits = np.rint(parts * per_decision)
    if (
        parts.shape != (len(parts), len(names))
        or per_decision < 1
        or not isclose(per_decision * timestep_s, decision_s)
        or not np.isfinite(parts).all()
        or np.any((parts < 0) | (parts > 1))
        or not np.allclose(parts * per_decision, hits, rtol=0, atol=1e-8)
    ):
        raise ValueError("Invalid fin cap fractions for the recorded integration timestep")
    total = len(parts) * per_decision
    return {
        "physics_substeps": total,
        **_rates(names, _CAP, hits.sum(axis=0), total, "force"),
        **_rates(names, _TOUCHED, (hits > 0).sum(axis=0), len(parts)),
    }


def keuppia_forces(actions, *, annotate: list[dict] | None = None) -> dict:
    """Measure motor forces, optionally adding the same per-decision values to the samples table."""
    from examples.keuppia_levante.swim import JET_N, MOTOR_NAMES, TENDON_N, force_commands

    applied = np.asarray(actions, dtype=float)
    if not len(applied):
        return {}
    commands = force_commands(applied)
    limits = np.array([TENDON_N] * 3 + [JET_N] * 3)
    counts = (np.abs(commands) >= CLIP_EPS * limits).sum(axis=0)
    row = _rates(MOTOR_NAMES, _MOTOR, counts, len(applied), "motor")
    for name, limit, peak in zip(MOTOR_NAMES, limits, np.abs(commands).max(axis=0), strict=True):
        row[f"{name}_command_limit_N"] = float(limit)
        row[f"{name}_peak_abs_command_N"] = float(peak)
    # A unit vector exhausts the budget without clipping. A diagonal request can be
    # rescaled while every component stays well below its individual limit.
    resultant = np.linalg.norm(commands[:, 3:], axis=1)
    if (resultant > JET_N * (1 + 1e-12)).any():
        raise ValueError("Applied jet exceeds its shared force budget")
    # The norm of a rescaled vector can exceed the limit by a rounding unit.
    resultant = np.minimum(resultant, JET_N)
    fraction = resultant / JET_N
    rescaled = [bool(np.linalg.norm(a[:3]) > 1) for a in applied]
    at_budget = resultant >= CLIP_EPS * JET_N
    if annotate is not None:
        for i, (sample, forces) in enumerate(zip(annotate, commands, strict=True)):
            sample.update(
                {f"{name}_command_N": float(force) for name, force in zip(MOTOR_NAMES, forces, strict=True)},
                jet_resultant_N=float(resultant[i]),
                jet_budget_fraction=float(fraction[i]),
                jet_budget_saturated=bool(at_budget[i]),
                jet_clipped=rescaled[i],
            )
    clipped = sum(rescaled)
    capped = int(np.count_nonzero(at_budget))
    row.update(
        jet_budget_N=JET_N,
        jet_resultant_mean_N=float(resultant.mean()),
        jet_resultant_peak_N=float(resultant.max()),
        jet_budget_mean_fraction=float(fraction.mean()),
        jet_budget_peak_fraction=float(fraction.max()),
        jet_budget_saturated_count=capped,
        jet_budget_saturated_share=capped / len(applied),
        jet_clipped_count=clipped,
        jet_clipped_share=clipped / len(applied),
    )
    return row


def episode_saturation(
    trace: dict, actions, intervals: list[dict], *, control_match: bool = True, annotate: bool = False
) -> dict:
    """Reduce the same closed intervals in a scripted plant probe or a policy episode."""
    row: dict = {}
    if trace.get("behavior") == "hold":
        row.update(oscillation_metrics(actions, len(intervals)))
    if not len(actions):
        return row
    names = trace["action_names"]
    row.update(action_saturation(names, actions))
    if trace["species"] == "keuppia_levante":
        if not control_match:
            row["force_commands_unavailable"] = (
                "Force metrics unavailable because the evaluated Keuppia control fingerprint is missing or differs"
            )
        else:
            row.update(keuppia_forces(actions, annotate=intervals if annotate else None))
    elif trace["record_forces"]:
        fractions = [[s[f"{name}_target{_CAP}"] for name in names] for s in intervals]
        row.update(servo_saturation(names, fractions, trace["decision_s"], trace["timestep_s"]))
    return row


def _summary(rows: list[dict], column: str) -> dict:
    unit = "physics_substeps" if column.endswith(_CAP) else "decisions"
    values = [r[column] for r in rows]
    counts: dict[str, dict] = {}
    for row in rows:
        dt = row["timestep_s"]
        rate = counts.setdefault(
            f"{1000 * dt:g}ms",
            dict(timestep_s=dt, physics_hz=round(1 / dt), hits=0, total=0),
        )
        rate["hits"] += row[_count_key(column)]
        rate["total"] += row[unit]
    result = dict(mean=fmean(values), worst=max(values), episodes=len(values), unit=unit, by_timestep=counts)
    if column == _BUDGET:
        result.update(
            budget_N=rows[0]["jet_budget_N"],
            mean_fraction=fmean(r["jet_budget_mean_fraction"] for r in rows),
            peak_fraction=max(r["jet_budget_peak_fraction"] for r in rows),
            peak_N=max(r["jet_resultant_peak_N"] for r in rows),
        )
    if column.endswith(_MOTOR):
        motor = column.removesuffix(_MOTOR)
        result.update(
            limit_N=rows[0][f"{motor}_command_limit_N"],
            peak_N=max(r[f"{motor}_peak_abs_command_N"] for r in rows),
        )
    return result


def saturation_summary(latest: list[dict]) -> dict:
    """Weight episodes equally. Keep pooled event counts separate at each integration rate."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in latest:
        for key, value in row.items():
            if value is not None and key.endswith((_ACTION, _CAP, _TOUCHED, _CLIPPED)):
                groups[key].append(row)
    stats = {key: _summary(rows, key) for key, rows in groups.items()}
    return dict(sorted(stats.items(), key=lambda item: (-item[1]["mean"], item[0])))


def control_summary(latest: list[dict]) -> dict:
    """Summarize the latest policy across all starts and both physics rates."""
    result: dict = {"saturation": saturation_summary(latest)}
    for key in OSCILLATION_FIELDS:
        peaks = [r[key] for r in latest if r.get(key) is not None]
        if peaks:
            result[key] = max(peaks)
    return result


def _rate_text(stats: dict) -> str:
    counts = ", ".join(f"{v['hits']:,}/{v['total']:,} at {v['physics_hz']} Hz" for v in stats["by_timestep"].values())
    unit = "physics substeps" if stats["unit"] == "physics_substeps" else "completed decisions"
    return f"{stats['mean']:.2%} of {unit}, worst {stats['worst']:.2%} ({counts})"


def saturation_block(summary: dict, top: int = 3) -> str:
    """Render the same latest-policy measurements for Markdown, CLI and notebook."""
    stats = summary.get("saturation") or {}
    if not stats:
        return ""
    lines = [
        "Actuator saturation for the latest policy. Each measured episode has equal weight.",
        "Counts pool events at each physics rate. Interrupted decisions are excluded.",
    ]
    if summary.get("action_alternating_rms") is not None:
        lines.append(f"Peak alternating action RMS across one-second windows  {summary['action_alternating_rms']:.4g}")
    if summary.get("action_25hz_rms") is not None:
        lines.append(f"Peak 25 Hz action RMS across one-second windows  {summary['action_25hz_rms']:.4g}")
    if summary.get("force_commands_unavailable"):
        lines.append(summary["force_commands_unavailable"])
    for suffix, title in (
        (_ACTION, f"Commands at |a| >= {SATURATION_ABS}"),
        (_MOTOR, f"Force commands at >= {CLIP_EPS} of the component limit"),
        (_CAP, f"Fin servos at >= {CLIP_EPS} of the torque limit"),
        (_TOUCHED, "Decisions with at least one substep at the servo torque limit"),
    ):
        group = [
            (k.removesuffix(suffix), v)
            for k, v in stats.items()
            if k.endswith(suffix) and k != _BUDGET and (suffix != _ACTION or not k.endswith(_MOTOR))
        ]
        if not group:
            continue
        lines.append(title)
        shown = [(name, v) for name, v in group if v["mean"] > 0][:top]
        for name, v in shown:
            force = f" (peak {v['peak_N']:.5g} N of {v['limit_N']:g} N)" if suffix == _MOTOR else ""
            lines.append(f"  {name}{force}  {_rate_text(v)}")
        if not shown:
            lines.append("  No component reached its limit.")
    lines.extend(jet_block(stats))
    return "\n".join(lines)


def jet_block(stats: dict) -> list[str]:
    """The shared budget and clipping counts in scripted and paired reports."""
    if _BUDGET not in stats:
        return []
    jet = stats[_BUDGET]
    return [
        f"Shared jet budget of {jet['budget_N']:g} N used {jet['mean_fraction']:.2%} on average, "
        f"peak {jet['peak_fraction']:.2%} ({jet['peak_N']:.5g} N)",
        f"  At >= {CLIP_EPS} of budget  {_rate_text(jet)}",
        f"  Rescaled to fit budget  {_rate_text(stats[_CLIPPED])}",
    ]
