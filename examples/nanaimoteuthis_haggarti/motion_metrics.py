"""Flat, report-only statistics for swimmer-motion/v1 traces. No simulator replay required."""

from math import isclose

import numpy as np

from environments.shared.hold_timing import SWIM_TIMESTEPS_S
from examples.shared.swim_saturation import action_saturation, oscillation_metrics, servo_saturation
from examples.shared.swim_screen import DECISION_S, finite, hold_violations, horizon_s, validate_fault

from .strokes import STROKE_PERIOD
from .training import FinHeadingEnv


def motion_timing(trace: dict) -> tuple[float, tuple[float, ...]]:
    """Validate the decision clock and return the horizon and compatible replay timesteps."""
    task = trace.get("task")
    if trace.get("schema") != "swimmer-motion/v1" or task not in ("hold", "cruise", "heading"):
        raise ValueError("Expected a swimmer Hold, cruise or heading trace")
    if "target_timing" in trace and (trace["target_timing"] != "stroke_phase" or task != "hold"):
        raise ValueError("Unknown fin command timing")
    # The frozen controller panel holds constant fin angles. The modern comparison can
    # also hold angles fixed, but still decides and records at the policy rate.
    if task == "hold" and (trace.get("decision_s") == DECISION_S or "target_timing" in trace):
        expected, timesteps = DECISION_S, SWIM_TIMESTEPS_S
        horizon = trace.get("horizon_s", horizon_s("hold"))
        if horizon not in (horizon_s("hold"), horizon_s("hold", endurance=True)):
            raise ValueError("Unknown Hold horizon")
    else:
        expected = 0.2 if task == "heading" else 0.1
        timesteps = (0.004, 0.001)
        horizon = {"hold": 120, "cruise": 40, "heading": 12}[task]
    if trace.get("decision_s") != expected or trace.get("timestep_s") not in timesteps:
        raise ValueError("Invalid decision or integration interval for this controller")
    return horizon, timesteps


def _identity(trace: dict) -> dict:
    horizon, _ = motion_timing(trace)
    dt = trace["decision_s"]
    samples = trace["samples"]
    if not samples or any(
        not finite(s["time_s"]) or not isclose(s["time_s"], i * dt, rel_tol=0, abs_tol=1e-8)
        for i, s in enumerate(samples)
    ):
        raise ValueError("Expected consecutive swimmer samples starting at reset")
    return {
        "task": trace["task"],
        "controller": trace.get("controller", trace.get("phase")),
        "seed": trace.get("seed"),
        "timestep_s": trace["timestep_s"],
        "decision_s": dt,
        "horizon_s": horizon,
        "target_speed_m_s": trace.get("target_speed_m_s"),
        "target_heading_deg": trace.get("target_heading_deg"),
    }


def _window(trace: dict, start: int, end: int) -> dict:
    """Positions span both boundaries. Commands and forces belong to the interval ending at each sample."""
    samples = trace["samples"][start : end + 1]
    first, last = samples[0], samples[-1]
    elapsed = (end - start) * trace["decision_s"]
    row: dict = {
        "decisions": end - start,
        "duration_s": elapsed,
        "forward_m": last["forward_m"] - first["forward_m"],
        "lateral_m": last["lateral_m"] - first["lateral_m"],
        "vertical_m": last["vertical_m"] - first["vertical_m"],
        "peak_vertical_m": max(abs(s["vertical_m"]) for s in samples),
        "peak_tilt_deg": max(s["tilt_deg"] for s in samples),
        "peak_drift_m": max(s["drift_m"] for s in samples),
        "forward_speed_m_s": None,
        "mean_abs_action": None,
        "action_bound_fraction": None,
        "any_limit_fraction": None,
    }
    if not elapsed:
        return row  # A physics fault can precede the very first completed decision.

    def values(key):
        return np.asarray([s[key] for s in samples[1:]])

    row["forward_speed_m_s"] = row["forward_m"] / elapsed
    # A fault can leave one attempted action without a closing sample. Exclude that action.
    actions = np.abs(np.asarray(trace.get("actions", [])[start:end]))
    if actions.size:
        widths = (1,) if trace["task"] == "heading" else (4, 6, 8)
        if actions.ndim != 2 or len(actions) != end - start or actions.shape[1] not in widths:
            raise ValueError("Actions must align with completed swimmer decisions")
        row["mean_abs_action"] = float(actions.mean())
        row["action_bound_fraction"] = float((actions >= 1).mean())
    row["any_limit_fraction"] = float(values("any_limit_fraction").mean())
    joints = trace["joints"]
    if actions.size and trace["task"] != "heading":
        row.update(action_saturation(joints, actions[:, : len(joints)]))
    row.update(servo_saturation(joints, values("saturation_fraction"), trace["decision_s"], trace["timestep_s"]))
    error = np.abs(values("target_rad") - values("position_rad")).mean(axis=0)
    peaks = values("peak_abs_torque_Nm").max(axis=0)
    for i, joint in enumerate(trace["joints"]):
        # Scripted cruise has four amplitudes followed by biases. Heading has just one steering action.
        if actions.size and trace["task"] != "heading":
            row[f"{joint}_mean_abs_action"] = float(actions[:, i].mean())
        row[f"{joint}_target_mae_rad"] = float(error[i])
        row[f"{joint}_peak_abs_torque_Nm"] = float(peaks[i])

    if "forces" in trace:
        for key in ("weight_N", "buoyancy_N"):
            row[key] = trace["forces"][key]
        for axis in ("forward", "vertical"):
            for kind in ("water", "acceleration_reaction"):
                key = f"{kind}_{axis}_N"
                row[key] = float(values(key).mean())
        # Total water force already includes the acceleration reaction. Buoyancy is separate.
        row["net_vertical_N"] = row["water_vertical_N"] + (row["buoyancy_N"] - row["weight_N"])
        for key in ("actuator_work_J", "positive_actuator_work_J"):
            row[key] = float(values(key).sum())
        row["positive_actuator_power_W"] = row["positive_actuator_work_J"] / elapsed
    return row


def _settling(inside: np.ndarray, interval_s: float, dwell: int) -> float | None:
    """Start of the final uninterrupted in-tolerance run, requiring at least dwell intervals."""
    outside = np.flatnonzero(~inside)
    start = int(outside[-1]) + 1 if outside.size else 0
    return start * interval_s if len(inside) - start >= dwell else None


def _tracks_speed(speed: float, target: float) -> bool:
    return 0.95 <= speed / target <= 1.05


def _cruise(trace: dict, row: dict) -> None:
    """Use nonoverlapping strokes from reset for diagnostics. Only the 10–40 s mean is judged."""
    target = row["target_speed_m_s"]
    dt = row["decision_s"]
    if target is not None and target > 0:
        boundaries = trace["samples"][:: round(STROKE_PERIOD / dt)]
        speeds = np.diff([s["forward_m"] for s in boundaries]) / STROKE_PERIOD
        inside = np.array([_tracks_speed(float(v), target) for v in speeds], dtype=bool)
        row["speed_in_tolerance_fraction"] = float(inside.mean()) if len(inside) else None
        row["speed_settling_s"] = _settling(inside, STROKE_PERIOD, 1) if row["complete"] else None
    if row["complete"]:
        samples = trace["samples"]
        speed = (samples[-1]["forward_m"] - samples[round(10 / dt)]["forward_m"]) / 30
        row["speed_10_40_m_s"] = speed
        if target is not None:
            row["speed_error_m_s"] = speed - target
        if row["forward_m"] > 0 and "positive_actuator_work_J" in row:
            row["positive_work_per_forward_m_J_m"] = row["positive_actuator_work_J"] / row["forward_m"]


def _tracking(trace: dict, row: dict) -> None:
    """Reduce only the applicable commands. The pilot's pass criteria use final-second means."""
    samples = trace["samples"]
    dt = row["decision_s"]
    if row["task"] == "heading":
        for name in ("start_heading_deg", "yaw_torque_N_m", "torque_onset_s"):
            row[name] = trace.get("reset_options", {}).get(name)
    if row["task"] == "cruise":
        _cruise(trace, row)
    if row["target_heading_deg"] is None or not row["decisions"]:
        return
    heading = np.array([s["heading_deg"] for s in samples])
    errors = np.abs((row["target_heading_deg"] - heading[1:] + 180) % 360 - 180)
    rates = np.abs((np.diff(heading) + 180) % 360 - 180) / dt
    row["heading_mae_deg"] = float(errors.mean())
    row["yaw_rate_abs_mean_deg_s"] = float(rates.mean())
    if row["task"] == "heading":
        inside = (errors <= FinHeadingEnv.hold_tolerance_deg) & (rates <= FinHeadingEnv.still_deg_s)
        row["heading_in_tolerance_fraction"] = float(inside.mean())
        if row["complete"]:
            n = round(1 / dt)
            row["final_heading_mae_deg"] = float(errors[-n:].mean())
            row["final_yaw_rate_abs_mean_deg_s"] = float(rates[-n:].mean())
            # Diagnostic only. Require a trailing run of at least one second inside both bounds.
            row["heading_settling_s"] = _settling(inside, dt, n)


def _hold(samples: list[dict], failures: list[dict], row: dict) -> None:
    """Check first crossings, including reset, even when a later sample recovers."""
    inside = []
    crossings: dict[str, float] = {}
    for sample in samples:
        z, tilt, drift = sample["vertical_m"], sample["tilt_deg"], sample["drift_m"]
        if not (finite(z) and finite(tilt) and 0 <= tilt <= 180 and finite(drift) and drift >= 0):
            raise ValueError("Invalid Hold position, tilt or drift")
        violations = hold_violations(z, tilt, drift)
        inside.append(not any(violations.values()))
        for reason, missed in violations.items():
            if missed:
                crossings.setdefault(reason, sample["time_s"])
    recorded = failures
    if row["physics_failure"]:
        fault = failures[-1]
        validate_fault(
            fault["reason"], fault["time_s"], row["decisions"], row["timestep_s"], decision_s=row["decision_s"]
        )
        recorded = failures[:-1]
    if len(recorded) != len(crossings) or any(
        event["reason"] != reason
        or not finite(event["time_s"])
        or not isclose(event["time_s"], t, rel_tol=0, abs_tol=1e-8)
        for event, (reason, t) in zip(recorded, crossings.items())
    ):
        raise ValueError("Recorded Hold failures disagree with the sampled limit crossings")
    for reason in ("depth", "tilt", "drift"):
        row[f"first_{reason}_violation_s"] = crossings.get(reason)
    row["in_bounds_fraction"] = sum(inside[1:]) / row["decisions"] if row["decisions"] else None
    row["recovery_s"] = None
    if False in inside:
        miss = inside.index(False)
        if any(inside[miss:]):
            row["recovery_s"] = (inside.index(True, miss) - miss) * row["decision_s"]


def summarize_motion(trace: dict) -> dict:
    """Describe the valid prefix. Re-entry after a Hold excursion never changes the recorded verdict."""
    row = _identity(trace)
    samples = trace["samples"]
    row.update(_window(trace, 0, len(samples) - 1))
    failures = sorted(trace["failures"], key=lambda event: event["time_s"])
    reasons = [event["reason"] for event in failures]
    fault = any(reason.startswith(("physics_", "nonfinite_")) for reason in reasons)
    full = row["decisions"] == round(row["horizon_s"] / row["decision_s"])
    complete = full and not fault and not trace.get("partial", False)
    row.update(
        complete=complete,
        passed=bool(complete and not failures and trace.get("passed")),
        physics_failure=fault,
        first_failure=reasons[0] if failures else None,
        first_failure_s=failures[0]["time_s"] if failures else None,
        failures=",".join(reasons),
    )
    if row["task"] == "hold":
        _hold(samples, failures, row)
        if row["decision_s"] == DECISION_S:
            row.update(oscillation_metrics(trace.get("actions", []), row["decisions"]))
        row["passed"] = complete and not failures
        if complete and trace.get("passed") is not row["passed"]:
            raise ValueError("Recorded Hold verdict disagrees with the sampled limit crossings")
    else:
        _tracking(trace, row)
    return row


def stroke_rows(trace: dict) -> list[dict]:
    """One row per 2 s stroke including a flagged last fragment. Deltas use the original starting axes.

    Peak depth change, tilt and drift remain relative to the episode's limits. Signed forward,
    lateral and vertical distances are changes within the stroke. Missing intervals count nowhere.
    """
    identity = _identity(trace)
    samples = trace["samples"]
    width = round(STROKE_PERIOD / trace["decision_s"])
    rows = []
    for start in range(0, len(samples) - 1, width):
        end = min(start + width, len(samples) - 1)
        stroke = {
            **identity,
            "stroke": start // width + 1,
            "start_s": samples[start]["time_s"],
            "end_s": samples[end]["time_s"],
            "complete_stroke": end - start == width,
            **_window(trace, start, end),
        }
        target = identity["target_speed_m_s"]
        if identity["task"] == "cruise" and stroke["complete_stroke"] and target is not None and target > 0:
            speed = stroke["forward_speed_m_s"]
            stroke["speed_error_m_s"] = speed - target
            stroke["speed_in_tolerance"] = _tracks_speed(speed, target)
        rows.append(stroke)
    return rows
