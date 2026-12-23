"""Identity and paired checkpoint selection shared by all open-water screens."""

import re
from math import hypot, isclose, isfinite
from statistics import fmean
from typing import NamedTuple

from environments.shared.hold_timing import (
    ENDURANCE_SECONDS,
    HOLD_CONTROL_HZ,
    HOLD_SECONDS,
    SWIM_TIMESTEPS_MS,
    SWIM_TIMESTEPS_S,
)
from environments.shared.swimmer_config import BEHAVIORS, FIN, SPECIES

# The vertical command now occupies a formerly unused observation slot.
FOLLOW_COMMAND_SCHEMA = "marine.follow_direction/v2"


DECISION_S = 1 / HOLD_CONTROL_HZ
_TIMESTEP_KEYS = tuple(f"{ms}ms" for ms in SWIM_TIMESTEPS_MS)
DEPTH_M = 0.5
TILT_DEG = 15.0
DRIFT_M = 5.0
PUSH_START_S = 2.0
PUSH_END_S = 3.0
RECOVERY_DEADLINE_S = 10.0


def hold_violations(vertical_m, tilt_deg, drift_m, *, depth=DEPTH_M, drift=DRIFT_M) -> dict[str, bool]:
    """The first crossing in this order determines the reason for a failed Hold."""
    return {"depth": bool(abs(vertical_m) > depth), "tilt": bool(tilt_deg > TILT_DEG), "drift": bool(drift_m > drift)}


def hard_stop(vertical_m, tilt_deg, *, depth=DEPTH_M) -> bool:
    return bool(abs(vertical_m) > 4 * depth or tilt_deg > 60)


class Limits(NamedTuple):
    depth: float
    drift: float
    cruise: float


def limits(species: str) -> Limits:
    # The fin swimmer's fastest command is 93% of its speed at full stroke, 0.344 m/s.
    return Limits(DEPTH_M, DRIFT_M, 0.32) if species == FIN else Limits(0.05, 0.2, 0.04)


def reward_terms(info: dict, bounds: Limits, terminated: bool) -> dict[str, float]:
    """Pay up to ten points per simulated second and charge a stop or fault once."""
    target = info.get("target_speed_m_s", 0.0)
    moving = target > 0
    depth_error = info.get("vertical_error_m", info["vertical_m"])
    rate = 10 * DECISION_S
    # Each station-keeping term halves at half the corresponding limit.
    terms = dict(
        depth=rate * (0.23 if moving else 0.45) / (1 + (2 * depth_error / bounds.depth) ** 2),
        tilt=rate * (0.16 if moving else 0.30) / (1 + (2 * info["tilt_deg"] / TILT_DEG) ** 2),
        drift=0.0 if moving else rate * 0.15 / (1 + (2 * info["drift_m"] / bounds.drift) ** 2),
        within_limits=rate * 0.1 * info["within_limits"],
    )
    if "target_speed_m_s" in info:
        error = (
            info["velocity_error_m_s"]
            if "velocity_error_m_s" in info
            else hypot(info["speed_m_s"] - target, info["lateral_speed_m_s"])
        )
        terms["speed"] = rate * 0.31 / (1 + (error / (0.5 * target)) ** 2) if moving else 0.0
        terms["heading"] = rate * 0.20 / (1 + (info["heading_error_deg"] / 5) ** 2) if moving else 0.0
    if info["physics_failure"]:
        # The last valid state was already rewarded before this interrupted interval.
        return {**dict.fromkeys(terms, 0.0), "termination": -10.0}
    return {**terms, "termination": -5.0 if terminated else 0.0}


class Assessment(NamedTuple):
    scored: bool
    within_limits: bool
    terminated: bool
    failure: str | None


def assess(sample: dict, behavior: str, bounds: Limits) -> Assessment:
    """Grade one reset or completed decision, in the same order in training and saved screens."""
    target = sample["target_speed_m_s"]
    t = sample["time_s"]
    z = sample["vertical_error_m"] if behavior == "follow_direction" else sample["vertical_m"]
    tilt = sample["tilt_deg"]
    violations = hold_violations(z, tilt, sample["drift_m"], depth=bounds.depth, drift=bounds.drift)
    if target:
        del violations["drift"]
        violations.update(
            heading=abs(sample["heading_error_deg"]) > 3,
            speed=abs(sample["speed_m_s"] - target) > 0.2 * target,
            lateral=abs(sample["lateral_speed_m_s"]) > 0.2 * target,
        )
        if behavior == "follow_direction":
            # A 20% tolerance would let level swimming pass a shallow climb.
            violations["vertical_speed"] = (
                abs(sample["vertical_speed_m_s"] - sample["target_vertical_speed_m_s"]) > 0.05 * target
            )
    scored = t >= 10 if target else not (behavior == "recover" and PUSH_START_S < t < RECOVERY_DEADLINE_S)
    stop = hard_stop(z, tilt, depth=bounds.depth)
    # Protect trim while accelerating. Only recovery permits a temporary excursion.
    failure = next(
        (
            name
            for name, missed in violations.items()
            if missed and (scored or stop or target and name in ("depth", "tilt"))
        ),
        None,
    )
    return Assessment(scored, not any(violations.values()), stop, failure)


def recovery_metrics(samples: list[dict]) -> dict:
    """Describe the response through the deadline using the station judge's validated samples."""
    window = [s for s in samples if PUSH_START_S < s["time_s"] <= RECOVERY_DEADLINE_S]
    delay = None
    if any(not s["within_limits"] for s in samples if s["time_s"] <= PUSH_START_S):
        status = "pre_push_miss"
    elif samples[-1]["time_s"] < RECOVERY_DEADLINE_S:
        status = "incomplete"
    elif not window[-1]["within_limits"]:
        status = "outside"
    else:
        # Count the return that lasts through the deadline, ignoring brief re-entries.
        last_miss = max((i for i, s in enumerate(window) if not s["within_limits"]), default=None)
        status = "held" if last_miss is None else "returned"
        if last_miss is not None:
            delay = max(0.0, window[last_miss + 1]["time_s"] - PUSH_END_S)
    return dict(
        station_at_deadline=status,
        return_after_push_s=delay,
        push_peak_depth_error_m=max((abs(s["vertical_m"]) for s in window), default=None),
    )


def horizon_s(behavior: str, *, endurance: bool = False) -> float:
    if behavior == "hold":
        return ENDURANCE_SECONDS if endurance else HOLD_SECONDS
    if endurance:
        raise ValueError("Endurance applies to Hold only")
    return 40.0


def decision_substeps(timestep_s: float) -> int:
    if timestep_s not in SWIM_TIMESTEPS_S:
        raise ValueError("Use the 2 ms operating timestep or the 1 ms reference")
    count = round(DECISION_S / timestep_s)
    if not isclose(count * timestep_s, DECISION_S, rel_tol=0, abs_tol=1e-12):
        raise ValueError("A policy decision must contain an exact number of physics steps")
    return count


def finite(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


def validate_trial_inputs(trace: dict, trial: dict, completed: int) -> None:
    """One action per attempted decision, including an interrupted one. Only complete intervals are measured."""
    attempts = completed + int(trial["physics_failure"])
    actions = trace.get("actions")
    if (
        type(trial.get("decisions")) is not int
        or trial["decisions"] != attempts
        or not isinstance(actions, list)
        or len(actions) != attempts
        or any(
            not isinstance(a, list)
            or len(a) != 4
            or not all(finite(x) and abs(x) <= 1 for x in a)
            or (trace.get("controller") == "zero" and any(a))
            for a in actions
        )
    ):
        raise ValueError("Invalid swimmer actions or decision count")
    totals = trial.get("reward_totals")
    if (
        not isinstance(totals, dict)
        or not totals
        or not all(map(finite, totals.values()))
        or trace.get("reward_totals") != totals
        or not finite(trial.get("return"))
        or trace.get("episode_return") != trial["return"]
        or not isclose(sum(totals.values()), trial["return"], rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError("Inconsistent swimmer reward totals or episode return")


def _digest(record: dict | None, name: str) -> str:
    value = record.get(name) if isinstance(record, dict) else None
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"Missing or invalid swimmer {name}")
    return value


def action_names(species: str) -> tuple[str, ...]:
    if species == FIN:
        from examples.nanaimoteuthis_haggarti import ACTION_NAMES
    else:
        from examples.keuppia_levante.swim import ACTION_NAMES
    return ACTION_NAMES


def screen_identity(screen: dict) -> dict:
    """Compare the animal actually evaluated, independently of the source checkpoint's plant."""
    species, behavior = screen.get("species"), screen.get("behavior")
    if species not in SPECIES or behavior not in BEHAVIORS:
        raise ValueError("Expected explicit swimmer species and behavior")
    if (
        type(screen.get("total_decisions")) is not int
        or screen["total_decisions"] < 0
        or not isinstance(screen.get("checkpoint"), str)
        or not screen["checkpoint"].strip()
    ):
        raise ValueError("Expected a swimmer checkpoint and nonnegative decision count")
    if screen.get("action_names") != list(action_names(species)) or type(screen.get("record_forces")) is not bool:
        raise ValueError("Invalid swimmer action names or force measurement setting")
    identity = dict(species=species, behavior=behavior, plant_sha256=_digest(screen.get("plant"), "sha256"))
    if behavior == "follow_direction":
        identity["command_schema"] = FOLLOW_COMMAND_SCHEMA
    if screen.get("command_schema") != identity.get("command_schema"):
        raise ValueError("Unsupported swimmer command schema")
    return identity


def paired_counts(pairs: list[dict]) -> dict:
    """Count paired passes from each trial, never from the controller's two marginal totals."""
    counts = {"trials": len(pairs), **{f"passed_{key}": 0 for key in _TIMESTEP_KEYS}, "passed_both": 0}
    for pair in pairs:
        both = True
        for key in _TIMESTEP_KEYS:
            passed = pair.get(key, {}).get("is_success")
            if type(passed) is not bool:
                raise ValueError(f"Expected a boolean swimmer result for {key}")
            counts[f"passed_{key}"] += int(passed)
            both = both and passed
        if pair.get("passed_both", both) is not both:
            raise ValueError("Inconsistent paired swimmer result")
        counts["passed_both"] += int(both)
    return counts


def checkpoint_metrics(screen: dict) -> dict:
    """Reduce trial outcomes after checking them against their saved samples."""
    identity = screen_identity(screen)
    starts = screen.get("seeds")
    if (
        not isinstance(starts, list)
        or not starts
        or any(type(seed) is not int or seed < 0 for seed in starts)
        or len(set(starts)) != len(starts)
    ):
        raise ValueError("Expected distinct swimmer evaluation starts")
    seeds = sorted(starts)
    row = dict(
        total_decisions=screen["total_decisions"],
        checkpoint=screen["checkpoint"],
        checkpoint_sha256=_digest(screen, "checkpoint_sha256"),
        checkpoint_plant_sha256=_digest(screen, "checkpoint_plant_sha256"),
        plant_sha256=identity["plant_sha256"],
        trials=len(seeds),
        seeds=" ".join(map(str, seeds)),
        selected=False,
    )
    for phase, label in (("policy", "policy"), ("zero", "neutral")):
        group = screen[phase]
        pairs = group["pairs"]
        if sorted(p["seed"] for p in pairs) != seeds:
            raise ValueError("Policy and neutral must share distinct starts")
        if any(p.get("kind", phase) != phase for p in pairs):
            raise ValueError("Mismatched swimmer controller")
        counts = paired_counts(pairs)
        faults = sum(pair[key]["physics_failure"] for pair in pairs for key in _TIMESTEP_KEYS)
        if any(group.get(key, value) != value for key, value in counts.items()):
            raise ValueError("Inconsistent swimmer screen totals")
        row[f"{label}_physics_failures"] = faults
        if phase == "policy":
            row.update(counts)
            row["paired_disagreements"] = (
                sum(counts[f"passed_{key}"] for key in _TIMESTEP_KEYS) - 2 * counts["passed_both"]
            )
        else:
            row["neutral_passed_both"] = counts["passed_both"]
    horizon = horizon_s(identity["behavior"])
    times = [
        min(horizon if pair[key]["is_success"] else pair[key]["first_failure_s"] for key in _TIMESTEP_KEYS)
        for pair in screen["policy"]["pairs"]
    ]
    row.update(
        physics_failures=row["policy_physics_failures"] + row["neutral_physics_failures"],
        worst_time_s=min(times),
        mean_time_s=fmean(times),
    )
    return row


def select_checkpoint(history: list[dict], *, time_label: str = "time") -> dict | None:
    """Only fault-free comparisons qualify. Prefer later first misses, then the earlier checkpoint."""
    if not history:
        return None
    if len({r["seeds"] for r in history}) != 1 or len({r["total_decisions"] for r in history}) != len(history):
        raise ValueError("Compare distinct checkpoints on identical evaluation starts")
    if len({r["plant_sha256"] for r in history}) != 1:
        raise ValueError("Compare checkpoints on the same evaluated plant")
    winner = max(
        (r for r in history if not r["physics_failures"]),
        key=lambda r: (r["passed_both"], r[f"worst_{time_label}_s"], r[f"mean_{time_label}_s"], -r["total_decisions"]),
        default=None,
    )
    for row in history:
        row["selected"] = row is winner
    return winner


def validate_fault(
    reason: str, time_s: float, completed: int, timestep_s: float, *, decision_s: float = DECISION_S
) -> None:
    """The fault must lie on an integration step of the interrupted decision."""
    if (
        reason
        not in ("physics_warning", "physics_time", "nonfinite_state", "nonfinite_actuation", "nonfinite_observation")
        or not finite(time_s)
        or not completed * decision_s < time_s <= (completed + 1) * decision_s + 1e-8
        or not isclose(time_s, round(time_s / timestep_s) * timestep_s, rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError("Invalid swimmer physics fault")


def checkpoint_table(history: list[dict], *, time_label: str = "time") -> list[str]:
    """Render the same paired pass and fault populations for both swimmers."""
    headings = " | ".join(f"Policy {ms} ms" for ms in SWIM_TIMESTEPS_MS)
    lines = [
        f"| Decisions | {headings} | Policy both | Neutral both | Worst time | Mean time | Policy faults | Neutral faults |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in history:
        n = row["trials"]
        worst, mean = row[f"worst_{time_label}_s"], row[f"mean_{time_label}_s"]
        passes = " | ".join(f"{row['passed_' + key]}/{n}" for key in _TIMESTEP_KEYS)
        lines.append(
            f"| {row['total_decisions']:,} | {passes} | "
            f"{row['passed_both']}/{n} | {row['neutral_passed_both']}/{n} | {worst:.1f} s | {mean:.1f} s | "
            f"{row['policy_physics_failures']} | {row['neutral_physics_failures']} |"
        )
    return lines
