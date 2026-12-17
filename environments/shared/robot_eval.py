"""Robot-only evaluation evidence. No field participates in training or certification."""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import robot_hardware
from .curriculum.command_evaluation import info_command_family
from .episode_ledger import PanelLedger
from .file_io import read_json_object
from .gait.balance_telemetry import actuator_force_limits
from .gait.robot_health import drive_names, evaluation_rows
from .gait.robot_ratings import rating_metrics, rating_profile
from .model_id import ModelId
from .robot_hardware import UNSET, HardwareProfile, Unset, hardware_or_resolve

logger = logging.getLogger(__name__)
ROBOT_LEDGER_FILENAME = "eval_robot_health.csv"
ROBOT_JOINT_FILENAME = "eval_robot_joints.csv"
ROBOT_PART_FILENAME = "eval_robot_parts.csv"
ROBOT_PROFILE_FILENAME = "robot_rating_profile.json"
ROBOT_HARDWARE_FILENAME = "robot_hardware.json"
ROBOT_POWER_FILENAME = "eval_robot_power.csv"
ROBOT_CALIBRATION_FILENAME = "robot_calibration.json"
ROBOT_FILES = (
    ROBOT_POWER_FILENAME,
    ROBOT_CALIBRATION_FILENAME,
    ROBOT_LEDGER_FILENAME,
    ROBOT_JOINT_FILENAME,
    ROBOT_PART_FILENAME,
    ROBOT_PROFILE_FILENAME,
    ROBOT_HARDWARE_FILENAME,
)
_SCHEMA = "mesozoic.robot-health/v3"
_Row = dict[str, Any]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rank(row: dict[str, Any]) -> tuple[float, ...]:
    return tuple(_number(row.get(key)) or 0.0 for key in ("longest_near_limit_ms", "near_limit_ms", "peak_fraction"))


def _extreme(
    rows: Sequence[_Row], field: str, name: str, *, minimum: bool = False, status: str = "simulation"
) -> _Row | None:
    """Retain the identity of the actual worst case for each metric, including negative headroom."""
    candidates = ((value, r) for r in rows if (value := _number(r.get(field))) is not None)
    pair = (min if minimum else max)(candidates, default=None, key=lambda x: x[0])
    if pair is None:
        return None
    value, row = pair
    return {
        "value": value,
        "name": row[name],
        "episode": int(row["episode"]),
        "status": (row.get("rating_status") or status) if status == "provisional" else status,
    }


def _load_extremes(drives: Sequence[_Row], joints: Sequence[_Row], parts: Sequence[_Row]) -> _Row:
    speeds = [_number(r.get("motoring_out_of_range")) for r in drives]
    loads: _Row = {
        "drives_measured": sum(_number(r.get("demand_peak_nm")) is not None for r in drives),
        "joints_measured": sum(_number(r.get("peak_stop_nm")) is not None for r in joints),
        "parts_measured": sum(_number(r.get("peak_load")) is not None for r in parts),
        "parts_rated": sum(_number(r.get("margin")) is not None for r in parts),
        "demand_peak_nm": _extreme(drives, "demand_peak_nm", "actuator"),
        "simulation_headroom": _extreme(drives, "simulation_headroom", "actuator", minimum=True),
        "motoring_headroom": _extreme(drives, "motoring_headroom", "actuator", minimum=True, status="provisional"),
        "motoring_out_of_range": speeds.count(1.0) if any(s is not None for s in speeds) else None,
        "rolling_1s_rms_nm": _extreme(drives, "rolling_1s_rms_nm", "actuator"),
        "rolling_5s_rms_nm": _extreme(drives, "rolling_5s_rms_nm", "actuator"),
        "rolling_1s_headroom": _extreme(drives, "rolling_1s_headroom", "actuator", minimum=True, status="provisional"),
        "rolling_5s_headroom": _extreme(drives, "rolling_5s_headroom", "actuator", minimum=True, status="provisional"),
        "min_travel_deg": _extreme(joints, "min_travel_deg", "joint", minimum=True),
        "peak_stop_nm": _extreme(joints, "peak_stop_nm", "joint"),
        "part_headroom": _extreme(parts, "margin", "part", minimum=True, status="provisional"),
    }
    for key in ("reference_phase_rms_a", "reference_copper_mean_w", "reference_above_rated_speed_ms"):
        loads[key] = _extreme(drives, key, "actuator", status="provisional")
    for kind, key, unit in (
        ("pushrod_force", "pushrod_peak_n", "N"),
        ("bearing_radial_force", "bearing_radial_peak_n", "N"),
        ("bending_moment", "bending_peak_nm", "N·m"),
    ):
        components = [p for p in parts if p.get("load_kind") == kind and p.get("unit") == unit]
        loads[key] = _extreme(components, "peak_load", "part", status="estimated")
    return loads


def power_report(trace: Any, drives: list[_Row], calibration: _Row | None, reason: str | None = None) -> _Row:
    """Enrich drive rows and return one bus row. Missing evidence never hides mechanical loads."""
    from .robot_calibration import estimate_episode

    for row in drives:
        row.update(
            phase_peak_a=None,
            loss_energy_j=None,
            case_peak_c=None,
            winding_peak_c=None,
            case_headroom_c=None,
            winding_headroom_c=None,
        )
    if calibration:
        force = getattr(trace, "actuator_force_substep", None)
        speed = getattr(trace, "actuator_velocity_substep", None)
        reason = "Missing synchronized drive measurements"
        if force is not None and speed is not None and force.shape == speed.shape:
            try:
                names = tuple(r["actuator"] for r in drives)
                estimates, bus = estimate_episode(
                    calibration,
                    names,
                    force.reshape(-1, len(names)),
                    speed.reshape(-1, len(names)),
                    trace.dt / trace.frame_skip,
                )
                for row, metrics in zip(drives, estimates):
                    row.update(metrics)
                return bus
            except (ValueError, ArithmeticError) as exc:
                reason = str(exc)
    return {
        "power_status": "unavailable",
        "power_reason": reason or "No measured bench calibration",
        "profile_id": calibration["profile_id"] if calibration else None,
        "peak_bus_a": None,
        "peak_regen_a": None,
        "energy_wh": None,
        "peak_sag_v": None,
    }


def _power_extremes(drives: Sequence[_Row], power: Sequence[_Row], episodes: int) -> _Row:
    profiles = {r["profile_id"] for r in power if r.get("profile_id")}
    reasons = sorted({r["power_reason"] for r in power if r.get("power_reason")})
    if len(power) != episodes:
        reasons.append("Incomplete power ledger")
    if len(profiles) > 1:
        reasons.append("Mixed calibration profiles")
    bus = [{**r, "name": "bus"} for r in power]
    summary: _Row = {
        "episodes": episodes,
        "bus_measured": sum(_number(r.get("peak_bus_a")) is not None for r in bus),
        "profile_id": next(iter(profiles)) if len(profiles) == 1 else None,
        "reason": ", ".join(reasons) or None,
    }
    for key, field in (("drives", "phase_peak_a"), ("case", "case_peak_c"), ("winding", "winding_peak_c")):
        summary[key + "_measured"] = sum(_number(r.get(field)) is not None for r in drives)
    for key in (
        "peak_bus_a",
        "peak_regen_a",
        "peak_sag_v",
        "energy_wh",
        "rms_bus_a",
        "rolling_1s_rms_a",
        "rolling_5s_rms_a",
    ):
        summary[key] = _extreme(bus, key, "name", status="estimated")
    for key in ("phase_peak_a", "case_peak_c", "winding_peak_c", "case_headroom_c", "winding_headroom_c"):
        summary[key] = _extreme(drives, key, "actuator", minimum=key.endswith("_headroom_c"), status="estimated")
    status = "unavailable"
    if summary["bus_measured"] or summary["drives_measured"]:
        status = "partial"
        if (
            not reasons
            and profiles
            and summary["bus_measured"] == episodes
            and drives
            and summary["case_measured"] == summary["winding_measured"] == summary["drives_measured"] == len(drives)
            and all(r["power_status"] == "validated" for r in power)
        ):
            status = "validated"
    summary["status"] = status
    return summary


def summarize_panel(
    rows: list[_Row],
    *,
    episodes: int,
    joints: Sequence[_Row] = (),
    parts: Sequence[_Row] = (),
    power: Sequence[_Row] = (),
) -> _Row:
    """Reduce either live or CSV rows. Count simultaneous hits only once per episode."""
    digests = {row.get("hardware_digest") or None for group in (rows, joints, parts, power) for row in group}
    if len(digests) > 1:
        raise ValueError("Cannot compare measurements from different hardware profiles")
    usable = [r for r in rows if r["coverage"] == "measured"]
    measured = {r["episode"] for r in usable}
    affected = {r["episode"] for r in usable if float(r["near_limit_ms"]) > 0}
    worst = None
    if usable:
        row = max(usable, key=_rank)
        worst = {k: row.get(k) for k in ("actuator", "family", "speed_band", "outcome")}
        for key in ("episode", "env", "panel_seed", "worker_episode"):
            value = row.get(key)
            worst[key] = int(value) if value not in ("", None) else None
        for key in (
            "speed_mps",
            "heading_rad",
            "peak_fraction",
            "peak_nm",
            "near_limit_ms",
            "longest_near_limit_ms",
            "first_near_limit_s",
        ):
            worst[key] = _number(row.get(key))
    rms = max(usable, key=lambda r: float(r["rms_nm"]), default=None)
    summary: dict[str, Any] = {
        "hardware_digest": next(iter(digests), None),
        "episodes": episodes,
        "measured": len(measured),
        "affected": len(affected) if measured else None,
        "unmeasured_drives": len(rows) - len(usable),
        "worst": worst,
        "peak_rms_nm": float(rms["rms_nm"]) if rms else None,
        "rms_actuator": rms["actuator"] if rms else None,
    }
    if power or any(r.get("schema") == _SCHEMA for r in rows):
        summary["power"] = _power_extremes(rows, power, episodes)
    if joints or parts or "power" in summary or any(r.get("schema") == "mesozoic.robot-health/v2" for r in rows):
        summary["loads"] = _load_extremes(rows, joints, parts)
    for outcome in ("completed", "failed"):
        subset = {r["episode"] for r in rows if r["outcome"] == outcome}
        summary[outcome] = {
            "episodes": len(subset),
            "measured": len(subset & measured),
            "affected": len(subset & affected) if subset & measured else None,
        }
    return summary


def _revision(model_id: ModelId) -> int | None:
    from .plant_contract import load_plant_versions

    version = load_plant_versions()[1].get(model_id)
    return version.physics_revision if version else None


def robot_load_report(
    trace: Any,
    env: Any,
    model_id: ModelId,
    settle_steps: int,
    *,
    physics_revision: int | None = None,
    hardware: HardwareProfile | None | Unset = UNSET,
) -> dict[str, list[_Row]]:
    """Shared reduction for the live evaluation and a continuous replay, safe after a vector reset."""
    if model_id.embodiment != "robot" or getattr(trace, "model_id", model_id) != model_id:
        raise ValueError("Load report requires the trace's robot model")
    if physics_revision is None:
        physics_revision = _revision(model_id)
    hardware = hardware_or_resolve(hardware, model_id, physics_revision)
    names = drive_names(env.model)
    with env.nominal_physics():
        nominal = actuator_force_limits(env.model)
    probes = getattr(trace, "robot_loads", None) or {}
    drives = (
        evaluation_rows(trace, names, settle_steps=settle_steps)
        if trace is not None
        else [{"actuator": name} for name in names]
    )
    result = {"drives": drives, "joints": [], "parts": []}
    force = getattr(trace, "actuator_force_substep", None)
    velocity = getattr(trace, "actuator_velocity_substep", None)
    for i, row in enumerate(drives):
        row.update(
            nominal_lower_nm=_number(nominal[i, 0]),
            nominal_upper_nm=_number(nominal[i, 1]),
            coverage="measured" if row.get("peak_fraction") is not None else "unavailable",
            demand_coverage="unavailable",
        )
        if force is not None:
            row.update(
                rating_metrics(
                    model_id,
                    physics_revision,
                    names[i],
                    force[:, :, i].ravel(),
                    None if velocity is None else velocity[:, :, i].ravel(),
                    trace.dt / trace.frame_skip,
                    row,
                    hardware=hardware,
                )
            )
    # A broken supplemental measurement cannot suppress delivered loads or a different probe.
    for key, probe in probes.items():
        if probe is None:
            continue
        try:
            if key == "demand":
                demands = probe.rows(trace)
                if tuple(d["actuator"] for d in demands) != names:
                    raise ValueError("Controller and torque trace have different drive orders")
                for row, demand in zip(drives, demands):
                    row.update(demand)
            elif key == "joints":
                result[key] = probe.rows(settle_steps)
            elif key == "parts" and hardware is not None:
                result[key] = probe.rows(physics_revision, settle_steps)
        except Exception:
            logger.warning("Could not reduce the robot %s measurements.", key, exc_info=True)
    return result


def _read_archive(path: Path, kind: str) -> _Row:
    """Archives are historical evidence only. Never use one as a source of live parameters."""
    if path.is_file():
        archive = read_json_object(path)
        try:
            if not archive or not isinstance(archive.get("profiles"), dict):
                raise ValueError("missing profile map")
            # A prior NaN must not block writing this stage's finite profile.
            json.dumps(archive, allow_nan=False)
            return archive
        except ValueError as exc:
            logger.warning("Ignoring invalid robot %s archive %s (%s).", kind, path, exc)
    return {"profiles": {}}


class RobotEvaluation:
    """Per-stage robot ledgers. Only the current panel and alert streaks are used live."""

    def __init__(
        self,
        model_id: ModelId,
        stage: int | str,
        directory: Path | None,
        panel_seed: int | None,
        *,
        run_dir: Path | None = None,
    ):
        from .stage_manifest import resolve_stage_key

        self._directory = directory
        self._model_id = model_id
        revision = _revision(model_id)
        self.hardware = robot_hardware.resolve_hardware(model_id, revision)
        self._profile = rating_profile(model_id, revision, hardware=self.hardware)
        self._hardware_archive: _Row = {"profiles": {}}
        self._profile_written = False
        self._calibration: _Row | None = None
        self._calibration_error: str | None = None
        self._calibrations: _Row = {}
        if (path := os.environ.get("MESOZOIC_ROBOT_BENCH")) and revision is not None:
            from .robot_calibration import load_bench

            try:
                self._calibration = load_bench(Path(path), model_id, revision, hardware=self.hardware)
            except (OSError, ValueError) as exc:
                self._calibration_error = f"Rejected bench calibration ({exc})"
                logger.warning("%s", self._calibration_error)
        self._ledgers = {
            name: PanelLedger(
                directory / name if directory else None, fixed_columns=("timesteps", "episode", "env", key)
            )
            for name, key in (
                (ROBOT_LEDGER_FILENAME, "actuator"),
                (ROBOT_JOINT_FILENAME, "joint"),
                (ROBOT_PART_FILENAME, "part"),
                (ROBOT_POWER_FILENAME, "power_status"),
            )
        }
        self.ledger = self._ledgers[ROBOT_LEDGER_FILENAME]
        if run_dir is None and directory is not None:
            run_dir = directory.parent  # A standalone stage keeps its ledgers at the stage root.
        self.identity: _Row = {
            "schema": _SCHEMA,
            **model_id.record(),
            "physics_revision": revision,
            "hardware_digest": self.hardware.digest if self.hardware else None,
            "stage": resolve_stage_key(model_id, stage).id if revision is not None else str(stage),
            "run_dir": run_dir.name if run_dir else None,
            "panel_seed": panel_seed,
        }
        self._panel: dict[str, list[_Row]] = {name: [] for name in self._ledgers}
        self._ordinals: Counter[int] = Counter()
        self._streaks: dict[tuple[str, str, str], int] = {}
        self.latest: dict[str, Any] = {}
        self.progress_warnings: list[dict[str, Any]] = []
        self._warned = False
        self._load_streaks: Counter[tuple[str, str]] = Counter()
        self._policy_clips: dict[int, np.ndarray] = {}
        self._predictions: Counter[int] = Counter()

    def bind_model(self, model: Any, labels: tuple[str, ...] | None = None) -> None:
        """Reject an incompatible mapping for the stage, preserving raw simulator measurements."""
        if self.hardware is None:
            return
        try:
            robot_hardware.validate_bindings(self.hardware, model, labels)
        except ValueError as exc:
            self._calibration_error = f"Rejected hardware bindings ({exc})"
            logger.warning("%s", self._calibration_error)
            # A later replacement can fail after earlier episodes have already
            # used the current hardware but before their first disk flush.
            if len(self.ledger) or self._panel[ROBOT_LEDGER_FILENAME]:
                self._snapshot_profiles()
            self.hardware = self._calibration = None
            self.identity["hardware_digest"] = None
            self._profile = rating_profile(self._model_id, self.identity["physics_revision"], hardware=None)
            self._profile_written = False
            self._streaks.clear()
            self._load_streaks.clear()

    def _snapshot_profiles(self) -> None:
        if self.hardware:
            self._hardware_archive["profiles"][self.hardware.digest] = self.hardware.record()
        if self._calibration:
            self._calibrations[self._calibration["profile_id"]] = self._calibration

    def observe_action(self, worker: int, evaluation: dict[str, Any]) -> None:
        """Read the deterministic PPO prediction before SB3 boxed it, without another forward pass."""
        if not evaluation.get("deterministic"):
            return
        try:
            from stable_baselines3.common.distributions import DiagGaussianDistribution

            policy = evaluation["model"].policy
            dist = getattr(policy, "action_dist", None)
            # Squashed Gaussians and other policies do not have this linear clipping step.
            if dist is None or type(dist) is not DiagGaussianDistribution or policy.squash_output:
                return
            raw = dist.distribution.mean[worker].detach().cpu().numpy()
            action = np.asarray(evaluation["actions"][worker])
            if np.isfinite(raw).all() and np.array_equal(np.clip(raw, -1, 1), action):
                if worker not in self._policy_clips:
                    self._policy_clips[worker] = np.zeros(raw.shape, dtype=np.int64)
                self._policy_clips[worker] += raw != action
                self._predictions[worker] += 1
        except (ImportError, AttributeError, TypeError, KeyError, IndexError, RuntimeError, ValueError):
            # Only a fully observed episode can report the clipped fraction.
            return

    def seed_prior(self, directory: Path, max_timesteps: int | None) -> None:
        # Preserve the provenance of old rows, even if the selected hardware or bench changes.
        self._calibrations = _read_archive(directory / ROBOT_CALIBRATION_FILENAME, "calibration")["profiles"]
        self._hardware_archive = _read_archive(directory / ROBOT_HARDWARE_FILENAME, "hardware")
        # Earlier releases saved only one export. Preserve it without attributing
        # pre-migration ledger rows to the hardware that happens to be installed now.
        legacy = read_json_object(directory / ROBOT_PROFILE_FILENAME)
        if legacy and "hardware_digest" not in legacy:
            try:
                json.dumps(legacy, allow_nan=False)
                self._hardware_archive["legacy_rating_profile"] = legacy
            except ValueError:
                logger.warning("Ignoring invalid legacy rating profile in %s.", directory)
        for name, ledger in self._ledgers.items():
            ledger.seed_prior(directory / name, max_timesteps=max_timesteps)

    def write(self) -> bool:
        wrote = False
        for ledger in self._ledgers.values():
            wrote = ledger.write() or wrote
        if self._directory and not self._profile_written and len(self.ledger):
            from .file_io import atomic_write_json

            try:
                self._snapshot_profiles()
                if self._hardware_archive["profiles"] or "legacy_rating_profile" in self._hardware_archive:
                    atomic_write_json(
                        self._directory / ROBOT_HARDWARE_FILENAME, self._hardware_archive, allow_nan=False
                    )
                atomic_write_json(self._directory / ROBOT_PROFILE_FILENAME, self._profile, allow_nan=False)
                if self._calibrations:
                    atomic_write_json(
                        self._directory / ROBOT_CALIBRATION_FILENAME, {"profiles": self._calibrations}, allow_nan=False
                    )
                self._profile_written = True
            except Exception:  # noqa: BLE001 - retry at the next checkpoint
                self._warn_once()
        return wrote

    def capture(self, trace: Any, env: Any, worker: int, episode: int, info: Any, settle_steps: int) -> None:
        """The live env can already be on the next reset. Only use its nominal layout."""
        ordinal = self._ordinals[worker]
        self._ordinals[worker] += 1
        clips = self._policy_clips.pop(worker, None)
        predictions = self._predictions.pop(worker, 0)
        try:
            report = robot_load_report(
                trace,
                env,
                self._model_id,
                settle_steps,
                physics_revision=self.identity["physics_revision"],
                hardware=self.hardware,
            )
            speed = _number(info.get("desired_speed"))
            family = str(self.identity["stage"]) if speed is None else info_command_family(info)
            band = ""
            if speed:
                lower = math.floor(speed * 40) / 40
                band = f"[{lower:.3f}, {lower + 0.025:.3f})"
            meta = {
                **self.identity,
                "env": worker,
                "episode": episode,
                "worker_episode": ordinal,
                "family": family,
                "speed_band": band,
                "speed_mps": speed,
                "heading_rad": _number(info.get("desired_heading")),
                "outcome": "completed" if info.get("TimeLimit.truncated") else "failed",
            }
            rows = report["drives"]
            bus = power_report(trace, rows, self._calibration, self._calibration_error)
            observed = (
                clips is not None and clips.shape == (len(rows),) and predictions == getattr(trace, "length", None)
            )
            for i, row in enumerate(rows):
                row["policy_clipped_fraction"] = (
                    float(clips[i] / predictions) if observed and clips is not None else None
                )
            # At most one short signed waveform per episode, around the worst drive's first hit.
            worst = max(rows, key=_rank)
            if worst.get("first_near_limit_s") is not None:
                dt = trace.dt / trace.frame_skip
                index = round(worst["first_near_limit_s"] / dt)
                start = max(0, index - 10)
                forces = trace.actuator_force_substep.reshape(-1, len(rows))
                samples = forces[start : index + 11, rows.index(worst)]
                worst["event_start_s"] = start * dt
                worst["sample_dt_s"] = dt
                worst["event_nm_json"] = json.dumps(samples.tolist(), allow_nan=False)
            for filename, records in (
                (ROBOT_LEDGER_FILENAME, rows),
                (ROBOT_JOINT_FILENAME, report["joints"]),
                (ROBOT_PART_FILENAME, report["parts"]),
                (ROBOT_POWER_FILENAME, [bus]),
            ):
                for record in records:
                    record.update(meta)
                self._panel[filename].extend(records)
        except Exception:  # noqa: BLE001 - reporting must never change a rollout
            self._warn_once()

    def _warn_once(self) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("Robot evaluation telemetry incomplete. Training continues.", exc_info=True)

    def publish(self, timesteps: int, episodes: int, log: Any) -> None:
        panel, self._panel = self._panel, {name: [] for name in self._ledgers}
        self._ordinals.clear()
        self._policy_clips.clear()
        self._predictions.clear()
        try:
            for name, records in panel.items():
                for row in records:
                    row["timesteps"] = timesteps
                self._ledgers[name].extend(records)
            rows = panel[ROBOT_LEDGER_FILENAME]
            self.latest = {
                "timesteps": timesteps,
                **summarize_panel(
                    rows,
                    episodes=episodes,
                    joints=panel[ROBOT_JOINT_FILENAME],
                    parts=panel[ROBOT_PART_FILENAME],
                    power=panel[ROBOT_POWER_FILENAME],
                ),
            }
            self._warn_loads(rows, panel[ROBOT_JOINT_FILENAME], panel[ROBOT_PART_FILENAME])
            self._report(rows, log)
        except Exception:  # noqa: BLE001 - reporting must never change a rollout
            self.latest = {"timesteps": timesteps, "episodes": episodes, "measured": 0}
            self._streaks.clear()
            self._load_streaks.clear()
            self._warn_once()

    def _report(self, rows: list[dict[str, Any]], log: Any) -> None:
        panel = self.latest
        keys = {(r["actuator"], r["family"], r["speed_band"]) for r in rows if (r.get("near_limit_ms") or 0) > 0}
        incomplete = panel["measured"] < panel["episodes"] or panel["unmeasured_drives"]
        self._streaks = {} if incomplete else {key: self._streaks.get(key, 0) + 1 for key in keys}
        # First occurrence, next comparable panel, then once every ten while it persists.
        alert = sorted({drive for (drive, _, _), n in self._streaks.items() if n in (1, 2) or n % 10 == 0})
        recurring = sorted({drive for (drive, _, _), n in self._streaks.items() if n >= 2})
        panel["recurring_drives"] = recurring
        worst = panel["worst"]
        if incomplete or alert:
            msg = (
                f"Robot evaluation at {panel['timesteps']:,} steps: "
                f"{panel['affected']}/{panel['measured']} measured episodes near torque cap"
            )
            if not panel["measured"]:
                msg = f"Robot evaluation at {panel['timesteps']:,} steps: no torque measurements"
            if incomplete:
                msg += f" (incomplete coverage, {panel['episodes']} expected)"
            if worst and panel["affected"]:
                msg += (
                    f", {worst['actuator']} longest {worst['longest_near_limit_ms']:.2f} ms, "
                    f"episode {int(worst['episode'])}, first hit {worst['first_near_limit_s']:.3f} s"
                )
                if worst["speed_mps"] is not None:
                    msg += f", command {worst['speed_mps']:.3f} m/s"
                if worst["panel_seed"] is not None:
                    msg += f", panel seed {worst['panel_seed']}"
            if alert:
                msg += ", alerting drives: " + ", ".join(alert)
            if recurring:
                msg += ", recurring: " + ", ".join(recurring)
            logger.warning("%s", msg)
            self.progress_warnings.append({"timesteps": panel["timesteps"], "source": "robot_eval", "message": msg})
            del self.progress_warnings[:-10]
        for key in ("measured", "affected", "episodes", "peak_rms_nm"):
            if panel[key] is not None:
                log.record("robot_eval/" + key, panel[key])
        if worst:
            for key in ("longest_near_limit_ms", "peak_fraction"):
                log.record("robot_eval/" + key, worst[key])
        for key, metric in {
            **panel.get("loads", {}),
            **{"power_" + k: v for k, v in panel.get("power", {}).items()},
        }.items():
            value = metric.get("value") if isinstance(metric, dict) else metric
            if isinstance(value, (int, float)):
                log.record("robot_eval/" + key, value)

    def _warn_loads(self, drives: list[_Row], joints: list[_Row], parts: list[_Row]) -> None:
        """A persistent worst drive must not hide a different drive's first overload."""
        current: Counter[tuple[str, str]] = Counter()
        for records, component, key, label in (
            (drives, "actuator", "motoring_headroom", "motoring"),
            (drives, "actuator", "motoring_out_of_range", "speed"),
            (drives, "actuator", "reference_above_rated_speed_ms", "speed at elevated voltage"),
            (drives, "actuator", "rolling_5s_headroom", "5 s RMS"),
            (drives, "actuator", "rolling_1s_headroom", "1 s RMS"),
            (drives, "actuator", "case_headroom_c", "case"),
            (drives, "actuator", "winding_headroom_c", "winding"),
            (parts, "part", "margin", "part load"),
            (joints, "joint", "min_travel_deg", "joint travel"),
        ):
            alert = []
            positive = key in ("motoring_out_of_range", "reference_above_rated_speed_ms")
            for record in records:
                value = _number(record.get(key))
                if value is None or not (value > 0 if positive else value < 0):
                    continue
                identity = key, record[component]
                current[identity] = self._load_streaks[identity] + 1
                if current[identity] == 1 or current[identity] % 10 == 0:
                    alert.append(record)
            if not alert:
                continue
            limit = (max if positive else min)(alert, key=lambda r: r[key])
            step = self.latest["timesteps"]
            msg = f"Robot load screen at {step:,} steps, episode {limit['episode']}, {limit[component]}: "
            if key == "min_travel_deg":
                msg += f"joint traveled {-limit[key]:.2f}° beyond a simulated soft stop."
            elif key.endswith("_headroom_c"):
                msg += f"estimated {label} temperature exceeded the supplied limit by {-limit[key]:.2f} °C."
            elif key == "reference_above_rated_speed_ms":
                msg += f"{limit[key]:.2f} ms above rated speed. Check the vendor restriction for the assumed supply voltage."
            elif key == "motoring_out_of_range":
                msg += "loaded speed reached or exceeded the provisional curve. Motoring headroom is unknown."
            else:
                status = limit.get("rating_status") or "estimated"
                msg += f"{status} {label} headroom {limit[key]:.1%}. Check the rating assumptions."
            others = {r[component] for r in alert} - {limit[component]}
            if others:
                msg += " Also affected: " + ", ".join(sorted(others))
            logger.warning("%s", msg)
            self.progress_warnings.append({"timesteps": step, "source": "robot_eval", "message": msg})
            del self.progress_warnings[:-10]
        self._load_streaks = current
