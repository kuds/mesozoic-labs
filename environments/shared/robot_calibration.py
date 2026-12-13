"""Advisory robot estimates from independent, hardware-specific bench trials.

The input is always raw observations. Never activate a saved coefficient file,
a rating sheet or a synthetic test fixture in training or replay.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .gait.robot_battery import fit_battery, predict_bus
from .gait.robot_electrical import fit_drive, predict_drive
from .gait.robot_thermal import fit_thermal, predict_thermal
from .model_id import ModelId
from .robot_hardware import UNSET, HardwareProfile, Unset, hardware_or_resolve

_SCHEMA = "mesozoic.robot-calibration/v1"
_CHANNELS = ("case", "winding")
_Record = dict[str, Any]


def _label(data: _Record, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {key}")
    return value


def _labels(data: _Record, key: str) -> list[str]:
    items = data.get(key)
    if not isinstance(items, list) or not items or not all(isinstance(k, str) and k.strip() for k in items):
        raise ValueError(f"Expected nonempty {key} list")
    if len(set(items)) != len(items):
        raise ValueError(f"Duplicate {key}")
    return items


def _trials(group: _Record, ambient: float, soc: float | None = None) -> tuple[list[_Record], list[_Record]]:
    """Refuse a renamed copy of a fit run, even when the metadata differs."""
    ids: set[str] = set()
    seen: set[bytes] = set()
    for split in ("fit", "validation"):
        trials = group[split]
        if not isinstance(trials, list) or not trials:
            raise ValueError(f"Missing {split} trials")
        for row in trials:
            name = _label(row, "id")
            if row["ambient_c"] != ambient or (soc is not None and row["soc"] != soc):
                raise ValueError(f"Operating conditions differ for {name}")
            if soc is not None:
                fields: tuple[str, ...] = ("voltage_v", "bus_a")
            elif row["kind"] == "cooling":
                fields = ("loss_w", "case_c", "winding_c")
                if np.any(np.asarray(row["loss_w"]) != 0):
                    raise ValueError("Cooling requires shutdown at zero loss")
            else:
                fields = ("torque_nm", "speed_rad_s", "voltage_v", "phase_a", "bus_a", "loss_w")
            digest = hashlib.sha256()
            for field in fields:
                if field in row:
                    values = np.asarray(row[field], dtype="<f8")
                    digest.update(field.encode())
                    digest.update(values.tobytes())
            key = digest.digest()
            if name in ids or (split == "validation" and key in seen):
                raise ValueError(f"Duplicate trial or fit/validation overlap for {name}")
            ids.add(name)
            if split == "fit":
                seen.add(key)
    return group["fit"], group["validation"]


def _fit_group(group: _Record, ambient: float, actuators: list[str]) -> _Record:
    train, held = _trials(group, ambient)
    tolerances = group["tolerances"]
    electrical = fit_drive(train, held, tolerances=tolerances)
    # Validate the entire temperature path, including drive-loss error.
    predicted = []
    for row in held:
        if row["kind"] == "cooling" or not any(k + "_c" in row for k in _CHANNELS):
            predicted.append(row)
        else:
            estimates = predict_drive(electrical, row["torque_nm"], row["speed_rad_s"], row["voltage_v"])
            predicted.append({**row, "loss_w": estimates["loss_w"]})
    thermal = {}
    for channel in _CHANNELS:
        sensor = channel + "_c"
        fit = [r for r in train if sensor in r]
        check = [r for r in predicted if sensor in r]
        if fit or check:
            if any(row["kind"] == "motion" and np.count_nonzero(row["speed_rad_s"]) < 2 for row in fit + check):
                raise ValueError("Expected repeated motion in thermal trials")
            thermal[channel] = fit_thermal(
                fit, check, channel=channel, limit_c=group["limits_c"][channel], tolerance_c=tolerances[sensor]
            )
            support = thermal[channel]["support"]
            measured_max = max(max(r["loss_w"]) for r in held if sensor in r)
            support["max_loss_w"] = min(support["max_loss_w"], measured_max)
    return {
        **{key: _label(group, key) for key in ("id", "component", "mount", "enclosure", "source")},
        "actuators": actuators,
        "electrical": electrical,
        "thermal": thermal,
    }


def _fit(
    bundle: _Record, model_id: ModelId, physics_revision: int, hardware: HardwareProfile | None | Unset
) -> _Record:
    if bundle["schema"] != "mesozoic.robot-bench/v1" or bundle["evidence"] not in ("bench", "synthetic"):
        raise ValueError("Unknown bench schema or evidence")
    if (
        ModelId.from_record(bundle) != model_id
        or type(bundle["physics_revision"]) is not int
        or bundle["physics_revision"] != physics_revision
    ):
        raise ValueError("Bench model or physics revision mismatch")
    hardware = hardware_or_resolve(hardware, model_id, physics_revision)
    if hardware is None or not hardware.drives or bundle["load_frame"] != "joint_output":
        raise ValueError("Requires a supported robot revision and joint_output load frame")
    # A user-chosen installation label cannot disambiguate two revisions with
    # the same actuator names. Only numerical tests may use unbound fixtures.
    measured = bundle["evidence"] == "bench"
    if (measured or "hardware_digest" in bundle) and bundle.get("hardware_digest") != hardware.digest:
        raise ValueError("Missing or mismatched hardware_digest. Verify the installation with validate_robot_hardware.")
    if bundle.get("hardware_revision", hardware.hardware_revision) != hardware.hardware_revision:
        raise ValueError("Bench hardware revision mismatch")
    drives = hardware.drives
    ambient, soc = bundle["ambient_c"], bundle["soc"]
    if (
        any(isinstance(v, bool) or not math.isfinite(v) for v in (ambient, soc))
        or ambient <= -273.15
        or not 0 <= soc <= 1
    ):
        raise ValueError("Invalid calibration ambient or state of charge")
    groups = []
    mapped: set[str] = set()
    group_ids: set[str] = set()
    for group in bundle["groups"]:
        names = _labels(group, "actuators")
        if mapped.intersection(names) or group["id"] in group_ids:
            raise ValueError("Duplicate actuator or group id")
        ratios = set()
        for name in names:
            if name not in drives or drives[name].component != group["component"]:
                raise ValueError(f"Component mismatch for actuator {name}")
            ratios.add((drives[name].drive_turns_per_joint_turn, drives[name].efficiency))
        if len(ratios) != 1:
            raise ValueError("Cannot mix transmissions within a calibration group")
        if len({hardware.drive_rails[name] for name in names}) != 1:
            raise ValueError("Cannot mix power rails within a calibration group")
        fitted = _fit_group(group, ambient, names)
        if measured:
            # A matching digest does not establish that the test fixture actually
            # reproduced the declared mounting or exercised the selected rail.
            for name in names:
                drive = drives[name]
                if drive.mount is not None and drive.mount != fitted["mount"]:
                    raise ValueError(f"Bench mount mismatch for actuator {name}")
            voltage = drives[names[0]].voltage_v
            electrical = fitted["electrical"]
            low, high = electrical["ranges"]["voltage_v"]
            if not low <= voltage <= high:
                raise ValueError(f"Configured rail voltage {voltage} V outside bench support [{low}, {high}]")
            electrical["reference_voltage_v"] = voltage
        groups.append(fitted)
        mapped.update(names)
        group_ids.add(group["id"])
    if not groups:
        raise ValueError("Expected at least one drive group")
    pack = bundle.get("battery")
    battery = None
    if pack is not None:
        path = _label(pack, "power_path")
        if path not in ("discharge_only", "bidirectional"):
            raise ValueError("Specify discharge_only or bidirectional battery power_path")
        if measured and path != hardware.power_path:
            raise ValueError("Battery power_path must match the hardware profile")
        if len(set(hardware.drive_rails.values())) != 1:
            raise ValueError("A shared battery estimate requires a single drive rail")
        battery = {
            "power_path": path,
            "id": _label(pack, "id"),
            "source": _label(pack, "source"),
            **fit_battery(
                *_trials(pack, ambient, soc), tolerance_v=pack["tolerance_v"], bidirectional=path == "bidirectional"
            ),
        }
    return {
        "schema": _SCHEMA,
        **model_id.record(),
        "physics_revision": physics_revision,
        "evidence": bundle["evidence"],
        "hardware_id": _label(bundle, "hardware_id"),
        "hardware_digest": hardware.digest,
        "hardware_revision": hardware.hardware_revision,
        "ambient_c": ambient,
        "soc": soc,
        "load_frame": bundle["load_frame"],
        "excluded_loads": _labels(bundle, "excluded_loads"),
        "unmodeled_servo_saturation": list(hardware.unmodeled_servo_saturation),
        "expected_actuators": sorted(drives),
        "groups": groups,
        "battery": battery,
    }


def fit_calibration(
    bundle: _Record, model_id: ModelId, physics_revision: int, *, hardware: HardwareProfile | None | Unset = UNSET
) -> _Record:
    """Fit a versioned profile. Synthetic input is only for direct numerical tests."""
    try:
        raw = json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        profile = _fit(bundle, model_id, physics_revision, hardware)
        profile["profile_id"] = hashlib.sha256((_SCHEMA + profile["hardware_digest"] + raw).encode()).hexdigest()
        json.dumps(profile, allow_nan=False)
        return profile
    except (KeyError, AttributeError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Invalid robot bench input ({exc})") from exc


def load_bench(
    path: Path, model_id: ModelId, physics_revision: int, *, hardware: HardwareProfile | None | Unset = UNSET
) -> _Record:
    """Load user-declared measurements, never fixture data or fitted coefficients."""
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or bundle.get("evidence") != "bench":
        raise ValueError("Expected measured bench evidence")
    return fit_calibration(bundle, model_id, physics_revision, hardware=hardware)


def _temperature(model: _Record, loss: np.ndarray, dt: float, ambient: float) -> _Record:
    interval = model["support"]["dt_s"]
    steps = round(interval / dt)
    if steps < 1 or not math.isclose(steps * dt, interval, rel_tol=1e-12) or loss.size % steps:
        raise ValueError("Requires complete thermal sampling intervals")
    mean = loss.reshape(-1, steps).mean(axis=1)
    return predict_thermal(model, mean, interval, ambient)


def _drive_summary(group: _Record, signals: _Record, dt: float, ambient: float, shared_bus: bool) -> _Record:
    phase, loss, bus = (signals[key] for key in ("phase_a", "loss_w", "bus_a"))
    row: _Record = {
        "calibration_group": group["id"],
        "voltage_basis": "shared_bus" if shared_bus else "reference",
        "assumed_voltage_v": None if shared_bus else group["electrical"]["reference_voltage_v"],
        "phase_peak_a": float(phase.max()),
        "phase_rms_a": float(np.sqrt(np.mean(phase**2))),
        "loss_energy_j": float(loss.sum() * dt),
        "loss_peak_w": float(loss.max()),
        "drive_peak_bus_a": float(max(0, bus.max())) if shared_bus else None,
        "drive_peak_regen_a": float(max(0, -bus.min())) if shared_bus else None,
    }
    for channel in _CHANNELS:
        model = group["thermal"].get(channel)
        reason = None
        if model is None:
            reason = "No sensor calibration"
        else:
            try:
                metrics = _temperature(model, loss, dt, ambient)
                row.update({f"{channel}_{key}": value for key, value in metrics.items()})
            except ValueError as exc:
                reason = str(exc)
        row[channel + "_reason"] = reason
    return row


def estimate_episode(
    profile: _Record, names: tuple[str, ...], torque: np.ndarray, velocity: np.ndarray, dt: float
) -> tuple[list[_Record], _Record]:
    """One continuous, independent episode starting at the measured ambient and SOC."""
    if (
        profile["schema"] != _SCHEMA
        or not names
        or len(set(names)) != len(names)
        or torque.ndim != 2
        or not torque.size
        or torque.shape != velocity.shape
        or torque.shape[1] != len(names)
        or not math.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("Expected aligned, nonempty robot drive traces")
    groups = {name: group for group in profile["groups"] for name in group["actuators"]}
    ambient = profile["ambient_c"]
    rows: list[_Record] = [
        dict(
            actuator=name,
            profile_id=profile["profile_id"],
            phase_peak_a=None,
            loss_energy_j=None,
            case_peak_c=None,
            winding_peak_c=None,
            case_headroom_c=None,
            winding_headroom_c=None,
        )
        for name in names
    ]
    power: _Record = dict(
        profile_id=profile["profile_id"],
        hardware_id=profile["hardware_id"],
        evidence=profile["evidence"],
        ambient_c=ambient,
        soc=profile["soc"],
        power_path=profile["battery"]["power_path"] if profile["battery"] else None,
        excluded_loads_json=json.dumps(profile["excluded_loads"]),
        peak_bus_a=None,
        peak_regen_a=None,
        energy_wh=None,
        peak_sag_v=None,
    )
    signals = {}
    watts = np.empty_like(torque, dtype=float)
    for i, name in enumerate(names):
        if name not in groups:
            rows[i]["electrical_reason"] = "Missing drive calibration"
            continue
        model = groups[name]["electrical"]
        voltage = model["reference_voltage_v"]
        try:
            signals[i] = predict_drive(model, torque[:, i], velocity[:, i], voltage)
            watts[:, i] = signals[i]["bus_a"] * voltage
        except ValueError as exc:
            rows[i]["electrical_reason"] = str(exc)

    # The loss model is voltage independent within its support. Resolve the
    # common voltage before publishing any bus estimates, including per-drive.
    reason = None
    if len(signals) != len(names) or sorted(names) != profile["expected_actuators"]:
        reason = "Missing or unsupported drive traces"
    elif profile["battery"] is None:
        reason = "Missing battery calibration"
    else:
        try:
            pack = predict_bus(profile["battery"], watts, dt, ambient, profile["soc"])
            signals = {
                i: predict_drive(groups[name]["electrical"], torque[:, i], velocity[:, i], pack["voltage_v"])
                for i, name in enumerate(names)
            }
            power.update(pack["summary"])
        except ValueError as exc:
            reason = str(exc)
    for i, signal in signals.items():
        rows[i].update(_drive_summary(groups[names[i]], signal, dt, ambient, reason is None))
    if reason is None and any(row[channel + "_peak_c"] is None for row in rows for channel in _CHANNELS):
        reason = "Missing or unsupported thermal channels"
    power["power_status"] = "unavailable" if not signals else "partial" if reason else "validated"
    power["power_reason"] = reason
    return rows, power
