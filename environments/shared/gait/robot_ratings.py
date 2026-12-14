"""Revision-specific, advisory load comparisons for configured robot drives.

The inputs are measured joint-output torques in N m and signed joint speeds
in rad/s, validated by robot_health.drive_names. No simulated cap enters a
rating. The references here are design scenarios, with no safety verdict.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np

from ..model_id import ModelId
from ..robot_hardware import UNSET, Drive, HardwareProfile, PeakLimit, Unset, hardware_or_resolve

RATING_PROFILE = "mesozoic.drive-ratings/v1"


def rating_profile(
    model_id: ModelId,
    physics_revision: int | str | None,
    *,
    hardware: HardwareProfile | None | Unset = UNSET,
) -> dict[str, Any]:
    """Export the assumptions behind a report, keyed by the MJCF actuator."""
    profile = hardware_or_resolve(hardware, model_id, physics_revision)
    return {
        "schema": RATING_PROFILE,
        **model_id.record(),
        "physics_revision": physics_revision,
        "hardware_revision": profile.hardware_revision if profile else None,
        "hardware_digest": profile.digest if profile else None,
        "frame": "geared output references converted to joint output",
        "drives": {name: asdict(drive) for name, drive in profile.drives.items()} if profile else {},
        "unmodeled_servo_saturation": list(profile.unmodeled_servo_saturation) if profile else [],
    }


def _peak_headroom(envelope: tuple[PeakLimit, ...], torque: np.ndarray, speed: np.ndarray, dt: float) -> float | None:
    """Best applicable documented row. Never extrapolate a bare peak torque."""
    if not envelope:
        return None
    duration = len(torque) * dt
    max_speed = float(np.abs(speed).max())
    positive, negative = max(0.0, float(torque.max())), max(0.0, -float(torque.min()))
    return max(
        (
            1.0 - max(positive / row.positive_nm, negative / row.negative_nm)
            for row in envelope
            if duration <= row.duration_s and max_speed <= row.max_speed_rad_s
        ),
        default=None,
    )


def _motoring(drive: Drive, torque: np.ndarray, speed: np.ndarray) -> tuple[float | None, bool | None]:
    # Negative power is braking. Zero speed with applied torque is a loaded hold.
    if not drive.motoring_rpm_nm:
        return None, None
    motoring = (torque != 0) & ((np.signbit(torque) == np.signbit(speed)) | (speed == 0))
    if not motoring.any():
        return None, None
    rpm = np.abs(speed[motoring]) * drive.drive_turns_per_joint_turn * (30 / math.pi)
    knots, limits = zip(*drive.motoring_rpm_nm)
    # Never extend a published range using the endpoint torque.
    allowable = np.interp(rpm, knots, limits, left=0.0, right=0.0) * drive.joint_factor
    if (allowable <= 0).any():
        return None, True
    return 1.0 - float(np.max(np.abs(torque[motoring]) / allowable)), False


def rating_metrics(
    model_id: ModelId,
    physics_revision: int | str | None,
    actuator: str,
    torque: np.ndarray,
    speed: np.ndarray | None,
    dt: float,
    rms: dict[str, Any],
    *,
    hardware: HardwareProfile | None | Unset = UNSET,
) -> dict[str, Any]:
    """Compare one drive's delivered load to a named profile in joint units.

    The RMS screen assumes a constant, symmetric continuous reference at
    every speed. The separate motoring screen uses synchronized samples.
    Short windows and missing evidence stay unavailable. Negative reserves
    are preserved.
    """
    profile = hardware_or_resolve(hardware, model_id, physics_revision)
    drive = profile.drives.get(actuator) if profile else None
    folded = profile.unmodeled_servo_saturation if profile else ()
    continuous = None
    if drive and drive.continuous_output_nm is not None:
        continuous = drive.continuous_output_nm * drive.joint_factor
    result: dict[str, Any] = {
        "rating_profile": RATING_PROFILE if drive else None,
        "rating_status": drive.status if drive else "unavailable",
        "rating_scenario": drive.scenario if drive else None,
        "rating_source": drive.source if drive else None,
        "component": drive.component if drive else None,
        "rating_joint": drive.joint if drive else None,
        "unmodeled_servo_saturation": ",".join(folded) if folded else None,
        "continuous_nm": continuous,
        "motoring_headroom": None,
        "motoring_out_of_range": None,
        "peak_headroom": None,
        "reference_phase_rms_a": None,
        "reference_copper_mean_w": None,
        "reference_copper_energy_j": None,
        "reference_above_rated_speed_ms": None,
    }
    valid = torque.ndim == 1 and len(torque) > 0 and math.isfinite(dt) and dt > 0 and np.isfinite(torque).all()
    for key, duration in (("continuous", 0), ("rolling_1s", 1), ("rolling_5s", 5)):
        load = rms.get("rms_nm" if duration == 0 else f"{key}_rms_nm")
        utilization = None
        if (
            valid
            and continuous
            and len(torque) * dt >= duration
            and load is not None
            and math.isfinite(load)
            and load >= 0
        ):
            utilization = float(load) / continuous
        result[f"{key}_utilization"] = utilization
        result[f"{key}_headroom"] = None if utilization is None else 1.0 - utilization
    if valid and drive and speed is not None and speed.shape == torque.shape and np.isfinite(speed).all():
        result["motoring_headroom"], result["motoring_out_of_range"] = _motoring(drive, torque, speed)
        result["peak_headroom"] = _peak_headroom(drive.joint_peak_envelope, torque, speed, dt)
        ref = drive.reference
        if ref:
            # Symmetric joint-output derating even when braking. Assume a
            # balanced Y winding and line-to-line resistance at fixed temperature.
            mean_square = float(np.mean(np.square(torque / (drive.joint_factor * ref.nm_per_phase_arms))))
            copper_w = 1.5 * ref.line_ohm * mean_square
            result["reference_phase_rms_a"] = math.sqrt(mean_square)
            result["reference_copper_mean_w"] = copper_w
            result["reference_copper_energy_j"] = copper_w * len(torque) * dt
            # Vendor speed restriction applies only above rated supply voltage.
            if drive.voltage_v > ref.rated_voltage_v:
                rpm = np.abs(speed) * drive.drive_turns_per_joint_turn * (30 / math.pi)
                result["reference_above_rated_speed_ms"] = (
                    int(np.count_nonzero(rpm > ref.rated_rpm * (1 + 1e-12))) * dt * 1000
                )
    return result
