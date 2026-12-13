"""Revision-specific, advisory load comparisons for the two robot plants.

The inputs are measured joint-output torques in N m and signed joint speeds
in rad/s, validated by robot_health.drive_names. No simulated cap enters a
rating. The references here are design scenarios, with no safety verdict.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..model_id import ModelId

RATING_PROFILE = "mesozoic.drive-ratings/v1"
_TRIKE = ModelId("triceratops_horridus", "robot")
_BIPED = ModelId("compsognathus_longipes", "robot")
_FOLDED = ("neck_pitch", "neck_yaw", "tail_pitch", "tail_yaw")


@dataclass(frozen=True)
class PeakLimit:
    """Bilateral joint-output limits valid throughout one continuous exposure.

    Both limits are positive magnitudes. Use a row only if the entire trace
    fits within its duration and absolute speed, with no assumed rest periods.
    Neither installed profile has this evidence.
    """

    duration_s: float
    max_speed_rad_s: float
    positive_nm: float
    negative_nm: float


@dataclass(frozen=True)
class _Reference:
    """Published module constants, separate from an installed-drive calibration."""

    model: str
    source: str
    nm_per_phase_arms: float
    line_ohm: float
    rated_voltage_v: float
    rated_rpm: float


# See docs/reviews/ROBOT_BENCH.md for the vendor tests and the RMS convention.
_X4 = _Reference("RMD-X4-P36-36-E-L", "https://www.myactuator.com/x4-36-l-details", 1.8, 0.4, 24, 83)
_X6 = _Reference("RMD-X6-P20-60-E", "https://www.myactuator.com/x6-60details", 2.1, 0.41, 48, 153)


@dataclass(frozen=True)
class _Drive:
    joint: str
    component: str
    source: str
    status: str
    scenario: str
    voltage_v: float
    mount: str | None = None
    ambient_c: float | None = None
    # Rated references are quoted at the geared output. The reduction below
    # is from that output to the joint, excluding the internal gearbox.
    drive_turns_per_joint_turn: float = 1.0
    efficiency: float = 1.0
    reference: _Reference | None = None
    rated_output_nm: float | None = None
    rating_voltage_v: float | None = None
    no_load_rad_s: float | None = None
    peak_output_nm: float | None = None
    continuous_output_nm: float | None = None
    motoring_rpm_nm: tuple[tuple[float, float], ...] = ()
    joint_peak_envelope: tuple[PeakLimit, ...] = ()

    @property
    def joint_factor(self) -> float:
        return self.drive_turns_per_joint_turn * self.efficiency


def _leg_drive(joint: str) -> _Drive:
    # The r2 plant is the 15.50 kg fore128 build, not the review's optional
    # B1/B2 upgrades. The flexion parallelogram is 1:1. The review's 0.90
    # transfer assumption is a symmetric derating for the RMS screen only
    # and a forward efficiency for the motoring screen.
    elbow = joint in ("fl_flexion", "fr_flexion")
    return _Drive(
        joint=joint,
        component="X6-60" if elbow else "X4",
        source="docs/reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md",
        status="provisional",
        scenario="fore128-conductive-mount",
        voltage_v=48.0,
        reference=_X6 if elbow else _X4,
        mount="conductive aluminium",
        ambient_c=27.0,
        efficiency=0.9 if joint.endswith("_flexion") else 1.0,
        continuous_output_nm=12.0 if elbow else 7.5,  # X6 is a stand-in (review §12).
        peak_output_nm=60.0 if elbow else 30.0,
        # Review §§4–5. A motoring model only, with no braking or peak-duration rating.
        motoring_rpm_nm=() if elbow else ((0.0, 21.0), (83.0, 21.0), (111.0, 0.0)),
    )


def _servo(joint: str) -> _Drive:
    roll = joint.endswith("_hip_roll")
    return _Drive(
        joint=joint,
        component="STS3250-C001" if roll else "STS3215-C018",
        source="docs/reviews/COMPSOGNATHUS_ROBOT_DESIGN.md",
        status="reference_only",
        scenario="regulated-rail",
        voltage_v=11.5,
        rating_voltage_v=12.0,
        # environments/compsognathus_longipes/data/model_parameters.json.
        # Neither the 12 V rating nor the derated simulation cap establishes
        # a continuous allowance, a peak duration or a torque-speed curve.
        rated_output_nm=1.569064 if roll else 0.980665,
        no_load_rad_s=7.873666 if roll else 4.717106,
    )


_PROFILES = {
    (_TRIKE, 2): {
        name: _leg_drive(name)
        for leg in ("fl", "fr", "rl", "rr")
        for name in (f"{leg}_roll", f"{leg}_pitch", f"{leg}_flexion")
    },
    (_BIPED, 2): {
        f"{side}_{axis}_act": _servo(f"{side}_{axis}")
        for side in ("left", "right")
        for axis in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle", "ankle_roll")
    },
}


def _drives(model_id: ModelId, physics_revision: int | str | None) -> dict[str, _Drive]:
    if not isinstance(physics_revision, int):
        return {}
    return _PROFILES.get((model_id, physics_revision), {})


def rating_profile(model_id: ModelId, physics_revision: int | str | None) -> dict[str, Any]:
    """Export the assumptions behind a report, keyed by the MJCF actuator."""
    drives = _drives(model_id, physics_revision)
    return {
        "schema": RATING_PROFILE,
        **model_id.record(),
        "physics_revision": physics_revision,
        "frame": "geared output references converted to joint output",
        "drives": {name: asdict(drive) for name, drive in drives.items()},
        "unmodeled_servo_saturation": list(_FOLDED) if model_id == _TRIKE and drives else [],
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


def _motoring(drive: _Drive, torque: np.ndarray, speed: np.ndarray) -> tuple[float | None, bool | None]:
    # Negative power is braking. Zero speed with applied torque is a loaded hold.
    if not drive.motoring_rpm_nm:
        return None, None
    motoring = (torque != 0) & ((np.signbit(torque) == np.signbit(speed)) | (speed == 0))
    if not motoring.any():
        return None, None
    rpm = np.abs(speed[motoring]) * drive.drive_turns_per_joint_turn * (30 / math.pi)
    knots, limits = zip(*drive.motoring_rpm_nm)
    allowable = np.interp(rpm, knots, limits) * drive.joint_factor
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
) -> dict[str, Any]:
    """Compare one drive's delivered load to a named profile in joint units.

    The RMS screen assumes a constant, symmetric continuous reference at
    every speed. The separate motoring screen uses synchronized samples.
    Short windows and missing evidence stay unavailable. Negative reserves
    are preserved.
    """
    drives = _drives(model_id, physics_revision)
    drive = drives.get(actuator)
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
        "unmodeled_servo_saturation": ",".join(_FOLDED) if drives and model_id == _TRIKE else None,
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
