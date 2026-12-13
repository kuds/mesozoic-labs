"""Generated traces for calibration tests only. No measured hardware values."""

import math

import numpy as np

DT = 0.001
AMBIENT = 25.0
SOC = 0.8


def _temperature(loss: np.ndarray, resistance: float, tau: float, start_rise: float) -> list[float]:
    decay = math.exp(-DT / tau)
    rise = [start_rise]
    for watts in loss:
        rise.append(rise[-1] * decay + resistance * float(watts) * (1 - decay))
    return [AMBIENT + value for value in rise]


def _drive_trials(group: str, phase_scale: float, split: str) -> list[dict]:
    held = split == "validation"
    # Each entry is an ordered (joint torque, joint speed) sequence. Both
    # splits reach the same extrema with distinct timing or loads.
    patterns: dict[str, list[tuple[float, float]]] = {
        "hold": [(-2.5 if held else 3.0, 0)],
        "acceleration": [(3, 5), (2, 3), (-3, -5), (-1, -2)],
        "braking": [(3, -5), (2, -3), (-3, 5), (-1, 2)],
        "motion": [(0, 0), (0, 5), (2, 4), (3, -5), (-1, 3)],
        "cooling": [(0, 0)],
    }
    trials = []
    for kind, points in patterns.items():
        torque, speed = np.repeat(points, 60 // len(points), axis=0).T
        if held:
            torque, speed = np.roll(torque, 4), np.roll(speed, 4)
        trial = dict(id=f"{group}-{split}-{kind}", kind=kind, dt_s=DT, ambient_c=AMBIENT)
        start_rise = 0.0
        if kind == "cooling":
            loss = np.zeros_like(torque)
            start_rise = phase_scale + (11.0 if held else 15.0)
        else:
            voltage = np.linspace(45, 51, len(torque))
            power = torque * speed
            loss = 0.1 + 0.2 * torque**2 + 0.01 * speed**2 + np.where(power > 0, 0.15 * power, -0.25 * power)
            trial.update(
                torque_nm=torque.tolist(),
                speed_rad_s=speed.tolist(),
                phase_a=(phase_scale * np.abs(torque)).tolist(),
                voltage_v=voltage.tolist(),
                bus_a=((power + loss) / voltage).tolist(),
            )
        trial["loss_w"] = loss.tolist()
        trial["case_c"] = _temperature(loss, 1.0, 0.015, start_rise)
        trial["winding_c"] = _temperature(loss, 2.0, 0.010, start_rise)
        trials.append(trial)
    return trials


def _group(name: str, component: str, actuators: list[str], phase_scale: float) -> dict:
    return dict(
        id=name,
        component=component,
        actuators=actuators,
        mount="fixture",
        enclosure="fixture",
        source="fixture",
        tolerances=dict(phase_a=0.01, bus_a=0.01, loss_w=0.01, case_c=0.01, winding_c=0.01),
        limits_c=dict(case=26.0, winding=30.0),
        fit=_drive_trials(name, phase_scale, "fit"),
        validation=_drive_trials(name, phase_scale, "validation"),
    )


def _pack_trial(split: str, pattern: list[float]) -> dict:
    current = pattern * 15
    return dict(
        id="pack-" + split,
        dt_s=DT,
        ambient_c=AMBIENT,
        soc=SOC,
        bus_a=current,
        voltage_v=[48 - 0.02 * amps for amps in current],
    )


def bench_bundle() -> dict:
    """A fresh JSON-compatible bench input with three distinct phase gains."""
    direct = [f"{leg}_{axis}" for leg in ("fl", "fr", "rl", "rr") for axis in ("roll", "pitch")]
    return dict(
        schema="mesozoic.robot-bench/v1",
        evidence="synthetic",
        species="triceratops_horridus",
        embodiment="robot",
        physics_revision=2,
        load_frame="joint_output",
        hardware_id="fixture",
        ambient_c=AMBIENT,
        soc=SOC,
        excluded_loads=["compute", "neck", "tail"],
        groups=[
            _group("x4", "X4", direct, 2.0),
            _group("x4-rear", "X4", ["rl_flexion", "rr_flexion"], 3.0),
            _group("x6-fore", "X6-60", ["fl_flexion", "fr_flexion"], 4.0),
        ],
        battery=dict(
            id="pack",
            power_path="bidirectional",
            source="fixture",
            tolerance_v=0.01,
            fit=[_pack_trial("fit", [0, 100, -30, 5])],
            validation=[_pack_trial("validation", [0, 98, -29, 15])],
        ),
    )
