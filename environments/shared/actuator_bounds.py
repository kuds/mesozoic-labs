"""Shared actuator force-bound and scripted gait excitation helpers.

Used by both ``environments/shared/scripts/actuator_saturation_report.py`` and
the per-species actuator-bound test suites (re-exported via
``environments/shared/tests/actuator_bounds_helpers.py``).
"""

from __future__ import annotations

from typing import Any, Literal

import mujoco
import numpy as np

CLIP_EPS = 0.999
GAIT_HZ = 2.5
GAIT_AMPLITUDE = 0.8

# Quadruped diagonal-pair trot: FR+RL in phase, FL+RR antiphase.
_QUAD_PHASES = {"fr_": 0.0, "rl_": 0.0, "fl_": np.pi, "rr_": np.pi}


def position_actuator_ids(model: Any) -> list[int]:
    """IDs of position servos (gaintype fixed, biastype affine) with kp > 0."""
    ids = []
    for i in range(model.nu):
        kp = model.actuator_gainprm[i, 0]
        # Motors (e.g. the Triceratops' torque motors) have gainprm[0] == gear and no position bias.
        if model.actuator_biasprm[i, 1] < 0 and kp > 0:
            ids.append(i)
    return ids


def _leg_phase(name: str) -> float | None:
    """Gait phase for a leg actuator name, or None for non-leg actuators."""
    for prefix, phase in _QUAD_PHASES.items():
        if name.startswith(prefix):
            return phase
    if name.startswith("r_"):
        return 0.0
    if name.startswith("l_"):
        return float(np.pi)
    return None


def gait_commands(model: Any, t: int, hz: float = GAIT_HZ, amplitude: float = GAIT_AMPLITUDE) -> np.ndarray:
    """Scripted sinusoidal gait ctrl vector at step ``t``.

    Leg actuators (by name prefix) run full-amplitude alternating/trot
    sinusoids; everything else gets a 0.4x-amplitude wiggle.
    """
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    mid, amp = (lo + hi) / 2, (hi - lo) / 2
    phase = 2 * np.pi * hz * t * model.opt.timestep
    ctrl = mid.copy()
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        leg = _leg_phase(name)
        s = np.sin(phase + leg) if leg is not None else 0.4 * np.sin(phase)
        ctrl[i] = mid[i] + amplitude * amp[i] * s
    return np.asarray(ctrl)


def measure_clip_fractions(
    env: Any,
    mode: Literal["home_control", "gait"],
    steps: int,
    hz: float = GAIT_HZ,
    amplitude: float = GAIT_AMPLITUDE,
) -> np.ndarray:
    """Per-actuator fraction of ``steps`` spent at the forcerange cap.

    ``mode="home_control"`` retains the XML home-keyframe controls;
    ``mode="gait"`` drives the scripted gait.
    """
    if mode not in {"home_control", "gait"}:
        raise ValueError(f"unknown saturation mode {mode!r}")
    env.reset(seed=0)
    model, data = env.model, env.data
    fr = model.actuator_forcerange[:, 1]
    clip_hits = np.zeros(model.nu)
    for t in range(steps):
        if mode == "gait":
            data.ctrl[:] = gait_commands(model, t, hz=hz, amplitude=amplitude)
        mujoco.mj_step(model, data)
        clip_hits += np.abs(data.actuator_force) >= CLIP_EPS * np.maximum(fr, 1e-9)
    return clip_hits / steps


def clip_fraction(frac: np.ndarray, model: Any, name: str) -> Any:
    """Clip fraction for a named actuator from a measure_clip_fractions result."""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    return frac[i]
