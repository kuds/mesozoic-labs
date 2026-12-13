"""Triceratops foreleg load estimates from the r2 plant. See docs/reviews/ROBOT_PART_LOADS.md.

The X6 linkage is rendered as fixed masses and the actuator acts at the joint.
Reconstruct the ideal 1:1 transmission from the elbow angle and delivered torque.
The X4 reactions come from MuJoCo's post-constraint pass, already requested by
the IMU. Only read derived fields belonging to the same physics interval.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .robot_health import drive_names

GEOMETRY_REVISION = "fore128-r2/2ef9868a"
_SOURCE = "ROBOT_PART_LOADS/v1"
_CRANK_M = 0.028
_MOUNT_OFFSET_M = 0.077
_SIDES = ("fl", "fr")
_SHOULDERS = tuple(f"{side}_{axis}" for side in _SIDES for axis in ("roll", "pitch"))


@dataclass(frozen=True)
class PeakAllowable:
    """A verified symmetric absolute peak limit for one specific load path."""

    part: str
    geometry_revision: str
    load_frame: str
    load_kind: str
    unit: str
    limit: float
    source: str
    verified: bool = False


def _check_linkage(model: Any, side: str) -> bool:
    """Check the neutral pin offset and a square parallelogram against the compiled XML."""
    drive = model.geom(f"{side}_drive_crank").pos
    elbow = model.body(f"{side}_lower_link").pos
    output = elbow + model.geom(f"{side}_output_crank").pos
    rod = model.geom(f"{side}_pushrod")
    pin = rod.pos - (output + drive) / 2
    mount = model.geom(f"{side}_offset_motor_mount")
    return bool(
        np.isclose(np.linalg.norm(elbow), 0.128)
        and np.isclose(np.linalg.norm(pin), _CRANK_M)
        and np.isclose(np.linalg.norm(output - drive), 2 * rod.size[1])
        and np.isclose(pin @ (output - drive), 0)
        and np.isclose(pin[1], 0)
        and np.isclose(abs(rod.pos[1] - mount.pos[1]), _MOUNT_OFFSET_M)
    )


def pushrod_load(torque_nm: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """Signed axial N in the ideal square-at-zero linkage. Near dead centre the estimate is undefined."""
    cosine = np.cos(angle_rad)
    load: np.ndarray = np.full_like(cosine, np.nan, dtype=float)
    np.divide(torque_nm, _CRANK_M * cosine, where=cosine > 1e-4, out=load)
    return load


def _cycles(load: np.ndarray) -> tuple[float, float, str]:
    """Rainflow ranges in eight equal-width bins, including half cycles at the open ends."""
    # Collapse plateaus before looking for sign changes.
    distinct = load[np.r_[True, np.diff(load) != 0]]
    delta = np.diff(distinct)
    if not delta.size:
        return 0.0, 0.0, "[]"
    points = distinct[np.r_[True, np.signbit(delta[1:]) != np.signbit(delta[:-1]), True]]
    stack: list[float] = []
    ranges = []
    for point in points.tolist():
        stack.append(point)
        while len(stack) >= 3:
            span = abs(stack[-2] - stack[-3])
            if abs(stack[-1] - stack[-2]) < span:
                break
            ranges.append(span)
            if len(stack) == 3:
                del stack[0]  # half cycle starting at the first point
            else:
                ranges.append(span)  # second half of a closed cycle
                del stack[-3:-1]
    ranges.extend(abs(a - b) for a, b in zip(stack, stack[1:]))
    largest = max(ranges)
    counts = np.histogram(ranges, bins=8, range=(0, largest))[0] / 2
    return len(ranges) / 2, largest, json.dumps(counts.tolist(), separators=(",", ":"))


def _peak(load: np.ndarray) -> float | None:
    return float(np.abs(load).max()) if load.size and np.isfinite(load).all() else None


def _shoulder_loads(wrench: np.ndarray, arm: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radial force and bending moment at the anchor, excluding axial force and shaft torque."""
    force = wrench[..., 3:]
    moment = wrench[..., :3] + np.cross(arm, force)
    return np.linalg.norm(np.cross(axis, force), axis=-1), np.linalg.norm(np.cross(axis, moment), axis=-1)


class PartCapture:
    """Record both forelegs during one evaluation episode. No references to live simulation state survive."""

    def __init__(self, env: Any):
        model = env.model
        self._mapped = model.names.partition(b"\0")[0] == b"triceratops_horridus_robot"
        if not self._mapped:
            return
        self._dt = float(model.opt.timestep)
        self._frame_skip = int(env.frame_skip)
        self._used = 0
        self._joints = np.array([model.joint(name).id for name in _SHOULDERS])
        self._bodies = model.jnt_bodyid[self._joints]
        self._root = int(model.body_rootid[self._bodies[0]])
        self._elbows = np.array([model.actuator(f"{side}_flexion").id for side in _SIDES])
        try:
            names = drive_names(model)
            self._linkage = all(
                names[i] == model.joint(model.actuator_trnid[i, 0]).name and _check_linkage(model, side)
                for side, i in zip(_SIDES, self._elbows)
            )
        except (KeyError, ValueError):
            self._linkage = False
        # Batch the vector operations. Keep only ten scalar signals per tick for rainflow.
        self._blocks: list[np.ndarray] = []
        self._flexion = np.empty((1024, 4))
        self._wrenches = np.empty((1024, 4, 6))
        self._anchors = np.empty((1024, 4, 3))
        self._axes = np.empty_like(self._anchors)
        self._origin = np.empty((1024, 3))

    def sample(self, env: Any) -> None:
        if not self._mapped:
            return
        i = self._used
        data = env.data
        self._flexion[i, :2] = data.actuator_force[self._elbows]
        self._flexion[i, 2:] = data.actuator_length[self._elbows]
        if data.flg_rnepost:
            self._wrenches[i] = data.cfrc_int[self._bodies]
        else:
            self._wrenches[i] = np.nan
        self._anchors[i] = data.xanchor[self._joints]
        self._axes[i] = data.xaxis[self._joints]
        self._origin[i] = data.subtree_com[self._root]
        self._used += 1
        if self._used == len(self._flexion):
            self._blocks.append(self._block())
            self._used = 0

    def _block(self) -> np.ndarray:
        n = self._used
        rod = pushrod_load(self._flexion[:n, :2], self._flexion[:n, 2:]) if self._linkage else np.full((n, 2), np.nan)
        radial, bending = _shoulder_loads(
            self._wrenches[:n], self._origin[:n, None] - self._anchors[:n], self._axes[:n]
        )
        return np.column_stack((rod, radial, bending))

    def rows(
        self, physics_revision: int | None, settle_steps: int, *, allowables: Iterable[PeakAllowable] = ()
    ) -> list[dict[str, Any]]:
        """Summarize an episode. Incompatible revisions and incomplete traces cannot yield a margin."""
        if not self._mapped:
            return []
        samples = np.concatenate([*self._blocks, self._block()])
        split = max(0, settle_steps) * self._frame_skip
        limits = tuple(allowables)
        rows: list[dict[str, Any]] = []

        def add(part: str, joint: str, kind: str, frame: str, assumption: str, load: np.ndarray) -> None:
            unit = "N·m" if kind == "bending_moment" else "N"
            if physics_revision != 2:
                load = np.full_like(load, np.nan)
            peak = _peak(load)
            cycles, max_range, bins = _cycles(load) if peak is not None else (None, None, None)
            matches = [
                limit
                for limit in limits
                if (limit.part, limit.geometry_revision, limit.load_frame, limit.load_kind, limit.unit)
                == (part, GEOMETRY_REVISION, frame, kind, unit)
                and limit.verified
                and limit.source.strip()
                and math.isfinite(limit.limit)
                and limit.limit > 0
            ]
            limit = matches[0] if len(matches) == 1 and peak is not None else None
            rows.append(
                {
                    "part": part,
                    "joint": joint,
                    "load_kind": kind,
                    "unit": unit,
                    "geometry_revision": GEOMETRY_REVISION,
                    "load_frame": frame,
                    "source": _SOURCE,
                    "assumptions": assumption,
                    "sample_hz": 1 / self._dt,
                    "coverage": "estimated" if peak is not None else "unavailable",
                    "peak_load": peak,
                    "peak_time_s": int(np.abs(load).argmax()) * self._dt if peak is not None else None,
                    "startup_peak_load": _peak(load[:split]),
                    "settled_peak_load": _peak(load[split:]),
                    "cycle_count": cycles,
                    "max_cycle_range": max_range,
                    "range_counts_json": bins,
                    "allowable": limit.limit if limit else None,
                    "allowable_source": limit.source if limit else None,
                    "margin": 1 - peak / limit.limit if peak is not None and limit else None,
                }
            )

        for i, side in enumerate(_SIDES):
            joint = f"{side}_flexion"
            rod = samples[:, i]
            add(f"{side}_pushrod", joint, "pushrod_force", "rod_axis", "ideal_1:1", rod)
            add(
                f"{side}_x6_bearing",
                joint,
                "bearing_radial_force",
                "x6_radial",
                "overhang_1.7x_scenario",
                rod * 1.7,
            )
            add(
                f"{side}_offset_motor_mount",
                joint,
                "bending_moment",
                "mount_midplane",
                "rod_only_77mm",
                rod * _MOUNT_OFFSET_M,
            )
        radial, bending = samples[:, 2:6], samples[:, 6:]
        for i, joint in enumerate(_SHOULDERS):
            side, axis = joint.split("_")
            drive = f"{side}_x4_{axis}"
            add(f"{drive}_bearing", joint, "bearing_radial_force", "hinge_anchor", "net_radial", radial[:, i])
            add(f"{drive}_output", joint, "bending_moment", "hinge_anchor", "net_bending", bending[:, i])
        return rows
