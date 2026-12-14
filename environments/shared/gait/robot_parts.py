"""Substep load estimates for declared square linkages and hinge reactions.

Read only simultaneous values, including the post-constraint pass when it
is already available. See docs/reviews/ROBOT_PART_LOADS.md for a worked case.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from ..robot_hardware import UNSET, HardwareProfile, Unset, hardware_for_env
from ..robot_mechanisms import LoadPath, PeakAllowable, validate_hinge, validate_linkage

# Compatibility with callers of the original standalone linkage calculation.
# Episode reports always use the profile's own geometry revision and dimensions.
GEOMETRY_REVISION = "fore128-r2/2ef9868a"


def pushrod_load(torque_nm: np.ndarray, angle_rad: np.ndarray, crank_m: float | np.ndarray = 0.028) -> np.ndarray:
    """Signed axial N in the ideal square-at-zero linkage. Near dead centre the estimate is undefined."""
    cosine = np.cos(angle_rad)
    load: np.ndarray = np.full_like(cosine, np.nan, dtype=float)
    np.divide(torque_nm, crank_m * cosine, out=load, where=cosine > 1e-4)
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
    """Capture declared load paths for one episode without retaining live state."""

    def __init__(self, env: Any, *, hardware: HardwareProfile | None | Unset = UNSET):
        if isinstance(hardware, Unset):
            hardware = hardware_for_env(env)
        self._mapped = False
        if hardware is None:
            return
        self._parts = hardware.mechanisms
        if not self._parts.linkages and not self._parts.hinges:
            return
        self._mapped = True
        self._revision = hardware.physics_revision
        model = env.model
        self._dt = float(model.opt.timestep)
        self._frame_skip = int(env.frame_skip)
        self._used = 0

        for hinge in self._parts.hinges:
            validate_hinge(model, hinge.joint)
        self._joints = np.array([model.joint(h.joint).id for h in self._parts.hinges], dtype=int)
        self._bodies = model.jnt_bodyid[self._joints]
        self._roots = model.body_rootid[self._bodies]
        self._elbows = np.array([model.actuator(link.actuator).id for link in self._parts.linkages], dtype=int)
        self._cranks = np.full(len(self._elbows), np.nan)
        for i, link in enumerate(self._parts.linkages):
            try:
                validate_linkage(model, link)
            except ValueError:
                # A stale geometry invalidates this linkage, not unrelated paths.
                continue
            self._cranks[i] = link.crank_m

        # Batch vector operations and preserve only scalar histories for rainflow.
        self._blocks: list[np.ndarray] = []
        self._flexion = np.empty((1024, 2 * len(self._elbows)))
        self._wrenches = np.empty((1024, len(self._joints), 6))
        self._anchors = np.empty((1024, len(self._joints), 3))
        self._axes = np.empty_like(self._anchors)
        self._origin = np.empty_like(self._anchors)

    def sample(self, env: Any) -> None:
        if not self._mapped:
            return
        i = self._used
        data = env.data
        k = len(self._elbows)
        if k:
            self._flexion[i, :k] = data.actuator_force[self._elbows]
            self._flexion[i, k:] = data.actuator_length[self._elbows]
        if len(self._joints):
            if data.flg_rnepost:
                self._wrenches[i] = data.cfrc_int[self._bodies]
            else:
                self._wrenches[i] = np.nan
            self._anchors[i] = data.xanchor[self._joints]
            self._axes[i] = data.xaxis[self._joints]
            self._origin[i] = data.subtree_com[self._roots]
        self._used += 1
        if self._used == len(self._flexion):
            self._blocks.append(self._block())
            self._used = 0

    def _block(self) -> np.ndarray:
        n, k = self._used, len(self._elbows)
        rod = pushrod_load(self._flexion[:n, :k], self._flexion[:n, k:], self._cranks)
        radial, bending = _shoulder_loads(self._wrenches[:n], self._origin[:n] - self._anchors[:n], self._axes[:n])
        return np.column_stack((rod, radial, bending))

    def rows(
        self, physics_revision: int | None, settle_steps: int, *, allowables: Iterable[PeakAllowable] | None = None
    ) -> list[dict[str, Any]]:
        """Summarize an episode. Incompatible revisions and incomplete traces cannot yield a margin."""
        if not self._mapped:
            return []
        samples = np.concatenate([*self._blocks, self._block()])
        split = max(0, settle_steps) * self._frame_skip
        limits = self._parts.allowables if allowables is None else tuple(allowables)
        rows: list[dict[str, Any]] = []

        def add(path: LoadPath, joint: str, load: np.ndarray) -> None:
            if physics_revision != self._revision:
                load = np.full_like(load, np.nan)
            peak = _peak(load)
            cycles, max_range, bins = _cycles(load) if peak is not None else (None, None, None)
            matches = [
                limit
                for limit in limits
                if path.matches(limit, self._parts.geometry_revision)
                and limit.verified is True
                and limit.source.strip()
                and math.isfinite(limit.limit)
                and limit.limit > 0
            ]
            limit = matches[0] if len(matches) == 1 and peak is not None else None
            rows.append(
                {
                    "part": path.part,
                    "joint": joint,
                    "load_kind": path.load_kind,
                    "unit": path.unit,
                    "geometry_revision": self._parts.geometry_revision,
                    "load_frame": path.load_frame,
                    "source": self._parts.source,
                    "assumptions": path.assumptions,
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

        for i, link in enumerate(self._parts.linkages):
            rod = samples[:, i]
            pushrod, bearing, mount = link.paths
            add(pushrod, link.joint, rod)
            add(bearing, link.joint, rod * link.overhang_factor)
            add(mount, link.joint, rod * link.mount_offset_m)
        offset = len(self._elbows)
        for i, hinge in enumerate(self._parts.hinges):
            bearing, output = hinge.paths
            add(bearing, hinge.joint, samples[:, offset + i])
            add(output, hinge.joint, samples[:, offset + len(self._joints) + i])
        return rows
