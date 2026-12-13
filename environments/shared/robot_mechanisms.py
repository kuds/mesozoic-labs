"""Declared geometry and supported load paths for robot hardware profiles.

The TOML binds part names and dimensions to two reviewed calculations. Neither
the profile nor the validation code modifies the compiled model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from .robot_hardware import _label, _number


@dataclass(frozen=True)
class PeakAllowable:
    """A symmetric absolute peak limit for one specific load path."""

    part: str
    geometry_revision: str
    load_frame: str
    load_kind: str
    unit: str
    limit: float
    source: str
    verified: bool = False


@dataclass(frozen=True)
class LoadPath:
    part: str
    load_kind: str
    load_frame: str
    assumptions: str

    @property
    def unit(self) -> str:
        return "N·m" if self.load_kind == "bending_moment" else "N"

    def matches(self, limit: PeakAllowable, revision: str) -> bool:
        return (limit.part, limit.geometry_revision, limit.load_frame, limit.load_kind, limit.unit) == (
            self.part,
            revision,
            self.load_frame,
            self.load_kind,
            self.unit,
        )


@dataclass(frozen=True)
class SquareLinkage:
    """A parallel crank pair perpendicular to the pushrod at zero flexion."""

    joint: str
    actuator: str
    drive_crank: str
    output_crank: str
    pushrod: str
    bearing: str
    bearing_frame: str
    mount: str
    link_m: float
    crank_m: float
    mount_offset_m: float
    overhang_factor: float

    @property
    def paths(self) -> tuple[LoadPath, LoadPath, LoadPath]:
        return (
            LoadPath(self.pushrod, "pushrod_force", "rod_axis", "ideal_1:1"),
            LoadPath(
                self.bearing, "bearing_radial_force", self.bearing_frame, f"overhang_{self.overhang_factor:g}x_scenario"
            ),
            LoadPath(self.mount, "bending_moment", "mount_midplane", f"rod_only_{1000 * self.mount_offset_m:g}mm"),
        )


@dataclass(frozen=True)
class Hinge:
    joint: str
    bearing: str
    output: str

    @property
    def paths(self) -> tuple[LoadPath, LoadPath]:
        return (
            LoadPath(self.bearing, "bearing_radial_force", "hinge_anchor", "net_radial"),
            LoadPath(self.output, "bending_moment", "hinge_anchor", "net_bending"),
        )


@dataclass(frozen=True)
class Mechanisms:
    geometry_revision: str = ""
    source: str = ""
    linkages: tuple[SquareLinkage, ...] = ()
    hinges: tuple[Hinge, ...] = ()
    allowables: tuple[PeakAllowable, ...] = ()

    @property
    def members(self) -> tuple[SquareLinkage | Hinge, ...]:
        return (*self.linkages, *self.hinges)

    @property
    def paths(self) -> tuple[LoadPath, ...]:
        return tuple(path for member in self.members for path in member.paths)


_Row = TypeVar("_Row", SquareLinkage, Hinge, PeakAllowable)


def _entries(raw: dict[str, Any], section: str, cls: type[_Row]) -> tuple[_Row, ...]:
    entries = raw.get(section, [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected array of tables for mechanisms.{section}")
    rows: list[_Row] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Expected a table in mechanisms.{section}")
        row = dict(entry)
        for key, value in row.items():
            if key == "verified":
                if not isinstance(value, bool):
                    raise ValueError("Expected boolean for mechanisms.allowables.verified")
            elif key in ("limit", "link_m", "crank_m", "mount_offset_m", "overhang_factor"):
                row[key] = _number(value, f"mechanisms.{section}.{key}")
            else:
                _label(value, f"mechanisms.{section}.{key}")
        try:
            rows.append(cls(**row))
        except TypeError as exc:
            raise ValueError(f"Invalid fields in mechanisms.{section}: {exc}") from exc
    return tuple(rows)


def parse_mechanisms(raw: dict[str, Any]) -> Mechanisms:
    """Reject conflicting bindings before any load or margin can be estimated."""
    if not isinstance(raw, dict):
        raise ValueError("Expected mechanisms table")
    if not raw:
        return Mechanisms()
    extra = raw.keys() - {"geometry_revision", "source", "linkages", "hinges", "allowables"}
    if extra:
        raise ValueError(f"Unknown mechanisms keys: {sorted(extra)}")
    mechanisms = Mechanisms(
        geometry_revision=_label(raw.get("geometry_revision"), "mechanisms.geometry_revision"),
        source=_label(raw.get("source"), "mechanisms.source"),
        linkages=_entries(raw, "linkages", SquareLinkage),
        hinges=_entries(raw, "hinges", Hinge),
        allowables=_entries(raw, "allowables", PeakAllowable),
    )
    members = mechanisms.members
    if not members:
        raise ValueError("Expected a linkage or hinge in mechanisms")
    if len({m.joint for m in members}) != len(members):
        raise ValueError("Duplicate mechanisms joint")
    paths = mechanisms.paths
    by_part = {path.part: path for path in paths}
    if len(by_part) != len(paths):
        raise ValueError("Duplicate mechanisms part")
    seen: set[str] = set()
    for limit in mechanisms.allowables:
        if limit.part in seen:
            raise ValueError(f"Conflicting peak allowables for {limit.part}")
        path = by_part.get(limit.part)
        if path is None or not path.matches(limit, mechanisms.geometry_revision):
            raise ValueError(f"Peak allowable does not match declared load path for {limit.part}")
        seen.add(limit.part)
    return mechanisms


def validate_hinge(model: Any, name: str) -> None:
    """A subtree reaction may only be assigned to a single hinge."""
    import mujoco

    try:
        joint = model.joint(name).id
    except KeyError as exc:
        raise ValueError(f"Unknown mechanisms joint {name}") from exc
    if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE or model.body_jntnum[model.jnt_bodyid[joint]] != 1:
        raise ValueError(f"Expected a single hinge at {name}")


def validate_linkage(model: Any, link: SquareLinkage) -> None:
    """Verify the joint transmission, frames and neutral parallelogram in the compiled model."""
    import mujoco

    validate_hinge(model, link.joint)
    joint = model.joint(link.joint).id
    child = model.jnt_bodyid[joint]
    parent = model.body_parentid[child]
    try:
        motor = model.actuator(link.actuator).id
        drive = model.geom(link.drive_crank)
        output = model.geom(link.output_crank)
        rod = model.geom(link.pushrod)
        mount = model.geom(link.mount)
    except KeyError as exc:
        raise ValueError(f"Missing linkage binding at {link.joint}: {exc}") from exc
    if (
        model.actuator_trntype[motor] != mujoco.mjtTrn.mjTRN_JOINT
        or model.actuator_trnid[motor, 0] != joint
        or model.actuator_gear[motor, 0] != 1
        or model.jnt_actfrclimited[joint]
    ):
        raise ValueError(f"Expected direct unit-gear hinge drive at {link.joint}")

    # All geometry is in the parent frame at the hinge's zero angle. A capsule's
    # half-length is size[1] along its local z axis.
    elbow = model.body_pos[child]
    span = elbow + output.pos - drive.pos
    pin = rod.pos - drive.pos - span / 2
    axis = model.jnt_axis[joint]
    rod_axis = np.empty(3)
    mujoco.mju_rotVecQuat(rod_axis, np.array([0.0, 0.0, 1.0]), rod.quat)
    if not (
        all(model.geom_bodyid[g.id] == parent for g in (drive, rod, mount))
        and model.geom_bodyid[output.id] == child
        and model.geom_type[rod.id] == mujoco.mjtGeom.mjGEOM_CAPSULE
        and np.allclose(model.body_quat[child, 1:], 0)
        and np.allclose(model.jnt_pos[joint], 0)
        and np.isclose(model.qpos0[model.jnt_qposadr[joint]], 0)
        and np.allclose(np.cross(output.pos, axis), 0)
        and np.isclose(np.linalg.norm(elbow), link.link_m)
        and np.isclose(np.linalg.norm(pin), link.crank_m)
        and np.isclose(np.linalg.norm(span), 2 * rod.size[1])
        and np.allclose(np.cross(span, rod_axis), 0)
        and np.isclose(pin @ span, 0)
        and np.isclose(pin @ axis, 0)
        and np.isclose(span @ axis, 0)
        and np.isclose(abs((rod.pos - mount.pos) @ axis), link.mount_offset_m)
    ):
        raise ValueError(f"Compiled geometry does not match square linkage at {link.joint}")


def validate_mechanisms(mechanisms: Mechanisms, model: Any) -> None:
    for link in mechanisms.linkages:
        validate_linkage(model, link)
    for hinge in mechanisms.hinges:
        validate_hinge(model, hinge.joint)
