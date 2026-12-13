"""Revision-bound engineering references. Profiles describe the robot, never change its physics.

The strict loader is used by preflight. Advisory consumers resolve once, passing
the resulting snapshot (including an explicit None for raw-only reporting) down
to the probes. No process-wide cache can hide a change between notebook runs.
"""

from __future__ import annotations

import logging
import math
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .model_id import ModelId
from .paths import REPOSITORY_ROOT

if TYPE_CHECKING:
    from .robot_mechanisms import Mechanisms

SCHEMA = "mesozoic.robot-hardware/v1"
logger = logging.getLogger(__name__)


class Unset(Enum):
    AUTO = "resolve"


UNSET = Unset.AUTO


@dataclass(frozen=True)
class PeakLimit:
    """Bilateral joint-output limits valid throughout one continuous exposure.

    Both limits are positive magnitudes. Use a row only if the entire trace
    fits within its duration and absolute speed, with no assumed rest periods.
    A bare peak rating does not establish these limits.
    """

    duration_s: float
    max_speed_rad_s: float
    positive_nm: float
    negative_nm: float


@dataclass(frozen=True)
class Reference:
    """Published module constants, separate from an installed-drive calibration."""

    model: str
    source: str
    nm_per_phase_arms: float
    line_ohm: float
    rated_voltage_v: float
    rated_rpm: float


@dataclass(frozen=True)
class Drive:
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
    reference: Reference | None = None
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


@dataclass(frozen=True)
class HardwareProfile:
    model_id: ModelId
    physics_revision: int
    hardware_revision: str
    power_path: str | None
    rails: Mapping[str, float]
    drives: Mapping[str, Drive]
    drive_rails: Mapping[str, str]
    limbs: Mapping[str, str]
    spring_groups: Mapping[str, tuple[str, ...]]
    excluded_actuators: tuple[str, ...]
    excluded_parts: tuple[str, ...]
    unmodeled_servo_saturation: tuple[str, ...]
    mechanisms: Mechanisms

    def record(self) -> dict[str, Any]:
        """Expanded, independent snapshot. The digest covers this exact JSON payload."""
        return {
            "schema": SCHEMA,
            **self.model_id.record(),
            "physics_revision": self.physics_revision,
            "hardware_revision": self.hardware_revision,
            "load_frame": "joint_output",
            "current_convention": "phase_rms",
            "power_path": self.power_path,
            "rails": dict(self.rails),
            "drives": {name: asdict(drive) for name, drive in self.drives.items()},
            "drive_rails": dict(self.drive_rails),
            "limbs": dict(self.limbs),
            "spring_groups": dict(self.spring_groups),
            "excluded_actuators": self.excluded_actuators,
            "excluded_parts": self.excluded_parts,
            "unmodeled_servo_saturation": self.unmodeled_servo_saturation,
            "mechanisms": asdict(self.mechanisms),
        }

    @cached_property
    def digest(self) -> str:
        from .result_bundle.hashing import canonical_json_sha256

        return canonical_json_sha256(self.record())


def _table(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a table for {key}")
    for name in value:
        _label(name, key)
    return value


def _keys(table: dict[str, Any], context: str, required: str, optional: str = "") -> None:
    missing = set(required.split()) - table.keys()
    unknown = table.keys() - set(required.split()) - set(optional.split())
    if missing:
        raise ValueError(f"{context}: missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"{context}: unknown fields {sorted(unknown)}")


def _label(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"Expected a nonempty label for {key}")
    return value


def _labels(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} requires a list of names")
    names = tuple(_label(v, name) for v in value)
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate names in {name}")
    return names


def _number(value: Any, key: str, *, minimum: float = 0, inclusive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError(f"{key} must be a finite number")
    if value < minimum or (not inclusive and value == minimum):
        raise ValueError(f"{key} must be {'at least' if inclusive else 'greater than'} {minimum}")
    return float(value)


def _curve(value: Any) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError("motoring_rpm_nm requires at least two [rpm, torque] points")
    points: list[tuple[float, float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Expected [rpm, torque] in motoring_rpm_nm")
        rpm, torque = (_number(v, "motoring_rpm_nm", inclusive=True) for v in row)
        if (not points and rpm != 0) or (points and rpm <= points[-1][0]):
            raise ValueError("Motoring speeds must start at zero and strictly increase")
        points.append((rpm, torque))
    return tuple(points)


def _limits(value: Any) -> tuple[PeakLimit, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("joint_peak_envelope requires a list of duration and speed limits")
    limits = []
    for row in value:
        _keys(_table(row, "peak limit"), "peak limit", "duration_s max_speed_rad_s positive_nm negative_nm")
        limits.append(PeakLimit(**{k: _number(v, k, inclusive=k == "max_speed_rad_s") for k, v in row.items()}))
    return tuple(limits)


def _reference(value: Any) -> Reference:
    table = _table(value, "reference")
    _keys(table, "reference", "model source current_convention nm_per_phase_arms line_ohm rated_voltage_v rated_rpm")
    if table["current_convention"] != "phase_rms":
        raise ValueError("Reference current_convention must be phase_rms")
    return Reference(
        _label(table["model"], "model"),
        _label(table["source"], "source"),
        **{k: _number(table[k], k) for k in ("nm_per_phase_arms", "line_ohm", "rated_voltage_v", "rated_rpm")},
    )


def _component(value: Any, name: str, rails: dict[str, float]) -> dict[str, Any]:
    data = _table(value, name)
    ratings = "rated_output_nm rating_voltage_v no_load_rad_s peak_output_nm continuous_output_nm"
    _keys(
        data,
        name,
        "rail source status scenario",
        ratings + " mount ambient_c reference motoring_rpm_nm",
    )
    rail = _label(data["rail"], "rail")
    if rail not in rails:
        raise ValueError(f"{name} references an unknown rail {rail}")
    if data["status"] not in ("reference_only", "provisional"):
        raise ValueError(f"{name} must have reference_only or provisional status")
    fields: dict[str, Any] = {k: _label(data[k], k) for k in ("source", "scenario", "status", "mount") if k in data}
    fields.update({k: _number(data[k], k) for k in ratings.split() if k in data})
    if fields.get("continuous_output_nm", 0) > fields.get("peak_output_nm", math.inf):
        raise ValueError(f"{name} continuous rating exceeds peak")
    if "ambient_c" in data:
        fields["ambient_c"] = _number(data["ambient_c"], "ambient_c", minimum=-273.15)
    if "reference" in data:
        fields["reference"] = _reference(data["reference"])
    if "motoring_rpm_nm" in data:
        fields["motoring_rpm_nm"] = _curve(data["motoring_rpm_nm"])
    return fields


def profile_path(model_id: ModelId) -> Path:
    return model_id.path(REPOSITORY_ROOT / "configs") / "hardware.toml"


def load_hardware(path: Path, model_id: ModelId, physics_revision: int) -> HardwareProfile:
    """Strict schema and reference checks, independent of the plant compiler."""
    from .robot_mechanisms import parse_mechanisms

    with path.open("rb") as file:
        data = tomllib.load(file)
    _keys(
        data,
        "hardware",
        "schema species embodiment physics_revision hardware_revision load_frame rails components drives",
        "power_path unmodeled_servo_saturation excluded_actuators excluded_parts spring_groups mechanisms",
    )
    if data["schema"] != SCHEMA or data["load_frame"] != "joint_output":
        raise ValueError(f"Expected {SCHEMA} with load_frame = joint_output")
    if model_id.embodiment != "robot" or ModelId.from_record(data) != model_id:
        raise ValueError(f"Expected a robot hardware profile for {model_id}")
    if (
        type(data["physics_revision"]) is not int
        or type(physics_revision) is not int
        or physics_revision < 1
        or data["physics_revision"] != physics_revision
    ):
        raise ValueError(f"Hardware physics revision mismatch for {model_id}, expected {physics_revision}")
    power_path = data.get("power_path")
    if power_path not in (None, "discharge_only", "bidirectional"):
        raise ValueError("power_path must be discharge_only or bidirectional")
    rails = {k: _number(v, k) for k, v in _table(data["rails"], "rails").items()}
    components = _table(data["components"], "components")
    fields = {k: _component(v, k, rails) for k, v in components.items()}
    drives: dict[str, Drive] = {}
    drive_rails: dict[str, str] = {}
    limbs: dict[str, str] = {}
    for actuator, binding in _table(data["drives"], "drives").items():
        _keys(
            _table(binding, actuator),
            actuator,
            "joint component",
            "limb efficiency drive_turns_per_joint_turn joint_peak_envelope",
        )
        component = _label(binding["component"], "component")
        if component not in fields:
            raise ValueError(f"{actuator} references an unknown component {component}")
        rail = components[component]["rail"]
        drive_rails[actuator] = rail
        if "limb" in binding:
            limbs[actuator] = _label(binding["limb"], "limb")
        efficiency = _number(binding.get("efficiency", 1), "efficiency")
        if efficiency > 1:
            raise ValueError(f"{actuator} efficiency cannot exceed one")
        drives[actuator] = Drive(
            joint=_label(binding["joint"], "joint"),
            component=component,
            voltage_v=rails[rail],
            efficiency=efficiency,
            drive_turns_per_joint_turn=_number(
                binding.get("drive_turns_per_joint_turn", 1), "drive_turns_per_joint_turn"
            ),
            # The measured envelope is in the joint frame. Two instances of
            # one component can have different transmissions and limits.
            joint_peak_envelope=_limits(binding["joint_peak_envelope"]) if "joint_peak_envelope" in binding else (),
            **fields[component],
        )
    if fields.keys() - {drive.component for drive in drives.values()}:
        raise ValueError("Profile has unused components")
    if len({drive.joint for drive in drives.values()}) != len(drives):
        raise ValueError("Duplicate drive joint assignment")
    excluded = _labels(data.get("excluded_actuators", []), "excluded_actuators")
    if drives.keys() & set(excluded):
        raise ValueError("A drive cannot be both mapped and excluded")
    groups = {k: _labels(v, k) for k, v in _table(data.get("spring_groups", {}), "spring_groups").items()}
    if any(not v for v in groups.values()):
        raise ValueError("Empty spring group")
    mechanisms = parse_mechanisms(_table(data.get("mechanisms", {}), "mechanisms"))
    excluded_parts = _labels(data.get("excluded_parts", []), "excluded_parts")
    for member in mechanisms.members:
        if any(path.part in excluded_parts for path in member.paths):
            raise ValueError(f"An excluded part is mapped at {member.joint}")
    for linkage in mechanisms.linkages:
        if linkage.actuator not in drives or drives[linkage.actuator].joint != linkage.joint:
            raise ValueError(f"Linkage {linkage.joint} does not match its configured drive")
        if drives[linkage.actuator].drive_turns_per_joint_turn != 1:
            raise ValueError(f"Square linkage at {linkage.joint} requires a 1:1 transmission")
    return HardwareProfile(
        model_id,
        physics_revision,
        _label(data["hardware_revision"], "hardware_revision"),
        power_path,
        MappingProxyType(rails),
        MappingProxyType(drives),
        MappingProxyType(drive_rails),
        MappingProxyType(limbs),
        MappingProxyType(groups),
        excluded,
        excluded_parts,
        _labels(data.get("unmodeled_servo_saturation", []), "unmodeled_servo_saturation"),
        mechanisms,
    )


def validate_bindings(hardware: HardwareProfile, model: Any, labels: tuple[str, ...] | None = None) -> None:
    """Check names and physical units without relying on model or actuator order."""
    import mujoco

    from .gait.robot_health import drive_names

    if labels is not None:
        unknown = set(hardware.limbs.values()) - set(labels)
        if unknown:
            raise ValueError(f"Unknown limb labels {sorted(unknown)}, expected one of {labels}")
    names = drive_names(model)
    expected = hardware.drives.keys() | set(hardware.excluded_actuators)
    if expected != set(names):
        raise ValueError(
            f"Unmapped actuators {sorted(set(names) - expected)}, absent actuators {sorted(expected - set(names))}"
        )
    driven = set()
    for i, name in enumerate(names):
        joint = model.joint(int(model.actuator_trnid[i, 0])).name
        driven.add(joint)
        drive = hardware.drives.get(name)
        if drive and drive.joint != joint:
            raise ValueError(f"Actuator {name} drives {joint}, expected joint {drive.joint}")
    joints = {model.joint(i).name: i for i in range(model.njnt)}
    for name in hardware.unmodeled_servo_saturation:
        if name not in joints or name in driven:
            raise ValueError(f"Expected an unactuated joint for excluded servo {name}")
    for group, members in hardware.spring_groups.items():
        for name in members:
            if (
                name not in joints
                or name in driven
                or model.jnt_type[joints[name]] != mujoco.mjtJoint.mjJNT_HINGE
                or not model.jnt_stiffness[joints[name]] > 0
            ):
                raise ValueError(f"Expected passive hinge spring {name} for group {group}")


def validate_hardware(hardware: HardwareProfile, model: Any, labels: tuple[str, ...] | None = None) -> None:
    """Strict preflight includes geometry. In live reporting a failed path is isolated."""
    from .robot_mechanisms import validate_mechanisms

    validate_bindings(hardware, model, labels)
    validate_mechanisms(hardware.mechanisms, model)


def resolve_hardware(model_id: ModelId, physics_revision: int | str | None) -> HardwareProfile | None:
    """Advisory path. Never substitute the profile of another robot or revision."""
    if model_id.embodiment != "robot" or type(physics_revision) is not int:
        return None
    try:
        return load_hardware(profile_path(model_id), model_id, physics_revision)
    except (ValueError, OSError) as exc:
        logger.warning("Robot hardware unavailable for %s. Reporting raw loads only (%s).", model_id, exc)
        return None


def hardware_or_resolve(
    hardware: HardwareProfile | None | Unset, model_id: ModelId, physics_revision: int | str | None
) -> HardwareProfile | None:
    if isinstance(hardware, Unset):
        return resolve_hardware(model_id, physics_revision)
    if hardware is not None and (
        hardware.model_id != model_id
        or type(physics_revision) is not int
        or hardware.physics_revision != physics_revision
    ):
        raise ValueError("Hardware profile belongs to a different robot or physics revision")
    return hardware


def current_hardware(model_id: ModelId) -> HardwareProfile | None:
    from .plant_contract import load_plant_versions

    version = load_plant_versions()[1].get(model_id)
    return resolve_hardware(model_id, version.physics_revision) if version is not None else None


def hardware_for_env(env: Any) -> HardwareProfile | None:
    """Convenience for standalone probes without a recorder or model identifier."""
    from .species_names import model_entry, model_ids

    cls = type(getattr(env, "unwrapped", env))
    for model_id in model_ids():
        if (
            model_id.embodiment == "robot"
            and model_entry(model_id)["env_entrypoint"] == f"{cls.__module__}:{cls.__name__}"
        ):
            return current_hardware(model_id)
    return None
