"""Fingerprint the plant that a marine checkpoint was trained on. See SWIMMING.md.

The plant is the compiled model, the added-mass solver that integrates it and the
map from an action to the actuator controls. Every checkpoint, ``settings.json``
and ``screen.json`` records the fingerprint. Continuing, warm-starting or
screening a checkpoint refuses a different plant unless the caller allows the change.
"""

import hashlib
import json
import re
import subprocess
import warnings
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

# Private on purpose, like the digest snapshot harness: the plant contract's canonical
# encoding rounds every float to 12 significant digits before hashing, so last-ulp
# compiler roundoff on another platform (Colab or a local machine) does not change a digest.
from environments.shared.plant_contract.digests import _callable_semantics, _semantic_digest
from environments.shared.plant_contract.physics_layer import compiled_physics_payload

PLANT_SCHEMA = "marine.plant/v1"
_ROOT = Path(__file__).resolve().parents[2]
_PHYSICS = Path(__file__).with_name("hydrodynamics.py")
_SHOWN = 8
# Rounding alone cannot absorb a residue such as 6.9e-17 where another platform
# computes 0. Entries this small next to their array's largest count as zero.
_RESIDUE = 1e-12
# Each geom_fluid column is its own quantity. Keuppia's arm virtual inertias, about
# 1e-12 m^5, are real next to the order-one coefficients, so scale by column there.
_BY_COLUMN = {"dynamics_geoms.geom_fluid"}


class PlantChangeError(ValueError):
    """A checkpoint's plant identity is missing, invalid or incompatible."""


def _portable(value, *, by_column: bool = False):
    if not isinstance(value, np.ndarray) or value.dtype.kind != "f" or not value.size:
        return value
    magnitude = np.where(np.isfinite(value), np.abs(value), 0.0)
    scale = magnitude.max(axis=0) if by_column else magnitude.max()
    return np.where(np.abs(value) <= _RESIDUE * scale, 0.0, value)


def _components(model: mujoco.MjModel) -> dict:
    """The operating arrays, by name: options, inertias, fluid, actuators, joints, tendons and sites."""
    payload = compiled_physics_payload(model)
    # Sites carry Keuppia's jet lines of action and tendon guides, and the IMU.
    payload["sites"] = {name: np.asarray(getattr(model, name)) for name in ("site_bodyid", "site_pos", "site_quat")}
    components = {}
    for group, fields in payload.items():
        if isinstance(fields, dict):
            for name, value in fields.items():
                key = f"{group}.{name}"
                components[key] = _portable(value, by_column=key in _BY_COLUMN)
        else:
            components[group] = fields
    return components


def _code(species: str) -> dict:
    """The solver and the action-to-control map, which are Python rather than compiled arrays.

    Normalized tokens ignore comments, docstrings and formatting. load_swimmer is
    left out: its edits to the model are among the compiled arrays.
    """
    from examples.nanaimoteuthis_haggarti import hold
    from examples.shared import hydrodynamics

    from . import swim_observation

    if species == "nanaimoteuthis_haggarti":
        functions = [hold.fin_targets, swim_observation.stroke_phase]
        constants = {"STROKE_PERIOD": swim_observation.STROKE_PERIOD}
    else:
        from examples.keuppia_levante import swim

        functions = [swim.apply_action]
        constants = {"JET_N": swim.JET_N, "TENDON_N": swim.TENDON_N}

    def tokens(function) -> str:
        return _callable_semantics(function)["tokens_sha256"]

    return {
        "code.added_mass": tokens(hydrodynamics.AddedMass),
        # Each action is held for one decision.
        "code.controls": {
            "functions": [tokens(function) for function in functions],
            "constants": {**constants, "DECISION_S": swim_observation.DECISION_S},
        },
    }


def control_digest(species: str) -> str:
    """Check a saved control mapping before reconstructing commanded forces without replaying dynamics."""
    return _semantic_digest(PLANT_SCHEMA, _code(species)["code.controls"]).removeprefix("sha256:")[:16]


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def plant_fingerprint(model: mujoco.MjModel, species: str) -> dict:
    """Digest each compiled operating array and the species' solver and control code.

    Only the digests are compared. The raw hydrodynamics.py hash and the git commit are
    provenance only. A comment edit or a new commit leaves the plant, and so the
    comparison, unchanged.
    """
    components = {**_components(model), **_code(species)}
    full = {name: _semantic_digest(PLANT_SCHEMA, value) for name, value in sorted(components.items())}
    return {
        "schema": PLANT_SCHEMA,
        "sha256": _semantic_digest(PLANT_SCHEMA, full).removeprefix("sha256:"),
        # 64 bits per array name which arrays changed, at a fraction of the size.
        "components": {name: digest.removeprefix("sha256:")[:16] for name, digest in full.items()},
        "physics_py_sha256": hashlib.sha256(_PHYSICS.read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
    }


@cache
def _current_plant(species: str) -> str:
    from .swimming import SwimmingEnv

    # Every behavior and the fin Hold environment build the same 4 ms operating plant.
    with SwimmingEnv(species, "hold") as env:
        return json.dumps(plant_fingerprint(env.model, species))


def current_plant(species: str) -> dict:
    """The fingerprint of the plant this checkout builds for the species."""
    plant: dict = json.loads(_current_plant(species))
    return plant


def plant_changes(recorded: object, current: dict) -> list[str]:
    """Compare complete fingerprints. A plant override requires a known source plant."""
    if recorded is None:
        raise PlantChangeError("Checkpoint records no plant fingerprint. Start fresh or use the original revision.")
    if (
        not isinstance(recorded, dict)
        or ":serialized:" in recorded
        or recorded.get("schema") != PLANT_SCHEMA
        or not isinstance(recorded.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", recorded["sha256"])
        or not isinstance(recorded.get("components"), dict)
        or recorded["components"].keys() != current["components"].keys()
        or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{16}", v) for v in recorded["components"].values())
    ):
        raise PlantChangeError(f"Checkpoint requires a complete {PLANT_SCHEMA} plant fingerprint.")
    old, new = recorded["components"], current["components"]
    if recorded["sha256"] == current["sha256"]:
        if old != new:
            raise PlantChangeError("Checkpoint plant digest and component fingerprints disagree.")
        return []
    return sorted(name for name in old if old[name] != new[name]) or ["sha256"]


def check_plant(recorded: object, current: dict, *, allow: bool) -> None:
    """Refuse a checkpoint trained on another plant unless the caller accepts the change."""
    changed = plant_changes(recorded, current)
    if not changed:
        return
    names = ", ".join(changed[:_SHOWN]) + (f" and {len(changed) - _SHOWN} more" if len(changed) > _SHOWN else "")
    message = f"Checkpoint was trained on a different plant: {names} changed"
    if not allow:
        raise PlantChangeError(
            f"{message}. Train on the current plant, or use --allow-plant-change "
            "(notebook: allow_plant_change) to accept the change."
        )
    warnings.warn(f"{message}. Continuing because the plant change is allowed.", stacklevel=2)
