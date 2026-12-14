"""Fingerprint the compiled plant that a marine checkpoint was trained on. See SWIMMING.md.

Every checkpoint, ``settings.json`` and ``screen.json`` records the fingerprint.
Continuing, warm-starting or screening a checkpoint refuses a different plant
unless the caller allows the change.
"""

import hashlib
import io
import json
import subprocess
import warnings
import zipfile
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

# Private on purpose, like the digest snapshot harness: the plant contract's canonical
# encoding rounds every float to 12 significant digits before hashing, so last-ulp
# compiler roundoff on another platform (Colab or a local machine) does not change a digest.
from environments.shared.plant_contract.digests import _semantic_digest
from environments.shared.plant_contract.physics_layer import compiled_physics_payload

PLANT_SCHEMA = "marine.plant/v1"
_ROOT = Path(__file__).resolve().parents[2]
_PHYSICS = _ROOT / "examples" / "nanaimoteuthis_haggarti" / "physics.py"
_SHOWN = 8
# Rounding alone cannot absorb a residue such as 6.9e-17 where another platform
# computes 0. Entries this small next to their array's largest count as zero.
_RESIDUE = 1e-12


class PlantChangeError(ValueError):
    """A checkpoint was trained on a different plant and the change was not allowed."""


def _portable(value):
    if not isinstance(value, np.ndarray) or value.dtype.kind != "f" or not value.size:
        return value
    scale = np.abs(value[np.isfinite(value)]).max(initial=0.0)
    return np.where(np.abs(value) <= _RESIDUE * scale, 0.0, value)


def _components(model: mujoco.MjModel) -> dict:
    """The operating arrays, by name: options, inertias, fluid, actuators, joints, tendons and sites."""
    payload = compiled_physics_payload(model)
    # Sites carry Keuppia's jet lines of action and tendon guides, and the IMU.
    payload["sites"] = {name: np.asarray(getattr(model, name)) for name in ("site_bodyid", "site_pos", "site_quat")}
    components = {}
    for group, fields in payload.items():
        if isinstance(fields, dict):
            components.update({f"{group}.{name}": _portable(value) for name, value in fields.items()})
        else:
            components[group] = fields
    return components


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def plant_fingerprint(model: mujoco.MjModel) -> dict:
    """Digest each compiled operating array. Only the digests are compared.

    The physics.py hash and the git commit are provenance only. A comment edit or
    a new commit leaves the plant, and so the comparison, unchanged.
    """
    full = {name: _semantic_digest(PLANT_SCHEMA, value) for name, value in sorted(_components(model).items())}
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
        return json.dumps(plant_fingerprint(env.model))


def current_plant(species: str) -> dict:
    """The fingerprint of the plant this checkout builds for the species."""
    plant: dict = json.loads(_current_plant(species))
    return plant


def recorded_plant(archive: bytes) -> dict | None:
    """Read a checkpoint's fingerprint from SB3's JSON without loading the policy."""
    with zipfile.ZipFile(io.BytesIO(archive)) as contents:
        data = json.loads(contents.read("data"))
    # SB3 saves the model's marine_plant attribute there, like marine_species.
    return data.get("marine_plant") if isinstance(data, dict) else None


def plant_sha256(recorded: object) -> str | None:
    return recorded.get("sha256") if isinstance(recorded, dict) else None


def plant_changes(recorded: object, current: dict) -> list[str]:
    """Name the components that differ. An unreadable or older-schema record differs as a whole."""
    if (
        not isinstance(recorded, dict)
        or recorded.get("schema") != current["schema"]
        or not isinstance(recorded.get("components"), dict)
    ):
        return ["schema"]
    if recorded.get("sha256") == current["sha256"]:
        return []
    old, new = recorded["components"], current["components"]
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name)) or ["sha256"]


def check_plant(recorded: object, current: dict, *, allow: bool, artifact: str = "Checkpoint") -> None:
    """Refuse a checkpoint trained on another plant unless *allow*. Warn if it predates fingerprints."""
    if recorded is None:
        warnings.warn(
            f"{artifact} records no plant fingerprint. It predates them, so its physics cannot be checked.",
            stacklevel=2,
        )
        return
    changed = plant_changes(recorded, current)
    if not changed:
        return
    names = ", ".join(changed[:_SHOWN]) + (f" and {len(changed) - _SHOWN} more" if len(changed) > _SHOWN else "")
    message = f"{artifact} was trained on a different plant: {names} changed"
    if not allow:
        raise PlantChangeError(
            f"{message}. Train on the current plant, or use --allow-plant-change "
            "(notebook: allow_plant_change) to accept the change."
        )
    warnings.warn(f"{message}. Continuing because the plant change is allowed.", stacklevel=2)
