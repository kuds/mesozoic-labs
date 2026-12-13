r"""Check the robot's reporting profile against its compiled model without training.

    python -m environments.shared.scripts.validate_robot_hardware \
        --species triceratops_horridus --embodiment robot

Use --profile to check a proposed file before installing it. The command
prints JSON, never writes to a training run and makes no hardware safety claim.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from environments.shared.model_id import ModelId
from environments.shared.robot_hardware import load_hardware, profile_path, validate_hardware
from environments.shared.species_names import add_model_arguments, parsed_model_id


def preflight(model_id: ModelId, path: Path) -> dict[str, Any]:
    """List configured coverage, keeping incomplete engineering evidence visible."""
    from environments.shared.gait.morphology import Morphology
    from environments.shared.plant_contract import load_plant_versions
    from environments.shared.species_registry import env_class

    revision = load_plant_versions()[1][model_id].physics_revision
    profile = load_hardware(path, model_id, revision)
    with env_class(model_id)() as env:
        morphology = Morphology.from_env(env, model_id)
        validate_hardware(profile, env.model, morphology.labels)
        actuators = env.model.nu
    mechanisms = profile.mechanisms
    parts = [load.part for load in mechanisms.paths]
    limits = [limit.part for limit in mechanisms.allowables if limit.verified]
    return {
        **model_id.record(),
        "physics_revision": revision,
        "hardware_revision": profile.hardware_revision,
        "hardware_digest": profile.digest,
        "actuators": actuators,
        "mapped_drives": sorted(profile.drives),
        "excluded_actuators": profile.excluded_actuators,
        "unmodeled_servo_saturation": profile.unmodeled_servo_saturation,
        "missing_continuous_reference": sorted(
            k for k, drive in profile.drives.items() if drive.continuous_output_nm is None
        ),
        "missing_copper_reference": sorted(k for k, drive in profile.drives.items() if drive.reference is None),
        "missing_peak_envelope": sorted(k for k, drive in profile.drives.items() if not drive.joint_peak_envelope),
        "limbs": dict(profile.limbs),
        "spring_groups": dict(profile.spring_groups),
        "power_path": profile.power_path,
        "part_load_paths": sorted(parts),
        "excluded_parts": profile.excluded_parts,
        "missing_part_allowables": sorted(set(parts) - set(limits)),
        "bench_calibration": "not_checked",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--profile", type=Path, help="Check this file instead of the installed hardware.toml")
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    if model_id.embodiment != "robot":
        parser.error("Hardware validation requires a robot embodiment")
    try:
        report = preflight(model_id, args.profile or profile_path(model_id))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
