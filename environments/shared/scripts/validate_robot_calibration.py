r"""Fit a robot profile and check its errors against independent validation traces.

    python -m environments.shared.scripts.validate_robot_calibration \
        --species triceratops_horridus --embodiment robot \
        --bench path/to/bench.json --out-dir scratch/calibration

Use the raw bench JSON for training and replay. The output records the
fitted parameters and validation results for inspection only.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from environments.shared.species_names import add_model_arguments, parsed_model_id

REPORT_FILENAME = "robot_calibration_report.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--bench", type=Path, required=True, help="Raw measured bench JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory outside any training run")
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    if model_id.embodiment != "robot":
        parser.error("Calibration requires a robot embodiment")

    from environments.shared.file_io import atomic_write_json
    from environments.shared.plant_contract import load_plant_versions
    from environments.shared.result_bundle import refuse_output_inside_run
    from environments.shared.robot_calibration import load_bench

    try:
        refuse_output_inside_run(args.out_dir, [args.bench])
        destination = args.out_dir / REPORT_FILENAME
        if args.bench.resolve() == destination.resolve():
            raise ValueError("Choose an output directory that preserves the input bench file")
        revision = load_plant_versions()[1][model_id].physics_revision
        profile = load_bench(args.bench, model_id, revision)
        atomic_write_json(destination, profile, allow_nan=False)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Validated profile {profile['profile_id']} for {model_id} physics revision {revision}")
    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
