r"""Compare continuous robot load trials outside training. Every trial ends at its first fall or time limit.

Example for a 60 s fixed guide baseline plus two independent same-seed
sensitivity trials on the Triceratops robot::

    python -m environments.shared.scripts.robot_load_replay \
        --species triceratops_horridus --embodiment robot --stage locomote \
        --controller guide --duration-s 60 --stiffness-scale 0.8 \
        --backlash-deg 1 --out-dir scratch/robot-loads

For a saved policy, specify --controller checkpoint, --model and --vecnorm.
Use trusted checkpoint files. The output directory must be outside the run.
For electrical and thermal estimates, pass the measured bench data with --bench.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.species_names import add_model_arguments, parsed_model_id


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--stage", default="hold", help="Stage ID (default hold)")
    parser.add_argument("--controller", choices=("zero", "guide", "checkpoint"), required=True)
    parser.add_argument("--model", help="SB3 checkpoint .zip")
    parser.add_argument("--vecnorm", help="Matching frozen VecNormalize .pkl")
    parser.add_argument("--seed", type=int, default=PUBLICATION_SEED_START)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--stiffness-scale", type=float, help="Compare a multiplier on the selected spring stiffness")
    parser.add_argument("--spring-group", help="Hardware profile spring group to scale (default ankle)")
    parser.add_argument("--backlash-deg", type=float, help="Compare full reversal play in the scaled servo target")
    parser.add_argument("--payload-kg", type=float, help="Compare a load distributed like the payload body's mass")
    parser.add_argument("--delay-ms", type=float, help="Compare a fixed delay in whole physics steps")
    parser.add_argument("--bench", type=Path, help="Raw measured bench JSON for calibration")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)

    from environments.shared.file_io import atomic_write_json
    from environments.shared.reporting.robot_load_replay import REPLAY_FILENAME, build_robot_load_replay
    from environments.shared.result_bundle import refuse_output_inside_run

    try:
        refuse_output_inside_run(args.out_dir, [args.model, args.vecnorm, args.bench])
        if args.bench is not None and args.bench.resolve() == (args.out_dir / REPLAY_FILENAME).resolve():
            raise ValueError("Choose an output directory that preserves the input bench file")
        report = build_robot_load_replay(
            model_id,
            args.stage,
            controller=args.controller,
            seed=args.seed,
            duration_s=args.duration_s,
            model_path=args.model,
            vecnorm_path=args.vecnorm,
            stiffness_scale=args.stiffness_scale,
            spring_group=args.spring_group,
            backlash_deg=args.backlash_deg,
            payload_kg=args.payload_kg,
            delay_ms=args.delay_ms,
            bench_path=args.bench,
        )
        destination = atomic_write_json(args.out_dir / REPLAY_FILENAME, report, allow_nan=False)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if report["hardware_reason"]:
        print(f"{report['hardware_reason']}. Reporting simulated loads only.")
    for trial in report["trials"]:
        power = trial["power"]
        detail = f" ({power['power_reason']})" if power.get("power_reason") else ""
        print(
            f"{trial['scenario']} ran {trial['elapsed_s']:.3f} s ({trial['termination_reason']}), "
            f"power estimates {power['power_status']}{detail}"
        )
    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
