#!/usr/bin/env python3
"""Measure how much a trained policy depends on each slice of its observation.

Each land model's plant contract provides the heading-frame root velocity
and command slots. A raw-zero trial sets these measurements to zero before
normalization. With active VecNormalize statistics, a mean trial substitutes
the running mean by setting the corresponding normalized input to zero.
Every trial uses the baseline's reset seeds.

Usage::

    python environments/shared/scripts/observation_ablation_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical 1 \\
        --model /path/to/run/stage1/models/robust_best_model.zip

    # The VecNormalize sidecar is found automatically under either naming
    # convention (curated ``<stem>_vecnorm.pkl`` or SB3's periodic
    # ``<prefix>_vecnormalize_<steps>_steps.pkl``); pass --vecnorm to
    # override.  A checkpoint with no sidecar is fatal unless
    # --allow-unnormalized is given.
"""

import argparse
import sys
from pathlib import Path

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.plant_contract import PlantCompatibilityError, current_plant_identity
from environments.shared.policy_loading import UNNORMALIZED_BANNER, PolicyLoadError, load_sb3_checkpoint
from environments.shared.reporting.diagnostic_identity import diagnostic_identity
from environments.shared.reporting.observation_ablation import (
    build_conditions,
    has_observation_mean,
    observation_slices,
    rollout,
)
from environments.shared.species_names import add_model_arguments, parsed_model_id
from environments.shared.stage_manifest import StageManifestError, resolve_stage_key


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("stage", help="stage name or legacy number (1 hold, 2 locomote)")
    parser.add_argument("--model", required=True, help="SB3 .zip policy")
    parser.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (default: alongside the model)")
    parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="proceed without a VecNormalize sidecar (the report then scores a different policy)",
    )
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument(
        "--seed", type=int, default=PUBLICATION_SEED_START, help="first evaluation seed (publication protocol)"
    )
    parser.add_argument(
        "--slices",
        nargs="*",
        choices=("root_linvel", "command", "privileged"),
        default=["root_linvel"],
        help="named slices to ablate (privileged is an alias for root_linvel)",
    )
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)

    if args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        stage = resolve_stage_key(model_id, args.stage).id
    except StageManifestError as exc:
        parser.error(str(exc))

    try:
        model, normalizer, normalization_path = load_sb3_checkpoint(
            args.model,
            args.vecnorm,
            lambda: build_env(model_id, stage),
            plant_identity=current_plant_identity(model_id),
            allow_unnormalized=args.allow_unnormalized,
        )
    except (PolicyLoadError, PlantCompatibilityError) as exc:
        # The CLI boundary is where a loading failure becomes an exit status.
        raise SystemExit(str(exc)) from exc

    try:
        print(diagnostic_identity(model_id, stage, model, args.model, normalization_path))
        with build_env(model_id, stage) as env:
            print(f"\n{model_id} stage {stage}: {Path(args.model).name}")
            print(f"{args.episodes} episodes, seeds {args.seed}..{args.seed + args.episodes - 1}, deterministic")
            print(f"VecNormalize: {'loaded' if normalizer is not None else 'NONE — ' + UNNORMALIZED_BANNER}\n")

            table = observation_slices(env)
            centered = has_observation_mean(normalizer, env.observation_space.shape)
            if not centered:
                print("Observation statistics unavailable or inactive. Only raw-zero trials are available.")
            results = []
            for condition in build_conditions(table, args.slices, centered=centered):
                results.append(rollout(env, model, normalizer, condition, args.episodes, args.seed))
    finally:
        if normalizer is not None:
            normalizer.close()

    print("Delta is change in return relative to the baseline, scaled by its absolute value for percentages.")
    print("Length is in control steps. Full-hz is the fraction surviving the entire horizon.")
    baseline = results[0]["reward_mean"]
    width = max(len(result["name"]) for result in results)
    print(f"  {'condition':<{width}}  {'return':>18}  {'delta':>16}  {'ep len':>8}  {'full-hz':>8}")
    for result in results:
        delta = result["reward_mean"] - baseline
        relative = f"{100.0 * delta / abs(baseline):+5.1f}%" if baseline else "undefined"
        delta_text = "--" if result is results[0] else f"{delta:+9.2f} ({relative})"
        print(
            f"  {result['name']:<{width}}  {result['reward_mean']:>9.2f} +/- {result['reward_std']:<6.2f}"
            f"  {delta_text:>16}  {result['length_mean']:>8.1f}  {result['full_horizon_share']:>7.0%}"
        )

    print("\nTerminations:")
    for result in results:
        print(f"  {result['name']:<{width}}  {result['terminations']}")

    if centered:
        print("\nThe mean trials replace the selected inputs with their VecNormalize running means.")
    print("Raw-zero trials set the selected measurements to zero before any normalization.")
    print("Compare only trials using the same task, reset seeds, checkpoint and normalization.")


if __name__ == "__main__":
    main(sys.argv[1:])
