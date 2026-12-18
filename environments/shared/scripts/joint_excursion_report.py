#!/usr/bin/env python3
"""Report the joint envelope a trained policy actually uses.

Use the applied control after filtering, scaling and delay. Direct position
targets are angles in degrees. Motor commands are normalized to their control
range, with delivered torque reported separately in N·m. Achieved ranges are
hinge angles in degrees. Command deltas compare adjacent steps in each episode.

Usage::

    python environments/shared/scripts/joint_excursion_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical 1 /path/to/run/stage1/models/robust_best_model.zip

    # The VecNormalize sidecar is found automatically under either naming
    # convention (curated ``<stem>_vecnorm.pkl`` or SB3's periodic
    # ``<prefix>_vecnormalize_<steps>_steps.pkl``); pass --vecnorm to
    # override.  A checkpoint with no sidecar is fatal unless
    # --allow-unnormalized is given.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.plant_contract import PlantCompatibilityError, current_plant_identity
from environments.shared.policy_loading import UNNORMALIZED_BANNER, PolicyLoadError, load_sb3_checkpoint
from environments.shared.reporting.diagnostic_identity import diagnostic_identity
from environments.shared.reporting.joint_excursions import joint_excursions
from environments.shared.species_names import add_model_arguments, parsed_model_id
from environments.shared.stage_manifest import StageManifestError, resolve_stage_key


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("stage", help="stage name or legacy number (1 hold, 2 locomote)")
    parser.add_argument("model", help="path to the SB3 .zip policy")
    parser.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (default: alongside the model)")
    parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="proceed without a VecNormalize sidecar (the report then scores a different policy)",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=PUBLICATION_SEED_START)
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
        print(f"Reset seeds {args.seed}..{args.seed + args.episodes - 1}")
        with build_env(model_id, stage) as env:
            ctrl_log: list[np.ndarray] = []
            qpos_log: list[np.ndarray] = []
            force_log: list[np.ndarray] = []
            lengths: list[int] = []

            for i in range(args.episodes):
                start = len(ctrl_log)
                obs, _ = env.reset(seed=args.seed + i)
                while True:
                    obs_input = normalizer.normalize_obs(obs) if normalizer is not None else obs
                    action, _ = model.predict(obs_input, deterministic=True)
                    obs, _, terminated, truncated, _ = env.step(action)
                    ctrl_log.append(env.data.ctrl.copy())
                    qpos_log.append(env.data.qpos.copy())
                    force_log.append(env.data.actuator_force.copy())
                    if terminated or truncated:
                        lengths.append(len(ctrl_log) - start)
                        break

            rows = joint_excursions(
                env.model, np.asarray(ctrl_log), np.asarray(qpos_log), np.asarray(force_log), lengths
            )
            steps = len(ctrl_log)
            print(f"\n{model_id} stage {stage}: {steps} steps over {args.episodes} episodes")
            if normalizer is None:
                print(f"  {UNNORMALIZED_BANNER}")
            print(f"  RMS command change over {steps - len(lengths)} within-episode pairs.")
            print("  Motor norm uses ±1 at the control limits. Torque samples use each step's last substep.")
            width = max(len(row.actuator) for row in rows)
            print(
                f"  {'actuator':<{width}}  {'command':>10}  {'p95-p5':>10}  {'full':>10}  {'ctrl span':>10}"
                f"  {'used':>7}  {'RMS Δ/step':>11}  {'hinge deg':>10}  {'RMS N·m':>10}"
            )
            for row in rows:
                print(
                    f"  {row.actuator:<{width}}  {row.command_unit:>10}  {row.command_p95_p5:10.5g}"
                    f"  {row.command_range:10.5g}  {row.control_span:10.5g}  {row.fraction_used:7.1%}"
                    f"  {row.delta_rms:11.5g}  {row.achieved_deg:10.5g}  {row.torque_rms_nm:10.5g}"
                )
    finally:
        if normalizer is not None:
            normalizer.close()


if __name__ == "__main__":
    main(sys.argv[1:])
