"""Train a short registered robot PPO stage and run the full walk panel.

Use a trusted hold_pilot output directory with --hold. This local experiment
tests the trainer's stage transfer and scoring. It does not issue a notebook
certificate or publish a run. Use --zero to verify that zero action still fails locomote.
"""

import argparse
import json
from pathlib import Path

import torch

from environments.shared import train_base
from environments.shared.command_tracking_panel import roll_command_panel
from environments.shared.config import load_all_stages
from environments.shared.curriculum.command_tracking_gate import (
    evaluate_command_tracking_gate,
    thresholds_from_curriculum,
)
from environments.shared.model_id import ModelId
from environments.shared.reporting.command_tracking_report import (
    build_command_tracking_report,
    write_command_tracking_report,
)
from environments.shared.reporting.gates import evaluate_stage_gate
from environments.shared.species_registry import get_species_config
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--panel-seed", type=int, default=3042)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hold", type=Path)
    source.add_argument("--zero", action="store_true")
    source.add_argument("--guide", action="store_true", help="Score the fixed drive without PPO")
    args = parser.parse_args()
    torch.set_num_threads(1)
    robot = ModelId("triceratops_horridus", "robot")
    stages = load_all_stages(robot)
    out = args.out.resolve()
    out.mkdir(parents=True)
    if args.guide:
        cfg = stages[2]
        bias = TriceratopsHorridusRobotEnv.initial_action_bias(cfg["env_kwargs"])
        if bias is None:
            raise ValueError("This recipe has no reference drive")
        panel = roll_command_panel(robot, cfg, predict=lambda obs: bias.copy(), seed_start=args.panel_seed)
        result = evaluate_command_tracking_gate(
            panel.episodes,
            thresholds_from_curriculum(cfg["curriculum_kwargs"]),
            command_config=cfg["env_kwargs"]["command_config"],
        )
        # A constant controller has no checkpoint and cannot supply a certified parent.
        data = dict(
            drive_action=bias.tolist(),
            plan=panel.plan.as_dict(),
            result=result.as_dict(),
            episodes=[
                dict(
                    seed=e.seed,
                    target=e.desired_speed,
                    speed=e.mean_speed_along_heading_mps if e.desired_speed else None,
                    tracking=e.tracking_fraction_after_settle,
                    flight=dict(e.gait_metrics)["flight_fraction"],
                )
                for e in panel.episodes
            ],
        )
        (out / "guide.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print("Guide diagnostic passed =", result.passed, result.failures)
        return int(not result.passed)
    final = out / "models" / "stage2_final"
    if args.hold:
        parent = args.hold.resolve() / "models" / "stage1_final"
        train_base.train(
            get_species_config(robot),
            stages,
            2,
            args.steps,
            n_envs=4,
            seed=args.seed,
            output_dir=str(out),
            load_path=f"{parent}.zip",
            vecnorm_path=f"{parent}_vecnorm.pkl",
            task_load_mode="initialize_next_stage",
            verbose=0,
            use_tensorboard=False,
            report_metrics=False,
            save_on_interrupt=False,
        )
    report = build_command_tracking_report(
        robot,
        2,
        stage_config=stages[2],
        model_path=f"{final}.zip" if args.hold else None,
        vecnorm_path=f"{final}_vecnorm.pkl" if args.hold else None,
        zero_action=args.zero,
        seed_start=args.panel_seed,
    )
    write_command_tracking_report(out, report)
    if args.zero or args.panel_seed != 3042:
        print("Diagnostic panel passed =", report["passed"], report["failures"])
        return int(not report["passed"])
    passed, failures = evaluate_stage_gate(
        stages[2]["curriculum_kwargs"], {}, stage=2, stage_dir=out, command_tracking_report=report
    )
    print("Walk gate passed =", passed, failures, flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
