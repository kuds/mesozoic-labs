"""Train a short Triceratops robot hold pilot and score its final PPO checkpoint.

Run from the repository root with
`python -m environments.triceratops_horridus.scripts.hold_pilot --out DIR --seed 42`.
Use a fresh directory for each seed. The panel has the stage's full six headings
and 40 seeds. This pilot skips the notebook's checkpoint competition and publication.
"""

import argparse
import logging
from pathlib import Path

import torch

from environments.shared import train_base
from environments.shared.config import load_all_stages
from environments.shared.model_id import ModelId
from environments.shared.reporting.gates import evaluate_stage_gate
from environments.shared.reporting.stance_report import build_stance_heading_report, write_stance_heading_report
from environments.shared.species_registry import get_species_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8192)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    robot = ModelId("triceratops_horridus", "robot")
    stages = load_all_stages(robot)
    out = args.out.resolve()
    out.mkdir(parents=True)
    train_base.train(
        get_species_config(robot),
        stages,
        1,
        args.steps,
        seed=args.seed,
        n_envs=4,
        output_dir=str(out),
        verbose=0,
        use_tensorboard=False,
        report_metrics=False,
        save_on_interrupt=False,
    )
    final = out / "models" / "stage1_final"
    report = build_stance_heading_report(
        robot,
        1,
        stage_config=stages[1],
        model_path=f"{final}.zip",
        vecnorm_path=f"{final}_vecnorm.pkl",
    )
    write_stance_heading_report(out, report)
    passed, failures = evaluate_stage_gate(
        stages[1]["curriculum_kwargs"], {}, stage=1, stage_dir=out, stance_report=report
    )
    print(f"Seed {args.seed} hold gate passed = {passed}", failures)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
