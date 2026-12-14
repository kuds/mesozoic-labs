"""Score one local, trusted Locomote final pair on the same fresh starts and stock reward.

Print per-episode CSV for the investigation. No stage records are written.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from environments.shared.command_tracking_panel import roll_command_panel
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    evaluate_command_tracking_gate,
    reason_key,
    thresholds_from_curriculum,
)
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.task_fingerprint import stage_task_fingerprint, validate_model_task
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

MODEL = ModelId("tyrannosaurus_rex", "anatomical")


def score(path, seed_start, ramp_start=False):
    stage = load_stage_config(MODEL, "locomote")
    identity = current_plant_identity(MODEL)
    kwargs = stage["env_kwargs"]
    saved = json.loads((path / "task_fingerprint.json").read_text())
    fraction = saved["env"].get("tracking_progress_fraction", 0.0)
    training_task = stage_task_fingerprint(
        MODEL, "locomote", env_kwargs={**kwargs, "tracking_progress_fraction": fraction}, plant_identity=identity
    )
    model, stats, _ = load_sb3_checkpoint(
        str(path / "models/stage2_final.zip"),
        str(path / "models/stage2_final_vecnorm.pkl"),
        lambda: TyrannosaurusRexAnatomicalEnv(**kwargs),
        plant_identity=identity,
    )
    try:
        validate_model_task(model, training_task, mode="resume_same_stage")
        if stats.training or stats.norm_reward or saved["task_sha256"] != training_task["task_sha256"]:
            raise ValueError("Expected a frozen sidecar and the recorded Locomote task")

        def predict(obs):
            return model.predict(stats.normalize_obs(obs), deterministic=True)[0]

        # As in the Velociraptor paired experiment, change only the speed band after task validation.
        if ramp_start:
            command = kwargs["command_config"]
            stage = {
                **stage,
                "env_kwargs": {**kwargs, "command_config": command.ramped(command.cruise_ramp_start_fraction)},
            }
        panel = roll_command_panel(MODEL, stage, predict=predict, seed_start=seed_start, plant_identity=identity)
    finally:
        stats.close()
    result = evaluate_command_tracking_gate(
        panel.episodes,
        thresholds_from_curriculum(stage["curriculum_kwargs"]),
        command_config=stage["env_kwargs"]["command_config"],
    )
    for episode, failures in zip(panel.episodes, result.episode_reasons, strict=True):
        gait = dict(episode.gait_metrics)
        yield dict(
            run=path.name,
            fraction=fraction,
            seed=episode.seed,
            family=episode.family,
            request=episode.desired_speed,
            offset_rad=episode.initial_heading_error_rad,
            steps=episode.length,
            fell=episode.fall,
            end=episode.termination_reason,
            reward=episode.reward,
            acquired=episode.first_event_settled,
            tracking=episode.tracking_fraction_after_settle,
            ratio=episode.speed_ratio,
            stand_hold=episode.stand_hold_fraction,
            displacement_m=gait["window_displacement_m"],
            support=gait["all_limb_support_fraction"],
            touchdown_hz=gait["touchdown_rate"],
            flight=gait["flight_fraction"],
            slip_mps=gait["stance_slip_speed_mps"],
            failures="|".join(map(reason_key, failures)),
            panel_pass=result.passed,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", type=Path)
    parser.add_argument("--seed-start", type=int, default=73001)
    parser.add_argument("--ramp-start", action="store_true", help="Use the ramp's initial range on the same starts.")
    args = parser.parse_args()
    writer = None
    for path in args.stages:
        for row in score(path, args.seed_start, args.ramp_start):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {k: (round(v, 7) if math.isfinite(v) else "") if isinstance(v, float) else v for k, v in row.items()}
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
