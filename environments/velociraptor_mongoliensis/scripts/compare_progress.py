"""A short paired PPO experiment for the anatomical Velociraptor, separate from certification.

Run once per training seed with a fresh output directory. Both variants load the same
Hold checkpoint and VecNormalize statistics and see the same command schedule seed.
The small budgets exercise the start of the speed ramp. The final policies are also
scored at the end of the ramp, using the baseline reward for both.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from environments.shared.command_tracking_panel import roll_command_panel
from environments.shared.config import build_env, load_all_stages
from environments.shared.curriculum.command_tracking_gate import (
    WalkThresholds,
    evaluate_command_tracking_gate,
    thresholds_from_curriculum,
)
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.species_registry import get_species_config
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.task_fingerprint import stage_task_fingerprint, validate_model_task
from environments.shared.train_base import train

MODEL = ModelId("velociraptor_mongoliensis", "anatomical")
EVAL_SEED = 18042
VARIANTS = {"baseline": 0.0, "progress": 0.10}


def _score(checkpoint: Path, config: dict[str, Any], *, fraction: float) -> list[dict[str, Any]]:
    identity = current_plant_identity(MODEL)
    policy, stats, _ = load_sb3_checkpoint(
        str(checkpoint), None, lambda: build_env(MODEL, "locomote"), plant_identity=identity
    )
    try:
        # Verify the training task before scoring both arms on the unmodified reward.
        training_task = stage_task_fingerprint(
            MODEL,
            "locomote",
            env_kwargs={**config["env_kwargs"], "tracking_progress_fraction": fraction},
            plant_identity=identity,
        )
        validate_model_task(policy, training_task, mode="resume_same_stage")
        thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
        assert isinstance(thresholds, WalkThresholds)
        thresholds = replace(thresholds, min_cruise_episodes=4, min_stand_episodes=2)
        rows = []
        command = config["env_kwargs"]["command_config"]
        for band, scale in (("start", command.cruise_ramp_start_fraction), ("end", 1.0)):
            stage = {**config, "env_kwargs": {**config["env_kwargs"], "command_config": command.ramped(scale)}}
            panel = roll_command_panel(
                MODEL,
                stage,
                predict=lambda obs: policy.predict(stats.normalize_obs(obs), deterministic=True)[0],
                seed_start=EVAL_SEED,
                thresholds=thresholds,
            )
            result = evaluate_command_tracking_gate(
                panel.episodes, thresholds, command_config=stage["env_kwargs"]["command_config"]
            )
            for ep, failures in zip(panel.episodes, result.episode_reasons, strict=True):
                rows.append({"band": band, "failures": list(failures), **ep.as_dict()})
        return rows
    finally:
        stats.close()


def run(output: Path, seed: int, *, hold_steps: int = 4096, walk_steps: int = 16384) -> None:
    """Compare final checkpoints under a common scoring rule. Never overwrite an earlier experiment."""
    import torch

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    species = get_species_config(MODEL)
    configs = load_all_stages(MODEL)
    manifest = load_stage_manifest(MODEL)
    hold = manifest.by_id("hold").reference
    walk = manifest.by_id("locomote").reference
    options: dict[str, Any] = dict(
        n_envs=1,
        seed=seed,
        algorithm="ppo",
        use_tensorboard=False,
        verbose=0,
        eval_freq=walk_steps + hold_steps + 1,
        save_freq=walk_steps + hold_steps + 1,
        post_eval_episodes=0,
        report_metrics=False,
        save_on_interrupt=False,
    )
    train(species, configs, hold, total_timesteps=hold_steps, output_dir=str(output / "hold"), **options)
    (parent,) = (output / "hold" / "models").glob("*_final.zip")
    for label, fraction in VARIANTS.items():
        directory = output / label
        trial = load_all_stages(MODEL)
        # Only the final checkpoint exists. Limit the automatic handoff comparison to one draw per family.
        trial[walk]["curriculum_kwargs"].update(min_cruise_episodes=1, min_stand_episodes=1)
        if fraction:
            trial[walk]["env_kwargs"]["tracking_progress_fraction"] = fraction
        train(
            species,
            trial,
            walk,
            total_timesteps=walk_steps,
            output_dir=str(directory),
            load_path=str(parent.with_suffix("")),
            task_load_mode="initialize_next_stage",
            **options,
        )
        (final,) = (directory / "models").glob("*_final.zip")
        rows = _score(final, configs[walk], fraction=fraction)
        result = dict(seed=seed, variant=label, fraction=fraction, episodes=rows)
        (directory / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.output, args.seed)


if __name__ == "__main__":
    main()
