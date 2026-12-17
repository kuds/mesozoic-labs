"""Inspect the actual training recipes without constructing a trainer or loading a policy."""

from __future__ import annotations

import json
import zipfile
from copy import deepcopy
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from notebook_support.sb3.session import Stage, TrainingSession


def _checkpoint_parameters(path: Path) -> dict[str, Any]:
    """Read only plain numbers from SB3's JSON. Serialized schedules stay opaque."""
    if not path.is_file():
        path = Path(f"{path}.zip")
    if not path.is_file():
        return {}
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    fields = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef")
    return {key: data[key] for key in fields if type(data.get(key)) in (int, float)}


def _policy_recipe(session: TrainingSession) -> dict:
    # A sparse Colab checkout gains these sources during preflight.
    from examples.nanaimoteuthis_haggarti.hold import DECISION_S
    from examples.shared.train_marine import PPO_KWARGS, Task

    config = session._settings()
    task = Task(config.species, config.behavior)
    if checkpoint := config.checkpoint_path.strip():
        source = "PPO checkpoint (recorded numeric settings only)"
        params = _checkpoint_parameters(session.repo_root / checkpoint)
    else:
        source = "New PPO policy"
        params = dict(PPO_KWARGS)
        # SB3 is optional in a checkout used only for inspecting configurations.
        try:
            from stable_baselines3 import PPO
        except ImportError:
            pass
        else:
            defaults = signature(PPO).parameters
            for key in ("learning_rate", "n_epochs", "gae_lambda", "clip_range", "ent_coef"):
                params.setdefault(key, defaults[key].default)
    seeds = [int(seed) for seed in config.eval_seeds.split()]
    return {
        "source": source,
        "hyperparameters": params,
        "n_envs": 1,
        "environment": {
            "controls": task.actions,
            "decision_s": DECISION_S,
            "timestep_s": signature(task.factory).parameters["timestep_s"].default,
        },
        "evaluation": {
            "seeds": seeds,
            "workers": min(config.eval_workers, len(seeds)),
            "timesteps_ms": (4, 1),
            "record_forces": config.record_forces,
            "checkpoint_interval_steps": config.checkpoint_interval,
        },
    }


def evaluation_interval(recipe: dict, algorithm: str, n_envs: int, timesteps: int, frequency: int) -> int:
    """Evaluate short stages once, accounting for PPO collecting a full rollout even for one step."""
    if algorithm.lower() == "ppo":
        timesteps = max(timesteps, recipe["ppo_kwargs"]["n_steps"] * n_envs)
    return min(frequency, timesteps)


def _vector_interval(frequency: int, n_envs: int) -> int:
    """Convert an SB3 step request to the full vector steps the callback can count."""
    return max(1, frequency // n_envs) * n_envs


def recorded_checkpoint_interval(run: object) -> int:
    """Use the interrupted session's cadence, independent of the next session's choices."""
    record = run if isinstance(run, dict) else {}
    sessions = record.get("resume_sessions")
    latest = sessions[-1] if isinstance(sessions, list) and sessions and isinstance(sessions[-1], dict) else {}
    # Earlier notebook sessions recorded n_envs at the top level and always saved every 100,000 steps.
    frequency = latest.get("save_freq", record.get("save_freq", 100_000))
    n_envs = latest.get("n_envs", record.get("n_envs", 1))
    if type(frequency) is not int or frequency < 1 or type(n_envs) is not int or n_envs < 1:
        raise ValueError("Invalid checkpoint frequency or environment count in stage_config.json.")
    return _vector_interval(frequency, n_envs)


def _curriculum_recipe(session: TrainingSession, stage: Stage) -> dict:
    from environments.shared.config import env_kwargs_record
    from environments.shared.constants import DEFAULT_EVAL_FREQ
    from environments.shared.train_base import _eval_episodes_for_stage, eval_env_seed, in_training_evaluation_seed

    config = session._settings()
    driver = session._curriculum
    assert driver is not None
    node = next(node for node in driver.chain if node.id == stage.id)
    recipe = driver.stage_configs[node.reference]
    # The callback counts vector steps. A stage shorter than one evaluation
    # interval still evaluates once, except when continuing a saved stage.
    n_envs = config.n_envs
    if n_envs < 1:
        raise ValueError("N_ENVS must be positive.")
    interval = (
        DEFAULT_EVAL_FREQ
        if session.action == "resume"
        else evaluation_interval(recipe, config.algorithm, n_envs, stage.budget, DEFAULT_EVAL_FREQ)
    )
    return {
        "source": "Configured stage recipe if trained here",
        "hyperparameters": deepcopy(recipe[f"{config.algorithm.lower()}_kwargs"]),
        "n_envs": n_envs,
        "environment": deepcopy(env_kwargs_record(recipe["env_kwargs"])),
        "evaluation": {
            "interval_steps": _vector_interval(interval, n_envs),
            "episodes": _eval_episodes_for_stage(recipe),
            "initial_seed": eval_env_seed(config.seed),
            "repeat_seed": in_training_evaluation_seed(recipe, config.seed),
            "publication_seed": driver.evaluation_seed,
            "checkpoint_interval_steps": _vector_interval(config.checkpoint_interval, n_envs),
        },
    }


def stage_settings(session: TrainingSession, stage: Stage) -> dict[str, Any]:
    """Return a detached snapshot of a current stage's training settings after preflight.

    The configured budget is conditional on training. Reused stages keep their
    original parameters. An in-place resume has to inspect the periodic pair
    before it knows how many more timesteps are needed.
    """
    config = session._settings()
    if session.action not in ("train", "preflight", "resume", "manual"):
        raise RuntimeError("This mode does not prepare a training recipe.")
    if not any(entry is stage for entry in session.plan) or session._phase in ("configured", "opened", "resolved"):
        raise RuntimeError("Run preflight for the current plan before inspecting the recipe.")
    staged = session._curriculum is not None
    recipe = _curriculum_recipe(session, stage) if staged else _policy_recipe(session)
    algorithm = config.algorithm.lower()
    steps = recipe["hyperparameters"].get("n_steps") if algorithm == "ppo" else None
    rollout = steps * recipe["n_envs"] if type(steps) is int and steps > 0 else None
    rounded = None
    if rollout and not (staged and session.action == "resume"):
        rounded = ((stage.budget + rollout - 1) // rollout) * rollout
    return {
        **recipe,
        "algorithm": algorithm,
        "seed": config.seed,
        "budget": stage.budget,
        "unit": stage.unit,
        "rollout_steps": rollout,
        "rounded_budget": rounded,
    }
