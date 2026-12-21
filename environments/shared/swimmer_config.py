"""Shared swimming settings, usable before Colab fetches the example assets."""

import tomllib
from pathlib import Path

from environments.shared.hold_timing import HOLD_CONTROL_HZ
from environments.shared.paths import REPOSITORY_ROOT

_CONFIG = REPOSITORY_ROOT / "configs" / "swimmer_training.toml"
FIN = "nanaimoteuthis_haggarti"
SPECIES = (FIN, "keuppia_levante")
BEHAVIORS = ("hold", "locomote", "follow_direction", "recover")
ROLLOUT_STEPS = round(51.2 * HOLD_CONTROL_HZ)
NON_HOLD_TIMESTEPS = ROLLOUT_STEPS
CHECKPOINT_EVERY = 16_384
EVAL_SEEDS = (9001, 8006)
EVAL_WORKERS = 2
RECORD_FORCES = True


def hold_timesteps(species: str) -> int:
    """Read the full Hold budget, rejecting missing or invalid settings before training."""
    with _CONFIG.open("rb") as source:
        config = tomllib.load(source)
    try:
        budget = config[species]["hold"]["timesteps"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing {species}.hold.timesteps in {_CONFIG}") from exc
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"Expected a positive integer for {species}.hold.timesteps in {_CONFIG}")
    return budget


def timestep_budget(species: str, behavior: str, requested: int | None) -> int:
    """An explicit zero screens a checkpoint. Only a blank budget uses the default."""
    if requested is not None:
        return requested
    return hold_timesteps(species) if behavior == "hold" else NON_HOLD_TIMESTEPS


def validate_run(
    *, timesteps: int, has_checkpoint: bool, checkpoint_every: int, seed: int, eval_seeds: list[int], workers: int
) -> None:
    """Validate training, continuation and evaluation inputs before creating the run."""
    if type(timesteps) is not int or timesteps < 0 or (timesteps == 0 and not has_checkpoint):
        raise ValueError(
            "Use positive TOTAL_TIMESTEPS (--timesteps) or supply CHECKPOINT_PATH (--checkpoint) with zero."
        )
    if type(checkpoint_every) is not int or checkpoint_every < 0:
        raise ValueError("Set CHECKPOINT_EVERY (--checkpoint-every) to zero or a positive number of timesteps.")
    if type(workers) is not int or workers < 1:
        raise ValueError("Set EVAL_WORKERS (--workers) to a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Set SEED (--seed) to a nonnegative integer.")
    if not eval_seeds or min(eval_seeds) < 0 or len(set(eval_seeds)) != len(eval_seeds):
        raise ValueError("Use distinct, nonnegative EVAL_SEEDS (--eval-seeds).")
    if timesteps and seed in eval_seeds:
        raise ValueError("Keep the training SEED (--seed) separate from EVAL_SEEDS (--eval-seeds).")


def checkpoint_file(path: Path) -> Path:
    """Accept a checkpoint path or an archive stem relative to the caller's checkout."""
    if path.is_file():
        return path
    archive = Path(f"{path}.zip")
    if not archive.is_file():
        raise ValueError(f"CHECKPOINT_PATH (--checkpoint) does not name a file: {path}")
    return archive
