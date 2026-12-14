"""Training defaults shared by the swimming CLI and SB3 notebook."""

import tomllib

from environments.shared.paths import REPOSITORY_ROOT

_CONFIG = REPOSITORY_ROOT / "configs" / "swimmer_training.toml"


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
