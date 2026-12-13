"""Training dependency diagnostics that can run without importing the backend."""

from .paths import REPOSITORY_ROOT


def sb3_missing(error: ImportError) -> bool:
    """Only an absent top-level package can use the base-install fallback."""
    return isinstance(error, ModuleNotFoundError) and error.name == "stable_baselines3"


def training_install_hint() -> str:
    """Use the checkout's constraints when available. A wheel does not ship them."""
    if (REPOSITORY_ROOT / "pyproject.toml").is_file() and (REPOSITORY_ROOT / "constraints.txt").is_file():
        return 'From the repository root, run python -m pip install -c constraints.txt -e ".[train]"'
    return "Reinstall mesozoic-labs with its [train] extra from the same distribution source."
