"""Optional Stable-Baselines3 import shim.

SB3 is an optional dependency (the ``train`` extra), so every callback module
subclasses whatever this resolves ``BaseCallback`` to.  Without SB3 installed
the names fall back to ``object`` and ``_SB3_AVAILABLE`` is ``False``, which
lets the curriculum manager itself be imported and tested on a bare install.
"""

from __future__ import annotations

from ..training_dependencies import sb3_missing, training_install_hint

try:
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.vec_env import VecEnv

    _SB3_AVAILABLE = True
except ImportError as exc:
    if not sb3_missing(exc):
        raise
    BaseCallback = object  # type: ignore[misc,assignment]
    EvalCallback = object  # type: ignore[misc,assignment]
    VecEnv = object  # type: ignore[misc,assignment]
    _SB3_AVAILABLE = False


def require_sb3(component: str) -> None:
    """Give callback users the same installation instructions as the CLI."""
    if not _SB3_AVAILABLE:
        raise ImportError(f"stable-baselines3 is required for {component}. {training_install_hint()}")


__all__ = ["_SB3_AVAILABLE", "BaseCallback", "EvalCallback", "VecEnv", "require_sb3"]
