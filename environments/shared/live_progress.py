"""Forward occasional, read-only training snapshots to an interactive observer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from time import monotonic
from typing import Any

from .curriculum.sb3_compat import BaseCallback
from .policy_probe import GlobalRngGuard

ProgressObserver = Callable[[dict[str, Any]], None]


def progress_sink(callback: ProgressObserver) -> ProgressObserver:
    """Keep display failures and use of global random generators from changing a run."""
    failed = False

    def notify(row: dict[str, Any]) -> None:
        nonlocal failed
        if not failed:
            try:
                with GlobalRngGuard():
                    callback(row)
            except Exception:
                failed = True
                logging.getLogger(__name__).warning("Disabling the live training display after an error", exc_info=True)

    return notify


class LiveProgressCallback(BaseCallback):  # type: ignore[misc]
    """Report SB3's cumulative counter without polling files or touching the environment."""

    def __init__(self, on_progress: ProgressObserver):
        super().__init__()
        self.notify = progress_sink(on_progress)

    def _on_training_start(self) -> None:
        # SB3 has already added the checkpoint counter for a continuation.
        self.target = int(self.locals["total_timesteps"])
        self.initial = int(self.num_timesteps)
        self.started = monotonic()
        self.next_update = self.started + 10
        self._emit("training", self.initial, 0.0)

    def _on_step(self) -> bool:
        now = monotonic()
        if now >= self.next_update:
            self.next_update = now + 10
            self._emit("training", int(self.num_timesteps), now - self.started)
        return True

    def finish(self, steps: int, seconds: float, checkpoint: str, interrupted: bool) -> None:
        """Only report a saved model after the trainer has published the final pair."""
        if hasattr(self, "target"):
            state = "interrupted" if interrupted else "stopped" if steps < self.target else "complete"
            self._emit(state, steps, seconds, checkpoint)

    def _emit(self, state: str, steps: int, seconds: float, checkpoint: str | None = None) -> None:
        row: dict[str, Any] = {"state": state, "steps": steps, "target": self.target, "unit": "timesteps"}
        if seconds > 0:
            row["steps_per_second"] = (steps - self.initial) / seconds
        if checkpoint:
            row["latest_checkpoint"] = checkpoint
        episodes = self.model.ep_info_buffer
        if episodes:
            row["episode_return_mean"] = sum(float(info["r"]) for info in episodes) / len(episodes)
        self.notify(row)
