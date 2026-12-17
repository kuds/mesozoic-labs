"""Monitor a swimming PPO run without changing its actions, episode starts or update schedule."""

import io
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np

from environments.shared.curriculum.sb3_compat import BaseCallback
from environments.shared.file_io import atomic_write_bytes, atomic_write_csv, atomic_write_json
from environments.shared.gait.reductions import saturated_shares
from environments.shared.policy_probe import GlobalRngGuard
from examples.nanaimoteuthis_haggarti import ACTION_NAMES as FIN_ACTION_NAMES

_PPO_METRICS = (
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "std",
    "learning_rate",
    "value_loss",
    "policy_gradient_loss",
)


def save_checkpoint(model, path: Path) -> None:
    """Publish the complete SB3 archive, including optimizer state, in one replacement."""
    with io.BytesIO() as buffer:
        model.save(buffer)
        atomic_write_bytes(path, buffer.getvalue())


class SwimProgress(BaseCallback):
    """Pair each rollout's applied actions and raw rewards with the update trained on it.

    SB3 calls on_rollout_end *before* training on that rollout. Its train/* metrics and
    new weights are first available at the next rollout start, or at training end for
    the last update. The runner saves the final model and screens it separately.
    Checkpoint intervals count decisions in this invocation, rounded up to update boundaries.
    """

    def __init__(
        self,
        output: Path,
        *,
        checkpoint_every: int,
        behavior: str = "hold",
        action_names: tuple[str, ...] = FIN_ACTION_NAMES,
        on_checkpoint: Callable[[Path, int], None] | None = None,
    ):
        super().__init__()
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be nonnegative")
        self.output = output
        self.behavior = behavior
        self.action_names = action_names
        self.checkpoint_every = checkpoint_every
        self.on_checkpoint = on_checkpoint
        self.latest_checkpoint: Path | None = None
        self.rows: list[dict] = []
        self.pending: dict | None = None
        self.episodes = self.successes = self.faults = 0

    def _on_training_start(self) -> None:
        self.initial = self.num_timesteps
        self.target = int(self.locals["total_timesteps"])
        self.next_checkpoint = self.initial + self.checkpoint_every
        self._progress("training")

    def _progress(self, state: str) -> None:
        latest = self.rows[-1] if self.rows else {"total_decisions": self.initial, "trained_decisions": 0}
        atomic_write_json(
            self.output / "progress.json",
            {
                **latest,
                "state": state,
                "target_decisions": self.target,
                "latest_checkpoint": str(self.latest_checkpoint) if self.latest_checkpoint else None,
            },
            allow_nan=False,
        )

    def _on_rollout_start(self) -> None:
        if self.pending is not None:
            self._publish(final=False)
        self.started = perf_counter()
        self.rewards: defaultdict[str, float] = defaultdict(float)
        self.scored_decisions = 0
        self.horizontal_error = self.vertical_error = self.velocity_error = 0.0

    def _on_step(self) -> bool:
        # Read the environment reward before SB3 bootstraps time-limit truncations.
        for reward, info, done in zip(self.locals["rewards"], self.locals["infos"], self.locals["dones"], strict=True):
            self.rewards["reward_mean"] += float(reward)
            for name, value in info["reward_terms"].items():
                self.rewards[f"reward_{name}"] += float(value)
            # A physics fault returns the last good sample again. Only completed, scored
            # decisions contribute to the same velocity errors as the paired swim report.
            if self.behavior == "follow_direction" and not info["physics_failure"] and info["scored"]:
                self.scored_decisions += 1
                self.horizontal_error += abs(info["horizontal_speed_m_s"] - info["target_horizontal_speed_m_s"])
                self.vertical_error += abs(info["vertical_speed_m_s"] - info["target_vertical_speed_m_s"])
                self.velocity_error += info["velocity_error_m_s"]
            if done:
                self.episodes += 1
                self.successes += int(info["is_success"])
                self.faults += int(info["physics_failure"])
        return True

    def _on_rollout_end(self) -> None:
        # Swimming uses an unsquashed Gaussian. SB3 stores samples in the buffer and
        # clips them to [-1, 1] for the actuators. Keep this separate from PPO clipping.
        raw = self.locals["rollout_buffer"].actions.reshape(-1, len(self.action_names))
        applied = np.clip(raw, -1, 1)
        clipped = raw != applied
        self.pending = {
            "total_decisions": self.num_timesteps,
            "trained_decisions": self.num_timesteps - self.initial,
            "rollout_decisions": len(raw),
            "completed_episodes": self.episodes,
            "successful_episodes": self.successes,
            "physics_failures": self.faults,
            **{key: total / len(raw) for key, total in self.rewards.items()},
            "mean_abs_action": float(np.abs(applied).mean()),
            "action_clip_fraction": float(clipped.mean()),
        }
        # Report only: the applied command's share at |a| >= SATURATION_ABS (the land gates' threshold), per
        # actuator, through the shared reduction. A clipped sample is at the bound, so it counts too.
        saturated = saturated_shares(applied)
        if saturated is not None:
            self.pending["action_saturated_share_max"] = float(saturated.max())
        if self.behavior == "follow_direction":
            # Keep the CSV columns even when an entire rollout ended before scoring.
            count = self.scored_decisions or math.nan
            self.pending.update(
                scored_decisions=self.scored_decisions,
                horizontal_speed_mae_m_s=self.horizontal_error / count,
                vertical_speed_mae_m_s=self.vertical_error / count,
                mean_velocity_error_m_s=self.velocity_error / count,
            )
        for i, name in enumerate(self.action_names):
            self.pending[f"{name}_raw_mean"] = float(raw[:, i].mean())
            self.pending[f"{name}_applied_mean"] = float(applied[:, i].mean())
            self.pending[f"{name}_mean_abs_action"] = float(np.abs(applied[:, i]).mean())
            self.pending[f"{name}_clip_fraction"] = float(clipped[:, i].mean())
            if saturated is not None:
                self.pending[f"{name}_saturated_share"] = float(saturated[i])

    def _on_training_end(self) -> None:
        if self.pending is not None:
            self._publish(final=True)

    def _publish(self, *, final: bool) -> None:
        row = self.pending
        assert row is not None
        self.pending = None
        row["decisions_per_second"] = row["rollout_decisions"] / max(1e-9, perf_counter() - self.started)
        metrics = self.logger.name_to_value
        for key in _PPO_METRICS:
            row[key] = float(metrics.get(f"train/{key}", math.nan))
        # SB3 minimizes negative entropy of the Gaussian before action clipping.
        row["entropy"] = -float(metrics.get("train/entropy_loss", math.nan))
        log_std = self.model.policy.get_parameter("log_std")
        for name, std in zip(self.action_names, log_std.detach().exp().tolist(), strict=True):
            row[f"{name}_std"] = float(std)
        # Explained variance is undefined for constant targets.
        self.rows.append({k: v if math.isfinite(v) else None for k, v in row.items()})

        step = self.num_timesteps
        due = not final and self.checkpoint_every > 0 and step >= self.next_checkpoint
        if due:
            self.latest_checkpoint = Path("checkpoints") / f"{self.behavior}-{step}.zip"
            save_checkpoint(self.model, self.output / self.latest_checkpoint)
            intervals = (step - self.initial) // self.checkpoint_every
            self.next_checkpoint = self.initial + (intervals + 1) * self.checkpoint_every
        if due or final or len(self.rows) == 1:
            atomic_write_csv(self.output / "learning.csv", list(self.rows[0]), self.rows)
        if due and self.on_checkpoint is not None:
            assert self.latest_checkpoint is not None
            self._progress("checkpoint")
            # Loading a separate model for evaluation can reseed all three global generators.
            with GlobalRngGuard():
                self.on_checkpoint(self.output / self.latest_checkpoint, step)
        self._progress("trained" if final else "training")
