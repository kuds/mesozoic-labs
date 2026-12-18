"""Observation interventions on the heading-free policy layouts, evaluated on paired seeds."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..command_frame import COMMAND_SEGMENT_NAME, COMMAND_WIDTH
from ..episode_outcome import survived_horizon
from ..heading_observation import HEADING_FREE_ROOT_LABELS
from ..observation_noise import observation_layout, observation_schema

Condition = tuple[str, str, list[slice]]


def observation_slices(env: Any) -> dict[str, slice]:
    """Locate the simulator's root velocity and the command in the current plant contract."""
    base = env.unwrapped
    schema = observation_schema(base)
    root = HEADING_FREE_ROOT_LABELS[schema]
    names = {f"{root}_heading_linear_velocity": ("root_linvel", 3), COMMAND_SEGMENT_NAME: ("command", COMMAND_WIDTH)}
    table = {}
    offset = 0
    for name, width in observation_layout(base, schema):
        if name in names:
            key, expected = names[name]
            if width != expected or key in table:
                raise ValueError(f"Invalid observation layout for {name}")
            table[key] = slice(offset, offset + width)
        offset += width
    if len(table) != len(names) or env.observation_space.shape != (offset,):
        raise ValueError("Ablation requires the complete flat heading-free observation layout")
    return table


def has_observation_mean(normalizer: Any, shape: tuple[int, ...]) -> bool:
    """A sidecar alone is insufficient. Observation normalization must use a known mean."""
    if not getattr(normalizer, "norm_obs", False):
        return False
    mean = getattr(getattr(normalizer, "obs_rms", None), "mean", None)
    return mean is not None and np.shape(mean) == shape and bool(np.isfinite(mean).all())


def build_conditions(table: dict[str, slice], requested: list[str], *, centered: bool) -> list[Condition]:
    """The only privileged signal on these layouts is root_linvel. Report each intervention once."""
    conditions: list[Condition] = [("baseline", "none", [])]
    for key in dict.fromkeys("root_linvel" if name == "privileged" else name for name in requested):
        spans = [table[key]]
        if centered:
            conditions.append((f"{key} -> mean", "mean", spans))
        conditions.append((f"{key} -> zero (raw)", "zero", spans))
    return conditions


def rollout(env: Any, model: Any, normalizer: Any, condition: Condition, episodes: int, seed: int) -> dict[str, Any]:
    """Evaluate *model* under one intervention and summarise the outcome."""
    name, mode, spans = condition
    if episodes < 1:
        raise ValueError("Expected at least one evaluation episode")
    if mode not in {"none", "zero", "mean"}:
        raise ValueError(f"Unknown observation intervention {mode!r}")
    if mode == "mean" and (normalizer is None or not has_observation_mean(normalizer, env.observation_space.shape)):
        raise ValueError("Mean substitution requires active VecNormalize observation statistics")
    horizon = env.max_episode_steps
    rewards: list[float] = []
    lengths: list[int] = []
    terminations: dict[str, int] = {}
    survived: list[bool] = []

    for index in range(episodes):
        obs, _ = env.reset(seed=seed + index)
        total, steps = 0.0, 0
        while True:
            raw = np.asarray(obs, dtype=np.float32).copy()
            if mode == "zero":
                for span in spans:
                    raw[span] = 0.0
            normalized = normalizer.normalize_obs(raw) if normalizer is not None else raw
            if mode == "mean":
                normalized = np.asarray(normalized, dtype=np.float32).copy()
                for span in spans:
                    normalized[span] = 0.0

            action, _ = model.predict(normalized, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
            total += float(reward)
            steps += 1
            if terminated or truncated:
                reason = info.get("termination_reason") or ("terminated" if terminated else "truncated")
                terminations[reason] = terminations.get(reason, 0) + 1
                break
        rewards.append(total)
        lengths.append(steps)
        survived.append(survived_horizon(steps, horizon, terminated=terminated))

    rewards_arr = np.asarray(rewards)
    lengths_arr = np.asarray(lengths)
    return {
        "name": name,
        "reward_mean": float(rewards_arr.mean()),
        "reward_std": float(rewards_arr.std()),
        "length_mean": float(lengths_arr.mean()),
        "full_horizon_share": float(np.mean(survived)),
        "terminations": terminations,
    }
