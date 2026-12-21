"""Screen the same swimmer policy and stationary-fin baseline at both physics timesteps."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from examples.shared.swim_screen import paired_counts

from .hold import FinHoldEnv
from .motion import save_trace
from .motion_plot import plot_motion

Predict = Callable[[np.ndarray], np.ndarray]


def check_pair_output(output: Path, prefix: str) -> None:
    suffixes = [f"-{ms}ms.json" for ms in SWIM_TIMESTEPS_MS] + [".png"]
    if any((output / f"{prefix}{suffix}").exists() for suffix in suffixes):
        raise FileExistsError(f"Choose a fresh directory for {prefix}")


def evaluate_pair(
    kind: str,
    predict: Predict | None,
    seed: int,
    output: Path,
    *,
    record_forces: bool = False,
    env_factory: Callable = FinHoldEnv,
) -> dict:
    """Run one start independently at each timestep. A worker can return this small result to the parent."""
    if kind not in ("policy", "zero") or (kind == "policy" and predict is None):
        raise ValueError("Expected a policy predictor or the zero-action baseline")
    prefix = f"{kind}-{seed}"
    check_pair_output(output, prefix)

    pair: dict = {"kind": kind, "seed": seed}
    traces: list[dict] = []
    for ms in SWIM_TIMESTEPS_MS:
        with env_factory(timestep_s=ms / 1000, on_episode=traces.append, record_forces=record_forces) as env:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            terms: dict[str, float] = {}
            for _ in range(env.max_steps):
                # Always use the observation from this simulation, including on the finer timestep.
                action = predict(obs) if kind == "policy" and predict is not None else np.zeros(4, dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                for key, value in info["reward_terms"].items():
                    terms[key] = terms.get(key, 0.0) + value
                if terminated or truncated:
                    break
            else:
                raise RuntimeError("Swimming task reached its horizon without ending the episode")
            pair[f"{ms}ms"] = {
                **{k: v for k, v in info.items() if k != "reward_terms"},
                "reward_totals": terms,
                "return": float(total),
                "decisions": env.steps,
                "terminated": terminated,
                "truncated": truncated,
            }
        trace = traces[-1]
        trace["controller"] = kind
        trace.update(reward_totals=terms, episode_return=float(total))
        save_trace(trace, output / f"{prefix}-{ms}ms.json")
    if env_factory is FinHoldEnv:
        plot_motion(traces, output / f"{prefix}.png")
    pair["passed_both"] = all(pair[f"{ms}ms"]["is_success"] for ms in SWIM_TIMESTEPS_MS)
    return pair


def summarize_pairs(pairs: list[dict]) -> dict:
    """Count starts held at both timesteps, keeping the same denominator for each controller."""
    report: dict = {"screen_only": True}
    for kind in ("policy", "zero"):
        rows = sorted((pair for pair in pairs if pair["kind"] == kind), key=lambda pair: pair["seed"])
        report[kind] = dict(**paired_counts(rows), pairs=rows)
    seeds = [row["seed"] for row in report["policy"]["pairs"]]
    if not seeds or len(set(seeds)) != len(seeds) or seeds != [row["seed"] for row in report["zero"]["pairs"]]:
        raise ValueError("Both controllers need the same distinct starts")
    return report


def evaluate_hold(predict: Predict, seeds: list[int], output: Path, *, record_forces: bool = False) -> dict:
    """Evaluate a deterministic predictor against the zero-action floor without modifying the policy."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one start and use each seed once")
    pairs = [
        evaluate_pair(kind, predict, seed, output, record_forces=record_forces)
        for seed in seeds
        for kind in ("policy", "zero")
    ]
    return summarize_pairs(pairs)
