"""Compare a trained idle policy with zero leg action on matched starts.

Use this only with your own local training run and its normalization sidecar.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from hardware.triceratops_build.rl import evaluate

from .behavior import PERIOD
from .idle_check import sample, stability


def run(run_dir):
    args = evaluate.parse_args(["--run-dir", str(run_dir)])
    weights, stats, steps, path = evaluate.resolve_checkpoint(args)
    cfg = evaluate.env_config(args, path)
    if cfg.expression_mode != "auto" or cfg.episode_seconds != PERIOD:
        raise ValueError("Expected a 16 s expressive hold run")
    env = evaluate.TrikeEnv(cfg)
    try:
        for label, policy in [
            ("zero", evaluate.make_policy(None, None, env, True)),
            ("ppo", evaluate.make_policy(weights, stats, env, True)),
        ]:
            for seed in range(801, 806):
                obs, _ = env.reset(seed=seed, options={"command_speed": 0.0, "delay_steps": 10})
                samples = []

                env.substep_hook = lambda e: samples.append(sample(e))
                while True:
                    obs, _, terminated, truncated, info = env.step(policy(obs))
                    if terminated or truncated:
                        break
                row = dict(
                    policy=label,
                    steps=steps if label == "ppo" else 0,
                    seed=seed,
                    seconds=info["time_s"],
                    termination=info["termination"] or "complete",
                )
                row.update(stability(env, samples))
                yield {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    rows = list(run(parser.parse_args().run_dir))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
