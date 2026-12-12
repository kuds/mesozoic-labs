"""Compare a local PPO run with zero residuals on the same stationary hold trials.

Omit --run-dir for zero actions. Only the weights and frozen normalization
statistics come from the run. A touchdown counts a repeat landing after at
least 10 ms at or below 2 N, excluding the first 0.5 s of each episode.
"""

import argparse
import csv
from pathlib import Path

from hardware.triceratops_build.rl import evaluate
from hardware.triceratops_build.rl.hold import hold_env

from .hold_check import trial

SEEDS = (600, 901, 902, 903, 904, 905)
FORCES = (0, 10, 20)
SECONDS = 12


def validate_run(run_dir, env):
    """Check the trained policy interface before opening the checkpoint pair."""
    record = evaluate.run_env_config(Path(run_dir))
    if not isinstance(record, dict):
        raise ValueError("Neutral hold requires an env_config in run_record.json")
    model = record.get("model_path")
    if not isinstance(model, str) or Path(model).name != Path(env.cfg.model_path).name:
        raise ValueError("Neutral hold requires the fore128 model_path")
    # Training rewards, automatic pushes and episode length deliberately differ.
    for key in (
        "expression_mode",
        "command_zero_prob",
        "command_mode",
        "phase_clock_hz",
        "obs_ankle_angles",
        "obs_privileged_lin_vel",
        "obs_foot_loads",
        "action_scale_roll",
        "action_scale_pitch",
        "action_scale_flexion",
        "action_filter_hz",
        "frame_skip",
    ):
        expected = getattr(env.cfg, key)
        if record.get(key) != expected:
            raise ValueError(f"Neutral hold requires {key}={expected!r} in run_record.json")


def load_policy(run_dir, env):
    """Share the evaluation interface and checkpoint checks with the replay."""
    source = ["--policy", "zero"] if run_dir is None else ["--run-dir", str(run_dir)]
    if run_dir is not None:
        validate_run(run_dir, env)
    weights, stats, steps, _ = evaluate.resolve_checkpoint(evaluate.parse_args(source))
    policy = evaluate.make_policy(weights, stats, env, deterministic=True)
    if run_dir is not None:
        if policy.model.observation_space.shape != (57,) or policy.model.action_space.shape != (12,):
            raise ValueError("Neutral hold PPO must use 57 observations and 12 leg actions")
    return policy, steps or 0


def run(run_dir=None):
    env = hold_env(SECONDS, residuals=True)
    try:
        policy, steps = load_policy(run_dir, env)
        for force in FORCES:
            for seed in SEEDS:
                row = trial(seed, force, SECONDS, policy=policy)
                yield dict(policy="zero" if run_dir is None else "ppo", steps=steps, **row)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Trusted local training run with checkpoint and VecNormalize pair")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(run(args.run_dir))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['passed'] for r in rows)}/{len(rows)} holds passed, {sum(r['touchdowns'] for r in rows)} touchdowns")


if __name__ == "__main__":
    main()
