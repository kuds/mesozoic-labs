"""Paired diagnostics of command incentives on the anatomical Allosaurus.

Run serially. Replaying command-blind residuals on identical MuJoCo resets
gives both scores on exactly the same motion. The short-stride control scales
only the reference stride length. It does not turn or adapt its cadence.
The contact counterexamples are probes of the reward, not dynamic episodes.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from environments.allosaurus_fragilis.scripts import reference_walk
from environments.shared.config import build_env
from environments.shared.curriculum.cruise_ramp import ramped_command_config
from environments.shared.direction_commands import gaussian_tracking_reward
from environments.shared.model_id import ModelId

MODEL = ModelId("allosaurus_fragilis", "anatomical")
FRACTION = 0.15


def requests(config):
    """The two ends of the speed band at each training milestone."""
    for steps in (0, config.cruise_ramp_timesteps // 2, config.cruise_ramp_timesteps):
        ramp = ramped_command_config(config, steps)
        for speed in ramp.speed_range:
            for heading in (0.0, -ramp.initial_heading_offset_max, ramp.initial_heading_offset_max):
                yield steps, speed, heading


def _baseline_tracking(env, info):
    return env.tracking_weight * gaussian_tracking_reward(
        info["tracking_error_v"],
        info["tracking_error_yaw"],
        velocity_sigma=env.tracking_velocity_sigma,
        yaw_rate_sigma=env.tracking_yaw_rate_sigma,
    )


def _trial(env, seed, steps, speed, offset, mode, cache):
    env.reset(seed=seed)
    env.set_direction(env._heading() + offset, speed)
    # The privileged reference and the plant are both command blind.
    # Cache only the actions. Each request still gets a full simulation.
    stride = speed * reference_walk.PERIOD if mode == "scaled" else reference_walk.STRIDE
    actions = cache.setdefault((mode, stride), [])
    totals = []
    with patch.object(reference_walk, "STRIDE", stride):
        walker = None if actions else reference_walk.ReferenceWalk(env.model, env.data, walking=mode != "balance")
        for index in range(env.max_episode_steps):
            if walker is not None:
                actions.append(walker.action(env.data))
            _, reward, terminated, truncated, info = env.step(actions[index])
            baseline = _baseline_tracking(env, info)
            totals.append(
                (
                    reward - info["reward_tracking"] + baseline,
                    reward,
                    baseline,
                    info["reward_tracking"],
                    info["tracking_in_tolerance"],
                    info["forward_vel"],
                    info["touch_reward_bilateral_support_duty"],
                )
            )
            if terminated or truncated:
                break
    metrics = ("return", "trial_return", "tracking", "trial_tracking", "in_tolerance", "along_mps", "bilateral")
    mean = dict(zip(metrics, np.mean(totals, axis=0), strict=True))
    return dict(
        seed=seed,
        mode=mode,
        ramp_steps=steps,
        speed_mps=speed,
        offset_rad=offset,
        steps=len(totals),
        fell=bool(terminated),
        mean_per_step=mean,
        baseline_total=sum(row[0] for row in totals),
        trial_total=sum(row[1] for row in totals),
    )


def counterexamples(env, speed):
    """Score frozen upright poses with prescribed velocities and touch channels.

    A translating rigid pose is a sliding foot. A hopping cycle alternates
    double load and flight, at fixed mean speed. Neither tests feasibility.
    """
    cases = {
        "still": (0.0, 0.0),
        "initiate": (0.01, 0.0),
        "backward": (-speed, 0.0),
        "half": (speed / 2, 0.0),
        "overshoot": (2 * speed, 0.0),
        "lateral_slide": (speed, speed),
        "forward_slide": (speed, 0.0),
        "hop": (speed, 0.0),
    }
    result = {}
    for name, (vx, vy) in cases.items():
        env.reset(seed=57491)
        heading = env._heading()
        env.set_direction(heading, speed)
        env._heading_before = heading
        c, s = np.cos(heading), np.sin(heading)
        env.data.qvel[:2] = (vx * c - vy * s, vx * s + vy * c)
        weight = env.body_mass * abs(env.model.opt.gravity[2])
        samples = []
        for contact in (0.0, weight) if name == "hop" else (weight / 2,):
            for side in ("l", "r"):
                env.data.sensor(f"{side}_foot_touch").data[:] = contact
            reward, info = env._reward_with_command_tracking(np.zeros(env.action_space.shape))
            base = _baseline_tracking(env, env._command_metrics)
            samples.append([reward - info["reward_tracking"] + base, reward, base, info["reward_tracking"]])
        result[name] = dict(
            zip(("base", "trial", "base_tracking", "trial_tracking"), np.mean(samples, axis=0), strict=True)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[57141, 57142])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with closing(build_env(MODEL, "locomote", tracking_progress_fraction=FRACTION)) as env:
        grid = list(requests(env.command_config))
        synthetic = {speed: counterexamples(env, speed) for _, speed, offset in grid if offset == 0}
        (args.output / "frozen.json").write_text(json.dumps(synthetic, indent=2, allow_nan=False) + "\n")
        with (args.output / "ramp.jsonl").open("x") as out:
            for seed in args.seeds:
                cache = {}
                for steps, speed, offset in grid:
                    for mode in ("balance", "reference", "scaled"):
                        row = _trial(env, seed, steps, speed, offset, mode, cache)
                        print(
                            json.dumps(dict(progress_fraction=FRACTION, **row), allow_nan=False), file=out, flush=True
                        )


if __name__ == "__main__":
    main()
