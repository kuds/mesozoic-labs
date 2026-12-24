"""The Velociraptor directional reward is an opt-in use of the existing tracking budget."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.direction_commands import gaussian_tracking_reward
from environments.shared.model_id import ModelId
from environments.shared.task_fingerprint import stage_task_fingerprint
from environments.velociraptor_mongoliensis.scripts.reference_walk import ReferenceWalk

MODEL = ModelId("velociraptor_mongoliensis", "anatomical")
FRACTION = 0.1


@pytest.mark.parametrize("value", [-0.05, True, 1.0, 1.1, math.inf, math.nan, np.array([0.1]), "0.1"])
def test_progress_leaves_a_positive_budget_for_tracking(value):
    with pytest.raises(ValueError, match="tracking_progress_fraction"):
        build_env(MODEL, "locomote", tracking_progress_fraction=value)


def test_progress_is_inert_by_default_and_changes_task_identity_when_enabled():
    with pytest.raises(ValueError, match="requires live"):
        build_env(MODEL, "hold", tracking_progress_fraction=FRACTION)
    kwargs = load_stage_config(MODEL, "locomote")["env_kwargs"]
    base = stage_task_fingerprint(MODEL, "locomote")
    assert "tracking_progress_fraction" not in base["env"]
    for fraction in (0.0, FRACTION):
        task = stage_task_fingerprint(MODEL, "locomote", env_kwargs={**kwargs, "tracking_progress_fraction": fraction})
        assert (task["task_sha256"] == base["task_sha256"]) == (fraction == 0)
        if fraction:
            assert task["env"]["tracking_progress_fraction"] == fraction


def test_progress_uses_requested_heading_and_clears_on_events_and_resets():
    env = build_env(MODEL, "locomote", tracking_progress_fraction=FRACTION)
    try:
        for _ in range(2):
            env.reset(seed=9042)
            heading = env._heading()
            walk = ReferenceWalk(env)
            for offset, speed, steps in [(0.0, 1.88, 190), (math.pi, 0.1, 7), (0, 0, 4), (0, 0.01, 12)]:
                env.set_direction(heading + offset, speed)
                forward = []
                for _ in range(steps):
                    _, reward, terminated, _, info = env.step(walk.action(env.data, env.dt))
                    assert not terminated
                    assert reward == info["reward_total"]
                    assert reward == pytest.approx(
                        sum(v for k, v in info.items() if k.startswith("reward_") and k != "reward_total")
                    )
                    tracking = gaussian_tracking_reward(
                        info["tracking_error_v"],
                        info["tracking_error_yaw"],
                        velocity_sigma=env.tracking_velocity_sigma,
                        yaw_rate_sigma=env.tracking_yaw_rate_sigma,
                    )
                    if speed:
                        v = np.dot(env.data.qvel[:2], [math.cos(heading + offset), math.sin(heading + offset)])
                        forward.append(v)
                        quality = max(0.0, 1 - abs(np.mean(forward[-63:]) - speed) / speed)
                        assert info["tracking_progress_quality"] == pytest.approx(quality)
                        tracking = (1 - FRACTION) * tracking + FRACTION * quality
                    else:
                        assert "tracking_progress_quality" not in info
                    assert info["reward_tracking"] == pytest.approx(2.5 * tracking)
                    assert 0.0 <= info["reward_tracking"] <= 2.5
    finally:
        env.close()


def test_without_a_window_only_the_current_sample_earns_progress():
    command = load_stage_config(MODEL, "locomote")["env_kwargs"]["command_config"]
    env = build_env(
        MODEL, "locomote", tracking_progress_fraction=FRACTION, command_config=replace(command, tracking_window_s=0.0)
    )
    try:
        env.reset(seed=5)
        walk = ReferenceWalk(env)
        for _ in range(140):
            _, _, _, _, info = env.step(walk.action(env.data, env.dt))
            speed = info["desired_speed"]
            assert speed > 0
            assert info["tracking_progress_quality"] == pytest.approx(
                max(0, 1 - abs(info["forward_vel"] - speed) / speed)
            )
    finally:
        env.close()


def test_root_trajectory_and_stop_terms_match_baseline():
    env = build_env(MODEL, "locomote", tracking_progress_fraction=FRACTION)
    base = build_env(MODEL, "locomote")
    try:
        for seed in (3042, 3052):
            env.reset(seed=seed)
            base.reset(seed=seed)
            walk = ReferenceWalk(env)
            for _ in range(160):
                a = walk.action(env.data, env.dt)
                obs, reward, _, _, info = env.step(a)
                obs0, baseline, _, _, before = base.step(a)
                np.testing.assert_array_equal(obs, obs0)
                assert info["tracking_in_tolerance"] == before["tracking_in_tolerance"]
                assert info["tracking_dwell_s"] == before["tracking_dwell_s"]
                if seed == 3052:
                    assert info["desired_speed"] == 0
                    assert reward == baseline
                    assert info["reward_tracking"] == before["reward_tracking"]
                else:
                    assert reward - baseline == pytest.approx(info["reward_tracking"] - before["reward_tracking"])
    finally:
        base.close()
        env.close()
