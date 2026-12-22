"""Isolate the T. rex tracking experiment from the plant, gate and stop task."""

import math

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.direction_commands import gaussian_tracking_reward
from environments.shared.model_id import ModelId
from environments.shared.task_fingerprint import TaskFingerprintError, stage_task_fingerprint, validate_recorded_task
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.tyrannosaurus_rex.base_env import progress_quality
from environments.tyrannosaurus_rex.scripts.movement_review import tracking_reward

MODEL = ModelId("tyrannosaurus_rex", "anatomical")


def test_fraction_is_opt_in_task_identity():
    kwargs = load_stage_config(MODEL, "locomote")["env_kwargs"]

    def task(fraction):
        return stage_task_fingerprint(MODEL, "locomote", env_kwargs={**kwargs, "tracking_progress_fraction": fraction})

    stock = stage_task_fingerprint(MODEL, "locomote")
    assert task(0.0) == stock
    assert "tracking_progress_fraction" not in stock["env"]
    experiment = task(0.25)
    assert experiment["env"]["tracking_progress_fraction"] == 0.25
    assert experiment["plant"] == stock["plant"]
    assert experiment["command"] == stock["command"]
    with pytest.raises(TaskFingerprintError, match="task"):
        validate_recorded_task(experiment, stock, mode="resume_same_stage")
    for stage in ("hold", "recover"):
        assert "tracking_progress_fraction" not in stage_task_fingerprint(MODEL, stage)["env"]
        with pytest.raises(ValueError, match="live direction commands"):
            TyrannosaurusRexAnatomicalEnv(
                **load_stage_config(MODEL, stage)["env_kwargs"], tracking_progress_fraction=0.25
            )


@pytest.mark.parametrize("fraction", [-0.01, 1.0, 1.1, math.inf, math.nan, True])
def test_bad_fraction_refused(fraction):
    with pytest.raises(ValueError, match="tracking_progress_fraction"):
        TyrannosaurusRexAnatomicalEnv(
            **load_stage_config(MODEL, "locomote")["env_kwargs"], tracking_progress_fraction=fraction
        )


def test_directional_signal_and_fixed_ceiling():
    with build_env(MODEL, "locomote", tracking_progress_fraction=0.25) as env:
        for speed in (0.11125, 0.445, 0.586, 0.89):

            def score(x, y=0.0, yaw=0.0):
                return tracking_reward(
                    math.hypot(speed - x, y),
                    yaw,
                    speed,
                    env.command_config.tracking_parameters(),
                    env.tracking_progress_fraction,
                )

            assert score(-speed) < score(0) < score(speed / 2) < score(speed) == 2.5
            assert score(0, speed) == score(0, -speed) < score(0)
            assert score(1.5 * speed) == pytest.approx(score(speed / 2))
            assert score(2 * speed) == score(0)
            assert score(speed, yaw=0.3) < score(speed, yaw=0.15) < score(speed)
            if speed == 0.89:
                # Closing 10% of the top-speed error barely moves the Gaussian.
                assert score(0.089) - score(0) == pytest.approx(0.0625, abs=2e-6)


def test_moving_stop_restart_changes_only_the_moving_tracking_component():
    with build_env(MODEL, "locomote") as stock, build_env(MODEL, "locomote", tracking_progress_fraction=0.25) as trial:
        stock.reset(seed=73000)
        trial.reset(seed=73000)
        command_history = []
        # Include a stop shorter than the stride window. Restart must use the same
        # window as the residual, even when it still contains stop samples.
        for speed, steps in [(0.89, 98), (0.0, 15), (0.586, 40)]:
            for env in (stock, trial):
                env.set_direction(0.15, speed)
            for _ in range(steps):
                action = np.zeros(stock.model.nu, dtype=np.float32)
                obs, reward, done, truncated, info = stock.step(action)
                obs2, reward2, done2, truncated2, info2 = trial.step(action)
                assert not (done or done2 or truncated or truncated2)
                np.testing.assert_array_equal(obs, obs2)
                command_history.append(info["command_v_x"])
                x = info["tracking_error_v"]
                yaw = info["tracking_error_yaw"]
                assert info["reward_tracking"] == 2.5 * gaussian_tracking_reward(
                    x, yaw, velocity_sigma=stock.tracking_velocity_sigma
                )
                if speed == 0:
                    assert info2 == info and reward2 == reward
                else:
                    mean_speed = np.mean(command_history[-92:])
                    quality = progress_quality(x, yaw, mean_speed, trial.tracking_yaw_rate_sigma)
                    assert info2.keys() - info.keys() == {"tracking_progress_quality"}
                    assert info2["tracking_progress_quality"] == pytest.approx(quality, abs=1e-12)
                    expected = 0.75 * info["reward_tracking"] + 0.25 * 2.5 * quality
                    assert info2["reward_tracking"] == pytest.approx(expected)
                    assert info2["reward_total"] == reward2
                    assert reward2 - reward == pytest.approx(expected - info["reward_tracking"])
                    for key in info.keys() - {"reward_total", "reward_tracking"}:
                        assert info2[key] == info[key], key
