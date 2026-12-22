"""The T. rex action-script diagnostics use live commands and score actual simulator trajectories."""

import numpy as np
import pytest

from environments.shared.config import build_env
from environments.tyrannosaurus_rex.scripts.movement_review import (
    BRAKE_S,
    LATE_RESTART_S,
    MODEL,
    RESTART_S,
    SPEED,
    replay_deadlines,
    roll,
    score,
    summarize,
)


def test_rescored_offset_and_progress_match_direct_steps():
    """Catch a frame mismatch, stale heading, reset tracking window, wrong command scale or unpriced term."""
    with (
        build_env(MODEL, "locomote", max_episode_steps=240) as base,
        build_env(MODEL, "locomote", max_episode_steps=240, tracking_progress_fraction=0.25) as trial,
    ):
        request = (base.command_config.initial_heading_offset_max, base.command_config.cruise_speed)
        source, rows = roll(base, 91012, "reference")
        scores = score(base, trial, source, rows, request=request)
        for column, env in enumerate((base, trial)):
            direct, _ = roll(env, 91012, "reference", heading=request[0], speed=request[1])
            np.testing.assert_allclose(source.root_pos, direct.root_pos, atol=1e-12, rtol=0)
            np.testing.assert_allclose(scores[:, column], direct.reward, atol=1e-12, rtol=0)
        assert np.sum(scores[:, 1] - scores[:, 0]) > 0.5


@pytest.mark.parametrize("control", ["brake", "reference", "zero"])
def test_live_stop_and_restart_distinguish_continuous_walking_and_zero_actions(control):
    """One reset and three requests. Stop credit stays instantaneous and moving credit uses the rolling window."""
    with build_env(MODEL, "locomote") as env, build_env(MODEL, "locomote", tracking_progress_fraction=0.25) as trial:
        trace, rows = roll(env, 91012, control, restart_s=LATE_RESTART_S)
        assert trace.truncated and not trace.terminated
        scores = score(env, trial, trace, rows)
        stopped = slice(round(BRAKE_S / env.dt), round(LATE_RESTART_S / env.dt))
        assert [r["desired_speed"] for r in rows[stopped]] == [0.0] * (stopped.stop - stopped.start)
        np.testing.assert_array_equal(scores[stopped, 0], scores[stopped, 1])
        stop = summarize(trace, scores, 0, start=BRAKE_S, end=LATE_RESTART_S)
        restart = summarize(trace, scores, SPEED, start=LATE_RESTART_S)
        if control == "reference":
            assert stop["acquire_s"] is None and stop["displacement_m"] > 0.50 and stop["bilateral"] < 0.5
        else:
            assert stop["acquire_s"] is not None and stop["displacement_m"] < 0.04 and stop["bilateral"] > 0.95
        if control == "brake":
            # Replay exactly these actions with the shared phase deadlines. An eventual dwell can still be late.
            shared = replay_deadlines(env, 91012, trace)
            assert shared["full_horizon"] and not shared["sequence_observed"]
            # Only the stop meets its deadline. The start and the restart shift weight before the first step.
            statuses = [segment["pelvis_tracking_status"] for segment in shared["segments"]]
            assert statuses == ["not_settled", "settled", "not_settled"]
            shared_stop = shared["segments"][1]
            # The shared script timestamps the start of the first accepted step, the CSV its end.
            assert stop["acquire_s"] == pytest.approx(shared_stop["first_dwell_start_s"] + env.dt)
            settled = shared_stop["after_settle"]
            assert stop["displacement_m"] == pytest.approx(settled["displacement_m"])
            assert stop["bilateral"] == settled["all_limb_support_fraction"]
            assert settled["touchdowns"] == {"r": 0, "l": 0}
        if control == "zero":
            assert restart["acquire_s"] is None and restart["speed_ratio"] < 0.05
        else:
            assert restart["acquire_s"] is not None and 0.8 < restart["speed_ratio"] < 1.2


def test_short_stop_misses_dwell_even_with_small_residual_drift():
    """At 5.45 s this noisy start has only 95 consecutive samples in tolerance, short of a full second."""
    with build_env(MODEL, "locomote") as env:
        trace, rows = roll(env, 91012, "brake", restart_s=RESTART_S)
        scores = score(env, env, trace, rows)
        stop = summarize(trace, scores, 0, start=BRAKE_S, end=RESTART_S)
        assert stop["acquire_s"] is None
        assert stop["displacement_m"] < 0.04 and stop["bilateral"] > 0.95 and stop["in_tolerance"] > 0.8


def test_predictor_receives_new_command_on_first_step_after_switch(monkeypatch):
    monkeypatch.setattr("environments.tyrannosaurus_rex.scripts.movement_review.BRAKE_S", 0.04)
    with build_env(MODEL, "locomote", max_episode_steps=12) as env:
        observed = []

        def predict(obs):
            observed.append(obs[-3:].copy())
            return np.zeros(env.model.nu)

        _, rows = roll(env, 91012, "policy", restart_s=0.08, predict=predict)
    requested = [[row[f"command_{key}_normalized"] for key in ("v_x", "v_y", "yaw_rate")] for row in rows]
    np.testing.assert_array_equal(observed, requested)
    np.testing.assert_array_equal(np.array(observed)[:, 0] > 0, [True] * 4 + [False] * 4 + [True] * 4)
