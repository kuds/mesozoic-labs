"""Exercise the pilot environments through the same API used by on-policy training."""

import gymnasium as gym
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.heading_pilot import evaluate, evaluation_options
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv


@pytest.mark.parametrize("env_type", [FinHeadingEnv])
def test_seeded_reset_restores_full_state_and_rejects_invalid_actions(env_type):
    env = env_type()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.zeros(1))
    initial, info = env.reset(seed=7)
    assert env.observation_space.contains(initial)
    for bad in ([np.nan], [], [1.1], [0.0, 0.0]):
        with pytest.raises(ValueError):
            env.step(bad)
    action = np.array([-0.65], dtype=np.float32)
    first = env.step(action)
    env.step(action)
    restarted, new_info = env.reset(seed=7)
    np.testing.assert_array_equal(restarted, initial)
    assert new_info == info
    repeat = env.step(action)
    np.testing.assert_array_equal(repeat[0], first[0])
    assert repeat[1:] == first[1:]


@pytest.mark.parametrize(
    ("env_type", "target", "value", "start"),
    [
        (FinHeadingEnv, "target_heading_deg", 3.5, {"start_heading_deg": -2, "yaw_torque_N_m": 0.0}),
    ],
)
def test_feedback_reaches_signed_targets_and_beats_unguided_command(env_type, target, value, start):
    env = env_type()
    offset = start[env.start_key]
    for goal, feedback in ((value, False), (value, True), (-value, True)):
        env.reset(options={target: goal, **start})
        for i in range(env.max_steps):
            action = env.scripted_action() if feedback else np.zeros(1)
            observation, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward) and env.observation_space.contains(observation)
            assert not terminated and not info["physics_failure"]
            assert truncated == (i == env.max_steps - 1)
            assert info["is_success"] == (feedback and truncated)
        assert np.abs(info["hold_error"]) <= (abs(value - offset) if not feedback else value / 3) + 1e-8
        with pytest.raises(gym.error.ResetNeeded):
            env.step(action)


@pytest.mark.parametrize(("env_type", "target", "limit"), [(FinHeadingEnv, "target_heading_deg", 4.3)])
def test_goal_bounds_and_failure_transition(env_type, target, limit):
    env = env_type()
    bad = [{target: limit * 2}, {target: np.nan}, {"unrecognized": 0.0}, {target: 0.0, "unrecognized": 0.0}]
    if env.start_key is not None:
        bad += [{env.start_key: env.start_limit * 1.1}, {env.start_key: -np.inf}, {target: 0.0, env.start_key: np.nan}]
    for key, low, high in env.disturbance_options:
        bad += [{key: high + (high - low) / 10}, {key: low - (high - low) / 10}, {target: 0.0, key: np.nan}]
    for opts in bad:
        with pytest.raises(ValueError):
            env.reset(options=opts)
    env.reset(options={target: 0.0})
    # Exercise the numerical-warning path without injecting a corrupt MuJoCo state.
    env.data.warning.number[0] = 1
    obs, reward, terminated, truncated, info = env.step(np.zeros(1))
    assert env.observation_space.contains(obs) and np.isfinite(reward)
    assert terminated and not truncated and info["physics_failure"] and not info["is_success"]


@pytest.mark.parametrize("env_type", [FinHeadingEnv])
def test_scripted_controller_holds_every_evaluation_goal(env_type):
    env = env_type()
    rows = evaluate(env, lambda obs: env.scripted_action())
    assert len(rows) == len(evaluation_options(env)) == 30 * len(env.evaluation_disturbances)
    assert all(row["is_success"] and not row["physics_failure"] for row in rows)
    # Every goal and start runs under every evaluation disturbance.
    for disturbance in env.evaluation_disturbances:
        assert sum(all(row[key] == value for key, value in disturbance.items()) for row in rows) == 30
    goals = sorted({row[env.goal_key] for row in rows})
    np.testing.assert_allclose(goals[3:], np.array([1 / 3, 2 / 3, 0.9]) * env.goal_limit)
    np.testing.assert_allclose(goals[:3], -np.array(goals[3:][::-1]))
    # Each goal is held from five starts lying farther apart than twice the hold tolerance, so on the swimmer a
    # command schedule that ignores the observed error holds it from at most one of them under each couple (a
    # different one under each couple is possible).
    tolerance = env.hold_tolerance_deg
    starts = sorted({row[env.start_key] for row in rows})
    assert len(starts) == 5 and np.diff(starts).min() > 2 * tolerance
    # Against the strongest yaw couple each way at the latest onset: within 0.1 deg and turning at
    # 0.15 deg/s or less, against the 0.5 deg and 0.3 deg/s bounds.
    assert max(row["hold_error"] for row in rows) < 0.1
    assert max(row["hold_yaw_rate_deg_s"] for row in rows) < 0.15


def test_fin_heading_success_requires_the_turn_to_stop():
    # A constant command crosses the target in the final second while still turning at about 0.63 deg/s.
    env = FinHeadingEnv()
    env.reset(options={"target_heading_deg": 3, "start_heading_deg": -4.15, "yaw_torque_N_m": 0.0})
    for _ in range(env.max_steps):
        *_, info = env.step(np.array([0.7], dtype=np.float32))
    assert info["hold_error"] < env.hold_tolerance_deg and info["hold_yaw_rate_deg_s"] > env.still_deg_s
    assert not info["is_success"]


def test_fin_heading_start_option_pins_the_bearing_and_a_seed_fixes_the_episode():
    env = FinHeadingEnv()
    for start in (-4.3, -2.5, 0.0, 4.3):
        obs, info = env.reset(seed=3, options={"target_heading_deg": 2.0, "start_heading_deg": start})
        assert info["start_heading_deg"] == start
        assert info["heading_deg"] == pytest.approx(start, abs=1e-12)
        # The start shows only through the heading error the policy observes.
        assert obs[0] * env.goal_limit == pytest.approx(2.0 - start, abs=1e-5)
    # A seed draws the same start whichever goal is pinned, and different seeds draw different starts.
    starts = [env.reset(seed=seed)[1]["start_heading_deg"] for seed in range(5)]
    pinned = [env.reset(seed=seed, options={"target_heading_deg": 2.5})[1]["start_heading_deg"] for seed in range(5)]
    assert starts == pinned
    assert len(set(starts)) == 5 and max(map(abs, starts)) <= env.start_limit

    def episode(env, seed):
        rows = [env.reset(seed=seed)]
        for _ in range(env.max_steps):
            rows.append(env.step(env.scripted_action()))
        return rows

    first = episode(env, 11)
    for repeat in (episode(env, 11), episode(FinHeadingEnv(), 11)):
        for a, b in zip(first, repeat, strict=True):
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:] == b[1:]


def test_fin_heading_turns_the_same_from_every_start():
    # Still water has no preferred direction, so a start offset turns the whole episode and changes nothing else.
    env = FinHeadingEnv()
    actions = np.random.default_rng(0).uniform(-1, 1, (env.max_steps, 1)).astype(np.float32)
    keys = ("heading_deg", "yaw_rate_deg_s", "forward_m", "lateral_m", "vertical_m")
    traces = []
    # The yaw couple acts about the vertical, so it too is the same from every start.
    push = {"yaw_torque_N_m": 150.0, "torque_onset_s": 5.0}
    for start in (0.0, -3.25, 3.625):
        env.reset(options={"target_heading_deg": 0.0, "start_heading_deg": start, **push})
        rows = [env.step(action)[4] for action in actions]
        traces.append(np.array([[row[key] for key in keys] for row in rows]) - [start, 0, 0, 0, 0])
    np.testing.assert_allclose(traces[1], traces[0], atol=1e-9)
    np.testing.assert_allclose(traces[2], traces[0], atol=1e-9)


def test_fin_heading_fixed_schedule_fails_from_another_start():
    # Full action for 4.2 s then the straight stroke turns 4.0 degrees from zero and holds a goal of 3.87. A start
    # 2 degrees either side shifts the final heading by the same 2 degrees, well outside the tolerance.
    env = FinHeadingEnv()
    goal = 0.9 * env.goal_limit
    turn_for = round(4.2 / env.decision_dt)

    def final(start):
        env.reset(options={"target_heading_deg": goal, "start_heading_deg": start, "yaw_torque_N_m": 0.0})
        for i in range(env.max_steps):
            *_, info = env.step(np.array([1.0 if i < turn_for else 0.0], dtype=np.float32))
        return info

    timed = final(0.0)
    assert timed["is_success"] and timed["hold_error"] < 0.2
    for start in (-2.0, 2.0):
        info = final(start)
        assert not info["is_success"]
        assert info["hold_error"] == pytest.approx(2.0, abs=0.2)
        assert info["hold_yaw_rate_deg_s"] == pytest.approx(timed["hold_yaw_rate_deg_s"], abs=1e-9)


def _fin_heading_episode(env, options, actions=None):
    """One episode under the scripted controller, or replaying actions; returns the actions, headings and final info."""
    env.reset(options=options)
    played, headings = [], []
    for i in range(env.max_steps):
        played.append(env.scripted_action() if actions is None else actions[i])
        *_, info = env.step(played[-1])
        headings.append(info["heading_deg"])
    return played, np.array(headings), info


def test_fin_heading_disturbance_is_seeded_pinnable_and_unobserved():
    env = FinHeadingEnv()
    (torque_key, torque_low, torque_high), (onset_key, onset_low, onset_high) = env.disturbance_options
    # A seed draws the couple after the goal and the start: pinning either, or the onset, leaves the rest of the
    # seed's draws unchanged, and a fresh environment draws the same.
    pins = {"target_heading_deg": 1.0, "start_heading_deg": -1.0, torque_key: 100.0, onset_key: 6.0}
    for seed in range(5):
        drawn = env.reset(seed=seed)[1]
        assert FinHeadingEnv().reset(seed=seed)[1] == drawn
        assert torque_low <= drawn[torque_key] <= torque_high and onset_low <= drawn[onset_key] <= onset_high
        for key, value in pins.items():
            info = env.reset(seed=seed, options={key: value})[1]
            assert info[key] == value
            assert all(info[other] == drawn[other] for other in pins if other != key)
    assert len({env.reset(seed=seed)[1][torque_key] for seed in range(5)}) == 5

    # The couple shows only through the motion it causes: until its onset the episode is bit-identical to a calm
    # one, and the observation keeps its size and contents.
    goal = {"target_heading_deg": 3.0, "start_heading_deg": -2.0}
    calm_obs = [env.reset(options={**goal, torque_key: 0.0})[0]]
    calm_obs += [env.step(np.array([0.4], dtype=np.float32))[0] for _ in range(env.max_steps)]
    pushed_obs = [env.reset(options={**goal, torque_key: torque_high, onset_key: 6.0})[0]]
    pushed_obs += [env.step(np.array([0.4], dtype=np.float32))[0] for _ in range(env.max_steps)]
    onset_step = round(6.0 / env.decision_dt)
    np.testing.assert_array_equal(np.array(pushed_obs[: onset_step + 1]), np.array(calm_obs[: onset_step + 1]))
    assert not np.array_equal(pushed_obs[onset_step + 1], calm_obs[onset_step + 1])
    assert pushed_obs[0].shape == env.observation_space.shape
    # Without the couple the onset changes nothing.
    _, calm_late, _ = _fin_heading_episode(env, {**goal, torque_key: 0.0, onset_key: onset_high})
    _, calm_early, _ = _fin_heading_episode(env, {**goal, torque_key: 0.0, onset_key: onset_low})
    np.testing.assert_array_equal(calm_late, calm_early)


def test_fin_heading_disturbance_defeats_replayed_commands_but_not_feedback():
    # The scripted commands recorded for a goal and start with no disturbance hold it when replayed in calm water,
    # but each evaluation couple shifts the replayed heading about 1.3 degrees, beyond the 0.5 degree tolerance.
    # Feedback holds the same goal under each couple. Commands recorded under one evaluation couple hold its
    # episode and miss under the other: the two leave the same schedule's final-second headings about 2.8 degrees
    # apart, well over twice the tolerance, so a policy that ignores observations after reset holds at most one.
    env = FinHeadingEnv()
    options = {"target_heading_deg": 2.5, "start_heading_deg": -2.0}
    calm, _, held = _fin_heading_episode(env, {**options, "yaw_torque_N_m": 0.0})
    assert held["is_success"]
    recorded = []
    for disturbance in env.evaluation_disturbances:
        *_, replayed = _fin_heading_episode(env, {**options, **disturbance}, calm)
        assert not replayed["is_success"] and 1.1 < replayed["hold_error"] < 1.6
        actions, headings, feedback = _fin_heading_episode(env, {**options, **disturbance})
        assert feedback["is_success"]
        recorded.append((actions, headings))
    for (actions, own), other in zip(recorded, env.evaluation_disturbances[::-1], strict=True):
        _, headings, info = _fin_heading_episode(env, {**options, **other}, actions)
        assert not info["is_success"]
        assert np.abs(headings[-5:] - own[-5:]).mean() > 4 * env.hold_tolerance_deg


def test_fin_heading_holds_the_largest_turn_against_the_strongest_couple():
    # Turn all 8.6 degrees against the strongest opposing push. Neither extreme start occurs in the
    # evaluation panel, where the largest turn is 7.7 degrees.
    env = FinHeadingEnv()
    (torque_key, _, torque_high), (onset_key, onset_low, onset_high) = env.disturbance_options
    for sign in (1, -1):
        for onset in (onset_low, onset_high):
            options = {"target_heading_deg": env.goal_limit * sign, "start_heading_deg": -env.start_limit * sign}
            *_, info = _fin_heading_episode(env, {**options, torque_key: -torque_high * sign, onset_key: onset})
            assert info["is_success"]
            assert info["hold_error"] < 0.2 and info["hold_yaw_rate_deg_s"] < 0.25


def test_fin_heading_late_push_at_one_millisecond():
    # Keep the 0.2 s decision period and repeat the full turn with finer fluid integration.
    env = FinHeadingEnv()
    options = {"target_heading_deg": 4.3, "start_heading_deg": -4.3, "yaw_torque_N_m": -250.0, "torque_onset_s": 8.5}
    _, headings, coarse = _fin_heading_episode(env, options)
    env.model.opt.timestep = 0.001
    env.substeps = round(env.decision_dt / env.model.opt.timestep)
    _, reference, fine = _fin_heading_episode(env, options)
    assert coarse["is_success"] and fine["is_success"]
    np.testing.assert_allclose(headings, reference, atol=0.05, rtol=0)
    assert coarse["forward_m"] == pytest.approx(fine["forward_m"], abs=0.01)


def test_fin_heading_couple_acts_for_one_second_from_its_onset(monkeypatch):
    # The couple is applied on every physics step of a one-second window that starts at the step nearest its
    # onset, whether or not the onset falls on a step, and only to the mantle's vertical torque.
    env = FinHeadingEnv()
    timestep = env.model.opt.timestep
    log = []
    step = env._stepper.step

    def logged(data):
        log.append((data.time, data.xfrc_applied.copy()))
        step(data)

    monkeypatch.setattr(env._stepper, "step", logged)
    mantle = env.model.body("mantle").id
    for onset in (4.0, 5.3333, 8.5):
        log.clear()
        env.reset(
            options={
                "target_heading_deg": 0.0,
                "start_heading_deg": 0.0,
                "yaw_torque_N_m": -150.0,
                "torque_onset_s": onset,
            }
        )
        for _ in range(env.max_steps):
            env.step(np.zeros(1, dtype=np.float32))
        times = np.array([t for t, _ in log])
        wrench = np.array([w for _, w in log])
        on = np.flatnonzero(wrench[:, mantle, 5])
        assert len(on) == round(env.torque_duration_s / timestep)
        assert np.all(np.diff(on) == 1) and abs(times[on[0]] - onset) <= timestep / 2 + 1e-9
        assert np.all(wrench[on, mantle, 5] == -150.0)
        wrench[on, mantle, 5] = 0.0
        assert not wrench.any()
