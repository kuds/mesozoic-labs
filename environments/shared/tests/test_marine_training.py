"""Exercise the pilot environments through the same API used by on-policy training."""

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from examples.keuppia_levante.build import MODEL_PATH as TABLETOP_PATH
from examples.keuppia_levante.training import PASSIVE_ARM, TendonReachEnv, task_model
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv
from examples.shared.train_marine import evaluate, evaluation_options


@pytest.mark.parametrize("env_type", [TendonReachEnv, FinHeadingEnv])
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
        # With no disturbance: the knock leaves the animal where it started, and the couple is zero.
        (TendonReachEnv, "target_y_m", 0.027, {"start_y_m": -0.01, "knock_y_m": -0.01}),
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


@pytest.mark.parametrize(
    ("env_type", "target", "limit"), [(TendonReachEnv, "target_y_m", 0.03), (FinHeadingEnv, "target_heading_deg", 4)]
)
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


@pytest.mark.parametrize("env_type", [TendonReachEnv, FinHeadingEnv])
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
    tolerance = env.hold_tolerance_m if env_type is TendonReachEnv else env.hold_tolerance_deg
    starts = sorted({row[env.start_key] for row in rows})
    assert len(starts) == 5 and np.diff(starts).min() > 2 * tolerance
    if env_type is TendonReachEnv:
        # Each goal and start is also knocked, at the latest knock time, to four places lying farther apart than
        # twice the hold tolerance, so a policy that reads nothing after 1.3 s holds at most one of them (30 of
        # 120). The knock overrides the start here: a schedule that ignores the error entirely, even doing
        # nothing, holds a goal from all five starts under a knock or from none. Under Coulomb-like friction the tip
        # stops where it sticks rather than creeping through the goal.
        knocks = sorted({(row["knock_y_m"], row["knock_time_s"]) for row in rows})
        assert [time for _, time in knocks] == [1.3] * 4 and np.diff(
            [place for place, _ in knocks]
        ).min() > 2 * tolerance
        assert max(row["hold_error"] for row in rows) < 0.0025
        assert max(row["hold_speed_m_s"] for row in rows) < 1e-4
    else:
        # Against the strongest yaw couple each way at the latest onset: within 0.1 deg and turning at
        # 0.15 deg/s or less, against the 0.5 deg and 0.3 deg/s bounds.
        assert max(row["hold_error"] for row in rows) < 0.1
        assert max(row["hold_yaw_rate_deg_s"] for row in rows) < 0.15


def test_fin_heading_success_requires_the_turn_to_stop():
    # A constant command crosses the target in the final second while still turning at about 0.47 deg/s.
    env = FinHeadingEnv()
    env.reset(options={"target_heading_deg": 3, "start_heading_deg": -3.15, "yaw_torque_N_m": 0.0})
    for _ in range(env.max_steps):
        *_, info = env.step(np.array([0.7], dtype=np.float32))
    assert info["hold_error"] < env.hold_tolerance_deg and info["hold_yaw_rate_deg_s"] > env.still_deg_s
    assert not info["is_success"]


def test_fin_heading_start_option_pins_the_bearing_and_a_seed_fixes_the_episode():
    env = FinHeadingEnv()
    for start in (-4.0, -2.5, 0.0, 4.0):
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
    # Full action for 4.2 s then the straight stroke holds 3.6 degrees from zero. A start 2 degrees
    # either side shifts the final heading by the same 2 degrees, well outside the tolerance.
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
    # but each evaluation couple shifts the replayed heading about 1.2 degrees, beyond the 0.5 degree tolerance.
    # Feedback holds the same goal under each couple. Commands recorded under one evaluation couple hold its
    # episode and miss under the other: the two leave the same schedule's final-second headings about 2.4 degrees
    # apart, well over twice the tolerance, so a policy that ignores observations after reset holds at most one.
    env = FinHeadingEnv()
    options = {"target_heading_deg": 2.5, "start_heading_deg": -2.0}
    calm, _, held = _fin_heading_episode(env, {**options, "yaw_torque_N_m": 0.0})
    assert held["is_success"]
    recorded = []
    for disturbance in env.evaluation_disturbances:
        *_, replayed = _fin_heading_episode(env, {**options, **disturbance}, calm)
        assert not replayed["is_success"] and 1.0 < replayed["hold_error"] < 1.5
        actions, headings, feedback = _fin_heading_episode(env, {**options, **disturbance})
        assert feedback["is_success"]
        recorded.append((actions, headings))
    for (actions, own), other in zip(recorded, env.evaluation_disturbances[::-1], strict=True):
        _, headings, info = _fin_heading_episode(env, {**options, **other}, actions)
        assert not info["is_success"]
        assert np.abs(headings[-5:] - own[-5:]).mean() > 4 * env.hold_tolerance_deg


def test_fin_heading_holds_the_largest_turn_against_the_strongest_couple():
    # Turn all 8 degrees against the strongest opposing push. Neither extreme start occurs in the
    # evaluation panel, where the largest turn is 7.2 degrees.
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
    options = {"target_heading_deg": 4.0, "start_heading_deg": -4.0, "yaw_torque_N_m": -200.0, "torque_onset_s": 8.5}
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


def test_tabletop_start_is_seeded_pinnable_and_moves_the_whole_arm():
    env = TendonReachEnv()
    # A seed fixes the start as well as the goal, in a fresh environment too.
    _, info = env.reset(seed=3)
    assert TendonReachEnv().reset(seed=3)[1] == info and abs(info["start_y_m"]) <= env.start_limit
    assert len({env.reset(seed=seed)[1]["start_y_m"] for seed in range(5)}) == 5
    # A pinned start sets the animal down that far along y, whatever the seed, and the first error shows it.
    obs, info = env.reset(seed=3, options={"target_y_m": 0.02, "start_y_m": -0.025})
    assert info["start_y_m"] == -0.025 and info["tip_y_m"] == pytest.approx(-0.025, abs=1e-9)
    assert obs[0] * env.goal_limit == pytest.approx(0.045, abs=1e-6) and obs[3] == 0

    # The deck holds the arm the same way wherever it sits, so a fixed schedule moves the tip the same distance.
    def travel(start):
        env.reset(options={"target_y_m": 0.0, "start_y_m": start, "knock_y_m": start})
        for a in [-1.0] * 4 + [0.6] * 16 + [0.0] * 10:
            *_, info = env.step(np.array([a], dtype=np.float32))
        return info["tip_y_m"] - start

    assert travel(-0.02) == pytest.approx(travel(0.02), abs=1e-8)


def test_tabletop_replayed_commands_hold_the_goal_only_from_their_own_start():
    # The scripted commands that hold a goal from the centred start, replayed as a fixed schedule, move the tip
    # the same way from every start, so from the other evaluation starts they miss by more than the 5 mm hold
    # tolerance. Feedback holds the goal from each of them.
    env = TendonReachEnv()
    goal = 0.9 * env.goal_limit
    env.reset(options={"target_y_m": goal, "start_y_m": 0.0, "knock_y_m": 0.0})
    schedule = []
    for _ in range(env.max_steps):
        schedule.append(env.scripted_action())
        *_, timed = env.step(schedule[-1])
    assert timed["is_success"]
    for start in (-0.0225, -0.01125, 0.01125, 0.0225):
        env.reset(options={"target_y_m": goal, "start_y_m": start, "knock_y_m": start})
        for action in schedule:
            *_, info = env.step(action)
        assert not info["is_success"]
        assert info["tip_y_m"] - start == pytest.approx(timed["tip_y_m"], abs=1e-8)
        env.reset(options={"target_y_m": goal, "start_y_m": start, "knock_y_m": start})
        for _ in range(env.max_steps):
            *_, info = env.step(env.scripted_action())
        assert info["is_success"]


def test_tabletop_knock_is_seeded_pinnable_and_reported():
    env = TendonReachEnv()
    # A seed draws the knock after the goal and the start, so pinning them leaves the seed's knock unchanged, and
    # pinning the knock leaves the seed's goal and start unchanged.
    drawn = [env.reset(seed=seed)[1] for seed in range(5)]
    for seed, info in enumerate(drawn):
        assert abs(info["knock_y_m"]) <= env.start_limit and 0.8 <= info["knock_time_s"] <= 1.3
        pinned = env.reset(seed=seed, options={"target_y_m": 0.01, "start_y_m": -0.02})[1]
        assert (pinned["knock_y_m"], pinned["knock_time_s"]) == (info["knock_y_m"], info["knock_time_s"])
        knocked = env.reset(seed=seed, options={"knock_y_m": -0.025, "knock_time_s": 0.8})[1]
        assert (knocked["target_y_m"], knocked["start_y_m"]) == (info["target_y_m"], info["start_y_m"])
        assert (knocked["knock_y_m"], knocked["knock_time_s"]) == (-0.025, 0.8)
    assert len({info["knock_y_m"] for info in drawn}) == len({info["knock_time_s"] for info in drawn}) == 5

    # reset(seed) twice, and in a fresh environment, gives the same episode, knock included.
    def episode(env, seed):
        rows = [env.reset(seed=seed)]
        for _ in range(env.max_steps):
            rows.append(env.step(env.scripted_action()))
        return rows

    # Seed 1 knocks the animal 40 mm at 1.27 s, and the scripted controller still holds the goal.
    first = episode(env, 1)
    assert abs(first[0][1]["knock_y_m"] - first[0][1]["start_y_m"]) > 0.03 and first[-1][4]["is_success"]
    for repeat in (episode(env, 1), episode(TendonReachEnv(), 1)):
        for a, b in zip(first, repeat, strict=True):
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:] == b[1:]


def test_tabletop_knock_acts_only_from_its_time_and_a_knock_in_place_leaves_the_task_unchanged():
    env = TendonReachEnv()
    commands = np.random.default_rng(1).uniform(-1, 1, env.max_steps).astype(np.float32)
    # Knocked to where it already sits, the animal's episode is the plain rollout of the task model from the
    # settled arm, to the last bit.
    raw = _tabletop_tips(task_model(), [0.0] * 5 + [float(a) for a in commands])
    env.reset(options={"target_y_m": 0.01, "start_y_m": 0.0, "knock_y_m": 0.0})
    tips = [env.step(np.array([a], dtype=np.float32))[4]["tip_y_m"] for a in commands]
    np.testing.assert_array_equal(tips, raw[5:, 1] - raw[4, 1])
    # A knock leaves every decision before it unchanged and moves the tip with the animal in the decision it
    # lands in.
    env.reset(options={"target_y_m": 0.01, "start_y_m": 0.0, "knock_y_m": -0.02, "knock_time_s": 1.23})
    knocked = [env.step(np.array([a], dtype=np.float32))[4]["tip_y_m"] for a in commands]
    np.testing.assert_array_equal(knocked[:12], tips[:12])
    assert knocked[12] - tips[12] == pytest.approx(-0.02, abs=0.002)


def test_tabletop_knock_moves_the_whole_arm_so_a_fixed_schedule_ends_where_the_knock_puts_it():
    # The arm moves with the crown and the flat deck holds it the same way anywhere, so after the knock a fixed
    # schedule leaves the tip the same distance from the animal's new place whatever that place, and wherever the
    # animal started: it holds a goal only for knocks to a band of places at most twice the hold tolerance wide.
    env = TendonReachEnv()
    commands = np.random.default_rng(2).uniform(-1, 1, (env.max_steps, 1)).astype(np.float32)

    def offsets(start, place):
        env.reset(options={"target_y_m": 0.0, "start_y_m": start, "knock_y_m": place, "knock_time_s": 1.0})
        return np.array([env.step(a)[4]["tip_y_m"] for a in commands])[10:] - place

    reference = offsets(0.0, 0.0)
    for start, place in ((0.0, -0.025), (0.0, 0.0125), (-0.02, 0.025), (0.025, -0.01)):
        np.testing.assert_allclose(offsets(start, place), reference, atol=1e-8)


def test_tabletop_replayed_commands_fail_after_a_knock_that_feedback_holds():
    # The scripted commands that hold a goal with no knock, replayed as a fixed schedule (what a policy that reads
    # only the first error can do), miss after each evaluation knock by the knock's distance: 7.5 mm or more, beyond
    # the 5 mm tolerance. Feedback holds every one.
    env = TendonReachEnv()
    goal = 0.9 * env.goal_limit
    start = 0.0
    env.reset(options={"target_y_m": goal, "start_y_m": start, "knock_y_m": start})
    schedule = []
    for _ in range(env.max_steps):
        schedule.append(env.scripted_action())
        *_, held = env.step(schedule[-1])
    assert held["is_success"]
    for knock in env.evaluation_disturbances:
        env.reset(options={"target_y_m": goal, "start_y_m": start, **knock})
        for action in schedule:
            *_, info = env.step(action)
        assert not info["is_success"]
        assert info["tip_y_m"] - held["tip_y_m"] == pytest.approx(knock["knock_y_m"] - start, abs=1e-8)
        env.reset(options={"target_y_m": goal, "start_y_m": start, **knock})
        for _ in range(env.max_steps):
            *_, info = env.step(env.scripted_action())
        assert info["is_success"]


@pytest.mark.parametrize("knock_time_s", [0.8, 1.3])
def test_tabletop_feedback_holds_the_largest_knocks_at_either_end_of_the_window(knock_time_s):
    # A knock across the whole ±25 mm range turns the shortest move to an edge goal, 5 mm, into the longest, 55 mm,
    # or the longest into the shortest: feedback makes the 50 mm correction and holds the goal.
    env = TendonReachEnv()
    for sign in (1, -1):
        for start, place in ((0.025, -0.025), (-0.025, 0.025)):
            options = {"target_y_m": sign * 0.03, "start_y_m": sign * start, "knock_y_m": sign * place}
            env.reset(options={**options, "knock_time_s": knock_time_s})
            for _ in range(env.max_steps):
                *_, info = env.step(env.scripted_action())
            assert info["is_success"] and info["hold_error"] < 0.0025, options


def _tabletop_tips(model, commands, seconds_each=0.1):
    data = mujoco.MjData(model)
    tips = []
    for a in commands:
        data.ctrl[:] = 0.22 * np.array([max(0, a), max(0, -a), max(0, -a)])
        mujoco.mj_step(model, data, nstep=round(seconds_each / model.opt.timestep))
        mujoco.mj_forward(model, data)
        tips.append(data.site("arm0_tip").xpos.copy())
    return np.array(tips)


def test_tabletop_task_model_keeps_the_active_arm_and_removes_creep():
    reference = mujoco.MjModel.from_xml_path(str(TABLETOP_PATH))
    task = task_model()
    # Freezing the passive arms leaves the active arm's motion unchanged under the same friction model.
    commands = [0.0] * 5 + [1.0] * 10 + [-1.0] * 10 + [0.6, -0.3, 0.8, -0.9, 0.2]
    stiff = mujoco.MjModel.from_xml_path(str(TABLETOP_PATH))
    stiff.opt.impratio = task.opt.impratio
    np.testing.assert_allclose(_tabletop_tips(task, commands), _tabletop_tips(stiff, commands), atol=1e-8)
    # That holds because the active arm never touches a passive arm, even at full tension for 3 s.
    active = {i for i in range(reference.ngeom) if reference.geom(i).name.startswith("arm0_")}
    passive = {i for i in range(reference.ngeom) if PASSIVE_ARM.match(reference.geom(i).name)}
    for a in (1.0, -1.0):
        data = mujoco.MjData(reference)
        mujoco.mj_step(reference, data, nstep=round(0.5 / reference.opt.timestep))
        data.ctrl[:] = 0.22 * np.array([max(0, a), max(0, -a), max(0, -a)])
        for _ in range(round(3 / reference.opt.timestep)):
            mujoco.mj_step(reference, data)
            for contact in data.contact[: data.ncon]:
                pair = {int(contact.geom1), int(contact.geom2)}
                assert not (pair & active and pair & passive)

    # MuJoCo's default soft friction lets a held arm slide; the task model's friction holds it.
    def final_second_drift(model):
        tips = _tabletop_tips(model, [0.0] * 5 + [0.5] * 30)
        return abs(tips[-1, 1] - tips[-11, 1])

    assert final_second_drift(reference) > 2e-4  # about 1 mm
    assert final_second_drift(task) < 5e-5  # about 0.006 mm
