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
        (TendonReachEnv, "target_y_m", 0.027, {"start_y_m": -0.01}),
        (FinHeadingEnv, "target_heading_deg", 7, {"start_heading_deg": -4}),
    ],
)
def test_feedback_reaches_signed_targets_and_beats_unguided_command(env_type, target, value, start):
    env = env_type()
    offset = sum(start.values())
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
    ("env_type", "target", "limit"), [(TendonReachEnv, "target_y_m", 0.03), (FinHeadingEnv, "target_heading_deg", 8)]
)
def test_goal_bounds_and_failure_transition(env_type, target, limit):
    env = env_type()
    bad = [{target: limit * 2}, {target: np.nan}, {"unrecognized": 0.0}, {target: 0.0, "unrecognized": 0.0}]
    if env.start_key is not None:
        bad += [{env.start_key: env.start_limit * 1.1}, {env.start_key: -np.inf}, {target: 0.0, env.start_key: np.nan}]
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
    assert len(rows) == len(evaluation_options(env)) == 30
    assert all(row["is_success"] and not row["physics_failure"] for row in rows)
    goals = sorted({row[env.goal_key] for row in rows})
    np.testing.assert_allclose(goals[3:], np.array([1 / 3, 2 / 3, 0.9]) * env.goal_limit)
    np.testing.assert_allclose(goals[:3], -np.array(goals[3:][::-1]))
    # Each goal is held from five starts lying farther apart than twice the hold tolerance, so a command
    # schedule that ignores the observed error holds it from at most one of them.
    tolerance = env.hold_tolerance_m if env_type is TendonReachEnv else env.hold_tolerance_deg
    starts = sorted({row[env.start_key] for row in rows})
    assert len(starts) == 5 and np.diff(starts).min() > 2 * tolerance
    if env_type is TendonReachEnv:
        # Under Coulomb-like friction the tip stops where it sticks rather than creeping through the goal.
        assert max(row["hold_speed_m_s"] for row in rows) < 1e-4
    else:
        # Within 0.2 deg and turning at 0.15 deg/s or less, against the 1 deg and 0.5 deg/s bounds.
        assert max(row["hold_error"] for row in rows) < 0.2
        assert max(row["hold_yaw_rate_deg_s"] for row in rows) < 0.15


def test_fin_heading_success_requires_the_turn_to_stop():
    # A constant command, with no feedback at all, crosses a bearing 13.5 degrees from the start in the
    # final second: within 0.3 degrees on average, inside the 1 degree tolerance, but still turning about
    # 1.2 deg/s.
    env = FinHeadingEnv()
    env.reset(options={"target_heading_deg": 6, "start_heading_deg": -7.5})
    for _ in range(env.max_steps):
        *_, info = env.step(np.array([0.7], dtype=np.float32))
    assert info["hold_error"] < 0.5 and info["hold_yaw_rate_deg_s"] > 1.0
    assert not info["is_success"]


def test_fin_heading_start_option_pins_the_bearing_and_a_seed_fixes_the_episode():
    env = FinHeadingEnv()
    for start in (-8.0, -2.5, 0.0, 8.0):
        obs, info = env.reset(seed=3, options={"target_heading_deg": 2.0, "start_heading_deg": start})
        assert info["start_heading_deg"] == start
        assert info["heading_deg"] == pytest.approx(start, abs=1e-12)
        # The start shows only through the heading error the policy observes.
        assert obs[0] * env.goal_limit == pytest.approx(2.0 - start, abs=1e-5)
    # A seed draws the same start whichever goal is pinned, and different seeds draw different starts.
    starts = [env.reset(seed=seed)[1]["start_heading_deg"] for seed in range(5)]
    pinned = [env.reset(seed=seed, options={"target_heading_deg": 5.0})[1]["start_heading_deg"] for seed in range(5)]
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
    for start in (0.0, -6.5, 7.25):
        env.reset(options={"target_heading_deg": 0.0, "start_heading_deg": start})
        rows = [env.step(action)[4] for action in actions]
        traces.append(np.array([[row[key] for key in keys] for row in rows]) - [start, 0, 0, 0, 0])
    np.testing.assert_allclose(traces[1], traces[0], atol=1e-9)
    np.testing.assert_allclose(traces[2], traces[0], atol=1e-9)


def test_fin_heading_fixed_schedule_fails_from_another_start():
    # Full action for round(goal / 0.33) decisions, then the straight stroke, held all six goals of the old
    # fixed-start task (±15 degrees, 4 degree tolerance). It still holds 7.2 degrees from the zero start, but a
    # start 2 degrees either side shifts its final heading by the same 2 degrees, beyond the 1 degree tolerance.
    env = FinHeadingEnv()
    goal = 0.9 * env.goal_limit
    turn_for = round(goal / 0.33)

    def final(start):
        env.reset(options={"target_heading_deg": goal, "start_heading_deg": start})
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
        env.reset(options={"target_y_m": 0.0, "start_y_m": start})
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
    env.reset(options={"target_y_m": goal, "start_y_m": 0.0})
    schedule = []
    for _ in range(env.max_steps):
        schedule.append(env.scripted_action())
        *_, timed = env.step(schedule[-1])
    assert timed["is_success"]
    for start in (-0.0225, -0.01125, 0.01125, 0.0225):
        env.reset(options={"target_y_m": goal, "start_y_m": start})
        for action in schedule:
            *_, info = env.step(action)
        assert not info["is_success"]
        assert info["tip_y_m"] - start == pytest.approx(timed["tip_y_m"], abs=1e-8)
        env.reset(options={"target_y_m": goal, "start_y_m": start})
        for _ in range(env.max_steps):
            *_, info = env.step(env.scripted_action())
        assert info["is_success"]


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
