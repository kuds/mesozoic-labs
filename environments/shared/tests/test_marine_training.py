"""Exercise the pilot environments through the same API used by on-policy training."""

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from examples.keuppia_levante.build import MODEL_PATH as TABLETOP_PATH
from examples.keuppia_levante.training import PASSIVE_ARM, TendonReachEnv, task_model
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv
from examples.shared.train_marine import evaluate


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
    ("env_type", "target", "value"), [(TendonReachEnv, "target_y_m", 0.035), (FinHeadingEnv, "target_heading_deg", 12)]
)
def test_feedback_reaches_signed_targets_and_beats_unguided_command(env_type, target, value):
    env = env_type()
    for goal, feedback in ((value, False), (value, True), (-value, True)):
        env.reset(options={target: goal})
        for i in range(env.max_steps):
            action = env.scripted_action() if feedback else np.zeros(1)
            observation, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward) and env.observation_space.contains(observation)
            assert not terminated and not info["physics_failure"]
            assert truncated == (i == env.max_steps - 1)
            assert info["is_success"] == (feedback and truncated)
        assert np.abs(info["hold_error"]) <= (value if not feedback else value / 3) + 1e-8
        with pytest.raises(gym.error.ResetNeeded):
            env.step(action)


@pytest.mark.parametrize(
    ("env_type", "target", "limit"), [(TendonReachEnv, "target_y_m", 0.04), (FinHeadingEnv, "target_heading_deg", 15)]
)
def test_goal_bounds_and_failure_transition(env_type, target, limit):
    env = env_type()
    for opts in ({target: limit * 2}, {target: np.nan}, {"unrecognized": 0.0}):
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
    assert len(rows) == 6 and all(row["is_success"] and not row["physics_failure"] for row in rows)
    goals = sorted(row[env.goal_key] for row in rows)
    np.testing.assert_allclose(goals[3:], np.array([1 / 3, 2 / 3, 0.9]) * env.goal_limit)
    np.testing.assert_allclose(goals[:3], -np.array(goals[3:][::-1]))
    if env_type is TendonReachEnv:
        # Under Coulomb-like friction the tip stops where it sticks rather than creeping through the goal.
        assert max(row["hold_speed_m_s"] for row in rows) < 1e-4
    else:
        # The scripted holds still close on the goal, at 0.25 deg/s or less against the 0.5 deg/s bound.
        assert max(row["hold_yaw_rate_deg_s"] for row in rows) < 0.3


def test_fin_heading_success_requires_the_turn_to_stop():
    # A constant command, with no feedback at all, crosses 13.5 degrees in the final second: closer
    # on average than the scripted controller holds it, but still turning about 1.2 deg/s.
    env = FinHeadingEnv()
    env.reset(options={"target_heading_deg": 13.5})
    for _ in range(env.max_steps):
        *_, info = env.step(np.array([0.7], dtype=np.float32))
    assert info["hold_error"] < 0.5 and info["hold_yaw_rate_deg_s"] > 1.0
    assert not info["is_success"]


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
