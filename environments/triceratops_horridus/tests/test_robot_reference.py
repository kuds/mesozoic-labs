"""The fore128 leg guide is task-specific and a zero policy still commands home."""

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.task_fingerprint import compute_task_fingerprint, stage_command_manifest
from environments.shared.train_behaviors import read_recipe
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv as Robot
from environments.triceratops_horridus.robot.reference import PERIOD, REACH, guided_action, walk

MODEL = ModelId("triceratops_horridus", "robot")
ZERO = np.zeros(12)
PITCH = np.tile([0.0, 1.0, 0.0], 4)


def settings(stage):
    return load_stage_config(MODEL, stage)["env_kwargs"]


@pytest.mark.parametrize(
    "stage,key,setting,off", [("hold", "build_reference", True, False), ("locomote", "reference_drive", 0.5, 0.0)]
)
def test_only_opted_in_tasks_change_identity(stage, key, setting, off):
    def fingerprint(kwargs):
        return compute_task_fingerprint(
            model_id=MODEL,
            stage=stage,
            backend="stable-baselines3",
            env_kwargs=kwargs,
            plant_identity=None,
            perturbation_manifest=None,
            command_manifest=stage_command_manifest(MODEL, kwargs),
        )

    kwargs = settings(stage)
    guided = fingerprint(kwargs)
    assert guided["env"][key] == setting
    assert kwargs.pop(key) == setting
    direct = fingerprint(kwargs)
    assert key not in direct["env"] and direct["task_sha256"] != guided["task_sha256"]
    assert fingerprint(dict(kwargs, build_reference=False, reference_drive=0.0)) == direct
    with Robot(**{**kwargs, key: off}) as plain, Robot(**settings(stage)) as enabled:
        plain.reset(seed=3042)
        enabled.reset(seed=3042)
        if stage == "locomote":
            assert enabled._command_state.desired_speed > 0
        for _ in range(10):
            direct_obs, direct_reward, *_ = plain.step(ZERO)
            obs, reward, *_ = enabled.step(ZERO)
            np.testing.assert_array_equal(obs, direct_obs)
            np.testing.assert_array_equal(enabled.data.ctrl, ZERO)
            assert reward == direct_reward


@pytest.mark.parametrize("common,fraction", [(-0.3, 0), (0, 0), (0.125, 0.25), (0.25, 0.5), (0.50, 1), (1, 1)])
def test_common_pitch_controls_stride_only_during_cruise(common, fraction):
    action = common * PITCH
    np.testing.assert_array_equal(guided_action(action, PERIOD, 0, 0, 0.5), ZERO)
    target = guided_action(action, PERIOD, 0.1, 0, 0.5)
    np.testing.assert_allclose(target * REACH, fraction * walk(PERIOD, 0.1, 0))
    np.testing.assert_array_equal(action, common * PITCH)


def test_differential_trims_and_limits():
    # Zero common pitch leaves four opposite pitch trims, with no stride.
    trim = np.array([1, 1, 1, -1, -1, -1] * 2, dtype=float)
    np.testing.assert_allclose(
        guided_action(trim * 4, PERIOD, 0.1, 0, 0.5) * REACH, trim * np.tile([0.008, 0.020, 0.020], 4)
    )
    np.testing.assert_allclose(guided_action(trim * 4, PERIOD, 0, 0, 0.5) * REACH, trim * 0.002)
    # Subtracting the common pitch can put the outlying trim outside [-1, 1].
    uneven = PITCH.copy()
    uneven[1] = -1
    np.testing.assert_allclose(guided_action(uneven, PERIOD, 0, 0, 0.5)[1::3] * 0.40, [-0.002, 0.001, 0.001, 0.001])


def test_side_order_and_command_clamps():
    # A half-period delay and a reversed turn exchange left/right on each axle.
    for phase in np.linspace(1.0, 2.0, 17):
        t = phase * PERIOD
        left = walk(t, 0.15, 0.13)
        right = walk(t + PERIOD / 2, 0.15, -0.13)
        np.testing.assert_allclose(left.reshape(4, 3), right.reshape(4, 3)[[1, 0, 3, 2]], atol=1e-12)
        np.testing.assert_array_equal(walk(t, 0.30, 0.60), left)
        target = guided_action(PITCH, t, 0.30, 0.60, 0.5)
        np.testing.assert_allclose(target, np.clip(left / REACH, -1, 1))
    # The most flexed leg at each swing midpoint follows RL, FL, RR, FR.
    assert [walk((1 + i / 4) * PERIOD, 0.1, 0)[2::3].argmax() for i in range(4)] == [2, 0, 3, 1]


def test_cruise_command_reaches_filter_and_resets_at_home():
    kwargs = settings("locomote")
    bias = Robot.initial_action_bias(kwargs)
    np.testing.assert_array_equal(bias, PITCH * 0.5)
    with Robot(**kwargs) as env:
        env.reset(seed=3042)
        expected = ZERO.copy()
        for i in range(24):
            forward, _, yaw = env._command_state.physical
            target = walk(i * env.dt, forward, yaw)
            expected += env._action_filter_alpha * (target - expected)
            env.step(bias)
            np.testing.assert_allclose(env.data.ctrl, expected, atol=1e-9)
        assert np.max(np.abs(expected)) > 0.01
        env.reset(seed=3042)
        env.step(bias)
        np.testing.assert_array_equal(env.data.ctrl, ZERO)
        env.set_direction(0.2, 0)
        env.step(bias)
        np.testing.assert_array_equal(env.data.ctrl, ZERO)


def test_standing_bounds_and_direct_defaults_and_recipes():
    action = np.linspace(-1, 1, 12)
    with Robot(**settings("hold")) as hold, Robot() as plain:
        for env, limit in ((hold, 0.002), (plain, REACH)):
            env.reset(seed=3042)
            env.step(action)
            np.testing.assert_allclose(env.data.ctrl, action * limit)
    assert Robot.initial_action_bias(settings("hold")) is None
    recipes = MODEL.path(REPOSITORY_ROOT / "configs") / "behaviors"
    paths = sorted(recipes.glob("*.toml"))
    assert len(paths) == 11
    for path in paths:
        _, _, _, kwargs = read_recipe(path, MODEL)
        assert not kwargs.get("build_reference") and not kwargs.get("reference_drive"), path
        assert Robot.initial_action_bias(kwargs) is None


@pytest.mark.parametrize("stage,drive", [("hold", 0.5), ("locomote", -0.1), ("locomote", 1.001), ("locomote", np.nan)])
def test_drive_requires_live_commands_and_valid_scale(stage, drive):
    with pytest.raises(ValueError, match="reference_drive"):
        Robot(**{**settings(stage), "reference_drive": drive})


def test_quarter_stride_matches_the_repacked_build_on_a_turn():
    # validation60.locomote.reference(1.375, 0.1125, -0.08, refined=True) at 2ef9868a.
    # A nonzero turn at left fore swing distinguishes roll-only compensation
    # from moving the whole foot laterally before inverse kinematics.
    expected = [
        [0.121371769846, 0.134783313738, 0.224275156063],
        [-0.111997225812, 0.049261834233, 0.095088544466],
        [0.112355472508, -0.104161454322, -0.056165523418],
        [-0.074192887790, 0.067814705959, 0.052147948764],
    ]
    np.testing.assert_allclose(walk(1.375, 0.1125, -0.08).reshape(4, 3), expected, atol=1e-11, rtol=0)


def test_cruise_stiffness_preserves_each_draw_and_resets_without_compounding(monkeypatch):
    from environments.triceratops_horridus.base_env import TriceratopsHorridusEnv

    step = TriceratopsHorridusEnv._step_body
    scales = iter([1.0, 1.45, 1.90, 1.90, 1.0, 1.90])

    def observe_step(env, action):
        scale = next(scales)
        np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], gain[:, 0] * scale)
        np.testing.assert_allclose(env.model.actuator_biasprm[:, 1], bias[:, 1] * scale)
        np.testing.assert_array_equal(env.model.actuator_biasprm[:, 2], bias[:, 2])
        np.testing.assert_array_equal(env.model.actuator_forcerange, limits)
        return step(env, action)

    monkeypatch.setattr(TriceratopsHorridusEnv, "_step_body", observe_step)
    with Robot(**settings("locomote")) as env:
        for seed, drives in [(3042, [0, 0.25, 0.50, 1.0, 0.5]), (3043, [0.5])]:
            env.reset(seed=seed)
            env.set_direction(0, 0.1)
            gain = env.model.actuator_gainprm.copy()
            bias = env.model.actuator_biasprm.copy()
            limits = env.model.actuator_forcerange.copy()
            assert np.all((gain[:, 0] >= 135) & (gain[:, 0] <= 165))
            for index, drive in enumerate(drives):
                if index == 4:
                    env.set_direction(0, 0)
                env.step(PITCH * drive)
                np.testing.assert_array_equal(env.model.actuator_gainprm, gain)
                np.testing.assert_array_equal(env.model.actuator_biasprm, bias)
    assert next(scales, None) is None
