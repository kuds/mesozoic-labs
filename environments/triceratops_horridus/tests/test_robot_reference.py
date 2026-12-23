"""The fore128 leg guide is task-specific and a zero policy still commands home."""

import copy

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.task_fingerprint import compute_task_fingerprint, stage_command_manifest
from environments.shared.train_behaviors import read_recipe
from environments.triceratops_horridus.robot import reference
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv as Robot
from environments.triceratops_horridus.robot.reference import (
    PERIOD,
    REACH,
    SPEED_LIMIT,
    START_PHASE,
    YAW_RATE_LIMIT,
    Guide,
    Walk,
    _placement,
    _swing,
    stride,
)

MODEL = ModelId("triceratops_horridus", "robot")
ZERO = np.zeros(12)
PITCH = np.tile([0.0, 1.0, 0.0], 4)
DT = 0.02


def cruising(forward=SPEED_LIMIT, yaw_rate=0.0, seconds=3.0, drive=0.5, action=0.5 * PITCH):
    """A guide that has walked long enough to finish its start."""
    guide = Guide(drive)
    for _ in range(round(seconds / DT)):
        guide.step(action, forward, yaw_rate, DT)
    return guide


def next_reference(guide, forward, yaw_rate=0.0):
    return copy.deepcopy(guide.walk).step(forward, yaw_rate, DT)[0]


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
    standing = Guide(0.5)
    target, engaged = standing.step(action, 0, 0, DT)
    np.testing.assert_array_equal(target, ZERO)
    assert engaged == 0
    guide = cruising()
    reference = next_reference(guide, SPEED_LIMIT)
    target, engaged = guide.step(action, SPEED_LIMIT, 0, DT)
    np.testing.assert_allclose(target * REACH, fraction * reference)
    assert engaged == fraction
    np.testing.assert_array_equal(action, common * PITCH)


def test_differential_trims_and_limits():
    # Zero common pitch leaves four opposite pitch trims, with no stride.
    trim = np.array([1, 1, 1, -1, -1, -1] * 2, dtype=float)
    for guide in (Guide(0.5), cruising()):
        target, _ = guide.step(trim * 4, SPEED_LIMIT, 0, DT)
        np.testing.assert_allclose(target * REACH, trim * np.tile([0.008, 0.020, 0.020], 4))
    np.testing.assert_allclose(Guide(0.5).step(trim * 4, 0, 0, DT)[0] * REACH, trim * 0.002)
    # Subtracting the common pitch can put the outlying trim outside [-1, 1].
    uneven = PITCH.copy()
    uneven[1] = -1
    np.testing.assert_allclose(Guide(0.5).step(uneven, 0, 0, DT)[0][1::3] * 0.40, [-0.002, 0.001, 0.001, 0.001])


def test_side_order_and_command_clamps():
    # A half-stride delay and a reversed turn exchange left/right on each axle.
    for phase in np.linspace(1.0, 2.0, 17):
        left = stride(phase, SPEED_LIMIT, 0.3).reshape(4, 3)
        right = stride(phase + 0.5, SPEED_LIMIT, -0.3).reshape(4, 3)
        np.testing.assert_allclose(left, right[[1, 0, 3, 2]], atol=1e-12)
    # The most flexed leg at each swing midpoint follows RL, FL, RR, FR.
    assert [stride(phase, SPEED_LIMIT, 0)[2::3].argmax() for phase in (0.0, 0.3446, 0.5, 0.8446)] == [2, 0, 3, 1]
    limit, beyond = Walk(), Walk()
    for _ in range(200):
        expected, _ = limit.step(SPEED_LIMIT, YAW_RATE_LIMIT, DT)
        np.testing.assert_array_equal(beyond.step(0.375, 0.60, DT)[0], expected)


def test_walk_eases_in_and_repeats_its_variation():
    walk, again = Walk(), Walk()
    previous, speeds, phases = ZERO, [], []
    for _ in range(300):
        target, engaged = walk.step(SPEED_LIMIT, 0, DT)
        np.testing.assert_array_equal(again.step(SPEED_LIMIT, 0, DT)[0], target)
        # From the first step on, no leg target moves faster than the X4 drive's 83 rpm rating.
        assert np.abs(target - previous).max() < 83 * 2 * np.pi / 60 * DT
        previous = target
        speeds.append(walk.speed)
        phases.append(walk.phase)
    assert engaged == 1
    assert 0 < speeds[0] < 0.01 and speeds[-1] == pytest.approx(SPEED_LIMIT)
    rates = np.diff(phases) * PERIOD / DT
    assert 0.90 - 1e-9 <= rates.min() < 0.99 and 1.01 < rates.max() <= 1.10 + 1e-9


@pytest.mark.parametrize("cruise_steps", range(150, 202, 7))
def test_a_stop_squares_up_and_ends_at_home_from_any_point_in_the_stride(cruise_steps):
    guide = cruising(seconds=cruise_steps * DT)
    sizes = []
    for _ in range(60):
        # The policy's common drive no longer counts, so letting go of it can't cut the last steps short.
        target, engaged = guide.step(ZERO, 0, 0, DT)
        sizes.append(engaged)
    assert sizes[0] == 1 and np.all(np.diff(sizes) <= 0)
    first_still = sizes.index(0)
    assert 0.5 < first_still * DT <= 1.0
    np.testing.assert_array_equal(target, ZERO)
    # Walking again starts from the square stance, as at the start of the episode.
    first, _ = Walk().step(SPEED_LIMIT, 0, DT)
    np.testing.assert_allclose(guide.step(0.5 * PITCH, SPEED_LIMIT, 0, DT)[0] * REACH, first, atol=1e-12)
    assert guide.walk.phase == pytest.approx(START_PHASE + DT / PERIOD, abs=0.1 * DT / PERIOD + 1e-12)


def test_a_new_cruise_during_a_stop_keeps_the_feet_moving():
    guide = cruising()
    for _ in range(20):
        guide.step(0.5 * PITCH, 0, 0, DT)
    phase = guide.walk.phase
    guide.step(0.5 * PITCH, SPEED_LIMIT, 0, DT)
    assert 0 < guide.walk.phase - phase < 0.03


def test_start_stop_resume_and_turn_match_the_tuned_walk():
    # Stop at step 150, walk again on a turn at 170 before the stop is over, stop for good at 260. One weighted sum a
    # step stands for all 12 targets. They cover the start, the braking, squaring up, the resumed walk, the turn's
    # easing and the stride variation. A change here is a new walk: bump GUIDE_IMPLEMENTATION in robot/env.py with it.
    walk, seen = Walk(), []
    for i in range(310):
        turning = 170 <= i < 260
        seen.append(walk.step(SPEED_LIMIT if i < 150 or turning else 0.0, -0.3 if turning else 0.0, DT)[0])
    got = np.array(seen)[[8, 60, 169, 171, 180, 272, 285, 292]] @ np.arange(1, 13)
    # From the separate script this start was tuned with (23 Dec 2026).
    expected = [2.285251696, 4.751358333, 2.795974842, 3.087873415, -0.050045442, 0.607561299, 3.207336114, 0.191554882]
    np.testing.assert_allclose(got, expected, atol=1e-8)
    np.testing.assert_array_equal(seen[301], ZERO)


@pytest.mark.parametrize("yaw_rate,order", [(-0.3, [1, 2, 0, 3]), (0.0, [1, 2, 0, 3]), (0.3, [0, 3, 1, 2])])
def test_a_start_swings_no_foot_that_still_carries_weight(yaw_rate, order):
    # The fore foot on the inside of a turn leads. The hind foot the start finds in mid-swing waits, so it goes last.
    walk, lifted = Walk(), {}
    for step in range(60):
        phase = walk.phase + (0.5 if step == 0 and yaw_rate > 0 else 0.0)
        walk.step(SPEED_LIMIT, yaw_rate, DT)
        for leg in range(4):
            swing = _swing(leg, phase, walk._start)[1]
            if swing < 1.0 and leg not in lifted:
                assert swing < 0.1  # A first swing starts at its beginning, never part-way through.
                lifted[leg] = step * DT
    assert list(lifted) == order
    assert 0.1 < lifted[order[0]] < 0.15 and 0.6 < lifted[order[3]] < 0.8


def test_a_left_start_mirrors_a_right_one():
    left, right = Walk(), Walk()
    for _ in range(150):
        a, b = (
            walk.step(SPEED_LIMIT, yaw_rate, DT)[0].reshape(4, 3) for walk, yaw_rate in ((left, 0.3), (right, -0.3))
        )
        np.testing.assert_allclose(a, b[[1, 0, 3, 2]], atol=1e-12)


def test_going_again_while_the_last_step_dies_away_starts_from_a_stand():
    # Taking that step up again could start with two feet in the air.
    walk = Walk()
    for _ in range(150):
        walk.step(SPEED_LIMIT, 0, DT)
    while walk.step(0, 0, DT)[1] == 1:
        pass
    sizes = [walk.step(SPEED_LIMIT, 0, DT)[1] for _ in range(30)]
    stood = sizes.index(0)
    assert 0 < stood * DT <= 0.3 and np.all(np.diff(sizes[: stood + 1]) < 0) and np.all(np.diff(sizes[stood:]) >= 0)
    assert walk._start == START_PHASE and walk.phase - walk._start == pytest.approx((29 - stood) * DT / PERIOD, rel=0.1)


def test_a_stop_soon_after_setting_off_brakes_more_gently():
    # Steps of walking, stopping and walking again before the stop that is measured.
    for spans, braking in (
        ([35], 0.40),
        ([44], 0.40),
        ([46], 0.60),
        ([150], 0.60),
        ([150, 10, 15], 0.40),
        ([150, 10, 25], 0.60),
    ):
        walk = Walk()
        for i, steps in enumerate(spans):
            for _ in range(steps):
                walk.step(0 if i % 2 else SPEED_LIMIT, 0, DT)
        speed = walk.speed
        walk.step(0, 0, DT)
        assert speed - walk.speed == pytest.approx(braking * DT)


def test_planted_feet_do_not_scrub_while_the_speed_and_turn_change(monkeypatch):
    # The body moves over a foot on the ground at the walk's own speed and turn. A foot that also moved for the new
    # request would push against the others through the floor, at up to 0.2 m/s here.
    placed = []

    def record(phase, speed, yaw_rate, square, offsets, start):
        feet = [_placement(leg, phase, speed, yaw_rate, square, start) + offsets[leg] for leg in range(4)]
        placed.append((phase, speed, yaw_rate, np.array(feet), [_swing(leg, phase, start)[1] for leg in range(4)]))
        return stride(phase, speed, yaw_rate, square, offsets, start)

    monkeypatch.setattr(reference, "stride", record)
    walk = Walk()
    for forward, yaw_rate, steps in ((SPEED_LIMIT, 0.0, 60), (SPEED_LIMIT, 0.3, 45), (0.15, -0.3, 60)):
        for _ in range(steps):
            walk.step(forward, yaw_rate, DT)
    scrub = []
    for (phase, speed, yaw_rate, feet, swing), (later, _, _, moved, landed) in zip(placed, placed[1:]):
        seconds = (later - phase) * PERIOD
        body = np.stack([speed - yaw_rate * feet[:, 1], yaw_rate * feet[:, 0]], axis=1)
        slip = np.linalg.norm((moved - feet) / seconds + body, axis=1)
        scrub += [slip[leg] for leg in range(4) if swing[leg] == landed[leg] == 1.0]
    assert len(scrub) > 300 and max(scrub) < 0.01
    # Once the request holds still, every foot is back where the steady walk puts it.
    for _ in range(100):
        walk.step(0.15, -0.3, DT)
    np.testing.assert_allclose(walk._offsets, 0, atol=1e-4)


def test_a_stop_eases_the_policy_trims_down_with_the_stride():
    trimmed, plain = Guide(0.5), Guide(0.5)
    trim = np.array([0, 0, 1, 0, 0, -1] * 2, dtype=float)
    shares = []
    for i in range(210):
        forward = SPEED_LIMIT if i < 150 else 0
        with_trim, _ = trimmed.step(0.5 * PITCH + trim, forward, 0, DT)
        without, _ = plain.step(0.5 * PITCH, forward, 0, DT)
        shares.append(abs((with_trim - without) * REACH)[5])
    assert shares[150] == pytest.approx(0.020) and shares[-1] == pytest.approx(0.002)
    assert np.abs(np.diff(shares[150:])).max() < 0.004


def test_cruise_command_reaches_filter_and_resets_at_home():
    kwargs = settings("locomote")
    bias = Robot.initial_action_bias(kwargs)
    np.testing.assert_allclose(bias, PITCH * 0.7)
    with Robot(**kwargs) as env:
        env.reset(seed=3042)
        walk, filtered, targets = Walk(), None, []
        delay = env._actuation_delay_k
        assert 0 < delay < env.frame_skip
        for _ in range(24):
            forward, _, yaw = map(float, env._command_state.physical)
            target = np.clip(walk.step(forward, yaw, env.dt)[0], -REACH, REACH)
            filtered = target if filtered is None else filtered + env._action_filter_alpha * (target - filtered)
            targets.append(filtered)
            env.step(bias)
            # The step ends part-way up the ramp between the last two targets, short of it by the servo delay.
            share = (env.frame_skip - delay) / env.frame_skip
            start = targets[-2] if len(targets) > 1 else filtered
            np.testing.assert_allclose(env.data.ctrl, start + share * (filtered - start), atol=1e-9)
        assert np.max(np.abs(filtered)) > 0.01
        # A new episode forgets the walk, and a stationary request never starts one.
        env.reset(seed=3042)
        env.set_direction(0.2, 0)
        for _ in range(3):
            env.step(bias)
            np.testing.assert_array_equal(env.data.ctrl, ZERO)


def test_a_new_policy_starts_where_training_noise_barely_shortens_the_stride():
    """Started exactly at a full stride, noise could only shorten it: 8% on average, and training learned to."""
    config = load_stage_config(MODEL, "locomote")
    bias = Robot.initial_action_bias(config["env_kwargs"])
    std = np.exp(config["ppo_kwargs"]["policy_kwargs"]["log_std_init"])
    guide, rng, sizes = Guide(config["env_kwargs"]["reference_drive"]), np.random.default_rng(0), []
    for _ in range(4000):
        guide.step(bias + std * rng.normal(size=12), SPEED_LIMIT, 0, DT)
        sizes.append(guide._size)
    assert np.mean(sizes) > 0.995
    # The margin adds no trim of its own: the start walks exactly like a full drive.
    full, start = Guide(0.5), Guide(0.5)
    for _ in range(100):
        np.testing.assert_allclose(
            start.step(bias, SPEED_LIMIT, 0.1, DT)[0], full.step(PITCH * 0.5, SPEED_LIMIT, 0.1, DT)[0], atol=1e-12
        )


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


def test_guided_walk_refuses_a_missing_delay_line_and_accepts_a_zero_one():
    kwargs = {**settings("locomote"), "actuation_delay_eval_s": None}
    with pytest.raises(ValueError, match="actuation_delay_range_s"):
        Robot(**{**kwargs, "actuation_delay_range_s": None})
    with Robot(**{**kwargs, "actuation_delay_range_s": (0.0, 0.0)}) as env:
        env.reset(seed=3042)
        env.step(PITCH * 0.5)


def test_stride_matches_the_tuned_walk_on_a_turn():
    # Values from the separate script the gait was tuned with, at the earlier 1.04 s stride (22 Dec 2026). A foot's path
    # depends on the distance and turn per stride, so the same path at today's stride time is proportionally faster.
    # A turn while the left fore foot is in the air covers the arc, the swing and the body motion together.
    quicker = 1.04 / PERIOD
    expected = [
        [0.111904399643, 0.362068571299, 0.197439678877],
        [-0.036723699651, 0.018194709488, 0.018049904254],
        [0.094844046523, -0.118510227081, -0.061306961120],
        [0.052372365386, 0.217764053310, -0.049172097187],
    ]
    np.testing.assert_allclose(stride(0.3, 0.2 * quicker, -0.3 * quicker).reshape(4, 3), expected, atol=1e-11, rtol=0)
    # The feet are driven a little slower than the request. Contact makes up the difference.
    walk = Walk()
    for _ in range(300):
        phase = walk.phase
        target, _ = walk.step(0.2, -0.3, DT)
    np.testing.assert_allclose(target, stride(phase, 0.2 * 0.9739, -0.3), atol=1e-12)


def test_cruise_stiffness_preserves_each_draw_and_resets_without_compounding(monkeypatch):
    from environments.triceratops_horridus.base_env import TriceratopsHorridusEnv

    step = TriceratopsHorridusEnv._step_body
    full = 235 / 150
    seen = []

    def observe_step(env, action):
        scale = env.model.actuator_gainprm[0, 0] / gain[0, 0]
        np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], gain[:, 0] * scale)
        np.testing.assert_allclose(env.model.actuator_biasprm[:, 1], bias[:, 1] * scale)
        np.testing.assert_array_equal(env.model.actuator_biasprm[:, 2], bias[:, 2])
        np.testing.assert_array_equal(env.model.actuator_forcerange, limits)
        seen.append(scale)
        return step(env, action)

    monkeypatch.setattr(TriceratopsHorridusEnv, "_step_body", observe_step)
    with Robot(**settings("locomote")) as env:
        for seed in (3042, 3043):
            env.reset(seed=seed)
            env.set_direction(0, SPEED_LIMIT)
            gain = env.model.actuator_gainprm.copy()
            bias = env.model.actuator_biasprm.copy()
            limits = env.model.actuator_forcerange.copy()
            assert np.all((gain[:, 0] >= 135) & (gain[:, 0] <= 165))
            seen.clear()
            for drive in [0.5] * 20 + [0, 0.25, 0.5, 1.0]:
                env.step(PITCH * drive)
                np.testing.assert_array_equal(env.model.actuator_gainprm, gain)
                np.testing.assert_array_equal(env.model.actuator_biasprm, bias)
            assert 1 < seen[0] < 1.05 and np.all(np.diff(seen[:20]) >= 0)
            np.testing.assert_allclose(seen[19:], [full, 1, (1 + full) / 2, full, full])
            env.set_direction(0, 0)
            for _ in range(50):
                env.step(ZERO)
            np.testing.assert_allclose(seen[24], full)
            assert np.all(np.diff(seen[24:]) <= 1e-12) and seen[-1] == 1
