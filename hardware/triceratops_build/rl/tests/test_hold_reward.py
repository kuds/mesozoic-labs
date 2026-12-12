"""Physical and pure checks for the opt-in stationary reward and initial curriculum."""

import numpy as np
import pytest

from hardware.triceratops_build.rl.trike_env import HOLD_WEIGHTS, MODELS, TrikeEnv, TrikeEnvConfig, reward_terms
from hardware.triceratops_build.validation60.train_hold import ARMS, settings

ZERO = np.zeros(12)
BIASED = np.array([0, 0, 1, 0, 0, -1, 0, 0, -1, 0, 0, 1])
FORE128 = str(MODELS["trike60_C_closed_capsule_fore128"])


def config(arm="shaped", **overrides):
    data, _, _ = settings(arm)
    return TrikeEnvConfig.from_dict(dict(data, model_path=FORE128)).replace(**overrides)


def costs(**changes):
    args = dict(
        v_fwd=0,
        v_cmd=0,
        v_lat=0,
        yaw_rate=0,
        yaw_err=0,
        grav_b=[0, 0, -1],
        z=0.3,
        z_nominal=0.3,
        mean_power=0,
        action=ZERO,
        prev_action=ZERO,
        slip=0,
        contact=np.ones(4),
        heat_index=0.5,
        late_scale=0,
        hold_load_share=0.05,
        hold_drift_m=0.0025,
        hold_spin_sq=0.25,
    )
    return reward_terms(config(), **dict(args, **changes))


def test_objectives_are_independent_and_opt_in():
    assert not set(TrikeEnvConfig().to_dict()).intersection((*HOLD_WEIGHTS, "hold_curriculum"))
    control = config("original").to_dict()
    for arm in ARMS:
        cfg = config(arm)
        assert cfg == TrikeEnvConfig.from_dict(cfg.to_dict())
        assert {k: v for k, v in cfg.to_dict().items() if k not in HOLD_WEIGHTS} == control
    assert [settings(arm)[1:] for arm in ARMS] == [(0, 0)] * 3 + [(80, 0), (0, 8), (80, 8)]
    assert set(config("support").to_dict()) - set(control) == {"w_hold_support"}
    for invalid in (-0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="Hold weights"):
            TrikeEnv(config(w_hold_support=invalid))


def test_support_and_drift_have_deadbands_and_torque_hands_off_to_heat():
    scores = costs()
    assert scores["r_hold_support"] == pytest.approx(-0.025)
    assert scores["r_hold_drift"] == pytest.approx(-0.0125)
    assert scores["r_hold_torque"] == pytest.approx(-0.01)
    assert scores["r_hold_spin"] == pytest.approx(-0.05)
    assert costs(hold_load_share=0)["r_hold_support"] == -0.1
    assert costs(hold_load_share=0.1)["r_hold_support"] == 0
    assert costs(hold_drift_m=0.001)["r_hold_drift"] == 0
    assert costs(hold_drift_m=0.5)["r_hold_drift"] == -0.05
    assert costs(late_scale=1)["r_hold_torque"] == 0
    assert costs(late_scale=1)["r_heat"] == -0.15
    for kwargs in (dict(hold_load_share=None), dict(v_cmd=0.001), dict(yaw_rate_cmd=-0.01)):
        assert all(v == 0 for k, v in costs(**kwargs).items() if k.startswith("r_hold_"))


def test_randomization_then_pushes_only_at_reset():
    e = TrikeEnv(config(push_prob=1.0))
    try:
        results = []
        for scale in (0, 0.25, 0.75, 1):
            e.set_terrain_scale(scale)
            _, info = e.reset(seed=411)
            results.append((info, e.data.qpos.copy(), e.model.body_mass.copy()))
        nominal, randomized, half, full = results
        assert not nominal[0]["domain_randomization"] and randomized[0]["domain_randomization"]
        assert nominal[0]["push_time_s"] is randomized[0]["push_time_s"] is None
        assert half[0]["push_dv"] != 0 and full[0]["push_dv"] == 2 * half[0]["push_dv"]
        for i in (1, 2):
            assert not np.array_equal(nominal[i], randomized[i])
            np.testing.assert_array_equal(randomized[i], full[i])
    finally:
        e.close()


def test_unloaded_foot_is_penalized_without_observation_or_dynamics_changes():
    a, b = [TrikeEnv(config(arm, push_prob=0)) for arm in ("original", "support")]
    try:
        for e in (a, b):
            e.set_terrain_scale(0)
            obs, _ = e.reset(seed=600)
            assert obs.shape == (57,)
            assert "foot_load_over_weight" not in e.obs_slots(obs)
        for i in range(65):
            old, reward, *_ = a.step(BIASED)
            new, shaped, _, _, info = b.step(BIASED)
            np.testing.assert_array_equal(old, new)
            assert shaped - reward == pytest.approx(info["r_hold_support"])
            if i < 25:
                assert shaped == reward
        assert b.data.sensordata[b._touch_adr].min() < 1
        assert info["r_hold_support"] == pytest.approx(-0.1)
        b.reset(seed=600)
        assert b.step(ZERO)[-1]["r_hold_support"] == 0 and b._hold_xy is None
    finally:
        a.close()
        b.close()


def test_walking_and_pivot_commands_clear_the_position_reference():
    e = TrikeEnv(config(command_mode="heading", cmd_turn_in_place=True, push_prob=0, heading_drift_rw=0))
    try:
        e.reset(seed=600, options={"command_target": (0, 0)})
        for _ in range(26):
            e.step(ZERO)
        assert e._hold_xy is not None
        for heading, speed in ((0.5, 0), (0, 0.1)):
            e.set_command_target(heading, speed)
            *_, info = e.step(ZERO)
            assert e._hold_xy is None and e._hold_steps == 0
            assert all(v == 0 for k, v in info.items() if k.startswith("r_hold_"))
        e.set_command_target(0, 0)
        for _ in range(25):
            e.step(ZERO)
        assert e._hold_xy is None
        anchor = e.data.xpos[e._chassis, :2].copy()
        e.step(ZERO)
        np.testing.assert_array_equal(e._hold_xy, anchor)
    finally:
        e.close()


def test_stress_condition_changes_only_the_push_distribution():
    for arm in ARMS:
        cfg, *loss = settings(arm)
        stress, *other_loss = settings(arm, stress=True)
        assert stress == dict(cfg, push_prob=1.0, push_dv_max_mps=0.26)
        assert loss == other_loss


def test_zero_push_curriculum_still_schedules_nominal_starts():
    from train import rough

    assert rough(config(push_prob=0))
    assert not rough(config(push_prob=0, hold_curriculum=False))
