"""Allosaurus hold diagnostics and the migration from touch duty to measured floor loads."""

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts.audit_hold import MODEL, episode
from environments.allosaurus_fragilis.scripts.audit_motion import PADS
from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.gate_schema import gate_config_view
from environments.shared.curriculum.manager import CurriculumManager, thresholds_from_configs
from environments.shared.curriculum.stance_gate import (
    StanceGateThresholds,
    evaluate_stance_gate,
    stance_panel_from_episode_duties,
)
from environments.shared.stance_diagnostics import derive_stance_info
from environments.shared.tests.stance_v1_helpers import legacy_hold_curriculum


def test_touch_counts_the_pad_and_all_three_digits_on_each_grouped_mtp():
    with build_env(MODEL, "hold", reset_noise_scale=0) as env:
        env.reset(seed=64000)
        m, d = env.model, env.data
        wrench = np.zeros(6)
        loads = np.zeros(m.ngeom)
        for index, contact in enumerate(d.contact):
            if env.floor_geom_id in contact.geom:
                geom = contact.geom2 if contact.geom1 == env.floor_geom_id else contact.geom1
                mujoco.mj_contactForce(m, d, index, wrench)
                loads[geom] += wrench[0]
        for side, touch in zip(("r", "l"), env._foot_contact_forces(), strict=True):
            geoms = [m.geom(f"{side}_{name}").id for name in PADS]
            assert np.all(m.geom_bodyid[geoms] == m.jnt_bodyid[m.joint(f"{side}_mtp").id])
            assert np.all(loads[geoms] > 0.0)
            assert touch == pytest.approx(loads[geoms].sum(), abs=1e-8)


def test_reward_and_legacy_touch_diagnostic_use_distinct_contact_thresholds(monkeypatch):
    with build_env(MODEL, "hold") as env:
        env.reset(seed=64000)
        threshold = 0.04 * env.body_mass * abs(env.model.opt.gravity[2])
        for force, expected in ((threshold, 0), (np.nextafter(threshold, np.inf), 1)):
            monkeypatch.setattr(env, "_aggregated_foot_contact_forces", lambda: (force, 0.0))
            _, info = env._get_reward_info(np.zeros(env.model.nu))
            assert info["reward_alive"] == expected
            assert bool(info["reward_posture"]) == bool(expected)
            assert info["touch_reward_unsupported_duty"] == 1 - expected
            # v1 independently re-derives duty at the shared 0.1 N threshold.
            assert derive_stance_info(info)["unsupported_duty"] == info["unsupported_duty"] == 0


def test_unilateral_support_can_sustain_both_positive_terms():
    with build_env(MODEL, "hold") as env:
        row = episode(env, "asymmetric", seed=1, settle_steps=200)
    assert row["truncated"] and not row["terminated"]
    # Physics r3's 3,000-point hold ceiling: it returns 2381.0 here (2026-12-14).
    assert row["length"] == 1000 and row["return"] > 2300
    assert row["settle"]["steps"] == 200
    steady = row["steady"]
    assert steady["steps"] == 800
    assert steady["reward_single"] > 0.8
    assert steady["alive_plus_posture_single"] > 1.99
    assert steady["max_touch_vs_leg_floor_min_N"] < 1e-6
    assert steady["v1_unsupported"] == 0


def test_touch_only_panels_advance_the_legacy_hold_but_cannot_certify_the_current_one():
    hold = load_stage_config(MODEL, "hold")
    current = CurriculumManager(MODEL, thresholds_from_configs({1: hold}))
    assert current.current_threshold.gate_kind == "hold_quality_heading/v1"
    assert current.current_threshold.min_avg_reward == 1800
    assert "hold_probe_spawn_yaw_deg" not in hold["curriculum_kwargs"]
    curriculum = legacy_hold_curriculum(MODEL)
    assert "hold_probe_spawn_yaw_deg" not in gate_config_view(curriculum)["thresholds"]
    legacy = {**hold, "curriculum_kwargs": curriculum}
    manager = CurriculumManager(MODEL, thresholds_from_configs({1: legacy}))
    gate = manager.current_threshold.stance_thresholds()
    assert gate == StanceGateThresholds(
        min_full_horizon_fraction=0.95,
        max_unsupported_duty=0.02,
        max_unsupported_duty_ucb=0.02,
        settle_steps=200,
        min_eval_episodes=40,
        min_avg_reward=1200,
        required_consecutive=3,
    )
    horizon = hold["env_kwargs"]["max_episode_steps"]
    assert horizon == 1000

    def score(full=40, duties=(0.0,) * 40, reward=1200.0):
        return stance_panel_from_episode_duties(
            episode_lengths=[horizon] * full + [horizon - 1] * (len(duties) - full),
            episode_duties=duties,
            episode_rewards=[reward] * len(duties),
            horizon=horizon,
        )

    assert evaluate_stance_gate(score(full=38), gate)[0]
    assert not evaluate_stance_gate(score(full=37), gate)[0]
    assert not evaluate_stance_gate(score(full=39, duties=[0.0] * 39), gate)[0]
    assert not evaluate_stance_gate(score(reward=1199.99), gate)[0]
    assert evaluate_stance_gate(score(duties=[0.02] * 40), gate)[0]
    assert not evaluate_stance_gate(score(duties=[0.021] * 40), gate)[0]
    wide = score(duties=[0.0, 0.0375] * 20)
    assert wide.mean_unsupported_duty < 0.02 < wide.unsupported_duty_ucb
    assert not evaluate_stance_gate(wide, gate)[0]
    for expected in (False, False, True):
        assert manager.should_advance([1200.0] * 40, [1000.0] * 40, stance_panel=score()) is expected
        assert manager.should_advance() is expected
        assert not current.should_advance([1200.0] * 40, [1000.0] * 40, stance_panel=score())


@pytest.mark.parametrize("controller", ["balance", "walk"])
def test_bilateral_trial_separates_reference_walking_from_hold_on_a_matched_start(controller):
    def score(fraction):
        with build_env(MODEL, "hold", support_conditioned_alive_fraction=fraction) as env:
            return episode(env, controller, seed=74000, settle_steps=200)

    base, trial = score(0.0), score(1.0)
    floor = load_stage_config(MODEL, "hold")["curriculum_kwargs"]["min_avg_reward"]
    assert base["length"] == trial["length"] == 1000
    assert base["return"] > floor
    assert base["steady"]["v1_unsupported"] == trial["steady"]["v1_unsupported"] == 0
    if controller == "walk":
        assert trial["return"] < floor
    else:
        assert trial["return"] > floor
        assert base["steady"]["return"] == pytest.approx(trial["steady"]["return"])
