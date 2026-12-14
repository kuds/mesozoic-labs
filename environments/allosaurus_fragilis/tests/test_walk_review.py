"""Independent velocity and course checks on the live Allosaurus task."""

import json

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts.review_walk import (
    MODEL,
    _reference,
    _stage,
    _startup,
    _write,
    roll_scripted,
)
from environments.shared.command_tracking_panel import CommandPanelPlan, roll_command_panel
from environments.shared.metrics import LocomotionMetrics
from environments.shared.species_registry import env_class


def test_report_compares_stand_rules_without_replacing_the_active_verdict(tmp_path):
    stage = _stage("zero")
    stage["curriculum_kwargs"].update(min_cruise_episodes=1, min_stand_episodes=1)
    # Action zero stands since physics r3 (configs/plant_versions.toml note 28);
    # a constant +1 drives every servo to its upper joint limit and falls.
    collapse = np.ones(10, dtype=np.float32)
    rollout = roll_command_panel(MODEL, stage, predict=lambda obs: collapse, keep_steps=True)
    _write(tmp_path, stage, "collapse", rollout, compare_original_stand=True)
    report = json.loads((tmp_path / "collapse.json").read_text())
    active, original = report["gate"], report["original_stand_comparison"]
    assert not active["passed"] and not original["passed"]
    assert active["families"][0] == original["families"][0]
    # The collapsing control falls before floor metrics can be measured.
    assert active["families"][1]["criterion_failures"]["max_stand_displacement_m"] == 1
    assert "max_stand_displacement_m" not in original["families"][1]["criterion_failures"]
    # The summary must use the same stop measurements as the active verdict.
    families = report["summary"]["families"]
    for metric in ("window_displacement_m", "all_limb_support_fraction", "touchdown_rate"):
        assert families["stand"]["gait"][metric] == {"mean": None, "unmeasured": 1}
        assert metric not in families["cruise"]["gait"]


def test_late_acquisition_despite_correct_heading():
    stage = _stage("matched")
    stage["env_kwargs"]["max_episode_steps"] = 500
    plan = CommandPanelPlan(profile="walk", seed_start=3042, seeds=(3042,), families=("cruise",), scanned=1)
    panel = roll_scripted(stage, _reference, plan=plan, keep_steps=True)
    episode = panel.episodes[0]
    timing, series = _startup(episode, panel.steps[0])
    assert not episode.first_event_settled
    assert timing["deadline_s"] == pytest.approx(2.31)
    assert timing["peak_heading_error_rad"] < episode.measurement.tolerance("heading_tolerance")
    assert timing["peak_yaw_rate_error_rad_s"] < episode.measurement.tolerance("yaw_rate_tolerance")
    assert timing["velocity_error_at_deadline_mps"] > episode.measurement.tolerance("velocity_tolerance")
    assert 2.6 < timing["centred_stride_in_band_s"] < 2.8
    assert 3.3 < timing["trailing_forward_in_band_s"] < timing["first_good_sample_s"]
    assert 3.4 < timing["first_good_sample_s"] < 3.6
    assert timing["first_dwell_start_s"] > timing["deadline_s"]
    # Before the window fills the mean only reads observed steps.
    for end in (1, 130, 131, 132, 231):
        assert series["trailing_v_x"][end - 1] == pytest.approx(series["actual_v_x"][max(0, end - 131) : end].mean())


def test_supported_live_crossing_counts_once_and_cannot_mask_later_fall():
    with env_class(MODEL)(**_stage("configured")["env_kwargs"]) as env:
        env.reset(seed=3042)
        metrics = LocomotionMetrics(dt=env.dt, success_keys=env.SUCCESS_KEYS)
        course = env._course_direction_2d()
        line = env.COURSE_LENGTH_M - env.COURSE_TOLERANCE_M
        assert line == pytest.approx(7.65)
        # Translation on a flat floor preserves the contact geometry. Crossing
        # the same line without load must leave the event available.
        z = env.data.qpos[2]
        env.data.qpos[:2] = env._initial_pos_2d + (line + 0.01) * course
        env.data.qpos[2] += 0.15
        mujoco.mj_forward(env.model, env.data)
        assert "success" not in env._is_terminated()[1]
        env.data.qpos[2] = z
        zero = np.zeros(env.model.nu, np.float32)
        for offset, expected in ((-0.01, 0), (0.01, 1), (0.02, 0)):
            env.data.qpos[:2] = env._initial_pos_2d + (line + offset) * course
            mujoco.mj_forward(env.model, env.data)
            _, reward, terminated, truncated, info = env.step(zero)
            metrics.record_step(info, reward)
            assert not terminated and not truncated
            assert info["course_complete"] == expected
        # Now make it fall: action zero stands since physics r3
        # (configs/plant_versions.toml note 28), and a constant +1 drives every
        # servo to its upper joint limit.
        collapse = np.ones(env.model.nu, np.float32)
        for _ in range(200):
            _, reward, terminated, truncated, info = env.step(collapse)
            metrics.record_step(info, reward)
            assert info["course_complete"] == 0
            if terminated:
                break
        assert terminated and not truncated
        assert info["termination_reason"] in {"fallen", "excessive_tilt", "body_contact"}
        assert not info["is_success"] and reward < 0
        report = metrics.compute()
        assert report["total_successes"] == 1
        assert report["success_rate"] == 0
