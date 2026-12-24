"""Every quadruped hold needs loaded feet and completed episodes, even at high reward."""

from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.manager import CurriculumManager, thresholds_from_configs
from environments.shared.curriculum.stance_gate_v2 import (
    StanceV2Thresholds,
    classify_stance_episode,
    evaluate_stance_v2_gate,
    reason_key,
)
from environments.shared.curriculum.stance_heading_gate import (
    HEADING_GRID_DEG,
    STANCE_HEADING_GATE_KIND,
    HeadingEpisode,
    evaluate_stance_heading_gate,
)
from environments.shared.model_id import ModelId
from environments.shared.reporting.stance_report import SpawnYaw, run_panel
from environments.shared.species_names import model_entry, model_ids

QUADRUPEDS = [mid for mid in model_ids() if model_entry(mid)["gait"] == "Quadrupedal"]
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
ADULT_TRICERATOPS = ModelId("triceratops_horridus", "anatomical")
ROBOT_TRICERATOPS = ModelId("triceratops_horridus", "robot")
KNEE_CONTROLS = {BRACHIOSAURUS_ALTITHORAX: -0.2, DIBOTHROSUCHUS_ELAPHROS: -0.02}


@pytest.mark.parametrize("model_id", QUADRUPEDS, ids=str)
def test_near_full_length_and_high_return_never_certify_a_quadruped_hold(model_id):
    """Three 950/1000 panels used to advance both reward-gated quadrupeds with zero completed episodes."""
    stage = load_stage_config(model_id, "hold")
    gate = stage["curriculum_kwargs"]
    assert gate["gate_kind"] == STANCE_HEADING_GATE_KIND
    assert gate["min_clean_hold_lcb"] == 0.80
    assert gate["max_foot_contact_fraction"] == 0.02
    assert gate["max_phantom_support_fraction"] == 0.05
    assert gate["max_nonfoot_load_fraction"] == 0.02
    assert gate["max_episode_yaw_change_deg"] == 25.0
    assert gate["min_eval_episodes"] == 40 and gate["min_full_horizon_fraction"] == 0.95
    assert gate["min_foot_load_share"] > 0 and gate["min_all_feet_support"] >= 0.98
    manager = CurriculumManager(model_id, stage_thresholds=thresholds_from_configs({1: stage}))
    horizon = stage["env_kwargs"]["max_episode_steps"]
    for length in (int(0.95 * horizon), horizon):
        for _ in range(3):
            assert not manager.should_advance([gate["min_avg_reward"]] * 40, [length] * 40)


def _record_hold(model_id, stage, *, commands=None, seed=3042, yaw=-90.0, pulse_start_s=None):
    """Hold a command or pulse it for one second with 100 ms ramps, timed from the end of settling."""
    with build_env(model_id, "hold") as env:
        action = np.zeros(env.action_space.shape, dtype=np.float64)
        for actuator, command in (commands or {}).items():
            action[env.model.actuator(actuator).id] = command
        dt = env.dt
    kwargs = stage["env_kwargs"]
    settle = stage["curriculum_kwargs"]["settle_steps"]
    scale = np.ones(kwargs["max_episode_steps"])
    if pulse_start_s is not None:
        t = (np.arange(len(scale)) - settle) * dt - pulse_start_s
        scale = np.interp(t, [-0.1, 0.0, 1.0, 1.1], [0.0, 1.0, 1.0, 0.0])
    actions = iter(scale[:, None] * action)
    panel = run_panel(
        model_id,
        predict=lambda _obs: next(actions),
        episodes=1,
        seed=seed,
        settle_steps=settle,
        horizon=kwargs["max_episode_steps"],
        env_kwargs=kwargs,
        control_dt=dt,
        floor_truth=True,
        spawn_yaw=SpawnYaw(yaw, whole_scene=True),
    )
    return panel["stance_metrics"][0], panel["episodes"][0]["quadruped_hold"]


@pytest.fixture(scope="module", params=QUADRUPEDS, ids=str)
def hold(request):
    model_id = request.param
    stage = load_stage_config(model_id, "hold")
    gate = stage["curriculum_kwargs"]
    assert gate["gate_kind"] == STANCE_HEADING_GATE_KIND
    thresholds = StanceV2Thresholds.from_curriculum(gate)
    horizon = stage["env_kwargs"]["max_episode_steps"]
    clean, _ = _record_hold(model_id, stage)
    assert classify_stance_episode(clean, thresholds, horizon=horizon) == ()
    return model_id, stage, thresholds, horizon, clean


@pytest.mark.parametrize("hold", list(KNEE_CONTROLS), indirect=True, ids=str)
def test_four_grounded_feet_can_hide_one_underloaded_leg(hold):
    model_id, stage, thresholds, horizon, clean = hold
    tilted, _ = _record_hold(model_id, stage, commands={"fr_knee_act": KNEE_CONTROLS[model_id]})
    assert tilted.length == horizon and tilted.reward > 0.99 * clean.reward
    assert tilted.all_feet_support == 1.0 and tilted.touchdown_rate == 0.0
    assert tilted.min_foot_load_share < thresholds.min_foot_load_share
    failures = classify_stance_episode(tilted, thresholds, horizon=horizon)
    expected = {"min_foot_load_share"}
    if model_id == DIBOTHROSUCHUS_ELAPHROS:
        # The lightly loaded box pad also carries its remaining load near its edge.
        assert tilted.max_sole_cop_fore_aft > 0.95
        expected.add("max_sole_cop_fore_aft")
    assert {reason_key(reason) for reason in failures} == expected


@pytest.mark.parametrize("hold", list(KNEE_CONTROLS), indirect=True, ids=str)
def test_knee_pulse_exposes_uneven_load_while_all_four_feet_stay_down(hold):
    model_id, stage, thresholds, horizon, _ = hold
    row, diag = _record_hold(model_id, stage, commands={"fr_knee_act": KNEE_CONTROLS[model_id]}, pulse_start_s=2.0)
    assert classify_stance_episode(row, thresholds, horizon=horizon) == ()
    assert row.all_feet_support == 1.0
    assert 0.05 < diag["foot_load_share_sliding_min"] < 0.07
    assert diag["foot_load_share_sliding_min"] < thresholds.min_foot_load_share < row.min_foot_load_share
    assert diag["lightest_foot_start_s"] == pytest.approx(2.0, abs=0.05)
    assert diag["front_load_imbalance_sliding_max"] > 0.50
    if model_id == BRACHIOSAURUS_ALTITHORAX:
        # Opposite diagonals compensate, masking the imbalance in side totals.
        assert diag["lightest_foot_sliding"] == "rl"
        assert diag["fr_lightest_window_share"] + diag["rr_lightest_window_share"] == pytest.approx(0.50, abs=0.01)
        assert diag["rear_load_imbalance_sliding_max"] > 0.70
        assert "sole_cop_fore_aft_sliding_max" not in diag
    else:
        assert diag["lightest_foot_sliding"] == diag["worst_sole_sliding"] == "fr"
        assert diag["rear_load_imbalance_sliding_max"] < 0.25
        assert row.max_sole_cop_fore_aft < thresholds.max_sole_cop_fore_aft
        assert diag["sole_cop_fore_aft_sliding_max"] > 0.95
        assert diag["worst_sole_start_s"] == pytest.approx(2.0, abs=0.10)
        # An unloaded step also scores 1. Here the pad actually bears load at the edge.
        assert diag["worst_sole_loaded_fraction"] == 1.0
        assert diag["worst_sole_signed_cop_fore_aft"] < -0.95


@pytest.mark.parametrize("hold", [ADULT_TRICERATOPS], indirect=True, ids=str)
def test_adult_underload_straddles_two_fixed_blocks(hold):
    model_id, stage, thresholds, horizon, _ = hold
    row, diag = _record_hold(
        model_id, stage, commands={"right_fore_elbow_torque": 0.35}, seed=3083, yaw=90.0, pulse_start_s=2.5
    )
    assert classify_stance_episode(row, thresholds, horizon=horizon) == ()
    assert row.min_foot_load_share_windowed > thresholds.min_foot_load_share
    assert diag["foot_load_share_sliding_min"] == pytest.approx(0.122, abs=0.005)
    assert diag["lightest_foot_sliding"] == "rl"
    assert diag["lightest_foot_start_s"] == pytest.approx(2.5, abs=0.05)


@pytest.mark.parametrize("hold", [ROBOT_TRICERATOPS], indirect=True, ids=str)
def test_guided_robot_can_open_below_the_whole_hold_minimum_without_failing(hold):
    model_id, stage, thresholds, horizon, _ = hold
    row, diag = _record_hold(model_id, stage, seed=3069, yaw=0.0)
    assert classify_stance_episode(row, thresholds, horizon=horizon) == ()
    assert diag["foot_load_share_sliding_min"] < thresholds.min_foot_load_share < row.min_foot_load_share
    assert diag["lightest_foot_sliding"] == "rl"
    assert diag["lightest_foot_start_s"] == 0.0
    assert "sole_cop_fore_aft_sliding_max" not in diag


@pytest.mark.parametrize("hold", [ADULT_TRICERATOPS], indirect=True, ids=str)
def test_adult_can_keep_full_leg_load_on_just_one_of_three_pads(hold):
    """A quiet wrist command exposes a foot imbalance missed by the former 0° check."""
    _, stage, thresholds, horizon, _ = hold
    row, _ = _record_hold(ADULT_TRICERATOPS, stage, commands={"right_fore_carpus_torque": -0.19}, yaw=0.0)
    assert row.length == horizon and row.reward > 1490
    assert row.all_feet_support == 1 and row.min_foot_load_share > 0.21
    assert row.min_support_geom_coverage == pytest.approx(1 / 3)
    assert sorted(row.support_geom_duty[:3]) == [0.0, 0.0, 1.0]
    failures = classify_stance_episode(row, thresholds, horizon=horizon)
    assert [reason_key(reason) for reason in failures] == ["min_support_geom_coverage"]


@pytest.mark.parametrize("hold", [ADULT_TRICERATOPS], indirect=True, ids=str)
def test_adult_can_clear_the_drift_limit_at_zero_and_exceed_it_on_a_diagonal(hold):
    """MuJoCo aligns the adult's friction pyramid to the world even on level ground."""
    model_id, stage, thresholds, horizon, _ = hold
    commands = {}
    for side in ("left", "right"):
        commands[f"{side}_fore_shoulder_abduction_torque"] = 0.44
        commands[f"{side}_fore_shoulder_pitch_torque"] = 0.80
        commands[f"{side}_fore_carpus_torque"] = 0.74

    for yaw, expected in ((0.0, []), (45.0, ["max_window_displacement_m"])):
        row, _ = _record_hold(model_id, stage, commands=commands, seed=3045, yaw=yaw)
        assert row.length == horizon and row.all_feet_support == 1
        failures = classify_stance_episode(row, thresholds, horizon=horizon)
        assert [reason_key(reason) for reason in failures] == expected


@pytest.mark.parametrize("hold", [mid for mid in QUADRUPEDS if mid.embodiment == "anatomical"], indirect=True, ids=str)
def test_leg_load_alone_cannot_substitute_for_registered_foot_support(hold):
    _, _, thresholds, horizon, clean = hold
    no_foot_support = replace(clean, min_support_geom_coverage=0.0)
    failures = classify_stance_episode(no_foot_support, thresholds, horizon=horizon)
    assert {reason_key(reason) for reason in failures} == {"min_support_geom_coverage"}


@pytest.mark.parametrize("hold", [BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS], indirect=True, ids=str)
def test_tilt_or_edge_loading_is_measured_on_the_applicable_foot_shape(hold):
    model_id, _, thresholds, horizon, clean = hold
    if model_id == BRACHIOSAURUS_ALTITHORAX:
        assert thresholds.max_sole_corner_lift_m is None and thresholds.max_sole_cop_fore_aft is None
        defects = {"max_sole_tilt_excess_deg": 11.0}
    else:
        defects = {"max_sole_corner_lift_m": 0.006, "max_sole_cop_fore_aft": 0.90}
    for metric, value in defects.items():
        bad = replace(clean, **{metric: value})
        failures = classify_stance_episode(bad, thresholds, horizon=horizon)
        assert {reason_key(reason) for reason in failures} == {metric}


def test_horizon_fraction_is_independent_of_the_clean_episode_bound(hold):
    """37 clean episodes clear the confidence bound, but at least 38 must reach the horizon."""
    _, _, thresholds, horizon, clean = hold
    short = replace(clean, length=950, terminated=True)
    for completed in (0, 37, 38):
        panel = [clean] * completed + [short] * (40 - completed)
        result = evaluate_stance_v2_gate(panel, thresholds, horizon=horizon)
        assert result.n_full_horizon == result.n_clean == completed
        assert (result.clean_lcb >= thresholds.min_clean_hold_lcb) == (completed >= 37)
        assert result.passed == (completed >= 38)


def test_different_failures_at_each_heading_are_counted_by_seed(hold):
    """Four different bad seeds across six otherwise passing headings leave only 36/40 clean groups."""
    _, _, thresholds, horizon, clean = hold
    underloaded = replace(clean, min_foot_load_share=0.01)
    seeds = range(3042, 3082)
    rows = [
        HeadingEpisode(seed, yaw, underloaded if index == offset < 4 else clean)
        for index, seed in enumerate(seeds)
        for offset, yaw in enumerate(HEADING_GRID_DEG)
    ]
    result = evaluate_stance_heading_gate(rows, thresholds, horizon=horizon, seeds=seeds, statue_by_heading={})
    assert len(result.per_heading) == 6 and all(single.passed for _, single in result.per_heading)
    assert result.n_clean_seeds == 36 and not result.passed
