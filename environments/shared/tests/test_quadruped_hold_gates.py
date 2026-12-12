"""Every quadruped hold needs loaded feet and completed episodes, even at high reward."""

from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.gate_schema import FLOOR_TRUTH_STANCE_GATE_KINDS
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


@pytest.mark.parametrize("model_id", QUADRUPEDS, ids=str)
def test_near_full_length_and_high_return_never_certify_a_quadruped_hold(model_id):
    """Three 950/1000 panels used to advance both reward-gated quadrupeds with zero completed episodes."""
    stage = load_stage_config(model_id, "hold")
    gate = stage["curriculum_kwargs"]
    assert gate["gate_kind"] in FLOOR_TRUTH_STANCE_GATE_KINDS
    assert gate["min_eval_episodes"] == 40 and gate["min_full_horizon_fraction"] == 0.95
    assert gate["min_foot_load_share"] > 0 and gate["min_all_feet_support"] >= 0.98
    manager = CurriculumManager(model_id, stage_thresholds=thresholds_from_configs({1: stage}))
    horizon = stage["env_kwargs"]["max_episode_steps"]
    for length in (int(0.95 * horizon), horizon):
        for _ in range(3):
            assert not manager.should_advance([gate["min_avg_reward"]] * 40, [length] * 40)


def _record_hold(model_id, stage, knee):
    """Reproduce the calibration control or a quiet but underloaded stance on the same reset."""
    with build_env(model_id, "hold") as env:
        action = np.zeros(env.action_space.shape, dtype=np.float64)
        action[env.model.actuator("fr_knee_act").id] = knee
        dt = env.dt
    kwargs = stage["env_kwargs"]
    panel = run_panel(
        model_id,
        predict=lambda _obs: action,
        episodes=1,
        seed=3042,
        settle_steps=stage["curriculum_kwargs"]["settle_steps"],
        horizon=kwargs["max_episode_steps"],
        env_kwargs=kwargs,
        control_dt=dt,
        floor_truth=True,
        spawn_yaw=SpawnYaw(-90.0, whole_scene=True),
    )
    return panel["stance_metrics"][0]


@pytest.fixture(scope="module", params=[BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS], ids=str)
def hold(request):
    model_id = request.param
    stage = load_stage_config(model_id, "hold")
    gate = stage["curriculum_kwargs"]
    assert gate["gate_kind"] == STANCE_HEADING_GATE_KIND
    thresholds = StanceV2Thresholds.from_curriculum(gate)
    horizon = stage["env_kwargs"]["max_episode_steps"]
    clean = _record_hold(model_id, stage, 0.0)
    assert classify_stance_episode(clean, thresholds, horizon=horizon) == ()
    return model_id, stage, thresholds, horizon, clean


def test_four_grounded_feet_can_hide_one_underloaded_leg(hold):
    model_id, stage, thresholds, horizon, clean = hold
    knee = -0.2 if model_id == BRACHIOSAURUS_ALTITHORAX else -0.02
    tilted = _record_hold(model_id, stage, knee)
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


def test_leg_load_alone_cannot_substitute_for_registered_foot_support(hold):
    _, _, thresholds, horizon, clean = hold
    no_foot_support = replace(clean, min_support_geom_coverage=0.0)
    failures = classify_stance_episode(no_foot_support, thresholds, horizon=horizon)
    assert {reason_key(reason) for reason in failures} == {"min_support_geom_coverage"}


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
        assert (result.clean_lcb >= thresholds.min_clean_stance_lcb) == (completed >= 37)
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
