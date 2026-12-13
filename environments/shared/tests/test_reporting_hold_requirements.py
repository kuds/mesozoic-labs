"""Hold requirements match the active stage, including reduced panels used by training smoke tests."""

from copy import deepcopy

import pytest

from environments.shared.config import load_all_stages, load_stage_config
from environments.shared.constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from environments.shared.curriculum.stance_gate_v2 import EPISODE_CRITERION_KEYS, StanceV2Thresholds
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.model_id import ModelId
from environments.shared.reporting.hold_requirements import (
    format_hold_metric,
    hold_metric_label,
    render_hold_requirements,
)
from environments.shared.species_names import model_ids


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
def test_hold_requirements_follow_declared_criteria_only(model_id):
    stages = load_all_stages(model_id)
    before = deepcopy(stages)
    for config in stages.values():
        text = render_hold_requirements(config)
        if config["name"] != "hold":
            assert text == ""
            continue
        limits = StanceV2Thresholds.from_curriculum(config["curriculum_kwargs"])
        assert f"{config['env_kwargs']['max_episode_steps']} steps ({limits.settle_steps} settling steps)" in text
        assert "≥ 37/40 clean" in text
        assert "240 policy episodes per grid" in text
        assert ", ".join(f"{yaw:g}°" for yaw in HEADING_GRID_DEG) in text
        assert f"{HANDOFF_SELECTION_SEED_START}–{HANDOFF_SELECTION_SEED_START + 39}" in text
        assert f"{PUBLICATION_SEED_START}–{PUBLICATION_SEED_START + 39}" in text
        episode = text.split("A clean episode")[1]
        declared = limits.declared()
        active = declared.keys() & set(EPISODE_CRITERION_KEYS)
        assert episode.count("≥") + episode.count("≤") == len(active)
        for key in active:
            symbol = "≥" if key.startswith("min_") else "≤"
            assert f"{hold_metric_label(key)} {symbol} {format_hold_metric(key, declared[key])}" in episode
        assert f"mean reward ≥ {limits.min_avg_reward:g}" in text
        assert ("zero-action reference" in text) == limits.declares_statue_criteria()
        assert ("episodes with a hop or fall" in text) == (limits.max_hop_or_fall_episodes is not None)
        assert "required_consecutive" not in text
    assert stages == before


@pytest.fixture
def hold():
    return deepcopy(load_stage_config(ModelId("triceratops_horridus", "anatomical"), "hold"))


def test_limits_and_clean_count_respond_to_configuration(hold):
    hold["curriculum_kwargs"].update(min_eval_episodes=20, min_clean_stance_lcb=0.60, max_window_displacement_m=0.0008)
    text = render_hold_requirements(hold)
    assert "120 policy episodes" in text and "2042–2061" in text and "3042–3061" in text
    assert "(LCB95) ≥ 0.6 (≥ 17/20 clean)" in text
    assert "net drift ≤ 0.80 mm" in text
    assert "all-feet support ≥ 98.00%" in text and "foot load share ≥ 16.00%" in text
    assert "mean pad/toe coverage ≥ 40.00%" in text and "sole tilt" not in text


def test_short_diagnostic_panel_is_identified_as_insufficient(hold):
    hold["curriculum_kwargs"]["stance_report_episodes"] = 1
    text = render_hold_requirements(hold)
    assert "6 policy episodes" in text and "unattainable" in text and "at least 40" in text
    assert "37/40" not in text and "2/1 clean" not in text
    hold["curriculum_kwargs"]["stance_report_episodes"] = 0
    assert "disabled" in render_hold_requirements(hold)


def test_no_gate_or_legacy_gate_has_no_heading_plan():
    assert render_hold_requirements({}) == ""
    assert render_hold_requirements({"curriculum_kwargs": {"gate_kind": "hold_quality/v2"}}) == ""
