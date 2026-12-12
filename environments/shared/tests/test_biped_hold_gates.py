"""The same physical counterexamples must fail every biped's configured hold check."""

from dataclasses import replace

import pytest

from environments.shared.config import load_stage_config
from environments.shared.curriculum.stance_gate_v2 import (
    StanceV2Thresholds,
    classify_stance_episode,
    reason_key,
    statue_reference,
)
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.species_names import model_entry, model_ids

from .test_gait_stance_metrics import statue_trace

BIPEDS = [mid for mid in model_ids() if model_entry(mid)["gait"] == "Bipedal"]


@pytest.mark.parametrize("model_id", BIPEDS, ids=str)
def test_biped_holds_require_sustained_load_on_each_foot(model_id):
    """A one-second weight shift can leave the whole episode above the 40% floor."""
    stage = load_stage_config(model_id, "hold")
    gate = stage["curriculum_kwargs"]
    assert gate["gate_kind"] == STANCE_HEADING_GATE_KIND
    thresholds = StanceV2Thresholds.from_curriculum(gate)
    horizon = stage["env_kwargs"]["max_episode_steps"]
    clean = episode_stance_metrics(statue_trace(horizon), settle_steps=thresholds.settle_steps)
    reference = statue_reference([clean] * thresholds.min_eval_episodes, horizon=horizon)

    def failures(**changes):
        row = replace(clean, **changes)
        reasons = classify_stance_episode(row, thresholds, horizon=horizon, statue=reference)
        return {reason_key(reason) for reason in reasons}

    assert not failures()
    assert failures(min_foot_load_share_windowed=0.34) == {"min_foot_load_share_windowed"}
    assert "min_foot_load_share" in failures(min_foot_load_share=0.39, min_foot_load_share_windowed=0.39)
    assert failures(foot_on_foot_fraction=0.03) == {"max_foot_contact_fraction"}
    assert failures(phantom_support_fraction=0.06) == {"max_phantom_support_fraction"}
    assert failures(all_feet_support=0.97) == {"min_all_feet_support"}
    assert failures(settle_peak_floor_force_bw=thresholds.max_settle_peak_floor_force_bw + 0.01) == {
        "max_settle_peak_floor_force_bw"
    }
