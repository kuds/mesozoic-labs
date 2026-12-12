"""T. rex floor-truth regressions against the declared Hold gate on the live plant."""

import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds
from environments.tyrannosaurus_rex.scripts.hold_review import MODEL, measure


@pytest.fixture(scope="module")
def gate():
    return StanceV2Thresholds.from_curriculum(load_stage_config(MODEL, "hold")["curriculum_kwargs"])


def test_brief_post_settle_hop_was_clean_on_step_level_duty(gate):
    with build_env(MODEL, "hold", reset_noise_scale=0.0) as env:
        row = measure(env, gate, seed=19311, yaw=-90, mode="hop")
    assert row["failures_before"] == ""
    assert row["all_feet_support"] > gate.min_all_feet_support
    assert row["window_airborne_substeps"] > gate.max_window_airborne_substeps == 0
    assert row["failures_after"] == "max_window_airborne_substeps"
    assert row["max_touch_floor_error_bw"] < 1e-9
    assert row["window_impact"] < 0


def test_a_single_foot_adjustment_can_land_hard_without_flight(gate):
    with build_env(MODEL, "hold") as env:
        row = measure(env, gate, seed=19311, yaw=0, mode="adjust")
        assert row["spawn_peak_floor_force_bw"] > env.floor_impact_threshold_bw > row["settle_peak_floor_force_bw"]
    assert row["spawn_impact"] < 0 and row["settle_impact"] == 0
    assert row["window_peak_floor_force_bw"] > gate.max_settle_peak_floor_force_bw
    assert row["window_airborne_substeps"] == 0
    assert row["failures_before"] == row["failures_after"] == ""
    assert row["failures_with_peak"] == "max_window_peak_floor_force_bw"


def test_head_chatter_reaches_the_raw_saturation_gate_and_costs(gate):
    with build_env(MODEL, "hold", reset_noise_scale=0.0) as env:
        row = measure(env, gate, seed=19311, yaw=0, mode="chatter")
        n = env.model.nu
        assert row["reward_jerk"] == pytest.approx(-env.action_jerk_weight * row["raw_jerk"] / (16 * n))
        assert row["reward_saturation"] == pytest.approx(-env.action_saturation_weight * row["length"] / n)
        assert row["reward_energy"] > -env.energy_penalty_weight * row["length"] / n
    assert row["raw_jerk"] > 10 * row["filtered_jerk"]
    assert row["max_actuator_saturation_fraction"] == 1
    assert row["filtered_saturation"] == 0
    assert row["worst_saturated"] == "head_pitch_act"
    assert row["failures_after"] == "max_actuator_saturation_fraction"
