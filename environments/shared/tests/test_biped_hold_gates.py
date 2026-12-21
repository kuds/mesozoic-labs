"""Biped Hold calibrations and the physical counterexamples every model must reject."""

import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.stance_gate_v2 import (
    StanceV2Thresholds,
    classify_stance_episode,
    reason_key,
    statue_reference,
)
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_entry, model_ids

from .test_gait_stance_metrics import statue_trace

BIPEDS = [mid for mid in model_ids() if model_entry(mid)["gait"] == "Bipedal"]

# Control Hz, settling seconds, box-pad CoP limit, whole-foot CoP reward weight.
CALIBRATION = {
    ModelId("velociraptor_mongoliensis", "anatomical"): (100, 1, None, 0.0),
    ModelId("tyrannosaurus_rex", "anatomical"): (100, 2, 0.80, 0.30),
    ModelId("allosaurus_fragilis", "anatomical"): (100, 2, None, 0.0),
    ModelId("compsognathus_longipes", "anatomical"): (100, 2, 0.70, 0.0),
    ModelId("compsognathus_longipes", "robot"): (50, 4, 0.70, 0.0),
}


@pytest.mark.parametrize("model_id", BIPEDS, ids=str)
def test_hold_pressure_measurements_match_the_feet_and_control_rate(model_id):
    hz, settle_s, pad_limit, band_weight = CALIBRATION[model_id]
    gate = load_stage_config(model_id, "hold")["curriculum_kwargs"]
    thresholds = StanceV2Thresholds.from_curriculum(gate)
    assert (gate["timesteps"], thresholds.min_eval_episodes) == (11_000_000, 40)
    assert thresholds.max_sole_cop_fore_aft == pad_limit
    with build_env(model_id, "hold") as env:
        assert env.dt == pytest.approx(1 / hz)
        assert env.max_episode_steps == 1000
        assert thresholds.settle_steps * env.dt == pytest.approx(settle_s)
        assert getattr(env, "stance_cop_band_weight", 0.0) == band_weight
        with SubstepContactRecorder(env, Morphology.from_env(env, model_id)) as recorder:
            env.reset(seed=3042)
            action = np.zeros(env.model.nu)
            _, reward, _, _, info = env.step(action)
            recorder.end_step(action, reward)
            trace = recorder.end_episode()

    # Score one real step to check availability alone. An unavailable coordinate must stay NaN.
    row = episode_stance_metrics(trace, settle_steps=0)
    assert math.isnan(row.max_sole_cop_fore_aft) == (pad_limit is None)
    assert math.isnan(row.max_foot_cop_fore_aft) == (band_weight == 0)
    assert ("reward_stance_cop_band" in info) == (band_weight > 0)


@pytest.mark.parametrize("model_id", [mid for mid in BIPEDS if mid.embodiment == "anatomical"], ids=str)
def test_touch_rewards_use_simultaneous_substeps(model_id, monkeypatch):
    with build_env(model_id, "hold") as env:
        env.reset(seed=3042)
        action = np.zeros(env.model.nu)
        # A posed state has only one row. Compsognathus still divides by the full frame skip.
        monkeypatch.setattr(env, "_foot_contact_forces", lambda: (0.1, 0.1))
        _, posed = env._get_reward_info(action)
        divisor = env.frame_skip if model_id == ModelId("compsognathus_longipes", "anatomical") else 1
        assert posed["reward_airborne_substeps"] == -env.airborne_substep_weight / divisor

        block = np.zeros((env.frame_skip, 2))
        block[:3] = env._body_weight_n * np.array([[1.0, 0.0], [0.7, 0.9], [0.0, 1.2]])
        block[3] = (0.1, 0.1)
        block[4:] = (0.10001, 0.0)
        monkeypatch.setattr(env, "_substep_foot_force_block", lambda: block)
        _, info = env._get_reward_info(action)
        assert info["peak_foot_force_bw"] == pytest.approx(1.6)
        assert info["airborne_substeps"] == 1
        assert info["reward_airborne_substeps"] == -env.airborne_substep_weight / env.frame_skip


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
    assert not failures(min_foot_load_share=0.40, min_foot_load_share_windowed=0.35, all_feet_support=0.98)
    assert failures(min_foot_load_share_windowed=0.34) == {"min_foot_load_share_windowed"}
    assert "min_foot_load_share" in failures(min_foot_load_share=0.39, min_foot_load_share_windowed=0.39)
    assert failures(foot_on_foot_fraction=0.03) == {"max_foot_contact_fraction"}
    assert failures(phantom_support_fraction=0.06) == {"max_phantom_support_fraction"}
    assert failures(all_feet_support=0.97) == {"min_all_feet_support"}
    assert failures(settle_peak_floor_force_bw=thresholds.max_settle_peak_floor_force_bw + 0.01) == {
        "max_settle_peak_floor_force_bw"
    }


def test_late_toe_loading_can_pass_the_episode_mean_pressure_limit():
    from environments.shared.gait.hold_windows import episode_hold_windows

    model = ModelId("compsognathus_longipes", "anatomical")
    gate = load_stage_config(model, "hold")["curriculum_kwargs"]
    with build_env(model, "hold") as env:
        env.reset(seed=3042)
        toes = [env.model.actuator(f"{side}_toe_act").id for side in ("r", "l")]
        action = np.zeros(env.model.nu)
        with SubstepContactRecorder(env, Morphology.from_env(env, model)) as recorder:
            for step in range(1, 1001):
                # Keep home through step 600, then ramp both toes toward the pad edge.
                action[toes] = -0.49 * np.clip((step - 600) / 100, 0, 1)
                _, reward, terminated, truncated, _ = env.step(action)
                recorder.end_step(action, reward)
                if terminated or truncated:
                    break
            trace = recorder.end_episode(terminated=terminated, truncated=truncated)
    row = episode_stance_metrics(trace, settle_steps=gate["settle_steps"])
    diagnostic = episode_hold_windows(trace, settle_steps=gate["settle_steps"])
    assert row.length == 1000 and row.all_feet_support == 1
    assert row.max_sole_cop_fore_aft < gate["max_sole_cop_fore_aft"]
    assert diagnostic["sole_cop_fore_aft_sliding_max"] > 0.95
    assert diagnostic["worst_sole_loaded_fraction"] == 1
    # The diagnostic reports time relative to the scored window after settling.
    assert diagnostic["worst_sole_start_s"] + gate["settle_steps"] * env.dt >= 8
