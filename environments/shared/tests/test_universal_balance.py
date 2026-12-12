"""Balance telemetry must leave every registered model's hold trajectory unchanged."""

import mujoco
import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.eval_diagnostics import sagittal_leg_dc_pairs
from environments.shared.gait.balance_telemetry import (
    GENERIC_BALANCE_KEYS,
    BalanceLayout,
    episode_balance_telemetry,
    episode_force_telemetry,
)
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.species_names import model_ids
from environments.shared.species_registry import get_species_config


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_balance_capture_is_inert_and_measures_every_foot(model_id):
    env_class = get_species_config(model_id).env_class
    kwargs = load_stage_config(model_id, "hold")["env_kwargs"]
    with env_class(**kwargs) as plain, env_class(**kwargs) as measured:
        elliptic = measured.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        morphology = Morphology.from_env(measured, model_id)
        layout = BalanceLayout.from_env(measured, morphology, sagittal_leg_dc_pairs(measured, morphology))
        # Small, nonzero controls exercise the actuators without ending a torque-driven hold early.
        actions = np.random.default_rng(7).uniform(-0.01, 0.01, size=(32, measured.model.nu)).astype(np.float32)
        with SubstepContactRecorder(measured, morphology, balance=True) as recorder:
            np.testing.assert_equal(measured.reset(seed=3042), plain.reset(seed=3042))
            for action in actions:
                expected = plain.step(action.copy())
                obs, reward, terminated, truncated, info = measured.step(action)
                recorder.end_step(action, reward)
                np.testing.assert_array_equal(obs, expected[0])
                assert (reward, terminated, truncated) == expected[1:4]
                np.testing.assert_equal(info, expected[4])
                assert not (terminated or truncated)
                for field in ("qpos", "qvel", "qacc", "ctrl"):
                    np.testing.assert_array_equal(
                        getattr(measured.data, field), getattr(plain.data, field), err_msg=field
                    )
            trace = recorder.end_episode(truncated=True)

    # This short diagnostic samples the last 22 steps and does not judge the hold gate.
    balance = episode_balance_telemetry(trace, layout, settle_steps=10)
    forces = episode_force_telemetry(trace, layout, settle_steps=10)
    for key in GENERIC_BALANCE_KEYS:
        # Hof's split needs vector forces. A pyramidal cone still gives normal loads and duty.
        if key.startswith("hof_") and not elliptic:
            assert np.isnan(balance[key]), key
        else:
            assert np.isfinite(balance[key]), key
    assert 0 <= forces["floor_load_imbalance"] <= 1
    shares = [forces[f"{label}_floor_load_share"] for label in morphology.labels]
    assert sum(shares) == pytest.approx(1.0)
    assert shares == pytest.approx(episode_stance_metrics(trace, settle_steps=10).foot_load_share)
    for label in morphology.labels:
        assert 0 <= forces[f"{label}_floor_load_share"] <= 1
        assert 0 <= forces[f"{label}_floor_duty"] <= 1
