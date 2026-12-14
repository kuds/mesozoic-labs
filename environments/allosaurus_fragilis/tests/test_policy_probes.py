"""The PPO update diagnostics need states this model actually reaches."""

import numpy as np
import pytest

from environments.shared.command_frame import COMMAND_WIDTH
from environments.shared.config import build_env
from environments.shared.model_id import ModelId

MODEL = ModelId("allosaurus_fragilis", "anatomical")


@pytest.mark.parametrize("stage", ["hold", "locomote"])
def test_training_probe_has_early_states_from_both_reset_seeds(tmp_path, stage):
    pytest.importorskip("stable_baselines3")
    from environments.shared.policy_probe import build_policy_probe_callback, build_state_bank

    probe = build_policy_probe_callback(
        model_id=MODEL,
        env_factory=lambda horizon: build_env(MODEL, stage, max_episode_steps=horizon),
        stage_horizon=1000 if stage == "hold" else 3000,
        log_dir=tmp_path,
        flush_every_calls=1,
    )
    assert probe is not None
    bank = build_state_bank(probe.env_factory, MODEL, probe.spec, stage_horizon=probe.stage_horizon)
    assert bank.steps.tolist() == [9, 39, 9, 39]
    assert bank.seeds.tolist() == [22042, 22042, 22050, 22050]
    assert np.isfinite(bank.raw_obs).all()
    commanded = np.any(bank.raw_obs[:, -COMMAND_WIDTH:] != 0, axis=1)
    assert commanded.tolist() == [stage == "locomote", stage == "locomote", False, False]
