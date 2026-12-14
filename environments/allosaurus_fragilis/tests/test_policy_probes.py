"""The PPO update diagnostics need states this model actually reaches."""

import numpy as np
import pytest

from environments.shared.command_frame import COMMAND_WIDTH
from environments.shared.config import build_env
from environments.shared.model_id import ModelId

MODEL = ModelId("allosaurus_fragilis", "anatomical")


@pytest.mark.parametrize("stage", ["hold", "locomote"])
def test_training_probe_builds_the_default_bank_on_the_standing_statue(tmp_path, stage):
    """Since physics r3 the statue stands, so the probe uses the default bank (the settled statue, the ankle leans
    and the -0.05 lean on reset seeds 3042 and 3043) and builds every row at its planned step.  On the torque plant
    the statue fell before step 199 and the model declared an early bank (steps 9 and 39) instead."""
    pytest.importorskip("stable_baselines3")
    from environments.allosaurus_fragilis.anatomical.env import AllosaurusFragilisAnatomicalEnv
    from environments.shared.policy_probe import BANK_SPEC, build_policy_probe_callback, build_state_bank

    assert not hasattr(AllosaurusFragilisAnatomicalEnv, "POLICY_PROBE_BANK")
    probe = build_policy_probe_callback(
        model_id=MODEL,
        env_factory=lambda horizon: build_env(MODEL, stage, max_episode_steps=horizon),
        stage_horizon=1000 if stage == "hold" else 3000,
        log_dir=tmp_path,
        flush_every_calls=1,
    )
    assert probe is not None and probe.spec == BANK_SPEC
    bank = build_state_bank(probe.env_factory, MODEL, probe.spec, stage_horizon=probe.stage_horizon)
    assert bank.steps.tolist() == [row[3] for row in BANK_SPEC]
    assert bank.seeds.tolist() == [row[1] for row in BANK_SPEC]
    assert np.isfinite(bank.raw_obs).all()
    # The locomote stage's reset seeds 3042 and 3043 both draw a cruise command.
    commanded = np.any(bank.raw_obs[:, -COMMAND_WIDTH:] != 0, axis=1)
    assert commanded.tolist() == [stage == "locomote"] * len(BANK_SPEC)
