"""Verify hold to locomote initialization without shipping or downloading checkpoints."""

import hashlib
import json
import random
import zipfile

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from hardware.triceratops_build.rl.hold import hold_env
from hardware.triceratops_build.rl.hold_ppo import enable_hold_loss
from hardware.triceratops_build.rl.trike_checkpoints import save_pair
from hardware.triceratops_build.validation60.locomote import make_env
from hardware.triceratops_build.validation60.locomote_transfer import FIRST_LAYERS, identity_commands, warm_start


def ppo(vec, seed=72, activation=torch.nn.ELU):
    return PPO(
        "MlpPolicy",
        vec,
        device="cpu",
        seed=seed,
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs=dict(net_arch=[128, 128], activation_fn=activation, log_std_init=-2.5),
    )


@pytest.fixture
def hold(tmp_path):
    env = hold_env(residuals=True)
    vec = VecNormalize(DummyVecEnv([lambda: env]))
    try:
        model = ppo(vec, seed=71)
        enable_hold_loss(model, {"home_pull_coef": 80, "gain_penalty_coef": 8}, 71)
        model.learn(16)
        name, ok = save_pair(model, vec, tmp_path / "checkpoints")
        assert ok
        source = {"settings": {"env_config": env.cfg.to_dict()}}
        (tmp_path / "run_record.json").write_text(json.dumps(source))
        yield model, vec, tmp_path / "checkpoints" / name
    finally:
        vec.close()


@pytest.fixture
def locomote():
    vec = VecNormalize(DummyVecEnv([make_env]))
    try:
        yield vec
    finally:
        vec.close()


def test_transfer_ignores_new_commands_and_preserves_policy(hold, locomote, tmp_path):
    parent, old, archive = hold
    child = ppo(locomote)
    ret_count = locomote.ret_rms.count
    rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    manifest = warm_start(tmp_path, child, locomote)
    assert random.getstate() == rng and torch.equal(torch_rng, torch.get_rng_state())
    np.testing.assert_equal(np_rng, np.random.get_state())
    with zipfile.ZipFile(archive) as checkpoint:
        assert manifest["source_policy_sha256"] == hashlib.sha256(checkpoint.read("policy.pth")).hexdigest()
    assert manifest["source_steps"] == 16 and manifest["transformations"]
    assert child.num_timesteps == 0 and not child.policy.optimizer.state and not hasattr(child, "hold_loss")
    assert locomote.ret_rms.count == ret_count < old.ret_rms.count
    assert locomote.obs_rms.count == old.obs_rms.count
    for k in FIRST_LAYERS:
        assert torch.count_nonzero(child.policy.state_dict()[k][:, 56:]) == 0
    torch.testing.assert_close(parent.policy.log_std, child.policy.log_std, atol=0, rtol=0)

    # Freeze the sensor and action-history inputs. A live command must not
    # excite the previously untrained speed column or the three added ones.
    raw = np.random.default_rng(9).normal(size=(16, 57)) * np.sqrt(old.obs_rms.var) + old.obs_rms.mean
    raw[:, 56] = 0
    new = np.pad(raw, ((0, 0), (0, 3)))
    new[8:, 56:] = [0.1125, 0.5, 0, -0.25]
    before, after = old.normalize_obs(raw), locomote.normalize_obs(new)
    np.testing.assert_array_equal(before[:, :56], after[:, :56])
    np.testing.assert_allclose(after[:, 56:], new[:, 56:])
    with torch.no_grad():
        for original, widened in zip(
            parent.policy(torch.as_tensor(before), deterministic=True),
            child.policy(torch.as_tensor(after), deterministic=True),
        ):
            torch.testing.assert_close(original, widened, atol=1e-6, rtol=0)
    child.learn(16)
    assert child.num_timesteps == 16 and child.policy.optimizer.state
    identity_commands(locomote)
    np.testing.assert_array_equal(locomote.obs_rms.mean[56:], 0)
    np.testing.assert_array_equal(locomote.obs_rms.var[56:], 1)
    with pytest.raises(ValueError, match="fresh"):
        warm_start(tmp_path, child, locomote)


def test_transfer_rejects_mismatched_interfaces(hold, locomote, tmp_path):
    _, old, _ = hold
    with pytest.raises(ValueError, match="60"):
        identity_commands(old)
    with pytest.raises(ValueError, match="60"):
        warm_start(tmp_path, ppo(old), old)
    with pytest.raises(ValueError, match="ELU"):
        warm_start(tmp_path, ppo(locomote, activation=torch.nn.Tanh), locomote)
    record = tmp_path / "run_record.json"
    obj = json.loads(record.read_text())
    obj["settings"]["env_config"]["command_zero_prob"] = 0.5
    record.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="command_zero_prob"):
        warm_start(tmp_path, ppo(locomote), locomote)
