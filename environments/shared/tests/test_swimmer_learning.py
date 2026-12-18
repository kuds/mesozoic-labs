"""Exercise the Hold training callback on small, real PPO updates with known rewards."""

import csv
import json
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sb3 = pytest.importorskip("stable_baselines3")
torch = pytest.importorskip("torch")

from examples.shared.swim_learning import SwimProgress, save_checkpoint  # noqa: E402


class _FourFins(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def __init__(self):
        self.actions = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        self.actions.append(action.copy())
        # Alternate physics faults and successful truncations, including mid-rollout resets.
        done = self.steps == 3
        fault = done and len(self.actions) % 2 == 1
        terms = {"depth": 0.5, "termination": -10.0 if fault else 0.0}
        info = {"reward_terms": terms, "is_success": done and not fault, "physics_failure": fault}
        return action[:1], sum(terms.values()), fault, done and not fault, info


def _ppo(env):
    return sb3.PPO(
        "MlpPolicy", env, seed=37, device="cpu", n_steps=8, n_epochs=2, batch_size=4, policy_kwargs={"net_arch": [4]}
    )


def test_hold_checkpoint_after_update_and_inert_evaluation(tmp_path):
    baseline = _ppo(_FourFins()).learn(24)
    env = _FourFins()
    model = _ppo(env)
    seen = []

    def evaluate(path, step):
        progress = json.loads((tmp_path / "progress.json").read_text())
        assert progress["state"] == "checkpoint"
        assert path == tmp_path / progress["latest_checkpoint"]
        saved = sb3.PPO.load(path, device="cpu")
        assert saved.num_timesteps == progress["total_decisions"] == step
        assert saved._n_updates == step // 8 * 2
        assert progress["std"] == pytest.approx(float(saved.policy.log_std.detach().exp().mean()))
        assert progress["approx_kl"] == model.logger.name_to_value["train/approx_kl"]
        # Simulate an evaluator resetting all the global generators.
        random.seed(123)
        np.random.seed(456)
        torch.manual_seed(789)
        seen.append(step)

    cb = SwimProgress(tmp_path, checkpoint_every=8, on_checkpoint=evaluate)
    model.learn(24, callback=cb)
    assert seen == [8, 16]  # The caller takes care of the final model.
    assert cb.latest_checkpoint == Path("checkpoints/hold-16.zip")
    for a, b in zip(model.policy.parameters(), baseline.policy.parameters(), strict=True):
        assert torch.equal(a, b)
    with (tmp_path / "learning.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["total_decisions"]) for row in rows] == [8, 16, 24]
    for i, row in enumerate(rows):
        actions = np.asarray(env.actions[i * 8 : (i + 1) * 8])
        assert float(row["left_pitch_applied_mean"]) == pytest.approx(actions[:, 1].mean())
        assert float(row["action_clip_fraction"]) == pytest.approx((np.abs(actions) == 1).mean())
        # Report only: each actuator's share of applied commands at |a| >= 0.99, the land gates' threshold.
        for j, name in enumerate(("left_flap", "left_pitch", "right_flap", "right_pitch")):
            assert float(row[f"{name}_saturated_share"]) == pytest.approx((np.abs(actions[:, j]) >= 0.99).mean())
        assert float(row["action_saturated_share_max"]) == pytest.approx((np.abs(actions) >= 0.99).mean(axis=0).max())
        assert float(row["reward_mean"]) == pytest.approx(float(row["reward_depth"]) + float(row["reward_termination"]))
        assert float(row["decisions_per_second"]) > 0
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["state"] == "trained"
    assert progress["total_decisions"] == progress["target_decisions"] == 24
    assert progress["completed_episodes"] == 8
    assert progress["physics_failures"] == progress["successful_episodes"] == 4
    assert progress["entropy"] == -model.logger.name_to_value["train/entropy_loss"]
    assert progress["right_pitch_std"] == pytest.approx(model.policy.log_std.detach().exp().tolist()[3])


def test_hold_progress_counts_new_decisions_from_resume(tmp_path):
    model = _ppo(_FourFins()).learn(8)
    cb = SwimProgress(tmp_path, checkpoint_every=10)
    model.learn(17, reset_num_timesteps=False, callback=cb)
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["hold-24.zip"]
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["target_decisions"] == 25
    assert progress["total_decisions"] == 32
    assert progress["trained_decisions"] == 24
    with pytest.raises(ValueError, match="nonnegative"):
        SwimProgress(tmp_path, checkpoint_every=-1)


def test_follow_velocity_errors_use_only_complete_scored_decisions_in_each_rollout(tmp_path):
    class DivingFins(_FourFins):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            info.update(
                scored=len(self.actions) > 8,
                target_horizontal_speed_m_s=0.2,
                target_vertical_speed_m_s=-0.03,
                horizontal_speed_m_s=0.17,
                vertical_speed_m_s=0.01,
                velocity_error_m_s=0.05,
            )
            return obs, reward, terminated, truncated, info

    cb = SwimProgress(tmp_path, checkpoint_every=0, behavior="follow_direction")
    _ppo(DivingFins()).learn(24, callback=cb)
    with (tmp_path / "learning.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["scored_decisions"]) for row in rows] == [0, 6, 7]  # Faults on decisions 9, 15 and 21.
    latest = json.loads((tmp_path / "progress.json").read_text())
    assert latest["scored_decisions"] == 7
    for key, expected in (
        ("horizontal_speed_mae_m_s", 0.03),
        ("vertical_speed_mae_m_s", 0.04),
        ("mean_velocity_error_m_s", 0.05),
    ):
        assert rows[0][key] == ""
        assert float(rows[1][key]) == pytest.approx(expected)
        assert latest[key] == pytest.approx(expected)


def test_hold_checkpoint_serialization_failure_preserves_previous_archive(tmp_path):
    path = tmp_path / "hold.zip"
    path.write_bytes(b"previous")

    class Interrupted:
        def save(self, buffer):
            buffer.write(b"partial")
            raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(Interrupted(), path)
    assert path.read_bytes() == b"previous"


def test_keuppia_rollout_and_episode_use_the_same_applied_force_commands(tmp_path):
    from examples.keuppia_levante.swim import ACTION_NAMES
    from examples.shared.swim_saturation import episode_saturation

    env = _FourFins()
    callback = SwimProgress(tmp_path, checkpoint_every=0, action_names=ACTION_NAMES)
    _ppo(env).learn(8, callback=callback)
    with (tmp_path / "learning.csv").open() as f:
        (row,) = csv.DictReader(f)
    reference = episode_saturation(dict(species="keuppia_levante", action_names=ACTION_NAMES), env.actions, [])
    assert int(row["rollout_decisions"]) == len(env.actions) == 8
    assert int(row["physics_failures"]) > 0
    for key in (
        "jet_forward_saturated_share",
        "pull_A_force_command_saturated_share",
        "jet_resultant_peak_N",
        "jet_budget_mean_fraction",
        "jet_budget_saturated_count",
        "jet_clipped_share",
    ):
        assert float(row[key]) == pytest.approx(reference[key])
