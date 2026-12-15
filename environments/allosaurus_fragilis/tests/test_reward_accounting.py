"""Reconcile actual simulator steps with rollout, episode and evaluation ledgers."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts.reference_walk import ReferenceWalk
from environments.shared.config import build_env, load_stage_config
from environments.shared.diagnostics import DiagnosticsCallback
from environments.shared.metrics import LocomotionMetrics
from environments.shared.model_id import ModelId
from environments.shared.task_fingerprint import stage_task_fingerprint

MODEL = ModelId("allosaurus_fragilis", "anatomical")


def test_progress_opt_in_changes_only_live_task_identity():
    with pytest.raises(ValueError, match="requires live"):
        build_env(MODEL, "hold", tracking_progress_fraction=0.15)
    kwargs = load_stage_config(MODEL, "locomote")["env_kwargs"]
    base = stage_task_fingerprint(MODEL, "locomote")
    assert "tracking_progress_fraction" not in base["env"]
    for fraction in (0.0, 0.15):
        task = stage_task_fingerprint(MODEL, "locomote", env_kwargs={**kwargs, "tracking_progress_fraction": fraction})
        assert (task["task_sha256"] == base["task_sha256"]) == (fraction == 0.0)


def test_mixed_batch_and_episode_rewards_with_a_fall_and_timeouts(tmp_path):
    # Run the same simulation used for training with shorter timeouts.
    callback = DiagnosticsCallback(log_dir=str(tmp_path))
    model = MagicMock()
    del model.rollout_buffer
    model.get_env.return_value = MagicMock(spec=[])
    callback.init_callback(model)
    episodes = []
    infos = []
    for stage, balance in (("hold", True), ("locomote", True), ("locomote", False)):
        metrics = LocomotionMetrics()
        with build_env(MODEL, stage, max_episode_steps=160) as env:
            env.reset(seed=42000)
            if stage == "locomote":
                env.set_direction(env._heading(), 0 if balance else 0.35)
            controller = ReferenceWalk(env.model, env.data, walking=False)
            # Action zero stands since physics r3 (configs/plant_versions.toml
            # note 28); a constant +1 drives every servo to its upper joint
            # limit and falls well inside the 160 steps.
            collapse = np.ones(env.model.nu)
            while True:
                action = controller.action(env.data) if balance else collapse
                _, reward, terminated, truncated, info = env.step(action)
                components = sum(
                    value for key, value in info.items() if key.startswith("reward_") and key != "reward_total"
                )
                assert info["reward_total"] == reward == pytest.approx(components - 50 * terminated)
                metrics.record_step(info, reward)
                infos.append(info)
                if terminated or truncated:
                    assert terminated != balance
                    break
        report = metrics.compute()
        terms = [v for k, v in report.items() if k.startswith("reward_component_") and k != "reward_component_total"]
        assert report["total_reward"] == pytest.approx(sum(terms))
        episodes.append(report)
    agg = LocomotionMetrics.aggregate_episodes(episodes)
    averaged = [
        v for k, v in agg.items() if k.startswith("mean_reward_component_") and k != "mean_reward_component_total"
    ]
    assert sum(averaged) == pytest.approx(agg["mean_total_reward"])
    callback.locals = {"infos": infos}
    callback.num_timesteps = len(infos)
    callback._on_step()
    callback._on_rollout_end()
    callback._on_training_end()
    with np.load(tmp_path / "diagnostics.npz") as data:
        keys = [k for k in data if k.startswith("reward_") and k != "reward_total"]
        expected = np.mean([row["reward_total"] for row in infos])
        assert np.nansum([data[k] for k in keys]) == pytest.approx(expected)
        assert data["reward_termination"][0] == pytest.approx(-50 / len(infos))
        assert data["reward_total"][0] == pytest.approx(expected)
    assert all("reward_termination" not in info for info in infos)


def test_opt_in_bilateral_hold_prices_the_weaker_foot_and_preserves_the_ceiling(monkeypatch):
    param = "support_conditioned_alive_fraction"
    kwargs = load_stage_config(MODEL, "hold")["env_kwargs"]
    base = stage_task_fingerprint(MODEL, "hold")
    assert param not in base["env"]
    altered = stage_task_fingerprint(MODEL, "hold", env_kwargs={**kwargs, param: 1.0})
    assert altered["task_sha256"] != base["task_sha256"]
    with pytest.raises(ValueError, match="stand_weights"):
        build_env(MODEL, "locomote", support_conditioned_alive_fraction=1.0)
    for invalid in (float("nan"), np.array([0.5]), np.bool_(True)):
        with pytest.raises(ValueError, match="support_conditioned"):
            build_env(MODEL, "hold", support_conditioned_alive_fraction=invalid)
    with build_env(MODEL, "hold", support_conditioned_alive_fraction=1.0) as env:
        env.reset(seed=17)
        bw = env.body_mass * abs(env.model.opt.gravity[2])
        # The hold's ceiling: alive and posture, one each, and the two hold-quality terms that pay (hold.toml).
        ceiling = 2 + env.bilateral_support_weight + env.leg_home_pose_weight
        for weaker, expected in ((0, 0), (0.04, 0.16), (0.125, 0.5), (0.25, 1), (0.5, 1)):
            forces = (bw * weaker, bw * (1 - weaker))
            for pair in (forces, forces[::-1]):
                monkeypatch.setattr(env, "_aggregated_foot_contact_forces", lambda pair=pair: pair)
                total, info = env._get_reward_info(np.zeros(env.model.nu))
                assert info["reward_alive"] == pytest.approx(expected)
                assert 0.99 < info["reward_posture"] <= 1
                assert info["reward_alive"] + info["reward_posture"] <= 2
                assert total <= ceiling


def test_the_home_pose_terms_broad_gaussian_must_be_wider_than_its_narrow_one():
    """As on the T. rex: a broad scale of 1 or less puts the broad Gaussian inside the narrow tolerance."""
    for invalid in (1.0, 0.5, float("nan")):
        with pytest.raises(ValueError, match="leg_home_pose_broad_scale must exceed 1"):
            build_env(MODEL, "hold", leg_home_pose_broad_scale=invalid)


def test_opt_in_bilateral_stand_never_charges_single_support_in_cruise(monkeypatch):
    from dataclasses import replace

    config = load_stage_config(MODEL, "locomote")["env_kwargs"]["command_config"]
    stand = dict(config.stand_weights, support_conditioned_alive_fraction=1.0)
    with build_env(MODEL, "locomote", command_config=replace(config, stand_weights=stand)) as env:
        env.reset(seed=17)
        monkeypatch.setattr(env, "_aggregated_foot_contact_forces", lambda: (15000.0, 0.0))
        for speed, expected in ((0.175, 1), (0.0, 0), (0.35, 1)):
            env.set_direction(env._heading(), speed)
            *_, info = env.step(np.zeros(env.model.nu))
            assert info["reward_alive"] == expected
            assert env.support_conditioned_alive_fraction == 0.0
