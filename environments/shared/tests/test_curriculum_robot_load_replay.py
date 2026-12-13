"""A real checkpoint and its nontrivial frozen statistics in the continuous robot replay."""

from __future__ import annotations

import numpy as np
import pytest


def test_load_replay_uses_the_named_frozen_policy(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("stable_baselines3")
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from environments.shared.config import load_stage_config
    from environments.shared.model_id import ModelId
    from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
    from environments.shared.reporting.robot_load_replay import build_robot_load_replay
    from environments.shared.result_bundle import sha256_file
    from environments.shared.species_registry import env_class
    from environments.shared.task_fingerprint import (
        TaskFingerprintError,
        attach_task_fingerprint,
        stage_task_fingerprint,
    )

    model_id = ModelId("triceratops_horridus", "robot")
    cls = env_class(model_id)
    kwargs = load_stage_config(model_id, "hold")["env_kwargs"]
    identity = current_plant_identity(model_id)
    norm = VecNormalize(DummyVecEnv([lambda: cls(**kwargs)]))
    model_path, stats = tmp_path / "model.zip", tmp_path / "model_vecnorm.pkl"
    try:
        model = PPO("MlpPolicy", norm, n_steps=8, batch_size=4, seed=5, device="cpu", policy_kwargs={"net_arch": [8]})
        norm.reset()
        norm.step(np.zeros((1, identity.nu)))
        with torch.no_grad():
            model.policy.action_net.bias[0] = 1.5
        for artifact in (model, norm):
            attach_plant_identity(artifact, identity)
        attach_task_fingerprint(model, stage_task_fingerprint(model_id, "hold"))
        model.save(model_path)
        norm.save(str(stats))
        before = sha256_file(stats)
        report = build_robot_load_replay(
            model_id,
            "hold",
            controller="checkpoint",
            model_path=str(model_path),
            vecnorm_path=str(stats),
            duration_s=0.04,
            seed=3042,
        )
        trial = report["trials"][0]
        assert trial["drives"][0]["policy_clipped_fraction"] == 1
        assert trial["drives"][0]["action_clipped_fraction"] == 0
        assert report["checkpoint"]["vecnorm_sha256"] == before == sha256_file(stats)
        assert report["checkpoint"]["model_sha256"] == sha256_file(model_path)
        # Independently feed the original model with VecNormalize's built-in non-updating normalization.
        with cls(**kwargs) as env:
            from environments.shared.gait.morphology import Morphology
            from environments.shared.gait.recorder import SubstepContactRecorder

            obs, _ = env.reset(seed=3042)
            with SubstepContactRecorder(env, Morphology.from_env(env, model_id)).record_actuators() as recorder:
                for _ in range(2):
                    action, _state = model.predict(norm.normalize_obs(obs), deterministic=True)
                    obs, reward, *_ = env.step(np.asarray(action, dtype=np.float64))
                    recorder.end_step(action, reward)
                trace = recorder.end_episode(truncated=True)
        np.testing.assert_allclose(
            [row["peak_nm"] for row in trial["drives"]],
            np.abs(trace.actuator_force_substep).max(axis=(0, 1)),
            rtol=0,
            atol=0,
        )
        with pytest.raises(TaskFingerprintError, match="different task"):
            build_robot_load_replay(
                model_id,
                "locomote",
                controller="checkpoint",
                model_path=str(model_path),
                vecnorm_path=str(stats),
                duration_s=0.04,
            )
    finally:
        norm.close()
