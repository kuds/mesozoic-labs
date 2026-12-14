"""A real PPO update on each side of the committed locomote → follow_direction edge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

sb3 = pytest.importorskip("stable_baselines3")
torch = pytest.importorskip("torch")

from environments.shared import train_base  # noqa: E402
from environments.shared.command_frame import COMMAND_WIDTH, command_identity_gap  # noqa: E402
from environments.shared.config import load_all_stages  # noqa: E402
from environments.shared.curriculum.checkpoints import recorded_handoff_choice, select_handoff_checkpoint  # noqa: E402
from environments.shared.curriculum.cruise_ramp import MODEL_CRUISE_RAMP_ATTRIBUTE  # noqa: E402
from environments.shared.model_id import ModelId  # noqa: E402
from environments.shared.species_registry import get_species_config  # noqa: E402
from environments.shared.stage_manifest import load_stage_manifest  # noqa: E402
from environments.shared.task_fingerprint import (  # noqa: E402
    MODEL_TASK_LINEAGE_ATTRIBUTE,
    read_checkpoint_attribute,
    stage_task_fingerprint,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_follow_preserves_the_walkers_live_policy_before_learning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The robot's locomote policy has a guided stride bias. Applying it twice would change the first action."""
    model_id = ModelId("triceratops_horridus", "robot")
    species = get_species_config(model_id)
    manifest = load_stage_manifest(model_id)
    walk = manifest.by_id("locomote").reference
    follow = manifest.by_id("follow_direction").reference
    configs = load_all_stages(model_id)
    # Shrink the rollouts and the handoff panels only. Both stage tasks retain their committed fingerprints.
    for key in (walk, follow):
        configs[key]["ppo_kwargs"].update(n_steps=64, batch_size=64, n_epochs=1)
    configs[walk]["curriculum_kwargs"].update(min_cruise_episodes=1, min_stand_episodes=1)
    configs[follow]["curriculum_kwargs"].update(min_follow_episodes=1, min_follow_command_episodes=1)
    options: dict[str, Any] = dict(
        total_timesteps=64, n_envs=1, seed=5, verbose=0, algorithm="ppo", use_tensorboard=False, report_metrics=False
    )
    parent = train_base.train(species, configs, walk, output_dir=str(tmp_path / "walk"), **options)
    handoff = select_handoff_checkpoint(tmp_path / "walk" / "models")
    assert handoff is not None
    _, stem, vecnorm_path = handoff
    assert getattr(parent, MODEL_CRUISE_RAMP_ATTRIBUTE)
    # The guided stride and a PPO update of the actor's command weights must both be exercised.
    drive = configs[walk]["env_kwargs"]["reference_drive"]
    assert drive > 0 and torch.any(parent.policy.action_net.bias > drive / 2)
    first_layer = parent.policy.mlp_extractor.policy_net[0].weight
    moments = parent.policy.optimizer.state[first_layer]
    assert torch.count_nonzero(moments["exp_avg"][:, -COMMAND_WIDTH:])

    # Inspect the loaded policy just before SB3's first reset changes its observation statistics.
    learn = sb3.PPO.learn
    checked = False

    def check_entry(child, **kwargs):
        nonlocal checked
        original = parent.get_vec_normalize_env()
        restored = child.get_vec_normalize_env()
        assert command_identity_gap(restored.obs_rms) == 0
        for attr in ("mean", "var", "count"):
            np.testing.assert_array_equal(getattr(restored.obs_rms, attr), getattr(original.obs_rms, attr))
        torch.testing.assert_close(child.policy.state_dict(), parent.policy.state_dict(), rtol=0, atol=0)
        before = parent.policy.optimizer.state_dict()["state"]
        torch.testing.assert_close(child.policy.optimizer.state_dict()["state"], before, rtol=0, atol=0)
        observations = np.tile(original.obs_rms.mean, (3, 1)).astype(np.float32)
        observations[:, -COMMAND_WIDTH:] = [[0.5, 0, -0.3], [0.5, 0, 0.3], [0, 0, 0]]
        actions = parent.predict(original.normalize_obs(observations), deterministic=True)[0]
        assert not np.array_equal(actions[0], actions[1])
        np.testing.assert_array_equal(
            child.predict(restored.normalize_obs(observations), deterministic=True)[0], actions
        )
        checked = True
        return learn(child, **kwargs)

    monkeypatch.setattr(sb3.PPO, "learn", check_entry)
    output = tmp_path / "follow"
    child = train_base.train(
        species,
        configs,
        follow,
        output_dir=str(output),
        load_path=stem,
        vecnorm_path=vecnorm_path,
        task_load_mode="initialize_next_stage",
        **options,
    )
    assert checked and child.num_timesteps == 64
    choice, problem = recorded_handoff_choice(output / "models")
    assert problem is None and choice is not None and choice["profile"] == "follow"
    checkpoint = output / "models" / f"{choice['selected']}.zip"
    lineage = read_checkpoint_attribute(checkpoint, MODEL_TASK_LINEAGE_ATTRIBUTE)
    assert isinstance(lineage, dict)
    assert lineage["parent_task_sha256"] == stage_task_fingerprint(model_id, walk)["task_sha256"]
    assert lineage["child_task_sha256"] == stage_task_fingerprint(model_id, follow)["task_sha256"]
    assert "zeroed_command_parameters" not in lineage
    assert read_checkpoint_attribute(checkpoint, MODEL_CRUISE_RAMP_ATTRIBUTE) is None
