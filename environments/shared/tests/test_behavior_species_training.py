"""Exercise real PPO preparation, continuation and terrain transfer for every plant."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
torch = pytest.importorskip("torch")
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from environments.shared.behavior_certification import evaluate_saved_panel  # noqa: E402
from environments.shared.behavior_checkpoint import (  # noqa: E402
    COMMAND_LAYERS,
    BehaviorCheckpointError,
    load_behavior_checkpoint,
    prepare_behavior_checkpoint,
)
from environments.shared.model_id import ModelId  # noqa: E402
from environments.shared.plant_contract import attach_plant_identity, current_plant_identity  # noqa: E402
from environments.shared.result_bundle import sha256_file  # noqa: E402
from environments.shared.species_names import model_ids  # noqa: E402
from environments.shared.species_registry import get_species_config  # noqa: E402
from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE  # noqa: E402
from environments.shared.train_behaviors import (  # noqa: E402
    REPO_ROOT,
    _verify_bundle,
    create_behavior_env,
    main,
    read_recipe,
)


@pytest.fixture(
    scope="module", params=model_ids(backend="stable-baselines3"), ids=lambda m: f"{m.species}-{m.embodiment}"
)
def walker(request, tmp_path_factory):
    """A short optimizer smoke fixture, explicitly not a trained locomotion policy.

    Module-scoped: the two tests below only READ the saved pair (each writes its
    own output under its own ``tmp_path``), so one PPO build per model serves all
    of them instead of one per test (consolidation PR-3; 6 builds instead of 18).
    """
    torch.set_num_threads(1)
    model_id = request.param
    tmp_path = tmp_path_factory.mktemp(f"walker_{model_id.species}_{model_id.embodiment}")
    identity = current_plant_identity(model_id)
    normalizer = VecNormalize(DummyVecEnv([get_species_config(model_id).env_class]))
    model = PPO(
        "MlpPolicy",
        normalizer,
        seed=11,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [16, 16]},
        device="cpu",
    )
    try:
        model.learn(16)
        for artifact in (model, normalizer):
            attach_plant_identity(artifact, identity)
        setattr(model, MODEL_TASK_ATTRIBUTE, {**model_id.record(), "stage": "locomote"})
        checkpoint, stats = tmp_path / "parent.zip", tmp_path / "parent.pkl"
        model.save(checkpoint)
        normalizer.save(str(stats))
    finally:
        normalizer.close()
    return model_id, checkpoint, stats


def _args(recipe, checkpoint, stats, output, model_id):
    return [
        "--species",
        model_id.species,
        "--embodiment",
        model_id.embodiment,
        "--recipe",
        str(recipe),
        "--checkpoint",
        str(checkpoint),
        "--vecnormalize",
        str(stats),
        "--output",
        str(output),
        "--seed",
        "17",
        "--steps",
        "8",
        "--eval-episodes",
        "0",
    ]


def test_real_model_prepare_resume_and_combined_terrain_adaptation(walker, tmp_path):
    model_id, checkpoint, stats = walker
    source_bytes = checkpoint.read_bytes(), stats.read_bytes()
    recipe = model_id.path(REPO_ROOT / "configs") / "behaviors" / "follow_direction.toml"
    prepared, resumed, adapted = (tmp_path / name for name in ("prepared", "resumed", "adapted"))
    main(_args(recipe, checkpoint, stats, prepared, model_id))
    resume_args = _args(recipe, prepared / "model.zip", prepared / "vecnormalize.pkl", resumed, model_id)
    resume_args[resume_args.index("--seed") + 1] = "29"
    main(resume_args + ["--resume"])
    mixed = model_id.path(REPO_ROOT / "configs") / "behaviors" / "follow_direction_difficult_terrain.toml"
    # Short diagnostic horizon keeps this integration test bounded while using
    # the complete real heightfield, normalization, optimizer and CSV scorer.
    short_recipe = tmp_path / "combined.toml"
    short_recipe.write_text(re.sub(r"max_episode_steps = \d+", "max_episode_steps = 4", mixed.read_text()))
    arguments = _args(short_recipe, resumed / "model.zip", resumed / "vecnormalize.pkl", adapted, model_id)
    arguments[arguments.index("--eval-episodes") + 1] = "5"
    main(arguments + ["--adapt"])
    reports = [json.loads((output / "run.json").read_text()) for output in (prepared, resumed, adapted)]
    for report, output in zip(reports, (prepared, resumed, adapted), strict=True):
        assert report["status"] == "complete"
        assert ModelId.from_record(report) == model_id
        assert report["parent_stage"] == "locomote"
        assert report["training"]["actual_additional_steps"] == 8
        assert not report["canonical_certification"]
        _verify_bundle(output / "model.zip", output / "vecnormalize.pkl")
    assert reports[0]["preparation"]["max_action_delta"] <= 1e-6
    assert reports[0]["preparation"]["max_value_delta"] <= 1e-6
    assert reports[0]["certification_training_seed"] == reports[1]["certification_training_seed"] == 17
    assert reports[1]["run_seed"] == 29
    assert reports[0]["certification_training_parent_sha256"] == reports[1]["certification_training_parent_sha256"]
    assert reports[2]["certification_training_parent_sha256"] != reports[1]["certification_training_parent_sha256"]
    assert reports[1]["training"]["stage_start_timesteps"] == reports[0]["training"]["stage_start_timesteps"]
    transition = reports[2]["preparation"]["transitions"][-1]
    assert transition["command_weights_preserved"] and transition["optimizer_tensors_preserved"]
    assert reports[2]["evaluation"]
    scored = json.loads((adapted / "evaluation_summary.json").read_text())
    assert {episode["terrain_family"] for episode in scored["episodes"]} == {
        "flat",
        "sloped",
        "bumps",
        "depressions",
        "mixed",
    }
    health_path = adapted / "behavior_eval_robot_health.json"
    train_path = adapted / "behavior_train_robot_health.json"
    if model_id.embodiment == "robot":
        training = json.loads(train_path.read_text())
        assert training["training_rollouts"]["measured_episodes"] == 2
        health = json.loads(health_path.read_text())
        assert model_id.matches(health)
        assert health["evaluation"]["measured_episodes"] == 5
        assert health["evaluation"]["coverage"] == 1
        for measured, episode in zip(health["episodes"], scored["episodes"], strict=True):
            assert measured["episode_seed"] == episode["episode_seed"]
            assert measured["terrain_family"] == episode["terrain_family"]
            assert len(measured["drives"]) == 12
            for drive in measured["drives"]:
                assert drive["duration_s"] == pytest.approx(episode["duration_s"])
                assert drive["peak_context"]["foot_min_n"]
                assert drive["peak_context"]["command_event_id"] == episode["events"][0]["event_id"]
    else:
        assert not health_path.exists() and not train_path.exists()
    assert source_bytes == (checkpoint.read_bytes(), stats.read_bytes())
    panel_hashes = sha256_file(adapted / "model.zip"), sha256_file(adapted / "vecnormalize.pkl")
    panel = evaluate_saved_panel(
        model_path=adapted / "model.zip",
        normalization_path=adapted / "vecnormalize.pkl",
        recipe_path=short_recipe,
        model_id=model_id,
        identity=reports[2]["task_fingerprint"],
        output_dir=tmp_path / "saved-panel",
        run_seed=910001,
        seed_start=920001,
        episodes=5,
    )
    assert (panel["model_sha256"], panel["normalization_sha256"]) == panel_hashes
    assert (sha256_file(adapted / "model.zip"), sha256_file(adapted / "vecnormalize.pkl")) == panel_hashes
    assert panel["protocol"]["environment_run_seed"] == 910001
    assert panel["protocol"]["episode_seeds"] == list(range(920001, 920006))
    assert panel["training_lineage"]["seed"] == 17
    assert panel["training_lineage"]["parent_model_sha256"] == sha256_file(resumed / "model.zip")
    assert panel["training_lineage"]["parent_normalization_sha256"] == sha256_file(resumed / "vecnormalize.pkl")
    assert panel["training_lineage"]["stage_start_timesteps"] == 32
    assert panel["training_lineage"]["num_timesteps"] == 40
    for episode in panel["episodes"]:
        if episode["terrain_family"] == "flat":
            assert episode["terrain"]["family"] == "flat_plane"
        else:
            assert episode["terrain"]["template"] == episode["terrain_family"]
    _, commands, terrain, kwargs = read_recipe(short_recipe, model_id)
    env = create_behavior_env(model_id, commands=commands, terrain=terrain, run_seed=17, **kwargs)
    loaded, normalizer, _ = load_behavior_checkpoint(
        adapted / "model.zip",
        adapted / "vecnormalize.pkl",
        env,
        task_fingerprint=env.task_fingerprint,
        model_id=model_id,
    )
    try:
        assert loaded.num_timesteps == 40
        assert all(torch.isfinite(value).all() for value in loaded.policy.state_dict().values())
        assert any(torch.count_nonzero(loaded.policy.get_submodule(name).weight[:, -3:]) for name in COMMAND_LAYERS)
        raw = normalizer.reset()
        assert np.isfinite(raw).all()
    finally:
        normalizer.close()


def test_robot_eval_only_links_multiple_commands_to_one_drive_record_per_episode(walker, tmp_path):
    model_id, checkpoint, stats = walker
    if model_id.embodiment != "robot":
        pytest.skip("Robot-specific diagnostic")
    recipe = model_id.path(REPO_ROOT / "configs") / "behaviors" / "follow_direction.toml"
    short_recipe = tmp_path / "short.toml"
    short_recipe.write_text(
        re.sub(r"max_episode_steps = \d+", "max_episode_steps = 8", recipe.read_text())
        .replace("switch_interval_s = 6.0", "switch_interval_s = 0.04")
        .replace("switch_jitter_s = 1.0", "switch_jitter_s = 0.0")
    )
    output = tmp_path / "eval"
    args = _args(short_recipe, checkpoint, stats, output, model_id)
    args[args.index("--eval-episodes") + 1] = "1"
    main(args + ["--eval-only"])
    assert not (output / "behavior_train_robot_health.json").exists()
    (episode,) = json.loads((output / "behavior_eval_robot_health.json").read_text())["episodes"]
    assert episode["terrain_family"] == "flat"
    assert episode["observed_commands"] == 4
    assert len(episode["drives"]) == 12
    for drive in episode["drives"]:
        peak = drive["peak_context"]
        assert peak["command_event_id"] == (peak["step"] - 1) // 2


@pytest.mark.parametrize(
    "model_id",
    [m for m in model_ids(backend="stable-baselines3") if m.embodiment == "robot"],
    ids=lambda m: f"{m.species}-{m.embodiment}",
)
def test_terrain_model_swap_preserves_scored_trajectory_and_prior_probe(model_id, tmp_path):
    from environments.shared.behavior_evaluation import evaluate_behavior
    from environments.shared.robot_rollout import RobotRolloutMonitor

    recipe = model_id.path(REPO_ROOT / "configs") / "behaviors" / "follow_direction_difficult_terrain.toml"
    _, commands, terrain, kwargs = read_recipe(recipe, model_id)
    kwargs["max_episode_steps"] = 4

    class FixedPolicy:
        def predict(self, observation, deterministic):
            return np.zeros((1, 12)), None

    def run(path, monitored):
        env = create_behavior_env(model_id, commands=commands, terrain=terrain, run_seed=17, **kwargs)
        surfaces = []

        def probe():
            surfaces.append(env.model is env._plane_model)

        env._substep_probe_hook = probe
        vec = VecNormalize(DummyVecEnv([lambda: RobotRolloutMonitor(env) if monitored else env]))
        try:
            report = evaluate_behavior(
                FixedPolicy(), vec, episode_seeds=[12, 13], output_dir=path, robot_health=monitored
            )
            assert env._substep_probe_hook is probe
        finally:
            vec.close()
        assert set(surfaces) == {True, False}
        return report["episodes"], surfaces, [p.read_bytes() for p in sorted((path / "episodes").glob("*"))]

    assert run(tmp_path / "plain", False) == run(tmp_path / "monitored", True)


def test_explicit_model_cannot_disagree_with_behavior_parent(walker):
    model_id, checkpoint, stats = walker
    other = next(other for other in model_ids() if other != model_id)
    # Check before loading a network: some different models share tensor shapes.
    with pytest.raises(BehaviorCheckpointError, match="task fingerprint and the requested model .* disagree"):
        prepare_behavior_checkpoint(
            checkpoint,
            stats,
            None,
            model_id=other,
            task_fingerprint=model_id.record(),
        )
