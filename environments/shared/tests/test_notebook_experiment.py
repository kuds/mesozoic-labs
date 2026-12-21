"""Training recipes shown by the notebook come from the selected task or the loaded archive."""

import json
import zipfile
from unittest.mock import patch

import pytest

from environments.shared.config import load_all_stages
from environments.shared.constants import DEFAULT_EVAL_FREQ
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import marine_training
from notebook_support.sb3.curriculum import Curriculum
from notebook_support.sb3.experiment import stage_settings
from notebook_support.sb3.session import TrainingConfig, TrainingSession


def _staged_session(tmp_path, monkeypatch, **options):
    def open_run(driver):
        driver.run_dir = driver.log_base = tmp_path
        driver.checkpoint_selection_seed = 2042
        driver.evaluation_seed = 3042
        driver.hardware_label = driver._active_run_id = "test"
        driver.plant_identity = None

    def resolve(driver):
        driver.manifest = load_stage_manifest(driver.model_id)
        driver.chain = driver.manifest.chain_for("locomote")
        driver.target_node = driver.chain[-1]
        if driver.config.mode == "manual":
            driver.chain = (driver.target_node,)
        driver.stage_configs = load_all_stages(driver.model_id)

    monkeypatch.setattr(Curriculum, "open_run", open_run)
    monkeypatch.setattr(Curriculum, "resolve", resolve)
    monkeypatch.setattr(Curriculum, "preflight", lambda driver: {})
    session = TrainingSession(tmp_path)
    session.configure(
        TrainingConfig(species="compsognathus_longipes", embodiment="robot", behavior="locomote", **options)
    )
    session.open_run()
    session.resolve()
    session.preflight()
    return session


@pytest.mark.parametrize("algorithm", ("ppo", "sac"))
def test_staged_settings_follow_the_selected_optimizer_and_are_detached(tmp_path, monkeypatch, algorithm):
    session = _staged_session(tmp_path, monkeypatch, algorithm=algorithm, n_envs=3, run_kind="quick_test")
    hold, locomote = [stage_settings(session, stage) for stage in session.plan]
    original = load_all_stages(session.model_id)
    assert hold["hyperparameters"] == original[1][f"{algorithm}_kwargs"]
    assert hold["evaluation"]["episodes"] == 40
    assert hold["evaluation"]["repeat_seed"] == hold["evaluation"]["initial_seed"] == 1042
    assert hold["evaluation"]["interval_steps"] == (50_000 // 3) * 3
    assert hold["evaluation"]["checkpoint_interval_steps"] == (10_000 // 3) * 3
    assert hold["budget"] == 50_000 and hold["n_envs"] == 3
    if algorithm == "ppo":
        assert hold["rollout_steps"] == 3 * original[1]["ppo_kwargs"]["n_steps"]
        assert hold["rounded_budget"] == 52_224
    else:
        assert hold["rollout_steps"] is None and hold["rounded_budget"] is None
    assert locomote["environment"]["command_config"]["cruise_speed"] == 0.04
    hold["hyperparameters"]["policy_kwargs"]["net_arch"][0] = 999
    locomote["environment"]["command_config"]["cruise_speed"] = 1.0
    assert session._curriculum.stage_configs == original
    json.dumps([hold, locomote], allow_nan=False)


@pytest.mark.parametrize("algorithm", ("ppo", "sac"))
@pytest.mark.parametrize("budget", (1, 65_536))
def test_custom_timesteps_apply_per_stage_across_all_environments(tmp_path, monkeypatch, algorithm, budget):
    session = _staged_session(tmp_path, monkeypatch, algorithm=algorithm, n_envs=4, total_timesteps=budget)
    assert len(session.plan) == 2
    for stage in session.plan:
        recipe = stage_settings(session, stage)
        assert (recipe["budget"], recipe["unit"]) == (budget, "timesteps")
        if budget == 1 and algorithm == "ppo":
            assert recipe["evaluation"]["interval_steps"] == recipe["rollout_steps"] == recipe["rounded_budget"]
        else:
            assert recipe["evaluation"]["interval_steps"] == max(4, budget)


@pytest.mark.parametrize(("requested", "actual"), [(16_384, 16_383), (1, 3)])
def test_checkpoint_interval_is_independent_of_evaluation_and_counts_vector_steps(
    tmp_path, monkeypatch, requested, actual
):
    session = _staged_session(tmp_path, monkeypatch, n_envs=3, checkpoint_every=requested)
    for stage in session.plan:
        settings = stage_settings(session, stage)["evaluation"]
        assert settings["checkpoint_interval_steps"] == actual
        assert settings["interval_steps"] == 99_999


def test_periodic_resume_keeps_the_callback_interval_and_has_no_known_remaining_budget(tmp_path, monkeypatch):
    session = _staged_session(
        tmp_path, monkeypatch, mode="resume", run_id="original", run_kind="quick_test", stage_override=1
    )
    resumed, following = [stage_settings(session, stage) for stage in session.plan]
    assert resumed["rounded_budget"] is None
    assert resumed["evaluation"]["interval_steps"] == DEFAULT_EVAL_FREQ
    assert following["rounded_budget"] is not None
    assert following["evaluation"]["interval_steps"] == 50_000


@pytest.mark.parametrize("mode", ("train", "resume"))
def test_configured_evaluation_and_save_intervals_reach_the_trainer(tmp_path, monkeypatch, mode):
    session = _staged_session(
        tmp_path, monkeypatch, mode=mode, run_id="trial", checkpoint_every=75_000, eval_freq=50_000
    )
    stage = session.plan[-1]
    preview = stage_settings(session, stage)["evaluation"]
    session._curriculum.prepare_trainer()
    load = {}
    if mode == "resume":
        stats = tmp_path / "stats.pkl"
        stats.touch()
        load = {"load_path": "policy.zip", "vecnorm_path": str(stats)}
    with patch("environments.shared.train_base.train", side_effect=InterruptedError) as train:
        with pytest.raises(InterruptedError):
            session._curriculum.train_stage(
                2, stage.budget, run_dir=tmp_path, task_load_mode="resume_same_stage", **load
            )
    assert preview["interval_steps"] == train.call_args.kwargs["eval_freq"] == 50_000
    assert preview["checkpoint_interval_steps"] == train.call_args.kwargs["save_freq"] == 75_000


@pytest.mark.parametrize(
    "load_mode, expected", [(None, 50_000), ("initialize_next_stage", 50_000), ("resume_same_stage", DEFAULT_EVAL_FREQ)]
)
def test_manual_preview_matches_the_interval_sent_to_training(tmp_path, monkeypatch, load_mode, expected):
    inputs = {}
    if load_mode:
        stats = tmp_path / "stats.pkl"
        stats.touch()
        inputs = dict(checkpoint_path="policy.zip", manual_vecnorm_path=str(stats), manual_load_mode=load_mode)
    session = _staged_session(tmp_path, monkeypatch, mode="manual", run_kind="quick_test", n_envs=4, **inputs)
    (stage,) = session.plan
    preview = stage_settings(session, stage)["evaluation"]["interval_steps"]
    session._curriculum.prepare_trainer()
    with patch("environments.shared.train_base.train", side_effect=InterruptedError) as train:
        with pytest.raises(InterruptedError):
            session._curriculum.manual()
    assert preview == train.call_args.kwargs["eval_freq"] == expected


def _policy_session(tmp_path, monkeypatch, **options):
    session = TrainingSession(tmp_path)
    session.configure(TrainingConfig(species="keuppia_levante", embodiment="anatomical", **options))
    session.open_run()
    (stage,) = session.resolve()
    with pytest.raises(RuntimeError, match="preflight"):
        stage_settings(session, stage)
    monkeypatch.setattr(marine_training, "preflight", lambda *args, **kwargs: {})
    session.preflight()
    return session, stage


def test_fresh_ppo_uses_the_runners_settings_and_rounds_up(tmp_path, monkeypatch):
    from examples.shared.train_marine import PPO_KWARGS

    rollout = PPO_KWARGS["n_steps"]
    assert rollout == 5_120
    session, stage = _policy_session(
        tmp_path, monkeypatch, total_timesteps=rollout + 1, eval_seeds="9 11", eval_workers=4
    )
    settings = stage_settings(session, stage)
    assert PPO_KWARGS.items() <= settings["hyperparameters"].items()
    assert settings["environment"]["decision_s"] == 0.01 and settings["environment"]["timestep_s"] == 0.002
    assert settings["evaluation"]["checkpoint_interval_steps"] == settings["evaluation"]["interval_steps"] == 16_384
    assert settings["evaluation"]["seeds"] == [9, 11] and settings["evaluation"]["workers"] == 2
    assert (settings["n_envs"], settings["rollout_steps"], settings["rounded_budget"]) == (1, rollout, 2 * rollout)
    assert not list(tmp_path.iterdir())
    session.open_run()
    with pytest.raises(RuntimeError, match="current plan"):
        stage_settings(session, stage)


def test_checkpoint_settings_read_numbers_without_loading_the_policy(tmp_path, monkeypatch):
    numeric = {"gamma": 0.99, "n_steps": 128, "batch_size": 16}
    path = tmp_path / "policy.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({**numeric, "learning_rate": {":serialized:": "not executable"}}))
    before = path.read_bytes()
    session, stage = _policy_session(
        tmp_path, monkeypatch, mode="resume", total_timesteps=129, checkpoint_path="policy"
    )
    settings = stage_settings(session, stage)
    assert settings["hyperparameters"] == numeric
    assert settings["rollout_steps"] == 128 and settings["rounded_budget"] == 256
    assert path.read_bytes() == before


def test_view_never_builds_or_imports_a_training_recipe(tmp_path, monkeypatch):
    session, stage = _policy_session(tmp_path, monkeypatch)
    session.configure(
        TrainingConfig(species="keuppia_levante", embodiment="anatomical", mode="view", report_dir=str(tmp_path))
    )
    with pytest.raises(RuntimeError, match="mode"):
        stage_settings(session, stage)
