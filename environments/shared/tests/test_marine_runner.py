"""The notebook can check a swimmer configuration before Colab fetches its assets."""

from dataclasses import replace

import pytest

from examples.shared import swimming
from notebook_support.sb3 import marine_training
from notebook_support.sb3.session import TrainingConfig, TrainingSession


def test_sparse_checkout_choices_match_trainer():
    assert marine_training.SPECIES == swimming.SPECIES
    assert marine_training.BEHAVIORS == swimming.BEHAVIORS


@pytest.mark.parametrize("species", swimming.SPECIES)
def test_worker_and_notebook_share_the_swimmer_tree_and_training_arguments(tmp_path, monkeypatch, species):
    config = TrainingConfig(species=species, embodiment="anatomical", behavior="follow_direction")
    tree = tmp_path / "logs" / marine_training.run_tree(species, config.behavior)
    assert tree == tmp_path / "logs" / "marine" / species / "follow_direction"
    calls = []
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args: calls.append(args))
    for output in (None, tree / "reserved"):
        session = TrainingSession(tmp_path)
        session.swimmer_output = output
        session.configure(config)
        assert session.open_run() == output
        session.run()
        assert session.run_dir == calls[-1][1]
    (_, default, args), (_, reserved, worker_args) = calls
    assert default.parent == tree and default != reserved
    assert reserved == tree / "reserved"
    assert worker_args == args


@pytest.mark.parametrize(
    ("changes", "setting"),
    [
        ({"n_envs": 8}, "N_ENVS"),
        ({"run_kind": "quick_test"}, "RUN_KIND"),
        ({"run_id": "repeat"}, "RUN_ID"),
        ({"trunk_from": "other-run"}, "TRUNK_FROM"),
        ({"stage_override": "hold"}, "STAGE_OVERRIDE"),
        ({"total_timesteps": 1.5}, "TOTAL_TIMESTEPS"),
        ({"record_forces": "false"}, "RECORD_FORCES"),
        ({"allow_plant_change": "yes"}, "ALLOW_PLANT_CHANGE"),
        ({"eval_seeds": ""}, "EVAL_SEEDS"),
        ({"eval_seeds": "3,4"}, "EVAL_SEEDS"),
        ({"mode": "view"}, "Viewing reports"),
    ],
)
def test_invalid_launch_fails_before_sparse_checkout(tmp_path, changes, setting):
    config = TrainingConfig(species=swimming.SPECIES[0], embodiment="anatomical", behavior="hold", **changes)
    with pytest.raises(ValueError, match=setting):
        marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("changes", "options", "setting"),
    [
        ({"total_timesteps": 0, "checkpoint_path": " "}, ["--timesteps", "0"], "CHECKPOINT"),
        ({"total_timesteps": -1}, ["--timesteps", "-1"], "TOTAL_TIMESTEPS"),
        ({"checkpoint_every": -1}, ["--checkpoint-every", "-1"], "CHECKPOINT_EVERY"),
        ({"eval_workers": 0}, ["--workers", "0"], "EVAL_WORKERS"),
        ({"seed": -1}, ["--seed", "-1"], "SEED"),
        ({"eval_seeds": "1 -2"}, ["--eval-seeds", "1", "-2"], "EVAL_SEEDS"),
        ({"eval_seeds": "1 01"}, ["--eval-seeds", "1", "01"], "EVAL_SEEDS"),
        ({"eval_seeds": "3 4", "seed": 4}, ["--eval-seeds", "3", "4", "--seed", "4"], "EVAL_SEEDS"),
    ],
)
def test_cli_and_notebook_reject_invalid_runs_before_writing(tmp_path, capsys, changes, options, setting):
    from examples.shared import train_marine

    config = TrainingConfig(species=swimming.FIN, embodiment="anatomical", **changes)
    with pytest.raises(ValueError, match=setting) as error:
        marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False)
    with pytest.raises(SystemExit) as cli:
        train_marine.main([config.species, "--output", str(tmp_path / "run"), *options])
    assert cli.value.code == 2
    assert str(error.value) in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_checkpoint_only_can_replay_training_seed(tmp_path, monkeypatch):
    config = TrainingConfig(
        species=swimming.SPECIES[1],
        embodiment="anatomical",
        behavior="follow_direction",
        seed=123,
        auto_disconnect=False,
        total_timesteps=0,
        checkpoint_path=" /saved run/model.zip ",
        checkpoint_every=0,
        eval_workers=1,
        eval_seeds="123   456",
        record_forces=False,
    )
    calls = []
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args: calls.append(args))
    output = marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False)

    [(root, result, args)] = calls
    assert root == tmp_path and result == output
    assert output.parent == tmp_path / "logs" / "marine" / config.species / config.behavior
    assert args[args.index("--timesteps") + 1] == "0"
    assert args[args.index("--checkpoint") + 1] == "/saved run/model.zip"
    assert args[args.index("--checkpoint-every") + 1] == "0"
    assert args[args.index("--workers") + 1] == "1"
    i = args.index("--eval-seeds")
    assert args[i + 1 : i + 3] == ["123", "456"]
    assert "--no-record-forces" in args and "--allow-plant-change" not in args
    marine_training.train(tmp_path, tmp_path / "logs", replace(config, allow_plant_change=True), in_colab=False)
    assert "--allow-plant-change" in calls[-1][2]


@pytest.mark.parametrize("species", swimming.SPECIES)
@pytest.mark.parametrize("behavior", swimming.BEHAVIORS)
def test_preflight_and_baseline_use_the_selected_model(species, behavior, capsys, monkeypatch):
    from pathlib import Path

    from examples.shared.train_marine import Task

    config = TrainingConfig(species=species, embodiment="anatomical", behavior=behavior, seed=17)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *_: pytest.fail("preflight launched a job"))
    checks = marine_training.preflight(Path(__file__).resolve().parents[3], config, in_colab=False)
    assert checks["archive"] is None
    assert checks["observation_shape"][0] > 0
    assert checks["controls"] == Task(species, behavior).actions
    assert ", ".join(Task(species, behavior).actions) in capsys.readouterr().out
    metrics = marine_training.baseline(config)
    first = capsys.readouterr().out
    assert metrics["seed"] == 17 and metrics["steps"] == 1
    assert metrics["info"] and "seed 17" in first and f"reward {metrics['reward']:.4f}" in first
    assert marine_training.baseline(config)["reward"] == metrics["reward"]
    assert capsys.readouterr().out == first


def _archive(path, **metadata):
    import json
    from zipfile import ZipFile

    with ZipFile(path, "w") as z:
        z.writestr("data", json.dumps({"clip_range": 0.2, "n_epochs": 2, "marine_decision_s": 0.01, **metadata}))
        z.writestr("policy.pth", b"not a policy")


@pytest.mark.parametrize("name", ["saved model", "saved model.zip"])
def test_preflight_reads_checkpoint_metadata_relative_to_checkout(tmp_path, name, monkeypatch, capsys):
    from examples.shared.marine_plant import current_plant

    config = TrainingConfig(species=swimming.SPECIES[0], embodiment="anatomical", checkpoint_path=name)
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    archive = tmp_path / "saved model.zip"
    _archive(archive, marine_species=config.species, marine_behavior="hold", marine_plant=current_plant(config.species))
    checks = marine_training.preflight(tmp_path, config, in_colab=False)
    assert checks["archive"].path == archive
    assert not checks["archive"].bytecode_members
    assert str(archive) in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize("interval", [None, 0.1])
def test_plant_override_cannot_resume_a_different_or_unknown_control_rate(tmp_path, interval):
    from examples.shared.marine_plant import current_plant
    from examples.shared.train_marine import Task, check_checkpoint

    task = Task()
    archive = tmp_path / "old.zip"
    tags = {"marine_decision_s": interval}
    plant = current_plant(task.species)
    _archive(archive, marine_species=task.species, marine_behavior="hold", marine_plant=plant, **tags)
    with pytest.raises(ValueError, match="decision interval"):
        check_checkpoint(archive.read_bytes(), task, training=True, allow_plant_change=True)


def test_preflight_refuses_missing_or_corrupt_checkpoint(tmp_path, monkeypatch):
    from environments.shared.policy_loading import PolicyLoadError

    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    config = TrainingConfig(species=swimming.SPECIES[0], embodiment="anatomical", checkpoint_path="missing")
    with pytest.raises(ValueError, match="CHECKPOINT"):
        marine_training.preflight(tmp_path, config, in_colab=False)
    assert not list(tmp_path.iterdir())
    (tmp_path / "missing.zip").write_text("invalid archive")
    with pytest.raises(PolicyLoadError, match="checkpoint metadata"):
        marine_training.preflight(tmp_path, config, in_colab=False)


def test_preflight_refuses_a_checkpoint_from_another_plant_unless_allowed(tmp_path, monkeypatch, capsys):
    from examples.shared.marine_plant import PlantChangeError, current_plant

    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    species = swimming.SPECIES[1]
    current = current_plant(species)
    changed = dict(current, sha256="0" * 64, components=dict(current["components"]))
    changed["components"]["sites.site_pos"] = "0" * 16
    for name, data in (("same", {"marine_plant": current}), ("other", {"marine_plant": changed}), ("old", {})):
        _archive(tmp_path / f"{name}.zip", marine_species=species, marine_behavior="hold", **data)
    config = TrainingConfig(species=species, embodiment="anatomical", checkpoint_path="same.zip")
    marine_training.preflight(tmp_path, config, in_colab=False)
    assert f"plant {current['sha256'][:12]}" in capsys.readouterr().out
    with pytest.raises(PlantChangeError, match="sites.site_pos changed"):
        marine_training.preflight(tmp_path, replace(config, checkpoint_path="other"), in_colab=False)
    with pytest.warns(UserWarning, match="plant change is allowed"):
        marine_training.preflight(
            tmp_path, replace(config, checkpoint_path="other", allow_plant_change=True), in_colab=False
        )
    with pytest.raises(PlantChangeError, match="no plant fingerprint"):
        marine_training.preflight(
            tmp_path, replace(config, checkpoint_path="old", allow_plant_change=True), in_colab=False
        )


def test_preflight_requires_the_same_task_tags_as_the_trainer(tmp_path, monkeypatch):
    from examples.shared.marine_plant import current_plant

    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    config = TrainingConfig(
        species=swimming.FIN,
        embodiment="anatomical",
        behavior="follow_direction",
        checkpoint_path="parent",
        allow_plant_change=True,
    )
    archive = tmp_path / "parent.zip"
    plant = current_plant(config.species)
    for tags in ({}, {"marine_species": config.species}, {"marine_behavior": "hold"}):
        _archive(archive, marine_plant=plant, **tags)
        with pytest.raises(ValueError, match="marine_species and marine_behavior"):
            marine_training.preflight(tmp_path, config, in_colab=False)
    _archive(archive, marine_plant=plant, marine_species=config.species, marine_behavior=config.behavior)
    with pytest.raises(ValueError, match="3D follow_direction"):
        marine_training.preflight(tmp_path, config, in_colab=False)
    _archive(archive, marine_plant=plant, marine_species=config.species, marine_behavior="hold")
    marine_training.preflight(tmp_path, config, in_colab=False)
    with pytest.raises(ValueError, match="cannot be used"):
        marine_training.preflight(tmp_path, replace(config, total_timesteps=0), in_colab=False)


def test_baseline_rejects_a_masked_physics_failure_and_closes_the_env(monkeypatch):
    import numpy as np

    closed = []

    def failed_step(env, action):
        assert np.array_equal(action, np.zeros_like(action))
        return env.last_obs, -10.0, True, False, {"physics_failure": True, "first_failure": "bad_state"}

    monkeypatch.setattr(swimming.SwimmingEnv, "step", failed_step)
    monkeypatch.setattr(swimming.SwimmingEnv, "close", lambda env: closed.append(env))
    config = TrainingConfig(species=swimming.SPECIES[1], embodiment="anatomical", behavior="hold")
    with pytest.raises(RuntimeError, match="bad_state"):
        marine_training.baseline(config)
    assert len(closed) == 1
