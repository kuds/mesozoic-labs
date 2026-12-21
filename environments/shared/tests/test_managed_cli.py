"""Run the actual SB3 notebook form and the CLI through the same configuration checks."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

import pytest

from environments.shared import train
from environments.shared.species_names import model_ids
from environments.shared.swimmer_config import ROLLOUT_STEPS
from environments.shared.swimmer_config import SPECIES as SWIMMERS
from notebook_support.sb3.cli import _parser, add_behavior_argument
from notebook_support.sb3.session import TrainingConfig, TrainingSession

from .notebook_cells import REPO_ROOT
from .test_marine_notebook import _select

LAND = "compsognathus_longipes"
MODELS = [(model.species, model.embodiment) for model in model_ids()] + [(name, "anatomical") for name in SWIMMERS]


def _launch(monkeypatch, species, embodiment, *args):
    argv = ["train", "--species", species, "--embodiment", embodiment, "run", *args]
    monkeypatch.setattr(sys, "argv", argv)
    train._main()


def test_model_help_points_to_both_workflows_without_loading_a_trainer(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--help"])
    monkeypatch.setitem(sys.modules, "environments.shared.train_base", None)
    train._main()
    text = capsys.readouterr().out
    assert "run --help" in text and "Standalone commands" in text
    assert all(name in text for name in SWIMMERS)
    with pytest.raises(SystemExit) as error:
        _launch(monkeypatch, LAND, "anatomical", "--help")
    assert error.value.code == 0
    assert "--mode" in capsys.readouterr().out


def test_behavior_control_preserves_omission_for_batch_resume():
    parser = argparse.ArgumentParser()
    add_behavior_argument(parser)
    assert parser.parse_args([]).behavior is None
    assert parser.parse_args(["--behavior", "recover"]).behavior == "recover"


def test_controls_cover_the_shared_config_without_overriding_defaults():
    parser = _parser(LAND, "anatomical")
    assert vars(parser.parse_args([])) == {}
    controls = {action.dest for action in parser._actions} - {"help", "eval_episodes"}
    runtime = {"species", "embodiment", "auto_disconnect", "use_google_drive"}
    assert controls == {field.name for field in fields(TrainingConfig)} - runtime


@pytest.mark.parametrize("species,embodiment", MODELS)
def test_every_model_uses_the_form_defaults(tmp_path, monkeypatch, species, embodiment):
    form = _select(
        dict(repo_root=tmp_path, IN_COLAB=False),
        SPECIES=species,
        EMBODIMENT=embodiment,
        USE_GOOGLE_DRIVE=False,
        AUTO_DISCONNECT=False,
    )
    launches = []
    monkeypatch.setattr(TrainingSession, "run", lambda self: launches.append(self))
    monkeypatch.setattr(TrainingSession, "report", lambda self, **kwargs: None)
    _launch(monkeypatch, species, embodiment)
    assert len(launches) == 1
    cli = launches[0]
    assert not cli.display_inline and not cli.in_colab
    assert cli.config == form.config
    assert cli.config.critic_phase is False
    assert cli.model_id == form.model_id
    assert cli.runtime is not form.runtime


@pytest.mark.parametrize("species,embodiment", MODELS)
def test_recover_preflight_and_plan_agree_on_every_model(tmp_path, monkeypatch, species, embodiment):
    """Skip storage and archive loading. Resolve real recipes and build the actual pushed environments."""
    from notebook_support.sb3.curriculum import Curriculum

    def open_local(driver):
        driver.trunk_dir = driver.run_dir = driver.plant_identity = None
        driver.auto_trunk = False
        driver.log_base = tmp_path

    monkeypatch.setattr(Curriculum, "open_run", open_local)
    monkeypatch.setattr("environments.shared.policy_loading.sb3_archive_load_preflight", lambda *a, **kw: None)
    monkeypatch.setattr("notebook_support.sb3.session.log_directory", lambda *a, **kw: tmp_path)

    def inspect(session):
        session.open_run()
        plan = session.resolve()
        checks = session.preflight()
        return plan, checks["recovery_force_n"]

    form = _select(
        dict(repo_root=REPO_ROOT, IN_COLAB=False),
        SPECIES=species,
        EMBODIMENT=embodiment,
        BEHAVIOR="recover",
        MODE="preflight",
        USE_GOOGLE_DRIVE=False,
        AUTO_DISCONNECT=False,
    )
    plan, force = inspect(form)
    assert force > 0
    if species in SWIMMERS:
        assert [(node.id, node.budget) for node in plan] == [("recover", ROLLOUT_STEPS)]
    else:
        assert [node.id for node in plan] == ["hold", "recover"]
        assert (plan[-1].parent, plan[-1].gate, plan[-1].budget) == ("hold", "recover_quality/v1", 3_000_000)

    actual = []
    monkeypatch.setattr(TrainingSession, "run", lambda session: actual.append(inspect(session)))
    monkeypatch.setattr(TrainingSession, "report", lambda *a, **kw: None)
    _launch(monkeypatch, species, embodiment, "--mode", "preflight", "--behavior", "recover")
    assert actual == [(plan, force)]


def test_recovery_requires_a_configured_algorithm_before_opening_storage(tmp_path, monkeypatch, capsys):
    species = "tyrannosaurus_rex"
    monkeypatch.setattr(TrainingSession, "open_run", lambda self: pytest.fail("opened storage"))
    with pytest.raises(ValueError, match="no SAC recipe for recover"):
        _select(dict(repo_root=tmp_path, IN_COLAB=False), SPECIES=species, BEHAVIOR="recover", ALGORITHM="sac")
    with pytest.raises(SystemExit) as error:
        _launch(monkeypatch, species, "anatomical", "--behavior", "recover", "--algorithm", "sac")
    assert error.value.code == 2
    assert "no SAC recipe for recover" in capsys.readouterr().err


@pytest.mark.parametrize(
    "settings,arguments",
    [
        ({"CRITIC_PHASE": True}, ["--critic-phase"]),
        *[
            (
                {"SPECIES": species, "CHECKPOINT_EVERY": "50000", "EVAL_FREQ": " 50000 "},
                ["--checkpoint-every", "50000", "--eval-freq", "50000"],
            )
            for species in (LAND, *SWIMMERS)
        ],
        (
            {"MODE": "preflight", "BEHAVIOR": "recover", "RUN_KIND": "screen", "N_ENVS": 2, "TRUNK_FROM": ""},
            [
                "--mode",
                "preflight",
                "--behavior",
                "recover",
                "--run-kind",
                "screen",
                "--n-envs",
                "2",
                "--trunk-from",
                "",
            ],
        ),
        (
            {"MODE": "resume", "RUN_ID": "training", "STAGE_OVERRIDE": "1", "TOTAL_TIMESTEPS": "12345"},
            ["--mode", "resume", "--run-id", "training", "--stage-override", "1", "--total-timesteps", "12345"],
        ),
        (
            {"MODE": "manual", "CHECKPOINT_PATH": "parent.zip", "ADVANCED": {"manual_vecnorm_path": "stats.pkl"}},
            ["--mode", "manual", "--checkpoint-path", "parent.zip", "--manual-vecnorm-path", "stats.pkl"],
        ),
        ({"MODE": "repair", "RUN_ID": "done"}, ["--mode", "repair", "--run-id", "done"]),
        ({"MODE": "publish", "RUN_ID": "done"}, ["--mode", "publish", "--run-id", "done"]),
        ({"MODE": "view", "REPORT_DIR": "/tmp/report"}, ["--mode", "view", "--report-dir", "/tmp/report"]),
        (
            {"BEHAVIOR": "follow_direction", "SEED": 0, "ALGORITHM": "sac", "CHECKPOINT_EVERY": "1024"},
            ["--behavior", "follow_direction", "--seed", "0", "--algorithm", "sac", "--checkpoint-every", "1024"],
        ),
        (
            {"SPECIES": SWIMMERS[0], "EVAL_WORKERS": 1, "EVAL_SEEDS": "0 1", "RECORD_FORCES": False},
            ["--eval-workers", "1", "--eval-seeds", "0 1", "--no-record-forces"],
        ),
    ],
)
def test_the_same_settings_reach_the_same_session(tmp_path, monkeypatch, settings, arguments):
    settings = {"SPECIES": LAND, **settings}
    form = _select(
        dict(repo_root=tmp_path, IN_COLAB=False),
        USE_GOOGLE_DRIVE=False,
        AUTO_DISCONNECT=False,
        **settings,
    )
    calls = []
    monkeypatch.setattr(TrainingSession, "run", lambda self: calls.append(("run", self.config)))
    monkeypatch.setattr(TrainingSession, "report", lambda self, **kwargs: calls.append(("report", self.config)))
    _launch(monkeypatch, settings["SPECIES"], "anatomical", *arguments)
    assert calls == [("run", form.config), ("report", form.config)]


@pytest.mark.parametrize(
    "options,reason",
    [
        (["--mode", "resume"], "RUN_ID"),
        (["--mode", "repair"], "RUN_ID"),
        (["--mode", "publish"], "RUN_ID"),
        (["--mode", "manual", "--checkpoint-path", "test.zip"], "MANUAL_VECNORM_PATH"),
        (["--mode", "view", "--report-dir", "relative"], "REPORT_DIR"),
        (["--n-envs", "0"], "N_ENVS"),
        (["--seed", "-1"], "SEED"),
        (["--total-timesteps", "0"], "TOTAL_TIMESTEPS"),
        (["--eval-freq", "0"], "EVAL_FREQ"),
        (["--eval-episodes", "0"], "eval-episodes"),
        (["--run-kind", "quick_test", "--total-timesteps", "100"], "TOTAL_TIMESTEPS"),
        (["--algorithm", "sac", "--critic-phase"], "CRITIC_PHASE"),
        (["--allow-plant-change"], "ALLOW_PLANT_CHANGE"),
        (["--checkpoint", "bad.zip"], "unrecognized arguments"),
    ],
)
def test_invalid_launch_never_opens_storage(monkeypatch, capsys, options, reason):
    monkeypatch.setattr(TrainingSession, "open_run", lambda self: pytest.fail("opened storage"))
    with pytest.raises(SystemExit) as error:
        _launch(monkeypatch, LAND, "anatomical", *options)
    assert error.value.code == 2
    assert reason in capsys.readouterr().err


def test_gate_failure_stops_before_diagnostic_and_exits_nonzero(monkeypatch, capsys):
    def fail(self):
        raise RuntimeError("Failed gate. See the run report.")

    monkeypatch.setattr(TrainingSession, "run", fail)
    monkeypatch.setattr(TrainingSession, "report", lambda self, **kwargs: pytest.fail("unexpected evaluation"))
    with pytest.raises(SystemExit) as error:
        _launch(monkeypatch, LAND, "anatomical")
    assert error.value.code == 1
    assert "Failed gate" in capsys.readouterr().err
