"""Unit tests for the unified training entry point (``environments/shared/train.py``).

The module is a thin argv shim: it pulls ``--species <id> --embodiment <id>``
out of ``sys.argv``, resolves the model's config, and hands the remainder to
:func:`environments.shared.train_base.main`.  It deliberately defers those two
imports to call time so that ``--help``-style misuse fails fast without dragging
in the training stack.

That deferral is also what makes these tests cheap: patching ``main`` and
``get_species_config`` on their *owning modules* is enough, because the
function-level ``from ... import`` statements read the attributes fresh on every
call.  No stable-baselines3 required, and no training is ever started.  The
refusal of retired IDs and aliases lives in ``test_retired_species_identifiers.py``.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from environments.shared import train as train_entry
from environments.shared.model_id import ModelId
from environments.shared.species_names import species_ids

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
VELOCIRAPTOR_MONGOLIENSIS_ARGS = ["--species", "velociraptor_mongoliensis", "--embodiment", "anatomical"]
TYRANNOSAURUS_REX_ARGS = ["--species", "tyrannosaurus_rex", "--embodiment", "anatomical"]


@pytest.fixture
def recorded_run(monkeypatch):
    """Replace the two names ``_main`` imports, recording what they receive.

    ``argv_at_main`` is captured inside the fake rather than after ``_main``
    returns, because ``_main`` mutates ``sys.argv`` in place and the assertion
    that matters is what the downstream argparse would have seen.
    """
    calls: dict = {}

    def fake_get_species_config(model_id):
        calls["model_id"] = model_id
        return f"config-for-{model_id}"

    def fake_main(config):
        calls["config"] = config
        calls["argv_at_main"] = list(sys.argv)

    monkeypatch.setattr("environments.shared.species_registry.get_species_config", fake_get_species_config)
    monkeypatch.setattr("environments.shared.train_base.main", fake_main)
    return calls


class TestModelFlagValidation:
    """Misuse of --species or --embodiment must fail loudly instead of reaching train_base."""

    def test_missing_species_flag_exits_with_usage(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["train.py", "--embodiment", "anatomical", "train", "--stage", "1"])

        with pytest.raises(SystemExit) as excinfo:
            train_entry._main()

        assert excinfo.value.code == 2
        stderr = capsys.readouterr().err
        assert "--species" in stderr
        # The usage text is the only place a user learns the valid IDs.
        for species in species_ids():
            assert species in stderr

    def test_missing_embodiment_flag_exits_without_a_default(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["train.py", "--species", "tyrannosaurus_rex", "train"])

        with pytest.raises(SystemExit) as excinfo:
            train_entry._main()

        assert excinfo.value.code == 2
        assert "--embodiment" in capsys.readouterr().err

    def test_species_flag_without_a_value_exits(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["train.py", "train", "--embodiment", "anatomical", "--species"])

        with pytest.raises(SystemExit) as excinfo:
            train_entry._main()

        assert excinfo.value.code == 2
        assert "expected one argument" in capsys.readouterr().err

    def test_an_embodiment_the_species_lacks_is_refused(self, monkeypatch, capsys, missing_model_id):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train.py", "--species", missing_model_id.species, "--embodiment", missing_model_id.embodiment, "train"],
        )

        with pytest.raises(SystemExit) as excinfo:
            train_entry._main()

        assert excinfo.value.code == 2
        assert f"{missing_model_id.species} has no {missing_model_id.embodiment!r} embodiment" in (
            capsys.readouterr().err
        )

    def test_an_unknown_species_is_refused(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["train.py", "--species", "stegosaurus_stenops", "--embodiment", "anatomical"])

        with pytest.raises(SystemExit) as excinfo:
            train_entry._main()

        assert excinfo.value.code == 2
        assert "invalid choice: 'stegosaurus_stenops'" in capsys.readouterr().err

    def test_validation_failure_does_not_reach_train_base(self, monkeypatch, recorded_run):
        monkeypatch.setattr(sys, "argv", ["train.py", "train"])

        with pytest.raises(SystemExit):
            train_entry._main()

        assert recorded_run == {}


class TestHandoffToTrainBase:
    """The model is resolved, and both flag pairs are removed before hand-off."""

    def test_model_is_resolved_and_its_config_passed_to_main(self, monkeypatch, recorded_run):
        monkeypatch.setattr(sys, "argv", ["train.py", *VELOCIRAPTOR_MONGOLIENSIS_ARGS, "train", "--stage", "1"])

        train_entry._main()

        assert recorded_run["model_id"] == VELOCIRAPTOR_MONGOLIENSIS
        assert recorded_run["config"] == "config-for-velociraptor_mongoliensis/anatomical"

    def test_model_flags_are_stripped_before_main_parses_argv(self, monkeypatch, recorded_run):
        monkeypatch.setattr(sys, "argv", ["train.py", *VELOCIRAPTOR_MONGOLIENSIS_ARGS, "train", "--stage", "1"])

        train_entry._main()

        assert recorded_run["argv_at_main"] == ["train.py", "train", "--stage", "1"]

    def test_model_flags_are_stripped_from_the_middle_of_argv(self, monkeypatch, recorded_run):
        monkeypatch.setattr(sys, "argv", ["train.py", "curriculum", *TYRANNOSAURUS_REX_ARGS, "--n-envs", "4"])

        train_entry._main()

        assert recorded_run["argv_at_main"] == ["train.py", "curriculum", "--n-envs", "4"]

    def test_model_flags_are_stripped_from_the_end_of_argv(self, monkeypatch, recorded_run):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train.py", "curriculum", "--species", "dibothrosuchus_elaphros", "--embodiment", "anatomical"],
        )

        train_entry._main()

        assert recorded_run["argv_at_main"] == ["train.py", "curriculum"]

    def test_program_name_survives_the_rewrite(self, monkeypatch, recorded_run):
        """argv[0] feeds argparse's usage line, so it must not be dropped."""
        monkeypatch.setattr(sys, "argv", ["/path/to/train.py", *TYRANNOSAURUS_REX_ARGS, "train"])

        train_entry._main()

        assert recorded_run["argv_at_main"][0] == "/path/to/train.py"


class TestRepositoryRootBootstrap:
    """``_repo_root`` is computed from ``__file__`` by parent depth.

    Depth-counted paths silently change meaning when a module moves, so pin the
    resolved directory against landmarks rather than trusting the arithmetic.
    """

    def test_repo_root_resolves_to_the_repository(self):
        root = Path(train_entry._repo_root)

        assert (root / "pyproject.toml").is_file()
        assert (root / "environments" / "shared" / "train.py").is_file()

    def test_repo_root_is_on_sys_path(self):
        assert train_entry._repo_root in sys.path

    def test_repo_root_is_inserted_when_it_is_missing(self, monkeypatch):
        """The guarded insert is a no-op under pytest, where the root is already
        importable.  It earns its keep for ``python environments/shared/train.py``,
        so drive that branch by reloading with the root taken off ``sys.path``.
        """
        root = train_entry._repo_root
        monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != root])
        assert root not in sys.path

        importlib.reload(train_entry)

        assert sys.path[0] == root


class TestModuleExecution:
    """The ``__main__`` guard is the real entry point; exercise it as one."""

    def test_running_the_module_without_a_model_fails_with_usage(self):
        result = subprocess.run(
            [sys.executable, "-m", "environments.shared.train", "train"],
            capture_output=True,
            text=True,
            cwd=train_entry._repo_root,
        )

        assert result.returncode == 2
        assert "--species" in result.stderr
        assert "--embodiment" in result.stderr


class TestCliOverridesAndEnvCountDefaults:
    """Regressions for cli.py --override parsing and --n-envs algorithm defaults."""

    def test_apply_overrides_rejects_entry_without_equals(self):
        from environments.shared.cli import _apply_overrides

        stage_configs = {1: {"env_kwargs": {"alive_bonus": 1.0}, "ppo_kwargs": {}, "curriculum_kwargs": {}}}
        with pytest.raises(ValueError, match="must use KEY=VALUE syntax"):
            _apply_overrides(stage_configs, ["env.alive_bonus"])

    def test_repeated_override_flags_accumulate_and_sac_preserves_explicit_n_envs(self, monkeypatch):
        from environments.shared import cli, train_base
        from environments.shared.species_registry import get_species_config

        captured: dict = {}

        def fake_train(species_cfg, stage_configs, **kwargs):
            captured["kwargs"] = kwargs
            captured["stage_configs"] = stage_configs

        monkeypatch.setattr(train_base, "train", fake_train)
        species_cfg = get_species_config(VELOCIRAPTOR_MONGOLIENSIS)

        # Explicit --algorithm sac --n-envs 4 must preserve 4, and repeated --override flags must both apply.
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "train",
                "--stage",
                "1",
                "--algorithm",
                "sac",
                "--n-envs",
                "4",
                "--override",
                "env.alive_bonus=2.5",
                "--override",
                "sac.learning_rate=0.0005",
            ],
        )
        cli.main(species_cfg)
        assert captured["kwargs"]["n_envs"] == 4
        assert captured["stage_configs"][1]["env_kwargs"]["alive_bonus"] == pytest.approx(2.5)
        assert captured["stage_configs"][1]["sac_kwargs"]["learning_rate"] == pytest.approx(0.0005)

        # Omitting --n-envs with --algorithm sac defaults to 8.
        captured.clear()
        monkeypatch.setattr(sys, "argv", ["train.py", "train", "--stage", "1", "--algorithm", "sac"])
        cli.main(species_cfg)
        assert captured["kwargs"]["n_envs"] == 8
