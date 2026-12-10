"""Decision D-D82's rename, read through the real tables and the committed files.

The behaviors took their role names: the labels ``stance`` and ``walk`` became
``hold`` and ``locomote``; the stage ids ``stance``, ``locomotion`` and
``recovery`` became ``hold``, ``locomote`` and ``recover``, with their configs
and run folders; and the gate kinds ``stance_quality/v1``, ``/v2``,
``stance_quality_heading/v1`` and ``recovery_quality/v1`` became
``hold_quality/v1``, ``/v2``, ``hold_quality_heading/v1`` and
``recover_quality/v1``.  An old name is refused naming the new one, never
aliased (decision D-D82 (5)), and results saved under an old name do not
resolve (D-D82 (6)).  Nothing here enters a synthetic retired name or
monkeypatches a table: each test reads ``RETIRED_RECIPE_LABELS``,
``RETIRED_STAGE_IDS`` and ``RENAMED_GATE_KINDS`` as committed, and every
expected text is the library's own.  Each test fails on the tree before the
rename (d847cc7), whose tables held none of these names.
"""

from __future__ import annotations

import ast
import contextlib
import io
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

from .notebook_cells import REPO_ROOT, code_cell

MODEL_IDS = model_ids()
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
#: The models whose manifest declares a recover node: hold -> recover and hold -> locomote.
RECOVER_MODELS = (
    TYRANNOSAURUS_REX,
    ModelId("compsognathus_longipes", "anatomical"),
    ModelId("compsognathus_longipes", "robot"),
)


def _model_name(model_id: ModelId) -> str:
    return f"{model_id.species}-{model_id.embodiment}"


#: The pointer each retired recipe label is refused with: one hop to the label in use, with its history.
LABEL_POINTERS = {
    "stance": "'stance' was renamed to 'hold' (decision D-D82); use 'hold'",
    "walk": "'walk' was renamed to 'locomote' (decision D-D82); use 'locomote'",
    "stand": "'stand' was renamed to 'stance' (decision D-D38) and 'stance' to 'hold' (decision D-D82); use 'hold'",
    "hunt": (
        "'hunt' was removed with every node it labelled (decision D-D59) and 'walk', the behavior those nodes were "
        "trained from, was renamed to 'locomote' (decision D-D82); use 'locomote'"
    ),
}
#: The pointer each retired stage id is refused with.
STAGE_ID_POINTERS = {
    "stance": "'stance' was renamed to 'hold' (decision D-D82); use 'hold'",
    "locomotion": "'locomotion' was renamed to 'locomote' (decision D-D82); use 'locomote'",
    "recovery": "'recovery' was renamed to 'recover' (decision D-D82); use 'recover'",
}
#: Each renamed gate kind and its new name.
RENAMED_KINDS = {
    "stance_quality/v1": "hold_quality/v1",
    "stance_quality/v2": "hold_quality/v2",
    "stance_quality_heading/v1": "hold_quality_heading/v1",
    "recovery_quality/v1": "recover_quality/v1",
}


def _renamed_kind_message(old: str) -> str:
    new = RENAMED_KINDS[old]
    return (
        f"gate_kind {old!r} was renamed to {new!r} (decision D-D82); use {new!r} (no reader accepts both names, so "
        "a frozen record declaring the old one cannot be re-judged: retrain the stage)"
    )


def _folder_message(name: str, old: str) -> str:
    """``retired_stage_dir_message``'s text for folder *name* named with the retired stage id *old*."""
    return (
        f"folder {name!r} predates the rename of its stage id, so it does not resolve: "
        f"{STAGE_ID_POINTERS[old].split('; use ')[0]}; results saved under a retired stage id are not migrated"
    )


def _stage_references(model_id: ModelId) -> dict:
    """The model's ``load_all_stages`` keys, each with an empty config, for the command line with the trainers mocked."""
    return {entry.reference: {} for entry in load_stage_manifest(model_id).stages}


def _command_line_error(model_id: ModelId, argv: list[str]) -> str:
    """The last stderr line of ``cli.main`` refusing *argv* (exit 2), the trainers and stage loading mocked."""
    from environments.shared.cli import main

    species_cfg = MagicMock()
    species_cfg.model_id = model_id
    species_cfg.stage_descriptions = "1=hold, 2=locomote"
    train = MagicMock()
    train_curriculum = MagicMock()
    stderr = io.StringIO()
    with (
        patch("environments.shared.config.load_all_stages", MagicMock(return_value=_stage_references(model_id))),
        patch("environments.shared.train_base.train", train),
        patch("environments.shared.train_base.train_curriculum", train_curriculum),
        patch("sys.argv", ["prog", *argv]),
        contextlib.redirect_stderr(stderr),
        pytest.raises(SystemExit) as excinfo,
    ):
        main(species_cfg)
    assert excinfo.value.code == 2
    train.assert_not_called()
    train_curriculum.assert_not_called()
    return stderr.getvalue().splitlines()[-1]


class TestRetiredLabels:
    """Item 1: ``stance``, ``walk``, ``stand`` and ``hunt`` are refused with one-hop pointers wherever a behavior
    is named: the manifest, ``curriculum --target``, the notebook's resolve cell and the species manifest."""

    @pytest.mark.parametrize("label", list(LABEL_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_every_manifest_refuses_the_label(self, model_id, label):
        manifest = load_stage_manifest(model_id)
        with pytest.raises(StageManifestError) as excinfo:
            manifest.resolve_behavior(label)
        assert str(excinfo.value) == f"{model_id} has no behavior {label!r}: {LABEL_POINTERS[label]}"
        # The pointer's target names the node it names.
        assert manifest.resolve_behavior("hold") is manifest.by_id("hold")
        assert manifest.resolve_behavior("locomote") is manifest.by_id("locomote")

    @pytest.mark.parametrize("label", list(LABEL_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_curriculum_target_refuses_the_label(self, model_id, label):
        assert _command_line_error(model_id, ["curriculum", "--target", label]) == (
            f"prog: error: --target {label!r} does not name a behavior of {model_id}: "
            f"{model_id} has no behavior {label!r}: {LABEL_POINTERS[label]}"
        )

    @pytest.mark.parametrize("label", list(LABEL_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_the_notebook_resolve_cell_refuses_the_label(self, model_id, label):
        from environments.shared.config import load_all_stages

        notebook = REPO_ROOT / "notebooks" / "sb3_training.ipynb"
        tree = ast.parse(code_cell(notebook, "# ===== SPECIES SELECTION ====="))
        values = {"SPECIES": model_id.species, "EMBODIMENT": model_id.embodiment, "BEHAVIOR": label}
        assigned = set()
        for statement in tree.body:
            if (
                isinstance(statement, ast.Assign)
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id in values
                and statement.targets[0].id not in assigned
            ):
                statement.value = ast.Constant(values[statement.targets[0].id])
                assigned.add(statement.targets[0].id)
        assert assigned == set(values)
        namespace = {"load_all_stages": load_all_stages, "load_stage_manifest": load_stage_manifest}
        exec(compile(ast.fix_missing_locations(tree), "sb3_training.ipynb", "exec"), namespace)
        resolve_cell = code_cell(notebook, "EnvClass = SPECIES_CFG.env_class")
        with pytest.raises(StageManifestError) as excinfo:
            exec(compile(resolve_cell, "sb3_training.ipynb", "exec"), namespace)
        assert str(excinfo.value) == f"{model_id} has no behavior {label!r}: {LABEL_POINTERS[label]}"
        # Refused before the chain is resolved or an environment is built.
        assert "CHAIN" not in namespace and "env" not in namespace

    @pytest.mark.parametrize("label", list(LABEL_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_the_species_manifest_refuses_the_label(self, model_id, label):
        from environments.shared.species_catalog import CatalogError, _build_deliverable_metrics

        metric = {"deliverable": label, "backends": ["stable-baselines3"], "key": "k", "label": "l", "definition": "d"}
        with pytest.raises(CatalogError) as excinfo:
            _build_deliverable_metrics(model_id, [metric], {"stable-baselines3"})
        assert str(excinfo.value) == (
            f"{model_id} deliverable metric 1 names unknown deliverable {label!r}: "
            f"{model_id} has no behavior {label!r}: {LABEL_POINTERS[label]}"
        )


class TestRetiredStageIds:
    """Item 2: ``stance``, ``locomotion`` and ``recovery`` are refused as stage ids by every entry point, naming
    the replacement, on every model, whether or not it declares the replacement (``recovery`` where no recover
    node exists is refused naming ``recover`` too)."""

    @pytest.mark.parametrize("old", list(STAGE_ID_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_every_entry_point_refuses_the_id(self, model_id, old):
        from environments.shared.config import build_env, load_stage_config
        from environments.shared.train_base import train

        manifest = load_stage_manifest(model_id)
        expected = f"{model_id} has no stage {old!r}: {STAGE_ID_POINTERS[old]}"
        species_cfg = MagicMock()
        species_cfg.model_id = model_id
        for refused in (
            lambda: manifest.by_id(old),
            lambda: manifest.resolve(old),
            lambda: load_stage_config(model_id, old),
            lambda: build_env(model_id, old),
            lambda: train(species_cfg, stage_configs={}, stage=old, total_timesteps=1),
        ):
            with pytest.raises(StageManifestError) as excinfo:
                refused()
            assert str(excinfo.value) == expected

    @pytest.mark.parametrize("old", list(STAGE_ID_POINTERS))
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_command_line_stage_refuses_the_id(self, model_id, old):
        assert _command_line_error(model_id, ["train", "--timesteps", "1000", "--stage", old]) == (
            f"prog: error: unknown stage {old!r} for this model: {STAGE_ID_POINTERS[old]}"
        )


class TestLegacyNumbersAndFolders:
    """Item 3: a legacy number stays with its stage through the rename, and the folders carry the new ids."""

    def test_the_legacy_numbers_name_the_renamed_ids(self):
        from environments.shared.stage_manifest import LEGACY_STAGE_IDS, RESERVED_STAGE_IDS, stage_label

        assert LEGACY_STAGE_IDS == {1: "hold", 2: "locomote", 3: "behavior"}
        assert RESERVED_STAGE_IDS == ("hold", "recover", "locomote", "behavior")
        assert stage_label(1) == "stage1"
        assert stage_label(2) == "stage2"
        assert stage_label("recover") == "recover"

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=_model_name)
    def test_the_stage_folders_carry_the_renamed_ids(self, model_id):
        from environments.shared.stage_manifest import stage_dirname

        manifest = load_stage_manifest(model_id)
        if model_id in RECOVER_MODELS:
            expected = ["01_hold", "02_recover", "03_locomote"]
        else:
            expected = ["01_hold", "02_locomote"]
        assert [stage_dirname(model_id, entry.id) for entry in manifest.stages] == expected
        assert stage_dirname(model_id, 1) == "01_hold"
        assert stage_dirname(model_id, 2) == expected[-1]

    def test_the_loader_names_each_legacy_number_by_its_id_in_use(self, tmp_path):
        probe = ModelId("probe_species", "anatomical")

        def refusal(number: int, stage_id: str) -> str:
            root = tmp_path / str(number)
            model_dir = probe.path(root)
            model_dir.mkdir(parents=True)
            (model_dir / "x.toml").write_text("[stage]\nname = 'x'\n")
            (model_dir / "stages.toml").write_text(
                f'schema = "mesozoic.stage-manifest/v2"\n[[stages]]\nid = "{stage_id}"\nconfig = "x.toml"\n'
                f"legacy_number = {number}\ndeliverable = true\n"
            )
            with pytest.raises(StageManifestError) as excinfo:
                load_stage_manifest(probe, configs_dir=root)
            return str(excinfo.value)

        path = probe.path(tmp_path / "{number}") / "stages.toml"
        assert refusal(1, "behavior") == (
            f"{str(path).format(number=1)}: legacy number 1 means 'hold' (named 'stance' before decision D-D82), "
            "not 'behavior' — a legacy claim must not rewrite history"
        )
        assert refusal(2, "behavior") == (
            f"{str(path).format(number=2)}: legacy number 2 means 'locomote' (named 'locomotion' before decision "
            "D-D82), not 'behavior' — a legacy claim must not rewrite history"
        )
        # A number whose id was never renamed keeps the text the refusal has always had.
        assert refusal(3, "locomote") == (
            f"{str(path).format(number=3)}: legacy number 3 historically means 'behavior', not 'locomote' — a legacy "
            "claim must not rewrite history"
        )


class TestRenamedGateKinds:
    """Item 4: every reader refuses a renamed gate kind naming its replacement, the hold gate report included."""

    @pytest.mark.parametrize("old", list(RENAMED_KINDS))
    def test_every_reader_refuses_the_kind(self, old, tmp_path):
        from environments.shared.curriculum.gate_schema import (
            GATE_SCHEMA_VERSION,
            GateSchemaError,
            retired_gate_declarations,
            validate_gate_config,
        )
        from environments.shared.reporting import evaluate_stage_gate

        message = _renamed_kind_message(old)
        assert retired_gate_declarations({"gate_kind": old}) == [message]
        block = {"gate_schema_version": GATE_SCHEMA_VERSION, "gate_kind": old}
        with pytest.raises(GateSchemaError) as excinfo:
            validate_gate_config(1, dict(block), advancement_enabled=True)
        assert str(excinfo.value) == f"stage 1: {message}."
        stage_results = {"best_model_reward": 1e9, "best_model_length": 1000.0, "best_model_success_rate": 1.0}
        assert evaluate_stage_gate(dict(block), stage_results, stage=1, stage_dir=tmp_path) == (
            False,
            [f"stage 1: {message}"],
        )

    @staticmethod
    def _v1_report(gate_kind: str, **extra) -> dict:
        """A schema-v2 hold report with the v1 criteria, complete enough for the renderer."""
        return {
            "schema": "mesozoic.stance-gate-report/v2",
            "species": "tyrannosaurus_rex",
            "embodiment": "anatomical",
            "stage": 1,
            "gate_kind": gate_kind,
            "policy": "robust_best_model.zip",
            "episodes": 40,
            "seed": 3042,
            "settle_steps": 200,
            "horizon": 1000,
            "passed": True,
            "failures": [],
            "thresholds": {
                "min_full_horizon_fraction": 0.95,
                "max_unsupported_duty": 0.02,
                "max_unsupported_duty_ucb": 0.02,
                "min_avg_reward": 2550.0,
                "min_eval_episodes": 40,
            },
            "metrics": {
                "reward_mean": 3004.3,
                "reward_std": 17.1,
                "episode_length_mean": 1000.0,
                "full_horizon_fraction": 1.0,
                "mean_unsupported_duty": 0.0,
                "unsupported_duty_ucb": 0.0,
                "n_duty_episodes": 40,
                "bilateral_support_duty": 1.0,
                "single_support_duty": 0.0,
            },
            "terminations": {"truncated": 40},
            "reward_components": {"reward_alive": 995.2},
            **extra,
        }

    @pytest.mark.parametrize("field_name", ["gate_kind", "scored_gate_kind"])
    @pytest.mark.parametrize("old", list(RENAMED_KINDS))
    def test_a_hold_report_recorded_under_the_kind_is_refused(self, old, field_name, tmp_path):
        from environments.shared.reporting.stance_report import (
            StanceGateReportError,
            render_stance_gate_report,
            write_stance_panel_evidence,
        )

        if field_name == "gate_kind":
            report = self._v1_report(old)
        else:
            report = self._v1_report("hold_quality/v1", scored_gate_kind=old)
        expected = f"hold gate report {field_name}: {_renamed_kind_message(old)}"
        with pytest.raises(StanceGateReportError) as rendered:
            render_stance_gate_report(report)
        assert str(rendered.value) == expected
        with pytest.raises(StanceGateReportError) as written:
            write_stance_panel_evidence(tmp_path, report)
        assert str(written.value) == expected
        assert list(tmp_path.iterdir()) == []

    def test_a_v1_report_without_a_scored_kind(self):
        """A v1 report records no ``scored_gate_kind``: one declaring the old v1 kind is refused, and one
        declaring a kind that is no hold kind carries the NOTE in the new words and never names ``hold_quality/v1``
        as a kind it scored."""
        from environments.shared.reporting.stance_report import StanceGateReportError, render_stance_gate_report

        with pytest.raises(StanceGateReportError) as excinfo:
            render_stance_gate_report(self._v1_report("stance_quality/v1"))
        assert str(excinfo.value) == f"hold gate report gate_kind: {_renamed_kind_message('stance_quality/v1')}"
        lines = render_stance_gate_report(self._v1_report("reward_and_length/v1")).splitlines()
        assert lines[:2] == [
            "NOTE: Tyrannosaurus rex (Anatomical) Hold (stage 1) declares gate_kind 'reward_and_length/v1', not a hold "
            "kind. The hold criteria below are reported but are not what this stage advances on.",
            "",
        ]
        assert "hold_quality/v1" not in "\n".join(lines)


class TestPreRenameFolders:
    """Item 5: a folder named with a retired stage id does not resolve, and every reader says why."""

    @pytest.mark.parametrize(
        ("name", "old"),
        [
            ("01_stance", "stance"),
            ("02_recovery", "recovery"),
            ("03_locomotion", "locomotion"),
            ("02_locomotion", "locomotion"),
            ("stance", "stance"),
            ("recovery", "recovery"),
            ("locomotion", "locomotion"),
        ],
    )
    def test_the_folder_says_why_it_does_not_resolve(self, name, old):
        from environments.shared.stage_manifest import retired_stage_dir_message, stage_ref_from_dirname

        assert retired_stage_dir_message(name) == _folder_message(name, old)
        assert stage_ref_from_dirname(name) is None
        assert stage_ref_from_dirname(name, model_id=TYRANNOSAURUS_REX) is None

    def test_each_node_finds_the_note_for_its_old_folder(self, tmp_path):
        from environments.shared.stage_manifest import find_stage_dir, retired_stage_dir_message, retired_stage_dir_note

        for name in ("01_stance", "02_recovery", "03_locomotion"):
            (tmp_path / name).mkdir()
        (tmp_path / "ancestors" / "stance").mkdir(parents=True)
        for stage, name, old in ((1, "01_stance", "stance"), ("recover", "02_recovery", "recovery")):
            assert retired_stage_dir_note(tmp_path, stage) == _folder_message(name, old)
        assert retired_stage_dir_note(tmp_path, "hold") == _folder_message("01_stance", "stance")
        assert retired_stage_dir_note(tmp_path, 2) == _folder_message("03_locomotion", "locomotion")
        assert retired_stage_dir_note(tmp_path, "locomote") == _folder_message("03_locomotion", "locomotion")
        assert retired_stage_dir_note(tmp_path, "hold", within="ancestors") == _folder_message(
            "ancestors/stance", "stance"
        )
        assert retired_stage_dir_message("stance", within="ancestors") == _folder_message("ancestors/stance", "stance")
        # The old folder is never found under its new name.
        assert find_stage_dir(tmp_path, 1).name == "stage1"
        assert find_stage_dir(tmp_path, "recover").name == "recover"

    def test_the_run_index_lists_a_pre_rename_run_as_empty_with_the_warning(self, tmp_path):
        from environments.shared.reporting.run_index import EMPTY, build_run_index, is_run_dir

        run = tmp_path / "logs" / "tyrannosaurus_rex" / "anatomical" / "ppo" / "20261201_120000"
        (run / "01_stance" / "models").mkdir(parents=True)
        (run / "01_stance" / "stage_config.json").write_text("{}\n")
        (run / "01_stance" / "models" / "best_model.zip").write_bytes(b"checkpoint")
        assert is_run_dir(run)
        index = build_run_index(run)
        warning = _folder_message("01_stance", "stance")
        assert (index["state"], index["warnings"]) == (EMPTY, [warning])
        assert (index["summary"]["state"], index["summary"]["warnings"]) == (EMPTY, [warning])
        assert index["summary"]["nodes"] == []
        assert sorted((entry["path"], entry["stage"]) for entry in index["files"]) == [
            ("01_stance/models/best_model.zip", None),
            ("01_stance/stage_config.json", None),
        ]

    def test_a_session_re_entering_a_pre_rename_run_is_refused(self, tmp_path):
        from environments.shared.result_bundle import ResultBundleError, refuse_pre_rename_run

        manifest = load_stage_manifest(TYRANNOSAURUS_REX)
        chain = manifest.chain_for("recover")
        run = tmp_path / "20261201_120000"
        (run / "01_stance").mkdir(parents=True)
        (run / "02_recovery").mkdir()
        with pytest.raises(ResultBundleError) as excinfo:
            refuse_pre_rename_run(run, model_id=TYRANNOSAURUS_REX, chain=chain)
        assert str(excinfo.value) == (
            f"Run '20261201_120000' ({run}) was written before decision D-D82 renamed its stage ids: "
            f"{_folder_message('01_stance', 'stance')}; {_folder_message('02_recovery', 'recovery')}. Nothing has "
            'been trained or written. Start a new run: in the configuration cell set RUN_ID = "" (or any id no run '
            "uses yet) and leave TRUNK_FROM empty; a run from before the rename cannot be a trunk."
        )
        ancestors_only = tmp_path / "ancestors_only"
        (ancestors_only / "ancestors" / "stance").mkdir(parents=True)
        with pytest.raises(ResultBundleError) as excinfo:
            refuse_pre_rename_run(ancestors_only, model_id=TYRANNOSAURUS_REX, chain=chain)
        assert str(excinfo.value) == (
            f"Run 'ancestors_only' ({ancestors_only}) was written before decision D-D82 renamed its stage ids: "
            f"{_folder_message('ancestors/stance', 'stance')}. Nothing has been trained or written. Start a new run: "
            'in the configuration cell set RUN_ID = "" (or any id no run uses yet) and leave TRUNK_FROM empty; a run '
            "from before the rename cannot be a trunk."
        )
        # The locomote node's old folder, on its own chain: the hold node has no folder of either name.
        locomotion_only = tmp_path / "20261201_130000"
        (locomotion_only / "03_locomotion").mkdir(parents=True)
        with pytest.raises(ResultBundleError) as excinfo:
            refuse_pre_rename_run(locomotion_only, model_id=TYRANNOSAURUS_REX, chain=manifest.chain_for("locomote"))
        assert str(excinfo.value) == (
            f"Run '20261201_130000' ({locomotion_only}) was written before decision D-D82 renamed its stage ids: "
            f"{_folder_message('03_locomotion', 'locomotion')}. Nothing has been trained or written. Start a new "
            'run: in the configuration cell set RUN_ID = "" (or any id no run uses yet) and leave TRUNK_FROM empty; '
            "a run from before the rename cannot be a trunk."
        )
        # A fresh run, a run not yet created and a run holding the new folder beside the old one pass.
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        refuse_pre_rename_run(fresh, model_id=TYRANNOSAURUS_REX, chain=chain)
        refuse_pre_rename_run(tmp_path / "absent", model_id=TYRANNOSAURUS_REX, chain=chain)
        (run / "01_hold").mkdir()
        (run / "02_recover").mkdir()
        refuse_pre_rename_run(run, model_id=TYRANNOSAURUS_REX, chain=chain)


class TestRestampedRecoveryCalibrations:
    """Item 8: the two Compsognathus recovery calibrations (the recover stage's) were restamped, not re-measured:
    the stage id enters the task fingerprint, so the task digest moved with the task otherwise unchanged, and the
    gate kind is the same gate under its new name."""

    REASON = (
        "D-D82 (R2): the recover stage id (was recovery) enters the recover task fingerprint, so its task digest "
        "moves with the task otherwise unchanged; capability_spec.gate_kind recovery_quality/v1 -> recover_quality/v1 "
        "is the same gate under its new name, thresholds unchanged; restamped, not re-measured (D-C2's precedent)"
    )
    RESTAMPS = {
        "anatomical": {
            "restamped_at_commit": "d847cc7db17234e500332bc185d0a16b8f9de603",
            "previous_policy_interface_revision": 7,
            "previous_policy_interface_sha256": (
                "sha256:0c99a7965f6c7a0cc565ab1b5d247aecadd42a4d9e48aa81f0b2c00a6f7728ad"
            ),
            "previous_task_sha256": "sha256:67cdf03c33e2d0573fae38182fe97eb8571ff89277e7fb0f5b78a8476246a7bc",
            "reason": REASON,
        },
        "robot": {
            "restamped_at_commit": "d847cc7db17234e500332bc185d0a16b8f9de603",
            "previous_policy_interface_revision": 4,
            "previous_policy_interface_sha256": (
                "sha256:00d94c7c621c3a5c4946d62359862219167a67ba7af69fe446a8d7397a99236a"
            ),
            "previous_task_sha256": "sha256:f65caef892e66b0fd240c12948238136be723105654b070f07524c093beb125d",
            "reason": REASON,
        },
    }
    TASK_SHA256 = {
        "anatomical": "sha256:0738056fa9c5263f44bda87ff2ade0a303f7ed125b69a76240e1db2143bc9f8e",
        "robot": "sha256:952745e9e94b57b064aceb7937c5de872f85cafb8e70f34c964a9ecd561be14e",
    }

    @pytest.mark.parametrize("embodiment", ["anatomical", "robot"])
    def test_the_calibration_loads_for_the_recover_stage(self, embodiment):
        from environments.shared.recovery_calibration import load_recovery_calibration

        calibration = load_recovery_calibration(ModelId("compsognathus_longipes", embodiment))
        assert calibration.profile["capability_spec"]["gate_kind"] == "recover_quality/v1"
        assert calibration.profile["restamp_history"] == [self.RESTAMPS[embodiment]]
        assert calibration.profile["task_sha256"] == self.TASK_SHA256[embodiment]


class TestBehaviorRuns:
    """Item 9: a behavior recipe's parent is the locomote stage, and a behavior run records it by its new id."""

    RECIPE = REPO_ROOT / "configs" / "velociraptor_mongoliensis" / "anatomical" / "behaviors" / "follow_direction.toml"
    MODEL = ModelId("velociraptor_mongoliensis", "anatomical")

    @pytest.mark.parametrize("old", list(STAGE_ID_POINTERS))
    def test_a_parent_named_with_a_retired_id_is_refused(self, old, tmp_path):
        from environments.shared.train_behaviors import read_recipe

        text, count = re.subn(r'^parent = "[a-z_]+"$', f'parent = "{old}"', self.RECIPE.read_text(), flags=re.M)
        assert count == 1
        recipe = tmp_path / "follow_direction.toml"
        recipe.write_text(text)
        with pytest.raises(ValueError) as excinfo:
            read_recipe(recipe, self.MODEL)
        assert str(excinfo.value) == f"behavior.parent {STAGE_ID_POINTERS[old]}"
        # The committed recipe names the new id and loads.
        assert read_recipe(self.RECIPE, self.MODEL)[0]["behavior"]["parent"] == "locomote"

    def test_the_run_manifest_records_the_parent_by_its_new_id(self, tmp_path):
        """``run.json`` is ``mesozoic.behavior-run/v4``: its parent fields changed value with the rename.  The run
        stops at that first write; the environment and the checkpoint preparation are mocked."""
        from environments.shared import train_behaviors

        class _Written(Exception):
            pass

        written: list[tuple[Path, dict]] = []

        def first_write(path: Path, value: dict) -> None:
            written.append((path, value))
            raise _Written

        checkpoint = tmp_path / "best_model.zip"
        checkpoint.write_bytes(b"checkpoint")
        vecnormalize = tmp_path / "vecnormalize.pkl"
        vecnormalize.write_bytes(b"normalizer")
        model = MagicMock()
        model.num_timesteps = 0
        model._n_updates = 0
        env = MagicMock()
        env.task_fingerprint = {"task_sha256": "sha256:probe"}
        with (
            patch.object(train_behaviors, "create_behavior_env", MagicMock(return_value=env)),
            patch.object(train_behaviors, "EpisodeManifestRecorder", MagicMock()),
            patch.object(train_behaviors, "mark_training_rollouts", MagicMock()),
            patch("stable_baselines3.common.monitor.Monitor", MagicMock()),
            patch(
                "environments.shared.behavior_checkpoint.prepare_behavior_checkpoint",
                MagicMock(return_value=(model, MagicMock(), {"mode": "prepare"})),
            ),
            patch.object(train_behaviors, "_write", first_write),
            pytest.raises(_Written),
        ):
            train_behaviors.main(
                [
                    "--species",
                    self.MODEL.species,
                    "--embodiment",
                    self.MODEL.embodiment,
                    "--recipe",
                    str(self.RECIPE),
                    "--checkpoint",
                    str(checkpoint),
                    "--vecnormalize",
                    str(vecnormalize),
                    "--output",
                    str(tmp_path / "run"),
                    "--seed",
                    "7",
                ]
            )
        [(path, manifest)] = written
        assert path == tmp_path / "run" / "run.json"
        assert manifest["schema"] == "mesozoic.behavior-run/v4"
        assert (manifest["parent_behavior"], manifest["parent_stage"]) == ("locomote", "locomote")
        assert (manifest["species"], manifest["embodiment"]) == (self.MODEL.species, self.MODEL.embodiment)
        assert manifest["recipe"]["behavior"]["parent"] == "locomote"
