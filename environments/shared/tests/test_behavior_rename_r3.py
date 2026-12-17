"""Decision D-D82's third change, read through the real tables and the committed files.

The hold reports, the stage files that carry them and the ``[curriculum]`` keys
that name the hold behavior took the hold name: the report schema ids
``mesozoic.stance-gate-report/v4`` and ``/v5``, ``mesozoic.stance-heading-report/v2``
and ``mesozoic.stance-heading-probe/v1`` became ``mesozoic.hold-gate-report/v7`` and
``/v6``, ``mesozoic.hold-heading-report/v3`` and ``mesozoic.hold-heading-probe/v2``;
the files ``stance_gate_report.json`` and the rest became ``hold_gate_report.json``
and the rest; and the keys ``min_clean_stance_lcb``, ``stance_report_episodes`` and
the five ``stance_probe_*`` keys became ``min_clean_hold_lcb``,
``hold_report_episodes`` and ``hold_probe_*``.  An old name is refused naming the new
one, never aliased (decision D-D82 (5)), and records saved under an old name are
not read (D-D82 (6)); a run written after the second change and before this one is
refused at re-entry and explained wherever it is listed (D-D82 as amended
2026-12-10 (R3) (vi)).  Nothing here monkeypatches a table except the import-check
test, which tests the checks themselves: each test reads ``RENAMED_CURRICULUM_KEYS``,
``RENAMED_REPORT_SCHEMAS`` and ``RENAMED_ARTIFACT_NAMES`` as committed, and every
expected refusal is the library's own text (each class's ``test_one_full_text`` pins
one full text of its form: a ``[curriculum]`` key, a report schema id and a file
name).  The cases are parametrized over this file's copies of the tables, which
``test_the_table_is_the_committed_one`` pins to the real ones, so that each case
runs.  Each test fails on the tree before the change (103322e), whose tables held
none of these names.
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from environments.shared.model_id import ModelId
from environments.shared.stage_manifest import load_stage_manifest

from .notebook_cells import REPO_ROOT, code_cell_sources
from .stance_v1_helpers import legacy_hold_curriculum

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
DECISION = "D-D82"

#: Each renamed ``[curriculum]`` key and the key that replaced it.
RENAMED_KEYS = {
    "min_clean_stance_lcb": "min_clean_hold_lcb",
    "stance_report_episodes": "hold_report_episodes",
    "stance_probe_filter_hz": "hold_probe_filter_hz",
    "stance_probe_hold_constant": "hold_probe_hold_constant",
    "stance_probe_release_ablation": "hold_probe_release_ablation",
    "stance_probe_impulse_speeds": "hold_probe_impulse_speeds",
    "stance_probe_spawn_yaw_deg": "hold_probe_spawn_yaw_deg",
}
#: Each renamed hold report schema id and the id that replaced it: the number continues past every number the
#: family used (decision D-D33's rule), so the v2 report's /v5 is /v6 and the v1 report's /v4 is /v7.
RENAMED_SCHEMAS = {
    "mesozoic.stance-gate-report/v4": "mesozoic.hold-gate-report/v7",
    "mesozoic.stance-gate-report/v5": "mesozoic.hold-gate-report/v6",
    "mesozoic.stance-heading-report/v2": "mesozoic.hold-heading-report/v3",
    "mesozoic.stance-heading-probe/v1": "mesozoic.hold-heading-probe/v2",
}
#: Each renamed stage file and the name that replaced it: eight stems with both extensions, and the two panels.
RENAMED_FILES = {
    **{
        f"stance_{stem}.{extension}": f"hold_{stem}.{extension}"
        for stem in (
            "gate_report",
            "heading_report",
            "heading_probe",
            "gate_probe_filtered",
            "gate_probe_constant",
            "gate_probe_release",
            "gate_probe_impulse",
            "gate_probe_heading",
        )
        for extension in ("json", "txt")
    },
    "stance_panel_selected.csv": "hold_panel_selected.csv",
    "stance_heading_panel_selected.csv": "hold_heading_panel_selected.csv",
}
#: Each gate kind decision D-D82's second change renamed and its new name (``test_behavior_rename_r2``'s table, pinned
#: here too), which the stage loader refuses with the keys (:class:`TestRenamedNamesAtLoad`).
RENAMED_KINDS = {
    "stance_quality/v1": "hold_quality/v1",
    "stance_quality/v2": "hold_quality/v2",
    "stance_quality_heading/v1": "hold_quality_heading/v1",
    "recovery_quality/v1": "recover_quality/v1",
}
#: A value for a renamed key the T. rex hold block does not set; never read, the key is refused or explained by name.
UNSET_VALUES: dict[str, Any] = {"stance_report_episodes": 40, "stance_probe_spawn_yaw_deg": [90.0, 180.0]}
#: The lead every refusal and warning of this change shares (decision 2: it names R3).
LEAD = "decision D-D82 renamed the hold report files and [curriculum] keys (its third change, R3)"


def _hold_block(model_id: ModelId) -> dict[str, Any]:
    """The committed ``[curriculum]`` block of *model_id*'s hold stage, as the stage loader gives it."""
    from environments.shared.config import load_all_stages

    reference = load_stage_manifest(model_id).by_id("hold").reference
    return copy.deepcopy(dict(load_all_stages(model_id)[reference]["curriculum_kwargs"]))


def _with_old_key(block: dict[str, Any], old: str) -> dict[str, Any]:
    """*block* as a record written before the change sets *old*: in place of its replacement, or added."""
    new = RENAMED_KEYS[old]
    record = {key: value for key, value in block.items() if key != new}
    record[old] = block[new] if new in block else UNSET_VALUES[old]
    return record


def _stage_toml(directory: Path, *, old_kind: str | None = None, old_keys: tuple[str, ...] = ()) -> Path:
    """A copy of the T. rex's committed ``hold.toml`` in *directory*, declaring *old_kind* and setting *old_keys*, as
    a stage TOML written before the change does: each old key in place of its replacement, or added to
    ``[curriculum]``."""
    text = (REPO_ROOT / "configs" / "tyrannosaurus_rex" / "anatomical" / "hold.toml").read_text(encoding="utf-8")
    if old_kind is not None:
        text, count = re.subn(r'^gate_kind = "[^"]+"', f'gate_kind = "{old_kind}"', text, count=1, flags=re.M)
        assert count == 1
    for old in old_keys:
        text, count = re.subn(rf"^{RENAMED_KEYS[old]}(?= *=)", old, text, flags=re.M)
        if count == 0:
            added = f"{old} = {json.dumps(UNSET_VALUES[old])}\n"
            text, count = re.subn(r"^\[curriculum\][^\n]*\n", lambda header: header.group(0) + added, text, flags=re.M)
        assert count == 1
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "hold.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _under_old_names(block: dict[str, Any]) -> dict[str, Any]:
    """*block* with every renamed key it sets under its old name, as a record written before the change holds it."""
    former = {new: old for old, new in RENAMED_KEYS.items()}
    return {former.get(key, key): value for key, value in block.items()}


def _stage_record(stage_dir: Path, curriculum: dict[str, Any], model_id: ModelId = TYRANNOSAURUS_REX) -> Path:
    """A hold stage directory whose ``stage_config.json`` records *curriculum*."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    record = {**model_id.record(), "stage": "hold", "curriculum": curriculum}
    (stage_dir / "stage_config.json").write_text(json.dumps(record), encoding="utf-8")
    return stage_dir


def _v1_report(schema: str, **extra: Any) -> dict[str, Any]:
    """A ``hold_quality/v1`` report complete enough for the renderer, with one panel episode."""
    return {
        "schema": schema,
        "species": "tyrannosaurus_rex",
        "embodiment": "anatomical",
        "stage": 1,
        "gate_kind": "hold_quality/v1",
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
        "episode_evidence": [
            {
                "episode": 0,
                "seed": 3042,
                "length": 1000,
                "reward": 3004.3,
                "reached_horizon": True,
                "unsupported_duty": 0.0,
                "bilateral_support_duty": 1.0,
                "single_support_duty": 0.0,
            }
        ],
        **extra,
    }


def _pre_report_rename_refusal(run_dir: Path, notes: list[str]) -> str:
    """``refuse_pre_report_rename_run``'s text for *run_dir* holding *notes*."""
    return (
        f"Run {run_dir.name!r} ({run_dir}) was written before decision D-D82 renamed its hold report files and "
        "[curriculum] keys (its third change, R3): "
        + "; ".join(notes)
        + '. Nothing has been trained or written. Start a new run: in the configuration cell set RUN_ID = "" (or any '
        "id no run uses yet) and leave TRUNK_FROM empty; a run from before the rename cannot be a trunk."
    )


def _file_note(name: str) -> str:
    from environments.shared.curriculum.gate_schema import renamed_artifact_name_message

    return f"{name}: {renamed_artifact_name_message(name)}"


def _key_note(key: str) -> str:
    from environments.shared.curriculum.gate_schema import renamed_curriculum_key_message

    return f"stage_config.json: {renamed_curriculum_key_message(key)}"


def _files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()
    }


#: Each test of :class:`TestRenamedCurriculumKeys` but its one full text runs once per renamed key.
each_renamed_key = pytest.mark.parametrize(("old", "new"), list(RENAMED_KEYS.items()))


class TestRenamedCurriculumKeys:
    """Item 1: a renamed ``[curriculum]`` key is refused by the gate schema and the stage loader
    (:class:`TestRenamedNamesAtLoad`) and refused or explained by every reader of a recorded ``stage_config.json``,
    naming its replacement."""

    @each_renamed_key
    def test_the_table_is_the_committed_one(self, old, new):
        from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS

        assert RENAMED_CURRICULUM_KEYS[old] == (new, DECISION)
        assert RENAMED_CURRICULUM_KEYS == {key: (replacement, DECISION) for key, replacement in RENAMED_KEYS.items()}

    @each_renamed_key
    def test_the_gate_schema_refuses_the_key(self, old, new):
        from environments.shared.curriculum.gate_schema import (
            GateSchemaError,
            renamed_curriculum_key_message,
            validate_gate_config,
        )

        message = renamed_curriculum_key_message(old)
        assert message is not None
        with pytest.raises(GateSchemaError) as excinfo:
            validate_gate_config(1, _with_old_key(_hold_block(TYRANNOSAURUS_REX), old), advancement_enabled=True)
        assert message in str(excinfo.value)
        assert "unrecognised" not in str(excinfo.value)
        # The committed block, which sets the new name where it sets the key, loads.
        validate_gate_config(1, _hold_block(TYRANNOSAURUS_REX), advancement_enabled=True)

    @each_renamed_key
    def test_every_recorded_reader_refuses_or_explains_it(self, old, new, tmp_path, capsys):
        pytest.importorskip("matplotlib")
        from environments.shared.curriculum.gate_schema import GATE_SCHEMA_VERSION, renamed_curriculum_key_message
        from environments.shared.reporting import evaluate_recorded_gate
        from environments.shared.reporting.stance_report import stage_heading_probe_warnings
        from environments.shared.reporting.training_history import load_run_history
        from environments.shared.scripts import plot_gate_progress
        from environments.shared.scripts.backfill_gate_verdict import BackfillError, backfill_gate_verdict

        message = renamed_curriculum_key_message(old)
        block = _with_old_key(_hold_block(TYRANNOSAURUS_REX), old)
        # The recorded-history reader (the Drive summary's cell 8, seed replication): a reward gate that its history
        # clears is not judged once it also sets the old key.
        reward_gate = {
            "gate_schema_version": GATE_SCHEMA_VERSION,
            "gate_kind": "reward_and_length/v1",
            "min_avg_reward": 1.0,
            "required_consecutive": 1,
        }
        evaluations = [{"mean_reward": 1e9, "mean_episode_length": 1000.0, "n_episodes": 30}] * 5
        assert evaluate_recorded_gate(dict(reward_gate), evaluations) is True
        assert evaluate_recorded_gate({**reward_gate, old: block[old]}, evaluations) is None
        stage_dir = _stage_record(tmp_path / "20261211_090000" / "01_hold", block)
        before = _files(stage_dir)
        # The backfill tool, under the recorded block and under the current one, writes nothing.
        for gate in ("recorded", "current"):
            with pytest.raises(BackfillError) as excinfo:
                backfill_gate_verdict(stage_dir, gate=gate)
            assert str(excinfo.value) == (
                f"{stage_dir} was written before {LEAD}: {_key_note(old)}. Nothing is backfilled: the verdict would "
                "be judged from files no reader accepts. Retrain the stage in a new run."
            )
            assert _files(stage_dir) == before
        # The handoff's heading warning names the key, not a missing probe or certificate.
        assert stage_heading_probe_warnings(stage_dir) == [
            f"{stage_dir / 'stage_config.json'}: {message}; its heading certificate and probe are not read under "
            "the old names, so heading robustness is unverified"
        ]
        # The figure script explains the key on stderr, once, and still draws (report-only); the note names the bar
        # only for the one key whose replacement the figure draws as a bar (min_clean_hold_lcb, the screen's).
        np.savez(stage_dir / "gate_progress.npz", timesteps=np.array([1e5, 2e5]), mean_reward=np.array([900.0, 1100.0]))
        capsys.readouterr()
        assert plot_gate_progress.main([str(stage_dir), "--out", str(tmp_path / "g.png")]) == 0
        if new == "min_clean_hold_lcb":
            assert capsys.readouterr().err.splitlines() == [
                f"{stage_dir.resolve() / 'stage_config.json'}: {message}; its bar is drawn from the new key only, "
                "which this record does not set"
            ]
        else:
            assert capsys.readouterr().err.splitlines() == [f"{stage_dir.resolve() / 'stage_config.json'}: {message}"]
        # The training history lists it as absent, once.
        run = load_run_history(stage_dir, read_std=False)
        assert run.absent.count(_key_note(old)) == 1
        assert old not in run.bars and run.bars.get(new) is None

    @each_renamed_key
    def test_a_changed_gate_names_the_rename(self, old, new):
        from environments.shared.curriculum.gate_schema import gate_config_differences

        assert gate_config_differences({old: 0.8}, {"thresholds": {new: 0.8}}) == [
            f"{old}: renamed to {new!r} (decision D-D82), and no reader accepts both names; judged at 0.8, "
            "configured 0.8 now"
        ]
        assert gate_config_differences({old: 0.8}, {"thresholds": {new: 0.9}}) == [
            f"{old}: renamed to {new!r} (decision D-D82), and no reader accepts both names; judged at 0.8, "
            "configured 0.9 now"
        ]
        # Under the new name on both sides, the line keeps its form.
        assert gate_config_differences({new: 0.8}, {"thresholds": {new: 0.9}}) == [
            f"{new}: judged at 0.8, configured 0.9 now"
        ]
        assert gate_config_differences({new: 0.8}, {"thresholds": {new: 0.8}}) == []
        # A recorded old key whose replacement the current gate does not hold is listed under its own name.
        assert gate_config_differences({old: 0.8}, {"thresholds": {}}) == [f"{old}: judged at 0.8, configured None now"]
        # A record holding both names is not folded either.
        assert gate_config_differences({old: 0.8, new: 0.8}, {"thresholds": {new: 0.8}}) == [
            f"{old}: judged at 0.8, configured None now"
        ]

    def test_one_full_text(self):
        from environments.shared.curriculum.gate_schema import renamed_curriculum_key_message

        assert renamed_curriculum_key_message("min_clean_stance_lcb") == (
            "[curriculum] key 'min_clean_stance_lcb' was renamed to 'min_clean_hold_lcb' (decision D-D82); use "
            "'min_clean_hold_lcb' (no reader accepts both names, so a frozen record setting the old one cannot be "
            "re-judged: retrain the stage)"
        )


class TestRenamedNamesAtLoad:
    """A stage TOML that declares a renamed gate kind or sets a renamed ``[curriculum]`` key is refused by
    ``load_stage_config`` itself, naming each replacement, as it refuses ``[curriculum.jax]``: every path that reads a
    stage TOML stops on it before anything runs (the maintainer's answer of 2026-12-11 on R3), the hold report
    script's ``--config`` among them, which before rolled a whole panel under an old kind and refused it only when
    rendering.  The text is ``train()``'s (``gate_schema.retired_gate_declarations``)."""

    @each_renamed_key
    def test_the_loader_refuses_a_renamed_key(self, old, new, tmp_path):
        from environments.shared.config import load_stage_config
        from environments.shared.curriculum.gate_schema import GateSchemaError, renamed_curriculum_key_message

        path = _stage_toml(tmp_path / "old", old_keys=(old,))
        with pytest.raises(GateSchemaError) as excinfo:
            load_stage_config(TYRANNOSAURUS_REX, "hold", config_path=str(path))
        assert str(excinfo.value) == f"{path}: {renamed_curriculum_key_message(old)}."
        # The same copy under the new names loads.
        clean = _stage_toml(tmp_path / "new")
        assert load_stage_config(TYRANNOSAURUS_REX, "hold", config_path=str(clean))["curriculum_kwargs"]

    @pytest.mark.parametrize(("old", "new"), list(RENAMED_KINDS.items()))
    def test_the_loader_refuses_a_renamed_kind(self, old, new, tmp_path):
        from environments.shared.config import load_stage_config
        from environments.shared.curriculum.gate_schema import (
            RENAMED_GATE_KINDS,
            GateSchemaError,
            renamed_gate_kind_message,
        )

        assert RENAMED_GATE_KINDS[old] == (new, DECISION)
        assert RENAMED_GATE_KINDS == {kind: (replacement, DECISION) for kind, replacement in RENAMED_KINDS.items()}
        path = _stage_toml(tmp_path, old_kind=old)
        with pytest.raises(GateSchemaError) as excinfo:
            load_stage_config(TYRANNOSAURUS_REX, "hold", config_path=str(path))
        assert str(excinfo.value) == f"{path}: {renamed_gate_kind_message(old)}."

    def test_the_text_is_train_s_the_kind_first_then_the_keys_sorted(self, tmp_path):
        from environments.shared.config import load_stage_config
        from environments.shared.curriculum.gate_schema import GateSchemaError, retired_gate_declarations

        path = _stage_toml(
            tmp_path,
            old_kind="stance_quality_heading/v1",
            old_keys=("stance_probe_release_ablation", "min_clean_stance_lcb", "stance_report_episodes"),
        )
        curriculum = tomllib.loads(path.read_text(encoding="utf-8"))["curriculum"]
        declarations = retired_gate_declarations(curriculum)
        assert len(declarations) == 4 and declarations[0].startswith("gate_kind 'stance_quality_heading/v1'")
        with pytest.raises(GateSchemaError) as excinfo:
            load_stage_config(TYRANNOSAURUS_REX, "hold", config_path=str(path))
        assert str(excinfo.value) == f"{path}: " + "; ".join(declarations) + "."

    def test_the_report_script_stops_before_any_rollout(self, tmp_path, monkeypatch):
        from environments.shared.curriculum.gate_schema import GateSchemaError, renamed_gate_kind_message
        from environments.shared.scripts import stance_gate_report

        def rolled(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a panel was rolled under a renamed gate kind")

        monkeypatch.setattr(stance_gate_report, "build_stance_gate_report", rolled)
        monkeypatch.setattr(stance_gate_report, "build_stance_heading_report", rolled)
        path = _stage_toml(tmp_path, old_kind="stance_quality/v2")
        argv = ["stance_gate_report.py", "--species", "tyrannosaurus_rex", "--embodiment", "anatomical"]
        monkeypatch.setattr(sys, "argv", [*argv, "--zero-action", "--config", str(path)])
        with pytest.raises(GateSchemaError) as excinfo:
            stance_gate_report.main()
        assert str(excinfo.value) == f"{path}: {renamed_gate_kind_message('stance_quality/v2')}."


def test_the_judged_under_warning_folds_only_the_renamed_threshold(tmp_path, caplog):
    """``_warn_if_judged_under_another_gate`` on the committed T. rex hold block under the old names logs one
    warning whose only difference is the folded ``min_clean_stance_lcb`` line (the probe keys are not the gate); on
    the Allosaurus's last ``hold_quality/v1`` block (committed until decision D-D74 moved every legged hold to the
    six-heading certificate), whose only old name is a probe key, it logs nothing."""
    from environments.shared.curriculum.gate_schema import gate_config_differences
    from environments.shared.reporting.stage_artifacts import _warn_if_judged_under_another_gate

    current = _hold_block(TYRANNOSAURUS_REX)
    recorded = _under_old_names(current)
    assert {key for key in recorded if key in RENAMED_KEYS} == {
        "min_clean_stance_lcb",
        "stance_probe_filter_hz",
        "stance_probe_hold_constant",
        "stance_probe_release_ablation",
        "stance_probe_impulse_speeds",
    }
    stage_dir = _stage_record(tmp_path / "tyrannosaurus_rex" / "01_hold", recorded)
    bar = current["min_clean_hold_lcb"]
    folded = (
        f"min_clean_stance_lcb: renamed to 'min_clean_hold_lcb' (decision D-D82), and no reader accepts both names; "
        f"judged at {bar!r}, configured {bar!r} now"
    )
    assert gate_config_differences({"min_clean_stance_lcb": bar}, {"thresholds": {"min_clean_hold_lcb": bar}}) == [
        folded
    ]
    with caplog.at_level(logging.WARNING):
        _warn_if_judged_under_another_gate("hold", stage_dir, current)
    warned = [
        record.getMessage() for record in caplog.records if "judged under a gate configuration" in record.getMessage()
    ]
    assert len(warned) == 1
    assert f"recorded ({folded}): the verdict" in warned[0]
    assert "probe" not in warned[0].split("recorded (", 1)[1].split("): the verdict", 1)[0]
    caplog.clear()
    allosaurus = legacy_hold_curriculum(ALLOSAURUS_FRAGILIS)
    recorded = _under_old_names(allosaurus)
    assert {key for key in recorded if key in RENAMED_KEYS} == {"stance_probe_spawn_yaw_deg"}
    stage_dir = _stage_record(tmp_path / "allosaurus" / "01_hold", recorded, ALLOSAURUS_FRAGILIS)
    with caplog.at_level(logging.WARNING):
        _warn_if_judged_under_another_gate("hold", stage_dir, allosaurus)
    assert not [record for record in caplog.records if "judged under a gate configuration" in record.getMessage()]


def test_the_figure_script_without_a_record_plots_as_today(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS
    from environments.shared.scripts import plot_gate_progress

    assert RENAMED_CURRICULUM_KEYS, "the figure script is checked against the committed table"
    stage_dir = tmp_path / "01_hold"
    stage_dir.mkdir()
    np.savez(stage_dir / "gate_progress.npz", timesteps=np.array([1e5, 2e5]), mean_reward=np.array([900.0, 1100.0]))
    assert plot_gate_progress.main([str(stage_dir), "--out", str(tmp_path / "g.png")]) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and "renamed" not in captured.out
    assert (tmp_path / "g.png").is_file()


def test_the_figure_scripts_bar_keys_are_the_bars_the_figure_draws(tmp_path):
    """``plot_gate_progress.FIGURE_BAR_KEYS``, which decides whether a renamed key's note names an undrawn bar, is
    the figure's: each of its keys, and of the renamed keys' replacements exactly those in it, adds a line to the
    figure (``visualization.plot_gate_progress``) when the block sets it."""
    pytest.importorskip("matplotlib")
    from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS
    from environments.shared.scripts.plot_gate_progress import FIGURE_BAR_KEYS
    from environments.shared.visualization import plot_gate_progress

    from .test_visualization import _gate_progress

    stage_dir = _gate_progress(tmp_path / "01_hold")  # every panel's rows

    def lines(curriculum: dict[str, Any]) -> int:
        figure = plot_gate_progress(stage_dir, curriculum_kwargs=curriculum)
        return sum(len(axis.get_lines()) for axis in figure.axes)

    unset = lines({})
    replacements = {replacement for replacement, _decision in RENAMED_CURRICULUM_KEYS.values()}
    for key in sorted(FIGURE_BAR_KEYS | replacements):
        assert (lines({key: 0.5}) > unset) == (key in FIGURE_BAR_KEYS), key
    assert FIGURE_BAR_KEYS & replacements == {"min_clean_hold_lcb"}


def test_reuse_refuses_a_candidate_recorded_under_it_before_rule_7(tmp_path):
    """Rule 7a: a certified hold node whose record sets an old key is refused naming the new one, before rule 7
    compares the gate digest (which differs here too, and would otherwise be named first)."""
    from environments.shared.ancestors import AncestorReuseError, find_certified_ancestor

    from .ancestors_helpers import STANCE_CURRICULUM, STANCE_TASK, build_trunk_run, trunk_plant

    edited_gate = {**STANCE_CURRICULUM, "max_unsupported_duty_ucb": 0.05}

    def find(run_dir: Path) -> Any:
        return find_certified_ancestor(
            run_dir,
            model_id=TYRANNOSAURUS_REX,
            entry=load_stage_manifest(TYRANNOSAURUS_REX).by_id("hold"),
            current_task_sha256=STANCE_TASK,
            plant_identity=trunk_plant(),
            current_gate_config=edited_gate,
        )

    # Without an old name, the edited gate is what refuses it (rule 7).
    build_trunk_run(tmp_path / "new_names")
    with pytest.raises(AncestorReuseError) as edited:
        find(tmp_path / "new_names")
    assert LEAD not in str(edited.value)
    stage_dir = build_trunk_run(
        tmp_path / "old_key", curriculum={**STANCE_CURRICULUM, "stance_probe_spawn_yaw_deg": [90.0]}
    )
    with pytest.raises(AncestorReuseError) as excinfo:
        find(tmp_path / "old_key")
    assert str(excinfo.value) == (
        f"{stage_dir} was written before {LEAD}: {_key_note('stance_probe_spawn_yaw_deg')}; a run from before the "
        "rename cannot be a trunk: retrain 'hold' in a new run"
    )
    assert str(edited.value) not in str(excinfo.value)


def test_reuse_refuses_a_candidate_holding_an_old_file_before_rule_7(tmp_path):
    """Rule 7a's file arm (decision 11: old files or keys): a certified hold node whose record sets only current
    keys but whose directory holds a hold report under its old name is refused naming the file, under the gate it
    was judged under (which reuses it without the file) and under an edited gate, whose rule-7 refusal is never
    reached."""
    from environments.shared.ancestors import AncestorReuseError, find_certified_ancestor

    from .ancestors_helpers import STANCE_CURRICULUM, STANCE_TASK, build_trunk_run, trunk_plant

    edited_gate = {**STANCE_CURRICULUM, "max_unsupported_duty_ucb": 0.05}

    def find(run_dir: Path, gate: dict[str, Any]) -> Any:
        return find_certified_ancestor(
            run_dir,
            model_id=TYRANNOSAURUS_REX,
            entry=load_stage_manifest(TYRANNOSAURUS_REX).by_id("hold"),
            current_task_sha256=STANCE_TASK,
            plant_identity=trunk_plant(),
            current_gate_config=gate,
        )

    assert not set(STANCE_CURRICULUM) & set(RENAMED_KEYS), "the record sets only current keys"
    run_dir = tmp_path / "old_file"
    stage_dir = build_trunk_run(run_dir)
    # Without the old file: reused under its own gate, refused by rule 7 under the edited one.
    assert find(run_dir, STANCE_CURRICULUM).stage_dir == stage_dir
    with pytest.raises(AncestorReuseError) as edited:
        find(run_dir, edited_gate)
    assert LEAD not in str(edited.value)
    (stage_dir / "stance_heading_report.json").write_text("{}\n", encoding="utf-8")
    for gate in (STANCE_CURRICULUM, edited_gate):
        with pytest.raises(AncestorReuseError) as excinfo:
            find(run_dir, gate)
        assert str(excinfo.value) == (
            f"{stage_dir} was written before {LEAD}: {_file_note('stance_heading_report.json')}; a run from before "
            "the rename cannot be a trunk: retrain 'hold' in a new run"
        )
        assert str(edited.value) not in str(excinfo.value)


def test_the_backfill_refuses_a_stage_holding_an_old_file_under_both_gate_modes(tmp_path):
    """The backfill's file arm (decision 11): a stage whose record sets only current keys but whose folder holds
    ``stance_gate_report.json`` is refused naming the file, under ``--gate recorded`` and ``--gate current``, and
    writes nothing; without the file it is refused for something else (here: no handoff pair in ``models/``)."""
    from environments.shared.scripts.backfill_gate_verdict import BackfillError, backfill_gate_verdict

    block = _hold_block(TYRANNOSAURUS_REX)
    assert not set(block) & set(RENAMED_KEYS), "the record sets only current keys"
    stage_dir = _stage_record(tmp_path / "20261211_090000" / "01_hold", block)
    with pytest.raises(BackfillError) as without:
        backfill_gate_verdict(stage_dir, gate="recorded")
    assert LEAD not in str(without.value)
    (stage_dir / "stance_gate_report.json").write_text("{}\n", encoding="utf-8")
    before = _files(stage_dir)
    for gate in ("recorded", "current"):
        with pytest.raises(BackfillError) as excinfo:
            backfill_gate_verdict(stage_dir, gate=gate)
        assert str(excinfo.value) == (
            f"{stage_dir} was written before {LEAD}: {_file_note('stance_gate_report.json')}. Nothing is "
            "backfilled: the verdict would be judged from files no reader accepts. Retrain the stage in a new run."
        )
        assert _files(stage_dir) == before


class TestRenamedReportSchemas:
    """Item 2: a report, panel or probe record under a renamed schema id is refused by every reader, naming the
    id that replaced it; any other schema is read as before."""

    @staticmethod
    def _message(old: str) -> str:
        from environments.shared.curriculum.gate_schema import renamed_report_schema_message

        message = renamed_report_schema_message(old)
        assert message is not None
        return message

    def test_the_table_is_the_committed_one(self):
        from environments.shared.curriculum.gate_schema import RENAMED_REPORT_SCHEMAS

        assert RENAMED_REPORT_SCHEMAS == {old: (new, DECISION) for old, new in RENAMED_SCHEMAS.items()}

    def test_the_replacements_are_the_live_constants(self):
        from environments.shared.curriculum.gate_schema import RENAMED_REPORT_SCHEMAS
        from environments.shared.curriculum.stance_gate_v2 import STANCE_V2_REPORT_SCHEMA
        from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_REPORT_SCHEMA
        from environments.shared.reporting.stance_report import HEADING_PROBE_SCHEMA, REPORT_SCHEMA

        live = {REPORT_SCHEMA, STANCE_V2_REPORT_SCHEMA, STANCE_HEADING_REPORT_SCHEMA, HEADING_PROBE_SCHEMA}
        assert {replacement for replacement, _decision in RENAMED_REPORT_SCHEMAS.values()} == live
        assert not set(RENAMED_REPORT_SCHEMAS) & live
        assert (REPORT_SCHEMA, STANCE_V2_REPORT_SCHEMA) == (
            "mesozoic.hold-gate-report/v7",
            "mesozoic.hold-gate-report/v6",
        )

    @pytest.mark.parametrize(("old", "new"), list(RENAMED_SCHEMAS.items()))
    def test_every_reader_refuses_the_id(self, old, new, tmp_path):
        from environments.shared.curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND, STANCE_V2_REPORT_SCHEMA
        from environments.shared.reporting import evaluate_stage_gate
        from environments.shared.reporting.gates import (
            _stance_report_identity_refusals,
            stance_heading_report_refusals,
        )
        from environments.shared.reporting.stance_report import (
            REPORT_SCHEMA,
            StanceGateReportError,
            heading_probe_warnings,
            render_stance_gate_report,
            write_stance_heading_report,
            write_stance_panel_evidence,
        )
        from environments.shared.scripts.stance_gate_report import hold_source_report

        message = self._message(old)
        assert f"use {new!r}" in message
        report = _v1_report(old)
        stage_results = {"best_model_reward": 1e9, "best_model_length": 1000.0, "best_model_success_rate": 1.0}
        # The v1 judge, on the Allosaurus's last hold_quality/v1 block (committed until decision D-D74): refused,
        # where the live id is judged.
        v1_block = legacy_hold_curriculum(ALLOSAURUS_FRAGILIS)
        assert v1_block["gate_kind"] == "hold_quality/v1"
        assert evaluate_stage_gate(v1_block, stage_results, stage=1, stance_report=report) == (
            False,
            [f"stage 1 hold report: {message}"],
        )
        assert evaluate_stage_gate(v1_block, stage_results, stage=1, stance_report=_v1_report(REPORT_SCHEMA)) == (
            True,
            [],
        )
        # The v2 judge's identity refusals, and the certificate's admission.
        v2_refusals = _stance_report_identity_refusals(
            _hold_block(TYRANNOSAURUS_REX), report, kind=STANCE_GATE_V2_KIND, schema=STANCE_V2_REPORT_SCHEMA, stage=1
        )
        assert v2_refusals[0] == f"stage 1 hold report: {message}"
        assert not [refusal for refusal in v2_refusals if "has schema" in refusal]
        assert stance_heading_report_refusals(_hold_block(TYRANNOSAURUS_REX), report, stage=1, stage_dir=tmp_path) == [
            f"stage 1 declares hold_quality_heading/v1 but its hold report: {message}"
        ]
        # The renderer and the panel writer, which write nothing.
        written = tmp_path / "written"
        written.mkdir()
        with pytest.raises(StanceGateReportError) as rendered:
            render_stance_gate_report(report)
        assert str(rendered.value) == f"hold gate report: {message}"
        with pytest.raises(StanceGateReportError) as panel:
            write_stance_panel_evidence(written, report)
        assert str(panel.value) == f"hold gate report: {message}"
        with pytest.raises(ValueError) as certificate:
            write_stance_heading_report(written, report)
        assert str(certificate.value) == f"six-heading certificate: {message}"
        assert list(written.iterdir()) == []
        # --hold-from-report.
        source = tmp_path / "source.json"
        source.write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(StanceGateReportError) as held:
            hold_source_report(source)
        assert str(held.value) == f"{source}: {message}"
        # The heading probe reader.
        assert heading_probe_warnings({**report, "rows": []}) == [
            f"the heading probe: {message}; heading robustness is unmeasured"
        ]

    @pytest.mark.parametrize("old", list(RENAMED_SCHEMAS))
    def test_the_cli_exits_on_the_refusal(self, old, tmp_path, monkeypatch, capsys):
        """``main`` reads ``--hold-from-report`` before it rolls anything (and then rolls no measurement panel), so it
        is run: a report under a renamed id ends the process through ``SystemExit`` carrying the refusal text, which
        Python prints on stderr with exit status 1, and nothing is built, rendered or written.  The call it runs
        through is ``main``'s only ``hold_source_report(...)`` call, so no other path reads the report unguarded."""
        import sys

        from environments.shared.scripts import stance_gate_report as script

        tree = ast.parse(Path(script.__file__).read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        calls = [
            call
            for call in ast.walk(main)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "hold_source_report"
        ]
        assert len(calls) == 1

        def forbidden(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a refused --hold-from-report must stop before anything is rolled")

        monkeypatch.setattr(script, "build_stance_gate_report", forbidden)
        monkeypatch.setattr(script, "build_stance_heading_report", forbidden)
        source = tmp_path / "source.json"
        source.write_text(json.dumps({"schema": old}), encoding="utf-8")
        out_dir = tmp_path / "out"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "stance_gate_report.py",
                "--species",
                TYRANNOSAURUS_REX.species,
                "--embodiment",
                TYRANNOSAURUS_REX.embodiment,
                "--model",
                str(tmp_path / "m.zip"),
                "--hold-constant",
                "--hold-from-report",
                str(source),
                "--out-dir",
                str(out_dir),
            ],
        )
        with pytest.raises(SystemExit) as excinfo:
            script.main()
        assert excinfo.value.code == f"cannot read --hold-from-report {source}: {source}: {self._message(old)}"
        assert capsys.readouterr().out == ""
        assert not out_dir.exists()

    def test_one_full_text(self):
        assert self._message("mesozoic.stance-gate-report/v4") == (
            "report schema 'mesozoic.stance-gate-report/v4' was renamed to 'mesozoic.hold-gate-report/v7' (decision "
            "D-D82); use 'mesozoic.hold-gate-report/v7' (no reader accepts both names, so a frozen record declaring the "
            "old one cannot be re-judged: retrain the stage)"
        )


class TestRenamedArtifactNames:
    """Item 3: a stage file under a renamed name is never read as the new one: the run index lists and explains it,
    and the audit names it beside the missing panel."""

    def test_the_table_is_the_committed_one(self):
        from environments.shared.curriculum.gate_schema import RENAMED_ARTIFACT_NAMES

        assert RENAMED_ARTIFACT_NAMES == {old: (new, DECISION) for old, new in RENAMED_FILES.items()}

    def test_the_table_is_the_writers_names(self, tmp_path):
        """The replacements are exactly the names the writers write, and no writer writes an old one."""
        from environments.shared.curriculum.gate_schema import RENAMED_ARTIFACT_NAMES
        from environments.shared.curriculum.stance_heading_gate import (
            STANCE_HEADING_PANEL_CSV,
            STANCE_HEADING_REPORT_JSON,
            STANCE_HEADING_REPORT_TXT,
        )
        from environments.shared.reporting.run_index import PROBE_REPORTS
        from environments.shared.reporting.stance_report import (
            _PROBE_MARKERS,
            HEADING_PROBE_JSON,
            REPORT_SCHEMA,
            write_stance_gate_report,
        )

        written = write_stance_gate_report(tmp_path, _v1_report(REPORT_SCHEMA))
        rolled = sorted(path.name for path in tmp_path.iterdir())
        assert rolled == ["hold_gate_report.json", "hold_gate_report.txt", "hold_panel_selected.csv"]
        assert sorted(path.name for path in written.values()) == rolled
        # Each probe writes its text file (run_index.PROBE_REPORTS, pinned to the writers by test_run_index) and a
        # JSON file of the same stem; _PROBE_MARKERS adds the heading guard stem no writer may use.
        stems = {name.rsplit(".", 1)[0] for name in PROBE_REPORTS.values()} | set(_PROBE_MARKERS.values())
        names = {
            *rolled,
            *(f"{stem}.{extension}" for stem in stems for extension in ("json", "txt")),
            HEADING_PROBE_JSON,
            STANCE_HEADING_REPORT_JSON,
            STANCE_HEADING_REPORT_TXT,
            STANCE_HEADING_PANEL_CSV,
        }
        assert {replacement for replacement, _decision in RENAMED_ARTIFACT_NAMES.values()} == names
        assert not names & set(RENAMED_ARTIFACT_NAMES)

    def test_the_run_index_lists_an_old_file_under_renamed_and_explains_it_once(self, tmp_path):
        from environments.shared.reporting.run_index import ROLES, UNCLASSIFIED, build_run_index, classify

        assert "renamed" in ROLES
        run = TYRANNOSAURUS_REX.path(tmp_path / "logs") / "ppo" / "20261211_090000"
        curriculum = {
            "gate_kind": "hold_quality_heading/v1",
            **{old: UNSET_VALUES.get(old, 0.8) for old in RENAMED_KEYS},
        }
        stage_dir = _stage_record(run / "01_hold", curriculum)
        for name in RENAMED_FILES:
            (stage_dir / name).write_text("{}\n", encoding="utf-8")
        for name in RENAMED_FILES:
            assert classify(f"01_hold/{name}", model_id=TYRANNOSAURUS_REX) == ("hold", "renamed"), name
        index = build_run_index(run)
        roles = {entry["path"]: entry["role"] for entry in index["files"]}
        assert roles == {
            "01_hold/stage_config.json": "config",
            **{f"01_hold/{name}": "renamed" for name in RENAMED_FILES},
        }
        notes = [_file_note(name) for name in sorted(RENAMED_FILES)] + [_key_note(key) for key in sorted(RENAMED_KEYS)]
        explained = [warning for warning in index["warnings"] if LEAD in warning]
        assert explained == [
            f"01_hold/ was written before {LEAD}, so nothing in it is read under an old name: "
            + "; ".join(f"01_hold/{note}" for note in notes)
        ]
        assert not [warning for warning in index["warnings"] if UNCLASSIFIED in warning]
        (node,) = [node for node in index["summary"]["nodes"] if node["dir"] == "01_hold"]
        assert node["certificate"] is None and node["probes"] == [] and node["missing_probes"] == []

    def test_the_run_index_explains_an_old_file_in_a_kept_stage_folder_once(self, tmp_path, monkeypatch):
        """A node the run holds as an ``ancestors/<id>/`` record beside its own stage folder (kept, not published):
        the kept folder's old-named file is listed under ``renamed`` and explained once, in the words an own stage
        folder gets, from its name alone.  The warning does not consult a kept folder's ``stage_config.json`` (in a
        screen run the index reads only its verdict from it), so the old key it records is not named."""
        from environments.shared.reporting.run_index import build_run_index

        from .result_bundle_helpers import _write_ancestor_record
        from .test_run_index import _provenance

        # A screen run, so that no exclusion rule reads the folder's records either (they are the certify tree's),
        # with its provenance.json, so that the run's plant is not looked for in its stage folders.
        run = TYRANNOSAURUS_REX.path(tmp_path / "logs") / "ppo_screen" / "20261211_090000"
        run.mkdir(parents=True)
        _provenance(run, TYRANNOSAURUS_REX)
        _write_ancestor_record(run, 1, model_id=TYRANNOSAURUS_REX)
        kept = _stage_record(run / "01_hold", {"gate_kind": "hold_quality/v2", "min_clean_stance_lcb": 0.8})
        (kept / "stance_heading_report.txt").write_text("GATE: PASS\n", encoding="utf-8")
        opened: list[Path] = []
        real_read_text = Path.read_text

        def read_text(self, *args, **kwargs):  # as test_run_index's read-once test counts the records read
            opened.append(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)
        index = build_run_index(run)
        assert [path.name for path in opened if kept in path.parents] == ["gate_verdict.json"]
        roles = {entry["path"]: entry["role"] for entry in index["files"]}
        assert roles["01_hold/stance_heading_report.txt"] == "renamed"
        explained = [warning for warning in index["warnings"] if LEAD in warning]
        assert explained == [
            f"01_hold/ was written before {LEAD}, so nothing in it is read under an old name: "
            f"01_hold/{_file_note('stance_heading_report.txt')}"
        ]
        (node,) = [node for node in index["summary"]["nodes"] if node["id"] == "hold"]
        assert (node["verdict"], node["dir"], node["own_dir"]) == ("reused", None, "01_hold")
        assert node["certificate"] is None and node["probes"] == []

    @pytest.mark.parametrize(
        ("function", "new", "old"),
        [
            ("_validate_stance_panel_evidence", "hold_panel_selected.csv", "stance_panel_selected.csv"),
            ("_validate_stance_v2_panel_evidence", "hold_panel_selected.csv", "stance_panel_selected.csv"),
            (
                "_validate_stance_heading_panel_evidence",
                "hold_heading_panel_selected.csv",
                "stance_heading_panel_selected.csv",
            ),
        ],
    )
    def test_the_audit_names_the_old_panel(self, tmp_path, function, new, old):
        from environments.shared.curriculum.gate_schema import renamed_artifact_name_message
        from environments.shared.result_bundle import ResultBundleError, evidence

        validate = getattr(evidence, function)
        kwargs: dict[str, Any] = {"env_kwargs": {}, "stage": 1, "panel_seed_start": 3042}
        if function != "_validate_stance_panel_evidence":
            kwargs.update(
                certified_hash=None, certified_normalization=None, model_id=TYRANNOSAURUS_REX, task_sha256=None
            )
        with pytest.raises(ResultBundleError) as bare:
            validate(tmp_path / new, {}, **kwargs)
        assert "is missing" in str(bare.value) and "is there" not in str(bare.value)
        (tmp_path / old).write_text("episode\n", encoding="utf-8")
        with pytest.raises(ResultBundleError) as noted:
            validate(tmp_path / new, {}, **kwargs)
        first, rest = str(bare.value).split(". ", 1)
        assert str(noted.value) == f"{first} ({old} is there: {renamed_artifact_name_message(old)}). {rest}"

    def test_publication_refuses_a_recorded_old_key_before_the_panel_checks(self, tmp_path, stable_provenance):
        """A stage recording the T. rex hold block under the old names is refused for its keys (evidence's
        ``retired_gate_declarations`` check), before the six-heading arm looks for its panel and compares each
        row's ``gate_sha256``: the old panel beside it is never read or named."""
        from environments.shared.curriculum.gate_schema import renamed_curriculum_key_message
        from environments.shared.result_bundle import ResultBundleError, validate_evaluation_evidence

        from .test_result_bundle_evidence import _bundle_summary_and_provenance, _declare_on_leaf_stage

        run_dir = tmp_path / "run"
        summary, provenance = _bundle_summary_and_provenance(run_dir)
        recorded = _under_old_names(_hold_block(TYRANNOSAURUS_REX))
        _declare_on_leaf_stage(run_dir, recorded)
        (run_dir / "stage2" / "stance_heading_panel_selected.csv").write_text("episode\n", encoding="utf-8")
        expected = "stage 2 publication gate config: " + "; ".join(
            str(renamed_curriculum_key_message(key)) for key in sorted(set(recorded) & set(RENAMED_KEYS))
        )
        for passed in (True, False):
            summary["stages"]["2"]["stage_passed"] = passed
            with pytest.raises(ResultBundleError) as excinfo:
                validate_evaluation_evidence(run_dir, summary, provenance)
            assert str(excinfo.value) == expected

    def test_one_full_text(self):
        from environments.shared.curriculum.gate_schema import renamed_artifact_name_message

        assert renamed_artifact_name_message("stance_gate_report.json") == (
            "file 'stance_gate_report.json' was renamed to 'hold_gate_report.json' (decision D-D82); use "
            "'hold_gate_report.json' (no reader accepts both names, so a frozen record saved under the old one cannot "
            "be re-judged: retrain the stage)"
        )


class TestPreReportRenameRuns:
    """Item 4: a session re-entering a run written after the second change and before this one is refused before
    anything is written, in the notebook and on the command line, and the Drive summary names its records."""

    @staticmethod
    def _run(run_dir: Path, stage_dirname: str = "01_hold") -> Path:
        """A run whose hold folder holds an old probe file and records an old probe key (§3.2's measured case)."""
        stage_dir = _stage_record(
            run_dir / stage_dirname, {"gate_kind": "hold_quality/v2", "stance_probe_impulse_speeds": [0.25, 0.5]}
        )
        (stage_dir / "stance_gate_probe_impulse.txt").write_text("probe\n", encoding="utf-8")
        return stage_dir

    def test_a_session_re_entering_such_a_run_is_refused(self, tmp_path):
        from environments.shared.result_bundle import ResultBundleError, refuse_pre_report_rename_run

        chain = load_stage_manifest(TYRANNOSAURUS_REX).chain_for("hold")
        run = tmp_path / "20261211_090000"
        self._run(run)
        with pytest.raises(ResultBundleError) as excinfo:
            refuse_pre_report_rename_run(run, model_id=TYRANNOSAURUS_REX, chain=chain)
        assert str(excinfo.value) == (
            f"Run '20261211_090000' ({run}) was written before decision D-D82 renamed its hold report files and "
            "[curriculum] keys (its third change, R3): 01_hold/stance_gate_probe_impulse.txt: file "
            "'stance_gate_probe_impulse.txt' was renamed to 'hold_gate_probe_impulse.txt' (decision D-D82); use "
            "'hold_gate_probe_impulse.txt' (no reader accepts both names, so a frozen record saved under the old one "
            "cannot be re-judged: retrain the stage); 01_hold/stage_config.json: [curriculum] key "
            "'stance_probe_impulse_speeds' was renamed to 'hold_probe_impulse_speeds' (decision D-D82); use "
            "'hold_probe_impulse_speeds' (no reader accepts both names, so a frozen record setting the old one cannot "
            "be re-judged: retrain the stage). Nothing has been trained or written. Start a new run: in the "
            'configuration cell set RUN_ID = "" (or any id no run uses yet) and leave TRUNK_FROM empty; a run from '
            "before the rename cannot be a trunk."
        )
        # An ancestors/ record copied from such a trunk.
        copied = tmp_path / "20261212_090000"
        _stage_record(copied / "ancestors" / "hold", {"stance_probe_spawn_yaw_deg": [90.0]})
        with pytest.raises(ResultBundleError) as excinfo:
            refuse_pre_report_rename_run(copied, model_id=TYRANNOSAURUS_REX, chain=chain)
        assert str(excinfo.value) == _pre_report_rename_refusal(
            copied, [f"ancestors/hold/{_key_note('stance_probe_spawn_yaw_deg')}"]
        )
        # A fresh run, a run not yet created and a run holding only the new names pass.
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        refuse_pre_report_rename_run(fresh, model_id=TYRANNOSAURUS_REX, chain=chain)
        refuse_pre_report_rename_run(tmp_path / "absent", model_id=TYRANNOSAURUS_REX, chain=chain)
        current = tmp_path / "current"
        stage_dir = _stage_record(current / "01_hold", _hold_block(TYRANNOSAURUS_REX))
        for name in RENAMED_FILES.values():
            (stage_dir / name).write_text("{}\n", encoding="utf-8")
        refuse_pre_report_rename_run(current, model_id=TYRANNOSAURUS_REX, chain=chain)

    def test_the_notebook_resolve_cell_calls_it_before_anything_is_written(self, tmp_path):
        """The SB3 notebook's resolve step (``notebook_support/sb3/curriculum.py``, ``Curriculum.resolve``) calls the
        refusal right after R2's and before the complete-run refusal and the trunk record; executed on such a run
        (complete besides), it refuses and nothing is written."""
        from environments.shared.config import load_all_stages
        from environments.shared.result_bundle import DEFAULT_MANIFEST_NAME, ResultBundleError

        from .test_sb3_notebook_pins import CONFIG_CELL_MARKER, RESOLVE_CELL_MARKER, _cell, _configure

        resolve_cell = _cell(RESOLVE_CELL_MARKER)
        guard = ast.parse(resolve_cell).body[-1]
        assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "RUN_DIR is not None"
        # The rename checks run even during report-only repairs. Training guards follow in a nested block.
        statements = (node for node in ast.walk(guard) if isinstance(node, ast.Expr))
        called = [
            ast.unparse(statement.value.func)
            for statement in sorted(statements, key=lambda node: node.lineno)
            if isinstance(statement.value, ast.Call)
        ]
        assert called[:3] == ["refuse_pre_rename_run", "refuse_pre_report_rename_run", "refuse_complete_run_session"]
        run_dir = tmp_path / "20261211_090000"
        self._run(run_dir)
        (run_dir / DEFAULT_MANIFEST_NAME).write_text(json.dumps({"status": "complete"}), encoding="utf-8")
        before = _files(run_dir)
        namespace: dict[str, Any] = {"load_all_stages": load_all_stages, "load_stage_manifest": load_stage_manifest}
        _configure(_cell(CONFIG_CELL_MARKER), namespace)
        namespace.update(LOG_BASE=tmp_path / "logs", RUN_DIR=run_dir, TRUNK_DIR=None, BEHAVIOR="locomote")
        assert namespace["MODEL_ID"] == VELOCIRAPTOR_MONGOLIENSIS
        with pytest.raises(ResultBundleError) as excinfo:
            exec(compile(resolve_cell, "notebook_support/sb3/curriculum.py", "exec"), namespace)
        assert str(excinfo.value) == _pre_report_rename_refusal(
            run_dir,
            [
                f"01_hold/{_file_note('stance_gate_probe_impulse.txt')}",
                f"01_hold/{_key_note('stance_probe_impulse_speeds')}",
            ],
        )
        assert _files(run_dir) == before
        assert not (run_dir / "trunk_run.json").exists(), "nothing is recorded into a run from before the rename"

    def test_the_drive_summary_names_each_renamed_record_once(self, tmp_path, monkeypatch, capsys):
        """The Drive summary lists a run holding ``01_hold/stance_gate_report.json`` and a record setting
        ``min_clean_stance_lcb`` in ``RENAMED_RECORDS``, under one header, each note once."""
        pytest.importorskip("pandas")  # before cell 5, which pip-installs pandas when the import fails
        import subprocess

        from .test_drive_summary_notebook import DRIVE_SUMMARY_PATH, READER_CELL_MARKERS

        def _no_install(command: Any, **kwargs: Any) -> None:
            raise AssertionError(f"a reader cell ran {command}")

        monkeypatch.setattr(subprocess, "check_call", _no_install)
        logs = tmp_path / "logs"
        run_path = "ppo/20261211_090000"
        run = TYRANNOSAURUS_REX.path(logs) / run_path
        stage_dir = _stage_record(
            run / "01_hold", {"gate_kind": "hold_quality_heading/v1", "min_clean_stance_lcb": 0.8}
        )
        (stage_dir / "stance_gate_report.json").write_text("{}\n", encoding="utf-8")
        sources = code_cell_sources(DRIVE_SUMMARY_PATH)
        namespace: dict[str, Any] = {"LOGS_DIR": logs, "Path": Path, "display": lambda value: None}
        for marker in READER_CELL_MARKERS:
            index = next(index for index, source in enumerate(sources) if marker in source)
            exec(compile(sources[index], f"google_drive_summary code cell {index}", "exec"), namespace)
        out = capsys.readouterr().out
        notes = [f"01_hold/{_file_note('stance_gate_report.json')}", f"01_hold/{_key_note('min_clean_stance_lcb')}"]
        assert namespace["RENAMED_RECORDS"] == [(run, note) for note in notes]
        header = (
            "Hold reports and [curriculum] keys under a name decision D-D82 renamed (its third change, R3; not read):\n"
        )
        assert out.count(header) == 1
        for note in notes:
            assert out.count(note) == 1
            assert f"  tyrannosaurus_rex/anatomical/{run_path}/{note}\n" in out
        assert out.index(header) < out.index(notes[0])

    def test_a_command_line_resume_into_such_a_stage_is_refused(self, tmp_path, monkeypatch):
        """``train_base.train(..., task_load_mode="resume_same_stage")`` into a stage directory holding an old name
        is refused naming it, before its ``stage_config.json`` is saved again (the directory's bytes are unchanged).
        Through ``test_resume_record_integrity``'s harness, which stops ``train`` at that save."""
        from environments.shared.config import ResumeRefusedError, load_all_stages, save_stage_config

        from .test_resume_record_integrity import RESEEDED, _ConfigReached, _sb3_style_zip, _train_to_the_config_save

        stage_dir = tmp_path / "run" / "01_hold"
        save_stage_config(
            stage_dir,
            1,
            load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)[1],
            "PPO",
            extra=RESEEDED,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
        )
        checkpoint = _sb3_style_zip(stage_dir / "models" / "stage1_200000_steps.zip")
        resume = {"load_path": str(checkpoint), "task_load_mode": "resume_same_stage", "seed": 1042}
        # The harness reaches the save while the directory holds only new names.
        with pytest.raises(_ConfigReached):
            _train_to_the_config_save(monkeypatch, stage_dir, **resume)
        (stage_dir / "stance_heading_probe.json").write_text("{}\n", encoding="utf-8")
        before = _files(stage_dir)
        with pytest.raises(ResumeRefusedError) as excinfo:
            _train_to_the_config_save(monkeypatch, stage_dir, **resume)
        assert str(excinfo.value) == (
            f"{stage_dir} was written before {LEAD}: 01_hold/{_file_note('stance_heading_probe.json')}. A resume would "
            "continue a stage whose records no reader accepts: start a new run (a fresh RUN_ID) and train the node "
            "there."
        )
        assert _files(stage_dir) == before


def test_the_import_checks_refuse_a_chain_a_merge_and_a_stale_constant(monkeypatch):
    """Item 6: the checks at import (``gate_schema._check_renamed_gate_names`` and
    ``reporting.stance_report._check_renamed_report_names``) refuse an entry renamed to another old name, two old
    names renamed to one, and a live constant that is an old name.  The one test here that patches a table: it tests
    the checks themselves."""
    from environments.shared.curriculum import gate_schema
    from environments.shared.reporting import stance_report

    gate_schema._check_renamed_gate_names()
    stance_report._check_renamed_report_names()
    cases = [
        ("RENAMED_REPORT_SCHEMAS", "mesozoic.x-report/v1", "mesozoic.stance-gate-report/v4", "itself a renamed name"),
        ("RENAMED_ARTIFACT_NAMES", "x_report.json", "stance_gate_report.json", "itself a renamed name"),
        ("RENAMED_REPORT_SCHEMAS", "mesozoic.x-report/v1", "mesozoic.hold-gate-report/v7", "renames two names to one"),
        ("RENAMED_ARTIFACT_NAMES", "x_report.json", "hold_gate_report.json", "renames two names to one"),
    ]
    for table, old, replacement, refusal in cases:
        with monkeypatch.context() as patched:
            patched.setitem(getattr(gate_schema, table), old, (replacement, "D-T1"))
            with pytest.raises(RuntimeError, match=refusal):
                gate_schema._check_renamed_gate_names()
    for name, stale in (
        ("STANCE_V2_REPORT_SCHEMA", "mesozoic.stance-gate-report/v5"),
        ("STANCE_HEADING_REPORT_SCHEMA", "mesozoic.stance-heading-report/v2"),
        ("STANCE_HEADING_REPORT_JSON", "stance_heading_report.json"),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(gate_schema, name, stale)
            with pytest.raises(RuntimeError, match="is a live name that RENAMED_"):
                gate_schema._check_renamed_gate_names()
    for name, stale in (
        ("REPORT_SCHEMA", "mesozoic.stance-gate-report/v4"),
        ("HEADING_PROBE_SCHEMA", "mesozoic.stance-heading-probe/v1"),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(stance_report, name, stale)
            with pytest.raises(RuntimeError, match=r"is not a replacement gate_schema\.RENAMED_REPORT_SCHEMAS names"):
                stance_report._check_renamed_report_names()
    with monkeypatch.context() as patched:
        patched.setattr(stance_report, "HEADING_PROBE_JSON", "stance_heading_probe.json")
        with pytest.raises(RuntimeError, match=r"is not a replacement gate_schema\.RENAMED_ARTIFACT_NAMES names"):
            stance_report._check_renamed_report_names()
    with monkeypatch.context() as patched:
        patched.setitem(stance_report._PROBE_MARKERS, "spawn_yaw", "stance_gate_probe_heading")
        with pytest.raises(RuntimeError, match=r"is not a replacement gate_schema\.RENAMED_ARTIFACT_NAMES names"):
            stance_report._check_renamed_report_names()
    # Unpatched, both pass again.
    gate_schema._check_renamed_gate_names()
    stance_report._check_renamed_report_names()
