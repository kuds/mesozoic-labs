"""Executed tests of ``notebooks/google_drive_summary.ipynb`` (cleanup CU-15).

The scanner lives in ``notebook_support.drive_summary``. Run the actual
import, scan and display cells over logs that exercise every route through the scanner.
The tree holds a complete run and one whose summary no longer matches its manifest
in today's layout (``<run_id>/stages/NN_<stage id>/``), a partial and a failed run with stages
directly under the run root, an older flat run and a March 2026 sweep. The walk also finds an
interrupted run without a published bundle, which the audit quarantines. Unversioned runs appear only in the
audit. Retired sweeps must yield no rows or audits.

Section 9's cell saves the table to ``runs_summary.csv`` with the repository's offline judgements
(``reporting.runs_summary``, tested by itself in ``test_reporting_runs_summary.py``); its test runs the
cell with runs and a ledger, with each alone, with neither, and with no logs directory.

Cell 5 pip-installs pandas when it cannot import it, so the reader and export tests skip without
pandas; the ``test`` extra declares it (and jinja2, which the styled table's ``DataFrame.style``
needs), so every shared leg of CI runs them. The setup and install cell tests need no pandas.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from environments.shared.curriculum.command_tracking_evidence import COMMAND_TRACKING_PANEL_CSV
from environments.shared.gait.locomotion_metrics import EARLIER_GAIT_MEASUREMENT, GAIT_MEASUREMENT
from environments.shared.model_id import ModelId
from environments.shared.reporting import save_result_bundle
from environments.shared.result_bundle import initialize_result_bundle, write_artifact_manifest
from environments.shared.run_layout import stage_file
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname
from notebook_support.drive_summary import scan_logs
from notebook_support.sb3.curriculum import Curriculum

from .notebook_cells import REPO_ROOT, cell_index, code_cell, code_cell_sources
from .result_bundle_helpers import _complete_bundle, _complete_bundle_inputs, _plant_identity
from .test_publish_cell import _initialize_run, _judged_run, _namespace, _publish

DRIVE_SUMMARY_PATH = REPO_ROOT / "notebooks" / "google_drive_summary.ipynb"
#: Imports, scanner and audit tables, in notebook order.
READER_CELL_MARKERS = ("import pandas as pd", "scan = scan_logs(LOGS_DIR)", "bundle_audit_df = ")


@pytest.mark.parametrize("importable,mounted,mounts", [(True, False, True), (True, True, False), (False, False, False)])
def test_the_setup_cell_mounts_drive_only_from_colab_and_only_once(monkeypatch, importable, mounted, mounts):
    """The setup cell's ``if IN_COLAB:`` block up to its Git block, run with google.colab faked or absent."""
    colab_block = next(
        node for node in ast.parse(code_cell(DRIVE_SUMMARY_PATH, "REPO_REF =")).body if isinstance(node, ast.If)
    )
    git_start = next(
        index
        for index, node in enumerate(colab_block.body)
        if isinstance(node, ast.Import) and node.names[0].name == "pathlib"
    )
    calls = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=calls.append)
    monkeypatch.setitem(sys.modules, "google.colab", colab if importable else None)
    monkeypatch.setattr(os.path, "ismount", lambda path: mounted and path == "/content/drive")
    namespace = {"os": os, "Path": Path}
    head = ast.Module(body=colab_block.body[:git_start], type_ignores=[])
    exec(compile(head, "drive_summary_mount", "exec"), namespace)
    assert calls == (["/content/drive"] if mounts else [])
    assert namespace["LOGS_DIR"] == Path("/content/drive/MyDrive/mesozoic-labs/logs")


@pytest.mark.parametrize("installed", [False, True])
def test_the_install_cell_asks_for_the_package_before_it_puts_the_checkout_on_the_path(
    monkeypatch, tmp_path, installed
):
    """A fresh runtime installs the checkout (and so its dependencies); one that has it skips the install. The
    setup cell leaves ``sys.path`` alone, so the checkout cannot answer ``find_spec`` for an install."""
    import importlib.util

    repo_root = tmp_path / "mesozoic-labs"
    installs = []

    def find_spec(name, *args):
        assert name == "environments" and str(repo_root) not in sys.path, "asked after the path insert"
        return object() if installed else None

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(subprocess, "check_call", lambda command, **kwargs: installs.append(command))
    monkeypatch.setattr(sys, "path", list(sys.path))
    source = code_cell(DRIVE_SUMMARY_PATH, '"-m", "pip", "install", "-q", "-e"')
    exec(compile(source, "drive_summary_install", "exec"), {"IN_COLAB": True, "repo_root": repo_root})
    assert installs == (
        []
        if installed
        else [
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-e",
                str(repo_root),
                "-c",
                str(repo_root / "constraints.txt"),
            ]
        ]
    )
    assert sys.path[0] == str(repo_root)
    assert "sys.path" not in code_cell(DRIVE_SUMMARY_PATH, "REPO_REF =")


def _failed_bundle(run_dir: Path) -> None:
    """A canonical run none of whose stages passed: a ``failed`` manifest and its CSV, and no summary."""
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        dirname=lambda stage: stage_dirname(ModelId("velociraptor_mongoliensis", "anatomical"), stage),
    )
    for stage_result in stage_results:
        stage_result["gate_passed"] = stage_result["publication_gate_passed"] = False
    save_result_bundle(
        stage_results,
        stage_configs,
        ModelId("velociraptor_mongoliensis", "anatomical"),
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(ModelId("velociraptor_mongoliensis", "anatomical")),
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-failed",
    )


def _interrupted_run(run_dir: Path) -> None:
    """A run stopped in its first stage: the provenance the SB3 notebook captures before training and
    one ``NN_<stage id>`` directory, but no CSV, summary or artifact manifest yet."""
    initialize_result_bundle(
        run_dir,
        model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
        algorithm="PPO",
        backend="stable-baselines3",
        seed=42,
        evaluation_seeds=[101, 102],
        parallel_envs=4,
        hardware="test-cpu",
        plant_identity=_plant_identity(ModelId("velociraptor_mongoliensis", "anatomical")),
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-interrupted",
    )
    config = run_dir / "stages" / stage_dirname(ModelId("velociraptor_mongoliensis", "anatomical"), 1) / "config"
    config.mkdir(parents=True)
    (config / "stage_config.json").write_text(json.dumps({"name": "Stage 1", "algorithm": "PPO"}), encoding="utf-8")


def _legacy_run(run_dir: Path) -> None:
    """A run from before result bundles: ``stage1/`` holding a stage config and ``evaluations.npz``."""
    stage_dir = run_dir / "stage1"
    stage_dir.mkdir(parents=True)
    curriculum = {"min_avg_reward": 10.0, "min_eval_episodes": 3, "required_consecutive": 1}
    config = {"name": "Stance", "algorithm": "PPO", "library_version": "0.3.0", "curriculum": curriculum}
    (stage_dir / "stage_config.json").write_text(json.dumps(config), encoding="utf-8")
    np.savez(
        stage_dir / "evaluations.npz",
        timesteps=np.array([5000, 10000]),
        results=np.array([[5.0, 6.0, 7.0], [11.0, 12.0, 13.0]]),
        ep_lengths=np.array([[100, 100, 100], [200, 200, 200]]),
    )


def _legacy_sweep(sweep_dir: Path) -> None:
    """A March 2026 sweep folder: two trials of stage 1 in its ``collected_results.csv``."""
    sweep_dir.mkdir(parents=True)
    (sweep_dir / "collected_results.csv").write_text(
        "trial_id,stage,stage_name,stage_passed,best_mean_reward\nt1,1,Stance,True,42.0\nt2,1,Stance,False,7.0\n",
        encoding="utf-8",
    )


def test_the_reader_cells_read_todays_layout(tmp_path, monkeypatch, capsys, stable_provenance):
    pytest.importorskip("pandas")  # before cell 5, which pip-installs pandas when the import fails

    def _no_install(command, **kwargs):
        raise AssertionError(f"a reader cell ran {command}")

    monkeypatch.setattr(subprocess, "check_call", _no_install)
    logs = tmp_path / "logs"
    valid, partial, conflict, failed = (f"ppo/20261001_0{hour}0000" for hour in range(4))
    legacy, sweep = "ppo_20260301_120000", "sweeps/stage1_ppo_20260315_101500"
    model = ModelId("velociraptor_mongoliensis", "anatomical")
    for run in (valid, conflict):
        root = model.path(logs) / run
        _initialize_run(root, model)
        configs = _judged_run(root, model, (1, 2))
        _publish(_namespace(root, model, "locomote", configs))
    # The second run's summary no longer matches its artifact manifest, a canonical conflict.
    summary = model.path(logs) / conflict / "publication" / "summary.json"
    summary.write_text(summary.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _complete_bundle(
        logs / "tyrannosaurus_rex" / "anatomical" / partial,
        algorithm="PPO",
        backend="stable-baselines3",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=tuple(
            entry.reference for entry in load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical")).stages
        ),
        dirname=lambda stage: stage_dirname(ModelId("tyrannosaurus_rex", "anatomical"), stage),
    )
    _failed_bundle(logs / "velociraptor_mongoliensis" / "anatomical" / failed)
    interrupted = "ppo/20260930_120000"
    _interrupted_run(logs / "velociraptor_mongoliensis" / "anatomical" / interrupted)
    _legacy_run(logs / "velociraptor_mongoliensis" / "anatomical" / legacy)
    _legacy_sweep(logs / "velociraptor_mongoliensis" / "anatomical" / sweep)
    # Both old sweep layouts must be ignored even though their CSVs look like run markers.
    unread_sweep = logs / "velociraptor_mongoliensis" / "anatomical" / "sweeps" / "ppo_20260828_143000"
    unread_sweep.mkdir()
    (unread_sweep / "collected_results.csv").write_text(
        "trial_id,stage,stage_name,stage_passed,best_mean_reward\nt9,1,Stance,True,99.0\n", encoding="utf-8"
    )
    # A top-level directory that is no species of the manifest (a tree written under a species ID decision D-D33
    # retired looks the same) is named as skipped and never read, though it holds a run.
    _legacy_run(logs / "pre_rename_tree" / legacy)

    sources = code_cell_sources(DRIVE_SUMMARY_PATH)
    indexes = [cell_index(sources, marker) for marker in READER_CELL_MARKERS]
    assert indexes == sorted(indexes), "the reader cells must run in the notebook's order"
    displayed = []
    namespace = {"LOGS_DIR": logs, "Path": Path, "display": displayed.append}
    for index in indexes:
        exec(compile(sources[index], f"google_drive_summary code cell {index}", "exec"), namespace)

    out = capsys.readouterr().out
    # The Velociraptor runs end at locomote. The T. rex run also has recovery and direction following.
    assert "Found 8 stage results across 3 training runs." in out
    assert "Runs marked legacy-unverified appear only in this audit." in out
    assert "Skipped top-level directories (not a species of the manifest; not read): pre_rename_tree" in out
    assert namespace["SKIPPED_DIRS"] == ["pre_rename_tree"]
    assert set(zip(namespace["df"]["species"], namespace["df"]["embodiment"])) == {
        ("velociraptor_mongoliensis", "anatomical"),
        ("tyrannosaurus_rex", "anatomical"),
    }
    columns = ["species", "run_dir", "stage", "stage_name", "stage_passed", "source", "backend", "bundle_status"]
    rows = [tuple(str(value) for value in row) for row in namespace["df"][columns].itertuples(index=False)]
    sb3 = "stable-baselines3"
    expected = [
        *(
            ("velociraptor_mongoliensis", valid, str(s), f"Stage {s}", "True", "training", sb3, "canonical-valid")
            for s in (1, 2)
        ),
        *(
            (
                "tyrannosaurus_rex",
                partial,
                str(s),
                f"Stage {s}",
                str(s != "recover"),
                "training",
                sb3,
                "canonical-partial",
            )
            for s in (1, "recover", 2, "follow_direction")
        ),
        *(
            ("velociraptor_mongoliensis", failed, str(s), f"Stage {s}", "False", "training", sb3, "failed")
            for s in (1, 2)
        ),
    ]
    assert sorted(rows) == sorted(expected)
    df = namespace["df"]
    assert set(df["algorithm"]) == {"PPO"}
    assert set(zip(df["run_dir"], df["run_id"])) == {
        (valid, Path(valid).name),
        (partial, "tyrannosaurus_rex-anatomical-stable-baselines3-ppo-test"),
        (failed, "velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-failed"),
    }
    # The training library and backend versions come from their own provenance fields.
    assert set(df["library_version"]) == {"0.3.3.dev0"}
    assert set(df.loc[df["bundle_status"] == "failed", "backend_version"]) == {"test-backend-1.0"}
    assert df["backend_version"].astype(bool).all()
    assert df["best_mean_reward"].notna().all() and df["timesteps"].notna().all()
    # The scanner reads these from summary.json with .get(), so a renamed key would give None, not an error.
    summary_metrics = [
        "best_mean_reward",
        "last_mean_reward",
        "last_mean_episode_length",
        "mean_forward_vel",
        "std_forward_vel",
        "mean_distance_traveled",
        "mean_success_rate",
        "training_duration_seconds",
        "selected_model_mean_reward",
        "selected_model_mean_episode_length",
        "selected_model_mean_forward_vel",
        "selected_model_success_rate",
    ]
    summary_rows = df[df["bundle_status"].isin(["canonical-valid", "canonical-partial"])]
    assert summary_rows[summary_metrics].notna().all().all()
    records = {record["run_path"]: record for record in namespace["BUNDLE_AUDITS"].values()}
    assert {run_path: record["status"] for run_path, record in records.items()} == {
        valid: "canonical-valid",
        partial: "canonical-partial",
        conflict: "canonical-conflict",
        failed: "failed",
        interrupted: "canonical-conflict",  # no artifact manifest yet; no row
        legacy: "legacy-unverified",
    }
    assert [record["run_path"] for record in namespace["QUARANTINED_RUNS"]] == [interrupted, conflict]
    assert records[interrupted]["errors"] == ["canonical bundle is missing artifact_manifest.json"]
    assert len(displayed) == 3, "the audit cell shows the audits, the quarantined runs and the run identities"
    assert set(displayed[-1]["species"]) == {"Tyrannosaurus rex", "Velociraptor mongoliensis"}

    # Section 7's example names a run as <algorithm>/<run_id>; its stage directory is found by reference.
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "def show_full_config("), "show_full_config", "exec"), namespace)
    namespace["show_full_config"](model.species, model.embodiment, valid, 1)
    assert json.loads(capsys.readouterr().out.split("---\n", 1)[1])["name"] == "Stage 1"
    namespace["show_full_config"]("tyrannosaurus_rex", "anatomical", partial, 1)
    assert json.loads(capsys.readouterr().out.split("---\n", 1)[1])["name"] == "Stage 1"


def test_a_pass_under_the_earlier_stride_count_is_listed_with_its_warning_on_screen(
    tmp_path, capsys, stable_provenance
):
    """The scan accepts it, and the summary tables and the training notebook's last step show the whole warning."""
    pd = pytest.importorskip("pandas")
    logs = tmp_path / "logs"
    model = ModelId("velociraptor_mongoliensis", "anatomical")
    run = model.path(logs) / "ppo" / "20261121_175147"
    _initialize_run(run, model)
    _publish(_namespace(run, model, "locomote", _judged_run(run, model, (1, 2))))
    panel = stage_file(run / "stages" / stage_dirname(model, 2), COMMAND_TRACKING_PANEL_CSV)
    text = panel.read_text(encoding="utf-8")
    assert GAIT_MEASUREMENT in text
    panel.write_text(text.replace(GAIT_MEASUREMENT, EARLIER_GAIT_MEASUREMENT), encoding="utf-8")
    write_artifact_manifest(run, status="complete")

    scan = scan_logs(logs)
    assert scan.quarantined == [] and [row["certified"] for row in scan.rows] == [True, True]
    (audit,) = scan.audits.values()
    (warning,) = [text for text in audit["warnings"] if "earlier stride count" in text]
    audit["warnings"] = ["stage 2 trained 102,400 timesteps, short of its curriculum budget of 10,000,000", warning]

    shown: list[str] = []
    namespace = {
        "pd": pd,
        "df": pd.DataFrame(scan.rows),
        "BUNDLE_AUDITS": scan.audits,
        "QUARANTINED_RUNS": [audit],
        "_display_labels": lambda frame: frame,
        "display": lambda frame: shown.append(frame._repr_html_()),  # rendered when shown, as a notebook does
    }
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, READER_CELL_MARKERS[-1]), "audit", "exec"), namespace)
    assert len(shown) == 3 and all(warning in html for html in shown)

    manifest = load_stage_manifest(model)
    capsys.readouterr()
    Curriculum.verify_bundle(
        types.SimpleNamespace(
            config=types.SimpleNamespace(algorithm="ppo", behavior="locomote"),
            chain=manifest.chain_for("locomote"),
            node_handoff={},
            run_dir=run,
            target_node=manifest.resolve_behavior("locomote"),
            write_run_report_quietly=lambda: None,
        )
    )
    out = capsys.readouterr().out
    assert f"Warning: {warning}" in out and "Result bundle verified: canonical-valid" in out


def test_scan_quarantines_copied_screens_under_a_different_model_algorithm_or_kind(tmp_path, stable_provenance):
    pytest.importorskip("pandas")
    logs = tmp_path / "logs"
    model = ModelId("velociraptor_mongoliensis", "anatomical")
    other = ModelId("tyrannosaurus_rex", "anatomical")
    source = model.path(logs) / "ppo_screen" / "20261216_165502"
    _complete_bundle(
        source, algorithm="PPO", backend="stable-baselines3", dirname=lambda ref: stage_dirname(model, ref)
    )
    copies = {
        other.path(logs) / "ppo_screen" / source.name: f"model {model} under {other}",
        model.path(logs) / "sac_screen" / source.name: "algorithm 'PPO'",
        model.path(logs) / "ppo" / source.name: "run_kind 'screen'",
    }
    for target in copies:
        shutil.copytree(source, target)

    scan = scan_logs(logs)
    assert len(scan.rows) == 2
    assert {(row["species"], row["run_kind"]) for row in scan.rows} == {(model.species, "screen")}
    assert all(row["recorded_certified"] and row["panel_passed"] for row in scan.rows)
    assert not any(
        row["certified"] or row["certification_eligible"] or row["bundle_certified_deliverables"] for row in scan.rows
    )
    assert {Path(item["absolute_path"]) for item in scan.quarantined} == set(copies)
    for target, reason in copies.items():
        audit = scan.audits[str(target)]
        assert audit["status"] == "canonical-conflict"
        assert any(reason in error for error in audit["errors"])


def test_drive_scan_refuses_to_export_a_partial_listing_when_a_run_tree_is_unreadable(tmp_path, monkeypatch):
    tree = ModelId("velociraptor_mongoliensis", "anatomical").path(tmp_path) / "ppo"
    _legacy_run(tree / "20261001_000000")
    iterdir = Path.iterdir

    def listed(path):
        if path == tree:
            raise PermissionError("unreadable tree")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", listed)
    with pytest.raises(PermissionError, match="unreadable tree"):
        scan_logs(tmp_path)


def test_malformed_records_are_quarantined_without_interrupting_the_scan(tmp_path, stable_provenance):
    pytest.importorskip("pandas")
    logs = tmp_path / "logs"
    tree = ModelId("velociraptor_mongoliensis", "anatomical").path(logs) / "ppo"
    broken, failed, valid = (tree / f"20261201_0{hour}0000" for hour in range(3))
    _legacy_run(broken)
    (broken / "summary.json").write_text("[]", encoding="utf-8")
    _failed_bundle(failed)
    (failed / "collected_results.csv").write_text("reward\n0\n", encoding="utf-8")
    write_artifact_manifest(failed, status="failed")
    _failed_bundle(valid)

    scan = scan_logs(logs)
    assert [row["run_path"] for row in scan.rows] == [f"ppo/{valid.name}"] * 2
    assert [record["status"] for record in scan.quarantined] == ["legacy-conflict", "canonical-conflict"]
    assert "summary.json must contain an object" in scan.audits[str(broken)]["errors"]
    assert "stage" in str(scan.audits[str(failed)]["errors"])


@pytest.mark.parametrize("with_csv", [False, True])
def test_unversioned_runs_are_audited_without_reconstructing_stage_verdicts(tmp_path, monkeypatch, with_csv):
    from .result_bundle_helpers import _snapshot_files

    logs = tmp_path / "logs"
    model_dir = ModelId("velociraptor_mongoliensis", "anatomical").path(logs)
    legacy = model_dir / "ppo_20260101_000000"
    _legacy_run(legacy)
    (legacy / "stage1" / "stage_summary.txt").write_text(
        "Avg fwd vel: 0.432 +/- 0.111 m/s\nDuration: 1h 2m 3s\nSuccess rate: 85%\n",
        encoding="utf-8",
    )
    sweep = model_dir / "sweeps" / "stage1_sac_20260315_101500"
    sweep.mkdir(parents=True)
    (sweep / "post_sweep_analysis.csv").write_text(
        "trial_id,stage,stage_passed,sac_gamma,best_mean_reward\nt1,recover,false,0.99,20.123\n",
        encoding="utf-8",
    )
    if with_csv:
        (legacy / "collected_results.csv").write_text(
            "stage,stage_passed,best_mean_reward,mean_forward_vel\n1,true,19.5,0.234\n", encoding="utf-8"
        )

    def unexpected(*args, **kwargs):
        pytest.fail("a loose CSV or NPZ cannot establish a verdict")

    monkeypatch.setattr(np, "load", unexpected)
    monkeypatch.setattr("notebook_support.drive_summary._csv_rows", unexpected)
    before = _snapshot_files(logs)
    scan = scan_logs(logs)
    assert set(scan.audits) == {str(legacy)}
    assert scan.audits[str(legacy)]["status"] == "legacy-unverified"
    assert scan.rows == [] and scan.quarantined == []
    assert _snapshot_files(logs) == before


#: A T. rex run trained before decision D-D82 renamed its stage ids: its folders, and why each does not resolve.
PRE_RENAME_FOLDERS = {
    "01_stance": "folder '01_stance' predates the rename of its stage id, so it does not resolve: 'stance' was "
    "renamed to 'hold' (decision D-D82); results saved under a retired stage id are not migrated",
    "02_recovery": "folder '02_recovery' predates the rename of its stage id, so it does not resolve: 'recovery' was "
    "renamed to 'recover' (decision D-D82); results saved under a retired stage id are not migrated",
    "03_locomotion": "folder '03_locomotion' predates the rename of its stage id, so it does not resolve: 'locomotion' "
    "was renamed to 'locomote' (decision D-D82); results saved under a retired stage id are not migrated",
}


@pytest.mark.parametrize("collected_results", [False, True], ids=["folders-only", "with-collected-results"])
def test_a_pre_rename_run_is_discovered_and_its_retired_folders_are_named_once(
    tmp_path, monkeypatch, capsys, collected_results
):
    """Decision D-D82 (5), (6): a run holding ``01_stance/``, ``02_recovery/`` and ``03_locomotion/`` is found (by
    those folders when they hold a stage config, else by its ``collected_results.csv``), each folder is explained once
    in ``RETIRED_STAGE_DIRS`` and in the cell's output, and none is read; ``show_full_config`` refuses a retired stage
    id and, for a current one, names the folder that predates it."""
    pytest.importorskip("pandas")  # before cell 5, which pip-installs pandas when the import fails

    def _no_install(command, **kwargs):
        raise AssertionError(f"a reader cell ran {command}")

    monkeypatch.setattr(subprocess, "check_call", _no_install)
    logs = tmp_path / "logs"
    run_path = "ppo/20261101_000000"
    run = ModelId("tyrannosaurus_rex", "anatomical").path(logs) / run_path
    for name in PRE_RENAME_FOLDERS:
        (run / name / "models").mkdir(parents=True)
        if not collected_results:
            (run / name / "stage_config.json").write_text(json.dumps({"name": name, "algorithm": "PPO"}), "utf-8")
    if collected_results:
        (run / "collected_results.csv").write_text(
            "stage,stage_name,stage_passed,best_mean_reward\n1,Stance,True,1.0\nrecovery,Recovery,False,2.0\n"
            "2,Locomotion,False,3.0\n",
            encoding="utf-8",
        )

    sources = code_cell_sources(DRIVE_SUMMARY_PATH)
    namespace = {"LOGS_DIR": logs, "Path": Path, "display": lambda value: None}
    for index in (cell_index(sources, marker) for marker in READER_CELL_MARKERS):
        exec(compile(sources[index], f"google_drive_summary code cell {index}", "exec"), namespace)

    out = capsys.readouterr().out
    assert {record["run_path"]: record["status"] for record in namespace["BUNDLE_AUDITS"].values()} == {
        run_path: "legacy-unverified"
    }
    assert namespace["RETIRED_STAGE_DIRS"] == [(run, message) for message in PRE_RENAME_FOLDERS.values()]
    assert out.count("Folders named with a retired stage id (decision D-D82; not read):\n") == 1
    for message in PRE_RENAME_FOLDERS.values():
        assert out.count(message) == 1
        assert f"  tyrannosaurus_rex/anatomical/{run_path}: {message}\n" in out
    assert "Found 0 stage results." in out and namespace["df"].empty

    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "def show_full_config("), "show_full_config", "exec"), namespace)
    namespace["show_full_config"]("tyrannosaurus_rex", "anatomical", run_path, "recovery")
    assert capsys.readouterr().out == (
        f"run {str(run)!r} has no stage 'recovery': 'recovery' was renamed to 'recover' (decision D-D82); "
        "use 'recover'\n"
    )
    for stage, folder in ((1, "01_stance"), ("recover", "02_recovery"), (2, "03_locomotion")):
        namespace["show_full_config"]("tyrannosaurus_rex", "anatomical", run_path, stage)
        assert capsys.readouterr().out == PRE_RENAME_FOLDERS[folder] + "\n", stage


def test_display_and_export_cells_align_historical_stance_names_without_rewriting_ids(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")
    from environments.shared import reporting
    from environments.shared.species_names import model_ids, species_display_name, species_ids

    monkeypatch.setattr(reporting, "OFFLINE_JUDGEMENTS_PATH", tmp_path / "no_ledger.csv")

    labels = {species: species_display_name(species) for species in species_ids()}

    rows = [
        {
            **model_id.record(),
            "source": "training",
            "run_kind": "certify",
            "run_dir": f"ppo/training_{index}",
            "algorithm": "PPO",
            "library_version": "test",
            "run_date": "2026-10-08",
            "stage": 1,
            "stage_name": name,
            "stage_passed": index != 0,
            "best_mean_reward": float(index),
        }
        for model_id in model_ids()
        for index, name in enumerate(("balance", "hold", "stance", None))
    ]
    frame = pd.DataFrame(rows)
    before = frame.copy(deep=True)
    displayed = []
    namespace = {"df": frame, "LOGS_DIR": tmp_path, "display": displayed.append}
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "import pandas as pd"), "summary_imports", "exec"), namespace)
    for marker in ("Training runs pivot", "styled =", "Settings vs Outcome", "Combined CSV across all models"):
        exec(compile(code_cell(DRIVE_SUMMARY_PATH, marker), marker, "exec"), namespace)
    # Balance and unnamed stages share a Hold column with current records.
    # A retired stage ID stays distinct (decision D-D82).
    pivot = displayed[0]
    assert set(pivot["species"]) == set(labels.values())
    assert [column for column in pivot if column.startswith("stage1")] == ["stage1 (Hold)", "stage1 (Stance)"]
    assert not any("balance" in column for column in pivot)
    details = displayed[1].data
    assert set(details["stage_name"]) == {"Hold", "Stance"}
    assert list(details["stage_name"]) == ["Hold", "Hold", "Stance", "Hold"] * len(model_ids())
    assert set(details["species"]) == set(labels.values())
    output = capsys.readouterr().out
    assert all(label in output for label in labels.values())
    pd.testing.assert_frame_equal(frame, before)
    exported = pd.read_csv(tmp_path / "runs_summary.csv")
    assert set(exported["species"]) == set(labels)
    assert set(zip(exported["species"], exported["embodiment"])) == {(m.species, m.embodiment) for m in model_ids()}
    assert set(exported["stage_name"].dropna()) == {"balance", "hold", "stance"}
    # One file per model, in its own directory (decision D-D33).
    for model_id in model_ids():
        assert (model_id.path(tmp_path) / "runs_summary.csv").is_file()
        assert not (model_id.path(tmp_path) / "sweeps").exists()


#: A synthetic offline judgement of a T. rex run: a six-heading certificate's PASS.
_CERTIFICATE = {
    "judged_on": "2026-10-17",
    "species": "tyrannosaurus_rex",
    "embodiment": "anatomical",
    "algorithm": "PPO",
    "run_id": "",
    "run_path": "ppo/20260101_000000",
    "stage": "1",
    "checkpoint_step": "6291456",
    "checkpoint_sha256": "sha256:" + "ab" * 32,
    "gate_kind": "stance_quality_heading/v1",
    "verdict": "PASS",
    "passing_count": "40",
    "panel_size": "40",
    "lower_bound": "0.9278",
    "lower_bound_bar": "0.8",
    "binding_bar": "",
    "panel_seeds": "3042-3081",
    "judging_commit": "2e734e29",
    "judged_by": "environments/shared/scripts/stance_gate_report.py",
    "evidence": "docs/investigations/example/certificate.json",
    "note": "synthetic",
    "source": "offline",
}
#: The certificate, and a pilot's outcome on the same run's next stage.
OFFLINE_ROWS = (_CERTIFICATE, {**_CERTIFICATE, "stage": "2", "gate_kind": "walking_pilot/v1", "verdict": "MIXED"})


def _write_ledger(path: Path) -> Path:
    from environments.shared.reporting import OFFLINE_JUDGEMENT_COLUMNS

    lines = [",".join(OFFLINE_JUDGEMENT_COLUMNS)]
    lines += [",".join(row[column] for column in OFFLINE_JUDGEMENT_COLUMNS) for row in OFFLINE_ROWS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _training_rows():
    """Two training stages of the T. rex run and one of the anatomical Compsognathus."""
    common = {"algorithm": "PPO", "library_version": "test", "run_date": "2026-10-08", "stage_name": "stance"}
    return [
        {
            **ModelId("tyrannosaurus_rex", "anatomical").record(),
            **common,
            "source": "training",
            "run_kind": "certify",
            "run_dir": "ppo/20260101_000000",
            "run_path": "ppo/20260101_000000",
            "stage": stage,
            "stage_passed": passed,
            "best_mean_reward": reward,
        }
        for stage, passed, reward in ((1, True, 812.5), ("recovery", None, float("nan")))
    ] + [
        {
            **ModelId("compsognathus_longipes", "anatomical").record(),
            **common,
            "source": "training",
            "run_kind": "certify",
            "run_dir": "ppo/20260315_101500",
            "stage": 1,
            "stage_passed": False,
            "best_mean_reward": 7.0,
        }
    ]


@pytest.mark.parametrize(
    "runs,ledger,logs,expected",
    [
        (True, True, True, {"training": 3, "offline": 2}),
        (False, True, True, {"offline": 2}),
        (True, False, True, {"training": 3}),
        (True, True, False, None),
        (False, False, True, None),
    ],
    ids=["runs-and-ledger", "ledger-only", "runs-only", "no-logs-directory", "nothing"],
)
def test_the_export_cell_saves_the_table_with_the_offline_judgements(
    tmp_path, monkeypatch, capsys, runs, ledger, logs, expected
):
    """Section 9 adds the repository's offline judgements to the table and replaces runs_summary.csv on Drive."""
    pd = pytest.importorskip("pandas")
    from environments.shared import reporting

    ledger_path = tmp_path / "repo" / "offline_judgements.csv"
    ledger_path.parent.mkdir()
    if ledger:
        _write_ledger(ledger_path)
    monkeypatch.setattr(reporting, "OFFLINE_JUDGEMENTS_PATH", ledger_path)
    logs_dir = tmp_path / "drive" / "logs"
    if logs:
        logs_dir.mkdir(parents=True)
    displayed = []
    namespace = {
        "df": pd.DataFrame(_training_rows() if runs else []),
        "LOGS_DIR": logs_dir,
        "display": displayed.append,
    }
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "import pandas as pd"), "summary_imports", "exec"), namespace)
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "write_runs_summary("), "summary_export", "exec"), namespace)
    out = capsys.readouterr().out

    combined = logs_dir / "runs_summary.csv"
    if not ledger:
        assert f"No offline-judgement ledger at {ledger_path}; no offline rows added." in out
    else:
        assert f"Offline judgements: 2 row(s) from {ledger_path}" in out
        assert list(displayed[0]["verdict"]) == ["PASS", "MIXED"]
        assert set(displayed[0]["species"]) == {"Tyrannosaurus rex"}  # display labels; the file keeps the IDs
    if expected is None:
        assert ("Logs directory not found" in out) == (not logs) and ("No data to export." in out) == logs
        assert not combined.exists() and logs_dir.exists() == logs
        return
    counts = ", ".join(f"{count} {source}" for source, count in expected.items())
    assert f"Combined summary ({sum(expected.values())} rows: {counts}) written to: {combined}" in out
    table = pd.read_csv(combined, dtype=str, keep_default_na=False)  # the cells as written
    assert dict(table["source"].value_counts()) == expected
    assert sorted(entry.name for entry in logs_dir.rglob("*") if entry.is_file() and entry.name.startswith(".")) == []
    tyrannosaurus = pd.read_csv(ModelId("tyrannosaurus_rex", "anatomical").path(logs_dir) / "runs_summary.csv")
    assert list(tyrannosaurus["source"]) == [s for s in ("training", "training", "offline", "offline") if s in expected]
    if runs:
        second_model = ModelId("compsognathus_longipes", "anatomical").path(logs_dir)
        second = pd.read_csv(second_model / "runs_summary.csv")
        assert list(second["run_dir"]) == ["ppo/20260315_101500"] and "judged_on" not in second
        assert "trial_id" not in table
    if ledger:
        offline = table[table["source"] == "offline"]
        assert list(offline["verdict"]) == ["PASS", "MIXED"] and list(offline["stage"]) == ["1", "2"]
        assert list(offline["stage_passed"]) == ["", ""] and list(offline["best_mean_reward"]) == ["", ""]
        assert list(offline["panel_passed"]) == ["True", ""]
        assert list(offline["certification_eligible"]) == ["False", "False"]
        assert list(offline["certified"]) == ["False", "False"]
        assert list(offline["run_dir"]) == ["ppo/20260101_000000"] * 2
        assert list(offline["checkpoint_step"]) == ["6291456"] * 2 and list(offline["binding_bar"]) == ["", ""]
    else:
        assert "judged_on" not in table and "verdict" not in table


def test_discovery_and_normalization_cells_are_idempotent_and_skip_non_run_trees(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.setattr(
        subprocess, "check_call", lambda command, **kwargs: (_ for _ in ()).throw(AssertionError(command))
    )

    logs = tmp_path / "logs"
    model_dir = ModelId("velociraptor_mongoliensis", "anatomical").path(logs)
    # A run stopped right after initialize_result_bundle (provenance.json only, no stage dir yet).
    prov_only = model_dir / "ppo" / "20261201_000000"
    initialize_result_bundle(
        prov_only,
        model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
        algorithm="PPO",
        backend="stable-baselines3",
        seed=42,
        evaluation_seeds=[101, 102],
        parallel_envs=4,
        hardware="test-cpu",
        plant_identity=_plant_identity(ModelId("velociraptor_mongoliensis", "anatomical")),
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-prov-only",
    )
    # Also skip reports when their run is damaged enough to have lost its own markers.
    _legacy_run(model_dir / "reports" / "ppo" / "mirrored")
    for name in ("reports", "stages", "publication"):
        _legacy_run(model_dir / "ppo" / "damaged" / name / "copy")
    _legacy_run(prov_only / "reports" / "copy")
    _legacy_run(model_dir / ".hidden" / "ppo_20260101_000000")
    _legacy_run(model_dir / "zero_action_baselines" / "ppo_20260101_000000")
    _legacy_sweep(model_dir / "sweeps" / "stage1_ppo_20260315_101500")

    sources = code_cell_sources(DRIVE_SUMMARY_PATH)
    indexes = [cell_index(sources, marker) for marker in READER_CELL_MARKERS]
    namespace = {"LOGS_DIR": logs, "Path": Path, "display": lambda value: None}
    for index in indexes:
        exec(compile(sources[index], f"drive_summary_{index}", "exec"), namespace)

    assert set(namespace["BUNDLE_AUDITS"]) == {str(prov_only)}
    assert len(namespace["QUARANTINED_RUNS"]) == 1

    # A bad stage link in a structured run must not prevent the other runs from being listed.
    redirected = model_dir / "ppo" / "20261201_123456"
    _initialize_run(redirected, ModelId(model_dir.parent.name, model_dir.name))
    stage = redirected / "stages" / "01_hold"
    stage.mkdir(parents=True)
    (stage / "config").symlink_to(prov_only, target_is_directory=True)
    for index in indexes[-2:]:
        exec(compile(sources[index], f"drive_summary_redirected_{index}", "exec"), namespace)
    assert str(redirected) in namespace["BUNDLE_AUDITS"]
    assert len(namespace["QUARANTINED_RUNS"]) == 2
    redirected.rename(tmp_path / "moved")

    # Re-running the discovery and normalization cells must not accumulate stale audits.
    for index in indexes[-2:]:
        exec(compile(sources[index], f"drive_summary_rerun_{index}", "exec"), namespace)
    assert len(namespace["BUNDLE_AUDITS"]) == 1
    assert len(namespace["QUARANTINED_RUNS"]) == 1
    assert namespace["df"].empty

    # Each directory name remains legal as a run ID. A lone verdict counts as a marker.
    named_runs = [model_dir / "ppo" / name for name in ("publication", "reports", "stages")]
    for run in named_runs:
        (run / "01_hold").mkdir(parents=True)
        (run / "01_hold" / "gate_verdict.json").touch()
    assert set(scan_logs(logs).audits) == {str(run) for run in (prov_only, *named_runs)}


def test_pivot_cell_formats_semantic_stage_ids_without_stage_prefix(tmp_path):
    pd = pytest.importorskip("pandas")
    rows = [
        {
            **ModelId("tyrannosaurus_rex", "anatomical").record(),
            "source": "training",
            "run_kind": "certify",
            "run_dir": "ppo/20261201_000000",
            "algorithm": "PPO",
            "library_version": "0.4.0",
            "run_date": "2026-12-01",
            "stage": stage,
            "stage_name": name,
            "stage_passed": stage == 1,
            "gate_kind": "none/v1" if stage == "recover" else "hold_quality_heading/v1",
            "best_mean_reward": reward,
            "selected_model_mean_reward": 0.0 if stage == 1 else None,
            "selected_model_course_completions": 1 if stage == 1 else 0,
            "selected_model_course_eligible_starts": 2 if stage == 1 else 0,
        }
        for stage, name, reward in ((1, "hold", 100.0), ("recover", "recover", 50.0))
    ]
    displayed = []
    namespace = {"df": pd.DataFrame(rows), "LOGS_DIR": tmp_path, "display": displayed.append}
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "import pandas as pd"), "summary_imports", "exec"), namespace)
    exec(compile(code_cell(DRIVE_SUMMARY_PATH, "Training runs pivot"), "pivot", "exec"), namespace)
    columns = set(displayed[0].columns)
    assert {
        "stage1 (Hold)",
        "s1_selected_model_mean_reward",
        "recover (Recover)",
        "recover_selected_model_mean_reward",
    } <= columns
    assert "stagerecover (Recover)" not in columns and "s1_reward" not in columns
    row = displayed[0].iloc[0]
    assert row["recover (Recover)"] == "Pilot"
    assert row["s1_selected_model_mean_reward"] == 0.0
    assert pd.isna(row["recover_selected_model_mean_reward"])
    assert row["s1_selected_model_course"] == "Course completion 1/2 eligible starts (50.0%)"
    assert row["recover_selected_model_course"] == "Course completion unavailable (0 eligible starts)"


def test_selected_course_and_certification_match_the_drive_pivot_and_run_page(tmp_path, stable_provenance):
    pd = pytest.importorskip("pandas")
    from environments.shared.reporting.run_index import build_run_index, render_run_report

    model = ModelId("allosaurus_fragilis", "anatomical")
    run = model.path(tmp_path) / "ppo" / "20261217_120000"
    _complete_bundle(
        run, algorithm="PPO", backend="stable-baselines3", model_id=model, dirname=lambda ref: stage_dirname(model, ref)
    )
    scan = scan_logs(tmp_path)
    assert not scan.quarantined
    index = build_run_index(run)
    page = render_run_report(run, index=index)
    by_stage = {int(row["key"]): row for row in index["deliverables"]}
    for row in scan.rows:
        record = by_stage[row["stage"]]
        for column in (
            "source",
            "run_kind",
            "certification_status",
            "panel_passed",
            "certification_eligible",
            "certified",
            "provisional",
            "replicated",
            "certification_seeds",
            "replication_count",
            "selected_model_mean_reward",
            "selected_model_hash",
            "selected_normalization_hash",
            "selected_model_course_completions",
            "selected_model_course_eligible_starts",
        ):
            assert record[column] == row[column], column
        assert row["certified"] and not row["replicated"] and row["panel_passed"]
    displayed = []
    namespace = {"df": pd.DataFrame(scan.rows), "LOGS_DIR": tmp_path, "display": displayed.append}
    namespace["df"]["ppo_gamma"] = [0.99, 0.99]
    namespace["df"]["env_reward_scale"] = [1, 2]
    for marker in ("import pandas as pd", "Training runs pivot", "styled =", "Settings vs Outcome"):
        exec(compile(code_cell(DRIVE_SUMMARY_PATH, marker), marker, "exec"), namespace)
    pivot = displayed[0].iloc[0]
    assert pivot["s2_selected_model_mean_reward"] == 3.0
    assert pivot["s2_selected_model_course"] == "Course completion 0/2 eligible starts (0.0%)"
    assert pivot["s1_selected_model_course"] == "Course completion unavailable (0 eligible starts)"
    assert f"| 3.0 | {pivot['s2_selected_model_course']} |" in page
    details = displayed[1].data
    assert list(details["final_model_mean_reward"]) == [51.0, 52.0]
    assert list(details["selected_model_mean_reward"]) == [2.0, 3.0]
    assert "best_mean_reward" not in details
    settings = displayed[2]
    for key in (
        "certification_status",
        "panel_passed",
        "replication_count",
        "certification_seeds",
        "selected_model_mean_reward",
        "env_reward_scale",
    ):
        assert settings[key].equals(details[key])
    for key in ("ppo_gamma", "selected_model_course_completions", "final_model_mean_reward"):
        assert key in details and key not in settings
