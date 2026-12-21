"""The read-side run reports and the per-model run index (the maintainer's decision of 2026-11-26).

``reporting/run_index.py`` reads a run and ``scripts/run_report.py`` writes its report folder and the model's index
at the paths selected by the run's provenance.  These tests pin, over runs the generation and bundle test helpers
build in every layout generation and for several models (the Compsognathus robot, a quadruped and the bipeds):

* the classification of every file a run holds, with no ``unclassified`` row, from the files a real 64-step
  notebook stage wrote (2026-11-27) and from what ``generate_stage_artifacts`` and ``save_result_bundle`` write;
* each run state, including the ``stage<N>/`` and flat layouts;
* sizes and digests copied from ``artifact_manifest.json``, with every file hasher patched to fail;
* a report of a run with a reused ancestor linking the trunk run's report, and the index's grouping and order;
* the script's refusals, its whole-folder replacement (the old folder kept when a build fails), and that it writes
  nothing inside a legacy run;
* that the declared-but-absent probe rule is the one ``stage_artifacts._run_stance_probes`` rolls by;
* the notebook wiring: the SB3 helper never raises, ``save_run_bundle`` and the verify cell write the report, the
  storage cell prints the index's first lines, and the Drive summary notebook never walks ``reports/`` and rebuilds
  every model's reports, best-effort.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from environments.shared import result_bundle
from environments.shared.model_id import ModelId
from environments.shared.reporting import run_index, save_result_bundle, stage_artifacts
from environments.shared.result_bundle import inventory, write_gate_verdict
from environments.shared.scripts import run_report
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname

from .notebook_cells import REPO_ROOT, code_cell, exec_top_level_def
from .result_bundle_helpers import (
    _complete_bundle,
    _initialize_flat_bundle,
    _legacy_stage_dirname,
    _plant_identity,
    _reused_trunk_bundle_inputs,
    _stage_config,
)
from .sb3_sources import step_source

pytestmark = pytest.mark.usefixtures("stable_provenance")

#: The reader of the committed generated plant manifest, before this module's autouse fixture replaces it.
COMMITTED_PLANT = run_index._committed_plant

SB3_NOTEBOOK = REPO_ROOT / "notebooks" / "sb3_training.ipynb"
DRIVE_SUMMARY = REPO_ROOT / "notebooks" / "google_drive_summary.ipynb"
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
#: A biped, the robot and the two quadrupeds.
SEVERAL_MODELS = (TYRANNOSAURUS_REX, COMPSOGNATHUS_LONGIPES_ROBOT, BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS)

#: Every file a real 64-step notebook hold stage held after ``train_stage`` and ``generate_stage_artifacts``
#: (graphs and replays on) on 2026-11-27, for the Compsognathus robot (hold_quality/v1 and its heading probe),
#: the T. rex (the six-heading certificate, its filtered and impulse probes) and the Brachiosaurus
#: (reward_and_length/v1); the twenty training-history pages and the replays are added per model below.
REAL_STAGE_FILES = (
    "diagnostics.npz",
    "eval_episodes.csv",
    "evaluation_final.csv",
    "evaluation_selected.csv",
    "evaluations.npz",
    "figures/behavioral_metrics.png",
    "figures/foot_contacts.png",
    "figures/gate_progress.png",
    "figures/locomotion_health.png",
    "figures/stance_diagnostics.png",
    "figures/training_curves.png",
    "figures/training_history/training_history.html",
    "figures/training_history/training_history.json",
    "gate_progress.npz",
    "gate_verdict.json",
    "handoff_in_training.json",
    "models/best_model.zip",
    "models/best_model_vecnorm.pkl",
    "models/robust_best_model.zip",
    "models/robust_best_model_vecnorm.pkl",
    "models/stage1_64_steps.zip",
    "models/stage1_final.zip",
    "models/stage1_final_vecnorm.pkl",
    "models/stage1_vecnormalize_64_steps.pkl",
    "plant_identity.json",
    "policy_probe.npz",
    "progress.json",
    "stage_config.json",
    "stage_summary.txt",
    "hold_gate_probe_filtered.json",
    "hold_gate_probe_filtered.txt",
    "hold_gate_probe_impulse.json",
    "hold_gate_probe_impulse.txt",
    "hold_gate_report.json",
    "hold_gate_report.txt",
    "hold_heading_panel_selected.csv",
    "hold_heading_probe.json",
    "hold_heading_probe.txt",
    "hold_heading_report.json",
    "hold_heading_report.txt",
    "hold_panel_selected.csv",
    "task_fingerprint.json",
    "tensorboard/PPO_1/events.out.tfevents.1795744964.vm.1270.0",
    "train_episodes.csv",
)
#: The files no 2026-11-27 smoke stage wrote but a writer does (module comments of inventory.ARTIFACT_ROLES).
OTHER_STAGE_FILES = (
    "metrics.json",
    "diagnostics.prior_20261121T175147Z.npz",
    "hop_watch.json",
    "gate_resolution.json",
    "recovery_policy_panel_policy.csv",
    "widen_report.json",
    "hold_gate_probe_constant.txt",
    "hold_gate_probe_constant.json",
    "hold_gate_probe_release.txt",
    "hold_gate_probe_release.json",
    "models/stage1_100000_steps.zip",
    "models/stage1_vecnormalize_100000_steps.pkl",
    # The retired in-run K3 panel's files, which the three stance6_r10LTSB screen runs keep.
    "k3_panel.csv",
    "k3_panel.json",
    "k3_panel.prior_20261025T154400Z.csv",
    "k3_panel.prior_20261025T154400Z.json",
)
#: A stage directory's root before stage_layout (2026-08): figures, replays and stance CSVs beside the evidence.
LEGACY_FLAT_STAGE_FILES = (
    "training_curves.png",
    "velociraptor_mongoliensis_anatomical_ppo_stage1_best.mp4",
    "velociraptor_mongoliensis_anatomical_ppo_stage1_best_stance.csv",
    "stage_result.json",
)
RUN_FILES = (
    "provenance.json",
    "trunk_run.json",
    "plant_identity.json",
    "collected_results.csv",
    "summary.json",
    "artifact_manifest.json",
    "training_summary.txt",
    "zero_action_baseline.json",
    "ancestors/hold/ancestor.json",
    "ancestors/hold/gate_verdict.json",
    "ancestors/hold/stage_config.json",
    "ancestors/hold/task_fingerprint.json",
    "ancestors/hold/plant_identity.json",
)


def _committed_entry(identity: "dict[str, Any]") -> dict[str, Any]:
    """*identity* (a recorded plant identity) as the generated plant manifest's entry of the plant it names."""
    return {
        "model_path": identity["model_path"],
        "source": {"closure_sha256": identity["source_closure_sha256"]},
        "visual": {"revision": identity["visual_revision"], "sha256": identity["visual_sha256"]},
        "physics": {
            "revision": identity["physics_revision"],
            "sha256": identity["physics_sha256"],
            **{key: identity[key] for key in ("nq", "nv", "nu")},
        },
        "policy_interface": {
            "revision": identity["policy_interface_revision"],
            "sha256": identity["policy_interface_sha256"],
            "observation_dim": identity["observation_dim"],
            "action_dim": identity["action_dim"],
        },
    }


@pytest.fixture(autouse=True)
def _the_fixture_plant_is_current(monkeypatch):
    """The runs these tests build record the shared fake plant (``result_bundle_helpers._plant_identity``): it is the
    current plant of each model here, so a run reads as stranded only where a test makes it so."""
    monkeypatch.setattr(
        run_index,
        "_committed_plant",
        lambda model_id: None if model_id is None else _committed_entry(_plant_identity(model_id)),
    )


def _replays(model_id: ModelId, label: str = "stage1") -> list[str]:
    prefix = f"replays/{model_id.species}_{model_id.embodiment}_ppo_{label}"
    return [
        f"{prefix}_{role}{view}" for role in ("selected", "final") for view in (".mp4", "_side.mp4", "_front.mp4")
    ] + [f"{prefix}_{role}_stance.csv" for role in ("selected", "final")]


def _history_pages() -> list[str]:
    pytest.importorskip("matplotlib")
    from environments.shared.reporting import training_history

    return [f"figures/training_history/{name}.png" for name in training_history.page_names()]


def _files(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _provenance(run_dir: Path, model_id: ModelId, *, captured_at: str | None = None, run_reports: bool = False) -> None:
    """Most historical fixtures exercise the original unmarked layout."""
    _initialize_flat_bundle(
        run_dir,
        model_id=model_id,
        algorithm="PPO",
        backend="stable-baselines3",
        seed=42,
        evaluation_seeds=[101, 102],
        parallel_envs=4,
        hardware="test-cpu",
        plant_identity=_plant_identity(model_id),
        run_id=f"{model_id.species}-{model_id.embodiment}-{run_dir.name}",
        captured_at=captured_at,
    )
    if not run_reports:
        path = run_dir / "provenance.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.pop("report_layout", None):
            path.write_text(json.dumps(record), encoding="utf-8")
            (run_dir / "README.md").unlink()


def _verdict(
    stage_dir: Path,
    model_id: ModelId,
    stage: "int | str",
    *,
    passed: bool,
    curriculum: "dict[str, Any] | None" = None,
    judged_by: str = stage_artifacts.GATE_VERDICT_JUDGED_BY,
) -> Path:
    """``gate_verdict.json`` as *judged_by* (``generate_stage_artifacts``) writes it, bound to a selected pair in
    ``models/``, beside a ``stage_config.json`` recording *curriculum* (a reward-and-length gate by default)."""
    entry = load_stage_manifest(model_id).resolve(stage)
    models = stage_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "robust_best_model.zip").write_bytes(b"checkpoint")
    (models / "robust_best_model_vecnorm.pkl").write_bytes(b"statistics")
    config = _stage_config(stage, "PPO", curriculum=curriculum or {"min_avg_reward": 1.0})
    (stage_dir / "stage_config.json").write_text(json.dumps({**config, **model_id.record()}), encoding="utf-8")
    from environments.shared.curriculum.gate_schema import gate_config_view

    return write_gate_verdict(
        stage_dir,
        model_id=model_id,
        stage=entry.reference,
        stage_id=entry.id,
        gate_kind=config["curriculum_kwargs"].get("gate_kind", "reward_and_length/v1"),
        gate_schema_version=config["curriculum_kwargs"].get("gate_schema_version", 1),
        passed=passed,
        failures=[] if passed else ["min_avg_reward: evidence=0.5 threshold=1.0"],
        task_sha256="sha256:" + "7" * 64,
        judged_by=judged_by,
        checkpoint=models / "robust_best_model.zip",
        normalization=models / "robust_best_model_vecnorm.pkl",
        gate_config=gate_config_view(config["curriculum_kwargs"]),
        stage_result={"stage": entry.reference, "gate_passed": passed},
    )


def _run(logs: Path, model_id: ModelId, tree: str = "ppo", run_id: str = "20261121_175147") -> Path:
    run_dir = model_id.path(logs) / tree / run_id
    run_dir.mkdir(parents=True)
    return run_dir


# ---------------------------------------------------------------------------------------------- classification
@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_every_file_a_real_stage_and_run_hold_is_classified(model_id):
    stage = stage_dirname(model_id, 1)
    stage_files = [*REAL_STAGE_FILES, *OTHER_STAGE_FILES, *_history_pages(), *_replays(model_id)]
    paths = [*RUN_FILES, *(f"{stage}/{name}" for name in stage_files)]
    paths += [f"stage1/{name}" for name in (*REAL_STAGE_FILES, *LEGACY_FLAT_STAGE_FILES)]
    classified = {path: run_index.classify(path, model_id=model_id) for path in paths}
    assert not [path for path, (_, role) in classified.items() if role == run_index.UNCLASSIFIED]
    assert {role for _, role in classified.values()} <= set(inventory.ROLES)
    assert classified[f"{stage}/gate_verdict.json"] == ("hold", "verdict")
    assert classified[f"{stage}/hold_heading_report.txt"] == ("hold", "certificate")
    assert classified[f"{stage}/hold_heading_panel_selected.csv"] == ("hold", "evidence")
    assert classified[f"{stage}/hold_gate_probe_impulse.txt"] == ("hold", "probe")
    assert classified[f"{stage}/models/robust_best_model_vecnorm.pkl"] == ("hold", "normalization")
    assert classified[f"{stage}/models/stage1_vecnormalize_64_steps.pkl"] == ("hold", "normalization")
    assert classified[f"{stage}/models/stage1_final.zip"] == ("hold", "checkpoint")
    assert classified[f"{stage}/figures/training_history/01_outcomes.png"] == ("hold", "training_history")
    assert classified[f"{stage}/{_replays(model_id)[-1]}"] == ("hold", "replay")
    assert classified[f"{stage}/handoff_in_training.json"] == ("hold", "report_only")
    assert classified[f"{stage}/k3_panel.json"] == classified[f"{stage}/k3_panel.csv"] == ("hold", "report_only")
    assert classified["stage1/training_curves.png"] == ("hold", "figure")
    assert classified["stage1/velociraptor_mongoliensis_anatomical_ppo_stage1_best_stance.csv"] == ("hold", "replay")
    assert classified["ancestors/hold/gate_verdict.json"] == ("hold", "ancestor_record")
    assert classified["artifact_manifest.json"] == (None, "bundle")
    assert classified["zero_action_baseline.json"] == (None, "baseline")


def test_the_recovery_stage_and_open_ids_classify_by_the_models_manifest():
    assert run_index.classify("02_recover/gate_resolution.json", model_id=TYRANNOSAURUS_REX) == ("recover", "config")
    assert run_index.classify("recover/models/recover_final.zip", model_id=TYRANNOSAURUS_REX) == (
        "recover",
        "checkpoint",
    )
    assert run_index.classify("stage2/evaluations.npz", model_id=BRACHIOSAURUS_ALTITHORAX) == ("locomote", "ledger")
    assert run_index.classify("09_no_such_node/stage_config.json", model_id=TYRANNOSAURUS_REX)[1] == "unclassified"


@pytest.mark.parametrize("model_id", (TYRANNOSAURUS_REX, BRACHIOSAURUS_ALTITHORAX), ids=str)
def test_a_command_driven_walk_stage_is_classified_and_its_report_read(tmp_path, model_id):
    """The locomote stage judged by ``command_tracking/v1`` (decision D-D61) as the chain loop leaves it
    (test_publish_cell's run: its handoff choice, its command panel and report, its verdict), plus what the figure
    writer adds after the verdict: every file has its role under the writers' own names, and the page reads the
    report's text form."""
    from environments.shared.curriculum.checkpoints import HANDOFF_CHOICE_FILENAME
    from environments.shared.curriculum.command_tracking_evidence import (
        COMMAND_TRACKING_PANEL_CSV,
        COMMAND_TRACKING_REPORT_JSON,
        COMMAND_TRACKING_REPORT_TXT,
    )
    from environments.shared.reporting.command_tracking_trace import COMMAND_TRACKING_TRACE_CSV
    from environments.shared.visualization import COMMAND_GATE_PROGRESS_FIGURE, COMMAND_TRACKING_FIGURE

    from .test_publish_cell import _judged_run, _run_dir

    run_dir = _run_dir(tmp_path, model_id, run_id="20261127_120000")
    _provenance(run_dir, model_id)
    _judged_run(run_dir, model_id, (1, 2))
    walk = stage_dirname(model_id, 2)
    (run_dir / walk / COMMAND_TRACKING_TRACE_CSV).write_text("step\n0\n", encoding="utf-8")
    (run_dir / walk / "figures").mkdir(exist_ok=True)
    for name in (COMMAND_TRACKING_FIGURE, COMMAND_GATE_PROGRESS_FIGURE):
        (run_dir / walk / "figures" / name).write_bytes(b"png")
    index = run_index.build_run_index(run_dir)
    roles = {entry["path"]: (entry["stage"], entry["role"]) for entry in index["files"]}
    assert not [path for path, (_, role) in roles.items() if role == run_index.UNCLASSIFIED], roles
    expected = {
        COMMAND_TRACKING_REPORT_TXT: "certificate",
        COMMAND_TRACKING_REPORT_JSON: "certificate",
        COMMAND_TRACKING_PANEL_CSV: "evidence",
        COMMAND_TRACKING_TRACE_CSV: "trace",
        f"models/{HANDOFF_CHOICE_FILENAME}": "handoff",
        f"figures/{COMMAND_TRACKING_FIGURE}": "figure",
        f"figures/{COMMAND_GATE_PROGRESS_FIGURE}": "figure",
    }
    for name, role in expected.items():
        assert roles[f"{walk}/{name}"] == ("locomote", role), name
    page = run_index.render_run_report(run_dir)
    assert index["summary"]["stranded"] is None and "Stranded" not in page
    [line] = [line for line in page.splitlines() if line.startswith("- `locomote` certificate, ")]
    assert (
        f"[{walk}/{COMMAND_TRACKING_REPORT_TXT}](<{walk}/{COMMAND_TRACKING_REPORT_TXT}>): GATE: PASS; cruise " in line
    )
    assert "successful" in line and ", stand " in line, line
    assert "| locomote | " + walk + " | PASS | command_tracking/v1 | " in page


@pytest.mark.parametrize(
    ("model_id", "dirname"),
    (
        (TYRANNOSAURUS_REX, "04_behavior"),
        (COMPSOGNATHUS_LONGIPES_ROBOT, "04_behavior"),
        (VELOCIRAPTOR_MONGOLIENSIS, "03_behavior"),
        (DIBOTHROSUCHUS_ELAPHROS, "03_behavior"),
        (BRACHIOSAURUS_ALTITHORAX, "stage3"),
        (VELOCIRAPTOR_MONGOLIENSIS, "behavior"),
    ),
    ids=lambda value: str(value),
)
def test_a_hunt_stage_the_manifest_no_longer_declares_still_reads_as_its_stage(tmp_path, model_id, dirname):
    """Decision D-D59 removed every hunt node, but the runs that trained one keep its stage directory and its
    ``task_success/v1`` evidence: the directory still reads as the ``behavior`` stage, after the declared nodes, and
    the page says no chain walks or reuses it."""
    assert "behavior" not in [entry.id for entry in load_stage_manifest(model_id).stages]
    run_dir = _run(tmp_path / "logs", model_id)
    _provenance(run_dir, model_id)
    _verdict(run_dir / stage_dirname(model_id, 1), model_id, 1, passed=True)
    hunt = run_dir / dirname
    (hunt / "models").mkdir(parents=True)
    (hunt / "models" / "robust_best_model.zip").write_bytes(b"checkpoint")
    (hunt / "models" / "robust_best_model_vecnorm.pkl").write_bytes(b"statistics")
    (hunt / "stage_config.json").write_text(
        json.dumps({"curriculum": {"gate_kind": "task_success/v1", "min_success_lcb": 0.5}}), encoding="utf-8"
    )
    (hunt / "evaluation_selected.csv").write_text("episode,success\n0,True\n", encoding="utf-8")
    (hunt / "metrics.json").write_text("{}", encoding="utf-8")
    assert run_index.classify(f"{dirname}/evaluation_selected.csv", model_id=model_id) == ("behavior", "evidence")
    assert run_index.classify(f"{dirname}/models/robust_best_model.zip", model_id=model_id) == (
        "behavior",
        "checkpoint",
    )
    index = run_index.build_run_index(run_dir)
    assert not [entry["path"] for entry in index["files"] if entry["role"] == run_index.UNCLASSIFIED]
    nodes = index["summary"]["nodes"]
    assert [node["id"] for node in nodes] == ["hold", "behavior"]
    assert [node["retired"] for node in nodes] == [False, True]
    page = run_index.render_run_report(run_dir)
    assert (
        "`behavior`: the model's stage manifest declares no such node (the hunt, removed with every hunt node by "
        "decision D-D59), so the run holds it as a record: no chain walks or reuses it."
    ) in page
    assert f"| behavior | {dirname} | not judged | task_success/v1 | — |" in page


def test_every_file_the_generation_tests_write_is_classified(tmp_path):
    """``generate_stage_artifacts`` on a trainer-shaped stage (test_stage_artifacts_generation's fixture, graphs on),
    then the bundle and the reused-trunk helpers in both layouts, for several models: no unclassified row."""
    pytest.importorskip("matplotlib")
    from .test_stage_artifacts_generation import _judge_velociraptor_mongoliensis_stage, _write_ledgers

    logs = tmp_path / "logs"
    judged = _run(logs, VELOCIRAPTOR_MONGOLIENSIS)
    _provenance(judged, VELOCIRAPTOR_MONGOLIENSIS)
    stage_dir = judged / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
    stage_dir.mkdir()
    _write_ledgers(stage_dir)
    _judge_velociraptor_mongoliensis_stage(stage_dir)
    runs = [judged]
    for model_id in SEVERAL_MODELS:
        for name, dirname in (
            ("nested", lambda stage, model_id=model_id: stage_dirname(model_id, stage)),
            ("legacy", _legacy_stage_dirname),
        ):
            run_dir = _run(logs, model_id, run_id=f"20261001_00000{len(runs) % 10}_{name}")
            _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3", dirname=dirname, model_id=model_id)
            runs.append(run_dir)
    trunked = _run(logs, VELOCIRAPTOR_MONGOLIENSIS, run_id="20261002_000000")
    results, configs = _reused_trunk_bundle_inputs(trunked)
    save_result_bundle(
        results,
        configs,
        VELOCIRAPTOR_MONGOLIENSIS,
        "PPO",
        42,
        trunked,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
        run_id="child-run",
    )
    runs.append(trunked)
    for run_dir in runs:
        index = run_index.build_run_index(run_dir)
        assert index["files"], run_dir
        assert not [entry["path"] for entry in index["files"] if entry["role"] == "unclassified"], run_dir
        assert not [warning for warning in index["warnings"] if "no writer names" in warning], run_dir
    roles = {entry["path"]: entry["role"] for entry in run_index.build_run_index(judged)["files"]}
    assert roles["01_hold/figures/gate_progress.png"] == "figure"
    assert roles["01_hold/figures/training_history/training_history.html"] == "training_history"
    assert roles["01_hold/gate_verdict.json"] == "verdict" and roles["provenance.json"] == "provenance"


def test_a_file_no_writer_names_is_unclassified_and_a_warning(tmp_path):
    run_dir = _run(tmp_path / "logs", COMPSOGNATHUS_LONGIPES_ROBOT)
    _provenance(run_dir, COMPSOGNATHUS_LONGIPES_ROBOT)
    stage_dir = run_dir / "01_hold"
    _verdict(stage_dir, COMPSOGNATHUS_LONGIPES_ROBOT, 1, passed=True)
    for name in ("01_hold/notes.txt", "scratch.bin", "01_hold/.gate_verdict.json.abc.tmp", ".DS_Store"):
        (run_dir / name).write_bytes(b"x")
    index = run_index.build_run_index(run_dir)
    roles = {entry["path"]: entry["role"] for entry in index["files"]}
    assert ".DS_Store" not in roles, "the manifest's litter is not a file of the run"
    assert [path for path, role in roles.items() if role == "unclassified"] == [
        "01_hold/.gate_verdict.json.abc.tmp",
        "01_hold/notes.txt",
        "scratch.bin",
    ]
    assert any(warning.startswith("3 file(s) no writer names: ") for warning in index["warnings"])


def test_a_folder_named_with_a_retired_stage_id_is_explained_not_unclassified(tmp_path):
    """Decision D-D82 (5): such a folder (the real D-D82 entry: ``01_stance/``, a hold stage saved before the
    rename) still reads as no stage, and the index says why in one warning rather than listing its files under
    advice to name them in ARTIFACT_ROLES."""
    run_dir = _run(tmp_path / "logs", COMPSOGNATHUS_LONGIPES_ROBOT)
    _provenance(run_dir, COMPSOGNATHUS_LONGIPES_ROBOT)
    _verdict(run_dir / "01_hold", COMPSOGNATHUS_LONGIPES_ROBOT, 1, passed=True)
    (run_dir / "01_stance" / "models").mkdir(parents=True)
    (run_dir / "01_stance" / "stage_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "01_stance" / "models" / "best_model.zip").write_bytes(b"checkpoint")
    index = run_index.build_run_index(run_dir)
    roles = {entry["path"]: entry["role"] for entry in index["files"]}
    assert roles["01_stance/stage_config.json"] == roles["01_stance/models/best_model.zip"] == "unclassified"
    assert (
        "folder '01_stance' predates the rename of its stage id, so it does not resolve: 'stance' was "
        "renamed to 'hold' (decision D-D82); results saved under a retired stage id are not migrated"
    ) in index["warnings"]
    assert not [warning for warning in index["warnings"] if "no writer names" in warning]
    assert [node["id"] for node in index["summary"]["nodes"]] == ["hold"]


def test_an_ancestor_record_named_with_a_retired_stage_id_is_explained_not_read(tmp_path):
    """Decision D-D82 (5): an ``ancestors/<id>/`` record named with a retired id (the real D-D82 entry:
    ``ancestors/stance/``) is no node (no row, no "declares no such node" note), and the index says why in one
    warning."""
    from .result_bundle_helpers import _write_ancestor_record

    model_id = COMPSOGNATHUS_LONGIPES_ROBOT
    run_dir = _run(tmp_path / "logs", model_id)
    _provenance(run_dir, model_id)
    _write_ancestor_record(run_dir, 1, model_id=model_id, source_run_dir=run_dir.parent / "20261120_090000")
    (run_dir / "ancestors" / "hold").rename(run_dir / "ancestors" / "stance")
    index = run_index.build_run_index(run_dir)
    assert [node["id"] for node in index["summary"]["nodes"]] == []
    note = (
        "folder 'ancestors/stance' predates the rename of its stage id, so it does not resolve: 'stance' "
        "was renamed to 'hold' (decision D-D82); results saved under a retired stage id are not migrated"
    )
    assert index["warnings"].count(note) == 1
    page = run_index.render_run_report(run_dir, index=index)
    assert f"- {note}" in page
    assert "stance`: the model's stage manifest declares no such node" not in page


def test_a_run_holding_only_retired_stage_folders_is_still_a_run(tmp_path):
    """A run from before result bundles is recognised by its stage folders; one named with a retired id (the real
    D-D82 entry: ``01_stance/``) counts, so the run is listed (with the warning above) rather than dropped, where a
    folder named like no stage does not."""
    run_dir = tmp_path / "20260901_120000"
    (run_dir / "01_no_such_node").mkdir(parents=True)
    (run_dir / "01_no_such_node" / "stage_config.json").write_text("{}", encoding="utf-8")
    assert not run_index.is_run_dir(run_dir)
    (run_dir / "01_no_such_node").rename(run_dir / "01_stance")
    assert run_index.is_run_dir(run_dir)


# ---------------------------------------------------------------------------------------------- states
def _stage_media(stage_dir: Path) -> None:
    """One figure and one replay video in *stage_dir*, as the notebook's judgement draws them."""
    from environments.shared.reporting import stage_layout

    (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").write_bytes(b"png")
    (stage_layout.replays_dir(stage_dir, create=True) / "x_selected.mp4").write_bytes(b"mp4")


def _state_run(state: str, logs: Path) -> tuple[Path, str]:
    """A run in *state*, and the layout it is in."""
    model_id = COMPSOGNATHUS_LONGIPES_ROBOT if state in ("complete", "empty") else BRACHIOSAURUS_ALTITHORAX
    nested = lambda stage: stage_dirname(model_id, stage)  # noqa: E731
    if state == "complete":
        run_dir = _run(logs, model_id)
        _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3", dirname=nested, model_id=model_id)
        return run_dir, "NN_<stage_id>"
    if state == "partial":
        refs = tuple(entry.reference for entry in load_stage_manifest(TYRANNOSAURUS_REX).stages)
        run_dir = _run(logs, TYRANNOSAURUS_REX)
        _complete_bundle(
            run_dir,
            algorithm="PPO",
            backend="stable-baselines3",
            dirname=lambda stage: stage_dirname(TYRANNOSAURUS_REX, stage),
            model_id=TYRANNOSAURUS_REX,
            stage_refs=refs,
        )
        return run_dir, "NN_<stage_id>"
    if state == "failed":
        from .test_drive_summary_notebook import _failed_bundle

        run_dir = _run(logs, VELOCIRAPTOR_MONGOLIENSIS)
        _failed_bundle(run_dir)
        return run_dir, "NN_<stage_id>"
    if state == "bundle_unreadable":
        run_dir = _run(logs, model_id)
        _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3", dirname=nested, model_id=model_id)
        (run_dir / "artifact_manifest.json").write_text("{not json", encoding="utf-8")
        return run_dir, "NN_<stage_id>"
    if state == "judged_no_bundle":
        # The stage<N>/ layout of 2026-08, with the figure and replay its judgement drew (run_index.stage_media_gaps).
        run_dir = _run(logs, model_id)
        _provenance(run_dir, model_id)
        _verdict(run_dir / "stage1", model_id, 1, passed=True)
        _stage_media(run_dir / "stage1")
        return run_dir, "stage<N>"
    if state == "post_training_cut":
        run_dir = _run(logs, model_id)
        _provenance(run_dir, model_id)
        stage_dir = run_dir / nested(1)
        (stage_dir / "models").mkdir(parents=True)
        (stage_dir / "models" / "stage1_final.zip").write_bytes(b"checkpoint")
        (stage_dir / "evaluation_final.csv").write_text("episode,reward\n0,1.0\n", encoding="utf-8")
        return run_dir, "NN_<stage_id>"
    if state == "training_cut":
        # A flat run from before 2026-03-31: <algo>_<timestamp>/ in the model directory, no provenance.
        run_dir = model_id.path(logs) / "ppo_20260301_120000"
        stage_dir = run_dir / "stage1"
        (stage_dir / "models").mkdir(parents=True)
        (stage_dir / "stage_config.json").write_text(json.dumps({"name": "Stance"}), encoding="utf-8")
        (stage_dir / "evaluations.npz").write_bytes(b"npz")
        (stage_dir / "models" / "best_model.zip").write_bytes(b"checkpoint")
        (run_dir / "collected_results.csv").write_text("stage,stage_passed\n1,True\n", encoding="utf-8")
        return run_dir, "stage<N>"
    assert state == "empty"
    # What the storage cell writes before training, and a node reused from another run: nothing trained here.
    run_dir = _run(logs, model_id)
    _provenance(run_dir, model_id)
    from .result_bundle_helpers import _write_ancestor_record

    _write_ancestor_record(run_dir, 1, model_id=model_id)
    return run_dir, "none"


@pytest.mark.parametrize("state", run_index.RUN_STATES)
def test_each_state_is_read_from_the_files(tmp_path, state):
    run_dir, layout = _state_run(state, tmp_path / "logs")
    assert run_index.run_state(run_dir) == state
    index = run_index.build_run_index(run_dir)
    assert index["state"] == state and index["summary"]["layout"] == layout
    assert index["schema"] == run_index.RUN_INDEX_SCHEMA
    page = run_index.render_run_report(run_dir)
    description = run_index.STATE_DESCRIPTIONS[state]
    # The first character upper-cased, the rest as written: file names and "CSV" keep their case.
    assert f"**State: {state}.** {description[:1].upper()}{description[1:]}." in page
    assert "Artifact_manifest" not in page and "evaluation csv" not in page
    assert "cut off during" not in page and "cut off after" not in page, "a state names the files a run holds"
    # An unfinished run of a notebook tree names what finishes it (a flat stage<N> run is a legacy run instead).
    next_steps = {
        "judged_no_bundle": f'Next: set `MODE = "publish"` and `RUN_ID = "{run_dir.name}"` '
        "in the SB3 notebook and select Run all. This writes the training summary and the bundle",
        "post_training_cut": f'Next: set `MODE = "train"` and `RUN_ID = "{run_dir.name}"` in the SB3 notebook and select Run all.',
        "bundle_unreadable": "Restore `artifact_manifest.json` (Drive keeps a file's earlier versions)",
    }
    if state in next_steps:
        assert next_steps[state] in page
    else:
        assert "Next: " not in page
    if state == "partial":
        assert "the manifest records a partial bundle" in page.lower()
        assert index["pilots"] == ["recover"]
        assert "Non-advancing pilots" in page and "recover" not in index["certified"]
        assert "| recover | 02_recover | Pilot (summary) | none/v1 |" in page
        assert "| recover | — | no | no | pilot |" in page
        assert "| recover | Not applicable |" in page
    if state == "bundle_unreadable":
        assert all(entry["hash_source"] == "none" for entry in index["files"])
        [warning] = [warning for warning in index["warnings"] if "cannot read artifact manifest" in warning]
        assert warning.startswith("cannot read artifact manifest artifact_manifest.json: ")
        assert str(run_dir) not in warning, "the warning names the manifest run-relative"


def test_pilot_refusal_is_not_a_failed_panel(tmp_path):
    model = TYRANNOSAURUS_REX
    run = _run(tmp_path, model)
    _provenance(run, model)
    _verdict(run / "02_recover", model, "recover", passed=False, curriculum={"gate_kind": "none/v1"})
    index = run_index.build_run_index(run)
    page = run_index.render_run_report(run, index=index)
    assert "| recover | 02_recover | Pilot | none/v1 |" in page
    assert "`recover` failed its gate" not in page
    [row] = run_index.build_model_index(model.path(tmp_path))
    assert row["pilots"] == ["recover"] and not row["passed"] and not row["certified"]


def test_a_flat_run_and_a_named_run_are_dated_and_indexed(tmp_path):
    run_dir, _ = _state_run("training_cut", tmp_path / "logs")
    model_dir = run_dir.parent
    assert run_index.model_dir_of(run_dir) == model_dir
    assert run_index.report_dir_for(run_dir, model_dir) == model_dir / "reports" / "ppo_20260301_120000"
    [row] = run_index.build_model_index(model_dir)
    assert row["tree"] == "" and row["layout"] == "stage<N>" and row["started"] == "2026-03-01T12:00:00"
    page = run_index.render_run_report(run_dir)
    assert (
        "no tree: in the model directory (a flat run from before 2026-03-31, or a command-line curriculum run)" in page
    )
    assert "layout `stage<N>`" in page
    assert (
        "Its stage directories (`stage<N>`) are of a layout older than `gate_verdict.json`: the state says which files "
        "the run holds, not that its training was cut off."
    ) in page


@pytest.mark.parametrize(
    ("model_id", "name", "dirname", "layout"),
    (
        (BRACHIOSAURUS_ALTITHORAX, "curriculum_20261120_101500", "01_hold", "NN_<stage_id>"),
        (COMPSOGNATHUS_LONGIPES_ROBOT, "ppo_20260819_101500", "hold", "bare <stage_id>"),
        (TYRANNOSAURUS_REX, "ppo_20260301_120000", "stage1", "stage<N>"),
    ),
    ids=("command-line curriculum", "bare ids", "stage<N>"),
)
def test_the_layout_is_the_stage_directories_generation(tmp_path, model_id, name, dirname, layout):
    """Where a run sits (a tree, or the model directory) is its tree; its stage directories' names, its layout."""
    run_dir = model_id.path(tmp_path / "logs") / name
    (run_dir / dirname / "models").mkdir(parents=True)
    (run_dir / dirname / "stage_config.json").write_text("{}", encoding="utf-8")
    (run_dir / dirname / "models" / "best_model.zip").write_bytes(b"checkpoint")
    index = run_index.build_run_index(run_dir)
    assert index["state"] == "training_cut" and index["summary"]["layout"] == layout
    assert index["summary"]["tree"] == "" and index["summary"]["kind"] is None
    page = run_index.render_run_report(run_dir)
    assert (
        f"no tree: in the model directory (a flat run from before 2026-03-31, or a command-line curriculum run); "
        f"layout `{layout}`" in page
    )
    assert ("are of a layout older than `gate_verdict.json`" in page) is (layout != "NN_<stage_id>")


# ---------------------------------------------------------------------------------------------- digests
def test_sizes_and_digests_come_from_the_manifest_and_nothing_is_hashed(tmp_path, monkeypatch):
    run_dir = _run(tmp_path / "logs", DIBOTHROSUCHUS_ELAPHROS)
    paths, _, _ = _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
        dirname=lambda stage: stage_dirname(DIBOTHROSUCHUS_ELAPHROS, stage),
        model_id=DIBOTHROSUCHUS_ELAPHROS,
    )
    manifest = {entry["path"]: entry for entry in json.loads(paths["artifact_manifest"].read_text())["files"]}
    # A file written after the last bundle (a later session's copy of the zero-action baseline).
    (run_dir / "zero_action_baseline.json").write_text("{}\n", encoding="utf-8")

    def refuse(*args, **kwargs):
        raise AssertionError("the index hashed a file")

    original = result_bundle.sha256_file
    for module in list(sys.modules.values()):
        if (module.__name__ or "").startswith("environments.") and getattr(module, "sha256_file", None) is original:
            monkeypatch.setattr(module, "sha256_file", refuse)
    import hashlib

    monkeypatch.setattr(hashlib, "file_digest", refuse, raising=False)
    index = run_index.build_run_index(run_dir)
    entries = {entry["path"]: entry for entry in index["files"]}
    assert set(manifest) <= set(entries)
    for path, recorded in manifest.items():
        assert entries[path]["sha256"] == recorded["sha256"] and entries[path]["size"] == recorded["size_bytes"]
        assert entries[path]["hash_source"] == "manifest"
    assert entries["zero_action_baseline.json"] == {
        "path": "zero_action_baseline.json",
        "stage": None,
        "role": "baseline",
        "size": 3,
        "sha256": None,
        "hash_source": "none",
    }
    assert entries["artifact_manifest.json"]["hash_source"] == "none"
    assert run_report.write_run_report(run_dir)["report"].is_file()


def test_the_manifest_disagreeing_with_the_files_is_a_warning(tmp_path):
    run_dir = _run(tmp_path / "logs", VELOCIRAPTOR_MONGOLIENSIS)
    _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
        dirname=lambda stage: stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, stage),
    )
    (run_dir / "01_hold" / "evaluation_final.csv").unlink()
    with (run_dir / "collected_results.csv").open("a", encoding="utf-8") as handle:
        handle.write("a row added by hand\n")
    (run_dir / "02_locomote" / "models" / "best_model.pkl").unlink()
    warnings = run_index.build_run_index(run_dir)["warnings"]
    assert "artifact_manifest.json lists 2 file(s) that no longer exist: " in " ".join(warnings)
    assert any("01_hold/evaluation_final.csv" in warning for warning in warnings)
    assert any(warning.startswith("1 file(s) changed size since artifact_manifest.json") for warning in warnings)


# ---------------------------------------------------------------------------------------------- reports and index
def test_a_sealed_run_keeps_its_report_and_media_together_without_resealing(tmp_path, monkeypatch):
    model_id = DIBOTHROSUCHUS_ELAPHROS
    logs = tmp_path / "logs"
    model = model_id.path(logs)
    run = _run(logs, model_id)
    _initialize_flat_bundle(
        run,
        model_id=model_id,
        algorithm="PPO",
        backend="stable-baselines3",
        seed=42,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        parallel_envs=4,
        hardware="test-cpu",
        plant_identity=_plant_identity(model_id),
        run_id=f"{model_id.species}-{model_id.embodiment}-stable-baselines3-ppo-test",
    )
    stage = stage_dirname(model_id, 1)
    folder = run / "reports"
    media = folder / stage
    (media / "figures" / "training_history").mkdir(parents=True)
    (media / "replays").mkdir()
    (media / "figures" / "chart.png").write_bytes(b"chart")
    (media / "figures" / "training_history" / "training_history.html").write_text("history", encoding="utf-8")
    video = media / "replays" / "stage1.mp4"
    video.write_bytes(b"video")
    steps = {"figures": {"status": "done"}, "replays": {"status": "done", "files": [video.name]}}
    (media / "media_status.json").write_text(
        json.dumps({"schema": "media_status/v1", "steps": steps}), encoding="utf-8"
    )
    _complete_bundle(
        run,
        algorithm="PPO",
        backend="stable-baselines3",
        dirname=lambda ref: stage_dirname(model_id, ref),
        model_id=model_id,
    )
    before = _files(run)
    assert b"reports/summary.md" in before["README.md"][0]
    assert run_index.report_dir_for(run, model) == folder
    monkeypatch.setattr(run_report, "_replace_folder", lambda *args: pytest.fail("media must stay in place"))
    written = run_report.write_run_report(run)
    assert written["report"] == folder / "summary.md"
    assert written["index"] == folder / "index.json"
    assert not (model / "reports" / "ppo").exists()
    assert f"(<../ppo/{run.name}/reports/summary.md>)" in written["model_index"].read_text(encoding="utf-8")
    page = written["report"].read_text(encoding="utf-8")
    assert f"(<{stage}/replays/stage1.mp4>)" in page
    assert f"(<{stage}/figures/training_history/training_history.html>)" in page
    index = json.loads(written["index"].read_text(encoding="utf-8"))
    entries = {entry["path"]: entry for entry in index["files"]}
    assert set(entries) == set(before)
    assert entries["README.md"]["role"] == "summary_text"
    for file, role in (
        ("figures/chart.png", "figure"),
        ("figures/training_history/training_history.html", "training_history"),
        ("replays/stage1.mp4", "replay"),
        ("media_status.json", "media_status"),
    ):
        entry = entries[f"reports/{stage}/{file}"]
        assert (entry["role"], entry["stage"], entry["hash_source"]) == (role, "hold", "none")
    assert run_index.classify(f"reports/{stage}/gate_verdict.json") == (None, run_index.UNCLASSIFIED)
    assert run_report.write_run_report(run).unchanged == set(written)
    assert before.items() <= _files(run).items()
    result_bundle.validate_result_bundle(run)

    # A missing video invalidates the earlier "done" status, never the bundle.
    video.unlink()
    written = run_report.write_run_report(run)
    page = written["report"].read_text(encoding="utf-8")
    assert f"reports/{stage}/media_status.json" in page and 'MODE = "repair"' in page
    assert "stage1.mp4" not in page
    updated = json.loads(written["index"].read_text(encoding="utf-8"))["stages"]["hold"]
    assert updated["presentation"]["missing"] == [f"reports/{stage}/replays/stage1.mp4"]
    assert updated["presentation"]["media"] == {"figures": "done", "replays": "missing"}
    assert updated["certification"]["missing"] == []
    assert _files(run)["artifact_manifest.json"] == before["artifact_manifest.json"]
    result_bundle.validate_result_bundle(run)


@pytest.mark.parametrize("new_trunk", [True, False])
def test_a_model_index_and_reused_node_link_across_report_layouts(tmp_path, new_trunk):
    from .result_bundle_helpers import _write_ancestor_record

    logs = tmp_path / "logs"
    model_id = VELOCIRAPTOR_MONGOLIENSIS
    model = model_id.path(logs)
    trunk = _run(logs, model_id, run_id="trunk-run")
    child = _run(logs, model_id, run_id="child")
    _provenance(trunk, model_id, run_reports=new_trunk)
    _provenance(child, model_id, run_reports=not new_trunk)
    _write_ancestor_record(child, 1, source_run_dir=trunk)
    new, old = (trunk, child) if new_trunk else (child, trunk)
    legacy = _files(old)
    written = run_report.write_model_reports(model)
    assert not written.failed
    shared = model / "reports"
    current_page = new / "reports" / "summary.md"
    old_page = shared / "ppo" / old.name / "report.md"
    assert set(written.reports) == {current_page, old_page}
    assert _files(old) == legacy
    origin, page = (current_page, old_page) if new_trunk else (old_page, current_page)
    relative = Path(os.path.relpath(origin, page.parent)).as_posix()
    assert f"reused from [ppo/trunk-run/stage1](<{relative}>)" in page.read_text(encoding="utf-8")
    rows = run_index.build_model_index(model)
    assert {(shared / row["report"]).resolve() for row in rows} == set(written.reports)
    assert set(run_report.write_model_reports(model).unchanged) == set(written.reports)


def test_report_writer_refuses_an_unverified_layout_change_and_symlinked_output(tmp_path):
    run, _ = _state_run("complete", tmp_path / "logs")
    path = run / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "report_layout" not in record
    record["report_layout"] = "run/v1"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(run_report.RunReportError, match="mismatch: provenance.json"):
        run_report.write_run_report(run)
    assert not (run / "reports").exists()
    (run / "reports").symlink_to(run / "01_hold", target_is_directory=True)
    before = _files(run)
    with pytest.raises(run_report.RunReportError, match="symbolic link"):
        run_report.write_run_report(run)
    assert _files(run) == before


def test_a_reused_node_links_the_trunk_runs_report(tmp_path):
    logs = tmp_path / "logs"
    run_dir = _run(logs, VELOCIRAPTOR_MONGOLIENSIS, run_id="20261102_000000")
    results, configs = _reused_trunk_bundle_inputs(run_dir)
    save_result_bundle(
        results,
        configs,
        VELOCIRAPTOR_MONGOLIENSIS,
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
        run_id="child-run",
    )
    trunk = run_dir.parent / "trunk-run"
    assert (trunk / "stage1" / "gate_verdict.json").is_file(), "the helper wrote the trunk's judged hold"
    model_dir = VELOCIRAPTOR_MONGOLIENSIS.path(logs)
    written = run_report.write_model_reports(model_dir)
    assert not written.failed
    page = (model_dir / "reports" / "ppo" / run_dir.name / "report.md").read_text(encoding="utf-8")
    trunk_link = "reused from [ppo/trunk-run/stage1](<../trunk-run/report.md>)"
    assert f"| hold | — | reused (PASS) | reward_and_length/v1 | {trunk_link} |" in page
    assert (model_dir / "reports" / "ppo" / "trunk-run" / "report.md").is_file(), "the link resolves"
    assert "| locomote | stage2 | PASS (summary) |" in page
    assert "**State: complete.**" in page and "Target deliverable: `locomote`." in page
    assert "| locomote | PASS | yes | yes | certified | 1 / 1 | stage2/models/best_model.pkl |" in page
    trunk_page = (model_dir / "reports" / "ppo" / "trunk-run" / "report.md").read_text(encoding="utf-8")
    assert "| hold | stage1 | PASS | reward_and_length/v1 | stage1/models/best_model.zip |" in trunk_page


@pytest.mark.parametrize("own_stance", ["passed", "failed"])
def test_an_ancestor_record_beside_the_runs_own_stage_directory_stands_for_the_node(tmp_path, own_stance, capsys):
    """The run's own hold verdict no longer passed the reuse rule, so the chain loop reused the trunk's certified
    hold (ancestors/hold/) beside the run's own 01_hold/, and the publish cell sealed the bundle with the hold
    reused (test_publish_cell's case). The page shows the node as reused, linked to the trunk's report, names the
    run's own directory as kept but not published, and reads nothing else from it: no certificate, probe or
    failure of its own, and the index row's passed nodes leave it out."""
    from .test_publish_cell import _judged_run, _namespace, _publish, _run_dir, _trunked_run

    model_id = TYRANNOSAURUS_REX
    run_dir = _run_dir(tmp_path, model_id, run_id="20261123_120000")
    configs = _trunked_run(run_dir, model_id)
    _judged_run(run_dir, model_id, (1,), failed=(1,) if own_stance == "failed" else ())
    own = run_dir / "01_hold"
    # What would make the page read the stage directory: a certificate and a declared probe it lacks.
    (own / "hold_gate_report.txt").write_text("GATE: FAIL\n", encoding="utf-8")
    config = json.loads((own / "stage_config.json").read_text(encoding="utf-8"))
    config["curriculum_kwargs"].update(gate_kind="hold_quality/v1", hold_probe_hold_constant=True)
    (own / "stage_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _publish(_namespace(run_dir, model_id, "locomote", configs))
    capsys.readouterr()
    assert set(json.loads((run_dir / "provenance.json").read_text())["ancestors"]) == {"1"}
    model_dir = model_id.path(tmp_path / "logs")
    assert not run_report.write_model_reports(model_dir).failed
    page = (model_dir / "reports" / "ppo" / run_dir.name / "report.md").read_text(encoding="utf-8")
    verdict = "PASS" if own_stance == "passed" else "FAIL"
    assert (
        "| hold | 01_hold (not published) | reused (PASS) | reward_and_length/v1 | reused from "
        "[ppo/20261101_000000/stage1](<../20261101_000000/report.md>) |"
    ) in page
    assert (
        "`hold`: `ancestors/hold/` stands for this node, and the bundle records it as reused. The run's own "
        f"`01_hold/` (its verdict there: {verdict}) stays in the run but is not published; this page reads nothing "
        "else from it."
    ) in page
    assert "`hold` failed its gate" not in page and "hold_gate_report.txt:" not in page
    assert "its stage_config.json declares the" not in page and "01_hold/gate_verdict.json names" not in page
    [row] = [row for row in run_index.build_model_index(model_dir) if row["run_id"] == run_dir.name]
    assert row["state"] == "complete" and row["passed"] == ["locomote"] and row["certified"] == ["locomote"]

    # A copied ancestor judgement can invalidate a previously sealed chain.
    copied = run_dir / "ancestors/hold/gate_verdict.json"
    record = json.loads(copied.read_text())
    record["passed"] = False
    copied.write_text(json.dumps(record))
    assert run_index.build_run_index(run_dir)["certified"] == []
    [row] = [row for row in run_index.build_model_index(model_dir) if row["run_id"] == run_dir.name]
    assert row["passed"] == ["locomote"] and row["certified"] == []


def test_a_trunk_directly_in_the_model_directory_is_linked(tmp_path):
    """A node reused from a command-line ``curriculum_<timestamp>`` run, which sits in the model directory: the
    link names that run, not ``<embodiment>/<run>``, and resolves once its report exists."""
    from .result_bundle_helpers import _write_ancestor_record

    model_id = BRACHIOSAURUS_ALTITHORAX
    model_dir = model_id.path(tmp_path / "logs")
    trunk = model_dir / "curriculum_20261120_101500"
    run_dir = _run(tmp_path / "logs", model_id, run_id="20261126_100000")
    _provenance(run_dir, model_id)
    _write_ancestor_record(run_dir, 1, model_id=model_id, source_run_dir=trunk)
    assert run_index.is_run_dir(trunk)
    assert not run_report.write_model_reports(model_dir).failed
    assert (model_dir / "reports" / "curriculum_20261120_101500" / "report.md").is_file()
    page = (model_dir / "reports" / "ppo" / run_dir.name / "report.md").read_text(encoding="utf-8")
    assert (
        "| hold | — | reused (PASS) | reward_and_length/v1 | reused from "
        "[curriculum_20261120_101500/stage1](<../../curriculum_20261120_101500/report.md>) |"
    ) in page
    assert "anatomical/curriculum_20261120_101500" not in page and "not built yet" not in page


def test_a_trunk_read_where_it_was_not_written_is_found_beside_the_run(tmp_path):
    """The logs folder read under another path (Drive for desktop, a renamed or shared folder): the ancestor
    record's absolute handoff paths are gone, and the trunk run beside this run holds them, as the reuse rule
    finds it. No warning; one only when the trunk's file is in neither place."""
    import shutil

    from .result_bundle_helpers import _write_ancestor_record

    model_id = TYRANNOSAURUS_REX
    run_dir = _run(tmp_path / "colab" / "logs", model_id, run_id="20261126_080000")
    _provenance(run_dir, model_id)
    _write_ancestor_record(run_dir, 1, model_id=model_id, source_run_dir=run_dir.parent / "20261120_090000")
    moved = tmp_path / "My Drive" / "mesozoic-labs" / "logs"
    shutil.copytree(tmp_path / "colab" / "logs", moved)
    shutil.rmtree(tmp_path / "colab")
    moved_run = model_id.path(moved) / "ppo" / run_dir.name
    assert not [warning for warning in run_index.build_run_index(moved_run)["warnings"] if "ancestor.json" in warning]
    (moved_run.parent / "20261120_090000" / "stage1" / "models" / "best_model.zip").unlink()
    [warning] = [warning for warning in run_index.build_run_index(moved_run)["warnings"] if "ancestor.json" in warning]
    sibling = moved_run.parent / "20261120_090000" / "stage1" / "models" / "best_model.zip"
    assert warning.startswith("ancestors/hold/ancestor.json names the trunk's model_path ")
    assert f", which is neither there nor at {sibling}, in the trunk run beside this run: " in warning


@pytest.mark.parametrize("state", ("judged_no_bundle", "bundle_unreadable"))
def test_deliverables_without_a_sealed_bundle_are_not_shown_as_certified(tmp_path, state):
    """A bundle save records the deliverables in provenance.json before its manifest, which it writes last: a save
    that stopped there, or a manifest that cannot be read, publishes nothing, so the index and the page show none
    as certified."""
    model_id = COMPSOGNATHUS_LONGIPES_ROBOT
    run_dir = _run(tmp_path / "logs", model_id)
    _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
        dirname=lambda stage: stage_dirname(model_id, stage),
        model_id=model_id,
    )
    _verdict(run_dir / "01_hold", model_id, 1, passed=True)
    if state == "judged_no_bundle":
        (run_dir / "artifact_manifest.json").unlink()
    else:
        (run_dir / "artifact_manifest.json").write_text("{not json", encoding="utf-8")
    assert json.loads((run_dir / "provenance.json").read_text())["deliverables"]["1"]["certified"] is True
    summary = run_index.build_run_index(run_dir)["summary"]
    assert summary["state"] == state and summary["certified"] == [] and summary["provisional"] is None
    assert summary["replicates"] is None and summary["passed"] == ["hold"]
    page = run_index.render_run_report(run_dir)
    assert (
        "Recorded in `provenance.json` by a bundle save that sealed no bundle (the run's `artifact_manifest.json` is "
        "missing or cannot be read), so none of these is published:"
    ) in page
    assert "| hold | PASS | yes | yes | unpublished |" in page
    assert summary["deliverables"][0]["recorded_certified"] and not summary["deliverables"][0]["certified"]
    index = run_index.render_model_index(run_dir.parents[1], run_index.build_model_index(run_dir.parents[1]))
    assert f"| {run_dir.name} | ppo | {state} | none published (passed: hold) |" in index


def test_a_run_that_never_counts_says_so_in_its_row_and_page(tmp_path):
    """A copy of a complete hold run named and recorded as one of the r10 screens (run_exclusions): the page
    and the index say it never counts, as the Drive summary reads it; the same run in the screen tree is a screen
    anyway and carries no marker."""
    from environments.shared.run_exclusions import EXCLUSION_DECISION

    model_id = TYRANNOSAURUS_REX
    commit = "8737cd3d86431de1bdd0fcdb49a0d956a45e084d"
    rows = {}
    for tree in ("ppo", "ppo_screen"):
        run_dir = _run(tmp_path / "logs", model_id, tree=tree, run_id="stance6_r10LTSB_s42")
        _complete_bundle(
            run_dir,
            algorithm="PPO",
            backend="stable-baselines3",
            dirname=lambda stage: stage_dirname(model_id, stage),
            model_id=model_id,
        )
        provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        provenance["repository_commit"] = commit
        (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        rows[tree] = run_index.build_run_index(run_dir)["summary"]
    assert rows["ppo_screen"]["excluded"] is None
    reason = rows["ppo"]["excluded"]
    assert reason.startswith(f"provenance.json: it was trained at commit {commit}") and EXCLUSION_DECISION in reason
    page = run_index.render_run_report(model_id.path(tmp_path / "logs") / "ppo" / "stance6_r10LTSB_s42")
    assert f"**Never counts:** {reason} (`environments/shared/run_exclusions.py`): not as certified" in page
    model_dir = model_id.path(tmp_path / "logs")
    index = run_index.build_model_index(model_dir)
    assert {row["tree"]: row["excluded"] for row in index} == {"ppo": reason, "ppo_screen": None}
    rendered = run_index.render_model_index(model_dir, index)
    for item in index:
        assert item["certified"] == [] and item["replicated"] == [] and item["replicates"] is None
        assert item["kind"] == "screen" and item["passed"] == ["hold", "locomote"]
        assert all(d["recorded_certified"] and not d["certification_eligible"] for d in item["deliverables"])
    assert "none published (passed: hold, locomote); never counts (run_exclusions.py) | screen" in rendered
    assert (
        "| stance6_r10LTSB_s42 | ppo_screen | complete | none published (passed: hold, locomote) | screen" in rendered
    )


def test_a_run_without_provenance_says_what_it_holds_instead(tmp_path):
    flat, _ = _state_run("training_cut", tmp_path / "logs")
    page = run_index.render_run_report(flat)
    assert (
        "None recorded: the run holds no `provenance.json`, so no bundle records deliverables. Its "
        "`collected_results.csv` holds its stage results, as a run from before result bundles did."
    ) in page
    assert "holds no deliverables (no bundle was written)" not in page
    cli = BRACHIOSAURUS_ALTITHORAX.path(tmp_path / "logs") / "curriculum_20261120_101500"
    (cli / "01_hold" / "models").mkdir(parents=True)
    (cli / "01_hold" / "stage_config.json").write_text("{}", encoding="utf-8")
    (cli / "curriculum_results.csv").write_text("stage,passed\n1,True\n", encoding="utf-8")
    assert "Its `curriculum_results.csv` holds a row per stage (the command-line curriculum writes no bundle)." in (
        run_index.render_run_report(cli)
    )


def test_the_file_count_names_the_manifest_apart(tmp_path):
    run_dir, _ = _state_run("complete", tmp_path / "logs")
    files = run_index.build_run_index(run_dir)["files"]
    page = run_index.render_run_report(run_dir)
    assert (
        f"lists the run's {len(files)} files: {len(files) - 1} with the size and digest `artifact_manifest.json` "
        "records, and the manifest itself; nothing is re-hashed."
    ) in page
    assert "without a digest (never re-hashed)" not in page
    (run_dir / "zero_action_baseline.json").write_text("{}\n", encoding="utf-8")
    assert ", the manifest itself, and 1 it does not list (written after it), without a digest; " in (
        run_index.render_run_report(run_dir)
    )


def test_the_index_groups_by_state_newest_first(tmp_path):
    logs = tmp_path / "logs"
    model_id = COMPSOGNATHUS_LONGIPES_ROBOT
    model_dir = model_id.path(logs)
    for run_id, captured in (
        ("older", "2026-10-01T12:00:00.000000+00:00"),
        ("newer", "2026-10-02T12:00:00.000000+00:00"),
    ):
        run_dir = _run(logs, model_id, run_id=run_id)
        _complete_bundle(
            run_dir,
            algorithm="PPO",
            backend="stable-baselines3",
            dirname=lambda stage: stage_dirname(model_id, stage),
            model_id=model_id,
        )
        provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        recorded = provenance["captured_at"]
        assert len(recorded) == len(captured), "the same length keeps the manifest's size"
        (run_dir / "provenance.json").write_text(
            (run_dir / "provenance.json").read_text(encoding="utf-8").replace(recorded, captured), encoding="utf-8"
        )
    for run_id, captured, passed in (
        ("judged_late", "2026-11-02T00:00:00+00:00", True),
        ("judged_early", "2026-11-01T00:00:00+00:00", False),
    ):
        run_dir = _run(logs, model_id, tree="ppo_screen", run_id=run_id)
        _provenance(run_dir, model_id, captured_at=captured)
        _verdict(run_dir / "01_hold", model_id, 1, passed=passed)
    quick = _run(logs, model_id, tree="ppo_quick_test", run_id="20261103_000000")
    (quick / "01_hold" / "models").mkdir(parents=True)
    (quick / "01_hold" / "models" / "stage1_50000_steps.zip").write_bytes(b"checkpoint")
    (quick / "01_hold" / "stage_config.json").write_text("{}", encoding="utf-8")
    _run(logs, model_id, run_id="stance screen LTSB s52").joinpath("provenance.json").write_text("{}", encoding="utf-8")
    # Not runs: the reports tree, the zero-action baselines, a tree's hidden temporary.
    (model_dir / "zero_action_baselines").mkdir()
    (model_dir / "ppo" / ".ipynb_checkpoints").mkdir()
    rows = run_index.build_model_index(model_dir)
    assert [(row["run_id"], row["state"]) for row in rows] == [
        ("newer", "complete"),
        ("older", "complete"),
        ("judged_late", "judged_no_bundle"),
        ("judged_early", "judged_no_bundle"),
        ("20261103_000000", "training_cut"),
        ("stance screen LTSB s52", "empty"),
    ]
    assert rows[0]["certified"] == ["hold", "locomote"] and rows[0]["provisional"] is False
    assert rows[0]["replicates"] == 1 and rows[0]["handoff"] == f"{stage_dirname(model_id, 2)}/models/best_model.pkl"
    assert rows[2]["passed"] == ["hold"] and rows[2]["handoff"] == "01_hold/models/robust_best_model.zip"
    assert rows[2]["tree"] == "ppo_screen" and rows[2]["kind"] == "screen" and rows[4]["kind"] == "quick_test"
    assert all("warnings" not in row for row in rows), "a row reads less than a report: it carries no warning count"
    written = run_report.write_model_reports(model_dir)
    assert not written.failed and len(written.reports) == 6
    page = (model_dir / "reports" / "INDEX.md").read_text(encoding="utf-8")
    sections = [line for line in page.splitlines() if line.startswith("## ")]
    assert sections == ["## complete", "## judged_no_bundle", "## training_cut", "## empty"]
    assert page.index("| newer |") < page.index("| older |") < page.index("| judged_late |")
    assert "| judged_late | ppo_screen | judged_no_bundle | none published (passed: hold) |" in page
    assert "[report](<ppo/stance screen LTSB s52/report.md>)" in page
    document = json.loads((model_dir / "reports" / "index.json").read_text(encoding="utf-8"))
    assert document["schema"] == run_index.MODEL_INDEX_SCHEMA and document["model"] == model_id.record()
    assert [row["run_id"] for row in document["runs"]] == [row["run_id"] for row in rows]
    run_document = json.loads((model_dir / "reports" / "ppo" / "newer" / "index.json").read_text(encoding="utf-8"))
    assert run_document["schema"] == run_index.RUN_INDEX_SCHEMA and run_document["state"] == "complete"
    assert "summary" not in run_document


def _older_plant(model_id: ModelId) -> dict[str, Any]:
    """The fixture plant one policy-interface revision back, four observation columns wider: a checkpoint from before
    decision D-D59 (its target channels)."""
    identity = _plant_identity(model_id)
    return {
        **identity,
        "policy_interface_revision": identity["policy_interface_revision"] - 1,
        "observation_dim": identity["observation_dim"] + 4,
        "policy_interface_sha256": "sha256:" + "0" * 64,
    }


def _strand(run_dir: Path, model_id: ModelId) -> None:
    """Make *run_dir*'s recorded plant (its provenance's) the older one, as every run written before D-D59 records."""
    path = run_dir / "provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    provenance["plant_identity"] = _older_plant(model_id)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.parametrize("state", ("judged_no_bundle", "post_training_cut", "complete"))
def test_a_stranded_run_is_named_and_no_step_reuses_its_checkpoints(tmp_path, state):
    """A run whose recorded plant is not the current one: its page says so and names no step that re-enters it, its
    certified deliverables are a record, and its index row says stranded."""
    logs = tmp_path / "logs"
    model_id = BRACHIOSAURUS_ALTITHORAX
    if state == "complete":
        run_dir = _run(logs, model_id)
        _complete_bundle(
            run_dir,
            algorithm="PPO",
            backend="stable-baselines3",
            dirname=lambda stage: stage_dirname(model_id, stage),
            model_id=model_id,
        )
    else:
        run_dir, _ = _state_run(state, logs)
    _strand(run_dir, model_id)
    index = run_index.build_run_index(run_dir)
    assert index["state"] == state
    page = run_index.render_run_report(run_dir)
    assert (
        "**Stranded:** it was trained on another plant of the model: policy_interface_revision "
        f"{_older_plant(model_id)['policy_interface_revision']} (now {_plant_identity(model_id)['policy_interface_revision']}), "
        "policy_interface_sha256 differs, observation_dim "
    ) in page
    assert (
        "so nothing on this checkout trains from, resumes or reuses them, and a notebook session refuses to re-enter "
        "the run, whose `provenance.json` records its plant. Every checkpoint written before decision D-D59 is "
        "stranded (`configs/plant_versions.toml`, note 24)."
    ) in page
    assert "Next: " not in page and "set `RUN_ID =" not in page
    if state == "complete":
        assert "Certified on the plant the run recorded, which is not the current one" in page
    [row] = run_index.build_model_index(model_id.path(logs))
    assert row["stranded"] == index["summary"]["stranded"]
    written = run_report.write_model_reports(model_id.path(logs))
    assert "stranded (loads on no current plant)" in written.index["model_index"].read_text(encoding="utf-8")


def test_a_stranded_stage_names_no_command_that_rolls_its_probes_again(tmp_path):
    from .stance_heading_helpers import HEADING_CURRICULUM

    run_dir = _run(tmp_path / "logs", TYRANNOSAURUS_REX)
    _provenance(run_dir, TYRANNOSAURUS_REX)
    stage_dir = run_dir / "01_hold"
    stage_dir.mkdir()
    _verdict(
        stage_dir,
        TYRANNOSAURUS_REX,
        1,
        passed=True,
        curriculum={**HEADING_CURRICULUM, "hold_probe_hold_constant": True},
    )
    (stage_dir / "hold_heading_report.txt").write_text("GATE: PASS\n", encoding="utf-8")
    (stage_dir / "models" / "robust_best_model.zip").unlink()
    _strand(run_dir, TYRANNOSAURUS_REX)
    warnings = run_index.build_run_index(run_dir)["warnings"]
    [probe] = [warning for warning in warnings if "declares the constant hold probe" in warning]
    assert probe.endswith(
        "Its checkpoint is stranded with the run (it loads on no current plant), so they cannot be rolled again on "
        "this checkout"
    )
    assert "stance_gate_report --species" not in probe
    [gone] = [warning for warning in warnings if "names its checkpoint" in warning]
    assert gone.endswith("which no longer exists (the verdict is bound to that file)"), gone


def test_a_run_that_records_no_plant_is_stranded_and_one_without_nodes_is_not(tmp_path):
    run_dir, _ = _state_run("training_cut", tmp_path / "logs")
    assert run_index.build_run_index(run_dir)["summary"]["stranded"] == (
        "no record of the run names the plant it trained on, and a checkpoint without a plant identity loads nowhere "
        "that certifies"
    )
    fresh = _run(tmp_path / "logs", TYRANNOSAURUS_REX)
    (fresh / "provenance.json").write_text("{}", encoding="utf-8")
    assert run_index.build_run_index(fresh)["summary"]["stranded"] is None, "nothing trained, nothing stranded"


def test_the_current_plant_is_the_committed_generated_manifest(monkeypatch):
    """Without the fixture: the committed plant of every model is the post-D-D59 heading-free one, a recorded
    identity of exactly that plant drifts nowhere, and one of the plant before D-D59 (four observation columns wider,
    one interface revision back) is stranded."""
    monkeypatch.setattr(run_index, "_committed_plant", COMMITTED_PLANT)
    from environments.shared.plant_contract.constants import PLANT_IDENTITY_SCHEMA

    for model_id in model_ids():
        entry = COMMITTED_PLANT(model_id)
        assert entry is not None, model_id
        physics, interface = entry["physics"], entry["policy_interface"]
        assert interface["observation_schema"].endswith("-heading-free/v1"), model_id
        current = {
            "schema": PLANT_IDENTITY_SCHEMA,
            **model_id.record(),
            "physics_revision": physics["revision"],
            "physics_sha256": physics["sha256"],
            "nq": physics["nq"],
            "nv": physics["nv"],
            "nu": physics["nu"],
            "policy_interface_revision": interface["revision"],
            "policy_interface_sha256": interface["sha256"],
            "observation_dim": interface["observation_dim"],
            "action_dim": interface["action_dim"],
        }
        assert run_index.plant_drift(current, model_id) is None, model_id
        older = {**current, "policy_interface_revision": interface["revision"] - 1}
        older["observation_dim"] = interface["observation_dim"] + 4
        assert run_index.plant_drift(older, model_id).startswith(
            "it was trained on another plant of the model: policy_interface_revision"
        )
    assert COMMITTED_PLANT(TYRANNOSAURUS_REX)["policy_interface"]["observation_dim"] == 59
    # The identity the storage cell records for a new run (plant_contract.current_plant_identity, which builds the
    # environment) drifts nowhere: the fields are read from the manifest where the contract puts them.
    from environments.shared.plant_contract import current_plant_identity

    assert run_index.plant_drift(current_plant_identity(TYRANNOSAURUS_REX).to_dict(), TYRANNOSAURUS_REX) is None
    # The whole identity, as the storage cell records it and initialize_result_bundle compares it on re-entry.
    assert run_index.current_plant_record(TYRANNOSAURUS_REX) == current_plant_identity(TYRANNOSAURUS_REX).to_dict()
    assert run_index.reentry_drift(current_plant_identity(TYRANNOSAURUS_REX).to_dict(), TYRANNOSAURUS_REX) is None


def _reappear(run_dir: Path) -> None:
    """Make *run_dir*'s recorded plant (its provenance's) the current one before a change to its appearance and source
    files alone: another visual revision and digest and another source-closure digest, every field a checkpoint
    depends on unchanged."""
    path = run_dir / "provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    identity = provenance["plant_identity"]
    provenance["plant_identity"] = {
        **identity,
        "visual_revision": identity["visual_revision"] - 1,
        "visual_sha256": "sha256:" + "1" * 64,
        "source_closure_sha256": "sha256:" + "2" * 64,
    }
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_a_run_recorded_on_another_appearance_names_no_step_the_storage_cell_refuses(tmp_path):
    """A change to the plant's appearance or source files alone strands no checkpoint, but the storage cell records
    the whole identity and refuses a run whose provenance.json records another: the page says so, keeps the run's
    checkpoints usable, and names no step that re-enters it."""
    run_dir, _ = _state_run("judged_no_bundle", tmp_path / "logs")
    assert 'Next: set `MODE = "publish"`' in run_index.render_run_report(run_dir)
    _reappear(run_dir)
    summary = run_index.build_run_index(run_dir)["summary"]
    assert summary["stranded"] is None, "every field a checkpoint depends on is the current plant's"
    assert summary["reentry_refused"] == (
        "its `provenance.json` records the plant with another visual_revision, source_closure_sha256 and "
        "visual_sha256 than the current plant of the model"
    )
    page = run_index.render_run_report(run_dir)
    assert "Next: " not in page and "Stranded" not in page
    assert (
        f"**Re-entry refused:** {summary['reentry_refused']}. A checkpoint depends on none of these fields "
        "(`plant_contract.PlantIdentity.compatibility_errors`), so the run's checkpoints still load on the current plant"
    ) in page
    assert "no notebook session re-enters, resumes or publishes this run" in page
    # The storage cell's own call refuses the run, as the page says.
    with pytest.raises(result_bundle.ResultBundleError, match="run directory already belongs to a different run"):
        _provenance(run_dir, BRACHIOSAURUS_ALTITHORAX)
    # A stranded run is named stranded alone.
    _strand(run_dir, BRACHIOSAURUS_ALTITHORAX)
    summary = run_index.build_run_index(run_dir)["summary"]
    assert summary["stranded"] is not None and summary["reentry_refused"] is None


@pytest.mark.parametrize("closed", ("stranded", "re-entry refused"))
def test_a_run_no_session_re_enters_is_named_only_the_record_step_when_its_manifest_cannot_be_read(tmp_path, closed):
    """Restoring an unreadable artifact_manifest.json re-enters nothing, so it is the one step such a page names: not
    the step that lets the cells write into the run again, which none does."""
    run_dir, _ = _state_run("bundle_unreadable", tmp_path / "logs")
    (_strand if closed == "stranded" else lambda run, _: _reappear(run))(run_dir, BRACHIOSAURUS_ALTITHORAX)
    page = run_index.render_run_report(run_dir)
    assert f"{run_index.RECORD_STEP}." in page and page.count("Next: ") == 1
    assert "nothing writes into this run while its bundle's status is unknown" not in page
    assert ("**Stranded:** " if closed == "stranded" else "**Re-entry refused:** ") in page


def test_without_mujoco_the_plant_is_unknown_and_every_report_is_written(tmp_path):
    """Where the plant contract cannot be imported (its package imports MuJoCo), the current plant is unknown: no run
    reads as stranded or refused, each page says the plant cannot be read, and the script writes every report."""
    import subprocess

    logs = tmp_path / "logs"
    run_dir, _ = _state_run("post_training_cut", logs)
    model_dir = BRACHIOSAURUS_ALTITHORAX.path(logs)
    code = (
        "import json, sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'mujoco' or name.startswith('mujoco.'):\n"
        "            raise ImportError(f'blocked {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from environments.shared.model_id import ModelId\n"
        "from environments.shared.reporting import run_index\n"
        "from environments.shared.scripts import run_report\n"
        "model = ModelId('brachiosaurus_altithorax', 'anatomical')\n"
        "older = {'schema': 'mesozoic.plant-identity/v0', **model.record()}\n"
        "print(json.dumps([run_index.plant_drift(older, model), run_index.reentry_drift(older, model)]))\n"
        f"code = run_report.main(['--model-dir', {str(model_dir)!r}])\n"
        "assert 'mujoco' not in sys.modules\n"
        "sys.exit(code)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH"))))}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=REPO_ROOT, env=env
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[0]) == [None, None]
    page = (model_dir / "reports" / "ppo" / run_dir.name / "report.md").read_text(encoding="utf-8")
    assert (
        "cannot be read (configs/plant_manifest.generated.json), so this page does not say whether the run's "
        "checkpoints still load"
    ) in page
    assert "Stranded" not in page and "Re-entry refused" not in page
    assert f'Next: set `MODE = "train"` and `RUN_ID = "{run_dir.name}"` in the SB3 notebook and select Run all' in page


def test_the_certificate_and_probe_lines_come_from_the_text_reports(tmp_path, monkeypatch):
    """A six-heading certificate stage whose stage_config.json declares the impulse and hold probes: the impulse
    probe ran, the hold probe did not. The JSON is never opened."""
    from .stance_heading_helpers import HEADING_CURRICULUM

    run_dir = _run(tmp_path / "logs", TYRANNOSAURUS_REX)
    _provenance(run_dir, TYRANNOSAURUS_REX)
    stage_dir = run_dir / "01_hold"
    stage_dir.mkdir()
    curriculum = {**HEADING_CURRICULUM, "hold_probe_impulse_speeds": [1.0], "hold_probe_hold_constant": True}
    _verdict(stage_dir, TYRANNOSAURUS_REX, 1, passed=False, curriculum=curriculum)
    (stage_dir / "hold_heading_report.txt").write_text(
        "policy              robust_best_model.zip\n\n"
        "seeds clean at every heading     38 / 40   LCB95 0.7612   (>= 0.8000, min_eval_episodes 40: the statistic)\n"
        "\nthe 0 deg cell in detail:\nclean episodes  40 / 40\n\nGATE: FAIL\n  - clean_seed_lcb 0.7612 < 0.8000\n",
        encoding="utf-8",
    )
    (stage_dir / "hold_heading_report.json").write_text("not read", encoding="utf-8")
    (stage_dir / "hold_gate_probe_endurance.txt").write_text("20 s Hold diagnostic. Selected 12/12 full.")
    (stage_dir / "hold_gate_probe_impulse.txt").write_text(
        "PROBE: a lateral impulse applied to the root partway\nthrough each episode.\nmore\n", encoding="utf-8"
    )
    opened: list[str] = []
    real_read_text = Path.read_text

    def read_text(self, *args, **kwargs):
        opened.append(self.name)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    page = run_index.render_run_report(run_dir)
    assert "hold_heading_report.json" not in opened
    assert "20 s Hold diagnostic. Selected 12/12 full." in page
    assert (
        "- `hold` certificate, 01_hold/hold_heading_report.txt: GATE: FAIL; seeds clean at every heading 38 / 40 "
        "LCB95 0.7612 (>= 0.8000, min_eval_episodes 40: the statistic)"
    ) in page.replace(
        "[01_hold/hold_heading_report.txt](<01_hold/hold_heading_report.txt>)",
        "01_hold/hold_heading_report.txt",
    )
    assert "PROBE: a lateral impulse applied to the root partway through each episode." in page
    assert "declares the constant hold probe, and it holds no hold_gate_probe_constant.txt." in page
    # A command that runs as shown once <model> is set: the model, the stage, the stage's own handoff pair, the
    # probe's option and an --out-dir in reports/, outside the run.
    assert (
        "`<model>` is LOG_BASE/tyrannosaurus_rex/anatomical; the script scores the checkout's stage file with its own "
        "episode counts): `python -m environments.shared.scripts.stance_gate_report --species tyrannosaurus_rex "
        "--embodiment anatomical --stage 1 --model <model>/ppo/20261121_175147/01_hold/models/robust_best_model.zip "
        "--vecnorm <model>/ppo/20261121_175147/01_hold/models/robust_best_model_vecnorm.pkl --hold-constant "
        "--out-dir <model>/reports/ppo/20261121_175147.probes/01_hold/constant`"
    ) in page
    assert "hold_gate_probe_impulse.txt." not in page
    assert "`hold` failed its gate:\n- min_avg_reward: evidence=0.5 threshold=1.0" in page


@pytest.mark.parametrize("model_id", (TYRANNOSAURUS_REX, COMPSOGNATHUS_LONGIPES_ROBOT, ALLOSAURUS_FRAGILIS), ids=str)
def test_only_a_stage_generate_stage_artifacts_judged_expects_its_probes(tmp_path, model_id):
    """Exercise T. rex's probes and the two legacy yaw probes superseded by D-D74."""
    from environments.shared import train_base
    from environments.shared.config import load_stage_config

    from .stance_v1_helpers import legacy_hold_curriculum

    for name in ("CURRICULUM_MANAGER_JUDGED_BY", "STANCE_V2_POST_TRAINING_JUDGED_BY"):
        assert getattr(train_base, name).startswith(run_index._COMMAND_LINE_JUDGED_BY)
    assert train_base.STANCE_HEADING_POST_TRAINING_JUDGED_BY.startswith(run_index._COMMAND_LINE_JUDGED_BY)
    curriculum = load_stage_config(model_id, "hold")["curriculum_kwargs"]
    if model_id != TYRANNOSAURUS_REX:
        assert not stage_artifacts.declared_stance_probes(curriculum)
        curriculum = legacy_hold_curriculum(model_id)
    declared = stage_artifacts.declared_stance_probes(curriculum)
    assert declared
    heading = curriculum["gate_kind"] == "hold_quality_heading/v1"
    certificate = "hold_heading_report.txt" if heading else "hold_gate_report.txt"
    command_line = (
        train_base.STANCE_HEADING_POST_TRAINING_JUDGED_BY if heading else train_base.CURRICULUM_MANAGER_JUDGED_BY
    )
    for judged_by in (command_line, stage_artifacts.GATE_VERDICT_JUDGED_BY):
        run_dir = _run(tmp_path / judged_by.replace("/", "_").replace(".", "_"), model_id)
        _provenance(run_dir, model_id)
        stage_dir = run_dir / stage_dirname(model_id, "hold")
        _verdict(stage_dir, model_id, "hold", passed=True, curriculum=curriculum, judged_by=judged_by)
        (stage_dir / certificate).write_text("GATE: PASS\n", encoding="utf-8")
        index = run_index.build_run_index(run_dir)
        missing = [warning for warning in index["warnings"] if "its stage_config.json declares the " in warning]
        page = run_index.render_run_report(run_dir)
        if judged_by == command_line:
            assert missing == [] and index["summary"]["nodes"][0]["missing_probes"] == []
            assert (
                f"- `hold` probes: none, as expected: its stage_config.json declares the {', '.join(declared)} "
                f"probe(s), and the command-line curriculum that judged it ({judged_by}) rolls no probe."
            ) in page
        else:
            # One warning names every declared probe the stage lacks, with a command per probe.
            [warning] = missing
            assert index["summary"]["nodes"][0]["missing_probes"] == list(declared)
            assert f"declares the {run_index._listed(list(declared))} probe" in warning
            # One command per probe, and per cutoff of the filtered-action sweep.
            calls = len(declared) - ("filtered action" in declared)
            calls += len(stage_artifacts._probe_cutoffs(curriculum.get("hold_probe_filter_hz"), warn=False))
            assert warning.count("python -m environments.shared.scripts.stance_gate_report") == calls
            assert "rolls no probe" not in page


# ---------------------------------------------------------------------------------------------- the shared probe rule
#: A ``[curriculum]`` block's switches for all five probes.
_EVERY_PROBE = {
    "hold_probe_filter_hz": [5.0],
    "hold_probe_hold_constant": True,
    "hold_probe_release_ablation": True,
    "hold_probe_impulse_speeds": [1.0],
    "hold_probe_spawn_yaw_deg": [90.0],
}
_WRITER_LABELS = {
    "_write_filtered_action_probe": "filtered action",
    "_write_constant_hold_probe": "constant hold",
    "_write_constant_hold_ablation": "release ablation",
    "_write_impulse_probe": "impulse",
    "_write_heading_probe": "heading",
}


def _rolled(tmp_path: Path, stage_config: dict[str, Any], monkeypatch) -> tuple[str, ...]:
    """The probes ``_run_stance_probes`` gets past each writer's switch for (the first stance_report call each makes
    after it is recorded, then raised, so nothing rolls)."""
    from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
    from environments.shared.reporting import stance_report

    from .stance_heading_helpers import heading_report
    from .test_stance_gate_report import _minimal_stance_report

    reached: list[str] = []

    def record(*args, **kwargs):
        reached.append(_WRITER_LABELS[sys._getframe(1).f_code.co_name])
        raise RuntimeError("recorded, not rolled")

    for name in ("build_stance_gate_report", "constant_hold_actions", "impulse_variants", "spawn_yaw_variants"):
        monkeypatch.setattr(stance_report, name, record)
    stage_dir = tmp_path / f"stage_{len(list(tmp_path.iterdir()))}"
    stage_dir.mkdir()
    certificate = stage_config["curriculum_kwargs"].get("gate_kind") == STANCE_HEADING_GATE_KIND
    report = heading_report(stage_dir) if certificate else _minimal_stance_report()
    models = stage_dir / "models"
    models.mkdir(exist_ok=True)
    for name in ("robust_best_model.zip", "robust_best_model_vecnorm.pkl"):
        if not (models / name).exists():
            (models / name).write_bytes(b"pair")
    stage_artifacts._run_stance_probes(
        model_id=TYRANNOSAURUS_REX,
        stage=1,
        stage_config=stage_config,
        stage_dir=stage_dir,
        model_dir=models,
        report=report,
    )
    return tuple(reached)


def test_the_declared_probes_are_the_ones_the_stage_rolls(tmp_path, monkeypatch):
    """For every committed hold stage of every model and a block declaring each probe alone: the probes
    ``declared_stance_probes`` names are the ones ``_run_stance_probes`` gets past each writer's switch for."""
    from environments.shared.config import load_all_stages
    from environments.shared.curriculum.gate_schema import STANCE_GATE_KINDS

    from .stance_heading_helpers import HEADING_CURRICULUM

    configs = []
    for model_id in model_ids():
        for config in load_all_stages(model_id).values():
            if config["curriculum_kwargs"].get("gate_kind") in STANCE_GATE_KINDS:
                configs.append(config)
    switches = {
        "hold_probe_filter_hz": [5.0, "nonsense"],
        "hold_probe_hold_constant": True,
        "hold_probe_release_ablation": True,
        "hold_probe_impulse_speeds": [0.0, 1.0],
        "hold_probe_spawn_yaw_deg": [0.0, 90.0],
    }
    v1 = {"gate_kind": "hold_quality/v1", "min_eval_episodes": 40}
    configs += [{"curriculum_kwargs": {**v1, key: value}, "env_kwargs": {}} for key, value in switches.items()]
    configs += [{"curriculum_kwargs": {**v1, key: [0.0]}, "env_kwargs": {}} for key in switches]
    configs.append({"curriculum_kwargs": {**HEADING_CURRICULUM, **switches}, "env_kwargs": {}})
    seen = set()
    for config in configs:
        declared = stage_artifacts.declared_stance_probes(config["curriculum_kwargs"])
        assert _rolled(tmp_path, config, monkeypatch) == declared, config["curriculum_kwargs"]
        seen.update(declared)
    assert seen == set(stage_artifacts.STANCE_PROBE_LABELS)
    assert stage_artifacts.declared_stance_probes({"gate_kind": "reward_and_length/v1", **switches}) == ()


def test_the_runner_calls_every_writer_and_each_writers_switch_decides(tmp_path, monkeypatch):
    """``_run_stance_probes`` is training's code and stays as it was: it calls every writer, whatever the stage
    declares, and each writer's own switch decides (``declared_stance_probes`` only reads that rule back, and
    ``test_the_declared_probes_are_the_ones_the_stage_rolls`` pins that the two agree)."""
    from .test_stance_gate_report import _minimal_stance_report

    called: list[str] = []
    for name, writer_label in _WRITER_LABELS.items():
        monkeypatch.setattr(stage_artifacts, name, lambda _label=writer_label, **kwargs: called.append(_label))
    (tmp_path / "models").mkdir()
    for name in ("robust_best_model.zip", "robust_best_model_vecnorm.pkl"):
        (tmp_path / "models" / name).write_bytes(b"pair")
    curriculum = {"gate_kind": "hold_quality/v1", "min_eval_episodes": 40}
    assert stage_artifacts.declared_stance_probes(curriculum) == ()
    stage_artifacts._run_stance_probes(
        model_id=TYRANNOSAURUS_REX,
        stage=1,
        stage_config={"curriculum_kwargs": curriculum, "env_kwargs": {}},
        stage_dir=tmp_path,
        model_dir=tmp_path / "models",
        report=_minimal_stance_report(),
    )
    assert called == list(stage_artifacts.STANCE_PROBE_LABELS)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("hold_probe_filter_hz", ["5 Hz"]),
        ("hold_probe_impulse_speeds", ["1 m/s"]),
        ("hold_probe_spawn_yaw_deg", ["ninety"]),
    ),
)
def test_a_probe_value_that_is_no_number_declares_nothing_and_is_logged_at_stage_end(tmp_path, caplog, key, value):
    """A mistyped probe value (a unit inside the string) declares no probe, so the report expects none, and the
    probe's writer still logs it when the stage ends, as it did before the report read the rule."""
    from .test_stance_gate_report import _minimal_stance_report

    (tmp_path / "models").mkdir()
    for name in ("robust_best_model.zip", "robust_best_model_vecnorm.pkl"):
        (tmp_path / "models" / name).write_bytes(b"pair")
    curriculum = {"gate_kind": "hold_quality/v1", "min_eval_episodes": 40, key: value}
    assert stage_artifacts.declared_stance_probes(curriculum) == ()
    with caplog.at_level(logging.WARNING):
        stage_artifacts._run_stance_probes(
            model_id=TYRANNOSAURUS_REX,
            stage=1,
            stage_config={"curriculum_kwargs": curriculum, "env_kwargs": {}},
            stage_dir=tmp_path,
            model_dir=tmp_path / "models",
            report=_minimal_stance_report(),
        )
    assert f"{key} entry is not a number: {value[0]!r}; ignoring it" in caplog.text
    assert not list(tmp_path.glob("hold_*probe*")), "nothing is probed"


def test_the_probe_labels_are_the_runners_and_name_the_writers_files(tmp_path, monkeypatch, caplog):
    from environments.shared.reporting import stance_report

    from .test_stance_gate_report import _minimal_stance_report

    for name in _WRITER_LABELS:
        monkeypatch.setattr(stage_artifacts, name, lambda **kwargs: (_ for _ in ()).throw(RuntimeError("drift")))
    (tmp_path / "models").mkdir()
    for name in ("robust_best_model.zip", "robust_best_model_vecnorm.pkl"):
        (tmp_path / "models" / name).write_bytes(b"pair")
    with caplog.at_level(logging.WARNING):
        stage_artifacts._run_stance_probes(
            model_id=TYRANNOSAURUS_REX,
            stage=1,
            stage_config={"curriculum_kwargs": {"gate_kind": "hold_quality/v1", **_EVERY_PROBE}},
            stage_dir=tmp_path,
            model_dir=tmp_path / "models",
            report=_minimal_stance_report(),
        )
    logged = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Hold probe (")]
    assert [message.split("(")[1].split(")")[0] for message in logged] == list(stage_artifacts.STANCE_PROBE_LABELS)
    assert tuple(run_index.PROBE_REPORTS) == stage_artifacts.STANCE_PROBE_LABELS
    # Each writer's text file is the one PROBE_REPORTS names.
    for name in ("render_constant_hold_probe", "render_constant_hold_ablation"):
        monkeypatch.setattr(stance_report, name, lambda reports, **kwargs: ("text", {}))
    for name in ("render_impulse_probe", "render_heading_probe"):
        monkeypatch.setattr(stance_report, name, lambda policy, statue, **kwargs: ("text", {}))
    report = _minimal_stance_report()
    written = {
        "filtered action": stance_report.write_action_filter_sweep(
            tmp_path, [{**report, "filter_actions_hz": 5.0}], probe_episodes=1
        )["action_filter_sweep_txt"],
        "constant hold": stance_report.write_constant_hold_probe(tmp_path, [report], probe_episodes=1)[
            "constant_hold_probe_txt"
        ],
        "release ablation": stance_report.write_constant_hold_ablation(tmp_path, [report], probe_episodes=1)[
            "constant_hold_ablation_txt"
        ],
        "impulse": stance_report.write_impulse_probe(tmp_path, [report], [report], probe_episodes=1)[
            "impulse_probe_txt"
        ],
        "heading": stance_report.write_heading_probe(tmp_path, [report], [report], probe_episodes=1)[
            "heading_probe_txt"
        ],
    }
    assert {label: path.name for label, path in written.items()} == run_index.PROBE_REPORTS


# ---------------------------------------------------------------------------------------------- the script
def test_the_script_refuses_before_writing_anything(tmp_path, capsys, monkeypatch):
    logs = tmp_path / "logs"
    model_dir = COMPSOGNATHUS_LONGIPES_ROBOT.path(logs)
    not_a_run = model_dir / "ppo" / "nothing_here"
    not_a_run.mkdir(parents=True)
    with pytest.raises(run_report.RunReportError, match="is no run directory.*pass LOG_BASE/<species>/<embodiment>/"):
        run_report.write_run_report(not_a_run)
    elsewhere = _run(tmp_path / "elsewhere", COMPSOGNATHUS_LONGIPES_ROBOT)
    _provenance(elsewhere, COMPSOGNATHUS_LONGIPES_ROBOT)
    with pytest.raises(run_report.RunReportError, match="is not a run inside the model directory"):
        run_report.write_run_report(elsewhere, model_dir=model_dir)
    with pytest.raises(run_report.RunReportError, match="is a run, not a model directory: pass the run as RUN_DIR"):
        run_report.write_run_report(elsewhere, model_dir=elsewhere)
    # A directory inside a run, passed as the run: its stage directory.
    _verdict(elsewhere / "01_hold", COMPSOGNATHUS_LONGIPES_ROBOT, 1, passed=True)
    with pytest.raises(run_report.RunReportError, match="this looks like a directory inside a run: pass the run"):
        run_report.write_run_report(elsewhere / "01_hold", model_dir=model_dir)
    # A model directory inside a run: its reports/ would land in the run, whose manifest hashes every file.
    nested_model = elsewhere / "copied" / "compsognathus_longipes" / "robot"
    nested = _run(elsewhere / "copied", COMPSOGNATHUS_LONGIPES_ROBOT)
    _provenance(nested, COMPSOGNATHUS_LONGIPES_ROBOT)
    before = _files(elsewhere)
    with pytest.raises(run_report.RunReportError, match="inside the run directory"):
        run_report.write_run_report(nested, model_dir=nested_model)
    with pytest.raises(run_report.RunReportError, match="inside the run directory"):
        run_report.write_model_reports(nested_model)
    assert _files(elsewhere) == before
    assert not (model_dir / "reports").exists() and not (nested_model / "reports").exists()
    with pytest.raises(run_report.RunReportError, match="is no directory: pass --model-dir"):
        run_report.write_model_reports(model_dir / "missing")
    with pytest.raises(SystemExit, match="is no run directory"):
        run_report.main([str(not_a_run)])
    with pytest.raises(SystemExit):
        run_report.main([])
    capsys.readouterr()


def test_a_wrong_model_directory_is_refused(tmp_path, monkeypatch, capsys):
    """A run tree, a stage directory of a run without provenance.json, and a model directory inside such a run: none
    is a model directory, and reports/ there would sit inside a tree the trunk and replicate scans read, or a run."""
    logs = tmp_path / "logs"
    model_dir = VELOCIRAPTOR_MONGOLIENSIS.path(logs)
    flat, _ = _state_run("training_cut", logs)  # a Brachiosaurus flat run without provenance.json
    legacy = VELOCIRAPTOR_MONGOLIENSIS.path(logs) / "ppo_20260225_143021"
    (legacy / "stage1" / "models").mkdir(parents=True)
    (legacy / "stage1" / "stage_summary.txt").write_text("summary\n", encoding="utf-8")
    (legacy / "stage1" / "models" / "stage1_final.zip").write_bytes(b"checkpoint")
    inside = legacy / "copy" / "velociraptor_mongoliensis" / "anatomical"
    inside.mkdir(parents=True)
    run_dir = _run(logs, VELOCIRAPTOR_MONGOLIENSIS)
    _provenance(run_dir, VELOCIRAPTOR_MONGOLIENSIS)
    for wrong, message in (
        (model_dir / "ppo", "is a run tree, not a model directory: pass its parent"),
        (legacy / "stage1", "is not a model directory LOG_BASE/<species>/<embodiment>"),
        (flat / "stage1", "is not a model directory LOG_BASE/<species>/<embodiment>"),
        (inside, f"lies inside the run directory {legacy}"),
    ):
        before = _files(tmp_path)
        with pytest.raises(SystemExit, match=message):
            run_report.main(["--model-dir", str(wrong)])
        with pytest.raises(SystemExit, match=message):
            run_report.main([str(run_dir), "--model-dir", str(wrong)])
        assert _files(tmp_path) == before, wrong
    assert not list(tmp_path.rglob("reports"))
    # Relative paths are resolved: a bare run id typed inside the tree, and `--model-dir .`.
    monkeypatch.chdir(run_dir.parent)
    assert run_report.main([run_dir.name]) == 0
    assert not (run_dir.parent / "reports").exists()
    index = model_dir / "reports" / "INDEX.md"
    assert index.read_text(encoding="utf-8").startswith("# Runs of Velociraptor mongoliensis (Anatomical)\n")
    monkeypatch.chdir(model_dir)
    assert run_report.main(["--model-dir", "."]) == 0
    document = json.loads((model_dir / "reports" / "index.json").read_text(encoding="utf-8"))
    assert document["model"] == VELOCIRAPTOR_MONGOLIENSIS.record()
    assert [(row["run_id"], row["state"]) for row in document["runs"]] == [
        (legacy.name, "training_cut"),
        (run_dir.name, "empty"),
    ]
    capsys.readouterr()


def test_a_report_folder_is_replaced_whole_and_kept_when_a_build_fails(tmp_path, monkeypatch, capsys):
    logs = tmp_path / "logs"
    run_dir = _run(logs, BRACHIOSAURUS_ALTITHORAX)
    _provenance(run_dir, BRACHIOSAURUS_ALTITHORAX)
    _verdict(run_dir / "01_hold", BRACHIOSAURUS_ALTITHORAX, 1, passed=False)
    run_before = _files(run_dir)
    assert run_report.main([str(run_dir)]) == 0
    folder = BRACHIOSAURUS_ALTITHORAX.path(logs) / "reports" / "ppo" / run_dir.name
    out = capsys.readouterr().out
    assert f"written: {folder / 'report.md'}" in out and f"written: {folder.parent.parent / 'INDEX.md'}" in out
    # Nothing changed: nothing is rewritten (Drive keeps the files, and no old copy goes to its trash).
    kept = _files(folder.parent.parent)
    assert run_report.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert f"unchanged: {folder / 'report.md'}" in out and f"unchanged: {folder.parent.parent / 'INDEX.md'}" in out
    assert _files(folder.parent.parent) == kept
    # Another tool's output in the folder is carried into the rebuilt one, and named.
    (folder / "stale.txt").write_text("another tool's output", encoding="utf-8")
    (folder / "rerun").mkdir()
    (folder / "rerun" / "hold_gate_report.txt").write_text("GATE: PASS\n", encoding="utf-8")
    (folder / "report.md").write_text("an older page\n", encoding="utf-8")
    written = run_report.write_run_report(run_dir)
    assert "report" not in written.unchanged and written.kept == ["rerun", "stale.txt"]
    assert f"kept in {folder} (not written by run_report, carried into the rebuilt folder): rerun, stale.txt" in (
        capsys.readouterr().out
    )
    assert sorted(path.name for path in folder.iterdir()) == ["index.json", "report.md", "rerun", "stale.txt"]
    assert (folder / "rerun" / "hold_gate_report.txt").read_text(encoding="utf-8") == "GATE: PASS\n"
    assert (folder / "report.md").read_text(encoding="utf-8").startswith("# Run ppo/")
    kept = _files(folder)

    def fail(*args, **kwargs):
        raise RuntimeError("the build failed")

    monkeypatch.setattr(run_index, "render_run_report", fail)
    with pytest.raises(RuntimeError, match="the build failed"):
        run_report.write_run_report(run_dir)
    assert _files(folder) == kept
    monkeypatch.undo()
    (folder / "report.md").write_text("an older page\n", encoding="utf-8")
    kept = _files(folder)
    real_write_text = Path.write_text

    def fail_on_the_index(self, text, *args, **kwargs):
        if self.name == "index.json" and self.parent.name.endswith(".tmp"):
            raise OSError("disk full")
        return real_write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_the_index)
    with pytest.raises(OSError, match="disk full"):
        run_report.write_run_report(run_dir)
    assert _files(folder) == kept
    monkeypatch.undo()
    real_rename = Path.rename

    def fail_the_new_folder(self, target):
        if self.name.endswith(".tmp"):
            raise OSError("Drive went away")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_the_new_folder)
    with pytest.raises(OSError, match="Drive went away"):
        run_report.write_run_report(run_dir)
    monkeypatch.undo()
    assert _files(folder) == kept, "the old folder is put back"
    assert [path.name for path in folder.parent.iterdir()] == [run_dir.name], "no temporary is left behind"
    assert _files(run_dir) == run_before, "the run is only read"
    capsys.readouterr()


def test_a_report_folder_and_its_temporaries_survive_a_lost_runtime(tmp_path, capsys):
    """What a runtime lost mid-replace leaves (a staging folder, the old folder renamed aside, an index temporary)
    is cleared by the next build, and the old folder is put back first when the report folder is missing."""
    logs = tmp_path / "logs"
    run_dir = _run(logs, DIBOTHROSUCHUS_ELAPHROS)
    _provenance(run_dir, DIBOTHROSUCHUS_ELAPHROS)
    _verdict(run_dir / "01_hold", DIBOTHROSUCHUS_ELAPHROS, 1, passed=True)
    run_report.write_run_report(run_dir)
    folder = DIBOTHROSUCHUS_ELAPHROS.path(logs) / "reports" / "ppo" / run_dir.name
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    # Lost between renaming the old folder aside and renaming the new one in.
    folder.rename(folder.parent / f".{run_dir.name}.old-0123abcd")
    staging = folder.parent / f".{run_dir.name}.ab_c1234.tmp"
    staging.mkdir()
    (staging / "report.md").write_text("half", encoding="utf-8")
    stray = folder.parent.parent / ".INDEX.md.q1w2e3r4.tmp"
    stray.write_text("half", encoding="utf-8")
    other = folder.parent / ".another_run.ab_c1234.tmp"
    other.mkdir()
    run_report.write_run_report(run_dir)
    assert sorted(path.name for path in folder.parent.iterdir()) == [".another_run.ab_c1234.tmp", run_dir.name]
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "mine", "the old folder was put back first"
    assert not stray.exists()
    capsys.readouterr()


def test_report_folders_get_the_default_mode(tmp_path):
    previous = os.umask(0o022)
    try:
        run_dir = _run(tmp_path / "logs", COMPSOGNATHUS_LONGIPES_ROBOT)
        _provenance(run_dir, COMPSOGNATHUS_LONGIPES_ROBOT)
        written = run_report.write_run_report(run_dir)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(written["report"].parent.stat().st_mode) == 0o755
    assert stat.S_IMODE(written["report"].stat().st_mode) == 0o644
    assert stat.S_IMODE(written["model_index"].stat().st_mode) == 0o644


def test_model_mode_keeps_going_when_one_run_fails(tmp_path, monkeypatch, capsys):
    logs = tmp_path / "logs"
    model_dir = DIBOTHROSUCHUS_ELAPHROS.path(logs)
    for run_id in ("20261101_000000", "20261102_000000"):
        run_dir = _run(logs, DIBOTHROSUCHUS_ELAPHROS, run_id=run_id)
        _provenance(run_dir, DIBOTHROSUCHUS_ELAPHROS)
        _verdict(run_dir / "01_hold", DIBOTHROSUCHUS_ELAPHROS, 1, passed=True)
    assert run_report.main(["--model-dir", str(model_dir)]) == 0
    kept = _files(model_dir / "reports" / "ppo" / "20261101_000000")
    real = run_index.build_run_index

    def fail_one(run_dir, **kwargs):
        if Path(run_dir).name == "20261101_000000":
            raise ValueError("unforeseen")
        return real(run_dir, **kwargs)

    monkeypatch.setattr(run_index, "build_run_index", fail_one)
    capsys.readouterr()
    assert run_report.main(["--model-dir", str(model_dir)]) == 1
    out = capsys.readouterr().out
    assert "not written (its previous report, if any, is kept): " in out and "ValueError: unforeseen" in out
    assert "rerun `python -m environments.shared.scripts.run_report " in out
    assert f"unchanged: {model_dir / 'reports' / 'ppo' / '20261102_000000' / 'report.md'}" in out
    assert _files(model_dir / "reports" / "ppo" / "20261101_000000") == kept
    assert "| 20261101_000000 | ppo | judged_no_bundle |" in (model_dir / "reports" / "INDEX.md").read_text()


def test_a_trunk_report_not_built_yet_is_named_not_linked(tmp_path, capsys):
    logs = tmp_path / "logs"
    run_dir = _run(logs, VELOCIRAPTOR_MONGOLIENSIS, run_id="20261102_000000")
    _provenance(run_dir, VELOCIRAPTOR_MONGOLIENSIS)
    from .result_bundle_helpers import _write_ancestor_record

    _write_ancestor_record(run_dir, 1, model_id=VELOCIRAPTOR_MONGOLIENSIS)
    trunk = run_dir.parent / "trunk-run"
    written = run_report.write_run_report(run_dir)
    page = written["report"].read_text(encoding="utf-8")
    not_built = "reused from ppo/trunk-run/stage1 (its report is not built yet) |"
    assert f"| hold | — | reused (PASS) | reward_and_length/v1 | {not_built}" in page
    run_report.write_run_report(trunk)
    written = run_report.write_run_report(run_dir)
    assert "report" not in written.unchanged, "the page changed once the trunk's report was built"
    assert "reused from [ppo/trunk-run/stage1](<../trunk-run/report.md>)" in written["report"].read_text("utf-8")
    capsys.readouterr()


def test_a_run_the_index_cannot_read_is_listed_as_unreadable_with_its_error(tmp_path, monkeypatch):
    import errno

    logs = tmp_path / "logs"
    model_id = COMPSOGNATHUS_LONGIPES_ROBOT
    model_dir = model_id.path(logs)
    broken = _run(logs, model_id, run_id="20261101_000000")
    _complete_bundle(
        broken,
        algorithm="PPO",
        backend="stable-baselines3",
        dirname=lambda stage: stage_dirname(model_id, stage),
        model_id=model_id,
    )
    fine = _run(logs, model_id, run_id="20261102_000000")
    _provenance(fine, model_id)
    _verdict(fine / "01_hold", model_id, 1, passed=True)
    real = run_index.read_gate_verdict

    def drive_read_error(stage_dir):
        if broken in Path(stage_dir).parents:
            raise OSError(errno.EIO, "Input/output error")
        return real(stage_dir)

    monkeypatch.setattr(run_index, "read_gate_verdict", drive_read_error)
    rows = run_index.build_model_index(model_dir)
    assert [(row["run_id"], row["state"]) for row in rows] == [
        ("20261102_000000", "judged_no_bundle"),
        ("20261101_000000", "unreadable"),
    ]
    assert rows[1]["error"] == "OSError: [Errno 5] Input/output error"
    page = run_index.render_model_index(model_dir, rows)
    assert "2 run(s): 1 judged_no_bundle, 1 unreadable." in page
    assert [line for line in page.splitlines() if line.startswith("## ")] == ["## judged_no_bundle", "## unreadable"]
    unreadable = next(line for line in page.splitlines() if line.startswith("| 20261101_000000 | ppo | unreadable |"))
    assert unreadable.endswith("not built; the index could not read the run: OSError: [Errno 5] Input/output error |")


def test_each_record_is_read_once_and_an_index_row_reads_less(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    model_id = TYRANNOSAURUS_REX
    runs = []
    for run_id in ("20261101_000000", "20261102_000000"):
        run_dir = _run(logs, model_id, run_id=run_id)
        _provenance(run_dir, model_id)
        _verdict(run_dir / "01_hold", model_id, 1, passed=True)
        (run_dir / "01_hold" / "hold_gate_report.txt").write_text("GATE: PASS\n", encoding="utf-8")
        runs.append(run_dir)
    opened: list[str] = []
    real_read_text = Path.read_text

    def read_text(self, *args, **kwargs):
        opened.append(self.name)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    run_index.build_run_index(runs[0])
    assert opened.count("provenance.json") == 1 and opened.count("stage_config.json") == 1
    assert opened.count("hold_gate_report.txt") == 1
    opened.clear()
    run_index.build_model_index(model_id.path(logs))
    assert opened.count("provenance.json") == 2 and opened.count("hold_gate_report.txt") == 0
    # A certification-tree row reads each stage's stage_config.json once, for run_exclusions' rules (b) and (d).
    assert opened.count("stage_config.json") == 2 and opened.count("gate_verdict.json") == 2


def _unreadable_case(case: str, run_dir: Path, model_id: ModelId) -> str:
    """Make one record of the run at *run_dir* unreadable, missing or wrong; the warning the report gives."""
    stage_dir = run_dir / "01_hold"
    if case == "checkpoint deleted":
        _verdict(stage_dir, model_id, 1, passed=True)
        (stage_dir / "models" / "robust_best_model.zip").unlink()
        return (
            "01_hold/gate_verdict.json names its checkpoint 01_hold/models/robust_best_model.zip, which no longer "
            "exists (the verdict is bound to that file: re-judge the stage before reusing it)"
        )
    if case == "trunk handoff gone":
        from .result_bundle_helpers import _write_ancestor_record

        _write_ancestor_record(run_dir, 1, model_id=model_id)
        (run_dir.parent / "trunk-run" / "stage1" / "models" / "best_model.zip").unlink()
        return "ancestors/hold/ancestor.json names the trunk's model_path "
    if case == "ancestor record corrupt":
        from .result_bundle_helpers import _write_ancestor_record

        record_dir, _ = _write_ancestor_record(run_dir, 1, model_id=model_id)
        (record_dir / "ancestor.json").write_text("[]", encoding="utf-8")
        return "ancestors/hold/ancestor.json is missing or cannot be read"
    if case == "verdict corrupt":
        _verdict(stage_dir, model_id, 1, passed=True)
        (stage_dir / "gate_verdict.json").write_text("{not json", encoding="utf-8")
        return "01_hold/gate_verdict.json is not readable JSON: "
    if case == "provenance corrupt":
        (run_dir / "provenance.json").write_text("{not json", encoding="utf-8")
        return "provenance.json cannot be read, or holds no JSON object"
    if case == "provenance names no model":
        (run_dir / "provenance.json").write_text(json.dumps({"species": "nobody"}), encoding="utf-8")
        return "provenance.json names no model: "
    if case == "certificate not UTF-8":
        _verdict(stage_dir, model_id, 1, passed=True)
        (stage_dir / "hold_gate_report.txt").write_bytes(b"\xff\xfeGATE: PASS")
        return "01_hold/hold_gate_report.txt cannot be read: "
    if case == "certificate a directory":
        _verdict(stage_dir, model_id, 1, passed=True)
        (stage_dir / "hold_gate_report.txt").mkdir()
        return ""
    if case == "stage config wrong type":
        _verdict(stage_dir, model_id, 1, passed=True)
        (stage_dir / "stage_config.json").write_text("[1, 2]", encoding="utf-8")
        return ""
    if case == "trunk record corrupt":
        (run_dir / "trunk_run.json").write_text("{not json", encoding="utf-8")
        return "trunk_run.json: "
    assert case == "manifest without a file list"
    (run_dir / "artifact_manifest.json").write_text(json.dumps({"status": "partial"}), encoding="utf-8")
    return "artifact_manifest.json records no file list; its files are listed without digests"


@pytest.mark.parametrize(
    "case",
    (
        "checkpoint deleted",
        "trunk handoff gone",
        "ancestor record corrupt",
        "verdict corrupt",
        "provenance corrupt",
        "provenance names no model",
        "certificate not UTF-8",
        "certificate a directory",
        "stage config wrong type",
        "trunk record corrupt",
        "manifest without a file list",
    ),
)
def test_an_unreadable_or_missing_record_is_a_warning_and_the_report_is_written(tmp_path, case, capsys):
    model_id = BRACHIOSAURUS_ALTITHORAX
    run_dir = _run(tmp_path / "logs", model_id)
    _provenance(run_dir, model_id)
    expected = _unreadable_case(case, run_dir, model_id)
    before = _files(run_dir)
    written = run_report.write_run_report(run_dir)
    warnings = json.loads(written["index"].read_text(encoding="utf-8"))["warnings"]
    page = written["report"].read_text(encoding="utf-8")
    if expected:
        assert [warning for warning in warnings if warning.startswith(expected)], warnings
        assert f"- {expected}" in page
    if case == "verdict corrupt":
        assert "| hold | 01_hold | unreadable |" in page
        [warning] = [warning for warning in warnings if warning.startswith(expected)]
        assert str(run_dir) not in warning and warning.endswith(
            "re-judge the stage, e.g. `python -m environments.shared.scripts.backfill_gate_verdict <run>/01_hold "
            "--force` (it refuses a run whose bundle is complete)"
        )
    if case == "certificate not UTF-8":
        assert "certificate, [01_hold/hold_gate_report.txt](<" in page and "): unreadable" in page
    assert _files(run_dir) == before, "the run is only read"
    capsys.readouterr()


def _helpers_namespace(run_dir: Path, model_id: ModelId, **names: Any) -> dict[str, Any]:
    namespace: dict[str, Any] = {"RUN_DIR": run_dir, "MODEL_ID": model_id, "Path": Path, **names}
    exec_top_level_def(step_source("prepare_trainer"), "write_run_report_quietly", namespace)
    return namespace


@pytest.mark.parametrize("model_id", (TYRANNOSAURUS_REX, COMPSOGNATHUS_LONGIPES_ROBOT), ids=str)
def test_the_notebook_helper_writes_the_report_and_never_raises(tmp_path, monkeypatch, capsys, model_id):
    logs = tmp_path / "logs"
    run_dir = _run(logs, model_id)
    _provenance(run_dir, model_id)
    _verdict(run_dir / "01_hold", model_id, 1, passed=True)
    before = _files(run_dir)
    namespace = _helpers_namespace(run_dir, model_id, LOG_BASE=logs)
    namespace["write_run_report_quietly"]()
    report = model_id.path(logs) / "reports" / "ppo" / run_dir.name / "report.md"
    assert capsys.readouterr().out.splitlines() == [
        f"Run report: {report} (model index: {model_id.path(logs) / 'reports' / 'INDEX.md'})"
    ]
    # Without the storage cell's LOG_BASE, with the tool refusing, and with it raising: one warning line each.
    for names, patch in (
        ({}, None),
        ({"LOG_BASE": logs, "RUN_DIR": run_dir / "01_hold"}, None),
        ({"LOG_BASE": logs}, RuntimeError("a library without the tool")),
    ):
        namespace = _helpers_namespace(names.pop("RUN_DIR", run_dir), model_id, **names)
        if patch is not None:
            monkeypatch.setattr(
                run_report, "write_run_report", lambda *a, error=patch, **k: (_ for _ in ()).throw(error)
            )
        namespace["write_run_report_quietly"]()
        [line] = capsys.readouterr().out.splitlines()
        assert line.startswith("WARNING: the run report was not written (")
        assert line.endswith(
            "the run is unaffected. Rebuild it later with `python -m environments.shared.scripts.run_report "
            "<RUN_DIR>`, or by running the Drive summary notebook."
        )
        monkeypatch.undo()
    assert _files(run_dir) == before


@pytest.mark.parametrize("run_reports", [True, False])
def test_save_run_bundle_writes_the_report_after_the_bundle(tmp_path, capsys, run_reports):
    logs = tmp_path / "logs"
    run_dir = _run(logs, VELOCIRAPTOR_MONGOLIENSIS)
    _provenance(run_dir, VELOCIRAPTOR_MONGOLIENSIS, run_reports=run_reports)
    _verdict(run_dir / "01_hold", VELOCIRAPTOR_MONGOLIENSIS, 1, passed=True)
    order: list[str] = []
    namespace = _helpers_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, LOG_BASE=logs)
    real = namespace["write_run_report_quietly"]
    namespace.update(
        TARGET_NODE=load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).resolve("hold"),
        STAGE_CONFIGS={},
        ALGORITHM="ppo",
        SEED=42,
        HARDWARE_LABEL="local",
        N_ENVS=4,
        CHECKPOINT_SELECTION_SEED=1042,
        EVALUATION_SEED=3042,
        PUBLICATION_SEED_START=3042,
        PLANT_IDENTITY=type("Identity", (), {"to_dict": staticmethod(dict)})(),
        _ACTIVE_RUN_ID=run_dir.name,
        repo_root=None,
        discover_replicates_for_run=lambda *args, **kwargs: {},
        _lib_save_result_bundle=lambda *args, **kwargs: order.append("bundle") or {},
        write_run_report_quietly=lambda: (order.append("report"), real()),
    )
    exec_top_level_def(step_source("prepare_trainer"), "save_run_bundle", namespace)
    namespace["save_run_bundle"]([], model_id=VELOCIRAPTOR_MONGOLIENSIS)
    assert order == ["bundle", "report"]
    legacy_page = VELOCIRAPTOR_MONGOLIENSIS.path(logs) / "reports" / "ppo" / run_dir.name / "report.md"
    assert legacy_page.is_file() is not run_reports
    assert (run_dir / "reports" / "summary.md").is_file() is run_reports
    capsys.readouterr()


def test_the_verify_cell_rewrites_the_report_last():
    tree = ast.parse(step_source("verify_bundle"))
    last = tree.body[-1]
    assert isinstance(last, ast.Expr) and ast.unparse(last.value) == "write_run_report_quietly()"


def test_the_storage_cell_prints_the_first_lines_of_the_model_index(tmp_path, monkeypatch, capsys):
    from .test_run_id_rules import _run_storage, _storage_namespace

    namespace, _ = _storage_namespace(tmp_path, monkeypatch, COMPSOGNATHUS_LONGIPES_ROBOT)
    _run_storage(namespace)
    assert "Run index" not in capsys.readouterr().out
    index = COMPSOGNATHUS_LONGIPES_ROBOT.path(tmp_path / "logs") / "reports" / "INDEX.md"
    index.parent.mkdir(parents=True)
    index.write_text("\n".join(f"line {number}" for number in range(1, 16)) + "\n", encoding="utf-8")
    namespace, _ = _storage_namespace(tmp_path, monkeypatch, COMPSOGNATHUS_LONGIPES_ROBOT)
    _run_storage(namespace)
    out = capsys.readouterr().out
    assert f"Run index ({index}), first lines:\nline 1\n" in out
    assert "line 12\n... (3 more lines)" in out and "line 13" not in out
    index.write_bytes(b"\xff\xfe not UTF-8")
    namespace, _ = _storage_namespace(tmp_path, monkeypatch, COMPSOGNATHUS_LONGIPES_ROBOT)
    _run_storage(namespace)
    assert f"Run index:     {index} cannot be read (" in capsys.readouterr().out


@pytest.mark.parametrize("code", ("EACCES", "EIO"))
def test_the_storage_cell_survives_a_model_index_it_cannot_reach(tmp_path, monkeypatch, capsys, code):
    """Drive FUSE can fail a stat or a read of reports/INDEX.md with EIO, and a reports/ folder the session may not
    search fails one with EACCES: the storage cell prints one line and finishes, RUN_DIR set, so Run all goes on."""
    import errno

    from .test_run_id_rules import _run_storage, _storage_namespace

    model_id = COMPSOGNATHUS_LONGIPES_ROBOT
    index = model_id.path(tmp_path / "logs") / "reports" / "INDEX.md"
    index.parent.mkdir(parents=True)
    index.write_text("# Runs\n", encoding="utf-8")
    number = getattr(errno, code)

    def failing(real):
        def call(self, *args, **kwargs):
            if self.name == "INDEX.md":
                raise OSError(number, os.strerror(number), str(self))
            return real(self, *args, **kwargs)

        return call

    namespace, _ = _storage_namespace(tmp_path, monkeypatch, model_id)
    monkeypatch.setattr(Path, "stat", failing(Path.stat))
    monkeypatch.setattr(Path, "read_text", failing(Path.read_text))
    _run_storage(namespace)
    assert f"Run index:     {index} cannot be read ([Errno {number}] " in capsys.readouterr().out
    assert namespace["RUN_DIR"].is_dir()


# ---------------------------------------------------------------------------------------------- the Drive summary
def test_the_index_and_drive_scans_skip_archived_sweeps_but_allow_similar_run_ids(tmp_path):
    model = TYRANNOSAURUS_REX.path(tmp_path)
    name = "stage1_ppo_20260315_101500"
    current = model / "ppo" / name
    nested = model / "archive" / "ppo" / "older"
    for folder in (model / "sweeps" / name, model / name, current, nested):
        folder.mkdir(parents=True)
        (folder / "collected_results.csv").touch()
    assert run_index.discover_runs(model) == [current]
    assert run_index.discover_runs(model, max_depth=6) == [nested, current]


def test_the_drive_walker_never_enters_the_reports_tree(tmp_path, monkeypatch):
    model_dir = TYRANNOSAURUS_REX.path(tmp_path / "logs")
    run_dir = _run(tmp_path / "logs", TYRANNOSAURUS_REX)
    _provenance(run_dir, TYRANNOSAURUS_REX)
    _verdict(run_dir / "01_hold", TYRANNOSAURUS_REX, 1, passed=True)
    run_report.write_model_reports(model_dir)
    # A report folder holding what makes a run directory a run, as a hand-copied one could.
    (model_dir / "reports" / "ppo" / run_dir.name / "collected_results.csv").write_text("stage\n1\n", encoding="utf-8")
    listed: list[Path] = []
    real_iterdir = Path.iterdir

    def iterdir(self):
        listed.append(self)
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert run_index.discover_runs(model_dir, max_depth=6) == [run_dir]
    assert not [path for path in listed if (model_dir / "reports") in (path, *path.parents)]


def test_the_drive_summary_cell_rebuilds_every_models_reports_best_effort(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")
    from environments.shared import reporting

    monkeypatch.setattr(reporting, "OFFLINE_JUDGEMENTS_PATH", tmp_path / "no_ledger.csv")
    logs = tmp_path / "drive" / "logs"
    for model_id in (COMPSOGNATHUS_LONGIPES_ROBOT, BRACHIOSAURUS_ALTITHORAX):
        run_dir = _run(logs, model_id)
        _provenance(run_dir, model_id)
        _verdict(run_dir / "01_hold", model_id, 1, passed=True)
    before = _files(COMPSOGNATHUS_LONGIPES_ROBOT.path(logs) / "ppo")

    def run_cells() -> str:
        namespace = {"df": pd.DataFrame([]), "LOGS_DIR": logs, "display": lambda value: None}
        exec(compile(code_cell(DRIVE_SUMMARY, "import pandas as pd"), "summary_imports", "exec"), namespace)
        exec(compile(code_cell(DRIVE_SUMMARY, "write_runs_summary("), "summary_export", "exec"), namespace)
        return str(capsys.readouterr().out)

    out = run_cells()
    for model_id, name in (
        (COMPSOGNATHUS_LONGIPES_ROBOT, "Compsognathus longipes (Robot)"),
        (BRACHIOSAURUS_ALTITHORAX, "Brachiosaurus altithorax (Anatomical)"),
    ):
        index = model_id.path(logs) / "reports" / "INDEX.md"
        assert f"  {name} run reports: 1 written, 0 unchanged, index {index}\n" in out
        assert "| 20261121_175147 | ppo | judged_no_bundle |" in index.read_text(encoding="utf-8")
    assert _files(COMPSOGNATHUS_LONGIPES_ROBOT.path(logs) / "ppo") == before, "the runs are only read"
    real = run_report.write_model_reports

    def fail_robot(model_dir):
        if Path(model_dir).name == "robot":
            raise OSError("Drive went away")
        return real(model_dir)

    monkeypatch.setattr(run_report, "write_model_reports", fail_robot)
    out = run_cells()
    robot = COMPSOGNATHUS_LONGIPES_ROBOT.path(logs)
    assert (
        "  WARNING: Compsognathus longipes (Robot) run reports not written (OSError: Drive went away); rerun this "
        f"cell, or `python -m environments.shared.scripts.run_report --model-dir {robot}`"
    ) in out
    assert "  Brachiosaurus altithorax (Anatomical) run reports: 0 written, 1 unchanged, index " in out
    monkeypatch.undo()
    monkeypatch.setattr(reporting, "OFFLINE_JUDGEMENTS_PATH", tmp_path / "no_ledger.csv")
    # A run whose report fails is named, with its error.
    real_build = run_index.build_run_index

    def fail_the_robot_run(run_dir, **kwargs):
        if "robot" in Path(run_dir).parts:
            raise ValueError("unforeseen")
        return real_build(run_dir, **kwargs)

    monkeypatch.setattr(run_index, "build_run_index", fail_the_robot_run)
    out = run_cells()
    robot_run = robot / "ppo" / "20261121_175147"
    assert f"run reports: 0 written, 0 unchanged, index {robot / 'reports' / 'INDEX.md'}; 1 not written:\n" in out
    assert f"    {robot_run}: ValueError: unforeseen (its previous report, if any, is kept)\n" in out


def test_unreadable_row_handles_symlink_outside_model_dir(tmp_path):
    """_unreadable_row must never raise ValueError when a run symlink points outside model_dir."""
    model_dir = tmp_path / "logs" / "tyrannosaurus_rex" / "anatomical"
    (model_dir / "ppo").mkdir(parents=True)
    external = tmp_path / "external_run"
    external.mkdir()
    link = model_dir / "ppo" / "20261201_120000"
    link.symlink_to(external)

    row = run_index._unreadable_row(link, model_dir, ValueError("broken"))
    assert row["run_id"] == "20261201_120000"
    assert row["tree"] == "ppo"
    assert row["state"] == run_index.UNREADABLE
    assert "ValueError: broken" in row["error"]


def test_inventory_keeps_gate_proof_separate_from_media_and_training_history(tmp_path):
    from .test_publish_cell import _initialize_run, _judged_run

    model = VELOCIRAPTOR_MONGOLIENSIS
    run = _run(tmp_path, model)
    _initialize_run(run, model)
    _judged_run(run, model, (1, 2))
    walk = f"stages/{stage_dirname(model, 2)}"
    panel = f"{walk}/evaluation/command_tracking_panel_selected.csv"
    inventory_before = run_index.build_run_index(run)["stages"]
    assert panel in inventory_before["locomote"]["certification"]["required"]
    assert inventory_before["locomote"]["certification"]["missing"] == []
    # A misplaced copy cannot fill a hole in certification evidence.
    (run / walk / "training").mkdir(exist_ok=True)
    wrong = f"{walk}/training/command_tracking_panel_selected.csv"
    (run / panel).rename(run / wrong)
    (run / walk / "training" / "eval_episodes.csv").touch()
    written = run_report.write_run_report(run)
    index = json.loads(written["index"].read_text())
    assert {item["path"]: item["role"] for item in index["files"]}[wrong] == run_index.UNCLASSIFIED
    record = index["stages"]["locomote"]
    assert record["certification"]["missing"] == [panel]
    assert record["presentation"]["media"] == {"figures": "missing", "replays": "missing"}
    assert record["presentation"]["missing"] == [
        f"reports/{stage_dirname(model, 2)}/figures/training_history/training_history.html"
    ]
    assert f"{walk}/training/eval_episodes.csv" in record["resume"]["history"]
    page = written["report"].read_text()
    assert "## Stage inventory" in page and panel in page
    assert "| locomote | 1 missing |" in page
    # A missing media file or panel never rewrites a recorded verdict.
    assert json.loads((run / walk / "evaluation" / "gate_verdict.json").read_text())["passed"] is True


def test_inventory_pairs_only_files_of_the_same_stage_and_step_without_opening_them(tmp_path):
    from .test_publish_cell import _initialize_run

    model = VELOCIRAPTOR_MONGOLIENSIS
    run = _run(tmp_path, model)
    _initialize_run(run, model)
    folder = "stages/01_hold/checkpoints"
    checkpoints = run / folder
    checkpoints.mkdir(parents=True)
    for name in (
        "stage1_100_steps.zip",
        "stage1_vecnormalize_100_steps.pkl",
        "stage1_200_steps.zip",
        "stage1_vecnormalize_300_steps.pkl",
        "best_model.zip",
        "robust_best_model_vecnorm.pkl",
    ):
        (checkpoints / name).write_bytes(b"intentionally unreadable as a checkpoint")
    foreign = run / "stages/02_locomote/checkpoints"
    foreign.mkdir(parents=True)
    (foreign / "best_model_vecnorm.pkl").touch()
    index = run_index.build_run_index(run)
    hold = index["stages"]["hold"]
    assert hold["certification"] == {"required": [], "missing": []}
    assert hold["presentation"]["media"] == {}
    pairs = {row["checkpoint"]: row for row in hold["resume"]["pairs"]}
    assert len(pairs) == 5
    assert pairs[f"{folder}/stage1_100_steps.zip"]["missing"] == []
    assert pairs[f"{folder}/stage1_200_steps.zip"]["missing"] == [f"{folder}/stage1_vecnormalize_200_steps.pkl"]
    assert pairs[f"{folder}/stage1_300_steps.zip"]["missing"] == [f"{folder}/stage1_300_steps.zip"]
    assert pairs[f"{folder}/best_model.zip"]["missing"] == [f"{folder}/best_model_vecnorm.pkl"]
    assert pairs[f"{folder}/robust_best_model.zip"]["missing"] == [f"{folder}/robust_best_model.zip"]
    assert "1 of 5 (latest periodic step 100)" in run_index.render_run_report(run, index=index)


@pytest.mark.parametrize("tree,kind", [("ppo_screen", "screen"), ("ppo_quick_test", "quick_test")])
def test_complete_screen_and_quick_test_keep_the_panel_but_cannot_certify(tmp_path, tree, kind):
    model = VELOCIRAPTOR_MONGOLIENSIS
    run = _run(tmp_path, model, tree=tree)
    _complete_bundle(run, algorithm="PPO", backend="stable-baselines3", dirname=lambda ref: stage_dirname(model, ref))
    index = run_index.build_run_index(run)
    assert index["run_kind"] == kind
    assert index["certified"] == [] and index["replicated"] == []
    assert index["summary"]["passed"] == ["hold", "locomote"]
    for record in index["deliverables"]:
        assert record["recorded_certified"] and record["panel_passed"]
        assert record["certification_status"] == kind
        assert not record["certified"] and not record["replicated"] and record["provisional"] is None
    page = run_index.render_run_report(run, index=index)
    assert "Ineligible for certification" in page and f"| hold | PASS | yes | no | {kind} |" in page
    assert "every deliverable it records are certified" not in page


def test_provenance_cannot_overrule_a_missing_stage_in_a_complete_bundle(tmp_path):
    run, _ = _state_run("complete", tmp_path)
    path = run / "summary.json"
    record = json.loads(path.read_text())
    del record["stages"]["1"]
    path.write_text(json.dumps(record))
    index = run_index.build_run_index(run)
    assert index["certified"] == [] and index["replicated"] == []
    assert any("cannot support a certification claim" in warning for warning in index["warnings"])


def test_structured_indexes_do_not_parse_display_text(tmp_path):
    from .test_publish_cell import _initialize_run

    model = TYRANNOSAURUS_REX
    run = _run(tmp_path, model)
    _initialize_run(run, model)
    (run / "training_summary.txt").write_bytes(b"\xff")
    assert not run_index.build_run_index(run)["summary"]["summary_notes"]
    [row] = run_index.build_model_index(model.path(tmp_path))
    assert not row["summary_notes"]


def test_historical_summary_gaps_and_unchecked_pair_are_notes_only(tmp_path):
    model = TYRANNOSAURUS_REX
    run = _run(tmp_path, model)
    (run / "training_summary.txt").write_text("Stage 1: Stance\n")
    for folder, stage, stats in [
        ("01_stance", "1", "stage1_final_vecnorm"),
        ("02_recovery", "recovery", "best_model_vecnorm"),
    ]:
        directory = run / folder
        directory.mkdir()
        (directory / "stage_summary.txt").write_text(
            f"Stage: {stage}\nBest model: models/best_model.zip\nVecNormalize: models/{stats}.pkl\nVerdict: FAIL\n"
        )
    before = {p: p.read_bytes() for p in run.rglob("*.txt")}
    index = run_index.build_run_index(run)
    assert index["certified"] == [] and index["summary"]["nodes"] == []
    [row] = run_index.build_model_index(model.path(tmp_path))
    assert row["summary_notes"] == index["summary"]["summary_notes"]
    for page in (
        run_index.render_run_report(run, index=index),
        run_index.render_model_index(model.path(tmp_path), [row]),
    ):
        assert "omits stage recovery listed in 02_recovery/stage_summary.txt. That text records FAIL." in page
        assert "01_stance/stage_summary.txt lists a best policy with final normalization statistics" in page
        assert page.count("Verify both file digests before reuse") == 1
    assert {p: p.read_bytes() for p in run.rglob("*.txt")} == before


def test_an_excluded_ancestor_cannot_count_in_a_certification_tree(tmp_path):
    run, _ = _state_run("complete", tmp_path)
    record = run / "ancestors" / "recover"
    record.mkdir(parents=True)
    (record / "ancestor.json").write_text(json.dumps({"run_id": "stance6_r10LTSB_s42"}))
    index = run_index.build_run_index(run)
    assert "ancestors/recover/ancestor.json" in index["summary"]["excluded"]
    assert index["certified"] == [] and index["replicated"] == []


def test_a_different_handoff_cannot_borrow_a_published_reward_or_claim(tmp_path):
    run, _ = _state_run("complete", tmp_path)
    _verdict(run / "01_hold", COMPSOGNATHUS_LONGIPES_ROBOT, 1, passed=True)
    index = run_index.build_run_index(run)
    hold = next(row for row in index["deliverables"] if row["id"] == "hold")
    assert hold["recorded_certified"] and not hold["certified"]
    assert "selected_model_mean_reward" not in hold and hold["panel_passed"] is None
    assert any("no matching stage verdict" in warning for warning in index["warnings"])
    locomote = next(row for row in index["deliverables"] if row["id"] == "locomote")
    assert locomote["panel_passed"] and not locomote["certified"]
    assert not index["certified"]
    assert any("locomote cannot certify because hold" in warning for warning in index["warnings"])
