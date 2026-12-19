"""The managed trainer must find both handoffs on a fresh Follow Direction worker."""

import pytest

from deploy.batch.parents import stage_parents, stage_replicates
from deploy.batch.storage import Storage
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared import task_fingerprint
from environments.shared.ancestors import find_certified_ancestor, record_ancestor, select_trunk
from environments.shared.replication import discover_replicates_for_run
from environments.shared.reporting.stance_report import write_stance_heading_report
from environments.shared.result_bundle import initialize_result_bundle, write_artifact_manifest
from environments.shared.run_layout import RunLayout, stage_file
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname
from environments.shared.tests.ancestors_helpers import (
    LOCOMOTION_CURRICULUM,
    LOCOMOTION_TASK,
    build_trunk_run,
    trunk_plant,
)
from environments.shared.tests.ancestors_helpers import TYRANNOSAURUS_REX as MODEL
from environments.shared.tests.stance_heading_helpers import HEADING_CURRICULUM, heading_report, heading_trunk_run
from environments.shared.tests.stance_v2_helpers import TASK_SHA256


def archive(drive, run, fixture, *, seed=1, parent=None):
    # Place the shared flat checkpoint fixture in the managed run layout.
    initialize_result_bundle(run, model_id=MODEL, algorithm="ppo", seed=seed, run_id=run.name)
    if parent is not None:
        record_ancestor(run, parent)
    stage = RunLayout(run).stages_dir / fixture.name
    for item in fixture.iterdir():
        destination = stage_file(stage, item.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        item.rename(destination)
    write_artifact_manifest(run, status="complete")
    store = Storage(drive, "backup", "target", run, {})
    store.open(False)
    store.publish()


@pytest.mark.parametrize("trunk", ["auto", "walk-run"])
def test_follow_direction_restores_a_two_run_chain(tmp_path, monkeypatch, trunk):
    drive = FakeDrive()
    original = tmp_path / "original"
    hold, walk = original / "hold-run", original / "walk-run"
    manifest = load_stage_manifest(MODEL)
    fixture = heading_trunk_run(tmp_path / "fixtures")
    write_stance_heading_report(fixture, heading_report(fixture))
    archive(drive, hold, fixture)
    parent = find_certified_ancestor(
        hold,
        model_id=MODEL,
        entry=manifest.by_id("hold"),
        current_task_sha256=TASK_SHA256,
        current_gate_config=HEADING_CURRICULUM,
        plant_identity=trunk_plant(),
    )
    fixture = build_trunk_run(
        tmp_path / "fixtures",
        stage_dirname=stage_dirname(MODEL, 2),
        stage=2,
        stage_id="locomote",
        curriculum=LOCOMOTION_CURRICULUM,
        task_sha256=LOCOMOTION_TASK,
        lineage={"load_mode": "initialize_next_stage", "parent_checkpoint_sha256": parent.model_sha256},
    )
    archive(drive, walk, fixture, parent=parent)
    original.rename(tmp_path / "offline")  # No access to the original absolute paths.

    root = tmp_path / "fresh" / "ppo"
    stage_parents(drive, "target", root, trunk)
    # Match the shared synthetic tasks while retaining the real ancestry, gate and hash checks.
    tasks = {1: TASK_SHA256, 2: LOCOMOTION_TASK}
    monkeypatch.setattr(
        task_fingerprint, "derive_stage_task_fingerprint", lambda **kw: {"task_sha256": tasks[kw["stage"]]}
    )
    selection = select_trunk(
        root,
        model_id=MODEL,
        chain=manifest.chain_for("follow_direction"),
        stage_configs={1: {"curriculum_kwargs": HEADING_CURRICULUM}, 2: {"curriculum_kwargs": LOCOMOTION_CURRICULUM}},
        plant_identity=trunk_plant(),
        algorithm="ppo",
    )
    assert selection.run_dir == root / walk.name, selection.describe()
    assert [node.source_run_dir for node in selection.selected.covered] == [root / hold.name, root / walk.name]
    records = tmp_path / "records" / "ppo"
    stage_replicates(drive, "target", records)
    assert sorted(path.name for path in records.iterdir()) == [hold.name, walk.name]
    assert not list(records.rglob("*.zip"))


@pytest.mark.parametrize("problem", ["missing", "duplicate", "foreign", "changed", "unsafe", "renamed"])
def test_bad_archive_never_becomes_a_local_parent(tmp_path, problem):
    drive = FakeDrive()
    run = tmp_path / "original" / "hold-run"
    archive(drive, run, heading_trunk_run(tmp_path / "fixtures"))
    folder = drive.child("target", run.name)
    if problem == "missing":
        drive.trash(folder)
    elif problem == "duplicate":
        drive.mkdir("target", run.name)
    elif problem == "foreign":
        drive.entries[folder].pop("appProperties")
    elif problem == "changed":
        drive.data[drive.child(folder, "provenance.json")] = b"changed"
    elif problem == "unsafe":
        drive.mkdir(folder, "../outside")
    else:
        drive.entries[folder]["name"] = "other"
    root = tmp_path / "fresh"
    with pytest.raises(ValueError):
        stage_parents(drive, "target", root, "other" if problem == "renamed" else run.name)
    assert not list(root.iterdir())


def test_skip_bad_sibling_and_exclude_reports(tmp_path):
    drive = FakeDrive()
    run = tmp_path / "original" / "parent"
    archive(drive, run, heading_trunk_run(tmp_path / "fixtures"))
    drive.mkdir(drive.child("target", run.name), "reports")
    drive.mkdir("target", "invalid")
    drive.mkdir("target", "duplicate")
    drive.mkdir("target", "duplicate")
    root = tmp_path / "fresh"
    stage_parents(drive, "target", root, "auto")
    assert list(root.iterdir()) == [root / run.name]
    assert not (root / run.name / "reports").exists()


def test_replicate_discovery_uses_drive_metadata_without_downloading_weights(tmp_path, monkeypatch):
    drive = FakeDrive()
    recipe = {"algorithm": "PPO", "hyperparameters": {"learning_rate": 3e-4, "n_steps": 2048}}
    sibling = build_trunk_run(tmp_path / "fixtures", seed=43, **recipe)
    archive(drive, tmp_path / "original" / "seed-43", sibling, seed=43)

    download = drive.download

    def metadata_only(item, path):
        assert not drive.entries[item]["name"].endswith((".zip", ".pkl"))
        download(item, path)

    monkeypatch.setattr(drive, "download", metadata_only)
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    stage_replicates(drive, "target", root)
    current = root / "seed-42"
    build_trunk_run(current, seed=42, **recipe)
    assert discover_replicates_for_run(current, model_id=MODEL, plant_identity=trunk_plant()) == {
        "1": [{"run_id": "seed-43", "training_seed": 43}]
    }
