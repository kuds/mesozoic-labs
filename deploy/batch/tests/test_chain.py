"""Fresh workers restore the exact certified prerequisites from sealed archives."""

import gzip
from pathlib import Path

import pytest

from deploy.batch import worker
from deploy.batch.colab import export_run
from deploy.batch.gcs import GCSStorage
from deploy.batch.parents import _record_path, stage_parents, stage_replicates
from deploy.batch.recipe import destination
from deploy.batch.storage import Storage
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared import task_fingerprint
from environments.shared.ancestors import find_certified_ancestor, record_ancestor, select_trunk
from environments.shared.curriculum.gate_resolver import build_gate_resolution, write_gate_resolution
from environments.shared.replication import discover_replicates_for_run
from environments.shared.reporting.stance_report import write_stance_heading_report
from environments.shared.result_bundle import initialize_result_bundle, record_trunk_run, write_artifact_manifest
from environments.shared.run_layout import GATE_RESOLUTION_FILENAME, RECOVERY_REFERENCE_FILENAME, RunLayout, stage_file
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname
from environments.shared.tests.ancestors_helpers import (
    LOCOMOTION_CURRICULUM,
    LOCOMOTION_TASK,
    build_trunk_run,
    trunk_plant,
)
from environments.shared.tests.ancestors_helpers import TYRANNOSAURUS_REX as MODEL
from environments.shared.tests.recovery_panel_helpers import recovery_panel, synthetic_judge
from environments.shared.tests.stance_heading_helpers import HEADING_CURRICULUM, heading_report, heading_trunk_run
from environments.shared.tests.stance_v2_helpers import TASK_SHA256

TREE = destination(MODEL.species, "certify")
BACKENDS = [(FakeDrive, "target"), (FakeBucket, TREE)]


def archive(client, run, fixture, *, seed=1, parent=None, export_dir=None, status="complete"):
    # Place the shared flat checkpoint fixture in the managed run layout.
    initialize_result_bundle(run, model_id=MODEL, algorithm="ppo", seed=seed, run_id=run.name)
    if parent is not None:
        record_ancestor(run, parent)
    stage = RunLayout(run).stages_dir / fixture.name
    for item in fixture.iterdir():
        target = stage_file(stage, item.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        item.rename(target)
    write_artifact_manifest(run, status=status)
    if export_dir:
        path = export_run(run, export_dir)
        if isinstance(client, FakeBucket):
            client.data[f"mesozoic-labs/imports/{TREE}/{path.name}"] = path.read_bytes()
            return
        file_id = client.upload("exports", path.name, path)
        entry = client.entries[file_id]
        entry.pop("appProperties")  # Colab created this file outside the Batch app.
        client.colab_runs.setdefault("target", {})[run.name] = {"id": file_id, "sha256": entry["sha256Checksum"]}
        return
    if isinstance(client, FakeBucket):
        store = GCSStorage(client, run, {"tree": TREE, "run_id": run.name})
    else:
        store = Storage(client, "backup", "target", run, {})
    store.open(False)
    store.publish()


def _two_run_chain(client, tmp_path, colab_runs, hold_status="complete"):
    original = MODEL.path(tmp_path / "original") / "ppo"
    exports = tmp_path / "exports"
    hold, walk = original / "hold-run", original / "walk-run"
    manifest = load_stage_manifest(MODEL)
    fixture = heading_trunk_run(tmp_path / "fixtures")
    write_stance_heading_report(fixture, heading_report(fixture))
    archive(client, hold, fixture, export_dir=exports if hold.name in colab_runs else None, status=hold_status)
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
    archive(client, walk, fixture, parent=parent, export_dir=exports if walk.name in colab_runs else None)
    original.rename(tmp_path / "offline")  # No access to the original absolute paths.
    return hold, walk, manifest


@pytest.mark.parametrize("backend,target", BACKENDS)
@pytest.mark.parametrize("trunk", ["auto", "walk-run"])
@pytest.mark.parametrize(
    "colab_runs,hold_status",
    [
        ((), "complete"),
        (("hold-run",), "partial"),  # A certified Hold stays eligible if a later stage stopped.
        (("walk-run",), "complete"),
        (("hold-run", "walk-run"), "complete"),
    ],
)
def test_follow_direction_restores_a_two_run_chain(
    tmp_path, monkeypatch, backend, target, trunk, colab_runs, hold_status
):
    client = backend()
    hold, walk, manifest = _two_run_chain(client, tmp_path, colab_runs, hold_status)
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    stage_parents(client, target, root, trunk)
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
    records = MODEL.path(tmp_path / "records") / "ppo"
    stage_replicates(client, target, records)
    assert sorted(path.name for path in records.iterdir()) == [hold.name, walk.name]
    assert not list(records.rglob("*.zip"))


@pytest.mark.parametrize("backend,target", BACKENDS)
@pytest.mark.parametrize("colab", [False, True])
def test_recover_restores_hold_and_frozen_gate_on_replacement(tmp_path, monkeypatch, backend, target, colab):
    client = backend()
    hold = tmp_path / "original" / TREE / "hold-run"
    fixture = heading_trunk_run(tmp_path / "fixtures")
    write_stance_heading_report(fixture, heading_report(fixture))
    archive(client, hold, fixture, export_dir=tmp_path / "exports" if colab else None)
    original = client.data.copy()
    reference = gzip.compress(b'{"source":"hold-run"}', mtime=0)
    targets = {"recovery": "backup", TREE: target} if isinstance(client, FakeDrive) else None

    def interrupt(session):
        run = session.storage.run
        parent = find_certified_ancestor(
            run.parent / hold.name,
            model_id=MODEL,
            entry=load_stage_manifest(MODEL).by_id("hold"),
            current_task_sha256=TASK_SHA256,
            current_gate_config=HEADING_CURRICULUM,
            plant_identity=trunk_plant(),
        )
        initialize_result_bundle(run, model_id=MODEL, algorithm="ppo", seed=session.config.seed, run_id=run.name)
        stage = RunLayout(run).stages_dir / stage_dirname(MODEL, "recover")
        gate = stage_file(stage, GATE_RESOLUTION_FILENAME)
        measurement = stage_file(stage, RECOVERY_REFERENCE_FILENAME)
        checkpoint = stage_file(stage, "models") / "recover_50000_steps.zip"
        if session.action == "train":
            assert session.config.trunk_from == "auto"
            record_trunk_run(run, trunk_dir=parent.source_run_dir, log_dir=run.parent)
            record_ancestor(run, parent)
            gate.parent.mkdir(parents=True, exist_ok=True)
            gate.write_text('{"frozen": true}')
            measurement.write_bytes(reference)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"periodic")
            session.storage.snapshot(50_000)
        else:
            assert session.saved == 50_000 and session.saved_stage == "recover"
            assert session.config.trunk_from == hold.name
            assert checkpoint.read_bytes() == b"periodic"
            assert measurement.read_bytes() == reference
            assert gate.read_text() == '{"frozen": true}'
        raise InterruptedError

    monkeypatch.setattr(worker.WorkerSession, "run", interrupt)
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    for resume in (False, True):
        root = tmp_path / ("replacement" if resume else "first")
        with pytest.raises(InterruptedError):
            worker.run(
                client,
                targets,
                species=MODEL.species,
                behavior="recover",
                seed=42,
                kind="certify",
                run_id="trial",
                image="offline",
                resume=resume,
                checkpoint_every=50_000,
            )
    assert original.items() <= client.data.items()


def test_colab_locomotion_requires_separately_authorized_hold(tmp_path):
    drive = FakeDrive()
    hold, walk, _ = _two_run_chain(drive, tmp_path, ("hold-run", "walk-run"))
    del drive.colab_runs["target"][hold.name]
    with pytest.raises(ValueError, match=hold.name):
        stage_parents(drive, "target", MODEL.path(tmp_path / "fresh") / "ppo", walk.name)


@pytest.mark.parametrize("problem", ["duplicate", "unsealed", "changed", "collision", "unsafe"])
def test_incomplete_or_ambiguous_gcs_run_is_never_a_parent(tmp_path, problem):
    bucket = FakeBucket()
    run = MODEL.path(tmp_path / "original") / "ppo" / "hold-run"
    archive(bucket, run, heading_trunk_run(tmp_path / "fixtures"))
    prefix = f"mesozoic-labs/logs/{TREE}/{run.name}"
    if problem == "duplicate":
        bucket.data[f"mesozoic-labs/imports/{TREE}/{run.name}.zip"] = export_run(run, tmp_path / "exports").read_bytes()
    elif problem == "unsealed":
        del bucket.data[f"{prefix}/{RunLayout(run).manifest_path.relative_to(run)}"]
    elif problem == "collision":
        bucket.data[f"{prefix}/stages"] = b"file"
    elif problem == "unsafe":
        bucket.data[f"{prefix}/../bad"] = b"escape"
    else:
        bucket.data[f"{prefix}/provenance.json"] += b"changed"
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    with pytest.raises(ValueError):
        stage_parents(bucket, TREE, root, run.name)
    stage_parents(bucket, TREE, root, "auto")
    stage_replicates(bucket, TREE, root)
    assert not list(root.iterdir())


@pytest.mark.parametrize("problem", ["duplicate", "changed", "other-species", "quick-test"])
def test_colab_pin_must_be_unique_unchanged_and_match_the_tree(tmp_path, problem):
    drive = FakeDrive()
    run = MODEL.path(tmp_path / "original") / "ppo" / "hold-run"
    archive(drive, run, heading_trunk_run(tmp_path / "fixtures"), export_dir=tmp_path / "exports")
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    if problem == "duplicate":
        drive.mkdir("target", run.name)
    elif problem == "changed":
        drive.data[drive.colab_runs["target"][run.name]["id"]] += b"changed"
    elif problem == "other-species":
        root = tmp_path / "fresh" / "velociraptor_mongoliensis" / "anatomical" / "ppo"
    else:
        root = root.with_name("ppo_quick_test")
    with pytest.raises(ValueError):
        stage_parents(drive, "target", root, run.name)
    assert not (root / run.name).exists()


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


@pytest.mark.parametrize(
    "parent", ["01_hold/config", "recover/config", "02_recover/evaluation", "02_recover/config/config"]
)
def test_replicate_resolution_is_scoped_to_recover_config(parent):
    for name in (GATE_RESOLUTION_FILENAME, RECOVERY_REFERENCE_FILENAME):
        assert not _record_path(Path("stages") / parent / name)


@pytest.mark.parametrize("backend,target", BACKENDS)
@pytest.mark.parametrize("ref", [1, "recover"])
def test_replicate_discovery_stages_only_sibling_records(tmp_path, monkeypatch, backend, target, ref):
    client = backend()
    recipe = {"algorithm": "PPO", "hyperparameters": {"learning_rate": 3e-4, "n_steps": 2048}}

    def trained(run, seed):
        if ref == 1:
            return build_trunk_run(run, seed=seed, **recipe)
        judge = synthetic_judge(TASK_SHA256)
        monkeypatch.setattr("environments.shared.recovery_calibration.load_recovery_calibration", lambda _: judge)
        resolution = build_gate_resolution(
            task_fingerprint={**MODEL.record(), "task_sha256": TASK_SHA256},
            thresholds=judge.thresholds,
            null_evidence={name: recovery_panel([False] * 40, controller_id=name) for name in ("zero_action", "brace")},
            panel_seed_start=3042,
            evaluation_spec=judge.evaluation_spec(),
        )
        stage = build_trunk_run(
            run,
            stage_dirname=stage_dirname(MODEL, ref),
            stage=ref,
            stage_id=ref,
            seed=seed,
            curriculum=resolution["capability_spec"],
            task_sha256=TASK_SHA256,
            **recipe,
        )
        write_gate_resolution(stage, resolution)
        (stage / RECOVERY_REFERENCE_FILENAME).write_bytes(b"raw samples")
        return stage

    sibling = trained(tmp_path / "fixtures", 43)
    archive(client, MODEL.path(tmp_path / "original") / "ppo" / "seed-43", sibling, seed=43)

    download = client.download

    def metadata_only(item, path):
        entry = client.entries[item] if isinstance(client, FakeDrive) else item
        assert not entry["name"].endswith((".zip", ".pkl"))
        download(item, path)

    monkeypatch.setattr(client, "download", metadata_only)
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    stage_replicates(client, target, root)
    assert not list(root.rglob("*.zip"))
    if ref == "recover":
        (reference,) = root.rglob(RECOVERY_REFERENCE_FILENAME)
        assert reference.read_bytes() == b"raw samples"
    current = root / "seed-42"
    trained(current, 42)
    assert discover_replicates_for_run(current, model_id=MODEL, plant_identity=trunk_plant()) == {
        str(ref): [{"run_id": "seed-43", "training_seed": 43}]
    }
