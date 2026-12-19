"""Exercise complete publication, interrupted transfers and fresh-worker recovery."""

import json
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from deploy.batch import gcs, parents, worker
from deploy.batch.recipe import destination
from deploy.batch.storage import run_files
from deploy.batch.tests.fake_bucket import FakeBucket
from environments.shared.reporting.media_runtime import MEDIA_STATUS_SCHEMA
from environments.shared.result_bundle import initialize_result_bundle, record_trunk_run, write_artifact_manifest
from environments.shared.scripts.run_report import write_run_report
from environments.shared.species_names import require_model_id

MODEL = require_model_id("velociraptor_mongoliensis", "anatomical")
TREE = destination(MODEL.species, "quick_test")
PREFIX = f"mesozoic-labs/logs/{TREE}/trial/"
IDENTITY = {"tree": TREE, "run_id": "trial", "seed": 42}
OPTIONS = dict(species=MODEL.species, seed=42, run_id="trial", kind="quick_test", image="unit")


def training_files(run, stage="01_hold"):
    initialize_result_bundle(run, model_id=MODEL, algorithm="ppo", seed=42, run_id=run.name)
    for name in ("tensorboard/events.out.tfevents.1", "reports/video.mp4", f"stages/{stage}/checkpoints/policy.zip"):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def complete_bundle(run, target):
    provenance = run / "provenance.json"
    provenance.write_text(json.dumps({**json.loads(provenance.read_text()), "target_deliverable": target}))
    write_artifact_manifest(run, status="complete")


def finish_training(session):
    run = session.storage.run
    if session.action == "train":
        training_files(run)
        record_trunk_run(run, trunk_dir=None, log_dir=run.parent)
        session.saved = 57_344
        session.storage.snapshot(session.saved)
    else:
        assert session.saved == 57_344 and not worker.read_bundle_status(run)
    reports = run / "reports/01_hold"
    (reports / "figures").mkdir(parents=True)
    (reports / "figures/training_curves.png").write_bytes(b"figure")
    # The shared recorder can legitimately skip a replay with no matching statistics.
    steps = {"figures": {"status": "done"}, "replays": {"status": "warned", "files": []}}
    (reports / "media_status.json").write_text(json.dumps({"schema": MEDIA_STATUS_SCHEMA, "steps": steps}))
    complete_bundle(run, "1")


def render_report(session):
    write_run_report(session.storage.run, rebuild_index=False)


def test_final_only_mirrors_failed_run_once_with_manifest_last(tmp_path, monkeypatch):
    bucket = FakeBucket()
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    run = tmp_path / TREE / "trial"

    def fail_gate(session):
        training_files(run)
        for step in (10_000, 20_000):
            (run / "tensorboard/events.out.tfevents.1").write_text(str(step))
            session.storage.snapshot(step)
            assert not bucket.data
        write_artifact_manifest(run, status="failed")
        raise RuntimeError("failed gate")

    monkeypatch.setattr(worker.WorkerSession, "run", fail_gate)
    with pytest.raises(RuntimeError, match="failed gate"):
        worker.run(bucket, None, **OPTIONS, final_only=True)
    assert bucket.data == {PREFIX + name: file.read_bytes() for name, file in run_files(run)}
    assert list(bucket.data)[-1] == PREFIX + gcs.MANIFEST
    assert list(gcs.archives(bucket, TREE)) == ["trial"]
    for resume in (True, False):
        with pytest.raises(FileExistsError):
            gcs.GCSStorage(bucket, run, IDENTITY).open(resume)


def test_resume_during_publication_does_not_retrain_or_rewrite(tmp_path, monkeypatch):
    bucket = FakeBucket()
    root = tmp_path / "original"
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)

    def interrupt(key, path):
        if bucket.list(PREFIX):
            raise SystemExit("VM lost")
        FakeBucket.upload(bucket, key, path)

    with monkeypatch.context() as patch:
        patch.setattr(worker.WorkerSession, "run", finish_training)
        patch.setattr(worker.WorkerSession, "report", render_report)
        patch.setattr(bucket, "upload", interrupt)
        with pytest.raises(SystemExit, match="VM lost"):
            worker.run(bucket, None, **OPTIONS)
    assert len(bucket.list(PREFIX)) == 1 and not gcs.archives(bucket, TREE)
    expected = {PREFIX + name: path.read_bytes() for name, path in run_files(root / TREE / "trial")}
    root = tmp_path / "fresh"
    monkeypatch.setattr(worker.WorkerSession, "run", Mock(side_effect=AssertionError("retrained")))
    worker.run(bucket, None, **OPTIONS, resume=True)
    assert {key: data for key, data in bucket.data.items() if key.startswith(PREFIX)} == expected
    assert list(bucket.data)[-1] == PREFIX + gcs.MANIFEST


@pytest.mark.parametrize("failure", ["exception", "warning", "index", "page", "media"])
def test_reporting_failure_keeps_the_last_unjudged_snapshot(tmp_path, monkeypatch, failure):
    bucket = FakeBucket()
    root = tmp_path / "original"
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    monkeypatch.setattr(worker.WorkerSession, "run", finish_training)

    def broken_report(session):
        reports = session.storage.run / "reports"
        if failure == "warning":  # Notebook report writer caught the error.
            return
        if failure == "media":
            (reports / "01_hold/figures/training_curves.png").unlink()
        render_report(session)
        if failure == "exception":
            raise RuntimeError("report failed")
        if failure == "index":
            (reports / "index.json").write_text('{"state":"complete"}')
        if failure == "page":
            (reports / "summary.md").write_text("A previous stage")

    monkeypatch.setattr(worker.WorkerSession, "report", broken_report)
    with pytest.raises((ValueError, RuntimeError), match="report"):
        worker.run(bucket, None, **OPTIONS)
    assert not bucket.list(PREFIX)
    root = tmp_path / "replacement"
    monkeypatch.setattr(worker.WorkerSession, "report", render_report)
    worker.run(bucket, None, **OPTIONS, resume=True)
    assert PREFIX + gcs.MANIFEST in bucket.data


def test_sealed_retry_refuses_an_incomplete_report(tmp_path, monkeypatch):
    bucket = FakeBucket()
    root = tmp_path / "original"
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    monkeypatch.setattr(worker.WorkerSession, "run", finish_training)

    def legacy_snapshot(session):
        session.storage.snapshot(session.saved, final=True)
        raise InterruptedError

    monkeypatch.setattr(worker.WorkerSession, "report", legacy_snapshot)
    with pytest.raises(InterruptedError):
        worker.run(bucket, None, **OPTIONS)
    root = tmp_path / "replacement"
    with pytest.raises(ValueError, match="Missing or invalid run report"):
        worker.run(bucket, None, **OPTIONS, resume=True)
    assert not bucket.list(PREFIX)


def test_sealed_retry_needs_no_second_download_of_the_parent(tmp_path):
    from environments.shared.tests.result_bundle_helpers import _write_ancestor_record

    run = tmp_path / TREE / "trial"
    training_files(run, stage="02_locomote")
    _write_ancestor_record(run, 1, model_id=MODEL)
    complete_bundle(run, "2")
    write_run_report(run, rebuild_index=False)
    config = worker.TrainingConfig(**MODEL.record(), behavior="locomote")
    worker.verify_reports(run, config, sealed=False)
    (run.parent / "trunk-run").rename(tmp_path / "offline")
    worker.verify_reports(run, config, sealed=True)


def test_recovery_omits_live_events_and_falls_back_after_corruption(tmp_path):
    bucket = FakeBucket()
    run = tmp_path / "first" / TREE / "trial"
    training_files(run)
    store = gcs.GCSStorage(bucket, run, IDENTITY)
    store.snapshot(10_000)
    with ZipFile(BytesIO(next(iter(bucket.data.values())))) as archive:
        assert "stages/01_hold/checkpoints/policy.zip" in archive.namelist()
        assert not any(name.startswith(("tensorboard/", "reports/")) for name in archive.namelist())
    write_artifact_manifest(run, status="partial")
    (run / "tensorboard/events.out.tfevents.2").write_text("active")
    store.snapshot(20_000)
    store.snapshot(30_000)
    assert len(bucket.data) == 3
    bucket.data[next(reversed(bucket.data))] = b"corrupted"
    fresh = tmp_path / "fresh" / TREE / "trial"
    replacement = gcs.GCSStorage(bucket, fresh, IDENTITY)
    with pytest.raises(FileExistsError):
        replacement.open(False)
    with pytest.raises(RuntimeError, match="original"):
        gcs.GCSStorage(bucket, fresh, {**IDENTITY, "seed": 43}).restore()
    assert replacement.restore() == (20_000, False)
    assert (fresh / "reports/video.mp4").is_file()
    assert (fresh / "tensorboard/events.out.tfevents.1").is_file()
    assert not (fresh / "tensorboard/events.out.tfevents.2").exists()


def test_retry_rejects_changed_object_even_with_original_metadata(tmp_path):
    bucket = FakeBucket()
    run = tmp_path / TREE / "trial"
    training_files(run)
    write_artifact_manifest(run, status="complete")
    store = gcs.GCSStorage(bucket, run, IDENTITY)
    key = PREFIX + "reports/video.mp4"
    bucket.upload(key, run / "reports/video.mp4")
    bucket.data[key] = b"x" * len(bucket.data[key])
    with pytest.raises(FileExistsError, match="differs"):
        store.publish()
    assert not gcs.archives(bucket, TREE)


def test_oversized_colab_import_rejected_before_transfer(tmp_path, monkeypatch):
    bucket = FakeBucket()
    tree = destination(MODEL.species, "certify")
    bucket.data[f"mesozoic-labs/imports/{tree}/trial.zip"] = b"large"
    monkeypatch.setattr(parents, "MAX_ARCHIVE_BYTES", 2)
    monkeypatch.setattr(bucket, "download", Mock(side_effect=AssertionError("downloaded")))
    with pytest.raises(ValueError, match="size"):
        parents.stage_parents(bucket, tree, tmp_path, "trial")
    with pytest.raises(FileExistsError, match="imported"):
        gcs.GCSStorage(bucket, tmp_path / "trial", {**IDENTITY, "tree": tree}).open(False)


def test_gcs_worker_uses_ambient_identity_only(monkeypatch):
    monkeypatch.delenv("MESO_DRIVE", raising=False)
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    monkeypatch.setattr("sys.argv", ["worker", "--species", MODEL.species, "--run-id", "trial", "--image", "unit"])
    client = FakeBucket()
    connect = Mock(return_value=client)
    monkeypatch.setattr(worker.Bucket, "connect", connect)
    monkeypatch.setattr(worker, "connect", Mock(side_effect=AssertionError("Drive")))
    monkeypatch.setattr(worker, "run", Mock())
    worker.main()
    connect.assert_called_once_with("test-bucket")
    assert worker.run.call_args.args == (client, None)
    assert "GCS_BUCKET" not in worker.os.environ
