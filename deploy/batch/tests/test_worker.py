from unittest.mock import Mock

import pytest

from deploy.batch import worker
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.live_progress import progress_sink


def test_upload_failure_is_fatal_to_training(monkeypatch):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    monkeypatch.setattr(session, "_save", Mock(side_effect=OSError("private error details")))
    callback = progress_sink(lambda row: session.observe("hold", row))
    with pytest.raises(SystemExit, match="Cloud checkpoint failed") as exc:
        callback({"steps": 100_000})
    assert "private" not in str(exc.value)


def test_gate_failure_still_archives_and_fails(tmp_path, monkeypatch):
    drive = FakeDrive()
    species = "velociraptor_mongoliensis"
    tree = worker.destination(species, "certify")
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)

    def failed(session):
        assert session.config.use_google_drive is False
        assert session.config.checkpoint_interval == 100_000
        run = session.storage.run
        run.mkdir(parents=True)
        (run / "verdict").write_text("failed")
        raise RuntimeError("failed gate")

    monkeypatch.setattr(worker.WorkerSession, "run", failed)
    monkeypatch.setattr(worker, "read_bundle_status", lambda path: "failed")
    verify = Mock()
    monkeypatch.setattr(worker, "verify_artifact_manifest", verify)
    with pytest.raises(RuntimeError, match="failed gate"):
        worker.run(
            drive,
            {"recovery": "backup", tree: "target"},
            species=species,
            seed=42,
            run_id="trial",
            kind="certify",
            image="unit",
        )
    verify.assert_called_once_with(tmp_path / tree / "trial")
    assert drive.data[drive.child(drive.child("target", "trial"), "verdict")] == b"failed"


@pytest.mark.parametrize("run_id", ["../test", "/absolute", "", "with space"])
def test_refuse_unsafe_run_path(run_id):
    with pytest.raises(ValueError, match="run ID"):
        worker.run(None, {}, species="test", seed=42, run_id=run_id, kind="certify", image="unit")


def test_recover_certificate_requires_parent_before_storage():
    with pytest.raises(ValueError, match="prerequisite"):
        worker.run(
            None,
            None,
            species="tyrannosaurus_rex",
            behavior="recover",
            trunk_from="",
            seed=42,
            run_id="trial",
            kind="certify",
            image="offline",
        )


def test_last_periodic_save_waits_for_the_final_pair(monkeypatch):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.plan = [Mock(id="hold", budget=50_000)]
    session.saved_stage = "hold"
    session.saved = 40_000
    session.storage = Mock()
    session.observe("hold", {"steps": 50_000})
    session.storage.snapshot.assert_not_called()
    monkeypatch.setattr(worker, "checkpoint_pair_problem", lambda *args: None)
    session.observe("hold", {"steps": 57_344, "latest_checkpoint": "stage1_final.zip"})
    session.storage.snapshot.assert_called_once_with(57_344)


def test_expired_drive_access_stops_before_training(monkeypatch, capsys):
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    monkeypatch.setenv("MESO_DRIVE", '{"targets": {}, "oauth": {}}')
    monkeypatch.setattr(
        "sys.argv", ["worker", "--species", "velociraptor_mongoliensis", "--run-id", "test", "--image", "offline"]
    )
    monkeypatch.setattr(worker, "connect", Mock(side_effect=worker.GoogleAuthError("private details")))
    train = Mock()
    monkeypatch.setattr(worker, "run", train)
    with pytest.raises(SystemExit, match="Check authorization") as error:
        worker.main()
    train.assert_not_called()
    assert "MESO_DRIVE" not in worker.os.environ
    assert "private details" not in str(error.value) + str(capsys.readouterr())


@pytest.mark.parametrize("stage", ["recover", "locomote", "follow_direction"])
def test_new_stage_starts_its_own_checkpoint_cadence(tmp_path, stage, monkeypatch):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.model_id = worker.require_model_id("velociraptor_mongoliensis", "anatomical")
    session.plan = [Mock(id=stage, budget=50_000)]
    session.config = Mock(checkpoint_interval=10_000)
    session.storage = Mock(run=tmp_path)
    session.saved_stage = "hold"
    session.saved = 50_000
    lookup = Mock(return_value=((10_000, None, None), []))
    monkeypatch.setattr(worker, "newest_intact_periodic_pair", lookup)
    session.observe(stage, {"steps": 10_000})
    assert session.saved_stage == stage
    assert lookup.call_args.args[1] == ("stage2" if stage == "locomote" else stage)
    session.storage.snapshot.assert_called_once_with(10_000)


def test_resume_keeps_original_auto_selection(tmp_path, monkeypatch):
    from environments.shared.result_bundle import record_trunk_run

    drive = FakeDrive()
    species = "velociraptor_mongoliensis"
    tree = worker.destination(species, "certify")
    options = dict(species=species, behavior="follow", seed=42, run_id="trial", kind="certify", image="unit")
    stage = Mock()
    monkeypatch.setattr(worker, "stage_parents", stage)
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    targets = {"recovery": "backup", tree: "certified"}

    def interrupt(session):
        run = session.storage.run
        if session.action == "train":
            run.mkdir(parents=True)
            record_trunk_run(run, trunk_dir=run.parent / "walk-run", log_dir=run.parent)
            session.storage.snapshot(100_000)
        else:
            assert session.saved == 100_000 and session.saved_stage == "follow_direction"
            assert session.config.trunk_from == "walk-run"
        raise InterruptedError

    monkeypatch.setattr(worker.WorkerSession, "run", interrupt)
    for resume in (False, True):
        root = tmp_path / str(resume)
        with pytest.raises(InterruptedError):
            worker.run(drive, targets, **options, resume=resume)
        stage.assert_called_with(drive, "certified", root / tree, "walk-run" if resume else "auto")
    root = tmp_path / "changed"
    for changes in ({"behavior": "locomote"}, {"trunk_from": "other"}):
        with pytest.raises(RuntimeError, match="original"):
            worker.run(drive, targets, **{**options, **changes}, resume=True)
    assert not drive.list("certified")


def test_intermediate_quick_test_bundle_is_not_published(tmp_path, monkeypatch):
    session = Mock(model_id=worker.require_model_id("velociraptor_mongoliensis", "anatomical"))
    session.config.behavior = "follow_direction"
    monkeypatch.setattr(worker, "read_bundle_status", lambda _: "partial")
    read = Mock(side_effect=[{"passed": True}, None, None, {"passed": True}, {"passed": False}])
    monkeypatch.setattr(worker, "read_gate_verdict", read)
    assert worker._finished(session, tmp_path) is None
    assert worker._finished(session, tmp_path) == "partial"
