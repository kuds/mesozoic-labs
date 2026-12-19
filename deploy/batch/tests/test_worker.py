from unittest.mock import Mock

import pytest

from deploy.batch import worker
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.live_progress import progress_sink


def test_upload_failure_is_fatal_to_training(monkeypatch):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    monkeypatch.setattr(session, "_save", Mock(side_effect=OSError("private error details")))
    callback = progress_sink(lambda row: session.observe("hold", row))
    with pytest.raises(SystemExit, match="Drive checkpoint failed") as exc:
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


def test_last_periodic_save_waits_for_the_final_pair(monkeypatch):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.plan = [Mock(id="hold", budget=50_000)]
    session.saved = 40_000
    session.storage = Mock()
    session.observe("hold", {"steps": 50_000})
    session.storage.snapshot.assert_not_called()
    monkeypatch.setattr(worker, "checkpoint_pair_problem", lambda *args: None)
    session.observe("hold", {"steps": 57_344, "latest_checkpoint": "stage1_final.zip"})
    session.storage.snapshot.assert_called_once_with(57_344)


def test_expired_drive_access_stops_before_training(monkeypatch, capsys):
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
