"""Offline integration drill with real PPO and two independent local run directories."""

import json
import os
from pathlib import Path

import pytest

from deploy.batch import worker
from deploy.batch.gcs import GCSStorage
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.curriculum.checkpoints import newest_intact_periodic_pair
from environments.shared.file_io import sha256_file
from environments.shared.run_layout import stage_file
from notebook_support.sb3 import curriculum, session


class Interrupted(BaseException):
    """Simulate loss of the worker between training steps."""


@pytest.mark.skipif(os.getenv("MESO_RECOVERY_DRILL") != "1", reason="trains 30k PPO steps")
@pytest.mark.parametrize("backend,store", [(FakeDrive, worker.Storage), (FakeBucket, GCSStorage)])
def test_continue_from_second_save(tmp_path, monkeypatch, backend, store):
    species = "velociraptor_mongoliensis"
    tree = worker.destination(species, "quick_test")
    # With no certified parents, the quick test begins at Hold. After a
    # restart the worker must resume Hold even though the target is Follow.
    client = backend()
    targets = None
    if isinstance(client, FakeDrive):
        targets = {"recovery": "backup", tree: "target", worker.destination(species, "certify"): "full"}
    saved = []
    snapshot = store.snapshot

    def stop_after_save(storage, step):
        snapshot(storage, step)
        saved.append(step)
        if len(saved) >= 2:
            raise Interrupted

    # Baseline evaluation runs separately in the image smoke test.
    monkeypatch.setattr(session.TrainingSession, "baseline", lambda self: setattr(self, "_phase", "baseline"))
    monkeypatch.setattr(store, "snapshot", stop_after_save)
    monkeypatch.setattr(curriculum, "log_directory", lambda *args, **kwargs: root)
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)

    for resume in (False, True):
        root = tmp_path / ("replacement" if resume else "first")
        with pytest.raises(Interrupted):
            worker.run(
                client,
                targets,
                species=species,
                behavior="follow_direction",
                seed=42,
                run_id="test-recovery",
                kind="quick_test",
                image="offline",
                resume=resume,
            )
        stage = root / tree / "test-recovery/stages/01_hold"
        pair, _ = newest_intact_periodic_pair(stage / "checkpoints", "stage1")
        assert pair and pair[0] == saved[-1]
        if not resume:
            assert saved == [10_000, 20_000]
            digest = sha256_file(pair[1])
        else:
            assert saved == [10_000, 20_000, 30_000]
            record = json.loads(stage_file(stage, "stage_config.json").read_text())
            (continued,) = record["run"]["resume_sessions"]
            assert continued["resume_checkpoint_sha256"] == digest
            assert Path(continued["resume_load_path"]).is_relative_to(root)
            assert continued["timesteps"] == 30_000
    # Unsealed checkpoints must stay out of notebook results.
    assert not client.list("target" if targets else "mesozoic-labs/logs/")
    if isinstance(client, FakeBucket):
        assert client.list(f"mesozoic-labs/recovery/{tree}/test-recovery/")
