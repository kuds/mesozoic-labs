"""A marine recovery point is a single policy until the final report is ready."""

import pytest

from deploy.batch.gcs import GCSStorage
from deploy.batch.storage import Storage, run_files
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive

TREE = "marine/keuppia_levante/hold"
SUMMARY = "reports/summary.json"


@pytest.mark.parametrize("backend", [FakeBucket, FakeDrive])
def test_periodic_swimmer_recovery_only_copies_latest_policy(tmp_path, backend):
    client = backend()

    def store(vm):
        run = tmp_path / vm / TREE / "test"
        identity = {"tree": TREE, "seed": 42}
        if isinstance(client, FakeBucket):
            return GCSStorage(client, run, identity, marker=SUMMARY)
        return Storage(client, "recovery", "target", run, identity)

    first = store("first")
    first.open(False)
    (first.run / "checkpoints").mkdir(parents=True)
    (first.run / "learning.csv").write_text("changing")
    for step in (16384, 32768):
        policy = f"checkpoints/hold-{step}.zip"
        (first.run / policy).write_text(policy)
        first.snapshot(step, checkpoint=policy)
    fresh = store("fresh")
    fresh.open(True)
    assert fresh.restore() == (32768, False)
    assert {name: file.read_text() for name, file in run_files(fresh.run)} == {policy: policy}

    with pytest.raises(ValueError):
        first.snapshot(32768, final=True, checkpoint=policy)
    (first.run / "reports").mkdir()
    (first.run / SUMMARY).write_text("{}")
    first.snapshot(33000, final=True)
    retry = store("retry")
    retry.open(True)
    assert retry.restore() == (33000, True)
    assert {name for name, _ in run_files(retry.run)} == {name for name, _ in run_files(first.run)}
    retry.publish()
    if isinstance(client, FakeBucket):
        assert list(client.data)[-1] == retry.prefix + SUMMARY
    with pytest.raises(FileExistsError):
        store("duplicate").open(True)


def test_snapshot_does_not_read_files_outside_the_run(tmp_path):
    store = GCSStorage(FakeBucket(), tmp_path / "test", {"tree": TREE}, marker=SUMMARY)
    store.run.mkdir()
    outside = tmp_path / "external.zip"
    outside.write_text("private")
    (store.run / "link.zip").symlink_to(outside)
    for path in (outside, "../external.zip", "link.zip"):
        with pytest.raises(ValueError):
            store.snapshot(512, checkpoint=path)
    assert not store.client.data
