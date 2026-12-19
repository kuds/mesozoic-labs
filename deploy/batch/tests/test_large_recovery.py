"""Oversized recovery points must never block a verified final tree."""

from unittest.mock import Mock

import pytest

from deploy.batch import gcs
from deploy.batch.storage import run_files
from deploy.batch.tests.fake_bucket import FakeBucket


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(gcs, "MAX_ARCHIVE_BYTES", 512)
    run = tmp_path / "original" / "trial"
    run.mkdir(parents=True)
    (run / "policy.zip").write_bytes(b"first")
    return gcs.GCSStorage(FakeBucket(), run, {"tree": "test/ppo", "run_id": run.name})


def test_oversized_periodic_save_preserves_previous_snapshot_and_retries_after_pruning(store, tmp_path, capsys):
    store.snapshot(100)
    policy = store.run / "policy.zip"
    policy.write_bytes(b"x" * 513)  # Compressible, but too large to extract.
    store.snapshot(200)
    assert "Training continues" in capsys.readouterr().out
    assert len(store.client.data) == 1
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    assert retry.restore() == (100, False)
    assert (retry.run / policy.name).read_bytes() == b"first"
    policy.write_bytes(b"third")
    store.snapshot(300)
    assert len(store.client.data) == 2


@pytest.mark.parametrize("payload", [b"x" * 513, bytes(range(256))], ids=["expanded", "zip-overhead"])
def test_oversized_final_publishes_original_files_once_and_manifest_last(store, payload, capsys):
    (store.run / "policy.zip").write_bytes(payload)
    manifest = store.run / gcs.MANIFEST
    manifest.parent.mkdir()
    manifest.write_text('{"files": []}')
    store.snapshot(300, final=True)
    warning = capsys.readouterr().out
    assert "Publishing files directly" in warning and "fresh run ID" in warning
    assert not store.client.data
    store.publish()
    assert store.client.data == {store.prefix + name: path.read_bytes() for name, path in run_files(store.run)}
    assert list(store.client.data)[-1] == store.prefix + gcs.MANIFEST


def test_partial_direct_upload_refuses_resume_from_older_periodic_snapshot(store, tmp_path, monkeypatch):
    store.snapshot(100)
    (store.run / "policy.zip").write_bytes(b"x" * 513)
    manifest = store.run / gcs.MANIFEST
    manifest.parent.mkdir()
    manifest.write_text('{"files": []}')
    store.snapshot(200, final=True)
    upload = store.client.upload

    def interrupt(key, path):
        if key == store.prefix + gcs.MANIFEST:
            raise OSError("connection lost")
        upload(key, path)

    monkeypatch.setattr(store.client, "upload", interrupt)
    with pytest.raises(OSError, match="connection lost"):
        store.publish()
    assert not gcs.archives(store.client, store.target)
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    retry.open(resume=True)
    with pytest.raises(RuntimeError, match="fresh run ID"):
        retry.restore()
    assert not retry.run.exists()


def test_oversized_snapshot_is_never_downloaded(store, tmp_path, monkeypatch):
    store.client.data[store.recovery + "100.zip"] = b"x" * 513
    monkeypatch.setattr(store.client, "download", Mock(side_effect=AssertionError("downloaded")))
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    with pytest.raises(RuntimeError, match="fresh run ID"):
        retry.restore()


def test_recovery_integrity_errors_are_fatal(store, monkeypatch):
    monkeypatch.setattr(store.client, "upload", Mock(side_effect=ValueError("checksum mismatch")))
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.snapshot(100, final=True)
