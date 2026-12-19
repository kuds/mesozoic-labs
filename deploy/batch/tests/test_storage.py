"""Exercise recovery and publication as separate workers without network access."""

import pytest

from deploy.batch.storage import Storage
from deploy.batch.tests.fake_drive import FakeDrive


def worker(drive, root, resume=False, seed=42):
    run = root / "trial"
    storage = Storage(drive, "recovery", "target", run, {"seed": seed})
    storage.open(resume)
    return storage, run


@pytest.fixture
def active(tmp_path):
    drive = FakeDrive()
    store, run = worker(drive, tmp_path)
    run.mkdir(exist_ok=True)
    (run / "config").write_bytes(b"unchanged")
    (run / "state").write_bytes(b"first")
    store.snapshot(100)
    (run / "state").write_bytes(b"second")
    return drive, store, run


@pytest.mark.parametrize("damage", ["none", "missing", "corrupt"])
def test_recovery_uses_latest_whole_snapshot(active, tmp_path, damage):
    drive, store, _ = active
    store.snapshot(200)
    assert drive.uploads.count(b"unchanged") == 1
    (key,) = (k for k, v in drive.data.items() if v == b"second")
    if damage == "missing":
        drive.trash(key)
    elif damage == "corrupt":
        drive.data[key] = b"wrong!"
    restored, run = worker(drive, tmp_path / "fresh", True)
    good = damage == "none"
    assert restored.restore() == (200 if good else 100, False)
    assert (run / "config").read_bytes() == b"unchanged"
    assert (run / "state").read_bytes() == (b"second" if good else b"first")


def test_interrupted_inventory_write_keeps_previous_snapshot(active, tmp_path, monkeypatch):
    drive, store, _ = active
    upload = drive.upload

    def cut(parent, name, path):
        if name.startswith("snapshot-"):
            raise OSError("connection lost")
        return upload(parent, name, path)

    monkeypatch.setattr(drive, "upload", cut)
    with pytest.raises(OSError, match="connection lost"):
        store.snapshot(200)
    restored, run = worker(drive, tmp_path / "retry", True)
    assert restored.restore() == (100, False)
    assert (run / "state").read_bytes() == b"first"


def test_refuse_second_writer_or_different_recipe(active, tmp_path):
    drive, _, _ = active
    with pytest.raises(FileExistsError):
        worker(drive, tmp_path / "duplicate")
    with pytest.raises(RuntimeError, match="original"):
        worker(drive, tmp_path / "changed", True, seed=43)[0].restore()


def test_colab_id_reserved_even_when_the_original_folder_is_invisible(tmp_path):
    drive = FakeDrive()
    drive.colab_runs["target"] = {"trial": {"id": "import"}}
    with pytest.raises(FileExistsError, match="Colab"):
        worker(drive, tmp_path)
    assert not drive.list("recovery")


def test_retention_preserves_shared_and_foreign_files(active):
    drive, store, run = active
    parent = drive.child("recovery", run.name)
    foreign = drive.upload(parent, "snapshot-foreign.json", run / "config")
    drive.entries[foreign].pop("appProperties")
    store.snapshot(200)
    (run / "state").write_bytes(b"third")
    store.snapshot(300)
    assert b"first" not in drive.data.values()
    assert {b"second", b"third", b"unchanged"} <= set(drive.data.values())
    assert foreign in drive.entries
    assert sum(e["name"].startswith("snapshot-") for e in drive.list(parent) if e["id"] != foreign) == 2


@pytest.mark.parametrize("damage", ["none", "extra", "changed", "duplicate"])
def test_interrupted_publication_stays_outside_the_logs_tree(active, monkeypatch, damage):
    drive, store, _ = active
    upload = drive.upload

    def cut(parent, name, path):
        if name == "state":
            raise OSError("connection lost")
        return upload(parent, name, path)

    monkeypatch.setattr(drive, "upload", cut)
    with pytest.raises(OSError, match="connection lost"):
        store.publish()
    assert not drive.list("target")
    monkeypatch.setattr(drive, "upload", upload)
    stage = drive.child(store.folder, "archive")
    item = drive.child(stage, "config")
    if damage != "none":
        if damage == "changed":
            drive.entries[item]["sha256Checksum"] = "changed"
        else:
            drive.mkdir(stage, "extra" if damage == "extra" else "config")
        with pytest.raises(ValueError):
            store.publish()
        assert not drive.list("target")
        return
    store.publish()
    assert drive.child("target", "trial") == stage
    assert drive.child(stage, "config") == item
    assert not drive.list(store.folder)


def test_recover_and_publish_full_tree_without_overwriting(active, tmp_path):
    drive, store, run = active
    for name in ("reports/summary.md", "stages/hold/curve.csv"):
        file = run / name
        file.parent.mkdir(parents=True)
        file.write_text(name)
    store.snapshot(200, final=True)
    restored, _ = worker(drive, tmp_path / "restart", True)
    assert restored.restore() == (200, True)
    assert not drive.list("target")
    restored.publish()
    root = drive.child("target", "trial")
    for path in run.rglob("*"):
        if path.is_file():
            item = root
            for part in path.relative_to(run).parts:
                item = drive.child(item, part)
            assert drive.data[item] == path.read_bytes()
    with pytest.raises(FileExistsError):
        worker(drive, tmp_path / "duplicate")
    assert drive.child("target", "trial") == root
