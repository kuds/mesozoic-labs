"""A Picker grant allows copying sealed evidence, never modifying the source."""

import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from deploy.batch import colab
from deploy.batch.parents import stage_parents
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.result_bundle import (
    initialize_result_bundle,
    verify_artifact_manifest,
    write_artifact_manifest,
)
from environments.shared.run_layout import RunLayout
from environments.shared.species_names import require_model_id

MODEL = require_model_id("velociraptor_mongoliensis", "anatomical")


@pytest.fixture
def run(tmp_path):
    path = MODEL.path(tmp_path / "logs") / "ppo" / "20260102_030405"
    initialize_result_bundle(path, model_id=MODEL, algorithm="ppo", seed=42, run_id=path.name)
    (path / "evidence").write_bytes(b"original")
    write_artifact_manifest(path, status="partial")
    return path


def test_export_preserves_original_seal_and_skips_derived_files(run, tmp_path, monkeypatch, capsys):
    reports = RunLayout(run).reports_dir
    reports.mkdir(exist_ok=True)
    (reports / "video.mp4").write_bytes(b"video")
    output = tmp_path / "exports"
    monkeypatch.setattr("sys.argv", ["export", str(run), "--output-dir", str(output)])
    colab.main()
    assert f"--colab-run {MODEL.species}/{run.name}" in capsys.readouterr().out
    with ZipFile(output / f"{run.name}.zip") as archive:
        expected = {item["path"] for item in verify_artifact_manifest(run)["files"]}
        expected.add(RunLayout(run).manifest_path.relative_to(run).as_posix())
        assert set(archive.namelist()) == expected
        assert all(archive.read(name) == (run / name).read_bytes() for name in expected)
    with pytest.raises(FileExistsError):
        colab.export_run(run, output)
    with pytest.raises(ValueError):
        colab.export_run(run, run / "exports")
    assert not (run / "exports").exists()


@pytest.mark.parametrize("problem", ["moved-screen", "quick-test", "tampered", "link", "oversize"])
def test_export_refuses_invalid_source(run, tmp_path, monkeypatch, problem):
    if problem in {"moved-screen", "quick-test"}:
        tree = "ppo_screen" if problem == "moved-screen" else "ppo_quick_test"
        other = run.parent.with_name(tree) / "pilot"
        initialize_result_bundle(other, model_id=MODEL, algorithm="ppo", seed=42, run_id=other.name)
        write_artifact_manifest(other, status="complete")
        run = other.rename(run.parent / other.name) if problem == "moved-screen" else other
    elif problem == "tampered":
        (run / "evidence").write_bytes(b"modified")
    elif problem == "link":
        (run / "alias").symlink_to(run / "evidence")
        write_artifact_manifest(run, status="partial")
    else:
        monkeypatch.setattr(colab, "MAX_ARCHIVE_BYTES", 100)
    with pytest.raises(ValueError):
        colab.export_run(run, tmp_path / "exports")
    assert not (tmp_path / "exports").exists()


@pytest.mark.parametrize("problem", ["../escape", "/absolute", "link", "compressed", "reports/unlisted", "tampered"])
def test_untrusted_archive_never_becomes_a_parent(run, tmp_path, problem):
    path = colab.export_run(run, tmp_path / "exports")
    with ZipFile(path) as archive:
        files = [(item, archive.read(item)) for item in archive.infolist()]
    with ZipFile(path, "w") as archive:
        if problem != "tampered":
            info = ZipInfo(problem)
            info.external_attr = ((stat.S_IFLNK if problem == "link" else stat.S_IFREG) | 0o600) << 16
            if problem == "compressed":
                info.compress_type = ZIP_DEFLATED
            archive.writestr(info, b"bad")
        for item, data in files:
            archive.writestr(item, b"modified" if item.filename == "evidence" and problem == "tampered" else data)
    drive = FakeDrive()
    file_id = drive.upload("exports", path.name, path)
    drive.colab_runs["tree"] = {run.name: {"id": file_id, "sha256": drive.entries[file_id]["sha256Checksum"]}}
    root = MODEL.path(tmp_path / "fresh") / "ppo"
    with pytest.raises(ValueError):
        stage_parents(drive, "tree", root, run.name)
    assert not list(root.iterdir())
    stage_parents(drive, "tree", root, "auto")
    assert not list(root.iterdir())
