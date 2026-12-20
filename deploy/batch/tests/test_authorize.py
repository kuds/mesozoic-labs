from unittest.mock import Mock

import pytest

from deploy.batch import authorize

SPECIES = "velociraptor_mongoliensis"
PRIVATE = {
    "name": "ppo",
    "capabilities": {"canAddChildren": True},
    "trashed": False,
    "mimeType": authorize.FOLDER,
    "ownedByMe": True,
    "shared": False,
}
EXPORT = {**PRIVATE, "name": "hold.zip", "mimeType": "application/zip", "sha256Checksum": "a" * 64, "size": "42"}


def test_destinations_match_the_managed_cli():
    assert authorize.destination(SPECIES, "quick_test") == f"{SPECIES}/anatomical/ppo_quick_test"
    assert authorize.destination(SPECIES, "certify") == f"{SPECIES}/anatomical/ppo"


@pytest.mark.parametrize("corrupt", [True, False])
def test_round_trip_trashes_only_its_own_probe(corrupt):
    files = Mock()
    files.get.return_value.execute.return_value = PRIVATE
    files.create.return_value.execute.return_value = {"id": "probe"}
    files.get_media.return_value.execute.side_effect = lambda: (
        b"" if corrupt else files.create.call_args.kwargs["media_body"].getbytes(0, 32)
    )
    targets = {"recovery": "first", "test/ppo": "second"}
    if corrupt:
        with pytest.raises(ValueError, match="round-trip"):
            authorize.verify(files, targets)
        assert files.update.call_count == 1
    else:
        authorize.verify(files, targets)
        assert files.update.call_args_list[0].kwargs["addParents"] == "second"
    files.update.assert_called_with(fileId="probe", body={"trashed": True})


def test_wrong_destination_stops_before_upload():
    files = Mock()
    files.get.return_value.execute.return_value = {**PRIVATE, "name": "ppo_screen"}
    with pytest.raises(ValueError, match="matching"):
        authorize.verify(files, {"test/ppo": "second"})
    files.create.assert_not_called()


@pytest.mark.parametrize("change", [{"ownedByMe": False}, {"shared": True}, {"driveId": "shared-drive"}])
def test_refuse_shared_or_unowned_folders(change):
    files = Mock()
    files.get.return_value.execute.return_value = {**PRIVATE, **change}
    with pytest.raises(ValueError, match="private"):
        authorize.verify(files, {"recovery": "folder"})
    files.create.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"shared": True},
        {"ownedByMe": False},
        {"driveId": "shared-drive"},
        {"trashed": True},
        {"name": "other.zip"},
        {"mimeType": authorize.FOLDER},
        {"size": "0"},
        {"size": str(authorize.MAX_ARCHIVE_BYTES + 1)},
        {"sha256Checksum": "invalid"},
    ],
)
def test_reject_unsafe_colab_file(change):
    files = Mock()
    files.get.return_value.execute.return_value = {**EXPORT, **change}
    with pytest.raises(ValueError):
        authorize.check_colab_file(files, "export", "hold")


@pytest.mark.parametrize("spec", ["other/run", f"{SPECIES}/../run", f"{SPECIES}/auto", f"{SPECIES}/hold"])
def test_invalid_or_duplicate_colab_run_fails_before_auth(monkeypatch, spec):
    args = ["authorize", "--client", "unused", SPECIES, "--colab-run", f"{SPECIES}/hold", "--colab-run", spec]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        authorize.main()


@pytest.mark.parametrize("runs", [(), ("hold", "walk")])
def test_colab_files_are_pinned_separately_from_write_targets(monkeypatch, runs):
    tree = authorize.destination(SPECIES, "certify")
    exports = {f"{SPECIES}/{run}.zip": (tree, run) for run in runs}
    targets = {
        "recovery": "backup",
        f"{SPECIES}/anatomical/ppo_quick_test": "quick",
        f"{SPECIES}/anatomical/ppo": "full",
        **{f"marine/keuppia_levante/{task}": task for task in ("hold", "locomote", "follow_direction", "recover")},
    }
    selected = {**targets, **{f"{SPECIES}/{run}.zip": run for run in runs}}
    choose = Mock(return_value=selected)
    monkeypatch.setattr(authorize, "choose_items", choose)
    files = Mock()
    files.get.return_value.execute.side_effect = [{**EXPORT, "name": f"{run}.zip"} for run in runs]
    monkeypatch.setattr(authorize, "connect", lambda _: files)
    verify = Mock()
    monkeypatch.setattr(authorize, "verify", verify)

    config = authorize._selection(Mock(), "key", "app", [SPECIES, "keuppia_levante"], exports)
    assert choose.call_args.args[-1] == list(selected)
    verify.assert_called_once_with(files, targets)
    assert config["targets"] == targets
    if runs:
        assert config["colab_runs"] == {"full": {run: {"id": run, "sha256": "a" * 64} for run in runs}}
    else:
        assert "colab_runs" not in config
