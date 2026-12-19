from unittest.mock import Mock

import pytest

from deploy.batch import authorize

PRIVATE = {
    "name": "ppo",
    "capabilities": {"canAddChildren": True},
    "trashed": False,
    "mimeType": authorize.FOLDER,
    "ownedByMe": True,
    "shared": False,
}


def test_destinations_match_the_managed_cli():
    species = "velociraptor_mongoliensis"
    assert authorize.destination(species, "quick_test") == f"{species}/anatomical/ppo_quick_test"
    assert authorize.destination(species, "certify") == f"{species}/anatomical/ppo"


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
