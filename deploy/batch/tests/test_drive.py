"""Exercise the Drive client with Google's static discovery and in-memory HTTP responses."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpMockSequence

from deploy.batch.authorize import FOLDER
from deploy.batch.drive import Drive, is_owned
from environments.shared.file_io import sha256_hex


def client(*responses):
    http = HttpMockSequence([({"status": "200"}, json.dumps(r)) if isinstance(r, dict) else r for r in responses])
    files = build("drive", "v3", http=http, static_discovery=True, cache_discovery=False).files()
    return Drive(files), http.request_sequence


def test_pagination_including_empty_page():
    drive, requests = client({"nextPageToken": "next"}, {"files": [{"id": "child"}]})
    assert drive.list("parent") == [{"id": "child"}]
    query = parse_qs(urlsplit(requests[-1][0]).query)
    assert query["pageToken"] == ["next"]
    assert query["q"] == ["'parent' in parents and trashed = false"]
    with pytest.raises(OSError, match="Incomplete"):
        client({"incompleteSearch": True})[0].list("parent")


@pytest.mark.parametrize("error", [{}, {"size": "7"}, {"sha256Checksum": "wrong"}])
def test_resumable_upload_checks_both_size_and_digest(tmp_path, error):
    source = tmp_path / "data"
    source.write_bytes(b"x" * 5_000_000)
    drive, requests = client(
        {"ids": ["item"]},
        ({"status": "200", "location": "https://example.invalid/transfer"}, ""),
        {"id": "item", "size": str(source.stat().st_size), "sha256Checksum": sha256_hex(source), **error},
    )
    if error:
        with pytest.raises(OSError, match="integrity"):
            drive.upload("folder", "data", source)
    else:
        assert drive.upload("folder", "data", source) == "item"
    assert "uploadType=resumable" in requests[1][0] and requests[2][1] == "PUT"
    body = json.loads(requests[1][2])
    assert body["parents"] == ["folder"] and body["id"] == "item" and is_owned(body)


@pytest.mark.parametrize("payload", [b"", b"small\r\n\x00binary"])
def test_small_and_empty_files_use_multipart(tmp_path, payload):
    source = tmp_path / "data"
    source.write_bytes(payload)
    download = (
        {"status": "200", "content-length": str(len(payload))}
        if payload
        else {"status": "416", "content-range": "bytes */0"}
    )
    drive, requests = client(
        {"ids": ["item"]},
        {"id": "item", "size": str(len(payload)), "sha256Checksum": sha256_hex(source)},
        (download, payload),
    )
    assert drive.upload("folder", "data", source) == "item"
    assert "uploadType=multipart" in requests[1][0] and payload in requests[1][2]
    drive.download("item", tmp_path / "received")
    assert (tmp_path / "received").read_bytes() == payload


def test_lost_folder_create_response_reconciles_only_the_reserved_id():
    item = {
        "id": "reserved",
        "name": "run",
        "parents": ["stage"],
        "mimeType": FOLDER,
        "appProperties": {"mesoBatch": "v1"},
    }
    drive, requests = client({"ids": ["reserved"]}, ({"status": "409"}, "{}"), item)
    assert drive.mkdir("stage", "run") == "reserved"
    assert urlsplit(requests[-1][0]).path.endswith("/reserved")


def test_download_publishes_only_after_completion(tmp_path):
    path = tmp_path / "file"
    drive, _ = client(({"status": "206", "content-range": "bytes 0-1/4"}, b"ab"), ({"status": "404"}, "{}"))
    with pytest.raises(HttpError):
        drive.download("item", path)
    assert not list(tmp_path.iterdir())
    drive, _ = client(({"status": "200", "content-length": "4"}, b"abcd"))
    drive.download("item", path)
    assert path.read_bytes() == b"abcd"


def test_move_and_trash_only_marked_entries():
    marker = {"appProperties": {"mesoBatch": "v1"}}
    drive, requests = client({}, marker, {"name": "final", "parents": ["archive"]}, {}, marker, {})
    with pytest.raises(PermissionError):
        drive.move("item", "stage", "archive", "final")
    drive.move("item", "stage", "archive", "final")
    with pytest.raises(PermissionError):
        drive.trash("item")
    drive.trash("item")
    assert [json.loads(r[2]) for r in requests if r[1] == "PATCH"] == [{"name": "final"}, {"trashed": True}]


@pytest.mark.parametrize("change", [{}, {"shared": True}, {"sha256Checksum": "b" * 64}, None])
def test_colab_download_rechecks_the_private_pin(tmp_path, change):
    from deploy.batch.tests.test_authorize import EXPORT

    pin = {"id": "chosen", "sha256": EXPORT["sha256Checksum"]}
    metadata = {**EXPORT, **change} if change is not None else ({"status": "404"}, "{}")
    drive, requests = client(metadata, ({"status": "200", "content-length": "4"}, b"data"))
    path = tmp_path / "export"
    if change == {}:
        drive.download_colab("hold", pin, path)
        assert path.read_bytes() == b"data"
    else:
        with pytest.raises(ValueError):
            drive.download_colab("hold", pin, path)
        assert not path.exists() and len(requests) == 1
    assert all(request[1] == "GET" for request in requests)
