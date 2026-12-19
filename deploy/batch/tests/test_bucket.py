"""The worker must never replace a published object or trust a partial transfer."""

import base64
import hashlib
import json
from email import message_from_bytes
from urllib.parse import parse_qs, urlsplit

import pytest
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpMockSequence

from deploy.batch.bucket import Bucket


def metadata(key, data):
    return {
        "name": key,
        "generation": "123",
        "size": str(len(data)),
        "metadata": {"sha256": hashlib.sha256(data).hexdigest()},
        "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode("ascii"),
    }


DATA = b"archive"
ENTRY = metadata("recovery/run.zip", DATA)
MEDIA = ({"status": "200", "content-length": str(len(DATA))}, DATA)


def client(*responses):
    http = HttpMockSequence([({"status": "200"}, json.dumps(r)) if isinstance(r, dict) else r for r in responses])
    objects = build("storage", "v1", http=http, static_discovery=True, cache_discovery=False).objects()
    return Bucket(objects, "test-bucket"), http.request_sequence


def test_list_continues_through_empty_page():
    bucket, requests = client({"nextPageToken": "next"}, {"items": [ENTRY]})
    assert bucket.list("recovery/") == [ENTRY]
    query = parse_qs(urlsplit(requests[-1][0]).query)
    assert query["prefix"] == ["recovery/"] and query["pageToken"] == ["next"]


@pytest.mark.parametrize("error", [{}, {"md5Hash": "wrong"}, {"size": "1"}, {"metadata": {}}])
def test_upload_checks_acknowledgement_and_never_overwrites(tmp_path, error):
    path = tmp_path / "payload"
    data = b"x" * 5_000_000
    path.write_bytes(data)
    entry = metadata(ENTRY["name"], data)
    bucket, requests = client(
        ({"status": "200", "location": "https://example.invalid/transfer"}, ""), {**entry, **error}
    )
    if error:
        with pytest.raises(OSError, match="integrity"):
            bucket.upload(ENTRY["name"], path)
    else:
        bucket.upload(ENTRY["name"], path)
    query = parse_qs(urlsplit(requests[0][0]).query)
    assert query["ifGenerationMatch"] == ["0"] and query["uploadType"] == ["resumable"]
    body = json.loads(requests[0][2])
    assert body == {key: entry[key] for key in ("name", "metadata", "md5Hash")}


@pytest.mark.parametrize(
    "key,data,mime",
    [
        ("logs/run/empty", b"", "application/octet-stream"),
        ("logs/run/summary.json", b'{"ok":true}', "application/json"),
        ("logs/run/replay.mp4", b"video\x00\r\n", "video/mp4"),
    ],
)
def test_small_artifacts_round_trip_in_one_multipart_write(tmp_path, key, data, mime):
    path = tmp_path / "payload"
    path.write_bytes(data)
    entry = metadata(key, data)
    download = (
        ({"status": "200", "content-length": str(len(data))}, data)
        if data
        else ({"status": "416", "content-range": "bytes */0"}, b"")
    )
    bucket, requests = client(entry, download)
    bucket.upload(key, path)
    assert len(requests) == 1
    query = parse_qs(urlsplit(requests[0][0]).query)
    assert query["ifGenerationMatch"] == ["0"] and query["uploadType"] == ["multipart"]
    content_type = requests[0][3]["content-type"]
    message = message_from_bytes(f"Content-Type: {content_type}\n\n".encode() + requests[0][2])
    record, media = message.get_payload()
    assert json.loads(record.get_payload())["name"] == key
    assert media.get_content_type() == mime and media.get_payload(decode=True) == data
    target = tmp_path / "received"
    bucket.download(entry, target)
    assert target.read_bytes() == data


@pytest.mark.parametrize("existing", [ENTRY, {**ENTRY, "metadata": {}}])
def test_retry_only_accepts_identical_object(tmp_path, existing):
    path = tmp_path / "payload"
    path.write_bytes(DATA)
    bucket, requests = client(({"status": "412"}, "{}"), existing)
    if existing == ENTRY:
        bucket.upload(ENTRY["name"], path)
    else:
        with pytest.raises(FileExistsError):
            bucket.upload(ENTRY["name"], path)
    assert [r[1] for r in requests] == ["POST", "GET"]


@pytest.mark.parametrize("external", [True, False])
def test_download_pins_generation_with_verified_checksum(tmp_path, external):
    bucket, requests = client(MEDIA)
    entry = ENTRY.copy()
    if external:
        entry.pop("metadata")
    target = tmp_path / "download"
    bucket.download(entry, target, allow_external=external)
    assert target.read_bytes() == DATA
    assert parse_qs(urlsplit(requests[0][0]).query)["generation"] == [ENTRY["generation"]]


@pytest.mark.parametrize(
    "error,external",
    [
        ({"size": "1"}, False),
        ({"metadata": {}}, False),
        ({"metadata": {"sha256": "changed"}}, True),
        ({"metadata": {}, "md5Hash": "wrong"}, True),
        ({"generation": None}, False),
    ],
)
def test_corrupt_download_never_replaces_local_file(tmp_path, error, external):
    target = tmp_path / "existing"
    target.write_bytes(b"before")
    bucket, _ = client(MEDIA)
    with pytest.raises(ValueError):
        bucket.download({**ENTRY, **error}, target, allow_external=external)
    assert target.read_bytes() == b"before" and list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("status,reason", [("404", ValueError), ("403", HttpError)])
def test_only_missing_generations_allow_fallback(tmp_path, status, reason):
    bucket, _ = client(({"status": "206", "content-range": "bytes 0-1/7"}, DATA[:2]), ({"status": status}, "{}"))
    with pytest.raises(reason):
        bucket.download(ENTRY, tmp_path / "download")
    assert not list(tmp_path.iterdir())
