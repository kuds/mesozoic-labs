"""Create-only transfers of versioned Batch artifacts in Cloud Storage."""

import base64
import hashlib
import mimetypes
from pathlib import Path
from tempfile import TemporaryDirectory

import google.auth
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

from environments.shared.file_io import sha256_hex

_FIELDS = "name,generation,metadata,md5Hash,size"
_CHUNK = 8 * 1024 * 1024
_RETRIES = 4


def _md5(path):
    # The Storage API checks this transport checksum before committing the object.
    with path.open("rb") as source:
        return base64.b64encode(hashlib.file_digest(source, "md5").digest()).decode("ascii")


class Bucket:
    def __init__(self, objects, name: str):
        self.objects = objects
        self.name = name

    @classmethod
    def connect(cls, name):
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        return cls(build("storage", "v1", credentials=creds, cache_discovery=False).objects(), name)

    def list(self, prefix: str) -> list[dict]:
        entries = []
        token = None
        while True:
            page = self.objects.list(
                bucket=self.name, prefix=prefix, pageToken=token, fields=f"nextPageToken,items({_FIELDS})"
            ).execute(num_retries=_RETRIES)
            entries.extend(page.get("items", []))
            token = page.get("nextPageToken")
            if not token:
                return entries

    @staticmethod
    def matches(entry, path):
        return (
            entry.get("size") == str(path.stat().st_size)
            and entry.get("md5Hash") == _md5(path)
            and entry.get("metadata", {}).get("sha256") == sha256_hex(path)
        )

    def upload(self, key: str, path: Path) -> None:
        mime = mimetypes.guess_type(key)[0] or "application/octet-stream"
        size = path.stat().st_size
        body = {"name": key, "md5Hash": _md5(path), "metadata": {"sha256": sha256_hex(path)}}
        existing = False
        try:
            with path.open("rb") as source:
                media = MediaIoBaseUpload(source, mimetype=mime, chunksize=_CHUNK, resumable=size >= 5_000_000)
                entry = self.objects.insert(
                    bucket=self.name, body=body, media_body=media, ifGenerationMatch="0", fields=_FIELDS
                ).execute(num_retries=_RETRIES)
        except HttpError as exc:
            if exc.resp.status != 412:
                raise
            # The previous request may have committed even though its response was lost.
            existing = True
            entry = self.objects.get(bucket=self.name, object=key, fields=_FIELDS).execute(num_retries=_RETRIES)
        if entry.get("size") != str(size) or any(entry.get(k) != v for k, v in body.items()):
            if existing:
                raise FileExistsError("Cloud Storage object already exists with different content")
            raise OSError("Cloud Storage upload failed integrity check")

    def download(self, entry: dict, path: Path, *, allow_external=False) -> None:
        """Verify the generation seen at listing time before publishing the local copy."""
        if not entry.get("generation"):
            raise ValueError("Missing Cloud Storage object generation")
        request = self.objects.get_media(bucket=self.name, object=entry["name"], generation=entry["generation"])
        with TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / "payload"
            try:
                with temp.open("wb") as target:
                    transfer = MediaIoBaseDownload(target, request, chunksize=_CHUNK)
                    done = False
                    while not done:
                        _, done = transfer.next_chunk(num_retries=_RETRIES)
            except HttpError as exc:
                if exc.resp.status == 404:
                    raise ValueError("Cloud Storage generation is no longer available") from None
                raise
            digest = entry.get("metadata", {}).get("sha256")
            # gcloud storage cp does not attach our custom SHA-256 field to Colab exports.
            if allow_external and digest is None:
                valid = entry.get("md5Hash") == _md5(temp)
            else:
                valid = digest == sha256_hex(temp)
            if not valid or entry.get("size") != str(temp.stat().st_size):
                raise ValueError("Cloud Storage download failed integrity check")
            temp.replace(path)
