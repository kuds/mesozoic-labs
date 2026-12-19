"""ID-based operations for the worker's private Drive files."""

import mimetypes
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

from environments.shared.file_io import sha256_hex

from .authorize import FOLDER, check_colab_file

_FIELDS = "id,name,mimeType,md5Checksum,sha256Checksum,size,parents,appProperties"
_RETRIES = 4
_CHUNK = 8 * 1024 * 1024
_MARKER = {"mesoBatch": "v1"}


def is_owned(entry: dict) -> bool:
    return (entry.get("appProperties") or {}).get("mesoBatch") == _MARKER["mesoBatch"]


class Drive:
    def __init__(self, files, colab_runs=None):
        self.files = files
        self.colab_runs = colab_runs or {}
        self._ids: list[str] = []

    def list(self, parent: str) -> list[dict]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", parent):
            raise ValueError("Invalid Drive parent")
        entries = []
        page = None
        while True:
            response = self.files.list(
                q=f"'{parent}' in parents and trashed = false",
                spaces="drive",
                pageToken=page,
                pageSize=1000,
                fields=f"nextPageToken,incompleteSearch,files({_FIELDS})",
            ).execute(num_retries=_RETRIES)
            if response.get("incompleteSearch"):
                raise OSError("Incomplete Drive listing")
            entries.extend(response.get("files", []))
            page = response.get("nextPageToken")
            if not page:
                return entries

    def _create(self, parent, name, mime, media=None):
        # Keep the same ID across POST retries, even if the first response was lost.
        if not self._ids:
            self._ids = self.files.generateIds(count=32, space="drive").execute(num_retries=_RETRIES)["ids"]
        file_id = self._ids.pop()
        body = {"id": file_id, "name": name, "parents": [parent], "mimeType": mime, "appProperties": _MARKER}
        try:
            return self.files.create(body=body, media_body=media, fields=_FIELDS).execute(num_retries=_RETRIES)
        except HttpError as exc:
            if exc.resp.status != 409:
                raise
            entry = self.files.get(fileId=file_id, fields=_FIELDS).execute(num_retries=_RETRIES)
            if (
                not is_owned(entry)
                or entry["parents"] != [parent]
                or entry["name"] != name
                or entry["mimeType"] != mime
            ):
                raise
            return entry

    def mkdir(self, parent: str, name: str) -> str:
        return self._create(parent, name, FOLDER)["id"]

    def upload(self, parent: str, name: str, path: Path) -> str:
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        size = path.stat().st_size
        with path.open("rb") as source:
            # Send empty files and small ledgers with metadata in a single multipart request.
            media = MediaIoBaseUpload(source, mimetype=mime, chunksize=_CHUNK, resumable=size >= 5_000_000)
            entry = self._create(parent, name, mime, media)
        if entry.get("size") != str(size) or entry.get("sha256Checksum") != sha256_hex(path):
            raise OSError("Drive upload failed integrity check")
        return entry["id"]

    def download(self, file_id: str, path: Path) -> None:
        with TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / "payload"
            with temp.open("wb") as target:
                transfer = MediaIoBaseDownload(target, self.files.get_media(fileId=file_id), chunksize=_CHUNK)
                done = False
                while not done:
                    _, done = transfer.next_chunk(num_retries=_RETRIES)
            temp.replace(path)

    def download_colab(self, run_id, pin, path):
        """Only read the private file selected for this version of the secret."""
        try:
            if check_colab_file(self.files, pin["id"], run_id) != pin["sha256"]:
                raise ValueError("Colab export changed since authorization")
            self.download(pin["id"], path)
        except HttpError as exc:
            if exc.resp.status == 404:
                raise ValueError("Colab export is no longer accessible") from None
            raise

    def _check_owner(self, file_id):
        entry = self.files.get(fileId=file_id, fields="appProperties").execute(num_retries=_RETRIES)
        if not is_owned(entry):
            raise PermissionError("Refusing to modify a file without the worker marker")

    def move(self, file_id: str, src_parent: str, dest_parent: str, new_name: str) -> None:
        self._check_owner(file_id)
        entry = self.files.update(
            fileId=file_id,
            addParents=dest_parent,
            removeParents=src_parent,
            body={"name": new_name},
            fields="parents,name",
        ).execute(num_retries=_RETRIES)
        if entry["parents"] != [dest_parent] or entry["name"] != new_name:
            raise OSError("Drive move failed verification")

    def trash(self, file_id: str) -> None:
        self._check_owner(file_id)
        self.files.update(fileId=file_id, body={"trashed": True}).execute(num_retries=_RETRIES)
