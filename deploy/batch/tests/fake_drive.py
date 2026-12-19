"""In-memory Drive with opaque IDs, distinct parents and non-unique names."""

import hashlib
from itertools import count

from deploy.batch.authorize import FOLDER


class FakeDrive:
    def __init__(self):
        self._ids = count()
        self.entries = {}
        self.data = {}
        self.uploads = []
        self.colab_runs = {}

    def list(self, parent):
        return [entry.copy() for entry in self.entries.values() if entry["parents"] == [parent]]

    def child(self, parent, name):
        (match,) = (e["id"] for e in self.list(parent) if e["name"] == name)
        return match

    def mkdir(self, parent, name):
        key = f"item{next(self._ids)}"
        self.entries[key] = {
            "id": key,
            "name": name,
            "parents": [parent],
            "mimeType": FOLDER,
            "appProperties": {"mesoBatch": "v1"},
        }
        return key

    def upload(self, parent, name, path):
        key = self.mkdir(parent, name)
        value = self.data[key] = path.read_bytes()
        self.uploads.append(value)
        self.entries[key].update(
            mimeType="application/octet-stream", size=str(len(value)), sha256Checksum=hashlib.sha256(value).hexdigest()
        )
        return key

    def download(self, file_id, path):
        if file_id not in self.entries:
            raise FileNotFoundError(file_id)
        path.write_bytes(self.data[file_id])

    def download_colab(self, run_id, pin, path):
        self.download(pin["id"], path)

    def move(self, file_id, src_parent, dest_parent, new_name):
        entry = self.entries[file_id]
        assert entry["parents"] == [src_parent]
        entry.update(parents=[dest_parent], name=new_name)

    def trash(self, file_id):
        self.entries.pop(file_id)
        self.data.pop(file_id, None)
