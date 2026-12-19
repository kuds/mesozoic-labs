"""In-memory, create-only bucket shared across fresh Batch workers."""

import base64
import hashlib

from deploy.batch.bucket import Bucket
from environments.shared.file_io import sha256_hex


class FakeBucket(Bucket):
    def __init__(self):
        super().__init__(None, "test-bucket")
        self.data = {}
        self.checksums = {}

    def list(self, prefix):
        return [
            {
                "name": key,
                "size": str(len(data)),
                "generation": str(index),
                "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode("ascii"),
                "metadata": {"sha256": self.checksums[key]} if self.checksums.get(key) else {},
            }
            for index, (key, data) in enumerate(self.data.items(), 1)
            if key.startswith(prefix)
        ]

    def upload(self, key, path):
        if key in self.data:
            raise FileExistsError(key)
        self.data[key] = path.read_bytes()
        self.checksums[key] = sha256_hex(path)

    def download(self, entry, path, *, allow_external=False):
        path.write_bytes(self.data[entry["name"]])
        digest = entry["metadata"].get("sha256")
        if digest != sha256_hex(path) and not (allow_external and digest is None):
            raise ValueError("Corrupt object")
