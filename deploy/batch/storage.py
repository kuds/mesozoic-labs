"""Publish one managed run without ever synchronizing a shared logs tree."""

import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from googleapiclient.errors import HttpError

from environments.shared.file_io import sha256_hex

from .archives import relative_path
from .authorize import FOLDER
from .drive import is_owned


def run_files(root):
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not valid run artifacts")
        if path.is_file():
            yield path.relative_to(root).as_posix(), path


def checkpoint_file(root, checkpoint, final):
    """A swimmer resumes from one self-contained PPO archive, never its growing screen history."""
    relative = relative_path(str(checkpoint))
    file = root / relative
    if final or relative.suffix != ".zip" or not file.is_file() or file.resolve() != root.resolve() / relative:
        raise ValueError("Expected a local ZIP for a periodic recovery point")
    return relative.as_posix(), file


class Storage:
    def __init__(self, drive, recovery_id, target_id, run_dir: Path, identity: dict):
        self.client = drive
        self.recovery = recovery_id
        self.target = target_id
        self.run = run_dir
        self.identity = identity
        self.previous = None

    def _check_target(self):
        if self.run.name in self.client.colab_runs.get(self.target, {}):
            raise FileExistsError("Run ID already belongs to an authorized Colab run")
        if any(x["name"] == self.run.name for x in self.client.list(self.target)):
            raise FileExistsError("Already archived. Never overwrite a published run.")

    def open(self, resume: bool):
        self._check_target()
        matches = [x for x in self.client.list(self.recovery) if x["name"] == self.run.name]
        if not resume:
            if matches:
                raise FileExistsError("Run ID in use. Use resume or choose a fresh ID.")
            self.folder = self.client.mkdir(self.recovery, self.run.name)
            matches = [x for x in self.client.list(self.recovery) if x["name"] == self.run.name]
        if len(matches) != 1 or not is_owned(matches[0]) or matches[0]["mimeType"] != FOLDER:
            raise ValueError("Missing, ambiguous or foreign recovery folder")
        self.folder = matches[0]["id"]

    def _objects(self):
        return {x["id"]: x for x in self.client.list(self.folder) if is_owned(x)}

    def snapshot(self, step: int, final: bool = False, *, checkpoint=None):
        """Upload immutable files first. A verified inventory commits a recovery point."""
        start = time.monotonic()
        uploaded = 0
        objects = self._objects()
        blobs = {
            x["sha256Checksum"]: x["id"]
            for x in objects.values()
            if x.get("sha256Checksum") and x["name"] == x["sha256Checksum"]
        }
        inventory = {}
        with TemporaryDirectory() as tmp:
            local = Path(tmp) / "copy"
            files = run_files(self.run) if checkpoint is None else [checkpoint_file(self.run, checkpoint, final)]
            for name, path in files:
                # Freeze each file before transmission (TensorBoard can flush in the background).
                shutil.copyfile(path, local)
                digest = sha256_hex(local)
                if digest not in blobs:
                    blobs[digest] = self.client.upload(self.folder, digest, local)
                    uploaded += local.stat().st_size
                inventory[name] = [blobs[digest], digest]
            if not inventory:
                raise ValueError("Cannot snapshot an empty run")
            record = {"identity": self.identity, "step": step, "final": final, "files": inventory}
            local.write_text(json.dumps(record, sort_keys=True))
            label = f"snapshot-{time.time_ns()}-{sha256_hex(local)}.json"
            record_id = self.client.upload(self.folder, label, local)
            uploaded += local.stat().st_size
        print(
            f"Verified Drive snapshot at {step:,} steps "
            f"(sealed={final}, {uploaded:,} bytes uploaded, {time.monotonic() - start:.1f}s to verify)",
            flush=True,
        )
        # Never prune before the latest upload succeeds. Never touch files outside this run.
        keep = {record_id, *(item[0] for item in inventory.values())}
        if self.previous is not None:
            self._prune(objects, keep | self.previous)
        self.previous = keep

    def _prune(self, objects, keep):
        for key, entry in objects.items():
            if (
                key not in keep
                and entry["mimeType"] != FOLDER
                and (entry["name"].startswith("snapshot-") or entry["name"] == entry.get("sha256Checksum"))
            ):
                self.client.trash(key)

    def restore(self):
        """Verify a complete snapshot in isolation before making it visible to the CLI."""
        if self.run.exists():
            raise FileExistsError("Restore requires a fresh VM with an empty logs tree")
        self.run.parent.mkdir(parents=True, exist_ok=True)
        objects = self._objects()
        snapshots = sorted(
            (x for x in objects.values() if x["name"].startswith("snapshot-") and x["name"].endswith(".json")),
            key=lambda x: x["name"],
            reverse=True,
        )
        for entry in snapshots:
            with TemporaryDirectory(dir=self.run.parent) as tmp:
                folder = Path(tmp)
                try:
                    index = folder / "index"
                    self.client.download(entry["id"], index)
                    if not entry["name"].endswith(f"-{sha256_hex(index)}.json"):
                        raise ValueError("Damaged inventory")
                    record = json.loads(index.read_bytes())
                    if record["identity"] != self.identity:
                        raise RuntimeError("Recovery requires the original image, species, tree, seed and settings")
                    root = folder / "run"
                    keep = {entry["id"]}
                    for name, (file_id, digest) in record["files"].items():
                        relative = Path(name)
                        if relative.is_absolute() or ".." in relative.parts or name != relative.as_posix():
                            raise ValueError("Unsafe inventory path")
                        if objects[file_id]["name"] != digest:
                            raise ValueError("Foreign or missing object")
                        dest = root / relative
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        self.client.download(file_id, dest)
                        if sha256_hex(dest) != digest:
                            raise ValueError("Corrupt recovery file")
                        keep.add(file_id)
                    step, final = record["step"], record["final"]
                    root.rename(self.run)
                    self.previous = keep
                    return step, final
                except HttpError as exc:
                    if exc.resp.status != 404:
                        raise
                except (KeyError, ValueError, FileNotFoundError):
                    pass
                print("Incomplete Drive snapshot. Trying the previous verified copy.", flush=True)
        raise RuntimeError("No verified recovery snapshot available")

    def _stage(self, local, parent, name, existing=None):
        """Resume a partial archive only if every staged item belongs to this sealed run."""
        pending = {}
        if existing is None:
            folder = self.client.mkdir(parent, name)
        else:
            if existing["mimeType"] != FOLDER or not is_owned(existing):
                raise ValueError("Unexpected archive folder")
            folder = existing["id"]
            for item in self.client.list(folder):
                if not is_owned(item) or item["name"] in pending:
                    raise ValueError("Foreign or duplicate item in archive")
                pending[item["name"]] = item
        for path in sorted(local.iterdir()):
            item = pending.pop(path.name, None)
            if path.is_symlink():
                raise ValueError("Symlinks are not valid run artifacts")
            if path.is_dir():
                self._stage(path, folder, path.name, item)
            elif item is None:
                self.client.upload(folder, path.name, path)
            elif item.get("sha256Checksum") != sha256_hex(path) or item.get("size") != str(path.stat().st_size):
                raise ValueError("Staged file differs from the sealed run")
        if pending:
            raise ValueError("Unexpected files in archive")
        return folder

    def publish(self):
        """Move a fully uploaded folder into the model tree in a single Drive operation."""
        self._check_target()
        matches = [x for x in self.client.list(self.folder) if x["name"] == "archive"]
        if len(matches) > 1:
            raise ValueError("Ambiguous archive folder")
        stage = self._stage(self.run, self.folder, "archive", matches[0] if matches else None)
        self._check_target()
        self.client.move(stage, self.folder, self.target, self.run.name)
        print("Verified run archived on Drive", flush=True)
        try:
            self._prune(self._objects(), set())
        except (HttpError, OSError):
            print("Archived successfully. Redundant recovery files remain in Drive.", flush=True)
