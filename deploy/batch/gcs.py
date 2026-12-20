"""Checkpoint locally trained runs and publish a Colab-compatible tree to Cloud Storage."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from environments.shared.file_io import read_json_object
from environments.shared.run_layout import DEFAULT_MANIFEST_NAME, PUBLICATION_DIRNAME, REPORTS_DIRNAME

from .archives import unpack_run
from .recipe import MAX_ARCHIVE_BYTES, valid_run_name
from .storage import checkpoint_file, run_files

ROOT = "mesozoic-labs"
MANIFEST = f"{PUBLICATION_DIRNAME}/{DEFAULT_MANIFEST_NAME}"


def _warn_oversize(step, final):
    action = (
        "Publishing files directly. If interrupted after any file uploads, start with a fresh run ID."
        if final
        else "Training continues. Recovery requires a previous verified snapshot or a fresh run ID."
    )
    print(f"WARNING: Skipped oversized GCS recovery ZIP at {step:,} steps. {action}", flush=True)


def archives(bucket, tree):
    """Only a manifest published last makes a run visible to sibling discovery."""
    prefix = f"{ROOT}/logs/{tree}/"
    runs = {}
    for entry in bucket.list(prefix):
        name, _, child = entry["name"].removeprefix(prefix).partition("/")
        if child and valid_run_name(name):
            runs.setdefault(name, {})[child] = entry
    result = {name: [items] for name, items in runs.items() if MANIFEST in items}
    prefix = f"{ROOT}/imports/{tree}/"
    for entry in bucket.list(prefix):
        name = entry["name"].removeprefix(prefix)
        if name.endswith(".zip") and valid_run_name(name[:-4]):
            result.setdefault(name[:-4], []).append(entry)
    return result


class GCSStorage:
    def __init__(self, bucket, run_dir, identity, *, final_only=False, marker=MANIFEST):
        self.client = bucket
        self.run = run_dir
        self.identity = identity
        self.target = identity["tree"]
        self.final_only = final_only
        self.marker = marker
        self.recovery = f"{ROOT}/recovery/{self.target}/{self.run.name}/"
        self.prefix = f"{ROOT}/logs/{self.target}/{self.run.name}/"

    def open(self, resume):
        if resume and self.final_only:
            raise ValueError("Final-only jobs have no recovery snapshots")
        imported = f"{ROOT}/imports/{self.target}/{self.run.name}.zip"
        if any(item["name"] == imported for item in self.client.list(imported)):
            raise FileExistsError("Run ID reserved for an imported Colab run")
        existing = self.client.list(self.prefix)
        if existing and (not resume or any(item["name"] == self.prefix + self.marker for item in existing)):
            raise FileExistsError("Run ID in use. Never overwrite published output.")
        if not resume and self.client.list(self.recovery):
            raise FileExistsError("Recovery data already exists. Use resume or choose a fresh ID.")

    def _snapshot_files(self, final):
        # A multi-stage quick test can already have a sealed prerequisite.
        # Its declared files and generated media must survive a restart.
        manifest = read_json_object(self.run / MANIFEST) if not final else None
        sealed = {item["path"] for item in manifest["files"]} if manifest else set()
        for name, file in run_files(self.run):
            parts = Path(name).parts
            events = "tensorboard" in parts or file.name.startswith("events.out.tfevents")
            if not final and ((not manifest and parts[0] == REPORTS_DIRNAME) or (events and name not in sealed)):
                continue
            yield name, file

    def snapshot(self, step, final=False, *, checkpoint=None):
        if self.final_only:
            return
        files = (
            list(self._snapshot_files(final)) if checkpoint is None else [checkpoint_file(self.run, checkpoint, final)]
        )
        if not files:
            raise ValueError("Cannot snapshot an empty run")
        # Avoid compressing a multi-GiB tree that cannot be restored, especially
        # on every subsequent save. A later save can fit again after pruning.
        if sum(file.stat().st_size for _, file in files) > MAX_ARCHIVE_BYTES:
            _warn_oversize(step, final)
            return
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.zip"
            with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                archive.comment = json.dumps(dict(identity=self.identity, step=step, final=final)).encode()
                for name, file in files:
                    archive.write(file, name)
            size = path.stat().st_size
            if size > MAX_ARCHIVE_BYTES or sum(item.file_size for item in archive.filelist) > MAX_ARCHIVE_BYTES:
                _warn_oversize(step, final)
                return
            self.client.upload(f"{self.recovery}{time.time_ns()}-{step}.zip", path)
            print(f"Verified GCS snapshot at {step:,} steps ({size:,} bytes)", flush=True)

    def restore(self):
        if self.run.exists():
            raise FileExistsError("Restore requires an empty local run directory")
        self.run.parent.mkdir(parents=True, exist_ok=True)
        entries = self.client.list(self.recovery)
        for entry in sorted(entries, key=lambda item: item["name"], reverse=True):
            with TemporaryDirectory(dir=self.run.parent) as tmp:
                path = Path(tmp) / "snapshot.zip"
                folder = Path(tmp) / "run"
                try:
                    if int(entry["size"]) > MAX_ARCHIVE_BYTES:
                        raise ValueError("Oversized snapshot")
                    self.client.download(entry, path)
                    names, comment = unpack_run(path, folder)
                    record = json.loads(comment)
                    if (
                        not names
                        or not isinstance(record, dict)
                        or type(record["step"]) is not int
                        or record["step"] < 0
                        or not isinstance(record["final"], bool)
                    ):
                        raise ValueError("Invalid snapshot")
                    if record["identity"] != self.identity:
                        raise RuntimeError("Recovery requires the original image, species, tree, seed and settings")
                except (ValueError, KeyError):
                    print("Invalid GCS snapshot. Trying the previous verified copy.", flush=True)
                    continue
                # Retraining from a periodic backup cannot reproduce the exact bytes
                # of immutable files that were already staged for publication.
                if not record["final"] and self.client.list(self.prefix):
                    raise RuntimeError("Partial upload without a sealed snapshot. Start with a fresh run ID.")
                folder.rename(self.run)
                return record["step"], record["final"]
        raise RuntimeError("No verified recovery snapshot available. Start with a fresh run ID.")

    def publish(self):
        files = dict(run_files(self.run))
        if self.marker not in files:
            raise ValueError("Cannot publish an unsealed run")
        marker = files.pop(self.marker)
        pending = {item["name"].removeprefix(self.prefix): item for item in self.client.list(self.prefix)}
        if pending.keys() - files.keys():
            raise FileExistsError("Published marker or unexpected files in run tree")
        for name, file in files.items():
            if name not in pending:
                self.client.upload(self.prefix + name, file)
            elif not self.client.matches(pending[name], file):
                raise FileExistsError("Staged output differs from the sealed run")
        self.client.upload(self.prefix + self.marker, marker)
        print(f"Published {len(files) + 1} verified files to Cloud Storage under {self.prefix}", flush=True)
