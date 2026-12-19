"""Materialize private Batch archives as siblings for the shared curriculum reader."""

from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.file_io import read_json_object, sha256_hex
from environments.shared.result_bundle import ANCESTOR_RECORD_NAME, ANCESTORS_DIRNAME, verify_artifact_manifest
from environments.shared.run_layout import REPORTS_DIRNAME

from .authorize import FOLDER
from .drive import is_owned
from .recipe import valid_run_name


def _download(drive, folder, local, *, top=False):
    for entry in drive.list(folder):
        name = entry["name"]
        if top and name == REPORTS_DIRNAME:
            continue  # Derived plots and videos are outside the seal and never needed for reuse.
        path = local / name
        if not name or name in {".", ".."} or Path(name).name != name or path.exists() or not is_owned(entry):
            raise ValueError("Unsafe, duplicate or foreign entry in prerequisite archive")
        if entry["mimeType"] == FOLDER:
            path.mkdir()
            _download(drive, entry["id"], path)
        else:
            drive.download(entry["id"], path)
            if sha256_hex(path) != entry.get("sha256Checksum"):
                raise ValueError("Prerequisite transfer failed checksum verification")


def _sources(run, root):
    # A locomotion run can itself have reused Hold. The shared reader follows
    # the recorded path first, then looks for its basename beside this run.
    for path in (run / ANCESTORS_DIRNAME).glob(f"*/{ANCESTOR_RECORD_NAME}"):
        source = (read_json_object(path) or {}).get("source_run_dir")
        if not isinstance(source, str) or not valid_run_name(Path(source).name):
            raise ValueError("Missing or invalid ancestor source")
        recorded = Path(source)
        if recorded.is_dir() and recorded.resolve() != (root / recorded.name).resolve():
            raise ValueError("Ancestor points outside the authorized run tree")
        yield recorded.name


def stage_parents(drive, parent_id, root, trunk_from):
    """Copy the pinned lineage or all auto candidates. The trainer alone decides eligibility."""
    archives = {}
    for entry in drive.list(parent_id):
        name = entry["name"]
        if entry["mimeType"] == FOLDER and is_owned(entry) and valid_run_name(name):
            archives.setdefault(name, []).append(entry["id"])

    root.mkdir(parents=True, exist_ok=True)
    auto = trunk_from == "auto"
    pending = set(archives) if auto else {trunk_from}
    copied = set()
    while pending:
        name = pending.pop()
        if len(archives.get(name, ())) != 1:
            if not auto:
                raise ValueError(f"Missing or ambiguous prerequisite {name!r} in the authorized PPO folder")
            print(f"Skipping ambiguous prerequisite {name!r}", flush=True)
            continue
        target = root / name
        if target.exists() or target.is_symlink():
            raise FileExistsError("Prerequisite staging requires a fresh local run tree")
        with TemporaryDirectory(dir=root) as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            try:
                _download(drive, archives[name][0], run, top=True)
                if verify_artifact_manifest(run)["run_id"] != name:
                    raise ValueError("Prerequisite folder does not match the archived run ID")
                sources = set(_sources(run, root))
            except ValueError as exc:
                if not auto:
                    raise
                print(f"Skipping invalid prerequisite archive {name!r}: {exc}", flush=True)
                continue
            run.rename(target)
            copied.add(name)
            if not auto:
                pending.update(sources - copied)
    print(f"Staged {len(copied)} verified prerequisite archive(s)", flush=True)
