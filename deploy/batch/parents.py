"""Materialize private Batch and selected Colab runs for the shared curriculum reader."""

from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.ancestors import ANCESTOR_COPIED_FILES
from environments.shared.file_io import read_json_object, sha256_hex
from environments.shared.result_bundle import (
    ANCESTOR_RECORD_NAME,
    ANCESTORS_DIRNAME,
    DEFAULT_MANIFEST_NAME,
    DEFAULT_PROVENANCE_NAME,
    verify_artifact_manifest,
    verify_report_layout,
)
from environments.shared.run_layout import (
    CONFIG_DIRNAME,
    EVALUATION_DIRNAME,
    GATE_RESOLUTION_FILENAME,
    PUBLICATION_DIRNAME,
    RECOVERY_REFERENCE_FILENAME,
    REPORTS_DIRNAME,
    STAGES_DIRNAME,
    RunLayout,
)
from environments.shared.stage_manifest import is_positioned_stage, stage_ref_from_dirname

from . import gcs
from .archives import check_identity, relative_path, unpack_run
from .authorize import FOLDER
from .bucket import Bucket
from .drive import is_owned
from .recipe import MAX_ARCHIVE_BYTES, valid_run_name

_RECORD_DIRS = {STAGES_DIRNAME, CONFIG_DIRNAME, EVALUATION_DIRNAME}


def _record_path(path):
    """Only the small records used for gate, lineage and replication checks."""
    if path.parts[0] == ANCESTORS_DIRNAME:
        return (len(path.parts) <= 2 and not path.suffix) or path.name in {ANCESTOR_RECORD_NAME, *ANCESTOR_COPIED_FILES}
    if path.parts[0] == PUBLICATION_DIRNAME:
        return len(path.parts) == 1 or path.name in {DEFAULT_MANIFEST_NAME, "summary.json"}
    if path.parts[0] == STAGES_DIRNAME:
        if path.name in {GATE_RESOLUTION_FILENAME, RECOVERY_REFERENCE_FILENAME}:
            # Replicate checks re-derive the frozen limits from the archived Hold reference.
            return (
                len(path.parts) == 4
                and is_positioned_stage(path.parts[1])
                and stage_ref_from_dirname(path.parts[1]) == "recover"
                and path.parts[2] == CONFIG_DIRNAME
            )
        return all(
            name in ANCESTOR_COPIED_FILES or name in _RECORD_DIRS or is_positioned_stage(name) for name in path.parts
        )
    return path.as_posix() == DEFAULT_PROVENANCE_NAME


def _download(drive, folder, local, *, root, records_only=False):
    for entry in drive.list(folder):
        name = entry["name"]
        if local == root and name == REPORTS_DIRNAME:
            continue  # Derived plots and videos are outside the seal and never needed for reuse.
        path = local / name
        if not name or name in {".", ".."} or Path(name).name != name or path.exists() or not is_owned(entry):
            raise ValueError("Unsafe, duplicate or foreign entry in prerequisite archive")
        if records_only and not _record_path(path.relative_to(root)):
            continue
        if entry["mimeType"] == FOLDER:
            path.mkdir()
            _download(drive, entry["id"], path, root=root, records_only=records_only)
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


def _archives(drive, parent_id):
    if isinstance(drive, Bucket):
        return gcs.archives(drive, parent_id)
    archives = {}
    for entry in drive.list(parent_id):
        name = entry["name"]
        if entry["mimeType"] == FOLDER and is_owned(entry) and valid_run_name(name):
            archives.setdefault(name, []).append(entry["id"])
    for name, pin in drive.colab_runs.get(parent_id, {}).items():
        if not valid_run_name(name):
            raise ValueError("Invalid authorized Colab run ID")
        archives.setdefault(name, []).append(pin)
    return archives


def _verify_records(run):
    """Verify only the staged records against their original manifest entries."""
    verify_report_layout(run)
    manifest = read_json_object(RunLayout(run).manifest_path)
    if not manifest:
        raise ValueError("Missing replication manifest")
    entries = [item for item in manifest["files"] if _record_path(Path(item["path"]))]
    verify_artifact_manifest(run, prospective_manifest={**manifest, "files": entries})
    return manifest


def _stage(client, source, run, target, *, records_only=False):
    names = None
    if isinstance(source, str):
        _download(client, source, run, root=run, records_only=records_only)
    elif isinstance(client, Bucket) and gcs.MANIFEST in source:
        for name, entry in source.items():
            rel = relative_path(name)
            if any(parent.as_posix() in source for parent in rel.parents):
                raise ValueError("Conflicting object paths in prerequisite")
            if rel.parts[0] == REPORTS_DIRNAME or (records_only and not _record_path(rel)):
                continue
            path = run / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download(entry, path)
        check_identity(run, target)
    else:
        archive = run.parent / "export.zip"
        if isinstance(client, Bucket):
            if not 0 < int(source["size"]) <= MAX_ARCHIVE_BYTES:
                raise ValueError("Invalid Colab export size")
            client.download(source, archive, allow_external=True)
        else:
            client.download_colab(target.name, source, archive)
            if sha256_hex(archive) != source["sha256"]:
                raise ValueError("Colab export failed checksum verification")
        names, _ = unpack_run(
            archive,
            run,
            colab=True,
            include=_record_path if records_only else None,
        )
        check_identity(run, target, colab=True)
    manifest = _verify_records(run) if records_only else verify_artifact_manifest(run)
    if manifest["run_id"] != target.name:
        raise ValueError("Prerequisite does not match the archived run ID")
    if names is not None:
        declared = {item["path"] for item in manifest["files"]}
        seal = RunLayout(run).manifest_path.relative_to(run).as_posix()
        if DEFAULT_PROVENANCE_NAME not in declared or names != declared | {seal}:
            raise ValueError("Colab export must contain only the manifest and its declared evidence")


def stage_replicates(drive, parent_id, root, *, run_ids=None):
    """Provide the shared seed counter with sibling records without loading unrelated policies."""
    root.mkdir(parents=True, exist_ok=True)
    for name, ids in _archives(drive, parent_id).items():
        if run_ids is not None and name not in run_ids:
            continue
        if len(ids) != 1 or (root / name).exists():
            continue
        with TemporaryDirectory(dir=root) as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            try:
                _stage(drive, ids[0], run, root / name, records_only=True)
            except ValueError as exc:
                print(f"Skipping invalid replication records for {name!r}: {exc}", flush=True)
                continue
            run.rename(root / name)


def stage_parents(drive, parent_id, root, trunk_from):
    """Copy the pinned lineage or all auto candidates. The trainer alone decides eligibility."""
    archives = _archives(drive, parent_id)
    root.mkdir(parents=True, exist_ok=True)
    auto = trunk_from == "auto"
    pending = set(archives) if auto else {trunk_from}
    copied = set()
    while pending:
        name = pending.pop()
        if len(archives.get(name, ())) != 1:
            if not auto:
                raise ValueError(f"Missing or ambiguous prerequisite {name!r} among authorized Batch and Colab runs")
            print(f"Skipping ambiguous prerequisite {name!r}", flush=True)
            continue
        target = root / name
        if target.exists() or target.is_symlink():
            raise FileExistsError("Prerequisite staging requires a fresh local run tree")
        with TemporaryDirectory(dir=root) as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            try:
                _stage(drive, archives[name][0], run, target)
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
