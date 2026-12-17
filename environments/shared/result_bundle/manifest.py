"""The artifact manifest, written last and verified first.

Because the manifest is the final write, its presence means the copy finished;
re-hashing against it detects a truncated transfer or a later edit."""

from __future__ import annotations

import fnmatch
import json
import logging
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Mapping

from ..run_layout import CHECKPOINTS_DIRNAME, REPORTS_DIRNAME, ReportLayoutError, RunLayout
from . import hashing
from .constants import (
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    DEFAULT_MANIFEST_NAME,
    DEFAULT_PROVENANCE_NAME,
)
from .errors import ResultBundleError
from .naming import _portable_relative_path

# Imported by name, not through the module: `provenance` is also used as a local
# variable here, so `provenance.x()` would shadow it. Patch these at this module.
from .provenance import load_provenance

_logger = logging.getLogger(__name__)

#: OS and tooling litter that carries no bundle content: Finder's
#: ``.DS_Store``, AppleDouble ``._<name>`` resource forks, NFS silly-rename
#: ``.nfs*`` leftovers, Explorer's ``Thumbs.db``, KDE's ``.directory``, and
#: anything under Jupyter's ``.ipynb_checkpoints/``.  Both the writer and the
#: verifier ignore these, so opening a bundle in a file browser can neither
#: fail its save nor turn a complete bundle into canonical-conflict.  Every
#: OTHER dot-file is content: declared and hashed when the bundle is built,
#: undeclared if it appears later — except hidden temporary files.
#: The verifier rejects these. Only the legacy fixed-name JSON temporaries
#: can safely be identified as leftovers from an older writer.
_IGNORED_LITTER_NAMES = (".DS_Store", "._*", ".nfs*", "Thumbs.db", ".directory")
_IGNORED_LITTER_DIRECTORIES = (".ipynb_checkpoints",)
_STALE_TEMPORARY_NAME = ".*.tmp"


def _is_ignored_litter(path: Path, run_path: Path) -> bool:
    """Whether *path* (under *run_path*) is litter neither hashed nor rejected."""
    relative = path.relative_to(run_path)
    if any(part in _IGNORED_LITTER_DIRECTORIES for part in relative.parts[:-1]):
        return True
    return any(fnmatch.fnmatchcase(relative.name, pattern) for pattern in _IGNORED_LITTER_NAMES)


def _reports_dir(layout: RunLayout) -> Path | None:
    """Only the layout recorded in the run's hashed provenance can exempt reports."""
    try:
        return layout.reports_dir if layout.uses_run_reports else None
    except ValueError as exc:
        raise ResultBundleError(str(exc)) from exc


def _artifact_path(run_path: Path, relative: str, reports: Path | None) -> Path:
    """Resolve a declaration without accepting a report, including through a link."""
    portable = _portable_relative_path(relative, field="manifest path")
    if not portable.parts or portable.as_posix() != relative:
        raise ResultBundleError(f"manifest path must be a normalized relative POSIX path: {relative!r}")
    path = run_path / relative
    if reports is not None and reports in path.parents:
        raise ResultBundleError(f"derived reports cannot be bundle artifacts: {relative}")
    try:
        resolved = path.resolve()
        resolved.relative_to(run_path)
    except ValueError as exc:
        raise ResultBundleError(f"manifest path escapes run directory: {relative}") from exc
    except (OSError, RuntimeError) as exc:
        raise ResultBundleError(f"cannot resolve manifest path {relative}: {exc}") from exc
    if reports is not None and reports in resolved.parents:
        raise ResultBundleError(f"derived reports cannot be bundle artifacts: {relative}")
    return resolved


def _bundle_files(run_path: Path, manifest_path: Path, reports: Path | None) -> Iterator[Path]:
    """The inventory shared by publication, verification and re-entry.

    Prune only the run's own derived tree, before listing it. A stage's
    reports/ and a legacy run's reports/ are both ordinary evidence.
    """

    def failed(error: OSError) -> None:
        raise ResultBundleError(f"cannot list bundle artifacts: {error}") from error

    for directory, subdirs, filenames in os.walk(run_path, onerror=failed):
        parent = Path(directory)
        if reports is not None and parent == run_path and REPORTS_DIRNAME in subdirs:
            subdirs.remove(REPORTS_DIRNAME)
        for name in filenames:
            path = parent / name
            if path != manifest_path and not _is_ignored_litter(path, run_path) and path.is_file():
                yield path


def _manifest_location(layout: RunLayout, name: str) -> Path:
    """Locate the seal without allowing a marker change to hide a complete bundle."""
    if name != DEFAULT_MANIFEST_NAME:
        return layout.run_dir / name
    try:
        return layout.manifest_path
    except ReportLayoutError as exc:
        raise ResultBundleError(str(exc)) from exc


def read_bundle_status(
    run_dir: str | Path, *, manifest_name: str = DEFAULT_MANIFEST_NAME, layout: RunLayout | None = None
) -> str | None:
    """The status *run_dir*'s artifact manifest records, read without verifying the bundle.

    ``None`` when the run holds no manifest (a fresh run, or one that stopped
    before its first bundle write); otherwise ``"partial"``, ``"failed"`` or
    ``"complete"``.  A manifest that exists but cannot be read (the bundle
    writer, ``reporting.bundles.save_result_bundle``, refuses to rebuild over
    one too), or records any other status, raises :class:`ResultBundleError`:
    its status is unknown, so no caller may treat the run as writable.
    Nothing is hashed or written; a ``complete`` marker that no longer
    verifies still reads ``"complete"``.
    """
    manifest_path = _manifest_location(layout or RunLayout(Path(run_dir)), manifest_name)
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ResultBundleError(f"cannot read artifact manifest {manifest_path}: {exc}") from exc
    status = manifest.get("status") if isinstance(manifest, dict) else None
    if status not in {"partial", "failed", "complete"}:
        raise ResultBundleError(f"invalid artifact manifest status in {manifest_path}: {status!r}")
    return str(status)


def run_directory(path: str | Path) -> Path | None:
    """The run directory *path* lies in: its nearest ancestor (or itself) holding ``provenance.json``.

    *path* is resolved first and need not exist; ``None`` when no ancestor holds the file.
    """
    resolved = Path(path).resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / DEFAULT_PROVENANCE_NAME).is_file():
            return candidate
    return None


def refuse_output_inside_run(
    out_dir: str | Path,
    inputs: Sequence[str | Path | None] = (),
    *,
    protected_dirs: Sequence[str | Path] = (),
) -> None:
    """Refuse an output path inside any run, a checkpoint's stage or a protected copy.

    Unlisted evidence fails verification. The derived reports directory of
    a new run is reserved for its report writer. *inputs* are the checkpoint files the tool
    reads (``None`` entries are skipped); one inside a ``models/`` directory
    also protects that directory's stage directory, by the layout, for a run
    without ``provenance.json``: a report there can replace the stage's own
    evidence (``hold_gate_report.json`` is what the gate judge and
    ``backfill_gate_verdict.py`` read). Plotters can also supply *protected_dirs*
    for downloaded stages or runs that lack provenance. Reads only. Raises
    :class:`ResultBundleError`.
    """
    target = Path(out_dir).resolve()
    run = run_directory(target)
    if run is not None:
        raise ResultBundleError(
            f"refusing to write {target} inside the run directory {run}: verification rejects unlisted "
            "artifacts and the reports directory is reserved. Pass an output directory outside the run."
        )
    for directory in protected_dirs:
        protected = Path(directory).resolve()
        if target.is_relative_to(protected):
            raise ResultBundleError(
                f"refusing to write {target} inside the protected input directory {protected}. "
                "Choose an output path outside the copy."
            )
    for source in inputs:
        if source is None:
            continue
        models = Path(source).resolve().parent
        if models.name in {"models", CHECKPOINTS_DIRNAME} and target.is_relative_to(models.parent):
            raise ResultBundleError(
                f"refusing to write {target} inside the stage directory {models.parent} of {source}: a report "
                "there can replace the stage's own evidence, which the gate judge reads. Pass an output directory "
                "outside the run."
            )


def build_artifact_manifest(
    run_dir: str | Path,
    *,
    status: str,
    manifest_name: str = DEFAULT_MANIFEST_NAME,
) -> dict[str, Any]:
    """Hash the run's evidence into a manifest mapping without writing it.

    Call only after all writers have finished. A unique temporary file
    could belong to another process or a remote writer. Never delete it
    or declare it as part of a completed bundle.
    """
    if status not in {"partial", "failed", "complete"}:
        raise ResultBundleError(f"invalid bundle status: {status!r}")
    run_path = Path(run_dir).resolve()
    provenance = load_provenance(run_path)
    layout = RunLayout(run_path, provenance)
    reports = _reports_dir(layout)
    location = _manifest_location(layout, manifest_name)
    manifest_path = _artifact_path(run_path, location.relative_to(run_path).as_posix(), reports)
    entries: list[dict[str, Any]] = []
    for path in sorted(_bundle_files(run_path, manifest_path, reports)):
        relative = path.relative_to(run_path).as_posix()
        if path.is_symlink():
            _artifact_path(run_path, relative, reports)
        if fnmatch.fnmatchcase(path.name, ".*.json.tmp"):
            # Before unique staging names, _write_json left e.g. .summary.json.tmp.
            path.unlink()
            _logger.warning("discarded stale temporary file from an interrupted write: %s", path)
            continue
        if fnmatch.fnmatchcase(path.name, _STALE_TEMPORARY_NAME):
            raise ResultBundleError(
                f"cannot finalize the bundle while {path} exists. Wait for writers to finish "
                "and retry. Remove the temporary only if its writer has stopped."
            )
        entries.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": hashing.sha256_file(path),
            }
        )
    return {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "run_id": provenance.get("run_id"),
        "status": status,
        "files": entries,
    }


def write_artifact_manifest(
    run_dir: str | Path,
    *,
    status: str,
    manifest_name: str = DEFAULT_MANIFEST_NAME,
) -> Path:
    """Hash the evidence in a run and write the completion marker last."""
    manifest = build_artifact_manifest(run_dir, status=status, manifest_name=manifest_name)
    return hashing._write_json(_manifest_location(RunLayout(Path(run_dir).resolve()), manifest_name), manifest)


def manifest_disagreements(
    run_dir: str | Path,
    manifest: Mapping[str, Any],
    *,
    manifest_name: str = DEFAULT_MANIFEST_NAME,
) -> list[str]:
    """Relative paths on which *manifest* and the run directory disagree, mutating neither.

    Declared artifacts that are missing or differ in size or hash, plus files
    the manifest does not declare. Ignore litter and ``.*.tmp`` temporaries
    here (a rebuild checks for unfinished writes separately), so the result is what a rebuild
    would have to re-hash.  The bundle writer uses it to decide whether a
    complete manifest that no longer verifies may be rebuilt over (only its
    own regenerated artifacts disagree) or certifies a changed artifact.
    A complete bundle may only exempt reports if its saved provenance
    still matches the manifest.
    """
    run_path = Path(run_dir).resolve()
    layout = RunLayout(run_path)
    reports = _reports_dir(layout)
    location = _manifest_location(layout, manifest_name)
    manifest_path = _artifact_path(run_path, location.relative_to(run_path).as_posix(), reports)
    files = manifest.get("files")
    entries = [entry for entry in files if isinstance(entry, Mapping)] if isinstance(files, list) else []
    declared: set[str] = set()
    disagreements: set[str] = set()
    for entry in entries:
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative:
            continue
        declared.add(relative)
        try:
            path = _artifact_path(run_path, relative, reports)
        except ResultBundleError:
            disagreements.add(relative)
            continue
        if (
            not path.is_file()
            or path.stat().st_size != entry.get("size_bytes")
            or hashing.sha256_file(path) != entry.get("sha256")
        ):
            disagreements.add(relative)
    # A re-export may replace damaged derived files, including provenance.
    # Never let a new marker in that damaged file exempt previously unlisted
    # content and silently switch the layout of a sealed legacy bundle.
    if (
        reports is not None
        and manifest.get("status") == "complete"
        and (DEFAULT_PROVENANCE_NAME not in declared or DEFAULT_PROVENANCE_NAME in disagreements)
    ):
        raise ResultBundleError(
            "completed result bundle is immutable: cannot exempt reports when the manifest does not "
            f"verify {DEFAULT_PROVENANCE_NAME}"
        )
    for path in _bundle_files(run_path, manifest_path, reports):
        if fnmatch.fnmatchcase(path.name, _STALE_TEMPORARY_NAME):
            continue
        relative = path.relative_to(run_path).as_posix()
        if relative not in declared:
            disagreements.add(relative)
    return sorted(disagreements)


def verify_artifact_manifest(
    run_dir: str | Path,
    *,
    reject_unlisted: bool = True,
    manifest_name: str = DEFAULT_MANIFEST_NAME,
    prospective_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify all declared artifacts and optionally reject undeclared files.

    *prospective_manifest* is verified in place of the on-disk file: the
    bundle writer validates the manifest it is about to write, so a failed
    validation never leaves a completion marker behind.
    """
    return _audit_manifest(
        Path(run_dir).resolve(),
        verify_hashes=True,
        reject_unlisted=reject_unlisted,
        manifest_name=manifest_name,
        prospective_manifest=prospective_manifest,
    )


def verify_report_layout(run_dir: str | Path) -> None:
    """Check that a sealed bundle permits regenerating its in-run reports.

    Check the manifest's paths and the provenance hash. Large checkpoints
    and episode ledgers need no rehash just to check this permission.
    """
    _audit_manifest(
        Path(run_dir).resolve(),
        verify_hashes=False,
        reject_unlisted=False,
        prospective_manifest=None,
        require_reports=True,
    )


def _audit_manifest(
    run_path: Path,
    *,
    verify_hashes: bool,
    reject_unlisted: bool,
    prospective_manifest: Mapping[str, Any] | None,
    manifest_name: str = DEFAULT_MANIFEST_NAME,
    require_reports: bool = False,
) -> dict[str, Any]:
    """Check declarations even in a metadata-only audit.

    In particular, the provenance that allows a report tree must be
    covered by the manifest before any file can be exempted.
    """
    layout = RunLayout(run_path)
    reports = _reports_dir(layout)
    if require_reports and reports is None:
        raise ResultBundleError(f"run has no in-run report layout: {run_path}")
    location = _manifest_location(layout, manifest_name)
    manifest_path = _artifact_path(run_path, location.relative_to(run_path).as_posix(), reports)
    manifest: Any
    if prospective_manifest is not None:
        manifest = dict(prospective_manifest)
    else:
        if not manifest_path.exists():
            raise ResultBundleError(f"missing {manifest_name}: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResultBundleError(f"cannot read artifact manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != ARTIFACT_MANIFEST_SCHEMA_VERSION:
        raise ResultBundleError(f"unsupported artifact manifest schema: {manifest_path}")
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"].strip():
        raise ResultBundleError(f"artifact manifest run_id must be a non-empty string: {manifest_path}")
    if manifest.get("status") not in {"partial", "failed", "complete"}:
        raise ResultBundleError(f"invalid artifact manifest status: {manifest.get('status')!r}")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ResultBundleError(f"artifact manifest files must be a list: {manifest_path}")

    declared: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ResultBundleError("artifact manifest entries must be objects")
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative or relative in declared:
            raise ResultBundleError(f"invalid or duplicate manifest path: {relative!r}")
        path = _artifact_path(run_path, relative, reports)
        declared.add(relative)
        if not verify_hashes and not (reports is not None and relative == DEFAULT_PROVENANCE_NAME):
            continue
        if not path.is_file():
            raise ResultBundleError(f"manifest artifact is missing: {relative}")
        if path.stat().st_size != entry.get("size_bytes"):
            raise ResultBundleError(f"artifact size mismatch: {relative}")
        if hashing.sha256_file(path) != entry.get("sha256"):
            raise ResultBundleError(f"artifact hash mismatch: {relative}")

    if reports is not None and DEFAULT_PROVENANCE_NAME not in declared:
        raise ResultBundleError(f"manifest must declare {DEFAULT_PROVENANCE_NAME} for the run report layout")
    if verify_hashes and reject_unlisted:
        # Everything the writer would have hashed must be declared, so a
        # leftover such as a crashed write's `.summary.json.tmp` (never
        # hashed) or a file added later surfaces here rather than riding
        # along inside an "immutable" bundle.  Litter is ignored on both
        # sides, so it can neither be declared nor be undeclared.
        actual = {path.relative_to(run_path).as_posix() for path in _bundle_files(run_path, manifest_path, reports)}
        undeclared = sorted(actual - declared)
        if undeclared:
            raise ResultBundleError(f"undeclared bundle artifacts: {undeclared}")
    return manifest
