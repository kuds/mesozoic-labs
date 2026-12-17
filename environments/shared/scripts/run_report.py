"""Write a run's summary and file index, then update the model's list of runs.

    python -m environments.shared.scripts.run_report RUN_DIR [--model-dir MODEL_DIR]
    python -m environments.shared.scripts.run_report --model-dir LOG_BASE/<species>/<embodiment>

The first form reports on one run. The second refreshes every run of the
model, starting with trunk runs so that the links to reused stages resolve.

New runs keep ``reports/summary.md`` and ``reports/index.json`` alongside their
stage media. Each text file is replaced atomically when its content changes.
A sealed run must have the layout recorded in its hashed provenance. The
writer checks that record without hashing checkpoints or evaluation files.

Older runs keep ``<model>/reports/<run path>/report.md`` and ``index.json``.
These folders are replaced as a unit, carrying over unrelated entries.
The shared ``<model>/reports/INDEX.md`` and ``index.json`` link to both layouts.
See ``reporting/run_index.py`` for report states and ``result_bundle/inventory.py``
for artifact roles and per-stage file requirements.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from environments.shared.file_io import atomic_write_text, default_dir_mode
from environments.shared.model_id import ModelId
from environments.shared.reporting import run_index
from environments.shared.result_bundle import (
    ANCESTORS_DIRNAME,
    ResultBundleError,
    refuse_output_inside_run,
    verify_report_layout,
)
from environments.shared.run_layout import ReportLayoutError, RunLayout, report_directory

_NOTHING_WRITTEN = "Nothing has been written."
_PASS_MODEL = "pass --model-dir LOG_BASE/<species>/<embodiment>"


class RunReportError(RuntimeError):
    """A refusal: nothing has been written."""


class Written(dict[str, Path]):
    """The paths a call wrote or found up to date (name -> path), with ``unchanged`` naming the ones not rewritten.

    ``kept`` lists the entries of a run's report folder the tool did not
    write, carried into the rebuilt folder.
    """

    def __init__(self, **paths: Path) -> None:
        super().__init__(paths)
        self.unchanged: set[str] = set()
        self.kept: list[str] = []
        self._summary: dict | None = None


def _refuse_model_dir(model_dir: Path) -> None:
    if not model_dir.is_dir():
        raise RunReportError(f"{model_dir} is no directory: {_PASS_MODEL}. {_NOTHING_WRITTEN}")
    if run_index.is_run_dir(model_dir):
        raise RunReportError(
            f"{model_dir} is a run, not a model directory: pass the run as RUN_DIR, or {_PASS_MODEL}. "
            f"{_NOTHING_WRITTEN}"
        )
    if model_dir.name in run_index.RUN_TREES or model_dir.name == run_index.REPORTS_DIRNAME:
        raise RunReportError(
            f"{model_dir} is a run tree, not a model directory: pass its parent, LOG_BASE/<species>/<embodiment>. "
            f"{_NOTHING_WRITTEN}"
        )
    try:
        ModelId(model_dir.parent.name, model_dir.name)
    except ValueError as exc:
        raise RunReportError(
            f"{model_dir} is not a model directory LOG_BASE/<species>/<embodiment> ({exc}): {_PASS_MODEL}. "
            f"{_NOTHING_WRITTEN}"
        ) from exc
    # A run of any generation: refuse_output_inside_run below knows a run only by its provenance.json.
    for parent in model_dir.parents:
        if run_index.is_run_dir(parent):
            raise RunReportError(
                f"{model_dir} lies inside the run directory {parent}: its reports/ would be written inside a run. "
                f"{_PASS_MODEL} outside every run. {_NOTHING_WRITTEN}"
            )


def _refuse(run_dir: "Path | None", model_dir: Path) -> None:
    """Every refusal of the module docstring, before anything is written.  Both paths are resolved."""
    _refuse_model_dir(model_dir)
    if run_dir is not None:
        if not run_index.is_run_dir(run_dir):
            hint = "pass LOG_BASE/<species>/<embodiment>/<tree>/<run_id>"
            if run_index.is_run_dir(run_dir.parent):
                hint = f"this looks like a directory inside a run: pass the run, {run_dir.parent}"
            raise RunReportError(
                f"{run_dir} is no run directory: it holds no provenance.json, artifact_manifest.json or "
                f"collected_results.csv and no stage directory; {hint}. {_NOTHING_WRITTEN}"
            )
        try:
            RunLayout(run_dir).relative_to_model(model_dir)
        except ValueError as exc:
            raise RunReportError(
                f"{run_dir} is not a run inside the model directory {model_dir} ({exc}); pass --model-dir "
                f"LOG_BASE/<species>/<embodiment> for it. {_NOTHING_WRITTEN}"
            ) from exc
    try:
        reports = report_directory(model_dir, run_index.REPORTS_DIRNAME)
        refuse_output_inside_run(reports)
    except (ResultBundleError, ValueError) as exc:
        raise RunReportError(f"{exc} {_NOTHING_WRITTEN}") from exc


def _default_dir_mode() -> int:
    """The mode a plain ``mkdir`` creates a directory with under the current umask (``mkdtemp`` makes 0700)."""
    return default_dir_mode()


def _same_text(path: Path, text: str) -> bool:
    try:
        return path.is_file() and path.read_text(encoding="utf-8") == text
    except (OSError, ValueError):
        return False


def _write_text_if_changed(path: Path, text: str) -> bool:
    """Write *text* to *path* atomically unless the file holds it already; whether it was written."""
    if _same_text(path, text):
        return False
    atomic_write_text(path, text)
    return True


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _clear_stale(target: Path) -> None:
    """Remove what a build whose runtime was lost left beside *target*, putting the old folder back if *target* is gone.

    A staging folder (``.<name>.<random>.tmp``) holds only what a build
    wrote or copied, so it goes; an old folder (``.<name>.old-<hex>``) is
    the previous report folder, renamed aside just before the new one was
    renamed in: it goes too, unless *target* is missing, when the newest is
    renamed back first.
    """
    name = re.escape(target.name)
    staging = re.compile(rf"\.{name}\.[a-z0-9_]{{8}}\.tmp")
    aside = re.compile(rf"\.{name}\.old-[0-9a-f]{{8}}")
    try:
        siblings = list(target.parent.iterdir())
    except OSError:
        return
    olds = sorted((path for path in siblings if aside.fullmatch(path.name)), key=_mtime)
    if olds and not target.exists():
        olds.pop().rename(target)
    for path in olds + [path for path in siblings if staging.fullmatch(path.name)]:
        shutil.rmtree(path, ignore_errors=True)


def _clear_stale_temporaries(path: Path) -> None:
    """Remove the ``.<name>.<random>.tmp`` files ``file_io.atomic_write_text`` left beside *path* on a lost runtime."""
    stale = re.compile(rf"\.{re.escape(path.name)}\.[a-z0-9_]{{8}}\.tmp")
    try:
        siblings = list(path.parent.iterdir())
    except OSError:
        return
    for sibling in siblings:
        if stale.fullmatch(sibling.name) and sibling.is_file():
            try:
                sibling.unlink()
            except OSError:
                pass


def _replace_folder(target: Path, files: dict[str, str]) -> tuple[bool, list[str]]:
    """Replace the folder *target* with one holding *files* (name -> text), whole; keep the old one on a failure.

    Returns whether it was written (``False``: every file already held its
    text, so nothing was touched) and the names of the entries the folder
    held that are not in *files*, which are copied into the new folder.
    """
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    _clear_stale(target)
    carried = sorted(path.name for path in target.iterdir() if path.name not in files) if target.is_dir() else []
    if target.is_dir() and all(_same_text(target / name, text) for name, text in files.items()):
        return False, carried
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=parent))
    try:
        os.chmod(staging, _default_dir_mode())
        for name, text in files.items():
            (staging / name).write_text(text, encoding="utf-8")
        for name in carried:
            source = target / name
            if source.is_dir() and not source.is_symlink():
                shutil.copytree(source, staging / name, symlinks=True)
            else:
                shutil.copy2(source, staging / name, follow_symlinks=False)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    old = parent / f".{target.name}.old-{uuid.uuid4().hex[:8]}" if target.exists() else None
    if old is not None:
        target.rename(old)
    try:
        staging.rename(target)
    except BaseException:
        if old is not None:
            old.rename(target)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)
    return True, carried


def _write_documents(written: Written, texts: dict[str, str]) -> None:
    """Update a page and its JSON index without replacing their media or sibling directories."""
    for path in written.values():
        if path.is_symlink() or path.parent.is_symlink():
            raise RunReportError(f"Report output must not be a symbolic link: {path}")
    for name, text in texts.items():
        _clear_stale_temporaries(written[name])
        if not _write_text_if_changed(written[name], text):
            written.unchanged.add(name)


def _write_model_index(model: Path, summaries: "dict[str, dict] | None" = None) -> Written:
    rows = run_index.build_model_index(model, summaries=summaries)
    reports = model / run_index.REPORTS_DIRNAME
    written = Written(
        model_index=reports / run_index.INDEX_MD_FILENAME, model_index_json=reports / run_index.INDEX_JSON_FILENAME
    )
    texts = {
        "model_index": run_index.render_model_index(model, rows),
        "model_index_json": json.dumps(run_index.model_index_document(model, rows), indent=2) + "\n",
    }
    _write_documents(written, texts)
    return written


def write_run_report(
    run_dir: "str | Path", *, model_dir: "str | Path | None" = None, rebuild_index: bool = True
) -> Written:
    """Write the summary and file index of *run_dir*, then rebuild its model's index.

    *model_dir* defaults to ``run_index.model_dir_of``; both are resolved.
    Returns the paths, ``report`` and ``index`` (and ``model_index`` and
    ``model_index_json`` with *rebuild_index*), and which were up to date.
    Raises :class:`RunReportError` for a refusal (nothing written).
    """
    run = Path(run_dir).resolve()
    model = Path(model_dir).resolve() if model_dir is not None else run_index.model_dir_of(run)
    _refuse(run, model)
    try:
        built = run_index.build_run_index(run, model_dir=model)
        summary = built["summary"]
        if summary["uses_run_reports"] and (
            summary["state"] == run_index.BUNDLE_UNREADABLE or summary["manifest_status"] is not None
        ):
            verify_report_layout(run)
    except (ReportLayoutError, ResultBundleError) as exc:
        raise RunReportError(f"{exc} {_NOTHING_WRITTEN}") from exc
    report = model / summary["report_path"]
    folder = report.parent
    page = run_index.render_run_report(run, model_dir=model, report_dir=folder, index=built)
    document = {key: value for key, value in built.items() if key != "summary"}
    texts = {"report": page, "index": json.dumps(document, indent=2) + "\n"}
    written = Written(report=report, index=folder / run_index.INDEX_JSON_FILENAME)
    written._summary = summary
    if summary["uses_run_reports"]:
        # The folder may contain gigabytes of video. Only replace the two documents.
        _write_documents(written, texts)
    else:
        changed, kept = _replace_folder(folder, {written[key].name: text for key, text in texts.items()})
        written.kept = kept
        if not changed:
            written.unchanged.update(texts)
        elif kept:
            print(f"kept in {folder} (not written by run_report, carried into the rebuilt folder): {', '.join(kept)}")
    if rebuild_index:
        index = _write_model_index(model, {summary["path"]: summary})
        written.update(index)
        written.unchanged |= index.unchanged
    return written


@dataclass
class ModelReports:
    """What :func:`write_model_reports` did: the reports rewritten, those up to date, the runs that failed, the index."""

    reports: list[Path] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)
    index: Written = field(default_factory=Written)


def write_model_reports(model_dir: "str | Path") -> ModelReports:
    """Write the report folder of every run of the model at *model_dir*, then its index.

    Runs that reused no trunk node (no ``ancestors/``) go first, so a
    reused node's link to its trunk run's report resolves.  A run whose
    report cannot be built is listed in ``failed``. Other runs and the model
    index are refreshed independently.
    """
    model = Path(model_dir).resolve()
    _refuse(None, model)
    result = ModelReports()
    summaries: dict[str, dict] = {}
    runs = sorted(run_index.discover_runs(model), key=lambda run: (run / ANCESTORS_DIRNAME).is_dir())
    for run in runs:
        try:
            written = write_run_report(run, model_dir=model, rebuild_index=False)
        except Exception as exc:  # noqa: BLE001 - one run must never cost the model the others' reports
            result.failed.append((run, f"{type(exc).__name__}: {exc}"))
            continue
        if isinstance(written._summary, dict) and isinstance(written._summary.get("path"), str):
            summaries[written._summary["path"]] = written._summary
        (result.unchanged if "report" in written.unchanged else result.reports).append(written["report"])
    result.index = _write_model_index(model, summaries or None)
    return result


def _print(written: Written) -> None:
    for name, path in written.items():
        print(f"{'unchanged' if name in written.unchanged else 'written'}: {path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", type=Path, help="the run to report (omit with --model-dir: every run)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="the model directory, LOG_BASE/<species>/<embodiment> (default with RUN_DIR: by its layout)",
    )
    return parser


def main(argv: "Sequence[str] | None" = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.run_dir is None and args.model_dir is None:
        parser.error("name a RUN_DIR, or --model-dir for every run of a model")
    try:
        if args.run_dir is not None:
            _print(write_run_report(args.run_dir, model_dir=args.model_dir))
            return 0
        result = write_model_reports(args.model_dir)
    except RunReportError as exc:
        # The CLI boundary is where a refusal becomes an exit status.
        raise SystemExit(str(exc)) from exc
    for path in result.reports:
        print(f"written: {path}")
    for path in result.unchanged:
        print(f"unchanged: {path}")
    _print(result.index)
    for run, error in result.failed:
        print(
            f"not written (its previous report, if any, is kept): {run}: {error}; rerun "
            f"`python -m environments.shared.scripts.run_report {run}` to see it again"
        )
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
