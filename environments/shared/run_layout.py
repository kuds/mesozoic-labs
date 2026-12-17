"""Locations of generated reports and their inputs for one training run.

New runs opt in through their recorded provenance. A directory named
``reports`` alone never changes an existing bundle's integrity rules.
Keep this module usable by the notebook and lightweight report readers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .file_io import atomic_write_text, read_json_object

DEFAULT_PROVENANCE_NAME = "provenance.json"
DEFAULT_MANIFEST_NAME = "artifact_manifest.json"
REPORT_LAYOUT_KEY = "report_layout"
REPORT_LAYOUT = "run/v1"
REPORTS_DIRNAME = "reports"
FIGURES_DIRNAME = "figures"
TRAINING_HISTORY_DIRNAME = "training_history"
REPLAYS_DIRNAME = "replays"
SUMMARY_FILENAME = "summary.md"
LEGACY_REPORT_FILENAME = "report.md"
INDEX_JSON_FILENAME = "index.json"
README_FILENAME = "README.md"


class ReportLayoutError(ValueError):
    """The intended report location could point into training evidence."""


def report_directory(parent: Path, name: str) -> Path:
    """A derived output directory must never redirect writes to training data."""
    path = parent / name
    if path.is_symlink():
        raise ReportLayoutError(f"Report directory must not be a symbolic link: {path}")
    return path


@dataclass(frozen=True)
class RunLayout:
    """Resolve paths from the run's recorded layout, including historical runs."""

    run_dir: Path
    provenance: Mapping[str, object] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def for_stage(cls, stage_dir: str | Path) -> RunLayout:
        return cls(Path(stage_dir).parent)

    @cached_property
    def uses_run_reports(self) -> bool:
        record = self.provenance
        if record is None:
            path = self.run_dir / DEFAULT_PROVENANCE_NAME
            record = read_json_object(path)
            if record is None and (path.exists() or path.is_symlink()):
                raise ReportLayoutError(f"Cannot determine the report layout from {path}")
        return record is not None and record.get(REPORT_LAYOUT_KEY) == REPORT_LAYOUT

    @property
    def reports_dir(self) -> Path:
        return report_directory(self.run_dir, REPORTS_DIRNAME)

    def is_report_tree(self, path: Path) -> bool:
        """Only this run's top-level report directory can be skipped when scanning stages."""
        return path == self.run_dir / REPORTS_DIRNAME and self.uses_run_reports

    @property
    def summary_path(self) -> Path:
        return self.reports_dir / SUMMARY_FILENAME

    def stage_reports(self, stage_dir: str | Path) -> Path:
        """Where this stage keeps figures, training history, replays and media status."""
        stage = Path(stage_dir)
        if stage.parent != self.run_dir or stage.name in ("", ".."):
            raise ReportLayoutError(f"{stage} is not a stage of {self.run_dir}")
        return report_directory(self.reports_dir, stage.name) if self.uses_run_reports else stage

    def relative_to_model(self, model_dir: Path) -> Path:
        """Return the run's path under the model, outside the shared index."""
        relative = self.run_dir.relative_to(model_dir)
        if not relative.parts or relative.parts[0] == REPORTS_DIRNAME or ".." in relative.parts:
            raise ReportLayoutError(f"{self.run_dir} is no run under {model_dir}")
        return relative

    def report_path(self, model_dir: Path) -> Path:
        """The report page, including the mirrored location for unmarked runs."""
        relative = self.relative_to_model(model_dir)
        if self.uses_run_reports:
            return self.summary_path
        folder = report_directory(model_dir, REPORTS_DIRNAME)
        for part in relative.parts:
            folder = report_directory(folder, part)
        return folder / LEGACY_REPORT_FILENAME

    def write_readme(self) -> None:
        """Write a stable entry point before sealing, preserving user notes."""
        path = self.run_dir / README_FILENAME
        if path.exists() or path.is_symlink():
            return
        atomic_write_text(
            path,
            "# Training run\n\n"
            f"Open the [run report]({REPORTS_DIRNAME}/{SUMMARY_FILENAME}) for stage results, "
            "figures and replays. The report is generated after a bundle save.\n\n"
            f"The [file index]({REPORTS_DIRNAME}/{INDEX_JSON_FILENAME}) lists the run's artifacts. "
            f"The generated reports can be rebuilt. Use `{DEFAULT_MANIFEST_NAME}` to verify the training records.\n",
        )
