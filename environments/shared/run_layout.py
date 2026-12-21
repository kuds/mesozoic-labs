"""Locations of generated reports and their inputs for one training run.

New runs opt in through their recorded provenance. A directory named
``reports`` alone never changes an existing bundle's integrity rules.
Keep this module usable by the notebook and lightweight report readers.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .file_io import atomic_write_text, read_json_object

DEFAULT_PROVENANCE_NAME = "provenance.json"
DEFAULT_MANIFEST_NAME = "artifact_manifest.json"
REPORT_LAYOUT_KEY = "report_layout"
REPORT_LAYOUT = "run/v1"
ARTIFACT_LAYOUT_KEY = "artifact_layout"
ARTIFACT_LAYOUT = "stages/v1"
STAGES_DIRNAME = "stages"
PUBLICATION_DIRNAME = "publication"
CHECKPOINTS_DIRNAME = "checkpoints"
FINAL_PAIR_SUFFIX = "_final"
TRAINING_DIRNAME = "training"
EVALUATION_DIRNAME = "evaluation"
CONFIG_DIRNAME = "config"
REPORTS_DIRNAME = "reports"
FIGURES_DIRNAME = "figures"
TRAINING_HISTORY_DIRNAME = "training_history"
REPLAYS_DIRNAME = "replays"
MEDIA_STATUS_FILENAME = "media_status.json"
STAGE_CONFIG_FILENAME = "stage_config.json"
GATE_RESOLUTION_FILENAME = "gate_resolution.json"
RECOVERY_REFERENCE_FILENAME = "recovery_reference.json.gz"
HOLD_PANEL_CSV = "hold_panel_selected.csv"
TRAIN_EPISODES_FILENAME = "train_episodes.csv"
EVAL_EPISODES_FILENAME = "eval_episodes.csv"
POLICY_PROBE_FILENAME = "policy_probe.npz"
EPISODE_LEDGERS = (EVAL_EPISODES_FILENAME, TRAIN_EPISODES_FILENAME)
TRAINING_HISTORY_FILES = (
    "evaluations.npz",
    "diagnostics.npz",
    POLICY_PROBE_FILENAME,
    "gate_progress.npz",
    *EPISODE_LEDGERS,
)
TRAINING_HISTORY_HTML = "training_history.html"
SUMMARY_FILENAME = "summary.md"
LEGACY_REPORT_FILENAME = "report.md"
INDEX_JSON_FILENAME = "index.json"
README_FILENAME = "README.md"


def evaluation_filename(checkpoint_label: str) -> str:
    return f"evaluation_{checkpoint_label}.csv"


def recovery_filename(panel: str, controller: str) -> str:
    return f"recovery_{panel}_{controller}.csv"


SELECTED_EVIDENCE_CSV = evaluation_filename("selected")
FINAL_EVIDENCE_CSV = evaluation_filename("final")
RECOVERY_PANEL_CSV = recovery_filename("episodes", "policy")
RECOVERY_SHOVES_CSV = recovery_filename("shoves", "policy")


#: Ignore the same OS metadata when initializing a run and verifying its manifest.
_IGNORED_LITTER_NAMES = (".DS_Store", "._*", ".nfs*", "Thumbs.db", ".directory")
_IGNORED_LITTER_DIRECTORIES = (".ipynb_checkpoints",)


def is_ignored_litter(path: Path, run_path: Path) -> bool:
    """Whether *path* (under *run_path*) is litter neither hashed nor rejected."""
    relative = path.relative_to(run_path)
    if any(part in _IGNORED_LITTER_DIRECTORIES for part in relative.parts[:-1]):
        return True
    return any(fnmatch.fnmatchcase(relative.name, pattern) for pattern in _IGNORED_LITTER_NAMES)


class ReportLayoutError(ValueError):
    """A run location is ambiguous or could redirect writes into other files."""


def _checked_directory(parent: Path, name: str, kind: str = "Artifact") -> Path:
    """Keep sealed evidence separate from the replaceable report tree."""
    path = parent / name
    if path.is_symlink():
        raise ReportLayoutError(f"{kind} directory must not be a symbolic link: {path}")
    return path


def report_directory(parent: Path, name: str) -> Path:
    return _checked_directory(parent, name, "Report")


_reading_stages: ContextVar[Path | None] = ContextVar("reading_stages", default=None)


@dataclass(frozen=True)
class RunLayout:
    """Resolve paths from the run's recorded layout, including historical runs."""

    run_dir: Path
    provenance: Mapping[str, object] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def for_stage(cls, stage_dir: str | Path) -> RunLayout:
        parent = _stage_path(stage_dir).parent
        if parent.name == STAGES_DIRNAME:
            candidate = cls(parent.parent)
            if candidate.uses_stages:
                return candidate
        return cls(parent)

    @cached_property
    def _record(self) -> Mapping[str, object]:
        record = self.provenance
        if record is None:
            path = self.run_dir / DEFAULT_PROVENANCE_NAME
            if path.is_symlink():
                raise ReportLayoutError(f"Provenance must not be a symbolic link: {path}")
            record = read_json_object(path)
            if record is None and path.exists():
                raise ReportLayoutError(f"Cannot determine the report layout from {path}")
        if record is not None and ARTIFACT_LAYOUT_KEY in record and record[ARTIFACT_LAYOUT_KEY] != ARTIFACT_LAYOUT:
            raise ReportLayoutError(f"Unsupported artifact layout in {self.run_dir}: {record[ARTIFACT_LAYOUT_KEY]!r}")
        return record or {}

    @property
    def uses_run_reports(self) -> bool:
        return self._record.get(REPORT_LAYOUT_KEY) == REPORT_LAYOUT

    @property
    def uses_stages(self) -> bool:
        return self._record.get(ARTIFACT_LAYOUT_KEY) == ARTIFACT_LAYOUT

    def can_initialize(self) -> bool:
        """Only an empty run, possibly with notes or OS metadata, can adopt the current layout."""
        return not self.run_dir.exists() or all(
            child.name == README_FILENAME
            or is_ignored_litter(child, self.run_dir)
            or child.name in _IGNORED_LITTER_DIRECTORIES
            for child in self.run_dir.iterdir()
        )

    def require_training_layout(self, *, managed: bool = False) -> None:
        """Refuse historical bundles before starting a session or writing a stage."""
        provenance = self.run_dir / DEFAULT_PROVENANCE_NAME
        if not provenance.exists() and not provenance.is_symlink():
            # An unmanaged CLI stage can live beside other standalone stages.
            if (managed and self.can_initialize()) or (not managed and not self.manifest_path.exists()):
                return
        if not (self.uses_stages and self.uses_run_reports):
            raise ReportLayoutError(
                f"{self.run_dir} uses an older run layout or lacks its provenance. "
                "Start a fresh RUN_ID or --output-dir for training. Use the original revision to resume in place. "
                "For a widened checkpoint, run preflight on a fresh ID before writing under stages/."
            )

    @contextmanager
    def reading_stages(self) -> Iterator[None]:
        """Let the stage readers share one provenance read during an index scan on Drive."""
        token = _reading_stages.set(self.stages_dir if self.uses_stages else None)
        try:
            yield
        finally:
            _reading_stages.reset(token)

    @property
    def stages_dir(self) -> Path:
        return _checked_directory(self.run_dir, STAGES_DIRNAME) if self.uses_stages else self.run_dir

    @property
    def publication_dir(self) -> Path:
        return _checked_directory(self.run_dir, PUBLICATION_DIRNAME) if self.uses_stages else self.run_dir

    @property
    def summary_json(self) -> Path:
        return self.publication_dir / "summary.json"

    @property
    def results_csv(self) -> Path:
        return self.publication_dir / "collected_results.csv"

    @property
    def manifest_path(self) -> Path:
        if self.uses_stages:
            current = self.publication_dir / DEFAULT_MANIFEST_NAME
            other = self.run_dir / DEFAULT_MANIFEST_NAME
        else:
            current = self.run_dir / DEFAULT_MANIFEST_NAME
            other = self.run_dir / PUBLICATION_DIRNAME / DEFAULT_MANIFEST_NAME
        if other.is_file() or other.is_symlink():
            raise ReportLayoutError(f"Manifest location conflicts with the layout in {self.run_dir}: {other}")
        if current.is_symlink():
            raise ReportLayoutError(f"Manifest must not be a symbolic link: {current}")
        return current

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
        stage = _stage_path(stage_dir)
        if stage.parent != self.stages_dir or stage.name in ("", ".."):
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
            f"The generated reports can be rebuilt. Use `{self.manifest_path.relative_to(self.run_dir).as_posix()}` "
            "to verify the training records.\n",
        )


def _stage_path(stage_dir: str | Path) -> Path:
    stage = Path(stage_dir)
    if not stage.is_absolute() and stage.absolute().parent.name == STAGES_DIRNAME and not stage.parent.name:
        return stage.absolute()
    return stage


_CONFIG_FILES = frozenset(
    {
        STAGE_CONFIG_FILENAME,
        "task_fingerprint.json",
        "plant_identity.json",
        GATE_RESOLUTION_FILENAME,
        RECOVERY_REFERENCE_FILENAME,
    }
)
_TRAINING_FILES = frozenset(
    {
        "progress.json",
        "hop_watch.json",
        "metrics.json",
        "tensorboard",
        *EPISODE_LEDGERS,
        "robot_calibration.json",
        "robot_hardware.json",
        "robot_rating_profile.json",
    }
)


def stage_bucket(name: str) -> str:
    """Canonical subdirectory for a logical stage filename in a structured run."""
    if name in _CONFIG_FILES:
        return CONFIG_DIRNAME
    if name in _TRAINING_FILES or name.endswith(".npz") or name.startswith("eval_robot_"):
        return TRAINING_DIRNAME
    return EVALUATION_DIRNAME


@dataclass(frozen=True)
class StageLayout:
    """Stage-relative locations. Historical and standalone stages stay flat."""

    stage_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_dir", _stage_path(self.stage_dir))

    @cached_property
    def structured(self) -> bool:
        parent = self.stage_dir.parent
        if parent.name != STAGES_DIRNAME or (
            parent != _reading_stages.get() and not RunLayout(parent.parent).uses_stages
        ):
            return False
        if self.stage_dir.is_symlink() or self.stage_dir.parent.is_symlink():
            raise ReportLayoutError(f"Stage directory must not be a symbolic link: {self.stage_dir}")
        return True

    @property
    def checkpoints(self) -> Path:
        return _checked_directory(self.stage_dir, CHECKPOINTS_DIRNAME) if self.structured else self.stage_dir / "models"

    @property
    def config(self) -> Path:
        return _checked_directory(self.stage_dir, CONFIG_DIRNAME) if self.structured else self.stage_dir

    @property
    def training(self) -> Path:
        return _checked_directory(self.stage_dir, TRAINING_DIRNAME) if self.structured else self.stage_dir

    @property
    def evaluation(self) -> Path:
        return _checked_directory(self.stage_dir, EVALUATION_DIRNAME) if self.structured else self.stage_dir

    def file(self, name: str) -> Path:
        """Translate a logical stage filename to its location for this generation."""
        if name == "models":
            return self.checkpoints
        directory = _checked_directory(self.stage_dir, stage_bucket(name)) if self.structured else self.stage_dir
        return directory / name


def stage_file(stage_dir: str | Path, name: str) -> Path:
    return StageLayout(Path(stage_dir)).file(name)
