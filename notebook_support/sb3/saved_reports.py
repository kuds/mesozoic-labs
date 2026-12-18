"""Read existing SB3 results without importing a trainer or opening a policy."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from environments.shared.file_io import read_json_object
from environments.shared.model_id import ModelId
from environments.shared.run_layout import (
    DEFAULT_PROVENANCE_NAME,
    FIGURES_DIRNAME,
    REPLAYS_DIRNAME,
    TRAINING_HISTORY_DIRNAME,
    RunLayout,
)
from environments.shared.stage_manifest import find_stage_dir, load_stage_manifest
from notebook_support.sb3.marine_training import SPECIES as SWIMMERS


def _artifact(path: Path) -> Path:
    # All candidates are constructed under the resolved run directory here.
    # Never follow links into other runs, checkpoints or mounted Drive files.
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing a linked report artifact at {path}.")
    return path


def _check_screen(root: Path, model_id: ModelId, behavior: str) -> dict:
    # A copied reports folder may retain its identity even without screen.json.
    candidates = [_artifact(root / "screen.json"), _artifact(root / "reports" / "summary.json")]
    metadata = [path for path in candidates if path.is_file()]
    if not metadata:
        raise ValueError("The report needs screen.json or reports/summary.json metadata.")
    metrics = {}
    protocol = None
    for path in metadata:
        screen = read_json_object(path)
        if not screen:
            raise ValueError(f"Invalid report metadata in {path.name}.")
        screen.setdefault("embodiment", "anatomical")
        if screen.get("behavior") != behavior or not model_id.matches(screen):
            raise ValueError(
                f"This report is for {screen.get('species')} / {screen.get('behavior')}. Check your selection."
            )

        plant = screen.get("plant", {})
        if not isinstance(plant, dict):
            raise ValueError(f"Invalid swimmer plant in {path.name}.")
        identity = (plant.get("sha256", screen.get("plant_sha256")), screen.get("command_schema"))
        if protocol is not None and protocol != identity:
            raise ValueError("The screen and report disagree on the evaluated plant or command schema.")
        protocol = identity

        # The report can select an earlier checkpoint over the final screen.
        # Keep its checkpoint and measurements together, even for copied reports.
        if path.name == "screen.json":
            policy = screen.get("policy", {})
            if isinstance(policy, dict):
                metrics = {**policy, "checkpoint": screen.get("checkpoint")}
        elif "selected" in screen:
            metrics = screen["selected"] if isinstance(screen["selected"], dict) else {}
    return metrics


@dataclass(frozen=True)
class _Report:
    root: Path
    summary: Path
    plots: tuple[Path, ...]
    replays: tuple[Path, ...]
    record: dict


#: The training-history pages that show actuator saturation: the gate's saturation flags with the actuator each names
#: and the training rollouts' per-actuator shares, then each actuator's commands, at-rail episodes and saturated share.
SATURATION_FIGURES: tuple[str, ...] = ("02_saturation.png", "13_commands.png")


def _stage_reports(stage_dir: Path) -> Path:
    """Resolve this stage's own run, including a handoff reused from another run."""
    stage = _artifact(Path(stage_dir).absolute())
    layout = RunLayout.for_stage(stage)
    _artifact(layout.run_dir / DEFAULT_PROVENANCE_NAME)
    return _artifact(layout.stage_reports(stage))


def saturation_figures(stage_dir: Path, prefix: str = "") -> tuple["Media", ...]:
    """The stage's saturation pages (:data:`SATURATION_FIGURES`) that exist, as selectable figures."""
    pages = _artifact(_stage_reports(stage_dir) / FIGURES_DIRNAME / TRAINING_HISTORY_DIRNAME)
    return _media(_saved_files(pages / name for name in SATURATION_FIGURES), prefix)


def _saved_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(path for path in paths if _artifact(path).is_file())


def _stage_charts(reports: Path) -> list[Path]:
    figures = _artifact(reports / FIGURES_DIRNAME)
    charts = [figures / name for name in ("training_curves.png", "gate_progress.png", "command_tracking.png")]
    charts.extend(figures / TRAINING_HISTORY_DIRNAME / name for name in SATURATION_FIGURES)
    return charts


def _videos(stage: Path) -> tuple[Path, ...]:
    """Prefer each saved replay over a same-named legacy copy in the stage root."""
    # Inspect only local paths. Loading the reporting package would require
    # training dependencies even when just viewing a saved run.
    videos: dict[str, Path] = {}
    for directory in (_artifact(stage / REPLAYS_DIRNAME), stage):
        for video in _saved_files(sorted(directory.glob("*.mp4"))):
            videos.setdefault(video.name, video)
    return tuple(videos.values())


def _report(directory: Path, model_id: ModelId, behavior: str) -> _Report:
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError("Choose an existing absolute run directory.")
    root = directory.resolve()
    if model_id.species in SWIMMERS:
        reports = root / "reports"
        summary = _artifact(reports / "summary.md")
        if not summary.is_file():
            raise ValueError("Choose a completed run directory containing reports/summary.md.")
        record = _check_screen(root, model_id, behavior)
        charts = [reports / "report.png", reports / "learning.png"]
        replays = _saved_files(sorted(_artifact(root / "evaluation").glob("policy-*.png")))
    else:
        provenance = _artifact(root / DEFAULT_PROVENANCE_NAME)
        if not provenance.is_file():
            raise ValueError("Choose a completed run directory containing provenance.json.")
        record = read_json_object(provenance) or {}
        if not record or not model_id.matches(record):
            raise ValueError(f"The run's provenance.json does not identify {model_id}.")
        target = load_stage_manifest(model_id).resolve_behavior(behavior)
        if str(record.get("target_deliverable")) != target.key:
            raise ValueError(f"The recorded target deliverable does not match {behavior!r}.")
        layout = RunLayout(root, provenance=record)
        # Report generation is best-effort. The original training summary is part of the bundle.
        summary = _artifact(root / "training_summary.txt")
        if layout.uses_run_reports:
            page = _artifact(layout.summary_path)
            if page.is_file():
                summary = page
        if not summary.is_file():
            raise ValueError(f"The run is missing {summary.name}.")
        stage = _artifact(find_stage_dir(root, target.reference))
        reports = _artifact(layout.stage_reports(stage))
        charts = _stage_charts(reports)
        replays = _videos(reports)
    return _Report(root, summary, _saved_files(charts), replays, record)


def validate_report(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Check the selected run before making it available for display."""
    _report(directory, model_id, behavior)


def _show_summary(summary: Path, *, display_inline: bool = True) -> None:
    text = summary.read_text(encoding="utf-8")
    # Generated Markdown uses headings and tables. Show links, HTML and math as
    # plain text. Raw MIME avoids IPython interpreting a string as a file or URL.
    if (
        display_inline
        and summary.suffix == ".md"
        and not any(token in text for token in ("<", "[", "&", "$", "\\", "://"))
    ):
        from IPython.display import display

        display({"text/markdown": text}, raw=True)
    else:
        print(text)


@dataclass(frozen=True)
class Media:
    """A selectable figure or replay. Live charts use their source stage directory as the path."""

    label: str
    path: Path
    show: Callable[[], None] = field(repr=False)


def _show_file(path: Path) -> None:
    # A user can keep the selection and display a single item in a later cell.
    # Recheck the path before reading it, even though discovery already validated it.
    if not _artifact(path).is_file():
        raise ValueError(f"Missing report artifact at {path}.")
    from IPython.display import Image, display

    if path.suffix == ".mp4":
        from IPython.display import Video

        display(Video(str(path), embed=True, html_attributes="controls loop autoplay muted"))
    else:
        display(Image(filename=str(path), width=1050))


def _media(paths: tuple[Path, ...], prefix: str = "") -> tuple[Media, ...]:
    return tuple(Media(prefix + path.name, path, partial(_show_file, path)) for path in paths)


def plots(directory: Path, model_id: ModelId, behavior: str) -> tuple[Media, ...]:
    """List the selected run's charts without reading any image data."""
    return _media(_report(directory, model_id, behavior).plots)


def replays(directory: Path, model_id: ModelId, behavior: str) -> tuple[Media, ...]:
    """List the selected run's trial figures or videos without loading a policy."""
    return _media(_report(directory, model_id, behavior).replays)


def stage_plots(stage_dir: Path, label: str) -> tuple[Media, ...]:
    """List a completed stage's charts without drawing new ones."""
    return _media(_saved_files(_stage_charts(_stage_reports(stage_dir))), f"{label} · ")


def stage_replays(stage_dir: Path, label: str) -> tuple[Media, ...]:
    """List videos for a certified stage, including a stage reused from an earlier run."""
    return _media(_videos(_stage_reports(stage_dir)), f"{label} · ")


def display_media(items: tuple[Media, ...], kind: str, *, display_inline: bool = True) -> None:
    if not items:
        print(f"No saved {kind} for this selection.")
    for item in items:
        if display_inline:
            print(item.label)
            item.show()
        else:
            print(item.path)


def _recorded_stage(report: _Report, model_id: ModelId) -> dict:
    """Read just the requested stage. A partial bundle may publish a different primary checkpoint."""
    provenance = report.record
    target = str(provenance["target_deliverable"])
    checkpoint = None
    for field_name in ("selected_checkpoints", "deliverables"):
        records = provenance.get(field_name)
        if isinstance(records, dict) and isinstance(records.get(target), dict):
            checkpoint = records[target].get("model_path")
            if checkpoint:
                break

    metrics = {}
    path = _artifact(RunLayout(report.root, provenance=provenance).summary_json)
    if path.is_file():
        summary = read_json_object(path)
        if not summary or not model_id.matches(summary) or summary.get("run_id") != provenance.get("run_id"):
            raise ValueError("The saved summary does not match this run.")
        stages = summary.get("stages")
        if not isinstance(stages, dict) or not isinstance(stages.get(target, {}), dict):
            raise ValueError("Invalid stage metrics in summary.json.")
        metrics = stages.get(target, {})

    roles = provenance.get("seed_roles")
    return {
        "source": "recorded",
        "checkpoint": checkpoint,
        "n_episodes": provenance.get("evaluation_episodes") if metrics else None,
        "seed": roles.get("publication_evaluation") if metrics and isinstance(roles, dict) else None,
        "metrics": metrics,
    }


def display_summary(directory: Path, model_id: ModelId, behavior: str, *, display_inline: bool = True) -> dict:
    """Show and return recorded measurements. Recorded checkpoint paths are labels only."""
    report = _report(directory, model_id, behavior)
    if model_id.species in SWIMMERS:
        # Each trial covers two timesteps. Keep paired trial counts distinct from episodes.
        result = {
            "source": "recorded",
            "checkpoint": report.record.get("checkpoint"),
            "n_episodes": None,
            "seed": None,
            "metrics": report.record,
        }
    else:
        result = _recorded_stage(report, model_id)
    _show_summary(report.summary, display_inline=display_inline)
    return result


def display_plots(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Show saved training and evaluation plots without recomputing them."""
    display_media(plots(directory, model_id, behavior), "plots")


def display_replays(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Show the selected run's saved trial figures or videos without opening a policy."""
    display_media(replays(directory, model_id, behavior), "replays")


def display_report(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Show the summary, learning plots and one example from a single validated snapshot."""
    report = _report(directory, model_id, behavior)
    _show_summary(report.summary)
    display_media(_media(report.plots), "plots")
    display_media(_media(report.replays[:1]), "replays")
