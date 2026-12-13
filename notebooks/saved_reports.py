"""Read existing SB3 results without importing a trainer or opening a policy."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from environments.shared.file_io import read_json_object
from environments.shared.model_id import ModelId
from environments.shared.stage_manifest import find_stage_dir, load_stage_manifest
from notebooks.marine_training import SPECIES as SWIMMERS


def _artifact(path: Path) -> Path:
    # All candidates are constructed under the resolved run directory here.
    # Never follow links into other runs, checkpoints or mounted Drive files.
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing a linked report artifact at {path}.")
    return path


def _check_screen(root: Path, model_id: ModelId, behavior: str) -> None:
    # A copied reports folder may retain its identity even without screen.json.
    candidates = [_artifact(root / "screen.json"), _artifact(root / "reports" / "summary.json")]
    metadata = [path for path in candidates if path.is_file()]
    if not metadata:
        raise ValueError("The report needs screen.json or reports/summary.json metadata.")
    for path in metadata:
        screen = read_json_object(path)
        if not screen:
            raise ValueError(f"Invalid report metadata in {path.name}.")
        # Only the original fin Hold screen predates both identity fields.
        if "species" not in screen and "behavior" not in screen and screen.get("screen_only") is True:
            screen.update(species="nanaimoteuthis_haggarti", behavior="hold")
        screen.setdefault("embodiment", "anatomical")
        if not model_id.matches(screen) or screen.get("behavior") != behavior:
            raise ValueError(
                f"This report is for {screen['species']} / {screen.get('behavior')}. Check your selection."
            )


@dataclass(frozen=True)
class _Report:
    summary: Path
    plots: tuple[Path, ...]
    replays: tuple[Path, ...]


def _saved_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(path for path in paths if _artifact(path).is_file())


def _videos(stage: Path) -> tuple[Path, ...]:
    """Prefer each saved replay over a same-named legacy copy in the stage root."""
    # Inspect only local paths. Loading the reporting package would require
    # training dependencies even when just viewing a saved run.
    videos: dict[str, Path] = {}
    for directory in (_artifact(stage / "replays"), stage):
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
        _check_screen(root, model_id, behavior)
        charts = [reports / "report.png", reports / "learning.png"]
        replays = _saved_files(sorted(_artifact(root / "evaluation").glob("policy-*.png")))
    else:
        provenance = _artifact(root / "provenance.json")
        if not provenance.is_file():
            raise ValueError("Choose a completed run directory containing provenance.json.")
        record = read_json_object(provenance)
        if not record or not model_id.matches(record):
            raise ValueError(f"The run's provenance.json does not identify {model_id}.")
        target = load_stage_manifest(model_id).resolve_behavior(behavior)
        if str(record.get("target_deliverable")) != target.key:
            raise ValueError(f"The recorded target deliverable does not match {behavior!r}.")
        summary = _artifact(root / "training_summary.txt")
        if not summary.is_file():
            raise ValueError(f"The run is missing {summary.name}.")
        stage = _artifact(find_stage_dir(root, target.reference))
        figures = _artifact(stage / "figures")
        charts = [figures / name for name in ("training_curves.png", "gate_progress.png", "command_tracking.png")]
        replays = _videos(stage)
    return _Report(summary, _saved_files(charts), replays)


def validate_report(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Check the selected run before making it available for display."""
    _report(directory, model_id, behavior)


def _show_summary(summary: Path) -> None:
    text = summary.read_text(encoding="utf-8")
    # Generated Markdown uses headings and tables. Show links, HTML and math as
    # plain text. Raw MIME avoids IPython interpreting a string as a file or URL.
    if summary.suffix == ".md" and not any(token in text for token in ("<", "[", "&", "$", "\\", "://")):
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


def stage_replays(stage_dir: Path, label: str) -> tuple[Media, ...]:
    """List videos for a certified stage, including a stage reused from an earlier run."""
    return _media(_videos(_artifact(stage_dir.absolute())), f"{label} · ")


def display_media(items: tuple[Media, ...], kind: str) -> None:
    if not items:
        print(f"No saved {kind} for this selection.")
    for item in items:
        print(item.label)
        item.show()


def display_summary(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Show just the selected run's recorded summary."""
    _show_summary(_report(directory, model_id, behavior).summary)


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
