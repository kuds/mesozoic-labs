"""Read existing SB3 results without importing a trainer or opening a policy."""

from pathlib import Path

from environments.shared.file_io import read_json_object
from environments.shared.model_id import ModelId
from environments.shared.stage_manifest import find_stage_dir, load_stage_manifest
from notebooks.marine_training import SPECIES as SWIMMERS


def _artifact(path: Path) -> Path:
    # All candidates are constructed under the resolved run directory here.
    # Never follow links into other runs, checkpoints or mounted Drive files.
    if path.resolve() != path:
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


def _report(directory: Path, model_id: ModelId, behavior: str) -> tuple[Path, list[Path]]:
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
        trials = sorted(_artifact(root / "evaluation").glob("policy-*.png"))
        charts.extend(trials[:1])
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
        figures = find_stage_dir(root, target.reference) / "figures"
        charts = [figures / name for name in ("training_curves.png", "gate_progress.png", "command_tracking.png")]
    return summary, [chart for chart in charts if _artifact(chart).is_file()]


def validate_report(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Check the selected run before making it available for display."""
    _report(directory, model_id, behavior)


def display_report(directory: Path, model_id: ModelId, behavior: str) -> None:
    """Recheck the selection and show the saved summary and up to three figures."""
    summary, charts = _report(directory, model_id, behavior)
    from IPython.display import Image, display

    text = summary.read_text(encoding="utf-8")
    # Generated Markdown uses headings and tables. Show links, HTML and math as
    # plain text. Raw MIME avoids IPython interpreting a string as a file or URL.
    if summary.suffix == ".md" and not any(token in text for token in ("<", "[", "&", "$", "\\", "://")):
        display({"text/markdown": text}, raw=True)
    else:
        print(text)
    for chart in charts:
        display(Image(filename=str(chart), width=1050))
