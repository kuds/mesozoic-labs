"""Check the generated reports that the training evidence manifest deliberately excludes."""

from environments.shared.file_io import read_json_object
from environments.shared.reporting import run_index
from environments.shared.result_bundle import ANCESTORS_DIRNAME
from environments.shared.run_layout import INDEX_JSON_FILENAME, RunLayout
from environments.shared.species_names import require_model_id
from notebook_support.sb3.saved_reports import validate_report


def verify_reports(run_dir, config, *, sealed):
    """Check the same inventory and page as run_report, without rewriting a sealed transfer."""
    layout = RunLayout(run_dir)
    index = read_json_object(layout.reports_dir / INDEX_JSON_FILENAME)
    if not layout.uses_run_reports or not layout.summary_path.is_file() or not index:
        raise ValueError("Missing or invalid run report. Expected reports/summary.md and reports/index.json")
    validate_report(run_dir, require_model_id(config.species, config.embodiment), config.behavior)
    built = run_index.build_run_index(run_dir)
    if (
        built["run_id"] != run_dir.name
        or built["state"] != run_index.COMPLETE
        or config.behavior not in built["stages"]
    ):
        raise ValueError("Run report does not identify the complete target run")
    if unfinished := built["summary"]["unfinished_media"]:
        raise ValueError(f"Unfinished report media for {', '.join(unfinished)}")
    for stage, inventory in built["stages"].items():
        presentation = inventory["presentation"]
        if missing := presentation["missing"] + presentation["missing_probes"]:
            raise ValueError(f"Missing report outputs for {stage}: {', '.join(missing)}")

    # A sealed retry restores only this run. The renderer otherwise adds
    # fresh warnings about the absence of the original prerequisite runs.
    if sealed and isinstance(index.get("warnings"), list):
        built["warnings"] = [
            warning
            for warning in built["warnings"]
            if not warning.startswith(f"{ANCESTORS_DIRNAME}/") or warning in index["warnings"]
        ]
    if index != {key: value for key, value in built.items() if key != "summary"}:
        raise ValueError("Stale or invalid reports/index.json")
    page = run_index.render_run_report(run_dir, report_dir=layout.reports_dir, index=built)
    if layout.summary_path.read_text(encoding="utf-8") != page:
        raise ValueError("Stale or invalid reports/summary.md")
