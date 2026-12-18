"""Read-only console diagnostics for a judged or reused training stage."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..curriculum.hold_panel import HOLD_COUNTS
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND, STANCE_HEADING_REPORT_JSON
from ..file_io import read_json_object
from ..model_id import ModelId
from ..run_layout import stage_file
from ..species_names import model_display_name
from .stage_artifacts import stance_heading_stage_result


def _hold_details(stage_dir: Path, results: Mapping[str, Any], verdict: Mapping[str, Any] | None) -> str:
    """Only display details for the certificate behind this stage's recorded result.

    The shared judge saves grouped statistics only for admitted certificates.
    A failed roll or refused report can leave an older file in the directory.
    Never use that file to fill a gap or turn a displayed number into a verdict.
    """
    from ..result_bundle import read_gate_verdict
    from .stance_report import render_hold_summary

    if results.get("stance_heading_n_seeds") is None:
        return ""
    report = read_json_object(stage_file(stage_dir, STANCE_HEADING_REPORT_JSON))
    if verdict is None:
        verdict = read_gate_verdict(stage_dir)
    if not report or not verdict:
        return ""
    # The report repeats the panel results next to the episode rows. Withhold
    # the table if its cells disagree with the grouped result, even on reuse.
    panels = [{**cell["result"], "yaw_deg": cell["yaw_deg"]} for cell in report["headings"]]
    if not panels or panels != report["result"]["per_heading"]:
        return ""
    handoff = report.get("handoff") or {}
    recorded = stance_heading_stage_result(report)
    # Earlier verdicts predate the explicit panel dimensions. Still require
    # every original grouped statistic and all handoff and gate bindings.
    if not any(key in report or key in results for key in HOLD_COUNTS):
        for key in (*HOLD_COUNTS, "clean_stance_lcb_threshold"):
            recorded.pop(key, None)
    if (
        not recorded
        or verdict["passed"] is not results.get("publication_gate_passed")
        or report.get("passed") is not verdict["passed"]
        or any(report.get(key) != verdict[key] for key in ("gate_sha256", "task_sha256"))
        or any(
            not verdict[key] or handoff.get(key) != verdict[key]
            for key in ("checkpoint_sha256", "normalization_sha256")
        )
        or any(results.get(key) != value for key, value in recorded.items())
    ):
        return ""
    return render_hold_summary(report)


def print_stage_diagnostics(
    stage_dir: Path,
    results: Mapping[str, Any] | None = None,
    *,
    model_id: ModelId,
    reused_verdict: Mapping[str, Any] | None = None,
) -> None:
    """Show existing evidence before the notebook can disconnect, without blocking publication."""
    if reused_verdict is not None:
        # Reuse accepted the verdict itself. Its nested stage result supplies
        # summary statistics only and must never override that decision.
        saved = reused_verdict.get("stage_result")
        results = {
            **(saved if isinstance(saved, Mapping) else {}),
            "gate_kind": reused_verdict.get("gate_kind"),
            "publication_gate_passed": reused_verdict.get("passed"),
            "gate_failures": reused_verdict.get("failures"),
        }
    if isinstance(results, Mapping) and results.get("gate_kind") == STANCE_HEADING_GATE_KIND:
        passed = results.get("publication_gate_passed")
        status = "PASS" if passed is True else "FAIL" if passed is False else "unavailable"
        print(f"\nHold panel — {model_display_name(model_id)} — {status}")
        try:
            details = _hold_details(stage_dir, results, reused_verdict)
        except Exception:  # noqa: BLE001 - an optional report must never prevent bundle publication.
            details = ""
        if details:
            print(details)
        else:
            print(f"No matching hold details available. Check {STANCE_HEADING_REPORT_JSON} and gate_verdict.json.")
            failures = results.get("gate_failures")
            if isinstance(failures, list):
                for reason in failures[:3]:
                    print(f"  - {reason}")
    try:
        from .saturation_summary import render_saturation_summary

        if block := render_saturation_summary(stage_dir):
            print(block)
    except Exception as exc:  # noqa: BLE001 - a saturation summary must never prevent bundle publication.
        print(f"Actuator saturation summary unavailable ({type(exc).__name__}).")
    if model_id.embodiment == "robot":
        try:
            from .robot_summary import render_robot_health_summary

            if advisory := render_robot_health_summary(stage_dir):
                print(advisory)
        except Exception as exc:  # noqa: BLE001 - a drive advisory must never prevent bundle publication.
            print(f"Robot drive diagnostics unavailable ({type(exc).__name__}).")
