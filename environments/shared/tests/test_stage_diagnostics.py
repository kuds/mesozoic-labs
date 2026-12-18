"""The notebook reads evidence only after the shared gate has made its decision."""

import json
from copy import deepcopy

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import print_stage_diagnostics
from environments.shared.reporting.stage_artifacts import _apply_stage_gate
from environments.shared.reporting.stance_report import write_stance_heading_report
from environments.shared.result_bundle import read_gate_verdict

from .stance_heading_helpers import HEADING_CURRICULUM, heading_report, seed52_like_report

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")


def _judge(directory, report):
    results = {}
    _apply_stage_gate(
        stage=1,
        stage_config={"curriculum_kwargs": HEADING_CURRICULUM},
        stage_results=results,
        stance_report=report,
        stage_dir=directory,
        model_id=TYRANNOSAURUS_REX,
    )
    return results


@pytest.mark.parametrize("passed", [True, False])
def test_new_and_reused_results_show_same_bound_without_rejudging(tmp_path, monkeypatch, capsys, passed):
    from environments.shared.reporting import gates

    report = (heading_report if passed else seed52_like_report)(tmp_path)
    write_stance_heading_report(tmp_path, report)
    result = _judge(tmp_path, report)
    assert result["publication_gate_passed"] is passed
    verdict = read_gate_verdict(tmp_path)
    assert verdict is not None
    snapshot = deepcopy(result)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(gates, "evaluate_stage_gate", lambda *a, **kw: pytest.fail("display re-judged the gate"))
    print_stage_diagnostics(tmp_path, result, model_id=TYRANNOSAURUS_REX)
    summary = capsys.readouterr().out
    print_stage_diagnostics(tmp_path, model_id=TYRANNOSAURUS_REX, reused_verdict=verdict)
    assert capsys.readouterr().out == summary
    assert "Hold panel — Tyrannosaurus rex (Anatomical) — " + ("PASS" if passed else "FAIL") in summary
    assert "unique reset seeds 40 (minimum 40)" in summary and "policy episodes 240" in summary
    assert ("40/40" if passed else "0/40") in summary
    assert ("0.9278" if passed else "0.0000") in summary
    assert ("Episode failures by criterion" in summary) is not passed
    assert result == snapshot
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files


def test_missing_mismatched_and_refused_evidence_cannot_supply_statistics(tmp_path, capsys):
    report = heading_report(tmp_path)
    results = _judge(tmp_path, report)
    assert results["publication_gate_passed"]
    path = tmp_path / "hold_heading_report.json"
    for bad in (None, "{", json.dumps({**report, "handoff": {}}), json.dumps({**report, "headings": [None]})):
        if bad is not None:
            path.write_text(bad)
        print_stage_diagnostics(tmp_path, results, model_id=TYRANNOSAURUS_REX)
        output = capsys.readouterr().out
        assert "No matching hold details" in output and "40/40" not in output

    # A new judge attempt failed to roll a panel, leaving a passing file on disk.
    write_stance_heading_report(tmp_path, report)
    refused = _judge(tmp_path, None)
    print_stage_diagnostics(tmp_path, refused, model_id=TYRANNOSAURUS_REX)
    output = capsys.readouterr().out
    assert "FAIL" in output and refused["gate_failures"][0] in output
    assert "40/40" not in output and "PASS" not in output


def test_earlier_verdict_still_checks_original_statistics_before_display(tmp_path, capsys):
    from environments.shared.curriculum.hold_panel import HOLD_COUNTS

    report = heading_report(tmp_path, n=1)
    write_stance_heading_report(tmp_path, report)
    _judge(tmp_path, report)
    verdict = read_gate_verdict(tmp_path)
    assert verdict is not None
    for key in (*HOLD_COUNTS, "clean_stance_lcb_threshold"):
        del verdict["stage_result"][key]
    print_stage_diagnostics(tmp_path, model_id=TYRANNOSAURUS_REX, reused_verdict=verdict)
    assert "unique reset seeds 1 (minimum 40)" in capsys.readouterr().out
    verdict["stage_result"]["stance_heading_n_seeds"] = 40
    print_stage_diagnostics(tmp_path, model_id=TYRANNOSAURUS_REX, reused_verdict=verdict)
    assert "No matching hold details" in capsys.readouterr().out


def test_robot_progress_is_optional_and_independent_of_gate_kind(tmp_path, monkeypatch, capsys):
    from environments.shared.reporting import robot_summary

    robot = ModelId("compsognathus_longipes", "robot")
    monkeypatch.setattr(robot_summary, "render_robot_health_summary", lambda stage_dir: "advisory")
    print_stage_diagnostics(tmp_path, {}, model_id=TYRANNOSAURUS_REX)
    assert capsys.readouterr().out == ""
    print_stage_diagnostics(tmp_path, {}, model_id=robot)
    assert capsys.readouterr().out.strip() == "advisory"

    def unavailable(stage_dir):
        raise OSError("Drive disconnected")

    monkeypatch.setattr(robot_summary, "render_robot_health_summary", unavailable)
    print_stage_diagnostics(tmp_path, {"gate_kind": HEADING_CURRICULUM["gate_kind"]}, model_id=robot)
    output = capsys.readouterr().out
    assert "Robot drive diagnostics unavailable" in output and "PASS" not in output and "FAIL" not in output


def test_inconsistent_heading_summary_cannot_contradict_the_verdict(tmp_path, capsys):
    report = heading_report(tmp_path)
    results = _judge(tmp_path, report)
    assert results["publication_gate_passed"]
    report["headings"][0]["result"].update(passed=False, n_episodes=1, clean_lcb=0)
    write_stance_heading_report(tmp_path, report)
    print_stage_diagnostics(tmp_path, results, model_id=TYRANNOSAURUS_REX)
    output = capsys.readouterr().out
    assert "PASS" in output and "No matching hold details" in output
    assert "40/1 " not in output and "FAIL" not in output


def test_reuse_uses_the_verdict_even_when_its_stage_result_disagrees(tmp_path, capsys):
    report = heading_report(tmp_path)
    write_stance_heading_report(tmp_path, report)
    _judge(tmp_path, report)
    verdict = read_gate_verdict(tmp_path)
    assert verdict is not None and verdict["passed"]
    verdict["stage_result"]["publication_gate_passed"] = False
    print_stage_diagnostics(tmp_path, model_id=TYRANNOSAURUS_REX, reused_verdict=verdict)
    output = capsys.readouterr().out
    assert "PASS" in output and "FAIL" not in output
    assert verdict["stage_result"]["publication_gate_passed"] is False
