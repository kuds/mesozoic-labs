"""The Hold confidence bound is per seed, including runs smaller than the gate minimum."""

import csv
from types import SimpleNamespace

import pytest

from environments.shared.curriculum.hold_panel import HOLD_COUNTS, HOLD_STATISTICS
from environments.shared.reporting.csv_output import build_results_csv_rows, save_results_csv
from environments.shared.reporting.stage_artifacts import _apply_stage_gate
from environments.shared.reporting.summaries import _canonical_stage_summary
from environments.shared.reporting.text_summaries import write_stage_summary
from environments.shared.result_bundle import compare_summary_to_csv, read_gate_verdict
from environments.shared.result_schema import ResultSchemaError, validate_result_summary

from .reporting_helpers import make_stage_result
from .result_bundle_helpers import _published_summary
from .stance_heading_helpers import HEADING_CURRICULUM, heading_report
from .stance_v2_helpers import TYRANNOSAURUS_REX, V2_CURRICULUM, v2_report


def _judge(directory, curriculum, report, result):
    _apply_stage_gate(
        stage=1,
        stage_config={"curriculum_kwargs": curriculum},
        stage_results=result,
        stance_report=report,
        stage_dir=directory,
        model_id=TYRANNOSAURUS_REX,
    )


@pytest.mark.parametrize(
    ("gate", "build", "headings"), [(HEADING_CURRICULUM, heading_report, 6), (V2_CURRICULUM, v2_report, 1)]
)
def test_one_clean_seed_is_one_observation_in_every_export(tmp_path, gate, build, headings):
    from environments.shared.train_base import _record_stage_result

    curriculum = {**gate, "hold_report_episodes": 1}
    report = build(tmp_path, curriculum, n=1)
    results = make_stage_result()
    _judge(tmp_path, curriculum, report, results)
    assert results["gate_passed"] is False
    verdict = read_gate_verdict(tmp_path)
    assert verdict is not None
    count, fraction, bound = HOLD_STATISTICS[gate["gate_kind"]]
    expected = {
        "stance_required_seeds": 40,
        "stance_observed_seeds": 1,
        "stance_heading_count": headings,
        "stance_policy_episodes": headings,  # Each panel also has a statue row.
        count: 1,
        fraction: 1.0,
        bound: 0.05,
    }
    config = {"name": "Hold", "env_kwargs": {}, "ppo_kwargs": {}, "curriculum_kwargs": curriculum}
    _record_stage_result(
        TYRANNOSAURUS_REX,
        "PPO",
        "now",
        tmp_path,
        1,
        config,
        curriculum,
        SimpleNamespace(best_mean_reward=1.0),
        tmp_path,
        42,
        1,
        100,
        None,
        stage_passed=False,
        stance_result=verdict["stage_result"],
    )
    managed = save_results_csv([results], {1: config}, TYRANNOSAURUS_REX, "PPO", 42, tmp_path)
    summary = _canonical_stage_summary(results)
    for record in (results, verdict["stage_result"], summary):
        assert {key: record[key] for key in expected} == pytest.approx(expected)
    for path in (managed, tmp_path / "curriculum_results.csv"):
        with path.open(newline="") as handle:
            row = next(csv.DictReader(handle))
        assert "stance_eval_episodes" not in row
        assert {key: float(row[key]) for key in expected} == expected
        assert row["stage_passed"] == "False"
    assert not compare_summary_to_csv({"stages": {"1": summary}}, managed)
    wrong = {**summary, "stance_policy_episodes": 40}
    assert any("stance_policy_episodes" in issue for issue in compare_summary_to_csv({"stages": {"1": wrong}}, managed))
    del wrong["stance_policy_episodes"]
    assert any("stance_policy_episodes" in issue for issue in compare_summary_to_csv({"stages": {"1": wrong}}, managed))
    text = write_stage_summary(tmp_path, results, TYRANNOSAURUS_REX, "PPO").read_text()
    assert "minimum 40" in text and "1/1 reset seeds" in text and "LCB95 0.0500" in text


def test_a_refused_rejudgement_cannot_inherit_old_counts_or_a_bound(tmp_path):
    results = make_stage_result()
    report = heading_report(tmp_path, n=1)
    _judge(tmp_path, HEADING_CURRICULUM, report, results)
    assert results["stance_observed_seeds"] == 1
    report.update({key: results[key] for key in HOLD_COUNTS})
    report["stance_observed_seeds"] = 40
    _judge(tmp_path, HEADING_CURRICULUM, report, results)
    assert any("stance_observed_seeds" in reason for reason in results["gate_failures"])
    assert "stance_observed_seeds" not in results and "stance_heading_clean_seed_lcb" not in results
    configs = {1: {"curriculum_kwargs": HEADING_CURRICULUM}}
    row = build_results_csv_rows([results], configs, TYRANNOSAURUS_REX, "PPO", 42)[0]
    assert row["stance_required_seeds"] == 40
    assert all(row[key] is None for key in HOLD_COUNTS[1:])
    assert row["stance_heading_clean_seed_lcb"] is None


def test_summary_cannot_pool_headings_or_count_a_short_panel_as_a_pass(tmp_path):
    results = make_stage_result()
    _judge(tmp_path, HEADING_CURRICULUM, heading_report(tmp_path), results)
    summary = _published_summary()
    stage = summary["stages"]["1"]
    summary["provenance"]["deliverables"]["1"]["gate_kind"] = results["gate_kind"]
    stage.update(_canonical_stage_summary({**results, "timesteps": stage["timesteps"]}))
    validate_result_summary(summary)
    for key, value in (
        ("stance_observed_seeds", 240),
        ("stance_policy_episodes", 480),
        ("stance_heading_clean_seed_lcb", 0.99),
        ("stance_heading_clean_seed_fraction", 0.92),
        ("stance_required_seeds", 41),
    ):
        before = stage[key]
        stage[key] = value
        with pytest.raises(ResultSchemaError, match="Hold"):
            validate_result_summary(summary)
        stage[key] = before
