"""Tests for environments.shared.reporting.summaries."""

import csv
import json

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import build_result_summary, save_result_bundle, save_results_csv
from environments.shared.reporting.summaries import _canonical_stage_summary
from environments.shared.result_bundle import ResultBundleError

from .reporting_helpers import make_stage_result, plant_identity

MODEL = ModelId("velociraptor_mongoliensis", "anatomical")


class TestBuildResultSummary:
    @pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
    def test_summary_uses_certified_deliverables_and_captured_identity(self, algorithm):
        identity = plant_identity().to_dict()
        results = [
            make_stage_result(1, duration_seconds=3661.0, mean_reward=75.123, mean_forward_vel=1.5),
            make_stage_result(2, duration_seconds=200.0, publication_gate_passed=False, plant_identity=identity),
        ]
        provenance = {
            **MODEL.record(),
            "algorithm": algorithm,
            "backend": "stable-baselines3",
            "backend_version": "2.9.0",
            "training_seed": 123,
            "captured_at": "2026-05-01T00:00:00+00:00",
            "run_id": "example-run",
            "hardware": "CPU",
            "parallel_envs": 4,
            "plant_identity": identity,
            "deliverables": {"1": {"certified": True}, "2": {"certified": False}},
            "target_deliverable": "2",
            "repository_commit": "a" * 40,
            "model_hash": "sha256:abc",
            "config_hash": "sha256:def",
            "evaluation_episodes": 30,
            "model_revision_status": "current",
            "verification_status": "verified",
        }
        summary = build_result_summary(results, provenance=provenance)
        assert summary["parallel_envs"] == 4
        assert summary["run_id"] == "example-run"
        assert summary["hardware"] == "CPU"
        assert ModelId.from_record(summary) == MODEL
        assert summary["algorithm"] == algorithm
        assert summary["backend"] == "stable-baselines3"
        assert summary["backend_version"] == "2.9.0"
        assert summary["seed"] == 123
        assert summary["date"] == "2026-05-01"
        assert list(summary["stages"]) == ["1", "2"]
        assert summary["stages"]["1"]["avg_forward_vel"] == 1.5
        assert summary["stages"]["1"]["training_time"] == "1:01:01"
        assert summary["stages"]["1"]["training_time_seconds"] == 3661.0
        assert summary["total_timesteps"] == 300_000
        assert summary["total_training_time_seconds"] == 3861.0
        assert summary["bundle_status"] == "partial"
        assert summary["final_avg_reward"] == 75.12
        assert summary["plant_identity"] == identity
        assert summary["provenance"] == provenance

    @pytest.mark.parametrize("provenance", [{}, {"deliverables": {"1": {"certified": False}}}])
    def test_presence_of_stages_alone_never_implies_certification(self, provenance):
        identity = {**MODEL.record(), "algorithm": "PPO", "backend": "stable-baselines3", "target_deliverable": "1"}
        with pytest.raises(ValueError, match="deliverable"):
            build_result_summary([make_stage_result(1)], provenance={**identity, **provenance})


@pytest.mark.parametrize(
    "algorithm, backend",
    [("JAX_PPO", None), ("JAX_MJX_PPO", "sb3"), ("PPO", "jax-mjx"), ("PPO", "jax")],
)
def test_retired_backend_cannot_write_or_relabel_results(tmp_path, algorithm, backend):
    run = tmp_path / "run"
    results = [make_stage_result(1)]
    with pytest.raises(ResultBundleError, match="Stable-Baselines3"):
        save_result_bundle(results, {1: {}}, MODEL, algorithm, 42, run, backend=backend)
    with pytest.raises(ResultBundleError, match="Stable-Baselines3"):
        save_results_csv(results, {1: {}}, MODEL, algorithm, 42, run, backend=backend)
    with pytest.raises(ResultBundleError, match="Stable-Baselines3"):
        build_result_summary(results, provenance={"algorithm": algorithm, "backend": backend})
    with pytest.raises(ResultBundleError, match="recorded run identity"):
        save_results_csv(results, {1: {}}, MODEL, "PPO", 42, run, provenance={"backend": "jax-mjx"})
    assert not run.exists()


class TestSaveResultsCsv:
    @pytest.mark.parametrize("recorded", [False, True])
    def test_marked_run_puts_csv_in_publication(self, tmp_path, recorded):
        from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY

        provenance = {ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}
        if recorded:
            (tmp_path / "provenance.json").write_text(json.dumps(provenance))
        collected = save_results_csv(
            [make_stage_result(1)], {1: {}}, MODEL, "PPO", 42, tmp_path, provenance=None if recorded else provenance
        )
        assert collected == tmp_path / "publication" / "collected_results.csv"
        assert collected.is_file()
        assert not (tmp_path / collected.name).exists()

    def test_standard_csv_flattens_plant_provenance(self, tmp_path):
        identity = plant_identity().to_dict()
        results = [make_stage_result(1, plant_identity=identity)]
        configs = {
            1: {
                "env_kwargs": {},
                "ppo_kwargs": {},
                "curriculum_kwargs": {},
            }
        }

        path = save_results_csv(
            results, configs, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", 42, tmp_path
        )

        with path.open() as source:
            row = next(csv.DictReader(source))
        assert row["plant_physics_sha256"] == identity["physics_sha256"]
        assert row["plant_policy_interface_sha256"] == identity["policy_interface_sha256"]


class TestGateKindProvenance:
    """Review SS5: a stage_passed travels with the gate kind it was earned under."""

    @pytest.mark.parametrize("training_kind", ["hold_quality/v2", "hold_quality_heading/v1", None])
    def test_rejudgement_keeps_training_settings_and_exports_judged_thresholds(self, tmp_path, training_kind):
        from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
        from environments.shared.result_bundle import compare_summary_to_csv

        training = {"min_clean_hold_lcb": 0.7, "min_avg_reward": 1.0}
        if training_kind:
            training.update(gate_kind=training_kind, gate_schema_version=1)
        judged = {"gate_kind": "hold_quality_heading/v1", "gate_schema_version": 1, "min_clean_hold_lcb": 0.8}
        result = make_stage_result(
            gate_kind=judged["gate_kind"],
            gate_schema_version=1,
            gate_sha256=gate_config_sha256(gate_config_view(judged)),
            training_gate_kind=training_kind,
            training_gate_sha256=gate_config_sha256(gate_config_view(training)),
            judged_curriculum=judged,
            stance_heading_clean_seeds=37,
        )
        model = ModelId("velociraptor_mongoliensis", "anatomical")
        path = save_results_csv([result], {1: {"curriculum_kwargs": training}}, model, "PPO", 42, tmp_path)
        with path.open(newline="") as source:
            row = next(csv.DictReader(source))
        assert row["training_gate_kind"] == (training_kind or "")
        assert row["curriculum_min_clean_hold_lcb"] == "0.7"
        assert row["curriculum_min_avg_reward"] == "1.0"
        assert row["gate_kind"] == judged["gate_kind"]
        assert row["clean_stance_lcb_threshold"] == "0.8"
        assert row["reward_threshold"] == ""
        assert row["stance_heading_clean_seeds"] == "37" and "stance_clean_count" not in row
        assert row["gate_sha256"] != row["training_gate_sha256"]
        stage = _canonical_stage_summary(result)
        assert stage["gate_sha256"] == row["gate_sha256"]
        assert stage["training_gate_sha256"] == row["training_gate_sha256"]
        assert compare_summary_to_csv({"stages": {"1": stage}}, path) == []
        for key in ("gate_kind", "gate_schema_version", "training_gate_kind", "gate_sha256", "training_gate_sha256"):
            edited = {"stages": {"1": {**stage, key: "changed"}}}
            assert any(key in error for error in compare_summary_to_csv(edited, path))

    def test_gate_kind_travels_with_the_verdict(self):
        stage = _canonical_stage_summary(make_stage_result(1, gate_kind="reward_and_length/v1", gate_schema_version=1))
        assert stage["stage_passed"] is True
        assert stage["gate_kind"] == "reward_and_length/v1"
        assert stage["gate_schema_version"] == 1

    def test_a_producer_without_the_key_omits_it(self):
        """Absent, not null: "unrecorded" must stay distinguishable from "declared none"."""
        stage = _canonical_stage_summary(make_stage_result(1))
        assert "gate_kind" not in stage
        assert "gate_schema_version" not in stage


class TestTaskSuccessStageRow:
    """task_success/v1's count, panel size and bound left the stage row with the gate (decision D-D59)."""

    def test_never_exported_even_when_the_stage_result_carries_them(self):
        stage = _canonical_stage_summary(
            make_stage_result(
                2,
                best_model_success_count=20,
                best_model_n_episodes=30,
                best_model_success_lcb=0.5005613,
            )
        )
        assert not {"selected_model_success_count", "selected_model_n_episodes", "selected_model_success_lcb"} & set(
            stage
        )


def test_write_stage_summary_handles_none_values_and_numpy_integral_timestep(tmp_path):
    """Explicit None metric fields must not trigger TypeError formatting, and np.int64 timestamps format cleanly."""
    import numpy as np

    from environments.shared.reporting.text_summaries import write_stage_summary

    summary_path = write_stage_summary(
        tmp_path,
        {
            "stage": 1,
            "name": "hold",
            "description": "Stand upright",
            "timesteps": 250_000,
            "duration_seconds": 12.0,
            "mean_reward": 12.5,
            "std_reward": 1.0,
            "mean_episode_length": 100.0,
            "mean_forward_vel": 0.5,
            "mean_distance": 5.0,
            "best_eval_reward": 15.0,
            "best_eval_std": 0.5,
            "best_eval_timestep": np.int64(250_000),
            "best_eval_length": None,
            "best_model_reward": 14.0,
            "best_model_length": None,
            "best_model_forward_vel": None,
            "best_model_distance": None,
        },
        ModelId("velociraptor_mongoliensis", "anatomical"),
        "PPO",
    )
    text = summary_path.read_text(encoding="utf-8")
    assert "(at 250,000 steps)" in text


def test_render_stance_v2_report_handles_zero_and_one_hop_keys(tmp_path):
    """_render_stance_v2_report must not IndexError when max_hop_or_fall_episodes is set with 0 or 1 hop thresholds."""
    from environments.shared.curriculum.stance_gate_v2 import HOP_OR_FALL_KEYS
    from environments.shared.reporting.stance_report import _render_stance_v2_report

    from .stance_v2_helpers import V2_CURRICULUM, stage_record, v2_report

    stage_dir = tmp_path / "01_hold"
    stage_record(stage_dir, V2_CURRICULUM)
    report = v2_report(stage_dir, V2_CURRICULUM)

    base_thresholds = {k: v for k, v in report["thresholds"].items() if k not in HOP_OR_FALL_KEYS}
    # 0 hop keys declared alongside max_hop_or_fall_episodes
    r0 = {**report, "thresholds": {**base_thresholds, "max_hop_or_fall_episodes": 2}}
    text0 = _render_stance_v2_report(r0)
    assert "max_hop_or_fall_episodes" in text0
    assert "episodes end early)" in text0

    # 1 hop key declared alongside max_hop_or_fall_episodes
    r1 = {
        **report,
        "thresholds": {**base_thresholds, "max_hop_or_fall_episodes": 2, HOP_OR_FALL_KEYS[0]: 2},
    }
    text1 = _render_stance_v2_report(r1)
    assert "max_hop_or_fall_episodes" in text1
    assert "episodes end early or fail" in text1


def test_export_and_drive_columns_keep_checkpoint_roles_units_and_precision(tmp_path):
    from environments.shared.reporting import write_stage_summary
    from environments.shared.result_metrics import summary_metric_columns

    model = ModelId("velociraptor_mongoliensis", "anatomical")
    result = make_stage_result(
        best_eval_reward=41.239,
        best_eval_std=1.236,
        best_eval_step=75123,
        best_eval_length=72.19,
        mean_reward=30.299,
        std_reward=0.831,
        mean_episode_length=311.98,
        std_episode_length=20.27,
        mean_forward_vel=1.05643,
        std_forward_vel=0.26782,
        mean_distance_traveled=3.45678,
        mean_success_rate=1 / 3,
        duration_seconds=112.48,
        best_model_reward=34.299,
        best_model_std_reward=2.831,
        best_model_length=411.98,
        best_model_std_length=19.27,
        best_model_fwd_vel=2.05643,
        best_model_std_fwd_vel=0.83782,
        best_model_distance=6.45678,
        best_model_success_rate=2 / 3,
    )
    original = result.copy()
    stage = _canonical_stage_summary(result)
    csv_path = save_results_csv([result], {1: {}}, model, "PPO", 42, tmp_path)
    assert result == original
    with csv_path.open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    expected = {
        "best_mean_reward": 41.24,
        "best_mean_reward_std": 1.24,
        "best_eval_step": 75123,
        "last_mean_reward": 30.30,
        "last_mean_reward_std": 0.83,
        "last_mean_episode_length": 312.0,
        "last_mean_episode_length_std": 20.3,
        "mean_forward_vel": 1.056,
        "std_forward_vel": 0.268,
        "mean_distance_traveled": 3.457,
        "mean_success_rate": 0.3333,
        "training_duration_seconds": 112.5,
        "selected_model_mean_reward": 34.30,
        "selected_model_reward_std": 2.83,
        "selected_model_mean_episode_length": 412.0,
        "selected_model_episode_length_std": 19.3,
        "selected_model_mean_forward_vel": 2.056,
        "selected_model_mean_forward_vel_std": 0.838,
        "selected_model_mean_distance": 6.457,
        "selected_model_success_rate": 0.6667,
    }
    assert summary_metric_columns(stage) == expected
    assert {column: float(row[column]) for column in expected} == expected
    assert float(row["best_mean_episode_length"]) == 72.2
    text = write_stage_summary(tmp_path, result, model, "PPO").read_text(encoding="utf-8")
    assert "34.30 +/- 2.83" in text
    assert "2.056 +/- 0.838 m/s" in text


def test_legacy_missing_handoff_metrics_keep_their_json_and_csv_shapes(tmp_path):
    model = ModelId("velociraptor_mongoliensis", "anatomical")
    result = make_stage_result(best_model_success_rate="", best_eval_timestep=42, best_eval_step=7)
    stage = _canonical_stage_summary(result)
    csv_path = save_results_csv([result], {1: {}}, model, "PPO", 42, tmp_path)
    with csv_path.open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    assert "selected_model_reward" not in stage
    assert stage["selected_model_success_rate"] is None
    assert row["selected_model_mean_reward"] == row["selected_model_success_rate"] == ""
    assert stage["best_eval_step"] == int(row["best_eval_step"]) == 42
