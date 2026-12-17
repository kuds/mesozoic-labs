"""Tests for environments.shared.reporting.summaries."""

import csv
import json

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import save_results_csv, save_results_json

from .reporting_helpers import make_stage_result, plant_identity


class TestSaveResultsJson:
    """Tests for save_results_json (machine-readable JSON output)."""

    @pytest.mark.parametrize("recorded", [False, True])
    def test_marked_run_puts_both_exports_in_publication(self, tmp_path, recorded):
        from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY

        provenance = {ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}
        if recorded:
            (tmp_path / "provenance.json").write_text(json.dumps(provenance))
        model = ModelId("velociraptor_mongoliensis", "anatomical")
        results = [make_stage_result(1)]
        supplied = None if recorded else provenance
        summary = save_results_json(results, model, "PPO", 42, tmp_path, provenance=supplied)
        collected = save_results_csv(results, {1: {}}, model, "PPO", 42, tmp_path, provenance=supplied)
        assert summary == tmp_path / "publication" / "summary.json"
        assert collected == tmp_path / "publication" / "collected_results.csv"
        for path in (summary, collected):
            assert path.is_file()
            assert not (tmp_path / path.name).exists()

    def test_creates_json_file(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        assert path.exists()
        assert path.name == "summary.json"

    def test_returns_path(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        assert path == tmp_path / "summary.json"

    def test_valid_json(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert isinstance(data, dict)

    def test_contains_species(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert (data["species"], data["embodiment"]) == ("velociraptor_mongoliensis", "anatomical")

    def test_contains_algorithm(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "SAC", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["algorithm"] == "SAC"

    def test_contains_seed(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=123, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["seed"] == 123

    def test_contains_date(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert "date" in data

    def test_stages_match_input(self, tmp_path):
        results = [make_stage_result(1), make_stage_result(2)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert set(data["stages"].keys()) == {"1", "2"}

    def test_total_timesteps(self, tmp_path):
        results = [make_stage_result(1, timesteps=100_000), make_stage_result(2, timesteps=200_000)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["total_timesteps"] == 300_000

    def test_total_training_time(self, tmp_path):
        results = [make_stage_result(1, duration_seconds=100.0), make_stage_result(2, duration_seconds=200.0)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["total_training_time_seconds"] == 300.0

    def test_final_avg_reward(self, tmp_path):
        results = [make_stage_result(1, mean_reward=50.0), make_stage_result(2, mean_reward=75.123)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["final_avg_reward"] == 75.12

    def test_provenance_records_repository_commit(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        prov = json.loads(path.read_text())["provenance"]
        assert set(prov) == {
            "model_revision_status",
            "verification_status",
            "evaluation_episodes",
            "repository_commit",
            "model_hash",
            "config_hash",
        }
        # Repository commit is auto-populated; a fresh run stays conservatively uncertified.
        assert isinstance(prov["repository_commit"], str) and prov["repository_commit"]
        assert prov["model_revision_status"] == "historical"
        assert prov["verification_status"] == "unverified"

    def test_provenance_overrides_are_applied(self, tmp_path):
        results = [make_stage_result(1)]
        override = {
            "model_hash": "sha256:abc",
            "config_hash": "sha256:def",
            "evaluation_episodes": 30,
            "model_revision_status": "current",
            "verification_status": "verified",
        }
        path = save_results_json(
            results,
            ModelId("velociraptor_mongoliensis", "anatomical"),
            "PPO",
            seed=42,
            results_dir=tmp_path,
            provenance=override,
        )
        prov = json.loads(path.read_text())["provenance"]
        assert prov["model_hash"] == "sha256:abc"
        assert prov["config_hash"] == "sha256:def"
        assert prov["evaluation_episodes"] == 30
        assert prov["model_revision_status"] == "current"
        assert prov["verification_status"] == "verified"
        assert prov["repository_commit"]  # still auto-filled when not overridden

    def test_backend_fields_present(self, tmp_path):
        results = [make_stage_result(1)]
        data = json.loads(
            save_results_json(
                results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
            ).read_text()
        )
        assert data["backend"] == "stable-baselines3"
        assert "backend_version" in data

    def test_forward_vel_in_stage_data(self, tmp_path):
        results = [make_stage_result(1, mean_forward_vel=1.5)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        assert data["stages"]["1"]["avg_forward_vel"] == 1.5

    def test_creates_results_dir_if_needed(self, tmp_path):
        nested_dir = tmp_path / "a" / "b" / "c"
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=nested_dir
        )
        assert path.exists()

    def test_accepts_string_path(self, tmp_path):
        results = [make_stage_result(1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=str(tmp_path)
        )
        assert path.exists()

    def test_stage_data_has_training_time(self, tmp_path):
        results = [make_stage_result(1, duration_seconds=3661.0)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        data = json.loads(path.read_text())
        stage = data["stages"]["1"]
        assert "training_time" in stage
        assert "training_time_seconds" in stage
        assert stage["training_time"] == "1:01:01"

    def test_includes_plant_identity_from_final_stage(self, tmp_path):
        identity = plant_identity().to_dict()
        results = [make_stage_result(1, plant_identity=identity)]

        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )

        assert json.loads(path.read_text())["plant_identity"] == identity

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
        from environments.shared.reporting.summaries import _canonical_stage_summary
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

    def test_gate_kind_travels_with_the_verdict(self, tmp_path):
        results = [make_stage_result(1, gate_kind="reward_and_length/v1", gate_schema_version=1)]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        stage = json.loads(path.read_text())["stages"]["1"]
        assert stage["stage_passed"] is True
        assert stage["gate_kind"] == "reward_and_length/v1"
        assert stage["gate_schema_version"] == 1

    def test_a_producer_without_the_key_omits_it(self, tmp_path):
        """Absent, not null: "unrecorded" must stay distinguishable from "declared none"."""
        path = save_results_json(
            [make_stage_result(1)],
            ModelId("velociraptor_mongoliensis", "anatomical"),
            "PPO",
            seed=42,
            results_dir=tmp_path,
        )
        stage = json.loads(path.read_text())["stages"]["1"]
        assert "gate_kind" not in stage
        assert "gate_schema_version" not in stage


class TestSaveResultsJsonIsAtomic:
    def test_a_crash_mid_publish_keeps_the_previous_summary(self, tmp_path, monkeypatch):
        """Review ER5: the same lost-mount treatment every bundle writer gets."""
        import os

        path = save_results_json(
            [make_stage_result(1)],
            ModelId("velociraptor_mongoliensis", "anatomical"),
            "PPO",
            seed=42,
            results_dir=tmp_path,
        )
        before = path.read_bytes()

        def lost_mount(src, dst):
            raise OSError("mount went away")

        monkeypatch.setattr(os, "replace", lost_mount)
        with pytest.raises(OSError, match="mount went away"):
            save_results_json(
                [make_stage_result(1, mean_reward=999.0)],
                ModelId("velociraptor_mongoliensis", "anatomical"),
                "PPO",
                seed=42,
                results_dir=tmp_path,
            )

        assert path.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


class TestTaskSuccessStageRow:
    """task_success/v1's count, panel size and bound left the stage row with the gate (decision D-D59)."""

    def test_never_exported_even_when_the_stage_result_carries_them(self, tmp_path):
        results = [
            make_stage_result(
                2,
                best_model_success_count=20,
                best_model_n_episodes=30,
                best_model_success_lcb=0.5005613,
            )
        ]
        path = save_results_json(
            results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, results_dir=tmp_path
        )
        stage = json.loads(path.read_text())["stages"]["2"]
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
    path = save_results_json([result], model, "PPO", 42, tmp_path)
    csv_path = save_results_csv([result], {1: {}}, model, "PPO", 42, tmp_path)
    assert result == original
    stage = json.loads(path.read_text(encoding="utf-8"))["stages"]["1"]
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
    path = save_results_json([result], model, "PPO", 42, tmp_path)
    csv_path = save_results_csv([result], {1: {}}, model, "PPO", 42, tmp_path)
    stage = json.loads(path.read_text(encoding="utf-8"))["stages"]["1"]
    with csv_path.open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    assert "selected_model_reward" not in stage
    assert stage["selected_model_success_rate"] is None
    assert row["selected_model_mean_reward"] == row["selected_model_success_rate"] == ""
    assert stage["best_eval_step"] == int(row["best_eval_step"]) == 42
