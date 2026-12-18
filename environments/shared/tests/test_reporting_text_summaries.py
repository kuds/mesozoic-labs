"""Tests for environments.shared.reporting.text_summaries."""

from environments.shared.model_id import ModelId
from environments.shared.reporting import write_stage_summary, write_training_summary

from .reporting_helpers import make_stage_result


class TestWriteStageSummary:
    """Tests for write_stage_summary (per-stage text files)."""

    def test_creates_summary_file(self, tmp_path):
        result = make_stage_result(1)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        assert path.exists()
        assert path.name == "stage_summary.txt"

    def test_returns_path(self, tmp_path):
        result = make_stage_result(1)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        assert path == tmp_path / "stage_summary.txt"

    def test_contains_species(self, tmp_path):
        result = make_stage_result(1)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "Velociraptor" in text

    def test_contains_algorithm(self, tmp_path):
        result = make_stage_result(1)
        path = write_stage_summary(tmp_path, result, ModelId("tyrannosaurus_rex", "anatomical"), "SAC")
        text = path.read_text()
        assert "SAC" in text

    def test_contains_stage_number(self, tmp_path):
        result = make_stage_result(2)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "Stage 2" in text

    def test_contains_reward(self, tmp_path):
        result = make_stage_result(1, mean_reward=123.45, std_reward=6.78)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "123.45" in text
        assert "6.78" in text

    def test_contains_forward_velocity(self, tmp_path):
        result = make_stage_result(1, mean_forward_vel=1.23, std_forward_vel=0.45)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "1.23" in text

    def test_includes_best_eval_when_present(self, tmp_path):
        result = make_stage_result(1, best_eval_reward=99.5, best_eval_std=3.2, best_eval_timestep=50000)
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "99.5" in text
        assert "50,000 steps" in text

    def test_includes_best_model_section(self, tmp_path):
        result = make_stage_result(
            1,
            best_model_reward=88.0,
            best_model_std_reward=2.0,
            best_model_length=180.5,
            best_model_std_length=15.0,
            best_model_fwd_vel=1.1,
            best_model_std_fwd_vel=0.2,
            best_model_success_rate=0.75,
        )
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "Selected Checkpoint Evaluation" in text
        assert "88.0" in text
        assert "75%" in text

    def test_the_best_model_header_states_the_panel_it_is_given(self, tmp_path):
        """The header's episode count is the panel's own (EVALUATION_PANEL_EPISODES), not a default of 30."""
        from environments.shared.reporting.stage_artifacts import EVALUATION_PANEL_EPISODES

        result = make_stage_result(1, best_model_reward=88.0, best_model_std_reward=2.0)
        model_id = ModelId("velociraptor_mongoliensis", "anatomical")
        text = write_stage_summary(tmp_path, result, model_id, "PPO", evaluation_episodes=7).read_text()
        assert "Selected Checkpoint Evaluation (7 episodes)" in text
        text = write_stage_summary(tmp_path, {**result, "best_model_n_episodes": 99}, model_id, "PPO").read_text()
        assert "Selected Checkpoint Evaluation\n" in text and "99" not in text
        assert EVALUATION_PANEL_EPISODES == 30

    def test_no_success_line_without_a_measured_rate(self, tmp_path):
        """A model with no success keys measures no rate (best_model_success_rate stays ""): no line, no 0%."""
        result = make_stage_result(1, best_model_reward=88.0, best_model_std_reward=2.0, best_model_success_rate="")
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        assert "Success rate" not in path.read_text()

    def test_no_best_eval_when_empty(self, tmp_path):
        result = make_stage_result(1, best_eval_reward="", best_eval_std="")
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "Peak training eval:" not in text

    def test_includes_best_eval_length(self, tmp_path):
        result = make_stage_result(
            1,
            best_eval_reward=80.0,
            best_eval_std=3.0,
            best_eval_timestep=40000,
            best_eval_length=250.0,
            best_eval_std_length=10.0,
        )
        path = write_stage_summary(tmp_path, result, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO")
        text = path.read_text()
        assert "Length at peak:" in text


class TestWriteTrainingSummary:
    """Tests for write_training_summary (overall training text file)."""

    def test_creates_summary_file(self, tmp_path):
        results = [make_stage_result(1), make_stage_result(2)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        assert path.exists()
        assert path.name == "training_summary.txt"

    def test_returns_path(self, tmp_path):
        results = [make_stage_result(1)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        assert path == tmp_path / "training_summary.txt"

    def test_contains_species(self, tmp_path):
        results = [make_stage_result(1)]
        path = write_training_summary(
            tmp_path, results, ModelId("tyrannosaurus_rex", "anatomical"), "PPO", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "Tyrannosaurus rex" in text

    def test_contains_algorithm(self, tmp_path):
        results = [make_stage_result(1)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "SAC", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "SAC" in text

    def test_contains_seed(self, tmp_path):
        results = [make_stage_result(1)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=123, n_envs=4
        )
        text = path.read_text()
        assert "123" in text

    def test_contains_all_stages(self, tmp_path):
        results = [make_stage_result(1), make_stage_result(2), make_stage_result(3)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "Stage 1" in text
        assert "Stage 2" in text
        assert "Stage 3" in text

    def test_contains_total_training_time(self, tmp_path):
        results = [make_stage_result(1, duration_seconds=60.0), make_stage_result(2, duration_seconds=120.0)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "Total training time:" in text
        assert "3m" in text

    def test_contains_quick_test_flag(self, tmp_path):
        results = [make_stage_result(1)]
        path = write_training_summary(
            tmp_path,
            results,
            ModelId("velociraptor_mongoliensis", "anatomical"),
            "PPO",
            seed=42,
            n_envs=4,
            quick_test=True,
        )
        text = path.read_text()
        assert "True" in text

    def test_includes_best_eval_when_present(self, tmp_path):
        results = [make_stage_result(1, best_eval_reward=95.0, best_eval_std=2.5, best_eval_timestep=80000)]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "Peak training eval:" in text
        assert "95.0" in text

    def test_no_best_eval_when_empty_string(self, tmp_path):
        results = [make_stage_result(1, best_eval_reward="")]
        path = write_training_summary(
            tmp_path, results, ModelId("velociraptor_mongoliensis", "anatomical"), "PPO", seed=42, n_envs=4
        )
        text = path.read_text()
        assert "Peak training eval:" not in text
