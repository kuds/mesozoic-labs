"""Tests for environments.shared.reporting.text_summaries."""

import json

from environments.shared.model_id import ModelId
from environments.shared.reporting import write_stage_summary, write_training_summary
from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY

from .reporting_helpers import make_stage_result


class TestWriteStageSummary:
    model = ModelId("velociraptor_mongoliensis", "anatomical")

    def test_stage_identity_and_final_evaluation(self, tmp_path):
        result = make_stage_result(2, mean_reward=123.45, std_reward=6.78, mean_forward_vel=1.23, std_forward_vel=0.45)
        path = write_stage_summary(tmp_path, result, self.model, "SAC")
        assert path == tmp_path / "stage_summary.txt"
        text = path.read_text()
        assert "Velociraptor" in text and "SAC" in text and "Stage 2" in text
        assert "123.45 +/- 6.78" in text
        assert "1.230 +/- 0.450 m/s" in text

    def test_training_peak_and_selected_evaluation_are_separate(self, tmp_path):
        result = make_stage_result(
            1,
            best_eval_reward=99.5,
            best_eval_std=3.2,
            best_eval_timestep=50000,
            best_eval_length=250.0,
            best_eval_std_length=10.0,
            best_model_reward=88.0,
            best_model_std_reward=2.0,
            best_model_length=180.5,
            best_model_std_length=15.0,
            best_model_fwd_vel=1.1,
            best_model_std_fwd_vel=0.2,
            best_model_success_rate=0.75,
        )
        text = write_stage_summary(tmp_path, result, self.model, "PPO").read_text()
        peak, selected = text.split("Selected Checkpoint Evaluation")
        assert "99.50 +/- 3.20" in peak and "50,000 steps" in peak
        assert "Length at peak: 250.0 +/- 10.0 steps" in peak
        assert "88.00 +/- 2.00" in selected and "180.5 +/- 15.0 steps" in selected
        assert "1.100 +/- 0.200 m/s" in selected and "75%" in selected

    def test_selected_panel_size_and_missing_measurements(self, tmp_path):
        from environments.shared.reporting.stage_artifacts import EVALUATION_PANEL_EPISODES

        assert EVALUATION_PANEL_EPISODES == 30
        result = make_stage_result(1, best_eval_reward="", best_model_reward=88.0, best_model_success_rate="")
        text = write_stage_summary(tmp_path, result, self.model, "PPO", evaluation_episodes=7).read_text()
        assert "Selected Checkpoint Evaluation (7 episodes)" in text
        assert "Peak training eval:" not in text and "success rate" not in text.lower()
        text = write_stage_summary(tmp_path, {**result, "best_model_n_episodes": 99}, self.model, "PPO").read_text()
        assert "Selected Checkpoint Evaluation\n" in text and "99 episodes" not in text
        result["selected_panel_episodes"] = 3
        text = write_stage_summary(tmp_path, result, self.model, "PPO", evaluation_episodes=7).read_text()
        assert "Selected Checkpoint Evaluation (3 episodes)" in text


class TestWriteTrainingSummary:
    model = ModelId("tyrannosaurus_rex", "anatomical")

    def test_readable_stage_sections_keep_their_own_measurements(self, tmp_path):
        results = [
            make_stage_result(
                1,
                name="hold",
                duration_seconds=60,
                best_model_reward=93.25,
                best_model_std_reward=3,
                gate_kind="hold_quality_heading/v1",
                stance_heading_clean_seeds=39,
                stance_observed_seeds=40,
                stance_policy_episodes=240,
            ),
            make_stage_result(2, name="locomote", duration_seconds=120, publication_gate_passed=None),
        ]
        path = write_training_summary(tmp_path, results, self.model, "SAC", seed=123, n_envs=4, quick_test=True)
        assert path == tmp_path / "training_summary.txt"
        text = path.read_text()
        assert "Tyrannosaurus rex" in text and "Quick test · SAC · seed 123 · 4 parallel environments" in text
        hold, walk = text.split("\n\nStage 2: Locomote  —  unjudged")
        assert "Stage 1: Hold  —  PASS" in hold and "39 of 40 reset seeds" in hold
        assert "Selected reward 93.25 +/- 3.00 Final reward 60.00 +/- 5.00" in " ".join(hold.split())
        assert "100,000 steps in 1m 0s" in hold
        assert "Selected reward not measured Final reward 70.00 +/- 5.00" in " ".join(walk.split())
        assert text.count("one standard deviation") == 1
        assert "Total training time: 3m 0s" in text

    def test_failed_panel_links_to_full_details_and_keeps_the_peak_separate(self, tmp_path):
        (tmp_path / "provenance.json").write_text(json.dumps({ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}))
        stage = tmp_path / "stages" / "01_hold"
        (stage / "evaluation").mkdir(parents=True)
        result = make_stage_result(
            1,
            name="hold",
            best_eval_reward=95.0,
            publication_gate_passed=False,
            gate_failures=["too few\nseeds", "below threshold " + "after repeated trials " * 6],
        )
        details = write_stage_summary(stage, result, self.model, "PPO")
        text = write_training_summary(tmp_path, [result], self.model, "PPO", 42, 4).read_text()
        assert "Stage 1: Hold  —  FAIL\n  - too few seeds\n  - below threshold" in text
        assert text.index("below threshold") < text.index("Selected reward")
        assert str(details.relative_to(tmp_path)) in text and "95.00" not in text
        assert max(map(len, text.split("Run directory:")[0].splitlines())) <= 80
        assert "Peak training eval:      95.00" in details.read_text() and "below threshold" in details.read_text()

    def test_only_observed_outcomes_for_the_judged_panel_are_shown(self, tmp_path):
        result = make_stage_result(
            2,
            name="follow_direction",
            gate_kind="command_tracking/v1",
            command_follow_successes=0,
            command_follow_episodes=20,
            command_stand_successes=None,
            command_stand_episodes=4,
            publication_gate_passed=False,
        )
        text = write_training_summary(tmp_path, [result], self.model, "PPO", 42, 1).read_text()
        assert "Followed changing commands in 0 of 20 episodes." in text and "Held still" not in text
        result.update(
            stage="recover", name="recover", gate_kind="recover_quality/v1", recovery_successes=38, recovery_episodes=41
        )
        text = write_training_summary(tmp_path, [result], self.model, "PPO", 42, 1).read_text()
        assert "Recovered from every push and survived in 38 of 41 episodes." in text and "Followed" not in text

    def test_pilot_without_stage_text_links_to_its_verdict(self, tmp_path):
        stage = tmp_path / "02_recover"
        stage.mkdir()
        verdict = stage / "gate_verdict.json"
        verdict.write_text("{}")
        result = make_stage_result(2, name="recover", gate_kind="none/v1", publication_gate_passed=False)
        result["stage"] = "recover"
        text = write_training_summary(tmp_path, [result], self.model, "PPO", 42, 4).read_text()
        assert "Pilot" in text and "FAIL" not in text and "02_recover/gate_verdict.json" in text
        details = write_stage_summary(stage, result, self.model, "PPO").read_text()
        assert "Pilot" in details and "FAIL" not in details
