"""Tests for evaluation utilities (eval_policy, record_stage_video, evaluate)."""

import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from environments.shared.evaluation import eval_policy, eval_policy_quality, evaluate, record_stage_video
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import PlantCompatibilityError, attach_plant_identity
from environments.shared.species_names import model_ids

from .reporting_helpers import make_plant_identity as _plant_identity

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
PILOT = ModelId("pilot_species", "anatomical")


class TestEvalPolicy:
    """Test eval_policy with mocked model and environment."""

    def _make_mock_env(self, n_episodes, steps_per_ep=5):
        """Create a mock VecEnv that simulates episodes."""
        env = MagicMock()
        obs = np.zeros(10)
        env.reset.return_value = obs

        # Build a sequence of step returns: (obs, reward, dones, infos)
        step_returns = []
        for ep in range(n_episodes):
            for s in range(steps_per_ep):
                done = s == steps_per_ep - 1
                info = {
                    "forward_vel": 1.0 + ep * 0.1,
                }
                if done:
                    info["course_complete"] = float(ep % 2 == 0)
                step_returns.append((obs, np.array([1.0]), [done], [info]))

        env.step.side_effect = step_returns
        return env

    def test_returns_five_lists(self):
        env = self._make_mock_env(2, steps_per_ep=3)
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        rewards, lengths, fwd_vels, successes, distances = eval_policy(
            model, env, success_keys=["course_complete"], n_episodes=2
        )

        assert len(rewards) == 2
        assert len(lengths) == 2
        assert len(fwd_vels) == 2
        assert len(successes) == 2
        assert len(distances) == 2

    def test_episode_lengths_correct(self):
        env = self._make_mock_env(1, steps_per_ep=4)
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        _, lengths, _, _, _ = eval_policy(model, env, success_keys=["course_complete"], n_episodes=1)

        assert lengths[0] == 4.0

    def test_rewards_accumulated(self):
        env = self._make_mock_env(1, steps_per_ep=3)
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        rewards, _, _, _, _ = eval_policy(model, env, success_keys=["course_complete"], n_episodes=1)

        assert rewards[0] == pytest.approx(3.0)  # 3 steps * 1.0 reward

    def test_forward_velocity_collected(self):
        env = self._make_mock_env(1, steps_per_ep=3)
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        _, _, fwd_vels, _, _ = eval_policy(model, env, success_keys=["course_complete"], n_episodes=1)

        assert fwd_vels[0] > 0

    def test_success_detection(self):
        """Success key in last step info should be detected."""
        env = MagicMock()
        obs = np.zeros(10)
        env.reset.return_value = obs

        # Episode 1: course_complete=1.0 in final step
        env.step.side_effect = [
            (obs, np.array([1.0]), [False], [{"forward_vel": 1.0}]),
            (obs, np.array([1.0]), [True], [{"forward_vel": 1.0, "course_complete": 1.0}]),
        ]
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        _, _, _, successes, _ = eval_policy(model, env, success_keys=["course_complete"], n_episodes=1)

        assert successes[0] == 1.0

    def test_course_crossing_does_not_mask_a_later_fall(self):
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)
        env = MagicMock()
        env.step.side_effect = [
            (None, [1.0], [False], [{"course_complete": 1.0}]),
            (None, [-49.0], [True], [{"course_complete": 0.0, "is_success": False, "termination_reason": "fallen"}]),
            (None, [1.0], [False], [{"course_complete": 1.0}]),
            (None, [1.0], [True], [{"course_complete": 0.0, "is_success": True, "TimeLimit.truncated": True}]),
        ]
        rewards, lengths, _, successes, _ = eval_policy(model, env, ["course_complete"], n_episodes=2)
        assert rewards == [-48.0, 2.0]
        assert lengths == [2, 2]
        assert successes == [0.0, 1.0]

    def test_no_success_keys_record_no_success_flags(self):
        """A model that declares no success keys records no flag, so no success rate (never a zero)."""
        env = self._make_mock_env(2, steps_per_ep=3)
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        rewards, lengths, fwd_vels, successes, distances = eval_policy(model, env, success_keys=[], n_episodes=2)

        assert len(rewards) == len(lengths) == len(fwd_vels) == len(distances) == 2
        assert successes == []

    def test_incomplete_telemetry_is_unavailable(self):
        """A partial window or missing terminal path cannot masquerade as stillness."""
        env = MagicMock()
        obs = np.zeros(10)
        env.reset.return_value = obs
        env.step.side_effect = [
            (obs, np.array([1.0]), [False], [{"forward_vel": 2.0, "distance_traveled": 1.0}]),
            (obs, np.array([1.0]), [True], [{}]),
        ]
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        _, _, fwd_vels, _, distances = eval_policy(model, env, success_keys=["course_complete"], n_episodes=1)

        assert np.isnan(fwd_vels[0]) and np.isnan(distances[0])


class TestEvalPolicyQuality:
    def test_exports_raw_stance_means_and_episode_variation(self):
        env = MagicMock()
        env.reset.return_value = np.zeros(10)
        env.step.side_effect = [
            (
                np.zeros(10),
                np.array([1.0]),
                [True],
                [
                    {
                        "leg_home_pose_error": 0.0,
                        "r_foot_contact": 75.0,
                        "l_foot_contact": 25.0,
                    }
                ],
            ),
            (
                np.zeros(10),
                np.array([1.0]),
                [True],
                [
                    {
                        "leg_home_pose_error": 0.0,
                        "r_foot_contact": 50.0,
                        "l_foot_contact": 50.0,
                    }
                ],
            ),
        ]
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        result = eval_policy_quality(model, env, n_episodes=2)

        assert result["eval_mean_bilateral_support_duty"] == 1.0
        assert result["eval_mean_r_foot_load_share"] == pytest.approx(0.625)
        assert result["eval_std_r_foot_load_share"] == pytest.approx(0.125)

    def test_omits_stance_metrics_without_tyrannosaurus_rex_marker(self):
        env = MagicMock()
        env.reset.return_value = np.zeros(10)
        env.step.return_value = (
            np.zeros(10),
            np.array([1.0]),
            [True],
            [{"r_foot_contact": 75.0, "l_foot_contact": 25.0}],
        )
        model = MagicMock()
        model.predict.return_value = (np.array([0.0]), None)

        result = eval_policy_quality(model, env, n_episodes=1)

        assert "eval_mean_bilateral_support_duty" not in result
        assert "eval_mean_r_foot_load_share" not in result

    def test_quadruped_alternation_and_load_imbalance_are_distinct(self):
        env = MagicMock()
        info = {
            "alternation_ratio": 0.75,
            "r_foot_contact": 10.0,
            "l_foot_contact": 20.0,
            "rr_foot_contact": 50.0,
            "rl_foot_contact": 20.0,
        }
        env.step.return_value = (None, [1.0], [True], [info])
        model = MagicMock()
        model.predict.return_value = (None, None)

        result = eval_policy_quality(model, env, n_episodes=1)

        assert result["eval_mean_alternation_ratio"] == 0.75
        assert result["eval_mean_foot_load_imbalance"] == 0.20
        assert result["eval_mean_rr_foot_load_share"] == 0.50

    def test_signed_and_absolute_gyro_summaries_distinguish_peak_and_mean_episode_peak(self):
        model, env = MagicMock(), MagicMock()
        model.predict.return_value = (None, None)
        env.step.side_effect = [
            (
                None,
                [0.0],
                [True],
                [
                    {
                        "root_gyro_z_rad_s": z,
                        "pelvis_yaw_vel": z,
                        "root_abs_gyro_z_rad_s": abs(z),
                        "root_gyro_norm_rad_s": abs(z) + 1,
                        "pelvis_angular_vel": abs(z) + 1,
                        "standard_touch_threshold_n": 0.1,
                        "touch_min_window_s": 0.02,
                        "land_diagnostics_revision": 2,
                    }
                ],
            )
            for z in (-1.0, 9.0)
        ]
        result = eval_policy_quality(model, env, n_episodes=2)
        assert not any(key.endswith(("pelvis_yaw_velocity", "pelvis_angular_velocity")) for key in result)
        assert result["eval_max_root_gyro_norm_rad_s"] == 10
        assert result["eval_mean_max_root_gyro_norm_rad_s"] == result["eval_mean_root_gyro_norm_rad_s"] == 6
        assert result["eval_max_root_abs_gyro_z_rad_s"] == 9
        assert result["eval_mean_max_root_abs_gyro_z_rad_s"] == 5
        assert result["eval_mean_root_gyro_z_rad_s"] == 4
        assert result["eval_mean_root_abs_gyro_z_rad_s"] == 5
        assert result["eval_touch_min_window_s"] == 0.02
        assert result["eval_standard_touch_threshold_n"] == 0.1
        assert result["eval_land_diagnostics_revision"] == 2


class TestReplaySeed:
    """The replay-env seed must work for integer AND semantic stage refs."""

    def test_integer_stages_keep_the_historical_arithmetic(self):
        from environments.shared.evaluation import replay_seed

        # Bit-for-bit the old seed + 2000 + stage, so every recorded
        # integer-stage replay stays reproducible.
        assert replay_seed(42, 1) == 2043
        assert replay_seed(42, 3) == 2045

    def test_semantic_stages_get_a_stable_offset(self):
        """Regression: seed + 2000 + "recovery" (the recover stage's id before
        decision D-D82) raised TypeError inside the best-effort replay
        recorder, silently costing the recover stage both its replays in
        the field."""
        from environments.shared.evaluation import replay_seed

        first = replay_seed(42, "recover")
        assert isinstance(first, int)
        assert first == replay_seed(42, "recover")  # deterministic
        assert first >= 2042  # decorrelated band, like the integer stages
        assert replay_seed(42, "recover") != replay_seed(42, "some_other_stage")


class TestRecordStageVideo:
    """Test record_stage_video with mocked dependencies."""

    def test_skips_when_mediapy_not_installed(self):
        """Should log warning and return None when mediapy is not available."""
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "mediapy":
                raise ImportError("no mediapy")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            result = record_stage_video(
                model=MagicMock(),
                env_class=MagicMock,
                env_kwargs={},
                stage=1,
                stage_dir="/tmp",
            )

        assert result is None

    def test_records_video_with_mediapy(self, tmp_path):
        """Should record frames and save video."""
        mock_mediapy = MagicMock()
        mock_env = MagicMock()
        mock_env.reset.return_value = (np.zeros(10), {})
        # Simulate steps: 2 steps then done
        mock_env.step.side_effect = [
            (np.zeros(10), 1.0, False, False, {}),
            (np.zeros(10), 1.0, True, False, {}),
        ]
        mock_env.render.return_value = np.zeros((64, 64, 3), dtype=np.uint8)

        mock_env_class = MagicMock(return_value=mock_env)

        mock_model = MagicMock()
        mock_model.predict.return_value = (np.array([0.0]), None)

        mock_sb3 = {
            "DummyVecEnv": MagicMock(),
            "VecNormalize": MagicMock(),
        }

        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "mediapy":
                return mock_mediapy
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=mock_import),
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
        ):
            result = record_stage_video(
                model=mock_model,
                env_class=mock_env_class,
                env_kwargs={},
                stage=1,
                stage_dir=str(tmp_path),
                max_steps=5,
            )

        # Should have called write_video
        assert mock_mediapy.write_video.called or result is None

    @pytest.mark.parametrize("control_dt,expected_fps", [(0.01, 100.0), (0.02, 50.0)])
    def test_records_named_camera_views_and_stance_csv_without_extra_steps(self, tmp_path, control_dt, expected_fps):
        mock_mediapy = MagicMock()
        mock_env = MagicMock()
        mock_env.dt = control_dt
        mock_env._camera = SimpleNamespace(azimuth=135.0, elevation=-20.0, distance=3.0)
        mock_env.reset.return_value = (np.zeros(10), {})
        mock_env.step.return_value = (
            np.zeros(10),
            1.0,
            True,
            False,
            {"r_foot_contact": 75.0, "l_foot_contact": 25.0},
        )
        mock_env.render.return_value = np.zeros((64, 64, 3), dtype=np.uint8)
        mock_model = MagicMock()
        mock_model.predict.return_value = (np.array([0.0]), None)

        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "mediapy":
                return mock_mediapy
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=mock_import),
            patch(
                "environments.shared.policy_loading._ensure_sb3",
                return_value={"DummyVecEnv": MagicMock(), "VecNormalize": MagicMock()},
            ),
        ):
            record_stage_video(
                model=mock_model,
                env_class=MagicMock(return_value=mock_env),
                env_kwargs={},
                stage=1,
                stage_dir=str(tmp_path),
                label="best",
                max_steps=1,
                camera_views={
                    "side": {"azimuth": 90.0, "elevation": -8.0, "distance": 3.4},
                    "front": {"azimuth": 180.0, "elevation": -8.0, "distance": 3.4},
                },
                collect_stance_diagnostics=True,
            )

        written_paths = [str(call.args[0]) for call in mock_mediapy.write_video.call_args_list]
        assert any(path.endswith("_best.mp4") for path in written_paths)
        assert any(path.endswith("_best_side.mp4") for path in written_paths)
        assert any(path.endswith("_best_front.mp4") for path in written_paths)
        assert all(len(call.args[1]) == 1 for call in mock_mediapy.write_video.call_args_list)
        assert all(call.kwargs["fps"] == expected_fps for call in mock_mediapy.write_video.call_args_list)
        assert (tmp_path / "dino_ppo_stage1_best_stance.csv").exists()
        assert mock_model.predict.call_count == 1
        assert mock_env.step.call_count == 1
        assert mock_env._camera.azimuth == 135.0
        assert mock_env._camera.elevation == -20.0
        assert mock_env._camera.distance == 3.0


class TestStanceCsvPadColumns:
    """Every limb has floor readings. Box soles also have pad measurements."""

    @staticmethod
    def _replay(tmp_path, model_id, steps):
        """Replay *model_id*'s hold env under a zero-action policy (no rendering, plant checks stubbed)."""
        pytest.importorskip("mujoco")
        import csv
        import os

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from environments.shared.config import load_stage_config
        from environments.shared.evaluation import replay_seed
        from environments.shared.gait.morphology import Morphology
        from environments.shared.gait.recorder import SubstepContactRecorder
        from environments.shared.species_registry import env_class

        class Unrendered(env_class(model_id)):  # type: ignore[misc,valid-type]
            def render(self):
                return np.zeros((4, 4, 3), dtype=np.uint8)

        env_kwargs = load_stage_config(model_id, "hold")["env_kwargs"]
        # Record the same actions independently for comparison with the CSV.
        with Unrendered(**env_kwargs) as probe:
            nu = probe.action_space.shape[0]
            morphology = Morphology.from_env(probe, model_id)
            with SubstepContactRecorder(probe, morphology) as recorder:
                probe.reset(seed=replay_seed(42, 1))
                for _ in range(steps):
                    probe.step(np.zeros(nu, dtype=np.float32))
                    recorder.end_step()
                trace = recorder.end_episode(truncated=True)
        model = MagicMock()
        model.predict.side_effect = lambda obs, deterministic=True: (np.zeros(nu, dtype=np.float32), None)
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            return MagicMock() if name == "mediapy" else real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=mock_import),
            patch("environments.shared.plant_contract.validate_model_plant"),
            patch("environments.shared.plant_contract.validate_environment_plant"),
            # No VecNormalize here, so the replay needs no SB3: the shared `test` matrix runs this without it.
            patch(
                "environments.shared.policy_loading._ensure_sb3",
                return_value={"DummyVecEnv": MagicMock(), "VecNormalize": MagicMock()},
            ),
        ):
            record_stage_video(
                model,
                env_class=Unrendered,
                env_kwargs=env_kwargs,
                stage=1,
                stage_dir=str(tmp_path),
                model_id=model_id,
                plant_identity=_plant_identity(species=model_id.species, embodiment=model_id.embodiment),
                label="selected",
                max_steps=steps,
                collect_stance_diagnostics=True,
            )
        (path,) = tmp_path.glob("*_selected_stance.csv")
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        return rows, trace, morphology

    @pytest.mark.parametrize("model_id", model_ids(), ids=str)
    def test_floor_columns_match_every_step_and_limb(self, tmp_path, model_id):
        from environments.shared.gait.events import down_mask

        rows, trace, _ = self._replay(tmp_path, model_id, 12)
        assert len(rows) == trace.length == 12
        for suffix, values in (("floor_force_n", trace.leg_floor_mean), ("floor_down", down_mask(trace.leg_down_frac))):
            names = [f"{label}_{suffix}" for label in trace.labels]
            assert {key for key in rows[0] if key.endswith(f"_{suffix}")} == set(names)
            np.testing.assert_array_equal([[float(row[key]) for key in names] for row in rows], values)

    def test_unmeasured_floor_readings_are_blank_and_measured_zeroes_are_kept(self):
        from environments.shared.evaluation import _merge_pad_columns
        from environments.shared.gait.pad_telemetry import PadLayout

        recorder = MagicMock()
        recorder.end_episode.return_value = SimpleNamespace(
            labels=("r", "l"),
            length=2,
            leg_floor_mean=np.array([[np.nan, 0.0], [4.0, np.inf]]),
            leg_down_frac=np.array([[np.nan, 0.0], [0.5, np.inf]]),
        )
        rows = [{}, {}]
        _merge_pad_columns((recorder, PadLayout(feet=())), rows, terminated=False, truncated=True)
        definition = {"floor_contact_threshold_n": 0.1, "floor_down_substep_fraction": 0.5}
        assert rows == [
            {**definition, "l_floor_force_n": 0.0, "l_floor_down": 0.0},
            {**definition, "r_floor_force_n": 4.0, "r_floor_down": 1.0},
        ]
        recorder.detach.assert_called_once()

    def test_the_tyrannosaurus_rex_csv_has_each_pads_columns_and_they_are_the_recorders(self, tmp_path):
        from environments.shared.gait.pad_telemetry import PadLayout, pad_step_columns

        steps = 60
        rows, trace, morphology = self._replay(tmp_path, TYRANNOSAURUS_REX, steps)
        assert len(rows) == steps
        whole_foot = ("foot_cop_fore_aft", "toe_margin_nm", "heel_margin_nm")
        digits = tuple(f"toe_{digit}_{field}" for digit in ("d2", "d3", "d4") for field in ("load_share", "load_pos"))
        names = tuple(
            f"{side}_{field}" for side in "rl" for field in ("sole_cop_fore_aft", "digit_share", *whole_foot, *digits)
        )
        # Every column of the layout (a value missing from a step is left out of its row, as the CSV does; a
        # digit that carries nothing in these 60 steps has no load position on any of them).
        assert {name for name in names if not name.endswith("_load_pos")} <= {name for row in rows for name in row}
        expected = pad_step_columns(trace, PadLayout.from_morphology(morphology))
        assert set(expected) == set(names)
        for step, row in enumerate(rows):
            for name in names:
                value = float(expected[name][step])
                assert row.get(name, "") == ("" if np.isnan(value) else str(value)), (step, name)
        loaded = [float(row["r_sole_cop_fore_aft"]) for row in rows if row["r_sole_cop_fore_aft"]]
        assert loaded and all(-1.0 <= value <= 1.0 for value in loaded)
        assert all(0.0 < float(row["l_digit_share"]) < 1.0 for row in rows[20:])
        # The whole foot on the statue: inside its span, both margins positive.
        assert all(-1.0 < float(row["r_foot_cop_fore_aft"]) < 1.0 for row in rows[20:])
        assert all(float(row["l_toe_margin_nm"]) > 0 and float(row["l_heel_margin_nm"]) > 0 for row in rows[20:])

    def test_a_model_without_a_box_sole_gets_no_pad_column(self, tmp_path):
        rows, _, _ = self._replay(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, 10)
        assert len(rows) == 10
        pad_column = re.compile(
            r"^[a-z]+_(sole_cop_fore_aft|digit_share|foot_cop_fore_aft|toe_margin_nm|heel_margin_nm|"
            r"[a-z0-9_]+_load_(share|pos))$"
        )
        # The stance snapshot's own per-foot load share stays; no pad, whole-foot or digit column joins it.
        assert {name for row in rows for name in row if pad_column.match(name)} == {
            "r_foot_load_share",
            "l_foot_load_share",
            "standard_touch_r_foot_load_share",
            "standard_touch_l_foot_load_share",
        }


class TestStanceCsvCommandColumns:
    """The replay's stance CSV carries each actuator's command, raw mean and joint position, and nothing else moves."""

    @staticmethod
    def _replay(tmp_path, checkpoint, model, *, collect):
        """Replay *model*, the tiny real checkpoint (:mod:`.episode_trace_helpers`), unrendered; the rows and steps."""
        import csv

        from environments.shared.species_registry import env_class

        from .episode_trace_helpers import TYRANNOSAURUS_REX as MODEL

        class Unrendered(env_class(MODEL)):  # type: ignore[misc,valid-type]
            def render(self):
                return np.zeros((4, 4, 3), dtype=np.uint8)

        seen: list[tuple[np.ndarray, np.ndarray]] = []
        predict = model.predict

        def recording(obs, deterministic=True):
            action, state = predict(obs, deterministic=deterministic)
            seen.append((np.array(obs, copy=True), np.array(action, copy=True)))
            return action, state

        model.predict = recording
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            return MagicMock() if name == "mediapy" else real_import(name, *args, **kwargs)

        out = tmp_path / ("collect" if collect else "plain")
        try:
            with patch("builtins.__import__", side_effect=mock_import):
                record_stage_video(
                    model,
                    env_class=Unrendered,
                    env_kwargs=checkpoint.stage_config["env_kwargs"],
                    stage=1,
                    stage_dir=str(out),
                    model_id=MODEL,
                    vecnorm_path=str(checkpoint.vecnorm),
                    label="selected",
                    max_steps=40,
                    collect_stance_diagnostics=collect,
                )
        finally:
            model.predict = predict
        rows = []
        for path in out.glob("*_selected_stance.csv"):
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        return rows, seen

    def test_the_columns_are_the_sent_command_and_the_raw_mean_and_the_replay_is_unchanged(self, tmp_path):
        pytest.importorskip("mujoco")
        pytest.importorskip("stable_baselines3")
        import mujoco
        import torch

        from environments.shared.policy_loading import load_sb3_model

        from .episode_trace_helpers import BIASED_ACTUATOR, tiny_checkpoint

        checkpoint = tiny_checkpoint(tmp_path)
        model = load_sb3_model(str(checkpoint.model), device="cpu")
        plain_rows, plain = self._replay(tmp_path, checkpoint, model, collect=False)
        torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
        rows, seen = self._replay(tmp_path, checkpoint, model, collect=True)
        # The second forward pass draws nothing, and the replay sees and sends exactly what it did without the CSV.
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert np.array_equal(np.random.get_state()[1], numpy_state[1])
        assert plain_rows == [] and len(seen) == len(plain) == len(rows) == 40
        for (obs, action), (plain_obs, plain_action) in zip(seen, plain):
            np.testing.assert_array_equal(obs, plain_obs)
            np.testing.assert_array_equal(action, plain_action)
        from environments.shared.species_registry import env_class

        from .episode_trace_helpers import TYRANNOSAURUS_REX as MODEL

        env = env_class(MODEL)(**checkpoint.stage_config["env_kwargs"])
        try:
            plant = env.unwrapped.model
            names = [mujoco.mj_id2name(plant, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(plant.nu)]
        finally:
            env.close()
        for row, (_obs, action) in zip(rows, seen):
            for index, name in enumerate(names):
                assert float(row[f"{name}_command"]) == float(action[index])
                raw = float(row[f"{name}_raw_mean"])
                assert float(np.clip(np.float32(raw), -1.0, 1.0)) == float(action[index])
                assert row[f"{name}_joint_pos"] != ""
            assert float(row[f"{BIASED_ACTUATOR}_raw_mean"]) > 1.0 and float(row[f"{BIASED_ACTUATOR}_command"]) == 1.0


class TestEvaluateFunction:
    """Test the evaluate() function with mocked dependencies."""

    def test_evaluate_runs_episodes(self):
        """evaluate() should run n_episodes and log results."""
        mock_sb3 = {
            "PPO": MagicMock(),
            "SAC": MagicMock(),
            "Monitor": MagicMock(),
            "DummyVecEnv": MagicMock(),
            "VecNormalize": MagicMock(),
        }

        mock_vec_env = MagicMock()
        obs = np.zeros((1, 10))
        mock_vec_env.reset.return_value = obs
        # Simulate 2 episodes of 2 steps each
        mock_vec_env.step.side_effect = [
            (obs, np.array([1.0]), [False], [{"forward_vel": 1.0}]),
            (obs, np.array([1.0]), [True], [{"forward_vel": 1.0, "termination_reason": "truncated"}]),
            (obs, np.array([1.0]), [False], [{"forward_vel": 1.0}]),
            (obs, np.array([1.0]), [True], [{"forward_vel": 1.0, "termination_reason": "fallen"}]),
        ]
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env

        mock_model = MagicMock()
        mock_model.predict.return_value = (np.array([0.0]), None)
        identity = _plant_identity()
        attach_plant_identity(mock_model, identity)
        mock_sb3["PPO"].load.return_value = mock_model

        mock_species_cfg = MagicMock()
        mock_species_cfg.model_id = VELOCIRAPTOR_MONGOLIENSIS
        mock_species_cfg.height_label = "Pelvis height"
        mock_species_cfg.success_keys = []

        stage_configs = {
            1: {"name": "balance", "env_kwargs": {"forward_vel_weight": 0.0}},
        }

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=identity),
        ):
            result = evaluate(
                species_cfg=mock_species_cfg,
                stage_configs=stage_configs,
                model_path="/tmp/stage1_model.zip",
                n_episodes=2,
                render=False,
                stage=1,
                allow_unnormalized=True,
            )

        mock_vec_env.close.assert_called_once()
        assert result["mean_total_reward"] == 2.0
        assert result["n_episodes"] == 2
        assert result["termination_counts"] == {"truncated": 1, "fallen": 1}

    def test_untagged_model_fails_closed_and_closes_environment(self):
        mock_sb3 = {
            "PPO": MagicMock(),
            "SAC": MagicMock(),
            "Monitor": MagicMock(),
            "DummyVecEnv": MagicMock(),
            "VecNormalize": MagicMock(),
        }
        mock_vec_env = MagicMock()
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env
        mock_sb3["PPO"].load.return_value = SimpleNamespace()
        species_cfg = SimpleNamespace(
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            env_class=MagicMock(),
            height_label="Pelvis height",
            success_keys=[],
        )

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
            pytest.raises(PlantCompatibilityError, match="has no plant identity"),
        ):
            evaluate(
                species_cfg=species_cfg,
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path="/tmp/legacy_stage1_model.zip",
                render=False,
                stage=1,
                allow_unnormalized=True,
            )

        mock_vec_env.close.assert_called_once()

    def test_untagged_vecnormalize_fails_before_model_load(self):
        mock_sb3 = {
            "PPO": MagicMock(),
            "SAC": MagicMock(),
            "Monitor": MagicMock(),
            "DummyVecEnv": MagicMock(),
            "VecNormalize": MagicMock(),
        }
        mock_vec_env = MagicMock()
        legacy_vecnorm = SimpleNamespace(close=MagicMock())
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env
        mock_sb3["VecNormalize"].load.return_value = legacy_vecnorm
        species_cfg = SimpleNamespace(
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            env_class=MagicMock(),
            height_label="Pelvis height",
            success_keys=[],
        )

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
            patch("environments.shared.evaluation.Path.exists", return_value=True),
            pytest.raises(PlantCompatibilityError, match="has no plant identity"),
        ):
            evaluate(
                species_cfg=species_cfg,
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path="/tmp/stage1_model.zip",
                render=False,
                stage=1,
            )

        legacy_vecnorm.close.assert_called_once()
        mock_sb3["PPO"].load.assert_not_called()


def _mock_sb3():
    return {
        "PPO": MagicMock(),
        "SAC": MagicMock(),
        "Monitor": MagicMock(),
        "DummyVecEnv": MagicMock(),
        "VecNormalize": MagicMock(),
    }


def _species_cfg():
    return SimpleNamespace(
        model_id=VELOCIRAPTOR_MONGOLIENSIS,
        env_class=MagicMock(),
        height_label="Pelvis height",
        success_keys=[],
    )


def _two_step_episode(target):
    """Make *target* (a VecEnv mock) play one two-step episode."""
    obs = np.zeros((1, 10))
    target.reset.return_value = obs
    target.step.side_effect = [
        (obs, np.array([1.0]), [False], [{"forward_vel": 1.0}]),
        (obs, np.array([1.0]), [True], [{"forward_vel": 1.0, "termination_reason": "truncated"}]),
    ]


def _tagged_model():
    model = MagicMock()
    model.predict.return_value = (np.array([0.0]), None)
    attach_plant_identity(model, _plant_identity())
    return model


class TestEvaluateSidecarResolution:
    """evaluate() must find both sidecar conventions and fail closed on neither (ER1).

    It used to probe only ``<base>_vecnorm.pkl``, so every periodic
    ``<prefix>_<steps>_steps.zip`` checkpoint — whose sidecar is
    ``<prefix>_vecnormalize_<steps>_steps.pkl`` — was scored on raw
    observations after one warning.
    """

    def test_periodic_checkpoint_loads_its_vecnormalize_sidecar(self, tmp_path):
        model_path = tmp_path / "stage1_500000_steps.zip"
        model_path.touch()
        sidecar = tmp_path / "stage1_vecnormalize_500000_steps.pkl"
        sidecar.touch()
        mock_sb3 = _mock_sb3()
        mock_sb3["DummyVecEnv"].return_value = MagicMock()
        normalized = MagicMock()
        attach_plant_identity(normalized, _plant_identity())
        _two_step_episode(normalized)
        mock_sb3["VecNormalize"].load.return_value = normalized
        mock_sb3["PPO"].load.return_value = _tagged_model()

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
        ):
            evaluate(
                species_cfg=_species_cfg(),
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path=str(model_path),
                n_episodes=1,
                render=False,
                stage=1,
            )

        mock_sb3["VecNormalize"].load.assert_called_once()
        assert mock_sb3["VecNormalize"].load.call_args.args[0] == str(sidecar)
        assert normalized.training is False
        assert normalized.norm_reward is False

    def test_missing_sidecar_fails_closed_before_the_model_loads(self, tmp_path):
        mock_sb3 = _mock_sb3()
        mock_vec_env = MagicMock()
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
            pytest.raises(FileNotFoundError, match="--allow-unnormalized"),
        ):
            evaluate(
                species_cfg=_species_cfg(),
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path=str(tmp_path / "stage1_500000_steps.zip"),
                render=False,
                stage=1,
            )

        mock_vec_env.close.assert_called_once()
        mock_sb3["VecNormalize"].load.assert_not_called()
        mock_sb3["PPO"].load.assert_not_called()

    def test_allow_unnormalized_downgrades_to_a_loud_warning(self, tmp_path, caplog):
        mock_sb3 = _mock_sb3()
        mock_vec_env = MagicMock()
        _two_step_episode(mock_vec_env)
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env
        mock_sb3["PPO"].load.return_value = _tagged_model()

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
            caplog.at_level(logging.WARNING, logger="environments.shared.evaluation"),
        ):
            evaluate(
                species_cfg=_species_cfg(),
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path=str(tmp_path / "stage1_500000_steps.zip"),
                n_episodes=1,
                render=False,
                stage=1,
                allow_unnormalized=True,
            )

        assert any("UNNORMALIZED EVAL" in record.message for record in caplog.records)
        mock_sb3["VecNormalize"].load.assert_not_called()
        mock_vec_env.close.assert_called_once()


class TestEvaluateSeeding:
    """evaluate() must seed its environment (ER3).

    Unseeded, ``reset_noise_scale`` drew from OS entropy, so no two CLI
    evaluations were comparable and checkpoint comparisons were unpaired.
    """

    def _run(self, tmp_path, **kwargs):
        mock_sb3 = _mock_sb3()
        mock_vec_env = MagicMock()
        _two_step_episode(mock_vec_env)
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env
        mock_sb3["PPO"].load.return_value = _tagged_model()
        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
        ):
            evaluate(
                species_cfg=_species_cfg(),
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path=str(tmp_path / "stage1_model.zip"),
                n_episodes=1,
                render=False,
                stage=1,
                allow_unnormalized=True,
                **kwargs,
            )
        return mock_vec_env

    def test_the_default_seed_is_a_fixed_constant_independent_of_training(self, tmp_path):
        from environments.shared.evaluation import DEFAULT_EVAL_SEED

        vec_env = self._run(tmp_path)
        vec_env.seed.assert_called_once_with(DEFAULT_EVAL_SEED)
        # Not derived from the CLI's default training seed (42) or the
        # trainer's eval-env offset (seed + 1000).
        assert DEFAULT_EVAL_SEED not in (42, 1042)

    def test_an_explicit_seed_reaches_the_env_before_the_first_reset(self, tmp_path):
        vec_env = self._run(tmp_path, seed=7)
        vec_env.seed.assert_called_once_with(7)
        seed_call = next(i for i, (name, _, _) in enumerate(vec_env.mock_calls) if name == "seed")
        reset_call = next(i for i, (name, _, _) in enumerate(vec_env.mock_calls) if name == "reset")
        assert seed_call < reset_call

    def test_the_evaluation_seed_survives_the_checkpoints_saved_training_seed(self, tmp_path):
        """SB3's load() re-seeds the env with a checkpoint's saved seed; ours must win.

        ``load()`` runs ``_setup_model`` -> ``set_random_seed(self.seed)`` ->
        ``env.seed(<training seed>)`` for any zip that carries a seed
        (``--override ppo.seed=N``, external checkpoints).  A VecEnv seed is
        only queued until the next reset, so seeding before the load let the
        training seed replace the evaluation seed and the panel was paired on
        the training seed instead.
        """
        mock_sb3 = _mock_sb3()
        mock_vec_env = MagicMock()
        _two_step_episode(mock_vec_env)
        mock_sb3["DummyVecEnv"].return_value = mock_vec_env

        def load_like_sb3(path, env=None, **_load_kwargs):
            env.seed(42)  # the checkpoint's saved training seed
            return _tagged_model()

        mock_sb3["PPO"].load.side_effect = load_like_sb3
        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
        ):
            evaluate(
                species_cfg=_species_cfg(),
                stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                model_path=str(tmp_path / "stage1_model.zip"),
                n_episodes=1,
                render=False,
                stage=1,
                allow_unnormalized=True,
                seed=7,
            )
        seeds = [args[0] for name, args, _ in mock_vec_env.mock_calls if name == "seed"]
        assert seeds == [42, 7], seeds
        last_seed = max(i for i, (name, _, _) in enumerate(mock_vec_env.mock_calls) if name == "seed")
        first_reset = next(i for i, (name, _, _) in enumerate(mock_vec_env.mock_calls) if name == "reset")
        assert last_seed < first_reset

    def test_same_seed_reproduces_the_panel_on_a_real_vec_env(self, tmp_path):
        """Two runs with one seed give identical numbers; a new seed does not."""
        gym = pytest.importorskip("gymnasium")
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        class NoisyEnv(gym.Env):
            observation_space = gym.spaces.Box(-10.0, 10.0, (1,), dtype=np.float32)
            action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

            def __init__(self, render_mode=None):
                self._t = 0

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self._t = 0
                return self.np_random.normal(size=1).astype(np.float32), {}

            def step(self, action):
                self._t += 1
                obs = self.np_random.normal(size=1).astype(np.float32)
                return obs, float(obs[0]), self._t >= 3, False, {"forward_vel": 0.0}

        class FakePPO:
            @staticmethod
            def load(path, env=None, **_load_kwargs):
                return _tagged_model()

        sb3 = {
            "PPO": FakePPO,
            "SAC": FakePPO,
            "Monitor": Monitor,
            "DummyVecEnv": DummyVecEnv,
            "VecNormalize": VecNormalize,
        }
        panels = []

        def run(seed):
            with (
                patch("environments.shared.policy_loading._ensure_sb3", return_value=sb3),
                patch("environments.shared.plant_contract.current_plant_identity", return_value=_plant_identity()),
                patch("environments.shared.plant_contract.validate_environment_plant"),
                patch(
                    "environments.shared.evaluation._log_eval_results",
                    side_effect=lambda cfg, agg, n: panels.append(agg["mean_total_reward"]),
                ),
            ):
                evaluate(
                    species_cfg=SimpleNamespace(
                        model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=NoisyEnv, success_keys=[]
                    ),
                    stage_configs={1: {"name": "balance", "env_kwargs": {}}},
                    model_path=str(tmp_path / "stage1_model.zip"),
                    n_episodes=4,
                    render=False,
                    stage=1,
                    allow_unnormalized=True,
                    seed=seed,
                )

        run(123)
        run(123)
        run(456)
        assert panels[0] == panels[1]
        assert panels[0] != panels[2]


class TestPostEvalEpisodes:
    """train()'s post-training panels must be sizable and skippable (EE4).

    The 50-episode quality panel plus the 30-episode velocity panel ran
    after every run with no knob to skip them, costing smoke, debug and CI
    invocations about half their wall time.
    """

    @staticmethod
    def _report(tmp_path, monkeypatch, post_eval_episodes):
        from environments.shared import train_base

        captured = {}

        def _panels(*args, **kwargs):
            captured.update(kwargs)
            return {"quality_eval_checkpoint": "final_model", "mean_forward_vel": 1.5}

        monkeypatch.setattr(train_base, "_post_training_eval_panels", _panels)
        (tmp_path / "models").mkdir()
        train_base._report_hpt_metrics(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, success_keys=[]),
            MagicMock(),
            MagicMock(),
            SimpleNamespace(best_mean_reward=12.5),
            tmp_path,
            tmp_path / "models",
            1,
            1000,
            "ppo",
            post_eval_episodes=post_eval_episodes,
        )
        return captured, json.loads((tmp_path / "metrics.json").read_text())

    def test_zero_skips_the_panels_but_still_writes_metrics_json(self, tmp_path, monkeypatch):
        captured, metrics = self._report(tmp_path, monkeypatch, 0)
        assert captured == {}, "the panels ran despite post_eval_episodes=0"
        assert metrics["post_eval_skipped"] is True
        assert metrics["quality_eval_checkpoint"] is None
        assert "mean_forward_vel" not in metrics, "skipped panels must not fabricate numbers"
        assert metrics["best_mean_reward"] == 12.5
        assert metrics["timesteps"] == 1000

    def test_none_keeps_the_historical_50_and_30_episode_panels(self, tmp_path, monkeypatch):
        captured, metrics = self._report(tmp_path, monkeypatch, None)
        # command_mode: the stage's, for the handoff sidecar's identity rule (decision D-D60); no stage config here.
        assert captured == {"quality_episodes": 50, "velocity_episodes": 30, "command_mode": "none"}
        assert "post_eval_skipped" not in metrics
        assert metrics["mean_forward_vel"] == 1.5

    def test_a_positive_value_sizes_both_panels(self, tmp_path, monkeypatch):
        captured, _ = self._report(tmp_path, monkeypatch, 3)
        assert captured == {"quality_episodes": 3, "velocity_episodes": 3, "command_mode": "none"}

    def test_the_counts_reach_the_rollout_loops(self, tmp_path, monkeypatch):
        pytest.importorskip("stable_baselines3")  # _post_training_eval_panels loads the checkpoint via SB3
        from environments.shared import evaluation, train_base

        seen = {}
        monkeypatch.setattr(
            evaluation, "eval_policy_quality", lambda *a, n_episodes: seen.__setitem__("quality", n_episodes) or {}
        )
        monkeypatch.setattr(
            evaluation,
            "eval_policy",
            lambda *a, n_episodes: seen.__setitem__("velocity", n_episodes) or ([], [], [], [], []),
        )
        (tmp_path / "models").mkdir()
        panel = train_base._post_training_eval_panels(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, success_keys=[]),
            MagicMock(),
            MagicMock(),
            tmp_path / "models",
            "ppo",
            None,
            quality_episodes=4,
            velocity_episodes=2,
            command_mode="none",
        )
        assert seen == {"quality": 4, "velocity": 2}
        assert panel["quality_eval_checkpoint"] == "final_model"

    def test_the_panel_records_the_success_count_and_writes_no_evidence(self, tmp_path, monkeypatch):
        """D-B12: the exact k / n beside the rounded rate, from the handoff pair; no evaluation_selected.csv is
        written (the task_success/v1 evidence panel left with the gate, decision D-D59), and the panel is not
        re-seeded or resized for it."""
        import inspect

        pytest.importorskip("stable_baselines3")
        from environments.shared import curriculum as curriculum_package
        from environments.shared import evaluation, train_base

        models = tmp_path / "models"
        models.mkdir()
        (models / "robust_best_model.zip").write_bytes(b"weights")
        (models / "robust_best_model_vecnorm.pkl").write_bytes(b"stats")
        load_seeds = []

        class _Alg:
            @staticmethod
            def load(path, env=None, **load_kwargs):
                load_seeds.append(load_kwargs.get("seed", "absent"))
                return object()

        eval_env = MagicMock()
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {"PPO": _Alg, "SAC": _Alg})
        monkeypatch.setattr(curriculum_package, "load_vecnorm_stats", lambda *a, **k: True)
        monkeypatch.setattr(evaluation, "eval_policy_quality", lambda *a, n_episodes: {})
        seen: dict = {}

        def eval_policy(*a, n_episodes):
            seen["n_episodes"] = n_episodes
            return ([600.0] * 10, [1000] * 10, [1.0] * 10, [1.0] * 7 + [0.0] * 3, [5.0] * 10)

        monkeypatch.setattr(evaluation, "eval_policy", eval_policy)
        panel = train_base._post_training_eval_panels(
            SimpleNamespace(model_id=ALLOSAURUS_FRAGILIS, success_keys=["course_complete"]),
            MagicMock(),
            eval_env,
            models,
            "ppo",
            None,
            quality_episodes=4,
            velocity_episodes=10,
            command_mode="none",
        )
        assert seen["n_episodes"] == 10
        assert panel["quality_eval_checkpoint"] == "robust_best_model"
        # A train() archive records its training seed (D-D11); loading it with seed=None keeps SB3 from
        # re-seeding eval_env on the handoff.
        assert load_seeds == [None]
        assert "best_mean_forward_vel" not in panel and "best_mean_success_rate" not in panel
        assert panel["mean_forward_vel"] == 1.0
        assert (panel["success_count"], panel["n_success_episodes"]) == (7, 10)
        assert panel["mean_success_rate"] == pytest.approx(0.7)
        assert not {"selected_mean_reward", "selected_mean_episode_length"} & set(panel)
        eval_env.seed.assert_not_called()
        assert not (tmp_path / "evaluation_selected.csv").exists()
        assert list(inspect.signature(train_base.run_success_panel).parameters) == [
            "eval_model",
            "eval_env",
            "species_cfg",
            "n_episodes",
        ]

    def test_a_panel_without_a_handoff_pair_records_the_count_of_the_final_model(self, tmp_path, monkeypatch):
        pytest.importorskip("stable_baselines3")
        from environments.shared import evaluation, train_base

        (tmp_path / "models").mkdir()
        eval_env = MagicMock()
        monkeypatch.setattr(evaluation, "eval_policy_quality", lambda *a, n_episodes: {})
        monkeypatch.setattr(
            evaluation,
            "eval_policy",
            lambda *a, n_episodes: ([1.0] * 3, [10] * 3, [0.0] * 3, [1.0, 0.0, 0.0], [0.0] * 3),
        )
        panel = train_base._post_training_eval_panels(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, success_keys=[]),
            MagicMock(),
            eval_env,
            tmp_path / "models",
            "ppo",
            None,
            quality_episodes=4,
            velocity_episodes=3,
            command_mode="none",
        )
        assert panel["quality_eval_checkpoint"] == "final_model"
        assert (panel["success_count"], panel["n_success_episodes"]) == (1, 3)
        eval_env.seed.assert_not_called()
        assert not (tmp_path / "evaluation_selected.csv").exists()

    def test_an_orphaned_best_model_uses_the_live_final_pair(self, tmp_path, monkeypatch):
        pytest.importorskip("stable_baselines3")
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from environments.shared import evaluation, train_base

        (tmp_path / "best_model.zip").write_bytes(b"orphan")
        train_env = VecNormalize(DummyVecEnv([lambda: gym.make("CartPole-v1")]))
        eval_env = VecNormalize(DummyVecEnv([lambda: gym.make("CartPole-v1")]))
        model = SimpleNamespace(get_vec_normalize_env=lambda: train_env)
        try:
            train_env.obs_rms.mean[:] = 12.0
            quality = MagicMock(return_value={})
            monkeypatch.setattr(evaluation, "eval_policy_quality", quality)
            monkeypatch.setattr(evaluation, "eval_policy", lambda *args, **kw: ([], [], [], [], []))
            panel = train_base._post_training_eval_panels(
                SimpleNamespace(success_keys=[]),
                model,
                eval_env,
                tmp_path,
                "ppo",
                None,
                quality_episodes=1,
                velocity_episodes=1,
                command_mode="none",
            )
            quality.assert_called_once_with(model, eval_env, n_episodes=1)
            assert panel["quality_eval_checkpoint"] == "final_model"
            np.testing.assert_array_equal(eval_env.obs_rms.mean, train_env.obs_rms.mean)
            assert eval_env.training is False and eval_env.norm_reward is False
        finally:
            train_env.close()
            eval_env.close()

    @pytest.mark.parametrize("selected", [False, True], ids=["no-final-stats", "lost-handoff-stats"])
    def test_panels_without_matching_statistics_are_skipped(self, tmp_path, monkeypatch, selected):
        from environments.shared import curriculum, evaluation, policy_loading, train_base

        monkeypatch.setattr(policy_loading, "_ensure_sb3", lambda: {"PPO": object})
        if selected:
            (tmp_path / "best_model.zip").touch()
            (tmp_path / "best_model_vecnorm.pkl").touch()
            monkeypatch.setattr(train_base, "load_sb3_model", lambda *a, **kw: object())
            monkeypatch.setattr(curriculum, "load_vecnorm_stats", lambda *a, **kw: False)
        model = SimpleNamespace(get_vec_normalize_env=lambda: None)
        quality, velocity = MagicMock(), MagicMock()
        monkeypatch.setattr(evaluation, "eval_policy_quality", quality)
        monkeypatch.setattr(evaluation, "eval_policy", velocity)
        panel = train_base._post_training_eval_panels(
            SimpleNamespace(success_keys=[]),
            model,
            MagicMock(),
            tmp_path,
            "ppo",
            None,
            quality_episodes=1,
            velocity_episodes=1,
            command_mode="none",
        )
        assert panel == {"post_eval_skipped": True, "quality_eval_checkpoint": None}
        quality.assert_not_called()
        velocity.assert_not_called()

    def test_train_threads_the_knob_through_to_the_report(self):
        """The parameter exists on train() and reaches _report_hpt_metrics."""
        import ast
        import inspect

        from environments.shared import train_base

        assert "post_eval_episodes" in inspect.signature(train_base.train).parameters
        tree = ast.parse(inspect.getsource(train_base.train))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_report_hpt_metrics"
        ]
        assert calls, "train() no longer calls _report_hpt_metrics"
        assert all(any(kw.arg == "post_eval_episodes" for kw in call.keywords) for call in calls)

    def test_the_cli_exposes_the_knob(self):
        from environments.shared.cli import main

        mock_train = MagicMock()
        mock_load = MagicMock(return_value={1: {"env_kwargs": {}, "ppo_kwargs": {}}})
        cfg = MagicMock()
        cfg.model_id = VELOCIRAPTOR_MONGOLIENSIS
        cfg.stage_descriptions = "1=balance"
        with (
            patch("environments.shared.config.load_all_stages", mock_load),
            patch("environments.shared.train_base.train", mock_train),
            patch("sys.argv", ["prog", "train", "--stage", "1", "--timesteps", "10", "--post-eval-episodes", "0"]),
        ):
            main(cfg)
        assert mock_train.call_args.kwargs["post_eval_episodes"] == 0


class TestEvalCliFlags:
    """The eval subcommand must expose --allow-unnormalized and --seed (ER1/ER3)."""

    @staticmethod
    def _run_eval(argv):
        from environments.shared.cli import main

        mock_eval = MagicMock()
        cfg = MagicMock()
        cfg.model_id = VELOCIRAPTOR_MONGOLIENSIS
        cfg.stage_descriptions = "1=balance"
        with (
            patch("environments.shared.config.load_all_stages", MagicMock(return_value={1: {}})),
            patch("environments.shared.evaluation.evaluate", mock_eval),
            patch("sys.argv", ["prog", "eval", "/tmp/model.zip", *argv]),
        ):
            main(cfg)
        return mock_eval.call_args.kwargs

    def test_defaults_fail_closed_on_the_fixed_seed(self):
        from environments.shared.evaluation import DEFAULT_EVAL_SEED

        kwargs = self._run_eval([])
        assert kwargs["allow_unnormalized"] is False
        assert kwargs["seed"] == DEFAULT_EVAL_SEED

    def test_flags_are_forwarded(self):
        kwargs = self._run_eval(["--allow-unnormalized", "--seed", "9"])
        assert kwargs["allow_unnormalized"] is True
        assert kwargs["seed"] == 9


class TestDetectStageFromPath:
    """Stage inference must understand both run-directory generations."""

    def test_legacy_stage_token_wins(self):
        from environments.shared.evaluation import detect_stage_from_path

        assert detect_stage_from_path("/runs/20260817/stage2/models/best_model.zip") == 2

    def test_nn_id_layout_maps_ids_to_legacy_numbers(self):
        from environments.shared.evaluation import detect_stage_from_path

        # 03_locomote is legacy stage 2 at manifest position 3 — the id
        # decides, never the digits. Regression: this silently fell back
        # to stage 1 and evaluated against the wrong env.
        assert detect_stage_from_path("/runs/x/03_locomote/models/best_model.zip") == 2
        assert detect_stage_from_path("/runs/x/01_hold/models/best_model.zip") == 1

    def test_semantic_only_stage_passes_through_as_id(self):
        from environments.shared.evaluation import detect_stage_from_path

        assert detect_stage_from_path("/runs/x/02_recover/models/recover_final.zip") == "recover"

    def test_unrecognized_paths_keep_the_historical_default(self):
        from environments.shared.evaluation import detect_stage_from_path

        assert detect_stage_from_path("/tmp/some_model.zip") == 1

    @staticmethod
    def _declare_pilot_model(tmp_path, monkeypatch):
        """A tmp configs root whose model ``PILOT`` declares the open id follow_direction."""
        import shutil

        from environments.shared import stage_manifest

        for real in (TYRANNOSAURUS_REX, VELOCIRAPTOR_MONGOLIENSIS):
            shutil.copytree(real.path(stage_manifest._CONFIGS_DIR), real.path(tmp_path / "configs"))
        model_dir = PILOT.path(tmp_path / "configs")
        model_dir.mkdir(parents=True)
        for name in ("hold.toml", "follow_direction.toml"):
            (model_dir / name).write_text("[stage]\nname = 'x'\n")
        (model_dir / "stages.toml").write_text(
            f'schema = "{stage_manifest.STAGE_MANIFEST_SCHEMA_V2}"\n'
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            '[[stages]]\nid = "follow_direction"\nconfig = "follow_direction.toml"\nwarm_start_from = "hold"\n'
            "deliverable = true\n"
        )
        monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", tmp_path / "configs")

    def test_open_id_nn_layout_passes_through_as_id_when_the_species_declares_it(self, tmp_path, monkeypatch):
        from environments.shared.evaluation import detect_stage_from_path

        self._declare_pilot_model(tmp_path, monkeypatch)
        path = "/runs/x/05_follow_direction/models/best_model.zip"
        assert detect_stage_from_path(path, model_id=PILOT) == "follow_direction"
        assert detect_stage_from_path(
            "/runs/x/05_follow_direction_20260901_120000/models/best.zip", model_id=PILOT
        ) == ("follow_direction")
        # Species-free, an NN_<word> directory cannot claim a stage (D-A12).
        assert detect_stage_from_path(path) == 1

    def test_species_filter_accepts_follow_and_rejects_an_undeclared_id(self):
        from environments.shared.evaluation import detect_stage_from_path

        path = "/runs/x/03_follow_direction/models/best_model.zip"
        assert detect_stage_from_path(path, model_id=VELOCIRAPTOR_MONGOLIENSIS) == "follow_direction"
        unknown = "/runs/x/05_sprint/models/best_model.zip"
        assert detect_stage_from_path(unknown, model_id=VELOCIRAPTOR_MONGOLIENSIS) == 1
        # A reserved id the species does not declare is filtered the same way.
        assert (
            detect_stage_from_path("/runs/x/02_recover/models/best_model.zip", model_id=VELOCIRAPTOR_MONGOLIENSIS) == 1
        )
        assert (
            detect_stage_from_path("/runs/x/02_recover/models/best_model.zip", model_id=TYRANNOSAURUS_REX) == "recover"
        )

    def test_bare_open_id_is_not_read_as_a_stage(self, tmp_path, monkeypatch):
        from environments.shared.evaluation import detect_stage_from_path

        self._declare_pilot_model(tmp_path, monkeypatch)
        path = "/runs/x/follow_direction/models/best_model.zip"
        assert detect_stage_from_path(path) == 1
        assert detect_stage_from_path(path, model_id=PILOT) == 1


class TestEvaluateRefusesAHuntCheckpointPath:
    """Auto-detection refuses a hunt (legacy stage 3) path, never falling back to the hold (D-D59)."""

    @pytest.mark.parametrize(
        "path",
        [
            "/runs/tyrannosaurus_rex/stage3/best_model.zip",
            "/runs/x/stage3/stage3_final.zip",
            "/runs/x/03_behavior/models/best_model.zip",
            "/runs/x/03_behavior_20260901_120000/models/best_model.zip",
            "/runs/20260819/behavior/models/best_model.zip",
        ],
    )
    def test_a_hunt_path_is_refused_naming_the_decision_and_the_walk(self, path):
        from environments.shared.config import load_all_stages

        mock_sb3 = _mock_sb3()
        species_cfg = SimpleNamespace(
            model_id=TYRANNOSAURUS_REX, env_class=MagicMock(), height_label="Pelvis height", success_keys=[]
        )
        stage_configs = load_all_stages(TYRANNOSAURUS_REX)
        assert 3 not in stage_configs and 1 in stage_configs

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            pytest.raises(ValueError, match="D-D59") as refused,
        ):
            evaluate(species_cfg=species_cfg, stage_configs=stage_configs, model_path=path, render=False)

        assert "--stage locomote" in str(refused.value)
        species_cfg.env_class.assert_not_called()
        mock_sb3["DummyVecEnv"].assert_not_called()

    def test_only_the_component_detection_reads_decides(self):
        from environments.shared.config import load_all_stages
        from environments.shared.evaluation import _retired_hunt_path_component

        stage_configs = load_all_stages(TYRANNOSAURUS_REX)
        # The deepest stage component wins, as in detect_stage_from_path.
        assert (
            _retired_hunt_path_component("/runs/stage3/02_locomote/models/best.zip", stage_configs, TYRANNOSAURUS_REX)
            is None
        )
        assert (
            _retired_hunt_path_component("/runs/03_behavior/stage2/best.zip", stage_configs, TYRANNOSAURUS_REX) is None
        )
        assert _retired_hunt_path_component("/tmp/some_model.zip", stage_configs, TYRANNOSAURUS_REX) is None
        # A model that still declares stage 3 (the ladder fixture's shape) is not refused.
        assert (
            _retired_hunt_path_component("/runs/x/stage3/best.zip", {**stage_configs, 3: {}}, TYRANNOSAURUS_REX) is None
        )

    def test_an_explicit_stage_the_model_lacks_is_refused_before_any_environment(self):
        mock_sb3 = _mock_sb3()
        species_cfg = _species_cfg()

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            pytest.raises(ValueError, match=r"unknown stage 3 for this model; available: \['1'\]"),
        ):
            evaluate(
                species_cfg=species_cfg,
                stage_configs={1: {"name": "hold", "env_kwargs": {}}},
                model_path="/tmp/model.zip",
                render=False,
                stage=3,
            )

        species_cfg.env_class.assert_not_called()


class TestEvaluateRefusesARetiredStageFolder:
    """Decision D-D82 (5): a checkpoint under a folder named with a retired stage id is refused saying why that
    folder does not resolve, never scored on the hold that detection would fall back to, and an explicit
    retired stage names its replacement.  The ids are the ones decision D-D82 retired (stance, recovery and
    locomotion, renamed hold, recover and locomote)."""

    @staticmethod
    def _refusal(path, **kwargs):
        from environments.shared.config import load_all_stages

        mock_sb3 = _mock_sb3()
        species_cfg = SimpleNamespace(
            model_id=TYRANNOSAURUS_REX, env_class=MagicMock(), height_label="Pelvis height", success_keys=[]
        )
        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value=mock_sb3),
            pytest.raises(ValueError) as refused,
        ):
            evaluate(
                species_cfg=species_cfg,
                stage_configs=load_all_stages(TYRANNOSAURUS_REX),
                model_path=path,
                render=False,
                **kwargs,
            )
        species_cfg.env_class.assert_not_called()
        mock_sb3["DummyVecEnv"].assert_not_called()
        return str(refused.value)

    @pytest.mark.parametrize(
        ("path", "folder", "old", "new"),
        [
            ("/runs/x/02_recovery/models/best_model.zip", "02_recovery", "recovery", "recover"),
            (
                "/runs/x/03_locomotion_20261201_120000/models/best_model.zip",
                "03_locomotion_20261201_120000",
                "locomotion",
                "locomote",
            ),
            ("/runs/20260819/recovery/models/best_model.zip", "recovery", "recovery", "recover"),
        ],
    )
    def test_a_retired_folder_path_is_refused_saying_why(self, path, folder, old, new):
        message = self._refusal(path)
        assert message == (
            f"auto-detection cannot read the stage of {path!r}: folder {folder!r} predates the rename of its stage "
            f"id, so it does not resolve: {old!r} was renamed to {new!r} (decision D-D82); results saved under a "
            "retired stage id are not migrated; pass --stage to name the stage of this model to evaluate it on"
        )

    def test_the_deepest_component_decides(self):
        from environments.shared.evaluation import _retired_stage_path_note

        # The checkpoint's own stage{N} token, and a live stage folder nearer the checkpoint, win.
        assert _retired_stage_path_note("/runs/x/03_locomotion/models/stage2_final.zip", TYRANNOSAURUS_REX) is None
        assert _retired_stage_path_note("/runs/01_stance/02_locomote/models/best.zip", TYRANNOSAURUS_REX) is None
        # A retired folder nearer the checkpoint than a hunt folder is refused for what it is.
        message = self._refusal("/runs/stage3/01_stance/models/best.zip")
        assert "folder '01_stance' predates the rename of its stage id" in message
        assert "D-D59" not in message

    def test_an_explicit_retired_stage_names_its_replacement(self):
        assert self._refusal("/tmp/model.zip", stage="stance") == (
            "unknown stage 'stance' for this model: 'stance' was renamed to 'hold' (decision D-D82); use 'hold'"
        )
        assert "unknown stage 'stnce' for this model; available: [" in self._refusal("/tmp/model.zip", stage="stnce")


def test_log_eval_results_logs_heading_alignment_from_aggregated_key(caplog):
    import logging

    from environments.shared.evaluation import _log_eval_results

    species_cfg = SimpleNamespace(height_label="Pelvis height")
    with caplog.at_level(logging.INFO, logger="environments.shared.evaluation"):
        _log_eval_results(species_cfg, {"mean_mean_heading_alignment": 0.912}, 3)
    assert "Heading align:  0.912" in caplog.text


def test_quality_panel_keeps_tracking_and_conditional_terms_additive():
    """One quiet stand and one failed cruise. Both episodes count for every component."""
    env = MagicMock()
    env.step.side_effect = [
        (None, [3.0], [True], [{"reward_total": 3.0, "reward_tracking": 2.0, "reward_lateral_lean": 1.0}]),
        (None, [-149.0], [True], [{"reward_total": -149.0, "reward_tracking": 1.0, "termination_reason": "fallen"}]),
    ]
    model = MagicMock()
    model.predict.return_value = (None, None)
    metrics = eval_policy_quality(model, env, n_episodes=2)
    assert metrics["eval_reward_tracking"] == 1.5
    assert metrics["eval_reward_lateral_lean"] == 0.5
    assert metrics["eval_reward_termination"] == -75.0
    assert metrics["eval_reward_total"] == metrics["eval_mean_total_reward"] == -73.0
