"""Tests for environments.shared.curriculum.advancement."""

import logging
import re
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from environments.shared.curriculum import (
    CurriculumCallback,
    RewardRampCallback,
    StageThreshold,
    StageWarmupCallback,
)
from environments.shared.curriculum.stance_gate import STANCE_GATE_KIND
from environments.shared.model_id import ModelId


class TestCallbackMethodsMocked:
    """Test callback methods by constructing instances via __new__ and mocking."""

    def test_on_step_returns_true_before_eval_freq(self):
        """_on_step returns True when eval_freq hasn't been reached."""
        cb = object.__new__(CurriculumCallback)
        cb.eval_freq = 10000
        cb._last_eval_step = 0
        cb.num_timesteps = 5000
        assert cb._on_step() is True

    def test_on_step_delegates_to_standalone(self):
        """_on_step calls _on_step_standalone when eval_callback is None."""
        cb = object.__new__(CurriculumCallback)
        cb.eval_freq = 10000
        cb._last_eval_step = 0
        cb.num_timesteps = 15000
        cb.eval_callback = None
        with patch.object(CurriculumCallback, "_on_step_standalone", return_value=True) as mock_standalone:
            result = cb._on_step()
        assert cb._last_eval_step == 15000
        mock_standalone.assert_called_once()
        assert result is True

    def test_on_step_delegates_to_eval_callback_path(self):
        """_on_step calls _on_step_with_eval_callback when eval_callback is set."""
        cb = object.__new__(CurriculumCallback)
        cb.eval_freq = 10000
        cb._last_eval_step = 0
        cb.num_timesteps = 15000
        cb.eval_callback = MagicMock()
        with patch.object(CurriculumCallback, "_on_step_with_eval_callback", return_value=True) as mock_ecb:
            result = cb._on_step()
        mock_ecb.assert_called_once()
        assert result is True

    def test_log_locomotion_metrics_empty(self):
        """_log_locomotion_metrics returns early on empty list."""
        cb = object.__new__(CurriculumCallback)
        cb._log_locomotion_metrics([])  # should not raise

    def test_log_locomotion_metrics_with_data(self, caplog):
        """_log_locomotion_metrics aggregates the reports and logs the metrics and terminations."""
        cb = object.__new__(CurriculumCallback)
        cb.curriculum_manager = MagicMock()
        cb.curriculum_manager.current_stage = 1

        mock_agg = {
            "mean_mean_forward_velocity": 1.5,
            "mean_signed_forward_progress_m": -10.0,
            "mean_mean_pelvis_height": 0.3,
            "termination_counts": {"timeout": 3, "fall": 1},
        }

        reports = [{"some": "report"}]
        with (
            patch("environments.shared.curriculum.advancement.LocomotionMetrics") as MockMetrics,
            caplog.at_level(logging.INFO, logger="environments.shared.curriculum.advancement"),
        ):
            MockMetrics.aggregate_episodes.return_value = mock_agg
            cb._log_locomotion_metrics(reports)

        MockMetrics.aggregate_episodes.assert_called_once_with(reports)
        messages = [record.getMessage() for record in caplog.records]
        assert (
            "Stage 1 locomotion: forward_velocity_mps=1.500, signed_forward_progress_m=-10.000, root_height_m=0.300"
            in messages
        )
        assert "Stage 1 terminations (1 eps): fall=1, timeout=3" in messages

    def test_no_success_sample_is_collected(self):
        """No gate kind consumes task success since decision D-D59, so neither eval collects success flags."""
        import inspect

        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.evaluations_forward_velocities = [[1.0]]
        cb.curriculum_manager = MagicMock()
        cb.curriculum_manager.current_threshold = StageThreshold()
        cb.curriculum_manager.should_advance.return_value = False
        cb._read_latest_eval = MagicMock(return_value=([100.0], [1000.0], 1))
        cb._run_supplementary_eval = MagicMock(return_value=([1.0], []))
        cb._log_locomotion_metrics = MagicMock()

        assert cb._on_step_with_eval_callback() is True

        assert cb.curriculum_manager.should_advance.call_args.args == ([100.0], [1000.0], [1.0], None)
        assert not hasattr(CurriculumCallback, "_success_rates_for_stage")
        source = inspect.getsource(CurriculumCallback)
        assert not {"success_flags", "ep_success", "bite_success", "successes"} & set(re.findall(r"\w+", source))

    def test_forward_velocity_gate_prefers_main_eval_sample(self):
        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.evaluations_forward_velocities = [[1.0, 1.5], [2.0, 2.5]]

        result = cb._forward_velocities_for_eval(2, [9.0])

        assert result == [2.0, 2.5]

    def test_forward_velocity_gate_supports_plain_eval_callback(self):
        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock(spec=[])

        result = cb._forward_velocities_for_eval(1, [0.5, 0.75])

        assert result == [0.5, 0.75]

    def test_eval_callback_path_gates_on_main_eval_velocity_sample(self):
        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.evaluations_forward_velocities = [[1.0, 1.5, 2.0]]
        cb.curriculum_manager = MagicMock()
        cb.curriculum_manager.current_threshold = StageThreshold(min_avg_forward_vel=1.0)
        cb.curriculum_manager.should_advance.return_value = False
        cb._read_latest_eval = MagicMock(return_value=([100.0] * 3, [1000.0] * 3, 1))
        cb._run_supplementary_eval = MagicMock(return_value=([9.0], []))
        cb._log_locomotion_metrics = MagicMock()

        assert cb._on_step_with_eval_callback() is True

        cb.curriculum_manager.should_advance.assert_called_once_with(
            [100.0] * 3,
            [1000.0] * 3,
            [1.0, 1.5, 2.0],
            # No hold panel: this stage gates on reward_and_length/v1, so
            # the hold capture is not consulted at all.
            None,
        )


class TestEvalHorizon:
    """Cleanup CU-10a: the hold panel's horizon is the one the evaluation env runs.

    ``CurriculumManager`` re-reads the stage TOMLs, so a horizon taken from its
    ``current_config()`` never saw an overridden ``env.max_episode_steps``: the
    panel counted an episode as full against the TOML's horizon
    (``stance_gate.py``, ``lengths >= horizon``).  ``train_curriculum`` now
    passes the overridden stage config's horizon as ``eval_horizon``.
    """

    @staticmethod
    def _callback(eval_horizon=None, *, toml_horizon=1000, duties=None):
        """A hold-gated callback whose manager reads *toml_horizon* from the stage TOML."""
        cb = object.__new__(CurriculumCallback)
        cb.curriculum_manager = MagicMock()
        cb.curriculum_manager.current_config.return_value = {"env_kwargs": {"max_episode_steps": toml_horizon}}
        cb.curriculum_manager.current_threshold = StageThreshold(gate_kind=STANCE_GATE_KIND)
        cb.eval_callback = MagicMock()
        cb.eval_callback.evaluations_unsupported_duties = [duties or []]
        if eval_horizon is not None:
            cb.eval_horizon = eval_horizon
        return cb

    def test_an_override_below_the_toml_horizon_is_the_horizon(self):
        assert self._callback(32, toml_horizon=1000)._eval_horizon() == 32

    def test_an_override_above_the_toml_horizon_is_the_horizon(self):
        assert self._callback(2000, toml_horizon=1000)._eval_horizon() == 2000

    def test_unset_it_is_the_managers_toml_horizon(self):
        cb = self._callback(toml_horizon=1000)
        assert cb.eval_horizon is None
        assert cb._eval_horizon() == 1000
        cb.curriculum_manager.current_config.assert_called_once_with()

    def test_episodes_that_reach_an_overridden_short_horizon_are_full(self):
        """40 episodes of 32 steps under a 1,000-step TOML: every one is full and supplies its duty."""
        cb = self._callback(32, toml_horizon=1000, duties=[0.0] * 40)

        panel = cb._stance_panel_for_eval(1, [10.0] * 40, [32.0] * 40)

        assert panel is not None
        assert panel.full_horizon_fraction == 1.0
        assert panel.n_duty_episodes == 40
        assert panel.mean_unsupported_duty == 0.0

    def test_an_episode_short_of_an_overridden_long_horizon_is_not_full(self):
        """Above the TOML's 1,000 steps, an episode ending at 1,500 no longer counts as full."""
        cb = self._callback(2000, toml_horizon=1000, duties=[0.0, 0.0])

        panel = cb._stance_panel_for_eval(1, [10.0, 10.0], [1500.0, 2000.0])

        assert panel is not None
        assert panel.full_horizon_fraction == 0.5
        assert panel.n_duty_episodes == 1

    def test_the_constructor_takes_it_after_the_existing_parameters(self):
        pytest.importorskip("stable_baselines3")
        manager = MagicMock()
        manager.current_config.return_value = {"env_kwargs": {"max_episode_steps": 1000}}

        # A positional caller of the seven earlier parameters is unaffected.
        positional = CurriculumCallback(manager, MagicMock(), 50000, 30, None, 10, 0)
        assert positional.eval_horizon is None
        assert positional._eval_horizon() == 1000

        given = CurriculumCallback(curriculum_manager=manager, eval_env=MagicMock(), eval_horizon=32)
        assert given.eval_horizon == 32
        assert given._eval_horizon() == 32


class _OneStepVecEnv:
    """A one-env VecEnv stand-in whose every episode is one step ending with *info*."""

    def __init__(self, info):
        self.info = info

    def reset(self):
        return np.zeros((1, 1))

    def step(self, action):
        return np.zeros((1, 1)), np.array([1.0]), np.array([True]), [dict(self.info)]


class TestSpeciesSuccessKeys:
    """The supplementary and standalone evaluations' locomotion reports read the species' success keys.

    Both used to loop over (bite_success, strike_success, food_reached), so an Allosaurus course_complete read 0.0.
    No gate reads success since decision D-D59, so the keys reach the locomotion report only, never the gate.
    """

    CASES = [
        (ModelId("allosaurus_fragilis", "anatomical"), "course_complete"),
    ]

    @staticmethod
    def _callback(info, success_keys, *, episodes=3):
        cb = object.__new__(CurriculumCallback)
        cb.eval_env = _OneStepVecEnv(info)
        cb.model = MagicMock()
        cb.model.predict.return_value = (np.zeros((1, 1)), None)
        cb.supplementary_episodes = episodes
        cb.n_eval_episodes = episodes
        cb.curriculum_manager = MagicMock()
        cb.curriculum_manager.current_stage = 3
        cb.curriculum_manager.current_threshold = StageThreshold()
        cb.curriculum_manager.should_advance.return_value = False
        if success_keys is not None:
            cb.success_keys = success_keys
        return cb

    @staticmethod
    def _species_keys(model_id):
        from environments.shared.species_registry import get_species_config

        return get_species_config(model_id).success_keys

    @pytest.mark.parametrize(("model_id", "key"), CASES, ids=lambda case: str(case))
    def test_the_supplementary_evaluation_reports_the_species_success(self, model_id, key):
        cb = self._callback({"forward_vel": 0.0, key: 1.0}, self._species_keys(model_id))

        _, reports = cb._run_supplementary_eval()

        assert [report["success_rate"] for report in reports] == [1.0, 1.0, 1.0]

    @pytest.mark.parametrize(("model_id", "key"), CASES, ids=lambda case: str(case))
    def test_the_standalone_evaluation_passes_no_success_to_the_gate(self, model_id, key):
        cb = self._callback({"forward_vel": 0.0, key: 1.0}, self._species_keys(model_id))
        cb._log_locomotion_metrics = MagicMock()

        assert cb._on_step_standalone() is True

        rewards, lengths, _, stance_panel = cb.curriculum_manager.should_advance.call_args.args
        assert (rewards, lengths, stance_panel) == ([1.0] * 3, [1.0] * 3, None)
        (reports,) = cb._log_locomotion_metrics.call_args.args
        assert [report["success_rate"] for report in reports] == [1.0, 1.0, 1.0]

    def test_another_species_key_is_not_a_success(self):
        cb = self._callback({"forward_vel": 0.0, "bite_success": 1.0, "course_complete": 0.0}, ["course_complete"])

        _, reports = cb._run_supplementary_eval()

        assert [report["success_rate"] for report in reports] == [0.0, 0.0, 0.0]

    def test_without_species_keys_no_success_is_reported(self):
        cb = self._callback({"forward_vel": 0.0, "course_complete": 1.0, "bite_success": 1.0}, None)
        assert cb.success_keys is None

        _, reports = cb._run_supplementary_eval()

        assert reports and not any("success_rate" in report for report in reports)

    def test_the_constructor_takes_them_after_the_existing_parameters(self):
        pytest.importorskip("stable_baselines3")
        manager = MagicMock()

        positional = CurriculumCallback(manager, MagicMock(), 50000, 30, None, 10, 0, None)
        assert positional.success_keys is None

        given = CurriculumCallback(curriculum_manager=manager, eval_env=MagicMock(), success_keys=["course_complete"])
        assert given.success_keys == ["course_complete"]


class TestStageWarmupCallbackMocked:
    """Test StageWarmupCallback lifecycle without SB3 training."""

    def test_warmup_applies_reduced_clip_range(self):
        """Warmup should set clip_range to the configured small value (PPO)."""
        pytest.importorskip("stable_baselines3")
        cb = StageWarmupCallback(warmup_timesteps=100_000, warmup_clip_range=0.02, warmup_ent_coef=0.02)

        mock_model = MagicMock()
        mock_model.clip_range = lambda _: 0.2
        mock_model.ent_coef = 0.01
        # Ensure detected as PPO (no log_ent_coef)
        del mock_model.log_ent_coef
        cb.model = mock_model

        cb._on_training_start()

        # clip_range should be replaced with _ConstantSchedule(0.02)
        assert mock_model.clip_range(0.5) == pytest.approx(0.02)
        assert mock_model.ent_coef == 0.02
        # The marker keeps EntCoefDecayCallback from clobbering the boost on
        # its next per-step assignment.
        assert mock_model._ent_coef_warmup_active is True

    def test_warmup_restores_original_values(self):
        """After warmup_timesteps, original clip_range and ent_coef should be restored (PPO)."""
        pytest.importorskip("stable_baselines3")
        cb = StageWarmupCallback(warmup_timesteps=100, warmup_clip_range=0.02, warmup_ent_coef=0.02)

        original_clip = MagicMock()
        original_ent = 0.005
        mock_model = MagicMock()
        mock_model.clip_range = original_clip
        mock_model.ent_coef = original_ent
        # Ensure detected as PPO (no log_ent_coef)
        del mock_model.log_ent_coef
        cb.model = mock_model

        cb._on_training_start()

        # Simulate reaching warmup_timesteps
        cb.num_timesteps = 100
        assert cb._on_step() is True
        assert cb._warmup_done is True
        assert mock_model.clip_range == original_clip
        assert mock_model.ent_coef == original_ent
        # ent_coef is released back to EntCoefDecayCallback.
        assert mock_model._ent_coef_warmup_active is False

    def test_warmup_applies_reduced_lr_for_sac(self):
        """Warmup should reduce LR and seed log_ent_coef for SAC models.

        SAC's train() reads log_ent_coef (auto mode), not the ent_coef
        attribute, so the warm-up value must be written into the tensor.
        """
        import math

        pytest.importorskip("stable_baselines3")
        torch = pytest.importorskip("torch")

        cb = StageWarmupCallback(
            warmup_timesteps=100_000,
            warmup_ent_coef=0.02,
            warmup_lr_scale=0.1,
        )

        mock_model = MagicMock()
        mock_model.lr_schedule = lambda _: 3e-4
        mock_model.ent_coef = "auto"
        mock_model.log_ent_coef = torch.tensor(0.0)
        cb.model = mock_model

        cb._on_training_start()

        assert cb._is_sac is True
        # LR should be reduced by warmup_lr_scale
        assert mock_model.lr_schedule(1.0) == pytest.approx(3e-5)
        # The ent_coef attribute is left alone (SAC ignores it in auto mode);
        # the learned tensor is seeded at log(warmup_ent_coef) instead.
        assert mock_model.ent_coef == "auto"
        assert mock_model.log_ent_coef.item() == pytest.approx(math.log(0.02))

    def test_warmup_restores_sac_values(self):
        """After warmup, SAC LR schedule and auto-entropy should be restored."""
        pytest.importorskip("stable_baselines3")
        torch = pytest.importorskip("torch")

        cb = StageWarmupCallback(
            warmup_timesteps=100,
            warmup_ent_coef=0.02,
            warmup_lr_scale=0.1,
        )

        def original_lr_schedule(_):
            return 3e-4

        mock_model = MagicMock()
        mock_model.lr_schedule = original_lr_schedule
        mock_model.ent_coef = "auto"
        mock_model.log_ent_coef = torch.tensor(0.5)
        cb.model = mock_model

        cb._on_training_start()

        # Simulate auto-tuning progress during the warm-up window
        mock_model.log_ent_coef.data.fill_(-1.25)

        # Simulate reaching warmup_timesteps
        cb.num_timesteps = 100
        assert cb._on_step() is True
        assert cb._warmup_done is True
        assert mock_model.lr_schedule is original_lr_schedule
        assert mock_model.ent_coef == "auto"
        # Tuning progress made during warm-up is kept, not rolled back
        assert mock_model.log_ent_coef.item() == pytest.approx(-1.25)

    def test_on_step_noop_after_warmup(self):
        """_on_step returns True immediately once warmup is done."""
        cb = object.__new__(StageWarmupCallback)
        cb._warmup_done = True
        assert cb._on_step() is True

    def test_sac_fixed_ent_coef_with_none_log_ent_coef_does_not_crash(self):
        cb = object.__new__(StageWarmupCallback)
        cb.warmup_timesteps = 100
        cb.warmup_clip_range = 0.1
        cb.warmup_ent_coef = 0.05
        cb.warmup_lr_scale = 0.5
        cb._warmup_done = False
        cb._is_sac = False
        cb._original_lr_schedule = None

        mock_model = MagicMock()
        mock_model.lr_schedule = lambda progress: 3e-4
        mock_model.ent_coef = 0.2
        mock_model.log_ent_coef = None
        cb.model = mock_model

        cb._on_training_start()
        assert cb._is_sac is True
        assert mock_model.lr_schedule(1.0) == pytest.approx(1.5e-4)

    @pytest.mark.parametrize("bad_ent", [0.0, -0.1, float("nan")])
    def test_sac_auto_ent_coef_rejects_non_positive_or_non_finite_warmup_ent_coef(self, bad_ent):
        torch = pytest.importorskip("torch")
        cb = object.__new__(StageWarmupCallback)
        cb.warmup_timesteps = 100
        cb.warmup_clip_range = 0.1
        cb.warmup_ent_coef = bad_ent
        cb.warmup_lr_scale = 0.5
        cb._warmup_done = False
        cb._is_sac = False
        cb._original_lr_schedule = None

        mock_model = MagicMock()
        mock_model.lr_schedule = lambda progress: 3e-4
        mock_model.log_ent_coef = torch.tensor([-1.0])
        cb.model = mock_model

        with pytest.raises(ValueError, match="positive finite warmup_ent_coef"):
            cb._on_training_start()


class TestRewardRampCallbackMocked:
    """Test RewardRampCallback logic without SB3 training."""

    def test_sets_start_value_on_training_start(self):
        """_on_training_start should set the attribute to start_value."""
        cb = object.__new__(RewardRampCallback)
        cb.attr_name = "forward_vel_weight"
        cb.start_value = 0.1
        cb.end_value = 1.0
        cb.ramp_timesteps = 500_000
        cb._last_set_value = None

        mock_venv = MagicMock()
        mock_model = MagicMock()
        mock_model.get_env.return_value = mock_venv
        cb.model = mock_model

        cb._on_training_start()

        # Should have called env_method to set 0.1
        inner = mock_venv.venv
        inner.env_method.assert_called_once_with("set_reward_weight", "forward_vel_weight", 0.1)
        assert cb._last_set_value == 0.1

    def test_ramp_complete_sets_end_value(self):
        """After ramp_timesteps, the attribute should be set to end_value."""
        cb = object.__new__(RewardRampCallback)
        cb.attr_name = "forward_vel_weight"
        cb.start_value = 0.1
        cb.end_value = 1.0
        cb.ramp_timesteps = 1000
        cb._last_set_value = 0.5

        mock_venv = MagicMock()
        mock_model = MagicMock()
        mock_model.get_env.return_value = mock_venv
        cb.model = mock_model
        cb.num_timesteps = 1000

        result = cb._on_step()

        assert result is True
        inner = mock_venv.venv
        inner.env_method.assert_called_with("set_reward_weight", "forward_vel_weight", 1.0)
        assert cb._last_set_value == 1.0

    def test_ramp_midpoint_value(self):
        """At 50% through ramp, value should be midpoint between start and end."""
        cb = object.__new__(RewardRampCallback)
        cb.attr_name = "forward_vel_weight"
        cb.start_value = 0.0
        cb.end_value = 1.0
        cb.ramp_timesteps = 1000
        cb._last_set_value = None
        cb._last_update_bucket = -1

        mock_venv = MagicMock()
        mock_model = MagicMock()
        mock_model.get_env.return_value = mock_venv
        cb.model = mock_model
        cb.num_timesteps = 500

        cb._on_step()

        inner = mock_venv.venv
        call_args = inner.env_method.call_args
        set_value = call_args[0][2]
        assert set_value == pytest.approx(0.5, abs=0.01)

    def test_no_update_when_value_unchanged(self):
        """Quantised value that hasn't changed should not trigger env_method."""
        cb = object.__new__(RewardRampCallback)
        cb.attr_name = "forward_vel_weight"
        cb.start_value = 0.0
        cb.end_value = 1.0
        cb.ramp_timesteps = 1_000_000
        cb._last_set_value = 0.0  # Already set to quantised value
        cb._last_update_bucket = -1

        mock_venv = MagicMock()
        mock_model = MagicMock()
        mock_model.get_env.return_value = mock_venv
        cb.model = mock_model
        # With 1M ramp steps and timestep=1, progress=0.000001, quantised to 0.0
        cb.num_timesteps = 1

        cb._on_step()

        inner = mock_venv.venv
        inner.env_method.assert_not_called()


class TestReadLatestEval:
    """Test CurriculumCallback._read_latest_eval npz reading logic."""

    def test_returns_none_when_no_log_path(self):
        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock(spec=[])  # no log_path attr
        cb._last_seen_n_evals = 0
        rewards, lengths, n = cb._read_latest_eval()
        assert rewards is None
        assert lengths is None

    def test_returns_none_when_npz_missing(self, tmp_path):
        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.log_path = str(tmp_path / "evaluations")
        cb._last_seen_n_evals = 0
        rewards, lengths, n = cb._read_latest_eval()
        assert rewards is None

    def test_reads_latest_eval_from_npz(self, tmp_path):
        import numpy as np

        # Create a fake evaluations.npz
        eval_rewards = np.array([[10.0, 20.0], [30.0, 40.0]])
        eval_lengths = np.array([[100.0, 200.0], [300.0, 400.0]])
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=eval_rewards,
            ep_lengths=eval_lengths,
        )

        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.log_path = str(tmp_path / "evaluations")
        cb._last_seen_n_evals = 0

        rewards, lengths, n = cb._read_latest_eval()

        assert rewards == [30.0, 40.0]  # last row
        assert lengths == [300.0, 400.0]
        assert n == 2
        assert cb._last_seen_n_evals == 2

    def test_no_new_eval_returns_none(self, tmp_path):
        import numpy as np

        eval_rewards = np.array([[10.0, 20.0]])
        eval_lengths = np.array([[100.0, 200.0]])
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=eval_rewards,
            ep_lengths=eval_lengths,
        )

        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.log_path = str(tmp_path / "evaluations")
        cb._last_seen_n_evals = 1  # Already seen

        rewards, lengths, n = cb._read_latest_eval()
        assert rewards is None


class TestReadLatestEvalSuccesses:
    """_read_latest_eval reads no successes array (decision D-D59: no gate kind consumes one)."""

    def test_ignores_a_successes_array(self, tmp_path):
        import numpy as np

        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=np.array([[10.0, 20.0], [30.0, 40.0]]),
            ep_lengths=np.array([[100.0, 200.0], [300.0, 400.0]]),
            successes=np.array([[0.0, 1.0], [1.0, 1.0]]),
        )

        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        # SB3's EvalCallback stores log_path as the "<dir>/evaluations"
        # file prefix (np.savez appends ".npz").
        cb.eval_callback.log_path = str(tmp_path / "evaluations")
        cb._last_seen_n_evals = 0

        assert cb._read_latest_eval() == ([30.0, 40.0], [300.0, 400.0], 2)

    def test_reads_from_sb3_prefix_convention(self, tmp_path):
        """The npz path is derived from SB3's file-prefix log_path, not a dir."""
        import numpy as np

        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=np.array([[10.0, 20.0]]),
            ep_lengths=np.array([[100.0, 200.0]]),
        )

        cb = object.__new__(CurriculumCallback)
        cb.eval_callback = MagicMock()
        cb.eval_callback.log_path = str(tmp_path / "evaluations")
        cb._last_seen_n_evals = 0

        rewards, lengths, n = cb._read_latest_eval()
        assert rewards == [10.0, 20.0]
        assert lengths == [100.0, 200.0]
        assert n == 1
