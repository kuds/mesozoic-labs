"""Tests for environments.shared.curriculum.advancement."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from environments.shared.curriculum import (
    CurriculumCallback,
    RewardRampCallback,
    StageThreshold,
    StageWarmupCallback,
)
from environments.shared.curriculum.stance_gate import STANCE_GATE_KIND


@pytest.fixture
def panel():
    """A resumed evaluator with one historical row. It has no environment to roll again."""
    pytest.importorskip("stable_baselines3")
    manager = MagicMock(current_stage=1, current_threshold=StageThreshold())
    manager.should_advance.return_value = False
    evaluation = SimpleNamespace(
        log_path="evaluations",
        evaluations_results=[[99.0]],
        evaluations_length=[[1000]],
        evaluations_forward_velocities=[[]],
        evaluations_unsupported_duties=[[]],
        evaluations_termination_causes=[[]],
        horizon=32,
        locomotion_reports=[],
    )
    callback = CurriculumCallback(manager, evaluation, success_keys=["course_complete"])
    assert evaluation.locomotion_success_keys == ("course_complete",)
    assert callback._on_step() is True
    manager.should_advance.assert_not_called()
    evaluation.evaluations_results.append([10.0, 20.0])
    evaluation.evaluations_length.append([32, 32])
    evaluation.evaluations_forward_velocities.append([1.0, 2.0])
    evaluation.evaluations_unsupported_duties.append([0.1, 0.5])
    evaluation.evaluations_termination_causes.append(["truncated", "fallen"])
    evaluation.locomotion_reports = [
        {"mean_forward_velocity": 1.0, "termination_reason": "truncated", "course_eligible": True, "success_rate": 1},
        {"mean_forward_velocity": 2.0, "termination_reason": "fallen", "course_eligible": False},
    ]
    return callback


def test_curriculum_requires_the_evaluator_to_record_episodes():
    pytest.importorskip("stable_baselines3")
    with pytest.raises(ValueError, match="log_path"):
        CurriculumCallback(MagicMock(), SimpleNamespace(log_path=None))


@pytest.mark.parametrize(
    "kind", ["hold_quality_heading/v1", "command_tracking/v1", "recover_quality/v1", "hold_quality/v2"]
)
def test_post_training_panels_log_once_without_advancing(panel, kind, caplog):
    panel.curriculum_manager.current_threshold = StageThreshold(gate_kind=kind)
    with caplog.at_level(logging.INFO):
        assert panel._on_step() is True
        assert panel._on_step() is True
    assert caplog.text.count("forward_velocity_mps=1.500") == 1
    assert "Course completion 1/1 eligible starts" in caplog.text
    assert "Stage 1 terminations (2 eps): fallen=1, truncated=1" in caplog.text
    panel.curriculum_manager.should_advance.assert_not_called()
    assert not panel.ready_to_advance


def test_live_gate_receives_each_new_evaluation_once(panel):
    assert panel._on_step() is True
    assert panel._on_step() is True
    panel.curriculum_manager.should_advance.assert_called_once_with([10.0, 20.0], [32, 32], [1.0, 2.0], None)


@pytest.mark.parametrize("velocities", [[1.0], [1.0, float("nan")]])
def test_velocity_gate_never_uses_a_partial_sample(panel, velocities):
    panel.eval_callback.evaluations_forward_velocities[-1] = velocities
    assert panel._on_step() is True
    assert panel.curriculum_manager.should_advance.call_args.args[2] is None


def test_live_hold_uses_the_evaluated_horizon_and_excludes_a_last_step_fall(panel):
    manager = panel.curriculum_manager
    manager.current_threshold = StageThreshold(gate_kind=STANCE_GATE_KIND)
    manager.should_advance.return_value = True
    assert panel._on_step() is False and panel.ready_to_advance
    stance = manager.should_advance.call_args.args[3]
    assert stance.full_horizon_fraction == 0.5
    assert stance.n_duty_episodes == 1 and stance.mean_unsupported_duty == 0.1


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
