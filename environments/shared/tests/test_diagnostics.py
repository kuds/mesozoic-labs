"""Tests for DiagnosticsCallback."""

from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from environments.shared.diagnostics import DiagnosticsCallback


def _make_mock_model(has_vecnorm=False):
    """Create a mock SB3 model with logger and env."""
    model = MagicMock()
    model.logger = MagicMock()
    env = MagicMock(spec=[])  # no obs_rms/ret_rms by default
    if has_vecnorm:
        env = MagicMock()  # full mock, has all attrs
        env.obs_rms = MagicMock()
        env.obs_rms.var = np.array([1.0, 2.0])
        env.ret_rms = MagicMock()
        env.ret_rms.var = np.array([0.5])
    model.get_env.return_value = env
    # Ensure rollout_buffer is not present by default
    del model.rollout_buffer
    return model


@pytest.fixture
def callback(tmp_path):
    """Create a DiagnosticsCallback with a temp log directory."""
    cb = DiagnosticsCallback(log_dir=str(tmp_path), verbose=0)
    cb.num_timesteps = 100
    cb.locals = {"infos": []}
    model = _make_mock_model()
    cb.init_callback(model)
    return cb


class TestInit:
    def test_default_params(self):
        cb = DiagnosticsCallback()
        assert cb._log_dir is None

    def test_custom_params(self, tmp_path):
        cb = DiagnosticsCallback(
            log_dir=str(tmp_path),
            verbose=1,
            action_saturation_threshold=0.95,
            save_interval_seconds=30.0,
        )
        assert cb._log_dir == tmp_path
        assert cb.action_saturation_threshold == 0.95
        assert cb.save_interval_seconds == 30.0

    def test_legacy_plateau_params_are_rejected(self):
        # The 2026-07-24 deprecation shim is retired: the kwargs are gone,
        # not silently ignored.
        with pytest.raises(TypeError):
            DiagnosticsCallback(plateau_window=20, plateau_threshold=2.0)

    def test_initial_state(self, callback):
        assert callback._rollout_terminations == Counter()
        assert callback._history_timesteps == []


class TestOnStep:
    def test_collects_reward_keys(self, callback):
        callback.locals = {"infos": [{"reward_forward": 1.5, "reward_alive": 0.5}]}
        result = callback._on_step()
        assert result is True
        assert callback._step_infos["reward_forward"] == [1.5]
        assert callback._step_infos["reward_alive"] == [0.5]

    def test_collects_info_keys(self, callback):
        callback.locals = {"infos": [{"forward_vel": 2.0, "pelvis_height": 0.5, "prey_distance": 5.0}]}
        callback._on_step()
        assert callback._step_infos["forward_vel"] == [2.0]
        assert callback._step_infos["pelvis_height"] == [0.5]
        # The hunt's prey distance is not an INFO_KEY since decision D-D59 removed the hunt.
        assert "prey_distance" not in callback._step_infos

    def test_derives_tyrannosaurus_rex_contact_duties_and_load_share(self, callback):
        callback.locals = {
            "infos": [
                {
                    "leg_home_pose_error": 0.0,
                    "r_foot_contact": 75.0,
                    "l_foot_contact": 25.0,
                }
            ]
        }
        callback._on_step()

        assert callback._step_infos["bilateral_support_duty"] == [1.0]
        assert callback._step_infos["r_foot_load_share"] == [0.75]
        assert callback._step_infos["foot_load_imbalance"] == [0.5]

    def test_environment_stance_value_wins_over_derivative(self, callback):
        callback.locals = {
            "infos": [
                {
                    "leg_home_pose_error": 0.0,
                    "r_foot_contact": 75.0,
                    "l_foot_contact": 25.0,
                    "foot_load_imbalance": 0.125,
                }
            ]
        }
        callback._on_step()

        assert callback._step_infos["foot_load_imbalance"] == [0.125]

    def test_reports_all_four_contacts_in_tensorboard_and_archive(self, callback, tmp_path):
        callback.locals = {
            "infos": [
                {
                    "r_foot_contact": 75.0,
                    "l_foot_contact": 25.0,
                    "rr_foot_contact": 50.0,
                    "rl_foot_contact": 50.0,
                    "alternation_ratio": 0.8,
                }
            ]
        }
        callback._on_step()

        assert callback._step_infos["r_foot_contact"] == [75.0]
        assert callback._step_infos["rr_foot_contact"] == [50.0]
        assert callback._step_infos["r_foot_load_share"] == []
        callback._on_rollout_end()
        with np.load(tmp_path / "diagnostics.npz") as archive:
            assert "contact_asymmetry" not in archive
            for key, value in {
                "bilateral_support_duty": 1.0,
                "all_feet_support_duty": 1.0,
                "fr_foot_load_share": 0.375,
                "rr_foot_load_share": 0.25,
                "foot_load_imbalance": 0.25,
                "alternation_ratio": 0.8,
            }.items():
                callback.logger.record.assert_any_call(f"diagnostics/{key}", value)
                assert archive[key].tolist() == [value]

    def test_collects_termination_reasons(self, callback):
        callback.locals = {"infos": [{"termination_reason": "fallen"}, {"termination_reason": "fallen"}]}
        callback._on_step()
        assert callback._rollout_terminations["fallen"] == 2

    def test_ignores_missing_keys(self, callback):
        callback.locals = {"infos": [{"unknown_key": 99}]}
        callback._on_step()
        assert all(len(v) == 0 for v in callback._step_infos.values())

    def test_accumulates_across_steps(self, callback):
        callback.locals = {"infos": [{"reward_forward": 1.0}]}
        callback._on_step()
        callback.locals = {"infos": [{"reward_forward": 2.0}]}
        callback._on_step()
        assert callback._step_infos["reward_forward"] == [1.0, 2.0]

    def test_multiple_envs_per_step(self, callback):
        callback.locals = {
            "infos": [
                {"forward_vel": 1.0, "reward_forward": 0.5},
                {"forward_vel": 2.0, "reward_forward": 1.0},
                {"forward_vel": 3.0, "reward_forward": 1.5},
            ]
        }
        callback._on_step()
        assert callback._step_infos["forward_vel"] == [1.0, 2.0, 3.0]
        assert callback._step_infos["reward_forward"] == [0.5, 1.0, 1.5]

    def test_collects_stance_reward_components(self, callback):
        callback.locals = {
            "infos": [
                {
                    "reward_bilateral_support": 0.5,
                    "reward_foot_load_balance": -0.1,
                    "reward_leg_home_pose": 0.4,
                    "reward_head_clearance": 0.3,
                    "reward_neck_posture": 0.2,
                }
            ]
        }
        callback._on_step()

        assert callback._step_infos["reward_bilateral_support"] == [0.5]
        assert callback._step_infos["reward_foot_load_balance"] == [-0.1]
        assert callback._step_infos["reward_leg_home_pose"] == [0.4]
        assert callback._step_infos["reward_head_clearance"] == [0.3]
        assert callback._step_infos["reward_neck_posture"] == [0.2]

    def test_empty_infos(self, callback):
        callback.locals = {"infos": []}
        result = callback._on_step()
        assert result is True

    def test_no_infos_key(self, callback):
        callback.locals = {}
        result = callback._on_step()
        assert result is True


class TestOnRolloutEnd:
    def test_logs_reward_means_to_tensorboard(self, callback):
        callback._step_infos["reward_forward"] = [1.0, 2.0, 3.0]
        callback._on_rollout_end()
        callback.logger.record.assert_any_call("diagnostics/reward_forward", 2.0)

    def test_logs_info_means_to_tensorboard(self, callback):
        callback._step_infos["forward_vel"] = [1.0, 3.0]
        callback._on_rollout_end()
        callback.logger.record.assert_any_call("diagnostics/forward_vel", 2.0)

    def test_resets_step_infos_after_rollout(self, callback):
        callback._step_infos["reward_forward"] = [1.0, 2.0]
        callback._on_rollout_end()
        assert callback._step_infos["reward_forward"] == []

    def test_appends_to_history(self, callback):
        callback._step_infos["forward_vel"] = [1.0, 3.0]
        callback._on_rollout_end()
        assert callback._history_timesteps == [100]
        assert callback._history["forward_vel"] == [2.0]

    def test_appends_reward_to_history(self, callback):
        callback._step_infos["reward_forward"] = [1.0, 2.0]
        callback._step_infos["forward_vel"] = [1.0]  # needed to trigger history append
        callback._on_rollout_end()
        assert callback._history_rewards["reward_forward"] == [1.5]

    def test_nan_for_missing_info_keys(self, callback):
        # Only forward_vel has data, pelvis_height does not
        callback._step_infos["forward_vel"] = [1.0]
        callback._on_rollout_end()
        assert np.isnan(callback._history["pelvis_height"][-1])

    def test_logs_termination_fractions(self, callback):
        callback._rollout_terminations = Counter({"fallen": 3, "truncated": 7})
        callback._on_rollout_end()
        callback.logger.record.assert_any_call("terminations/fallen", 0.3)
        callback.logger.record.assert_any_call("terminations/truncated", 0.7)
        callback.logger.record.assert_any_call("terminations/total_count", 10)

    def test_clears_terminations_after_rollout(self, callback):
        callback._rollout_terminations = Counter({"fallen": 3})
        callback._on_rollout_end()
        assert len(callback._rollout_terminations) == 0

    def test_logs_obs_stats_from_rollout_buffer(self, tmp_path):
        cb = DiagnosticsCallback(log_dir=str(tmp_path), verbose=0)
        model = _make_mock_model()
        buffer = MagicMock()
        buffer.observations = np.array([[1.0, 2.0], [3.0, 4.0]])
        buffer.actions = np.array([[0.5], [-0.5]])
        model.rollout_buffer = buffer
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}
        cb._on_rollout_end()
        cb.logger.record.assert_any_call("diagnostics/obs_mean", 2.5)
        cb.logger.record.assert_any_call("diagnostics/obs_std", pytest.approx(np.std([[1, 2], [3, 4]])))
        cb.logger.record.assert_any_call("diagnostics/obs_max_abs", 4.0)
        # Action stats now come from the per-step accumulator (see
        # TestActionStats), not the rollout buffer — works for SAC too.

    def test_logs_vecnorm_stats(self, tmp_path):
        cb = DiagnosticsCallback(log_dir=str(tmp_path), verbose=0)
        model = _make_mock_model(has_vecnorm=True)
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}
        cb._on_rollout_end()
        cb.logger.record.assert_any_call("diagnostics/vecnorm_obs_var_mean", 1.5)
        cb.logger.record.assert_any_call("diagnostics/vecnorm_ret_var", 0.5)

    def test_constant_training_episode_returns_do_not_emit_plateau_warning(self, callback, caplog):
        callback.locals = {"infos": [{"episode": {"r": 50.0}}]}
        callback._on_step()

        with caplog.at_level("WARNING", logger="environments.shared.diagnostics"):
            callback._on_rollout_end()

        assert "PLATEAU" not in caplog.text


class TestSaveDiagnostics:
    def test_saves_npz_file(self, callback, tmp_path):
        callback._step_infos["forward_vel"] = [1.0, 2.0]
        callback._on_rollout_end()
        npz_path = tmp_path / "diagnostics.npz"
        assert npz_path.exists()
        data = np.load(str(npz_path))
        assert "timesteps" in data
        assert "forward_vel" in data
        assert data["timesteps"][0] == 100

    def test_saves_reward_history(self, callback, tmp_path):
        callback._step_infos["forward_vel"] = [1.0]
        callback._step_infos["reward_forward"] = [0.5, 1.5]
        callback._on_rollout_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert "reward_forward" in data
        assert data["reward_forward"][0] == pytest.approx(1.0)

    def test_saves_termination_history(self, callback, tmp_path):
        callback._rollout_terminations = Counter({"fallen": 2, "truncated": 8})
        callback._on_rollout_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert "term_timesteps" in data
        assert "term_fallen" in data
        assert data["term_fallen"][0] == pytest.approx(0.2)

    def test_no_save_without_log_dir(self):
        cb = DiagnosticsCallback(log_dir=None)
        model = _make_mock_model()
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}
        cb._step_infos["forward_vel"] = [1.0]
        cb._on_rollout_end()
        # No error, just no file

    def test_saves_heading_alignment_std(self, callback, tmp_path):
        callback._step_infos["heading_alignment"] = [1.0, -1.0, 0.5, -0.5]
        callback._step_infos["forward_vel"] = [1.0]  # needed to trigger history append
        callback._on_rollout_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert "heading_alignment_std" in data
        assert data["heading_alignment_std"][0] == pytest.approx(np.std([1.0, -1.0, 0.5, -0.5]))

    def test_heading_alignment_std_nan_when_no_data(self, callback, tmp_path):
        callback._step_infos["forward_vel"] = [1.0]  # trigger history but no heading data
        callback._on_rollout_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert "heading_alignment_std" in data
        assert np.isnan(data["heading_alignment_std"][0])

    def test_accumulates_over_multiple_rollouts(self, callback, tmp_path):
        # Disable the save throttle: this test checks accumulation, and the
        # two rollout-ends happen within one save interval.
        callback.save_interval_seconds = 0.0
        callback._step_infos["forward_vel"] = [1.0]
        callback._on_rollout_end()

        callback.num_timesteps = 200
        callback._step_infos["forward_vel"] = [2.0]
        callback._on_rollout_end()

        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert len(data["timesteps"]) == 2
        assert data["timesteps"][0] == 100
        assert data["timesteps"][1] == 200
        assert data["forward_vel"][0] == pytest.approx(1.0)
        assert data["forward_vel"][1] == pytest.approx(2.0)


class TestActionStats:
    """Action stats + saturation come from the actions actually taken each step
    (self.locals["actions"]), so they work for PPO and SAC alike."""

    def test_logs_action_stats_and_saturation(self, callback):
        # 4 components; 2 saturated at |a| >= 0.99 (1.0 and -0.995).
        callback.locals = {"infos": [], "actions": np.array([[1.0, 0.5], [-0.995, 0.0]])}
        callback._on_step()
        callback._on_rollout_end()
        callback.logger.record.assert_any_call("diagnostics/raw_action_saturation", pytest.approx(0.5))
        callback.logger.record.assert_any_call("diagnostics/action_abs_max", pytest.approx(1.0))
        callback.logger.record.assert_any_call(
            "diagnostics/action_mean", pytest.approx(float(np.mean([1.0, 0.5, -0.995, 0.0])))
        )

    def test_accumulates_actions_across_steps_then_clears(self, callback):
        callback.locals = {"infos": [], "actions": np.array([[0.1, 0.2]])}
        callback._on_step()
        callback.locals = {"infos": [], "actions": np.array([[0.3, 0.4]])}
        callback._on_step()
        assert len(callback._step_actions) == 2
        callback._on_rollout_end()
        assert callback._step_actions == []  # flushed after rollout

    def test_no_actions_no_record(self, callback):
        callback.locals = {"infos": []}  # no "actions" key
        callback._on_step()
        callback._on_rollout_end()
        recorded = {c.args[0] for c in callback.logger.record.call_args_list}
        assert "diagnostics/raw_action_saturation" not in recorded

    def test_custom_saturation_threshold(self):
        cb = DiagnosticsCallback(action_saturation_threshold=0.5)
        assert cb.action_saturation_threshold == 0.5


class TestGradNorm:
    def test_global_grad_norm_none_without_grads(self):
        from environments.shared.diagnostics import _global_grad_norm

        class _P:
            grad = None

        assert _global_grad_norm([]) is None
        assert _global_grad_norm([_P(), _P()]) is None

    def test_global_grad_norm_value(self):
        torch = pytest.importorskip("torch")
        from environments.shared.diagnostics import _global_grad_norm

        p1 = torch.nn.Parameter(torch.zeros(2))
        p1.grad = torch.tensor([3.0, 0.0])
        p2 = torch.nn.Parameter(torch.zeros(1))
        p2.grad = torch.tensor([4.0])
        assert _global_grad_norm([p1, p2]) == pytest.approx(5.0)  # sqrt(9 + 16)

    def test_logs_grad_norm_for_ppo(self, tmp_path):
        torch = pytest.importorskip("torch")
        cb = DiagnosticsCallback(log_dir=str(tmp_path), verbose=0)
        model = _make_mock_model()
        buffer = MagicMock()
        buffer.observations = np.array([[1.0]])
        buffer.actions = np.array([[0.5]])
        model.rollout_buffer = buffer  # PPO-like
        p1 = torch.nn.Parameter(torch.zeros(1))
        p1.grad = torch.tensor([3.0])
        p2 = torch.nn.Parameter(torch.zeros(1))
        p2.grad = torch.tensor([4.0])
        model.policy.parameters.return_value = [p1, p2]
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}
        cb._on_rollout_end()
        cb._on_training_end()
        cb.logger.record.assert_any_call("diagnostics/grad_norm", pytest.approx(5.0))
        with np.load(tmp_path / "diagnostics.npz") as data:
            assert data["algo_grad_norm"].tolist() == [5.0]

    def test_no_grad_norm_for_sac(self, callback):
        # Default fixture model has no rollout_buffer (SAC-like) → grad norm skipped.
        callback.locals = {"infos": []}
        callback._on_rollout_end()
        callback._on_training_end()
        recorded = {c.args[0] for c in callback.logger.record.call_args_list}
        assert "diagnostics/grad_norm" not in recorded


class TestAlgoMetrics:
    """SB3's algorithm-specific train/* metrics (PPO clip_fraction/
    explained_variance, SAC critic_loss/ent_coef) are captured into the
    durable diagnostics.npz, not just TensorBoard."""

    def test_collect_filters_train_keys(self, callback):
        callback.model.logger.name_to_value = {
            "train/clip_fraction": 0.1,
            "train/explained_variance": 0.8,
            "train/n_updates": 12,
            "train/some_flag": True,  # bool → skipped
            "rollout/ep_rew_mean": 5.0,  # not train/ → skipped
        }
        m = callback._collect_algo_metrics()
        assert m == {"clip_fraction": 0.1, "explained_variance": 0.8, "n_updates": 12.0}

    def test_collect_handles_non_dict_logger(self, callback):
        # The default MagicMock name_to_value is not a real dict → empty.
        assert callback._collect_algo_metrics() == {}

    def test_saves_algo_metrics_to_npz(self, tmp_path):
        cb = DiagnosticsCallback(log_dir=str(tmp_path), verbose=0)
        model = _make_mock_model()
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}
        cb._on_rollout_end()
        model.logger.name_to_value = {
            "train/clip_fraction": 0.1,
            "train/explained_variance": 0.8,
            "rollout/x": 1.0,
        }
        cb._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert "algo_timesteps" in data and data["algo_timesteps"][0] == 100
        assert data["algo_clip_fraction"][0] == pytest.approx(0.1)
        assert data["algo_explained_variance"][0] == pytest.approx(0.8)
        assert "algo_x" not in data  # non-train/ key excluded

    def test_algo_history_backfills_new_keys(self):
        cb = DiagnosticsCallback(log_dir=None, verbose=0)
        model = _make_mock_model()
        cb.init_callback(model)
        cb.num_timesteps = 100
        model.logger.name_to_value = {"train/clip_fraction": 0.1}
        cb._record_algo_metrics(100)
        cb.num_timesteps = 200
        model.logger.name_to_value = {"train/clip_fraction": 0.2, "train/approx_kl": 0.05}
        cb._record_algo_metrics(200)
        assert cb._history_algo["clip_fraction"] == [0.1, 0.2]
        assert np.isnan(cb._history_algo["approx_kl"][0])  # back-filled for prior rollout
        assert cb._history_algo["approx_kl"][1] == pytest.approx(0.05)
        assert all(len(v) == len(cb._history_algo_timesteps) for v in cb._history_algo.values())


class TestWithoutSB3:
    """Test that DiagnosticsCallback handles the without-SB3 code paths."""

    def test_sb3_available_flag_exists(self):
        """The _SB3_AVAILABLE flag should be defined in the module."""
        from environments.shared import diagnostics

        assert hasattr(diagnostics, "_SB3_AVAILABLE")

    def test_init_has_fallback_branch(self):
        """The __init__ should have a conditional for the non-SB3 path."""
        import inspect

        source = inspect.getsource(DiagnosticsCallback.__init__)
        assert "_SB3_AVAILABLE" in source

    def test_init_callback_fallback_defined_when_sb3_absent(self):
        """When SB3 is absent the class should define its own init_callback."""
        from environments.shared import diagnostics

        if not diagnostics._SB3_AVAILABLE:
            # Only testable when SB3 is truly absent
            cb = DiagnosticsCallback()
            assert hasattr(cb, "init_callback")
        else:
            # SB3 present — init_callback comes from BaseCallback
            cb = DiagnosticsCallback()
            assert hasattr(cb, "init_callback")


class TestSaveThrottle:
    """diagnostics.npz rewrites are throttled; _on_training_end always flushes."""

    def test_throttled_save_then_final_flush(self, tmp_path):
        from environments.shared.diagnostics import DiagnosticsCallback

        cb = DiagnosticsCallback(log_dir=str(tmp_path), save_interval_seconds=3600.0)
        model = _make_mock_model()
        model.rollout_buffer = MagicMock(observations=None)
        cb.init_callback(model)
        cb.num_timesteps = 100
        cb.locals = {"infos": []}

        cb._step_infos["forward_vel"] = [1.0]
        cb._on_rollout_end()  # first save always happens (last_save_time=0)
        cb.num_timesteps = 200
        cb._step_infos["forward_vel"] = [2.0]
        cb._on_rollout_end()  # throttled — no rewrite

        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert len(data["timesteps"]) == 1

        cb._on_training_end()  # final flush writes the full history
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert len(data["timesteps"]) == 2


class TestActionJerkIsNotDiscarded:
    """The environment emitted `action_jerk` every step and nothing kept it.

    `INFO_KEYS` carried `action_delta` but not its second difference, so the
    signal `reward_action_jerk` charges was computed and thrown away. Their
    ratio is a frequency — `jerk/delta = (2 sin(pi f dt))^2`, blind to any
    constant offset — and recovering the 22.6 Hz tremor in issue #489 had to
    invert it back out of per-episode reward totals instead of reading it.
    """

    def test_both_action_differences_are_tracked(self):
        from environments.shared.diagnostics import DiagnosticsCallback

        assert "action_delta" in DiagnosticsCallback.INFO_KEYS
        assert "action_jerk" in DiagnosticsCallback.INFO_KEYS

    def test_the_tyrannosaurus_rex_env_actually_emits_it(self):
        """A tracked key the environment never sets is a silently empty column."""
        from pathlib import Path

        source = (Path(__file__).resolve().parents[3] / "environments/tyrannosaurus_rex/base_env.py").read_text()
        assert 'info["action_jerk"]' in source


class TestTheActionJerkRewardKey:
    """``reward_action_jerk``: the env emits it on every hold stage; it is recorded like every reward term."""

    def test_it_is_recorded_from_the_infos_into_the_npz(self, callback, tmp_path):
        assert DiagnosticsCallback.REWARD_KEYS.index("reward_action_jerk") == (
            DiagnosticsCallback.REWARD_KEYS.index("reward_action_saturation") + 1
        )
        callback.locals = {"infos": [{"reward_action_jerk": -0.25, "forward_vel": 0.0}]}
        callback._on_step()
        callback.locals = {"infos": [{"reward_action_jerk": -0.75, "forward_vel": 0.0}]}
        callback._on_step()
        assert callback._step_infos["reward_action_jerk"] == [-0.25, -0.75]
        callback._on_rollout_end()
        assert ("diagnostics/reward_action_jerk", -0.5) in [call.args for call in callback.logger.record.call_args_list]
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert data["reward_action_jerk"].tolist() == [-0.5]

    def test_the_reward_decomposition_reads_its_weight(self):
        """Scoped to this key: five older REWARD_KEYS entries have no weight entry, which is not this change's."""
        from environments.shared.visualization import _REWARD_KEY_TO_CONFIG_WEIGHTS

        assert _REWARD_KEY_TO_CONFIG_WEIGHTS["reward_action_jerk"] == ("action_jerk_weight",)


#: The T. rex hold options the committed hold pays since the stance-landing decision of 2026-11-06: each reward key
#: and the weight that scales it.
_STANCE_OPTION_REWARD_KEYS = [
    ("reward_lateral_lean", "lateral_lean_weight"),
    ("reward_stance_stagger", "stance_stagger_weight"),
    ("reward_stance_cop_band", "stance_cop_band_weight"),
]


class TestTheStanceOptionRewardKeys:
    """The lean, stagger and CoP-band terms: the T. rex env emits each while its weight is above 0, the committed
    hold pays all three, and each is recorded like every reward term and read with its weight."""

    @pytest.mark.parametrize(("key", "weight"), _STANCE_OPTION_REWARD_KEYS)
    def test_it_is_recorded_from_the_infos_into_the_npz(self, callback, tmp_path, key, weight):
        assert key in DiagnosticsCallback.REWARD_KEYS
        callback.locals = {"infos": [{key: -0.25, "forward_vel": 0.0}]}
        callback._on_step()
        callback.locals = {"infos": [{key: -0.75, "forward_vel": 0.0}]}
        callback._on_step()
        callback._on_rollout_end()
        assert (f"diagnostics/{key}", -0.5) in [call.args for call in callback.logger.record.call_args_list]
        assert np.load(str(tmp_path / "diagnostics.npz"))[key].tolist() == [-0.5]

    @pytest.mark.parametrize(("key", "weight"), _STANCE_OPTION_REWARD_KEYS)
    def test_the_reward_decomposition_reads_its_weight(self, key, weight):
        from environments.shared.visualization import _REWARD_KEY_TO_CONFIG_WEIGHTS

        assert _REWARD_KEY_TO_CONFIG_WEIGHTS[key] == (weight,)

    @pytest.mark.parametrize(("key", "weight"), _STANCE_OPTION_REWARD_KEYS)
    def test_the_tyrannosaurus_rex_env_emits_it(self, key, weight):
        source = Path(__file__).resolve().parents[2] / "tyrannosaurus_rex" / "base_env.py"
        assert f'info["{key}"]' in source.read_text(encoding="utf-8")


class TestRolloutCounts:
    """The counts behind the termination fractions: episodes and falls per rollout, report-only."""

    @staticmethod
    def _rollout(callback, timesteps, episode_dones, terminations):
        """One rollout: a step per entry of *episode_dones* (each a ``dones`` array), then the rollout end."""
        callback.num_timesteps = timesteps
        for dones in episode_dones:
            callback.locals = {"infos": [{"forward_vel": 0.0}], "dones": np.asarray(dones)}
            callback._on_step()
        callback._rollout_terminations = Counter(terminations)
        callback._on_rollout_end()

    def _three_rollouts(self, callback):
        self._rollout(callback, 100, [[True, False], [True, True]], {"fallen": 2})
        self._rollout(callback, 200, [[False, False], [True, False]], {})
        self._rollout(callback, 300, [[True, True], [True, True]], {"fallen": 1, "skull_low": 2})

    def test_the_counts_are_recorded_and_aligned_with_their_clocks(self, callback, tmp_path):
        self._three_rollouts(callback)
        callback._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert data["timesteps"].tolist() == [100, 200, 300]
        assert data["rollout_episodes"].tolist() == [3, 1, 4]
        assert data["rollout_falls"].tolist() == [2, 0, 3]
        assert data["term_timesteps"].tolist() == [100, 300]
        # Aligned with term_timesteps and back-filled with 0 exactly as the fractions are.
        assert data["rollout_term_count_fallen"].tolist() == [2, 1]
        assert data["rollout_term_count_skull_low"].tolist() == [0, 2]
        assert data["term_skull_low"].tolist() == pytest.approx([0.0, 2 / 3])

    def test_the_falls_are_the_sum_of_the_per_reason_counts_and_never_exceed_the_episodes(self, callback, tmp_path):
        self._three_rollouts(callback)
        callback._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        counts = sum(data[key] for key in data.files if key.startswith("rollout_term_count_"))
        falls = dict(zip(data["timesteps"].tolist(), data["rollout_falls"].tolist()))
        assert [falls[step] for step in data["term_timesteps"].tolist()] == counts.tolist()
        assert all(falls[step] == 0 for step in set(falls) - set(data["term_timesteps"].tolist()))
        assert np.all(data["rollout_episodes"] >= data["rollout_falls"])

    def test_success_and_boundary_exit_keep_their_causes_but_are_not_falls(self, callback):
        causes = {"course_complete": 1, "terrain_boundary": 1, "fallen": 1}
        self._rollout(callback, 100, [[True, True, True]], causes)
        assert callback._history_rollout_falls == [1]
        assert callback._history_rollout_episodes == [3]
        callback.logger.record.assert_any_call("terminations/course_complete", pytest.approx(1 / 3))

    def test_tensorboard_gets_them_without_the_console(self, callback):
        self._rollout(callback, 100, [[True, True]], {"fallen": 1})
        records = {call.args[0]: call for call in callback.logger.record.call_args_list}
        for tag, value in (("terminations/rollout_episodes", 2), ("terminations/rollout_falls", 1)):
            assert records[tag].args[1] == value
            assert records[tag].kwargs == {"exclude": ("stdout", "log")}

    def test_switched_off_they_add_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(DiagnosticsCallback, "record_rollout_counts", False)
        cb = DiagnosticsCallback(log_dir=str(tmp_path))
        cb.init_callback(_make_mock_model())
        self._three_rollouts(cb)
        cb._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert not [key for key in data.files if key.startswith("rollout_")]
        assert not [call for call in cb.logger.record.call_args_list if "rollout_" in call.args[0]]

    def test_the_added_keys_collide_with_no_enumerated_prefix(self, callback, tmp_path, monkeypatch):
        """Every ``term_`` key is read as a fraction, and ``algo_`` is the trainer metrics' family."""
        self._three_rollouts(callback)
        callback._on_training_end()
        with_counts = set(np.load(str(tmp_path / "diagnostics.npz")).files)
        monkeypatch.setattr(DiagnosticsCallback, "record_rollout_counts", False)
        plain = DiagnosticsCallback(log_dir=str(tmp_path / "plain"))
        (tmp_path / "plain").mkdir()
        plain.init_callback(_make_mock_model())
        self._three_rollouts(plain)
        plain._on_training_end()
        added = with_counts - set(np.load(str(tmp_path / "plain" / "diagnostics.npz")).files)
        assert added == {
            "rollout_episodes",
            "rollout_falls",
            "rollout_term_count_fallen",
            "rollout_term_count_skull_low",
        }
        assert not [key for key in added if key.startswith(("term_", "algo_"))]

    def test_no_reader_takes_the_counts_for_fractions(self, tmp_path):
        """Fraction keys stay distinct from counts. Only the counted archive can supply event shares."""
        from environments.shared.scripts.compare_run_diagnostics import Run
        from environments.shared.visualization import termination_fraction_keys

        fractions = {
            "timesteps": np.arange(1, 11) * 100,
            "term_timesteps": np.arange(1, 11) * 100,
            "term_fallen": np.full(10, 0.25),
            "term_skull_low": np.full(10, 0.75),
        }
        counts = {
            "rollout_episodes": np.full(10, 8),
            "rollout_falls": np.full(10, 4),
            "rollout_term_count_fallen": np.full(10, 1),
            "rollout_term_count_skull_low": np.full(10, 3),
        }
        shares = []
        for name, arrays in (("plain", fractions), ("counted", {**fractions, **counts})):
            directory = tmp_path / name
            directory.mkdir()
            np.savez(directory / "diagnostics.npz", **arrays)
            with np.load(directory / "diagnostics.npz") as data:
                assert sorted(termination_fraction_keys(data.files)) == ["term_fallen", "term_skull_low"]
            shares.append(Run(name, directory).termination_shares())
        assert shares[0] == {}
        assert shares[1] == {"fallen": pytest.approx(0.25), "skull_low": pytest.approx(0.75)}


def test_mixed_rollout_prices_inactive_rewards_at_zero_and_keeps_sensor_means(callback, tmp_path):
    stand = {
        "forward_vel": 0.0,
        "pelvis_height": 0.55,
        "reward_total": 4.75,
        "reward_alive": 1.75,
        "reward_neck_home_pose": 0.25,
        "reward_tail_home_pose": 0.25,
        "reward_tracking": 2.5,
    }
    cruise = {"forward_vel": 0.2, "reward_total": 1.0, "reward_alive": 0.5, "reward_tracking": 0.5}
    fall = {**cruise, "reward_total": -149.0, "termination_reason": "nosedive", "is_success": False}
    for infos in ([stand, cruise], [cruise, fall]):
        callback.locals = {"infos": infos}
        callback._on_step()
    callback._on_rollout_end()
    assert "reward_termination" not in fall
    assert "reward_tail_home_pose" not in cruise
    logger = dict(call.args[:2] for call in callback.logger.record.call_args_list)
    assert logger["diagnostics/reward_neck_home_pose"] == 0.25 / 4
    assert logger["diagnostics/reward_termination"] == -150.0 / 4
    assert logger["diagnostics/pelvis_height"] == 0.55
    # No stops in a later rollout. All command rewards must still add up.
    callback.locals = {"infos": [cruise]}
    callback._on_step()
    callback._on_rollout_end()
    callback._on_training_end()
    with np.load(tmp_path / "diagnostics.npz") as data:
        assert data["reward_tail_home_pose"].tolist() == [0.25 / 4, 0.0]
        assert data["reward_termination"].tolist() == [-37.5, 0.0]
        assert np.isnan(data["pelvis_height"][1])
        assert np.isnan(data["reward_foot_flatness"]).all()
        terms = [data[k] for k in data if k.startswith("reward_") and k != "reward_total"]
        assert np.nansum(terms, axis=0) == pytest.approx(data["reward_total"])


def test_terminal_residual_excludes_unplotted_rewards_and_successes(callback):
    callback.locals = {
        "infos": [
            {"reward_total": -45, "reward_unplotted": 5, "termination_reason": "nosedive"},
            {"reward_total": 100, "termination_reason": "course_complete", "is_success": True},
        ]
    }
    callback._on_step()
    assert callback._step_infos["reward_termination"] == [-50, 0]


class TestPerActuatorTrainingSaturation:
    """diagnostics.npz's per-actuator saturated shares, for every model and both algorithms (report only)."""

    @staticmethod
    def _rollout(callback, timesteps, action_batches):
        callback.num_timesteps = timesteps
        for actions in action_batches:
            callback.locals = {"infos": [{"forward_vel": 0.0}], "actions": np.asarray(actions, dtype=float)}
            callback._on_step()
        callback._on_rollout_end()

    def test_the_shares_are_per_actuator_and_signed_and_aligned_with_timesteps(self, callback, tmp_path):
        # Two envs x three actuators per step (PPO's raw Gaussian samples can exceed the bound).
        self._rollout(callback, 100, [[[1.5, 0.0, -0.99], [0.2, 0.0, -2.0]], [[0.99, 0.5, 0.0], [-1.2, 0.98, 0.0]]])
        self._rollout(callback, 200, [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        callback._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert data["timesteps"].tolist() == [100, 200]
        assert data["action_saturated_high_share"].tolist() == [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]
        assert data["action_saturated_low_share"].tolist() == [[0.25, 0.0, 0.5], [0.0, 0.0, 0.0]]
        # The scalar keeps its pooled value: the per-actuator shares sum to it.
        pooled = (data["action_saturated_high_share"] + data["action_saturated_low_share"]).mean(axis=1)
        records = [
            c.args[1] for c in callback.logger.record.call_args_list if c.args[0].endswith("raw_action_saturation")
        ]
        assert records == pytest.approx(pooled.tolist())

    def test_a_sac_block_of_one_sample_is_a_row(self, callback, tmp_path):
        """Under SAC each train_freq block ends a "rollout": one row per block, even of a single sample."""
        for step in range(3):
            self._rollout(callback, 100 + step, [[[0.995, -0.2]]])
        callback._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert data["action_saturated_high_share"].shape == (3, 2)
        assert data["action_saturated_high_share"][:, 0].tolist() == [1.0, 1.0, 1.0]

    def test_the_npz_keys_avoid_the_enumerated_prefixes(self, callback, tmp_path):
        self._rollout(callback, 100, [[[1.0, 0.0]]])
        callback._on_training_end()
        added = {"action_saturated_high_share", "action_saturated_low_share"}
        assert added <= set(np.load(str(tmp_path / "diagnostics.npz")).files)
        assert not [key for key in added if key.startswith(("rollout_", "term_", "algo_"))]

    def test_a_resume_keeps_the_two_dimensional_rows(self, tmp_path):
        first = DiagnosticsCallback(log_dir=str(tmp_path))
        first.init_callback(_make_mock_model())
        self._rollout(first, 100, [[[1.0, 0.0]]])
        self._rollout(first, 200, [[[0.0, -1.0]]])
        self._rollout(first, 300, [[[1.0, -1.0]]])
        first._on_training_end()
        resumed = DiagnosticsCallback(log_dir=str(tmp_path))
        resumed.init_callback(_make_mock_model())
        assert resumed.seed_prior_diagnostics(tmp_path / "diagnostics.npz", max_timesteps=200) == 2
        self._rollout(resumed, 300, [[[0.0, 0.0]]])
        resumed._on_training_end()
        data = np.load(str(tmp_path / "diagnostics.npz"))
        assert data["timesteps"].tolist() == [100, 200, 300]
        assert data["action_saturated_high_share"].tolist() == [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        assert data["action_saturated_low_share"].tolist() == [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]

    def test_a_resume_from_a_file_without_them_reads_nan_rows(self, tmp_path):
        np.savez(tmp_path / "diagnostics.npz", timesteps=np.array([100]), action_abs_mean=np.array([0.1]))
        resumed = DiagnosticsCallback(log_dir=str(tmp_path))
        resumed.init_callback(_make_mock_model())
        resumed.seed_prior_diagnostics(tmp_path / "diagnostics.npz")
        self._rollout(resumed, 200, [[[1.0, 0.0]]])
        resumed._on_training_end()
        high = np.load(str(tmp_path / "diagnostics.npz"))["action_saturated_high_share"]
        assert np.isnan(high[0]).all() and high[1].tolist() == [1.0, 0.0]
