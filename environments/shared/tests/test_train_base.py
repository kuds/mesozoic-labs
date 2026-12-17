"""Tests for shared training infrastructure (train_base.py)."""

import copy
import dataclasses
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest

from environments.shared.curriculum.checkpoints import select_handoff_checkpoint
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import (
    MODEL_IDENTITY_ATTRIBUTE,
    PlantCompatibilityError,
    attach_plant_identity,
    current_plant_identity,
    validate_model_plant,
)
from environments.shared.species_config import SpeciesConfig
from environments.shared.tb_sync import _is_gcs_path, _make_local_tb_dir, _sync_tb_to_gcs
from environments.shared.train_base import (
    _build_core_callbacks,
    _create_or_load_model,
    _load_vecnorm_into_envs,
    _prepare_alg_kwargs,
    _save_final_and_sync_tb,
    _train_stage_body,
    cosine_schedule,
    linear_schedule,
)

from .ladder_helpers import LADDER_LEAF_LABEL, install_three_stage_ladder
from .reporting_helpers import make_plant_identity as _plant_identity

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")


@pytest.mark.parametrize("first", ["curriculum.manager", "reporting.formatting", "result_bundle.hashing"])
def test_readers_and_registry_do_not_load_training(first):
    """Check both the base matrix and the SB3 job, before other imports can mask side effects."""
    code = """
import importlib.util
import logging
import sys

logger = logging.getLogger("tensorboardX")
logger.setLevel(logging.INFO)
importlib.import_module("environments.shared." + sys.argv[1])
from environments.shared import curriculum, reporting, result_bundle
from environments.shared.reporting import runs_summary
from environments.shared.species_names import model_ids
from environments.shared.species_registry import get_species_config

for model in model_ids():
    assert get_species_config(model).model_id == model
for package in (curriculum, reporting, result_bundle):
    assert set(package.__all__) <= set(dir(package))
for module in ("stable_baselines3", "torch", "environments.shared.train_base", "environments.shared.curriculum.sb3_compat"):
    assert module not in sys.modules, module
assert logger.level == logging.INFO

from environments.shared.curriculum import CurriculumCallback, sb3_compat
from environments.shared.curriculum import advancement
from environments.shared.reporting import generate_stage_artifacts, stage_artifacts
from environments.shared import train_base

assert CurriculumCallback is advancement.CurriculumCallback
assert generate_stage_artifacts is stage_artifacts.generate_stage_artifacts
assert sb3_compat._SB3_AVAILABLE == (importlib.util.find_spec("stable_baselines3") is not None)
assert logger.level == logging.INFO
for package in (curriculum, reporting, result_bundle):
    for name in package.__all__:
        assert getattr(package, name) is vars(package)[name], name
"""
    result = subprocess.run(
        [sys.executable, "-c", code, first],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("curriculum", [False, True], ids=["stage", "curriculum"])
@pytest.mark.parametrize(
    ("options", "explicit"),
    [({}, None), ({"log_dir": "custom"}, "custom"), ({"log_dir": "custom", "output_dir": "chosen"}, "chosen")],
)
def test_installed_training_directory(tmp_path, monkeypatch, curriculum, options, explicit):
    """Exercise both launch paths up to their first artifact write with a read-only package root."""
    from environments.shared import config, paths, plant_contract, task_fingerprint, train_base

    model_id = VELOCIRAPTOR_MONGOLIENSIS
    species = SimpleNamespace(model_id=model_id, env_class=object)
    stages = config.load_all_stages(model_id)
    package_root = tmp_path / "site-packages"
    package_root.mkdir(mode=0o555)
    monkeypatch.setattr(paths, "REPOSITORY_ROOT", package_root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: SimpleNamespace(to_dict=dict))
    monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
    monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})

    class DirectoryReady(Exception):
        pass

    writer = MagicMock(side_effect=DirectoryReady)
    with pytest.raises(DirectoryReady):
        if curriculum:
            monkeypatch.setattr(plant_contract, "write_plant_identity", writer)
            train_base.train_curriculum(species, stages, **options)
        else:
            monkeypatch.setattr(config, "prepare_stage_config", writer)
            train_base.train(species, stages, 1, total_timesteps=1, **options)

    path = writer.call_args.args[0]
    directory = path.parent if curriculum else path
    assert directory.is_dir()
    assert not list(package_root.iterdir())
    if explicit:
        assert directory == Path(explicit)
        assert not (tmp_path / "logs").exists()
    else:
        assert directory.parent == model_id.path(tmp_path / "logs")
        assert directory.name.startswith("curriculum_" if curriculum else "01_hold_")


# ── linear_schedule ──────────────────────────────────────────────────────


@pytest.mark.parametrize("factory", [linear_schedule, cosine_schedule])
def test_final_rollout_past_requested_timesteps_keeps_the_schedule_endpoint(factory):
    schedule = factory(3e-4, 1e-5)
    for requested in (1, 50_000):
        rollout = 4 * 1024
        trained = ((requested + rollout - 1) // rollout) * rollout
        assert schedule(1.0 - trained / requested) == pytest.approx(1e-5)


class TestLinearSchedule:
    def test_returns_initial_at_start(self):
        sched = linear_schedule(1e-3, 1e-4)
        assert sched(1.0) == pytest.approx(1e-3)

    def test_returns_final_at_end(self):
        sched = linear_schedule(1e-3, 1e-4)
        assert sched(0.0) == pytest.approx(1e-4)

    def test_midpoint(self):
        sched = linear_schedule(1e-3, 1e-4)
        mid = sched(0.5)
        expected = 1e-4 + 0.5 * (1e-3 - 1e-4)
        assert mid == pytest.approx(expected)

    def test_constant_when_initial_equals_final(self):
        sched = linear_schedule(5e-4, 5e-4)
        assert sched(0.0) == pytest.approx(5e-4)
        assert sched(0.5) == pytest.approx(5e-4)
        assert sched(1.0) == pytest.approx(5e-4)


# ── SpeciesConfig ────────────────────────────────────────────────────────


class TestSpeciesConfig:
    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(SpeciesConfig)

    def test_required_fields(self):
        fields = {f.name for f in dataclasses.fields(SpeciesConfig)}
        expected = {
            "model_id",
            "env_class",
            "stage_descriptions",
            "height_label",
            "success_keys",
        }
        assert expected == fields

    def test_from_velociraptor_mongoliensis(self):
        from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

        cfg = SpeciesConfig(
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            env_class=VelociraptorMongoliensisAnatomicalEnv,
            stage_descriptions="1=hold, 2=locomote",
            height_label="Pelvis height",
            success_keys=[],
        )
        assert cfg.model_id == VELOCIRAPTOR_MONGOLIENSIS
        assert cfg.env_class is VelociraptorMongoliensisAnatomicalEnv

    def test_from_tyrannosaurus_rex(self):
        from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

        cfg = SpeciesConfig(
            model_id=TYRANNOSAURUS_REX,
            env_class=TyrannosaurusRexAnatomicalEnv,
            stage_descriptions="1=hold, 2=locomote",
            height_label="Pelvis height",
            success_keys=[],
        )
        assert cfg.model_id == TYRANNOSAURUS_REX

    def test_from_brachiosaurus_altithorax(self):
        from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv

        cfg = SpeciesConfig(
            model_id=BRACHIOSAURUS_ALTITHORAX,
            env_class=BrachiosaurusAltithoraxAnatomicalEnv,
            stage_descriptions="1=hold, 2=locomote",
            height_label="Torso height",
            success_keys=[],
        )
        assert cfg.model_id == BRACHIOSAURUS_ALTITHORAX


class TestBuildCoreCallbacks:
    # No stage collects task success in training: min_success_rate and task_success/v1, the gates that read
    # it, left with the hunt nodes (decision D-D59).
    @pytest.mark.parametrize("stage", [1, 3])
    def test_wires_stage_aware_eval_and_plateau_callbacks(self, tmp_path, stage):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv

        from environments.shared.eval_diagnostics import (
            StageAwareEvalCallback,
            StageGatePlateauCallback,
        )

        from .tiny_env_helpers import tiny_env_class

        eval_env = DummyVecEnv([tiny_env_class(info={"forward_vel": 0.0})])
        stage_config = {
            "curriculum_kwargs": {
                "min_avg_reward": 100.0,
                "diagnostics_plateau_window": 7,
                "diagnostics_plateau_min_relative_variation": 0.02,
            }
        }

        callbacks, eval_callback, _ = _build_core_callbacks(
            {"CheckpointCallback": CheckpointCallback},
            eval_env,
            tmp_path / "models",
            tmp_path / "logs",
            stage,
            1,
            100,
            100,
            0,
            stage_config,
        )

        assert isinstance(eval_callback, StageAwareEvalCallback)
        assert not hasattr(eval_callback, "success_applicable")
        plateau_callback = next(callback for callback in callbacks if isinstance(callback, StageGatePlateauCallback))
        assert plateau_callback.plateau_window == 7
        assert plateau_callback.min_relative_variation == 0.02
        eval_env.close()

    @pytest.mark.parametrize(("eval_freq", "n_envs", "expected"), [(2, 4, 1), (3, 4, 1), (4, 4, 1), (100, 4, 25)])
    def test_the_eval_callback_cadence_is_at_least_one_call(self, tmp_path, monkeypatch, eval_freq, n_envs, expected):
        """``eval_freq // n_envs`` floored to 0 below n_envs, and EvalCallback never evaluates at 0."""
        pytest.importorskip("stable_baselines3")
        import tempfile

        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv

        from .tiny_env_helpers import tiny_env_class

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
        eval_env = DummyVecEnv([tiny_env_class(info={"forward_vel": 0.0})])
        try:
            _, eval_callback, _ = _build_core_callbacks(
                {"CheckpointCallback": CheckpointCallback},
                eval_env,
                tmp_path / "models",
                tmp_path / "logs",
                1,
                n_envs,
                eval_freq,
                100,
                0,
                {"curriculum_kwargs": {"min_avg_reward": 100.0}},
            )
        finally:
            eval_env.close()
        assert eval_callback.eval_freq == expected

    def test_collapse_early_stop_params_are_configurable(self, tmp_path):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv

        from environments.shared.curriculum import EvalCollapseEarlyStopCallback

        from .tiny_env_helpers import tiny_env_class

        def _build_collapse_cb(curriculum_kwargs):
            eval_env = DummyVecEnv([tiny_env_class(info={"forward_vel": 0.0})])
            callbacks, _, _ = _build_core_callbacks(
                {"CheckpointCallback": CheckpointCallback},
                eval_env,
                tmp_path / "models",
                tmp_path / "logs",
                2,
                1,
                100,
                100,
                0,
                {"curriculum_kwargs": curriculum_kwargs},
            )
            eval_env.close()
            return next(cb for cb in callbacks if isinstance(cb, EvalCollapseEarlyStopCallback))

        # Explicit [curriculum] overrides are honoured.
        cb = _build_collapse_cb(
            {
                "min_avg_reward": 100.0,
                "collapse_min_evals": 20,
                "collapse_patience": 10,
                "collapse_drop_fraction": 0.5,
                "collapse_peak_floor": 42.0,
                "collapse_smoothing_window": 3,
            }
        )
        assert cb.min_evals == 20
        assert cb.patience == 10
        assert cb.drop_fraction == 0.5
        assert cb.peak_floor == 42.0
        assert cb.smoothing_window == 3

        # Defaults are lenient (looser than the old hardcoded 8 / 5 / 0.3) and
        # the smoothing window defaults to 5 evals.  The arming floor no longer
        # falls back to the stage's reward gate: an unconfigured backstop must
        # not abort a run, and coupling it to min_avg_reward meant removing the
        # reward gate silently armed collapse detection on any positive peak.
        # See docs/STAGE1_SPLIT_PLAN.md section 7.4.
        cb_default = _build_collapse_cb({"min_avg_reward": 100.0})
        assert cb_default.min_evals == 12
        assert cb_default.patience == 8
        assert cb_default.drop_fraction == 0.4
        assert cb_default.peak_floor == float("inf")
        assert cb_default.smoothing_window == 5


# ── cosine_schedule ─────────────────────────────────────────────────────


class TestSelectHandoffCheckpoint:
    """The quality eval and next-stage loading must agree on the checkpoint."""

    def test_returns_none_when_nothing_saved(self, tmp_path):
        assert select_handoff_checkpoint(tmp_path) is None

    def test_ignores_candidates_without_matched_vecnorm(self, tmp_path):
        (tmp_path / "best_model.zip").touch()
        assert select_handoff_checkpoint(tmp_path) is None

    def test_selects_best_model_when_complete(self, tmp_path):
        (tmp_path / "best_model.zip").touch()
        (tmp_path / "best_model_vecnorm.pkl").touch()
        name, model_path, vecnorm_path = select_handoff_checkpoint(tmp_path)
        assert name == "best_model"
        assert model_path == str(tmp_path / "best_model")
        assert vecnorm_path == str(tmp_path / "best_model_vecnorm.pkl")

    def test_prefers_robust_best_model(self, tmp_path):
        for stem in ("best_model", "robust_best_model"):
            (tmp_path / f"{stem}.zip").touch()
            (tmp_path / f"{stem}_vecnorm.pkl").touch()
        name, model_path, vecnorm_path = select_handoff_checkpoint(tmp_path)
        assert name == "robust_best_model"
        assert model_path == str(tmp_path / "robust_best_model")
        assert vecnorm_path == str(tmp_path / "robust_best_model_vecnorm.pkl")


class TestCosineSchedule:
    def test_returns_initial_at_start(self):
        sched = cosine_schedule(1e-3, 1e-4)
        assert sched(1.0) == pytest.approx(1e-3)

    def test_returns_final_at_end(self):
        sched = cosine_schedule(1e-3, 1e-4)
        assert sched(0.0) == pytest.approx(1e-4)

    def test_midpoint_matches_cosine_formula(self):
        sched = cosine_schedule(1e-3, 1e-4)
        mid = sched(0.5)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * 0.5))
        expected = 1e-4 + cosine_decay * (1e-3 - 1e-4)
        assert mid == pytest.approx(expected)

    def test_constant_when_initial_equals_final(self):
        sched = cosine_schedule(5e-4, 5e-4)
        for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assert sched(p) == pytest.approx(5e-4)

    def test_monotonically_decreasing(self):
        sched = cosine_schedule(1e-3, 1e-4)
        values = [sched(p) for p in [1.0, 0.75, 0.5, 0.25, 0.0]]
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1]

    def test_always_between_bounds(self):
        sched = cosine_schedule(1e-3, 1e-4)
        for p in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            val = sched(p)
            assert 1e-4 <= val <= 1e-3


# ── GCS path utilities ─────────────────────────────────────────────────


class TestIsGcsPath:
    def test_gcs_path_detected(self):
        assert _is_gcs_path("/gcs/my-bucket/runs/run1") is True

    def test_local_path_not_gcs(self):
        assert _is_gcs_path("/home/user/runs/run1") is False

    def test_relative_path_not_gcs(self):
        assert _is_gcs_path("runs/run1") is False

    def test_path_object(self):
        assert _is_gcs_path(Path("/gcs/bucket/tb")) is True
        assert _is_gcs_path(Path("/tmp/tb")) is False


class TestMakeLocalTbDir:
    def test_creates_directory(self, tmp_path):
        local_dir = _make_local_tb_dir("/gcs/bucket/tb_logs")
        assert local_dir.exists()
        assert local_dir.is_dir()

    def test_stable_across_calls(self):
        d1 = _make_local_tb_dir("/gcs/bucket/tb_logs")
        d2 = _make_local_tb_dir("/gcs/bucket/tb_logs")
        assert d1 == d2

    def test_different_paths_get_different_dirs(self):
        d1 = _make_local_tb_dir("/gcs/bucket-a/tb")
        d2 = _make_local_tb_dir("/gcs/bucket-b/tb")
        assert d1 != d2


class TestSyncTbToGcs:
    def test_copies_files(self, tmp_path):
        src = tmp_path / "local_tb"
        src.mkdir()
        (src / "events.out.tfevents.1234").write_text("data")
        (src / "subdir").mkdir()
        (src / "subdir" / "nested.txt").write_text("nested")

        dest = tmp_path / "gcs_tb"
        _sync_tb_to_gcs(src, str(dest))

        assert (dest / "events.out.tfevents.1234").read_text() == "data"
        assert (dest / "subdir" / "nested.txt").read_text() == "nested"
        # Source should be cleaned up
        assert not src.exists()

    def test_noop_when_source_missing(self, tmp_path):
        dest = tmp_path / "gcs_tb"
        # Should not raise
        _sync_tb_to_gcs(tmp_path / "nonexistent", str(dest))
        assert not dest.exists()


# ── _prepare_alg_kwargs ──────────────────────────────────────────────────


class TestPrepareAlgKwargs:
    """Tests for the shared algorithm kwargs setup helper."""

    def _make_config(self, **ppo_overrides):
        ppo = {
            "learning_rate": 3e-4,
            "batch_size": 64,
            "clip_range": 0.2,
        }
        ppo.update(ppo_overrides)
        return {
            "ppo_kwargs": ppo,
            "sac_kwargs": {"learning_rate": 1e-3, "batch_size": 256},
        }

    def test_ppo_basic(self, tmp_path):
        config = self._make_config()
        kwargs, local_tb, gcs_tb = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, True)
        assert kwargs["learning_rate"] == 3e-4
        assert kwargs["batch_size"] == 64
        assert kwargs["verbose"] == 1
        assert local_tb is None  # not GCS
        assert gcs_tb == tmp_path / "tensorboard"

    def test_sac_selects_sac_kwargs(self, tmp_path):
        config = self._make_config()
        kwargs, _, _ = _prepare_alg_kwargs(config, "sac", 0, tmp_path, True)
        assert kwargs["learning_rate"] == 1e-3
        assert kwargs["batch_size"] == 256

    def test_linear_lr_schedule(self, tmp_path):
        config = self._make_config(learning_rate_end=1e-5)
        kwargs, _, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        # learning_rate should be a callable schedule
        assert callable(kwargs["learning_rate"])
        assert kwargs["learning_rate"](1.0) == pytest.approx(3e-4)
        assert kwargs["learning_rate"](0.0) == pytest.approx(1e-5)
        # learning_rate_end should be consumed (popped)
        assert "learning_rate_end" not in kwargs

    def test_cosine_lr_schedule(self, tmp_path):
        config = self._make_config(learning_rate_end=1e-5, lr_schedule="cosine")
        kwargs, _, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        assert callable(kwargs["learning_rate"])
        assert kwargs["learning_rate"](1.0) == pytest.approx(3e-4)
        assert kwargs["learning_rate"](0.0) == pytest.approx(1e-5)

    def test_clip_range_annealing(self, tmp_path):
        config = self._make_config(clip_range_end=0.05)
        kwargs, _, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        assert callable(kwargs["clip_range"])
        assert kwargs["clip_range"](1.0) == pytest.approx(0.2)
        assert kwargs["clip_range"](0.0) == pytest.approx(0.05)

    @pytest.mark.parametrize("missing,other", [("learning_rate", "clip_range"), ("clip_range", "learning_rate")])
    def test_a_missing_start_is_rejected_for_training_but_skipped_in_an_archive(self, tmp_path, missing, other):
        from environments.shared.curriculum.schedules import schedule_members_from_hyperparameters

        config = self._make_config(learning_rate_end=0.0, clip_range_end=0.0)
        block = config["ppo_kwargs"]
        del block[missing]
        with pytest.raises(ValueError, match=rf"{missing}_end requires a starting {missing}"):
            _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        restored = schedule_members_from_hyperparameters("ppo", block)
        assert missing not in restored
        assert restored[other](1) == pytest.approx(block[other])
        assert restored[other](0) == 0.0

    def test_cosine_learning_rate_keeps_linear_clipping_in_training_and_reconstruction(self, tmp_path):
        from environments.shared.curriculum.schedules import schedule_members_from_hyperparameters

        config = self._make_config(
            learning_rate_end=1e-5, lr_schedule="cosine", clip_range_end=0.05, clip_range_vf=0.3, ent_coef_end=0.001
        )
        prepared, _, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        assert set(prepared) == {"learning_rate", "clip_range", "clip_range_vf", "verbose", "batch_size"}
        restored = schedule_members_from_hyperparameters("ppo", config["ppo_kwargs"])
        for kwargs in (prepared, restored):
            assert kwargs["learning_rate"](0.25) == pytest.approx(cosine_schedule(3e-4, 1e-5)(0.25))
            assert kwargs["clip_range"](0.25) == pytest.approx(linear_schedule(0.2, 0.05)(0.25))
            assert kwargs["clip_range_vf"] == 0.3

    def test_existing_schedule_without_an_end_is_passed_through(self, tmp_path):
        schedule = linear_schedule(3e-4, 1e-5)
        config = self._make_config(learning_rate=schedule)
        prepared, _, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        assert prepared["learning_rate"] is schedule

    def test_tb_disabled(self, tmp_path):
        config = self._make_config()
        kwargs, local_tb, _ = _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        assert "tensorboard_log" not in kwargs
        assert local_tb is None

    def test_tb_gcs_buffering(self):
        config = self._make_config()
        gcs_path = Path("/gcs/bucket/run1")
        kwargs, local_tb, gcs_tb = _prepare_alg_kwargs(config, "ppo", 1, gcs_path, True)
        assert local_tb is not None
        assert local_tb.exists()
        assert kwargs["tensorboard_log"] == str(local_tb)

    def test_does_not_mutate_original_config(self, tmp_path):
        config = self._make_config(learning_rate_end=1e-5, clip_range_end=0.05)
        original_ppo = config["ppo_kwargs"].copy()
        _prepare_alg_kwargs(config, "ppo", 1, tmp_path, False)
        # Original config should be unchanged
        assert config["ppo_kwargs"] == original_ppo


# ── _load_vecnorm_into_envs ──────────────────────────────────────────────


class TestLoadVecnormIntoEnvs:
    def test_no_load_path_disables_eval_training(self):
        train_env = MagicMock()
        eval_env = MagicMock()
        _load_vecnorm_into_envs(
            None,
            train_env,
            eval_env,
            plant_identity=_plant_identity(),
            task_load_mode="resume_same_stage",
            command_mode="none",
        )
        assert eval_env.training is False
        assert eval_env.norm_reward is False

    @patch("environments.shared.train_base.logger")
    def test_with_load_path_calls_load_vecnorm(self, mock_logger):
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=True) as mock_load:
            _load_vecnorm_into_envs(
                "/path/to/model.zip",
                train_env,
                eval_env,
                plant_identity=_plant_identity(),
                task_load_mode="initialize_next_stage",
                command_mode="none",
            )
        mock_load.assert_called_once_with(
            "/path/to/model_vecnorm.pkl",
            train_env,
            eval_env,
            command_mode="none",
            current_plant=_plant_identity(),
            carry_ret_rms=False,
        )

    @patch("environments.shared.train_base.logger")
    def test_strips_zip_extension(self, mock_logger):
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=True) as mock_load:
            _load_vecnorm_into_envs(
                "/path/model.zip",
                train_env,
                eval_env,
                plant_identity=_plant_identity(),
                task_load_mode="initialize_next_stage",
                command_mode="none",
            )
        mock_load.assert_called_once_with(
            "/path/model_vecnorm.pkl",
            train_env,
            eval_env,
            command_mode="none",
            current_plant=_plant_identity(),
            carry_ret_rms=False,
        )

    @patch("environments.shared.train_base.logger")
    def test_same_stage_resume_carries_ret_rms(self, mock_logger):
        # The reward distribution is unchanged on a same-stage resume, so the
        # loaded ret_rms is the correct one (review TC6).
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=True) as mock_load:
            _load_vecnorm_into_envs(
                "/path/model.zip",
                train_env,
                eval_env,
                plant_identity=_plant_identity(),
                task_load_mode="resume_same_stage",
                command_mode="none",
            )
        mock_load.assert_called_once_with(
            "/path/model_vecnorm.pkl",
            train_env,
            eval_env,
            command_mode="none",
            current_plant=_plant_identity(),
            carry_ret_rms=True,
        )

    def test_missing_sidecar_fails_closed(self):
        # Training a loaded policy under fresh normalization statistics
        # collapses it within the first updates — refuse, don't warn (TC5).
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=False):
            with pytest.raises(FileNotFoundError, match="allow-fresh-vecnorm"):
                _load_vecnorm_into_envs(
                    "/path/model",
                    train_env,
                    eval_env,
                    plant_identity=_plant_identity(),
                    task_load_mode="resume_same_stage",
                    command_mode="none",
                )

    @patch("environments.shared.train_base.logger")
    def test_missing_sidecar_escape_hatch_warns_and_resets_eval_env(self, mock_logger):
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=False):
            _load_vecnorm_into_envs(
                "/path/model",
                train_env,
                eval_env,
                plant_identity=_plant_identity(),
                task_load_mode="resume_same_stage",
                allow_fresh_vecnorm=True,
                command_mode="none",
            )
        assert eval_env.training is False
        assert eval_env.norm_reward is False
        mock_logger.warning.assert_called_once()
        # The old message claimed only the EVAL env was affected; the train
        # env trains under fresh statistics too, and the warning must say so.
        assert "train" in mock_logger.warning.call_args.args[0].lower()

    def test_forwards_plant_contract(self):
        train_env = MagicMock()
        eval_env = MagicMock()
        identity = _plant_identity()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=True) as mock_load:
            _load_vecnorm_into_envs(
                "/path/model.zip",
                train_env,
                eval_env,
                plant_identity=identity,
                task_load_mode="initialize_next_stage",
                command_mode="none",
            )

        mock_load.assert_called_once_with(
            "/path/model_vecnorm.pkl",
            train_env,
            eval_env,
            command_mode="none",
            current_plant=identity,
            carry_ret_rms=False,
        )

    def test_an_explicit_sidecar_is_loaded_instead_of_the_derived_one(self):
        """The notebook's manual cell names its sidecar free-form (``MANUAL_VECNORM_PATH``)."""
        train_env = MagicMock()
        eval_env = MagicMock()
        with patch("environments.shared.curriculum.load_vecnorm_stats", return_value=True) as mock_load:
            _load_vecnorm_into_envs(
                "/path/model.zip",
                train_env,
                eval_env,
                plant_identity=_plant_identity(),
                task_load_mode="initialize_next_stage",
                vecnorm_path="/elsewhere/stats.pkl",
                command_mode="none",
            )
        mock_load.assert_called_once_with(
            "/elsewhere/stats.pkl",
            train_env,
            eval_env,
            command_mode="none",
            current_plant=_plant_identity(),
            carry_ret_rms=False,
        )


# ── _create_or_load_model ────────────────────────────────────────────────


class TestCreateOrLoadModel:
    def _make_sb3(self):
        return {
            "PPO": MagicMock(),
            "SAC": MagicMock(),
        }

    def test_creates_new_ppo_model(self):
        sb3 = self._make_sb3()
        env = MagicMock()
        kwargs = {"batch_size": 64, "policy_kwargs": {"net_arch": [256, 256]}}
        _create_or_load_model(sb3, "ppo", kwargs, env)
        sb3["PPO"].assert_called_once_with(
            "MlpPolicy",
            env,
            policy_kwargs={"net_arch": [256, 256]},
            batch_size=64,
        )
        # policy_kwargs should be popped from kwargs
        assert "policy_kwargs" not in kwargs

    def test_creates_new_sac_model(self):
        sb3 = self._make_sb3()
        env = MagicMock()
        kwargs = {"batch_size": 256}
        _create_or_load_model(sb3, "sac", kwargs, env)
        sb3["SAC"].assert_called_once()

    def test_loads_existing_model(self):
        sb3 = self._make_sb3()
        env = MagicMock()
        kwargs = {"batch_size": 64, "policy_kwargs": {"net_arch": [128]}}
        _create_or_load_model(sb3, "ppo", kwargs, env, load_path="/path/model")
        # Through policy_loading.load_sb3_model: the archive's schedule members are
        # supplied as custom_objects, never unpickled (an unreadable path replaces
        # them all), so SB3 executes no bytecode another interpreter compiled.
        sb3["PPO"].load.assert_called_once_with("/path/model", env=env, custom_objects=ANY, batch_size=64)
        call_kwargs = sb3["PPO"].load.call_args
        assert set(call_kwargs.kwargs["custom_objects"]) == {
            "learning_rate",
            "lr_schedule",
            "clip_range",
            "clip_range_vf",
        }
        # policy_kwargs should NOT be passed to .load()
        assert "policy_kwargs" not in call_kwargs.kwargs

    def test_pops_policy_kwargs_even_on_load(self):
        sb3 = self._make_sb3()
        kwargs = {"policy_kwargs": {"net_arch": [64]}, "lr": 1e-3}
        _create_or_load_model(sb3, "ppo", kwargs, MagicMock(), load_path="/p")
        assert "policy_kwargs" not in kwargs

    def test_new_model_is_tagged_with_current_plant(self):
        sb3 = self._make_sb3()
        identity = _plant_identity()

        model = _create_or_load_model(
            sb3,
            "ppo",
            {},
            MagicMock(),
            plant_identity=identity,
        )

        assert getattr(model, MODEL_IDENTITY_ATTRIBUTE) == identity.to_dict()

    def test_legacy_model_fails_closed_by_default(self):
        sb3 = self._make_sb3()
        sb3["PPO"].load.return_value = SimpleNamespace()

        with pytest.raises(PlantCompatibilityError, match="has no plant identity"):
            _create_or_load_model(
                sb3,
                "ppo",
                {},
                MagicMock(),
                load_path="/legacy/model.zip",
                plant_identity=_plant_identity(),
            )

    def test_tagged_incompatible_model_is_rejected(self):
        sb3 = self._make_sb3()
        loaded_model = SimpleNamespace()
        attach_plant_identity(loaded_model, _plant_identity(physics_revision=2))
        sb3["PPO"].load.return_value = loaded_model

        with pytest.raises(PlantCompatibilityError, match="physics_revision"):
            _create_or_load_model(
                sb3,
                "ppo",
                {},
                MagicMock(),
                load_path="/wrong/model.zip",
                plant_identity=_plant_identity(),
            )

    def test_a_recorded_incompatible_identity_is_refused_before_sb3_rebuilds_the_model(self, tmp_path):
        """SB3 would refuse another observation width as "Observation spaces do not match", naming no plant."""
        from .ancestors_helpers import _sb3_style_zip

        sb3 = self._make_sb3()
        recorded = _plant_identity(policy_interface_revision=13, observation_dim=64)
        archive = _sb3_style_zip(tmp_path / "model.zip", {MODEL_IDENTITY_ATTRIBUTE: recorded.to_dict()})

        with pytest.raises(PlantCompatibilityError) as excinfo:
            _create_or_load_model(
                sb3,
                "ppo",
                {},
                MagicMock(),
                load_path=str(archive),
                plant_identity=_plant_identity(policy_interface_revision=14, observation_dim=63),
            )

        assert "policy_interface_revision: checkpoint=13, current=14" in str(excinfo.value)
        assert "observation_dim: checkpoint=64, current=63" in str(excinfo.value)
        sb3["PPO"].load.assert_not_called()

    def test_sb3_model_and_vecnormalize_round_trip_plant_identity(self, tmp_path):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

        identity = current_plant_identity(VELOCIRAPTOR_MONGOLIENSIS)

        def make_env():
            return Monitor(VelociraptorMongoliensisAnatomicalEnv())

        vec_env = VecNormalize(DummyVecEnv([make_env]), norm_obs=True, norm_reward=True)
        attach_plant_identity(vec_env, identity)
        model = PPO("MlpPolicy", vec_env, n_steps=8, batch_size=4, n_epochs=1, verbose=0)
        attach_plant_identity(model, identity)
        model_path = tmp_path / "model"
        vecnorm_path = tmp_path / "model_vecnorm.pkl"
        model.save(model_path)
        vec_env.save(vecnorm_path)
        vec_env.close()

        loaded_model = PPO.load(model_path)
        validate_model_plant(loaded_model, identity)

        base_env = DummyVecEnv([make_env])
        loaded_vecnorm = VecNormalize.load(vecnorm_path, base_env)
        try:
            validate_model_plant(loaded_vecnorm, identity)
        finally:
            loaded_vecnorm.close()


# ── _save_final_and_sync_tb ──────────────────────────────────────────────


class TestSaveFinalAndSyncTb:
    def test_saves_model_and_vecnorm(self, tmp_path):
        model = MagicMock()
        train_env = MagicMock()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        result = _save_final_and_sync_tb(
            model,
            train_env,
            model_dir,
            1,
            None,
            tmp_path / "tb",
        )

        assert result == model_dir / "stage1_final"
        model.save.assert_called_once_with(str(model_dir / "stage1_final"))
        train_env.save.assert_called_once_with(str(model_dir / "stage1_final") + "_vecnorm.pkl")

    def test_syncs_tb_when_local_dir_provided(self, tmp_path):
        model = MagicMock()
        train_env = MagicMock()
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        local_tb = tmp_path / "local_tb"
        local_tb.mkdir()
        (local_tb / "events.out").write_text("data")
        gcs_tb = tmp_path / "gcs_tb"

        _save_final_and_sync_tb(model, train_env, model_dir, 2, local_tb, gcs_tb)

        assert (gcs_tb / "events.out").read_text() == "data"

    def test_tb_sync_failure_does_not_raise(self, tmp_path):
        model = MagicMock()
        train_env = MagicMock()
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        with patch(
            "environments.shared.tb_sync._sync_tb_to_gcs",
            side_effect=OSError("FUSE error"),
        ):
            # Should not raise
            _save_final_and_sync_tb(
                model,
                train_env,
                model_dir,
                1,
                tmp_path / "local_tb",
                tmp_path / "gcs_tb",
            )


class TestCheckpointRetentionIsWired:
    """The retention callback must actually be installed, not merely exist.

    It is unit-tested in isolation in test_curriculum_checkpoints.py; this
    covers the wiring in ``_build_core_callbacks``, which is the only thing
    that makes it run during training.
    """

    def _build(self, tmp_path, stage_config, n_envs=1, save_freq=100):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv

        from .tiny_env_helpers import tiny_env_class

        eval_env = DummyVecEnv([tiny_env_class()])
        try:
            callbacks, _, _ = _build_core_callbacks(
                {"CheckpointCallback": CheckpointCallback},
                eval_env,
                tmp_path / "models",
                tmp_path / "logs",
                1,
                n_envs,
                100,
                save_freq,
                0,
                stage_config,
            )
        finally:
            eval_env.close()
        return callbacks

    def _retention(self, callbacks):
        from environments.shared.curriculum import CheckpointRetentionCallback

        return next(cb for cb in callbacks if isinstance(cb, CheckpointRetentionCallback))

    def test_it_is_installed_with_the_default_cap(self, tmp_path):
        from environments.shared.curriculum import DEFAULT_MAX_CHECKPOINTS

        retention = self._retention(self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0}}))
        assert retention.max_checkpoints == DEFAULT_MAX_CHECKPOINTS
        assert retention.name_prefix == "stage1"

    def test_it_runs_after_the_checkpoint_callback(self, tmp_path):
        # Otherwise it would prune before the checkpoint that displaced one
        # had been written, on the step they share.
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback as _CC

        from environments.shared.curriculum import CheckpointRetentionCallback

        callbacks = self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0}})
        kinds = [type(cb) for cb in callbacks]
        assert kinds.index(_CC) < kinds.index(CheckpointRetentionCallback)

    def test_it_shares_the_checkpoint_callbacks_cadence(self, tmp_path):
        # Both must fire on the same n_calls, or pruning happens on steps
        # where nothing was written -- a Drive glob for no reason.
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback as _CC

        callbacks = self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0}}, n_envs=4, save_freq=100)
        checkpoint = next(cb for cb in callbacks if isinstance(cb, _CC))
        assert self._retention(callbacks).save_freq == checkpoint.save_freq

    def test_the_config_knob_reaches_it(self, tmp_path):
        retention = self._retention(
            self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0, "max_checkpoints": 2}})
        )
        assert retention.max_checkpoints == 2

    def test_zero_disables_retention_without_disabling_checkpointing(self, tmp_path):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback as _CC

        callbacks = self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0, "max_checkpoints": 0}})
        assert self._retention(callbacks).max_checkpoints == 0
        assert any(isinstance(cb, _CC) for cb in callbacks)

    def test_more_envs_than_save_freq_does_not_divide_to_zero(self, tmp_path):
        # save_freq // n_envs used to reach CheckpointCallback as 0, and SB3
        # then evaluates `n_calls % 0` -> ZeroDivisionError on the first step.
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.callbacks import CheckpointCallback as _CC

        callbacks = self._build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0}}, n_envs=64, save_freq=8)
        checkpoint = next(cb for cb in callbacks if isinstance(cb, _CC))
        assert checkpoint.save_freq >= 1
        assert self._retention(callbacks).save_freq >= 1


class TestPrepareAlgKwargsWarnsOnAnEmptyTable:
    """Review CF4: the first point that knows the algorithm says when its table is empty."""

    def test_an_empty_ppo_table_warns(self, tmp_path, caplog):
        from environments.shared.train_base import _prepare_alg_kwargs

        with caplog.at_level(logging.WARNING):
            _prepare_alg_kwargs({"ppo_kwargs": {}, "sac_kwargs": {"learning_rate": 1e-3}}, "ppo", 0, tmp_path, False)
        assert any("no [ppo] table" in record.message for record in caplog.records)

    def test_a_populated_table_is_quiet(self, tmp_path, caplog):
        from environments.shared.train_base import _prepare_alg_kwargs

        with caplog.at_level(logging.WARNING):
            _prepare_alg_kwargs({"ppo_kwargs": {"learning_rate": 1e-3}, "sac_kwargs": {}}, "ppo", 0, tmp_path, False)
        assert not any("table" in record.message for record in caplog.records)


#: A velociraptor hold block as recorded before the maintainer's decision of 2026-11-06, under the kind's D-D82 name:
#: ``hold_quality/v2`` with the report-only heading probe declared (the maintainer's decision of 2026-10-11), the
#: shape the probe-warning tests need now that D-D74 has replaced all biped yaw probes with certificates.
_PRE_2026_11_06_PROBED_STANCE = {
    "curriculum_kwargs": {"gate_kind": "hold_quality/v2", "hold_probe_spawn_yaw_deg": [-90.0, -45.0, 45.0, 90.0]}
}


def _write_heading_probe(stage_dir: Path, *, yaw_deg: float, policy_fraction: float) -> None:
    """A one-row ``hold_heading_probe.json``: the whole scene turned *yaw_deg*, where the statue stands."""
    row = {"yaw_deg": yaw_deg, "whole_scene": True, "statue": {"full_horizon_fraction": 1.0}}
    probe = {
        "schema": "mesozoic.hold-heading-probe/v2",
        "probe_episodes": 8,
        "rows": [{**row, "policy": {"full_horizon_fraction": policy_fraction}}],
    }
    (stage_dir / "hold_heading_probe.json").write_text(json.dumps(probe), encoding="utf-8")


class _MockCurriculum:
    """Walk the real curriculum with training, file writes and expensive evaluation stubbed out."""

    def _run(
        self,
        model_id,
        tmp_path,
        monkeypatch,
        caplog,
        *,
        learn_side_effect=None,
        trunk_from=None,
        find_ancestor=None,
        retrain_from=None,
        output_dir=None,
        label=None,
        task_sha256=None,
        plant=None,
        target=None,
        eval_panel=None,
        stage_configs=None,
        write_csv=False,
    ):
        """*stage_configs*, when given, is the run's in-memory stage configuration (otherwise the committed
        one, freshly loaded).  *task_sha256* and *plant*, when given, are what every node derives as its task digest and
        what ``current_plant_identity`` answers, so the REAL reuse rule can run against a real trunk
        (a test that leaves ``find_ancestor`` None); otherwise both are inert stand-ins.  *target* is
        forwarded as ``target=`` (decision D-A24).  The REAL ``CurriculumManager`` is used and every
        instance is kept under ``record["managers"]`` so a test can pin where the walk left it; *eval_panel*,
        when given, is called with the run's manager inside every ``model.learn`` so a test can feed it
        the EvalCallback panel a node's in-training verdict is judged on."""
        from environments.shared import ancestors as ancestors_module
        from environments.shared import config as config_module
        from environments.shared import curriculum as curriculum_module
        from environments.shared import plant_contract, result_bundle, task_fingerprint, train_base
        from environments.shared.config import load_all_stages
        from environments.shared.stage_manifest import stage_label

        record: dict = {
            "saved": [],
            "loads": [],
            "parents": [],
            "verdicts": [],
            "parent_run_ids": [],
            "ancestors": [],
            "labels": [],
            "managers": [],
            "seeds": [],
            "durations": [],
        }
        model = MagicMock()
        model.num_timesteps = 10
        if eval_panel is None:
            model.learn.side_effect = learn_side_effect
        else:

            def learn(*args, **kwargs):
                eval_panel(record["managers"][-1])

            model.learn.side_effect = learn

        def write_verdict(stage_dir, **kwargs):
            # D-A22: every verdict the loop writes names the gate it judged
            # under; the recorder digests it the way the real writer does.
            from environments.shared.curriculum.gate_schema import gate_config_sha256

            assert set(kwargs["gate_config"]) == {"gate_kind", "gate_schema_version", "thresholds"}
            record["verdicts"].append(
                {"stage_dir": stage_dir, "gate_sha256": gate_config_sha256(kwargs["gate_config"]), **kwargs}
            )
            return stage_dir / "gate_verdict.json"

        # train_curriculum imports the writer at call time from the package,
        # so the recorder sees every verdict the loop decides to record.
        monkeypatch.setattr(result_bundle, "write_gate_verdict", write_verdict)

        # The reuse rule and the record writer are imported the same way; a
        # test that passes trunk_from supplies the rule's answer per node.
        if find_ancestor is not None:
            monkeypatch.setattr(ancestors_module, "find_certified_ancestor", find_ancestor)

        def record_ancestor(run_dir, ancestor):
            record["ancestors"].append((Path(run_dir), ancestor))
            return Path(run_dir) / "ancestors" / ancestor.stage_id

        monkeypatch.setattr(ancestors_module, "record_ancestor", record_ancestor)

        def create_or_load(sb3, algorithm, alg_kwargs, train_env, load_path, **kwargs):
            record["loads"].append(load_path)
            record["seeds"].append(alg_kwargs.get("seed"))
            return model

        saved_dirs: list[Path] = []

        def save_config(stage_dir, stage, config, algorithm, **kwargs):
            saved_dirs.append(Path(stage_dir))
            record["saved"].append((stage, kwargs.get("load_path"), kwargs.get("load_mode")))
            record["parent_run_ids"].append((stage, kwargs.get("parent_run_id")))
            record["labels"].append((stage, kwargs.get("label")))

        def record_duration(stage_dir, duration_seconds):
            # The real writer refuses a directory without stage_config.json, which the stub above
            # never writes: a duration is recorded only into a node whose config this run saved.
            if Path(stage_dir) not in saved_dirs:
                raise FileNotFoundError(f"cannot record the stage duration: no stage_config.json in {stage_dir}")
            record["durations"].append((Path(stage_dir).name, duration_seconds))
            return Path(stage_dir) / "stage_config.json"

        def shaping(config, **kwargs):
            record["parents"].append(kwargs["parent_id"])
            return []

        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {"CallbackList": list})
        monkeypatch.setattr(
            train_base,
            "current_plant_identity",
            lambda model_id: SimpleNamespace(to_dict=dict) if plant is None else plant,
        )
        monkeypatch.setattr(train_base, "create_vec_env", lambda *args, **kwargs: MagicMock())
        monkeypatch.setattr(train_base, "_load_vecnorm_into_envs", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_base, "_create_or_load_model", create_or_load)
        monkeypatch.setattr(
            train_base, "_build_core_callbacks", lambda *args, **kwargs: ([], MagicMock(best_mean_reward=1.0), None)
        )
        monkeypatch.setattr(train_base, "_maybe_ent_coef_decay_callback", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_base, "_stage_entry_shaping_callbacks", shaping)
        monkeypatch.setattr(
            train_base,
            "_save_final_and_sync_tb",
            lambda model, train_env, model_dir, stage, *rest: model_dir / f"{stage_label(stage)}_final",
        )
        if not write_csv:
            monkeypatch.setattr(train_base, "_record_stage_result", lambda *args, **kwargs: None)
        monkeypatch.setattr(config_module, "save_stage_config", save_config)
        monkeypatch.setattr(config_module, "record_stage_duration", record_duration)
        monkeypatch.setattr(curriculum_module, "CurriculumCallback", lambda **kwargs: MagicMock(ready_to_advance=True))
        # A hold_quality_heading/v1 node (the trex hold since D-D32, the velociraptor hold since the
        # maintainer's decision of 2026-11-06) is judged after its budget from the floor-truth report on its
        # handoff pair, which these stubs never write; it passes here as every in-training node does
        # through the stubbed CurriculumCallback, so the walk -- not the gate -- is what this class
        # exercises (test_stance_v2_cli_judge.py and test_stance_heading_end_to_end.py judge the real
        # report paths).
        monkeypatch.setattr(
            train_base,
            "_post_training_stance_verdict",
            lambda model_id, stage, config, **kwargs: (
                True,
                [],
                {"stage": stage, "gate_kind": config["curriculum_kwargs"].get("gate_kind"), "gate_passed": True},
            ),
        )
        real_manager = curriculum_module.CurriculumManager

        def make_manager(**kwargs):
            manager = real_manager(**kwargs)
            record["managers"].append(manager)
            return manager

        monkeypatch.setattr(curriculum_module, "CurriculumManager", make_manager)
        monkeypatch.setattr(
            task_fingerprint,
            "derive_stage_task_fingerprint",
            lambda **kwargs: {} if task_sha256 is None else {"task_sha256": task_sha256},
        )
        # This walk stubs out checkpoint writes. TestOneStageBody exercises the real parent check with archives.
        monkeypatch.setattr(task_fingerprint, "validate_declared_parent", lambda *a, **k: None)
        monkeypatch.setattr(plant_contract, "write_plant_identity", lambda path, identity: None)

        species_cfg = SimpleNamespace(model_id=model_id, env_class=object, success_keys=[])
        with caplog.at_level(logging.INFO):
            train_base.train_curriculum(
                species_cfg,
                load_all_stages(model_id) if stage_configs is None else stage_configs,
                n_envs=1,
                seed=1,
                verbose=0,
                use_tensorboard=False,
                output_dir=str(tmp_path if output_dir is None else output_dir),
                trunk_from=trunk_from,
                retrain_from=retrain_from,
                label=label,
                target=target,
            )
        return record


class TestFollowDirectionCurriculum(_MockCurriculum):
    @pytest.mark.parametrize(("target", "follow_passed"), [(None, None), ("follow", True), ("follow_direction", False)])
    def test_optional_command_stage_uses_locomote_and_its_own_panel_verdict(
        self, tmp_path, monkeypatch, caplog, target, follow_passed
    ):
        import csv

        from environments.shared import train_base

        def command_verdict(model_id, stage, config, **kwargs):
            profile = config["curriculum_kwargs"]["profile"]
            passed = True if stage == 2 else follow_passed
            result = {"stage": stage, "command_profile": profile}
            if profile == "follow":
                result["command_follow_success_lcb"] = 0.75 if passed else 0.25
            return passed, [] if passed else ["failed turn"], result

        # This test exercises the curriculum loop without the optional SB3 callbacks.
        # The live ramp and its removal are covered by test_follow_direction_training.
        monkeypatch.setattr(train_base, "_cruise_ramp_callback", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_base, "_post_training_command_verdict", command_verdict)
        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, target=target, write_csv=True)
        assert not [r for r in caplog.records if "Skipping non-advancing stage" in r.message]
        verdicts = record["verdicts"]
        with (tmp_path / "curriculum_results.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["stage"] for row in rows] == [str(verdict["stage"]) for verdict in verdicts]
        assert rows[1]["command_profile"] == "walk"
        if target is None:
            assert [v["stage_id"] for v in verdicts] == ["hold", "locomote"]
            return

        assert [v["stage_id"] for v in verdicts] == ["hold", "locomote", "follow_direction"]
        assert record["parents"] == [None, "hold", "locomote"]
        assert record["loads"][-1] == str(tmp_path / "02_locomote" / "models" / "stage2_final")
        follow = verdicts[-1]
        assert follow["stage"] == "follow_direction"
        assert follow["stage_dir"] == tmp_path / "03_follow_direction"
        assert follow["gate_kind"] == "command_tracking/v1"
        assert follow["judged_by"] == train_base.COMMAND_TRACKING_POST_TRAINING_JUDGED_BY
        assert follow["stage_result"]["command_profile"] == "follow"
        assert follow["passed"] is follow_passed
        assert follow["failures"] == ([] if follow_passed else ["failed turn"])
        assert rows[-1]["stage_passed"] == str(follow_passed)
        assert rows[-1]["command_profile"] == "follow"
        assert rows[-1]["command_follow_success_lcb"] == ("0.75" if follow_passed else "0.25")
        assert rows[1]["command_follow_success_lcb"] == ""


class TestTrainCurriculumWalksTheManifest(_MockCurriculum):
    """Review TC7/OP6: the curriculum iterates the manifest, not ``range(1, 4)``.

    Indexed into ``load_all_stages``' ``[1, "recover", 2, 3]`` the range
    skipped trex's recover stage without a log line. The three-stage fixture
    ladder (``ladder_helpers``) substitutes an advancing node for the optional
    follow_direction stage, so a run has an ancestor between its root and
    its target and can advance the manager three times.
    """

    @pytest.fixture(autouse=True)
    def _three_stage_ladder(self, tmp_path_factory, monkeypatch):
        install_three_stage_ladder(tmp_path_factory.mktemp("ladder_configs"), monkeypatch)

    @staticmethod
    def _certified_ancestor(
        trunk: Path,
        stage_id: str = "hold",
        stage_key: str = "1",
        model_sha256: str = "a" * 64,
        *,
        model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
        edits: "dict[str, dict] | None" = None,
        record_config: bool = True,
    ):
        """A certified ancestor under *trunk* whose stage directory records a REAL ``stage_config.json``
        — the species' own config for the stage, with *edits* (``{"ppo_kwargs": {...}, ...}``) overlaid so
        a test can make the ancestor's recorded recipe differ from this run's.  ``record_config=False``
        leaves the directory without one.  Called before ``_run`` so the real writer is used."""
        from environments.shared.ancestors import CertifiedAncestor
        from environments.shared.config import load_all_stages, save_stage_config
        from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view

        stage_dir = trunk / f"01_{stage_id}"
        (stage_dir / "models").mkdir(parents=True, exist_ok=True)
        stage_ref = int(stage_key) if stage_key.isdigit() else stage_key
        recorded = dict(load_all_stages(model_id)[stage_ref])
        if record_config:
            for section, changes in (edits or {}).items():
                recorded[section] = {**recorded.get(section, {}), **changes}
            save_stage_config(stage_dir, stage_ref, recorded, "PPO", model_id=model_id)
        return CertifiedAncestor(
            stage_id=stage_id,
            stage_key=stage_key,
            run_id="trunk-run-id",
            source_run_dir=trunk,
            stage_dir=stage_dir,
            handoff_name="best_model",
            model_stem=str(stage_dir / "models" / "best_model"),
            model_zip=stage_dir / "models" / "best_model.zip",
            model_sha256="sha256:" + model_sha256,
            normalization_path=stage_dir / "models" / "best_model_vecnorm.pkl",
            normalization_sha256="sha256:" + "b" * 64,
            task_sha256="sha256:" + "c" * 64,
            judged_by="test",
            verdict={"passed": True},
            gate_sha256=gate_config_sha256(gate_config_view(recorded.get("curriculum_kwargs", {}))),
        )

    def test_trunk_from_reuses_a_certified_ancestor_and_trains_the_rest(self, tmp_path, monkeypatch, caplog):
        """BEHAVIOR_RECIPES_PLAN §4.2: a node satisfied by an earlier run's certified checkpoint is
        recorded, not trained; its child enters on that handoff with the trunk's run id as lineage;
        a node the rule refuses is trained here with the refusal logged, and its children are then
        trained here without consulting the trunk (nothing there descends from a checkpoint this run
        produced)."""
        from environments.shared.ancestors import AncestorReuseError
        from environments.shared.config import load_all_stages
        from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view

        trunk = tmp_path / "trunk-run"
        ancestor = self._certified_ancestor(trunk)
        asked: list[tuple[str, str | None]] = []

        def find_ancestor(
            run_dir,
            *,
            model_id,
            entry,
            current_task_sha256,
            plant_identity,
            current_gate_config,
            parent_model_sha256,
            follow_records,
        ):
            asked.append((entry.id, parent_model_sha256))
            assert Path(run_dir) == trunk and model_id == VELOCIRAPTOR_MONGOLIENSIS
            # D-A22 (rule 7): the rule is handed the node's CURRENT [curriculum]
            # block, so it can refuse a verdict judged under another gate.
            assert current_gate_config == load_all_stages(model_id)[entry.reference]["curriculum_kwargs"]
            # The trunk is another run by construction, so the curriculum opts
            # in to following its ancestor records (D-A23); the notebook's
            # same-run candidate must not, which is why the library defaults off.
            assert follow_records is True
            if entry.id == "hold":
                return ancestor
            raise AncestorReuseError(f"{entry.id}: no gate_verdict.json in the trunk")

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, trunk_from=trunk, find_ancestor=find_ancestor
        )

        # The rule is handed the resolved parent's digest so it can check the
        # chain (rule 4): None for the root, the reused hold's for locomote.
        assert asked == [("hold", None), ("locomote", ancestor.model_sha256)]
        # Hold was reused, never trained; locomote and the leaf were trained here.
        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        # Only a node trained here is seeded with the run's seed (D-D11) and records its duration (D-A15).
        assert record["seeds"] == [1, 1]
        assert [name for name, _ in record["durations"]] == ["02_locomote", "03_behavior"]
        assert [v["stage_id"] for v in record["verdicts"]] == ["locomote", "behavior"]
        # D-A22: each verdict digests the block the node was judged under.
        assert [v["gate_sha256"] for v in record["verdicts"]] == [
            gate_config_sha256(gate_config_view(load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)[stage]["curriculum_kwargs"]))
            for stage in (2, 3)
        ]
        # Locomote entered on the ancestor's handoff, crossing the edge, with the
        # trunk's run id recorded as lineage; the leaf's parent was trained here.
        assert record["loads"][0] == ancestor.model_stem
        assert record["saved"][0] == (2, ancestor.model_stem, "initialize_next_stage")
        assert record["parent_run_ids"] == [(2, "trunk-run-id"), (3, None)]
        # The reuse left a record in this run, never a checkpoint copy.
        assert [(run_dir, a.stage_id) for run_dir, a in record["ancestors"]] == [(tmp_path, "hold")]
        not_reused = [r for r in caplog.records if r.message.startswith("Not reusing")]
        assert [r.levelno for r in not_reused] == [logging.WARNING, logging.INFO]
        assert "'locomote'" in not_reused[0].message and "no gate_verdict.json" in not_reused[0].message
        assert "'behavior'" in not_reused[1].message and "it is this run's target" in not_reused[1].message

    def test_trunk_from_auto_selects_the_trunk_among_the_run_siblings(self, tmp_path, monkeypatch, caplog):
        """Decision D-A25: ``trunk_from="auto"`` hands the choice to ``select_trunk`` over the run's
        siblings (the parent of the run directory), excluding the run itself and passing the chain
        and ``retrain_from``; the selected run then serves as the trunk exactly as an explicit one."""
        from environments.shared import ancestors as ancestors_module
        from environments.shared.ancestors import AncestorReuseError, TrunkCandidate, TrunkSelection

        runs = tmp_path / "runs"
        run_dir = runs / "20260917_000000"
        trunk = runs / "20260910_000000"
        trunk.mkdir(parents=True)
        ancestor = self._certified_ancestor(trunk)
        asked: list[dict] = []

        def select(log_dir, **kwargs):
            asked.append({"log_dir": Path(log_dir), **kwargs})
            candidate = TrunkCandidate(run_dir=trunk, run_id="trunk-run-id", covered=(ancestor,), refusal=None)
            return TrunkSelection(
                log_dir=Path(log_dir),
                considered=("hold", "locomote"),
                candidates=(candidate,),
                selected=candidate,
                support=(),
                older_interface=(),
            )

        monkeypatch.setattr(ancestors_module, "select_trunk", select)

        def find_ancestor(run_dir, *, entry, **kwargs):
            assert Path(run_dir) == trunk, "the selected run is the trunk the loop consults"
            if entry.id == "hold":
                return ancestor
            raise AncestorReuseError(f"{entry.id}: no gate_verdict.json in the trunk")

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from="auto",
            find_ancestor=find_ancestor,
            output_dir=run_dir,
        )

        assert len(asked) == 1
        assert asked[0]["log_dir"] == runs.resolve(), "the siblings of the run directory are scanned"
        assert [Path(path).resolve() for path in asked[0]["exclude"]] == [run_dir.resolve()]
        assert asked[0]["model_id"] == VELOCIRAPTOR_MONGOLIENSIS and asked[0]["retrain_from"] is None
        assert asked[0]["algorithm"] == "ppo", "a SAC sibling never trunks a PPO curriculum"
        assert [entry.id for entry in asked[0]["chain"]] == ["hold", "locomote", "behavior"]
        assert asked[0]["plant_identity"] is not None
        # From here on the run behaves as with --trunk-from <that run>.
        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert record["parent_run_ids"] == [(2, "trunk-run-id"), (3, None)]
        assert [(directory, a.stage_id) for directory, a in record["ancestors"]] == [(run_dir, "hold")]

    def test_trunk_from_auto_with_no_usable_sibling_trains_every_node(self, tmp_path, monkeypatch, caplog):
        from environments.shared import ancestors as ancestors_module
        from environments.shared.ancestors import TrunkSelection

        monkeypatch.setattr(
            ancestors_module,
            "select_trunk",
            lambda log_dir, **kwargs: TrunkSelection(
                log_dir=Path(log_dir),
                considered=("hold", "locomote"),
                candidates=(),
                selected=None,
                support=(),
                older_interface=(),
            ),
        )
        asked: list[str] = []

        def find_ancestor(run_dir, *, entry, **kwargs):
            asked.append(entry.id)
            raise AssertionError("no trunk was selected, so the rule must not be consulted")

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, trunk_from="auto", find_ancestor=find_ancestor
        )
        assert asked == []
        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        assert record["ancestors"] == []

    def test_a_child_of_a_node_trained_here_is_not_looked_up(self, tmp_path, monkeypatch, caplog):
        """Once a node is trained in this run the trunk is not consulted for its children: no earlier
        run's checkpoint descends from a checkpoint this run just produced, so the chain (rule 4)
        could never hold.  Every node is still accounted for in the log."""
        from environments.shared.ancestors import AncestorReuseError

        trunk = tmp_path / "trunk-run"
        asked: list[str] = []

        def find_ancestor(run_dir, *, entry, **kwargs):
            asked.append(entry.id)
            raise AncestorReuseError("hold: gate_verdict.json records a FAILED gate")

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, trunk_from=trunk, find_ancestor=find_ancestor
        )

        assert asked == ["hold"]
        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        assert record["parent_run_ids"] == [(1, None), (2, None), (3, None)]
        assert record["ancestors"] == []
        not_reused = [r for r in caplog.records if r.message.startswith("Not reusing")]
        assert [r.levelno for r in not_reused] == [logging.WARNING, logging.INFO, logging.INFO]
        assert "'hold'" in not_reused[0].message and "FAILED gate" in not_reused[0].message
        assert (
            "'locomote'" in not_reused[1].message and "parent 'hold' was trained in this run" in not_reused[1].message
        )
        assert "'behavior'" in not_reused[2].message and "it is this run's target" in not_reused[2].message

    def test_trunk_from_reuses_the_whole_chain_but_never_the_target(self, tmp_path, monkeypatch, caplog):
        """A run's target is what it exists to certify: with hold and locomote both certified in the
        trunk, the leaf is still trained here, on the reused locomote stage, with the trunk as its lineage.  An
        earlier run's certified leaf is that run's deliverable, published from there."""
        trunk = tmp_path / "trunk-run"
        stance = self._certified_ancestor(trunk, "hold", "1", model_sha256="a" * 64)
        locomotion = self._certified_ancestor(trunk, "locomote", "2", model_sha256="b" * 64)
        asked: list[tuple[str, str | None]] = []

        def find_ancestor(run_dir, *, entry, parent_model_sha256, **kwargs):
            asked.append((entry.id, parent_model_sha256))
            return {"hold": stance, "locomote": locomotion}[entry.id]

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, trunk_from=trunk, find_ancestor=find_ancestor
        )

        # Root-first, each child checked against the digest its parent resolved to.
        assert asked == [("hold", None), ("locomote", stance.model_sha256)]
        assert [stage for stage, _, _ in record["saved"]] == [3]
        assert [v["stage_id"] for v in record["verdicts"]] == ["behavior"]
        assert record["loads"] == [locomotion.model_stem]
        assert record["saved"] == [(3, locomotion.model_stem, "initialize_next_stage")]
        assert record["parent_run_ids"] == [(3, "trunk-run-id")]
        assert [a.stage_id for _, a in record["ancestors"]] == ["hold", "locomote"]
        target = [r for r in caplog.records if r.message.startswith("Not reusing 'behavior'")]
        assert len(target) == 1 and target[0].levelno == logging.INFO
        assert "it is this run's target" in target[0].message

    def test_trunk_from_a_middle_run_reuses_stance_from_the_original_run(self, tmp_path, monkeypatch, caplog):
        """Decision D-A23: a run that itself reused hold holds only ``ancestors/hold/``, and the real
        rule, which the curriculum asks to follow records (``follow_records=True`` — the trunk is
        another run by construction), follows that record to the run that certified hold.  The curriculum passes the middle
        run and receives the ORIGINAL: it is what is recorded as this run's ancestor and what locomote's
        ``parent_run_id`` names; locomote, which the middle run neither trained nor reused, is trained
        here, and the leaf is the target."""
        from environments.shared.ancestors import find_certified_ancestor, record_ancestor
        from environments.shared.config import load_all_stages
        from environments.shared.stage_manifest import load_stage_manifest

        from .ancestors_helpers import STANCE_TASK, build_trunk_run
        from .reporting_helpers import make_plant_identity

        plant = make_plant_identity()
        original = tmp_path / "logs" / "original-run"
        original.mkdir(parents=True)
        # The trunk's hold was judged under the run's own velociraptor hold
        # block, so rule 7 (D-A22) matches the gate this run declares.  The block
        # is served as it was recorded before 2026-11-06 moved it to the six-heading
        # certificate (hold_quality/v2 with the report-only heading probe):
        # build_trunk_run writes a v2 report, and this test is about following the
        # middle run's record, not about the kind.
        configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        stance_curriculum = {**configs[1]["curriculum_kwargs"], **_PRE_2026_11_06_PROBED_STANCE["curriculum_kwargs"]}
        configs = {**configs, 1: {**configs[1], "curriculum_kwargs": stance_curriculum}}
        stance_dir = build_trunk_run(
            original, model_id=VELOCIRAPTOR_MONGOLIENSIS, plant=plant, curriculum=stance_curriculum
        )
        middle = tmp_path / "logs" / "middle-run"
        middle.mkdir()
        record_ancestor(
            middle,
            find_certified_ancestor(
                original,
                model_id=VELOCIRAPTOR_MONGOLIENSIS,
                entry=load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).by_id("hold"),
                current_task_sha256=STANCE_TASK,
                plant_identity=plant,
                current_gate_config=stance_curriculum,
            ),
        )
        assert [child.name for child in middle.iterdir()] == ["ancestors"]

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from=middle,
            output_dir=tmp_path / "logs" / "child-run",
            task_sha256=STANCE_TASK,
            plant=plant,
            stage_configs=configs,
        )

        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert record["parent_run_ids"] == [(2, "original-run"), (3, None)]
        assert record["loads"][0] == str(stance_dir / "models" / "robust_best_model")
        [(child_dir, ancestor)] = record["ancestors"]
        assert child_dir == tmp_path / "logs" / "child-run" and ancestor.stage_id == "hold"
        assert ancestor.run_id == "original-run" and ancestor.source_run_dir == original
        assert ancestor.stage_dir == stance_dir and ancestor.via == (middle,)
        followed = [r for r in caplog.records if r.message.startswith("Following the ancestor record")]
        assert len(followed) == 1 and str(middle) in followed[0].message and str(original) in followed[0].message
        # The D-A21 ignored-edit warning (the fixture records no algorithm
        # block) and the reuse line both name the ORIGINAL run, never the middle.
        reused = [r for r in caplog.records if r.message.startswith("Reusing certified 'hold' from run original-run")]
        # So does the heading-probe warning: the served block declares the probe and the fixture rolled none.
        probe = [r for r in reused if "whose heading probe warns" in r.message]
        assert probe and all(r.levelno == logging.WARNING for r in probe)
        assert all("is missing although the stage declares the heading probe" in r.message for r in probe)
        assert [r.levelno for r in reused if r not in probe] == [logging.WARNING, logging.INFO]
        assert not [r for r in caplog.records if "from run middle-run" in r.message]
        not_reused = [r for r in caplog.records if r.message.startswith("Not reusing")]
        assert [r.levelno for r in not_reused] == [logging.WARNING, logging.INFO]
        assert "'locomote'" in not_reused[0].message and "no stage directory for 'locomote'" in not_reused[0].message
        assert "ancestors/locomote/ancestor.json to follow" in not_reused[0].message
        assert "'behavior'" in not_reused[1].message and "it is this run's target" in not_reused[1].message

    def test_a_reused_child_needs_its_parent_resolved_first(self, tmp_path, monkeypatch, caplog):
        """The parent check precedes reuse: with locomote's edge pointing at the never-certified
        recover node, the trunk is not even consulted for locomote — a certified locomote stage from
        anywhere is worth nothing on top of a parent this run does not have."""
        from environments.shared.ancestors import AncestorReuseError

        trunk = tmp_path / "trunk-run"
        asked: list[str] = []

        def find_ancestor(run_dir, *, entry, **kwargs):
            asked.append(entry.id)
            raise AncestorReuseError("nothing certified here")

        record = self._run_with_recovery_edge(
            tmp_path, monkeypatch, caplog, trunk_from=trunk, find_ancestor=find_ancestor
        )

        assert asked == ["hold"]
        assert [stage for stage, _, _ in record["saved"]] == [1]
        skipped = [r for r in caplog.records if "Skipping 'locomote'" in r.message]
        assert len(skipped) == 1 and "declared parent 'recover' has no certified checkpoint" in skipped[0].message

    def _run_with_recovery_edge(self, tmp_path, monkeypatch, caplog, **run_kwargs):
        """The trex curriculum with locomote's edge retargeted at the non-advancing recover node."""
        import shutil

        from environments.shared import config as config_module
        from environments.shared import stage_manifest

        configs = tmp_path / "configs"
        shutil.copytree(TYRANNOSAURUS_REX.path(stage_manifest._CONFIGS_DIR), TYRANNOSAURUS_REX.path(configs))
        manifest_path = TYRANNOSAURUS_REX.path(configs) / "stages.toml"
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
        marker = 'warm_start_from = "hold"         # the 2026-08-23 lineage rule'
        (index,) = [i for i, line in enumerate(lines) if line.startswith(marker)]
        lines[index] = 'warm_start_from = "recover"'
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", configs)
        monkeypatch.setattr(config_module, "_CONFIGS_DIR", configs)
        return self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, **run_kwargs)

    def test_a_node_whose_parent_has_no_certified_checkpoint_stops_the_curriculum(self, tmp_path, monkeypatch, caplog):
        """Nothing is trained from scratch silently: with locomote's edge pointing at the
        non-advancing recover node (plan A2), the CLI curriculum stops after hold and says why."""
        record = self._run_with_recovery_edge(tmp_path, monkeypatch, caplog)

        assert [stage for stage, _, _ in record["saved"]] == [1]
        assert [v["stage_id"] for v in record["verdicts"]] == ["hold"]
        skipped = [r for r in caplog.records if "Skipping 'locomote'" in r.message]
        assert len(skipped) == 1 and skipped[0].levelno == logging.WARNING
        assert "declared parent 'recover' has no certified checkpoint" in skipped[0].message
        assert record["loads"] == [None]

    def test_tyrannosaurus_rex_visits_the_advancing_stages_in_manifest_order_and_logs_the_skip(
        self, tmp_path, monkeypatch, caplog
    ):
        from environments.shared.stage_manifest import load_stage_manifest

        record = self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog)

        manifest = load_stage_manifest(TYRANNOSAURUS_REX)
        assert [stage for stage, _, _ in record["saved"]] == [entry.reference for entry in manifest.advancing_stages]
        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        skips = [r for r in caplog.records if "Skipping non-advancing stage 'recover'" in r.message]
        assert len(skips) == 1 and skips[0].levelno == logging.WARNING
        assert "train --stage recover" in skips[0].message
        # Shaping is keyed on the node's declared EDGE (BEHAVIOR_RECIPES_PLAN
        # §4.2), never on its position: hold is a root, locomote (legacy
        # 2, position 3) enters from hold and behavior from locomote.
        assert record["parents"] == [None, "hold", "locomote"]

    def test_the_handoff_skips_over_the_non_advancing_stage(self, tmp_path, monkeypatch, caplog):
        record = self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog)

        stance_final = str(tmp_path / "01_hold" / "models" / "stage1_final")
        locomotion_final = str(tmp_path / "03_locomote" / "models" / "stage2_final")
        assert record["loads"] == [None, stance_final, locomotion_final]
        # And the lineage the next stage's config records is that same handoff.
        assert record["saved"] == [
            (1, None, None),
            (2, stance_final, "initialize_next_stage"),
            (3, locomotion_final, "initialize_next_stage"),
        ]

    def test_a_manifest_less_species_is_unchanged(self, tmp_path, monkeypatch, caplog):
        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog)

        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        # The v2 file declares the edges the synthesizer used to derive.
        assert record["parents"] == [None, "hold", "locomote"]
        assert not [r for r in caplog.records if "Skipping non-advancing stage" in r.message]

    def test_every_trained_node_is_seeded_and_records_its_duration(self, tmp_path, monkeypatch, caplog):
        """Decision D-D11 on the curriculum's path: every node is built (the root) or warm-started (its
        children) under the run's seed, and records its duration once, into its own stage directory."""
        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog)

        assert record["seeds"] == [1, 1, 1]
        assert [name for name, _ in record["durations"]] == ["01_hold", "02_locomote", "03_behavior"]
        assert all(seconds >= 0.0 for _, seconds in record["durations"])

    def test_every_trained_node_records_the_managers_verdict(self, tmp_path, monkeypatch, caplog):
        """Decision D-A5: the in-training verdict is written per node, hash-bound to its handoff.  The
        velociraptor hold declares the six-heading certificate since 2026-11-06 (``hold_quality/v2`` from D-D25),
        so its verdict is the post-training judge's (stubbed by ``_run``) and the other two nodes' the manager's."""
        from environments.shared.train_base import CURRICULUM_MANAGER_JUDGED_BY, STANCE_HEADING_POST_TRAINING_JUDGED_BY

        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog)

        assert [v["stage_id"] for v in record["verdicts"]] == ["hold", "locomote", "behavior"]
        for verdict in record["verdicts"]:
            assert verdict["passed"] is True and verdict["failures"] == []
            expected = (
                STANCE_HEADING_POST_TRAINING_JUDGED_BY
                if verdict["stage_id"] == "hold"
                else CURRICULUM_MANAGER_JUDGED_BY
            )
            assert verdict["judged_by"] == expected
            assert verdict["stage_dir"].name in {"01_hold", "02_locomote", "03_behavior"}
            assert verdict["checkpoint"].suffix == ".zip" and verdict["normalization"].suffix == ".pkl"

    def test_every_node_derives_its_task_through_the_stage_helper(self, tmp_path, monkeypatch, caplog):
        """Cleanup CU-8a: each node's task digest comes from ``task_fingerprint.stage_task_fingerprint``
        (the one stage-level derivation the notebook's chain loop and ``select_trunk`` share), called with
        the node's reference, the run's in-memory config and the run's plant identity."""
        from environments.shared import task_fingerprint
        from environments.shared.config import load_all_stages

        plant = SimpleNamespace(to_dict=lambda: {"physics_sha256": "sha256:plant"})
        real_helper = task_fingerprint.stage_task_fingerprint
        calls: list = []

        def helper(*args, **kwargs):
            calls.append((args, kwargs))
            return real_helper(*args, **kwargs)

        monkeypatch.setattr(task_fingerprint, "stage_task_fingerprint", helper)
        # An in-memory edit (as the CLI's ``--override env.*`` makes) that a re-read of the committed
        # TOML would drop from the recorded digest.
        configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        configs[2]["env_kwargs"] = {**configs[2].get("env_kwargs", {}), "alive_bonus": 0.25}
        self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, plant=plant, stage_configs=configs)

        assert [args for args, _ in calls] == [
            (VELOCIRAPTOR_MONGOLIENSIS, 1),
            (VELOCIRAPTOR_MONGOLIENSIS, 2),
            (VELOCIRAPTOR_MONGOLIENSIS, 3),
        ]
        for (_, stage), kwargs in calls:
            assert set(kwargs) == {"stage_config", "plant_identity"}
            assert kwargs["stage_config"] is configs[stage]
            assert kwargs["plant_identity"] is plant

    def test_the_walk_records_the_floor_truth_result_into_the_verdict_it_writes(self, tmp_path, monkeypatch, caplog):
        """train_curriculum passes stage_result= to write_gate_verdict for the floor-truth hold (the Tyrannosaurus
        rex hold's six-heading certificate since D-D32; stubbed by ``_run``) and None for every other kind: the
        wiring, not only the helper, is pinned. The in-training task_success/v1 record left with the gate (decision
        D-D59)."""
        from environments.shared import train_base

        assert not hasattr(train_base, "_in_training_task_success_result")

        def eval_panel(manager):
            manager.should_advance([600.0] * 30, [1000.0] * 30)

        record = self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, eval_panel=eval_panel)

        by_id = {verdict["stage_id"]: verdict for verdict in record["verdicts"]}
        assert by_id["hold"]["stage_result"] == {
            "stage": 1,
            "gate_kind": "hold_quality_heading/v1",
            "gate_passed": True,
        }
        assert by_id["hold"]["judged_by"] == "train_base.train_curriculum/hold_heading_report"
        assert by_id["locomote"]["stage_result"] is None
        assert by_id["behavior"]["stage_result"] is None

    def test_a_node_declaring_the_retired_task_success_gate_is_refused_naming_the_decision(
        self, tmp_path, monkeypatch, caplog
    ):
        """The hunt's block, set on the fixture leaf, is refused before any node trains (decision D-D59)."""
        from environments.shared.config import load_all_stages
        from environments.shared.curriculum.gate_schema import GateSchemaError

        stage_configs = load_all_stages(TYRANNOSAURUS_REX)
        stage_configs[3]["curriculum_kwargs"] = {
            "gate_schema_version": 1,
            "gate_kind": "task_success/v1",
            "timesteps": 8_000_000,
            "min_avg_reward": 361.0,
            "min_success_lcb": 0.5,
            "min_eval_episodes": 30,
            "required_consecutive": 3,
        }
        with pytest.raises(
            GateSchemaError, match=r"'task_success/v1' was removed with the hunt nodes \(decision D-D59\)"
        ):
            self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, stage_configs=stage_configs)

    def test_an_interrupted_node_records_no_verdict_and_stops_the_curriculum(self, tmp_path, monkeypatch, caplog):
        """A Ctrl-C partway through a budget is not a gate failure: no verdict, no handoff, loop stops."""
        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, learn_side_effect=KeyboardInterrupt
        )

        assert [stage for stage, _, _ in record["saved"]] == [1]
        assert record["verdicts"] == []
        # The interrupted node was saved, so its duration is recorded, as train() records an interrupted stage's.
        assert [name for name, _ in record["durations"]] == ["01_hold"]
        assert [r for r in caplog.records if "no gate verdict recorded" in r.message]

    def test_retrain_from_covers_the_node_and_its_descendants_but_not_its_ancestors(
        self, tmp_path, monkeypatch, caplog
    ):
        """Decision D-A19: ``--retrain-from locomote`` against a trunk certifying hold AND
        locomote reuses hold (strictly above the named node), consults the trunk for nothing
        else, and trains locomote and behavior here — locomote on the reused hold with the
        trunk's run id as lineage, behavior on the locomote trained here.  The retrain line is
        the INFO reason for both covered nodes (checked before the target and parent-trained-here
        branches)."""
        trunk = tmp_path / "trunk-run"
        stance = self._certified_ancestor(trunk, "hold", "1", model_sha256="a" * 64)
        locomotion = self._certified_ancestor(trunk, "locomote", "2", model_sha256="b" * 64)
        asked: list[tuple[str, str | None]] = []

        def find_ancestor(run_dir, *, entry, parent_model_sha256, **kwargs):
            asked.append((entry.id, parent_model_sha256))
            return {"hold": stance, "locomote": locomotion}[entry.id]

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from=trunk,
            find_ancestor=find_ancestor,
            retrain_from="locomote",
        )

        assert asked == [("hold", None)]
        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert [v["stage_id"] for v in record["verdicts"]] == ["locomote", "behavior"]
        assert record["saved"][0] == (2, stance.model_stem, "initialize_next_stage")
        assert record["parent_run_ids"] == [(2, "trunk-run-id"), (3, None)]
        assert [a.stage_id for _, a in record["ancestors"]] == ["hold"]
        not_reused = [r for r in caplog.records if r.message.startswith("Not reusing")]
        assert [(r.levelno, r.message) for r in not_reused] == [
            (
                logging.INFO,
                f"Not reusing 'locomote' from --trunk-from {trunk}: --retrain-from 'locomote' covers it. "
                "Training it here.",
            ),
            (
                logging.INFO,
                f"Not reusing 'behavior' from --trunk-from {trunk}: --retrain-from 'locomote' covers it. "
                "Training it here.",
            ),
        ]

    def test_retrain_from_accepts_a_legacy_number_and_naming_the_root_reuses_nothing(
        self, tmp_path, monkeypatch, caplog
    ):
        """The knob resolves through the manifest like ``--stage``: legacy 1 is hold, the root,
        so nothing above it exists to reuse and the trunk is never consulted."""
        trunk = tmp_path / "trunk-run"
        asked: list[str] = []

        def find_ancestor(run_dir, *, entry, **kwargs):
            asked.append(entry.id)
            raise AssertionError("the trunk must not be consulted for a covered node")

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from=trunk,
            find_ancestor=find_ancestor,
            retrain_from=1,
        )

        assert asked == []
        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        assert record["parent_run_ids"] == [(1, None), (2, None), (3, None)]
        assert record["ancestors"] == []
        covered = [r for r in caplog.records if "--retrain-from 'hold' covers it" in r.message]
        assert [r.levelno for r in covered] == [logging.INFO] * 3

    @pytest.mark.parametrize(
        ("retrain_from", "match"),
        [
            ("recover", "non-advancing stage 'recover'"),
            ("no_such_node", "not a stage of tyrannosaurus_rex/anatomical"),
            (7, "not a stage of tyrannosaurus_rex/anatomical"),
        ],
    )
    def test_an_unknown_or_non_advancing_retrain_from_raises_before_any_directory_is_written(
        self, tmp_path, monkeypatch, caplog, retrain_from, match
    ):
        """A retrain-from that the curriculum cannot walk (trex's non-advancing recover node, an unknown
        id, an unknown legacy number) is a ValueError naming the advancing ids, raised before the run
        directory exists — a typo leaves no footprint."""
        run_dir = tmp_path / "fresh-run"

        with pytest.raises(ValueError, match=match) as excinfo:
            self._run(
                TYRANNOSAURUS_REX,
                tmp_path,
                monkeypatch,
                caplog,
                trunk_from=tmp_path / "trunk",
                retrain_from=retrain_from,
                output_dir=run_dir,
            )

        assert "['hold', 'locomote', 'behavior']" in str(excinfo.value)
        assert not run_dir.exists()

    # -- decision D-A24: ``target`` walks the target's chain -----------------

    @staticmethod
    def _walk(record, base_dir):
        """The walk a record describes, with paths relative to *base_dir* so two runs compare."""
        return {
            "saved": [
                (stage, load and str(Path(load).relative_to(base_dir)), mode) for stage, load, mode in record["saved"]
            ],
            "loads": [load and str(Path(load).relative_to(base_dir)) for load in record["loads"]],
            "parents": record["parents"],
            "verdicts": [(v["stage_id"], v["stage_dir"].name, v["passed"]) for v in record["verdicts"]],
            "parent_run_ids": record["parent_run_ids"],
            "ancestors": [(run_dir.name, a.stage_id) for run_dir, a in record["ancestors"]],
        }

    def test_target_walk_trains_stance_and_locomotion_only(self, tmp_path, monkeypatch, caplog):
        """Decision D-A24: ``target="locomote"`` walks locomote's chain — hold, locomote — and stops:
        both are trained and judged, no third stage directory exists, behavior is skipped with a
        line naming the target, and the banner names the chain.  The manager is still keyed over
        the FULL advancing ladder (3 stages) and is advanced once per node that passed, never past
        the target, so a locomote-only run leaves it at stage 2 mid-ladder: ``is_final_stage`` False,
        one more ``advance()`` legal (to 3), a second one a RuntimeError — the semantics the loop
        relies on, pinned here."""
        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, target="locomote")

        assert [stage for stage, _, _ in record["saved"]] == [1, 2]
        assert record["loads"] == [None, str(tmp_path / "01_hold" / "models" / "stage1_final")]
        assert record["parents"] == [None, "hold"]
        assert [v["stage_id"] for v in record["verdicts"]] == ["hold", "locomote"]
        assert all(v["passed"] for v in record["verdicts"])
        assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["01_hold", "02_locomote"]
        banner = [r for r in caplog.records if r.message.startswith("Starting automated curriculum training")]
        assert len(banner) == 1 and banner[0].message.endswith(
            "(target 'locomote', its chain in manifest order): hold -> locomote"
        )
        skipped = [r for r in caplog.records if r.message.startswith("Skipping advancing stage 'behavior'")]
        assert len(skipped) == 1 and skipped[0].levelno == logging.INFO
        assert "target 'locomote' (hold -> locomote)" in skipped[0].message
        assert not [r for r in caplog.records if "Skipping non-advancing stage" in r.message]
        # The manager: full ladder, advanced exactly once (hold -> 2), left mid-ladder.
        [manager] = record["managers"]
        assert manager.total_stages == 3 and manager.current_stage == 2 and not manager.is_final_stage
        assert [r.message for r in caplog.records if r.message.startswith("Auto-advanced")] == [
            "Auto-advanced to stage 2"
        ]
        assert manager.advance() == 3 and manager.is_final_stage
        with pytest.raises(RuntimeError, match="Cannot advance past final stage 3"):
            manager.advance()

    def test_target_walk_never_reuses_locomotion_from_a_trunk(self, tmp_path, monkeypatch, caplog):
        """The target-is-never-reused rule (D-A18) follows the target: with a trunk certifying hold
        AND locomote, ``target="locomote"`` reuses hold and trains locomote here as the target,
        with the trunk as its lineage; the trunk is never consulted for locomote or behavior."""
        trunk = tmp_path / "trunk-run"
        stance = self._certified_ancestor(trunk, "hold", "1", model_sha256="a" * 64)
        locomotion = self._certified_ancestor(trunk, "locomote", "2", model_sha256="b" * 64)
        asked: list[tuple[str, str | None]] = []

        def find_ancestor(run_dir, *, entry, parent_model_sha256, **kwargs):
            asked.append((entry.id, parent_model_sha256))
            return {"hold": stance, "locomote": locomotion}[entry.id]

        record = self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from=trunk,
            find_ancestor=find_ancestor,
            target="locomote",
        )

        assert asked == [("hold", None)]
        assert record["saved"] == [(2, stance.model_stem, "initialize_next_stage")]
        assert [v["stage_id"] for v in record["verdicts"]] == ["locomote"]
        assert record["parent_run_ids"] == [(2, "trunk-run-id")]
        assert [a.stage_id for _, a in record["ancestors"]] == ["hold"]
        not_reused = [r for r in caplog.records if r.message.startswith("Not reusing")]
        assert len(not_reused) == 1 and not_reused[0].levelno == logging.INFO
        assert not_reused[0].message.startswith("Not reusing 'locomote'")
        assert "it is this run's target" in not_reused[0].message
        [manager] = record["managers"]
        assert manager.current_stage == 2

    def test_target_the_leaf_label_is_the_default_and_a_stage_id_or_legacy_number_resolves_like_its_label(
        self, tmp_path, monkeypatch, caplog
    ):
        """The fixture leaf's label, ``"behavior"`` (the deliverable's id) and ``3`` (its legacy number)
        each walk exactly what the default walks; ``"locomote"``, the locomote node's label and, since decision D-D82,
        its id alike, and ``2`` walk exactly the same chain.  The record projections compare with run directories
        factored out."""
        from environments.shared.stage_manifest import load_stage_manifest

        walks = {}
        for name, target in (
            ("default", None),
            ("leaf", LADDER_LEAF_LABEL),
            ("behavior", "behavior"),
            ("three", 3),
        ):
            run_dir = tmp_path / name
            record = self._run(
                VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target
            )
            walks[name] = self._walk(record, run_dir)
        assert walks["leaf"] == walks["behavior"] == walks["three"] == walks["default"]
        assert [stage for stage, _, _ in walks["default"]["saved"]] == [1, 2, 3]
        banners = [r.message for r in caplog.records if r.message.startswith("Starting automated")]
        assert len(banners) == 4 and all(
            b.endswith("(target 'behavior', its chain in manifest order): hold -> locomote -> behavior")
            for b in banners
        )
        assert not [r for r in caplog.records if r.message.startswith("Skipping advancing stage")]

        caplog.clear()
        # The label as the manifest declares it, the stage id and the legacy number (one name for the first two
        # since decision D-D82).
        label = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).by_id("locomote").recipe
        assert label == "locomote"
        for name, target in (("label", label), ("id", "locomote"), ("two", 2)):
            run_dir = tmp_path / name
            record = self._run(
                VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target
            )
            walks[name] = self._walk(record, run_dir)
        assert walks["id"] == walks["two"] == walks["label"]
        assert [stage for stage, _, _ in walks["label"]["saved"]] == [1, 2]
        assert len([r for r in caplog.records if r.message.startswith("Skipping advancing stage 'behavior'")]) == 3

    def test_target_stance_on_the_tyrannosaurus_rex_walks_stance_alone_like_its_legacy_number(
        self, tmp_path, monkeypatch, caplog
    ):
        """Decisions D-D35, D-D38 and D-D82: ``hold`` is the hold node's id and its recipe label on every
        model, the T-Rex included (D-D35 made the label, then ``stand``, the node there, D-D38 renamed it
        ``stance`` and D-D82 ``hold``; before D-D35 this run was refused), so ``target="hold"`` walks exactly what
        ``1`` walks: hold alone, the manager never advanced."""
        walks = {}
        for name, target in (("hold", "hold"), ("one", 1)):
            run_dir = tmp_path / name
            record = self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target)
            walks[name] = self._walk(record, run_dir)
            assert [v["stage_id"] for v in record["verdicts"]] == ["hold"]
            assert sorted(p.name for p in run_dir.iterdir() if p.is_dir()) == ["01_hold"]
        assert walks["hold"] == walks["one"]
        assert [stage for stage, _, _ in walks["hold"]["saved"]] == [1]

    def test_target_stand_raises_naming_stance_before_any_directory_is_written(self, tmp_path, monkeypatch, caplog):
        """Decisions D-D38 and D-D82: ``stand``, the label of the stage now named ``hold`` until D-D38, is retired,
        not an alias: ``target="stand"`` raises the one-hop pointer to ``hold``, with its history through
        ``stance``, and leaves no footprint."""
        run_dir = tmp_path / "fresh-run"
        with pytest.raises(ValueError) as excinfo:
            self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, output_dir=run_dir, target="stand")
        assert str(excinfo.value) == (
            "target 'stand' does not name a behavior of tyrannosaurus_rex/anatomical: "
            "tyrannosaurus_rex/anatomical has no behavior 'stand': "
            "'stand' was renamed to 'stance' (decision D-D38) and 'stance' to 'hold' (decision D-D82); use 'hold'"
        )
        assert not run_dir.exists()

    @pytest.mark.parametrize("target", ["recover"])
    def test_a_target_whose_chain_runs_through_a_non_advancing_stage_raises_before_any_directory_is_written(
        self, tmp_path, monkeypatch, caplog, target
    ):
        """On T-Rex ``recover`` is the label of the recover node (its only deliverable, decision D-D35) and, since
        decision D-D82, its id, so the label and the id are one target (``recovery``, the id until then, is
        refused: test_a_target_named_by_a_d_d82_retired_name_raises_its_pointer_before_any_directory_is_written);
        its chain is hold -> recover, which the integer-keyed manager cannot judge.
        The ValueError names the offending node, the advancing ids and the notebook's BEHAVIOR knob,
        and the run directory does not exist afterwards."""
        run_dir = tmp_path / "fresh-run"

        with pytest.raises(ValueError) as excinfo:
            self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target)

        message = str(excinfo.value)
        assert message.startswith(
            f"target {target!r} resolves to 'recover', whose chain ['hold', 'recover'] runs through"
        )
        assert "the non-advancing stage(s) ['recover']" in message
        assert "advancing stages ['hold', 'locomote', 'behavior']" in message
        assert f"notebook's BEHAVIOR knob (BEHAVIOR = {target!r})" in message
        assert not run_dir.exists()

    @pytest.mark.parametrize(
        ("target", "pointer"),
        [
            ("stance", "'stance' was renamed to 'hold' (decision D-D82); use 'hold'"),
            ("walk", "'walk' was renamed to 'locomote' (decision D-D82); use 'locomote'"),
            ("locomotion", "'locomotion' was renamed to 'locomote' (decision D-D82); use 'locomote'"),
            ("recovery", "'recovery' was renamed to 'recover' (decision D-D82); use 'recover'"),
        ],
        ids=["stance", "walk", "locomotion", "recovery"],
    )
    def test_a_target_named_by_a_d_d82_retired_name_raises_its_pointer_before_any_directory_is_written(
        self, tmp_path, monkeypatch, caplog, target, pointer
    ):
        """Decision D-D82: a retired recipe label (``stance``, ``walk``) or stage id (``stance``, ``locomotion``,
        ``recovery``) is no alias: on the T-Rex, which has every node they named, each target raises its one-hop
        pointer and leaves no footprint."""
        run_dir = tmp_path / "fresh-run"
        with pytest.raises(ValueError) as excinfo:
            self._run(TYRANNOSAURUS_REX, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target)
        assert str(excinfo.value) == (
            f"target {target!r} does not name a behavior of tyrannosaurus_rex/anatomical: "
            f"tyrannosaurus_rex/anatomical has no behavior {target!r}: {pointer}"
        )
        assert not run_dir.exists()

    def _run_with_behavior_edge_on_stance(self, tmp_path, monkeypatch, caplog, **run_kwargs):
        """The velociraptor curriculum with behavior's edge retargeted at hold, leaving locomote —
        still advancing, still numbered 2 — off the leaf's chain.  The loader accepts it: legacy numbers
        pin ids and order, not the edges between advancing nodes."""
        import shutil

        from environments.shared import config as config_module
        from environments.shared import stage_manifest

        configs = tmp_path / "configs"
        shutil.copytree(
            VELOCIRAPTOR_MONGOLIENSIS.path(stage_manifest._CONFIGS_DIR), VELOCIRAPTOR_MONGOLIENSIS.path(configs)
        )
        manifest_path = VELOCIRAPTOR_MONGOLIENSIS.path(configs) / "stages.toml"
        text = manifest_path.read_text(encoding="utf-8")
        assert text.count('warm_start_from = "locomote"') == 1
        manifest_path.write_text(text.replace('warm_start_from = "locomote"', 'warm_start_from = "hold"'))
        monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", configs)
        monkeypatch.setattr(config_module, "_CONFIGS_DIR", configs)
        return self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, **run_kwargs)

    @pytest.mark.parametrize("target", [LADDER_LEAF_LABEL, "behavior", 3])
    def test_a_target_whose_chain_skips_a_ladder_stage_raises_before_any_directory_is_written(
        self, tmp_path, monkeypatch, caplog, target
    ):
        """An explicit target's chain must be a PREFIX of the advancing ladder, not merely all-advancing:
        with behavior's edge on hold, the leaf's chain is hold -> behavior and the manager — advanced
        once after hold, so at stage 2 of 3 — would judge behavior against locomote's thresholds.
        Refused naming the skipped stage, the ladder and the notebook, with no run directory."""
        run_dir = tmp_path / "fresh-run"

        with pytest.raises(ValueError) as excinfo:
            self._run_with_behavior_edge_on_stance(tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target)

        message = str(excinfo.value)
        assert message.startswith(f"target {target!r} resolves to 'behavior', whose chain ['hold', 'behavior'] skips")
        assert "the advancing stage(s) ['locomote'] below it on the ladder ['hold', 'locomote', 'behavior']" in message
        assert "judge the node after the gap against the skipped stage's thresholds" in message
        expected_behavior = target if isinstance(target, str) else "behavior"
        assert f"notebook's BEHAVIOR knob (BEHAVIOR = {expected_behavior!r})" in message
        assert not run_dir.exists()

    def test_the_default_target_still_walks_the_whole_ladder_over_an_off_ladder_edge(
        self, tmp_path, monkeypatch, caplog
    ):
        """``target=None`` is the ladder itself and is not validated as a chain (the walk before D-A24,
        bit for bit): with behavior's edge on hold every ladder node is still walked in order and
        behavior warm-starts from hold's handoff along its declared edge."""
        record = self._run_with_behavior_edge_on_stance(tmp_path, monkeypatch, caplog)

        assert [stage for stage, _, _ in record["saved"]] == [1, 2, 3]
        assert record["parents"] == [None, "hold", "hold"]
        assert record["loads"][2] == str(tmp_path / "01_hold" / "models" / "stage1_final")

    @pytest.mark.parametrize(
        ("target", "match"),
        [
            (
                "fly",
                "target 'fly' does not name a behavior of velociraptor_mongoliensis/anatomical: velociraptor_mongoliensis/anatomical has no behavior 'fly'; recipe labels: \\['hold', 'locomote', 'sprint'\\], deliverable ids: \\['hold', 'locomote', 'behavior'\\]",
            ),
            (
                7,
                "target 7 does not name a behavior of velociraptor_mongoliensis/anatomical: velociraptor_mongoliensis/anatomical has no stage with legacy number 7",
            ),
        ],
    )
    def test_an_unknown_target_raises_listing_the_labels(self, tmp_path, monkeypatch, caplog, target, match):
        """An unknown label lists the recipe labels and deliverable ids; an unknown legacy number
        says so; neither leaves a footprint."""
        run_dir = tmp_path / "fresh-run"
        with pytest.raises(ValueError, match=match):
            self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, output_dir=run_dir, target=target)
        assert not run_dir.exists()

    def test_retrain_from_outside_the_targets_chain_raises_before_any_directory_is_written(
        self, tmp_path, monkeypatch, caplog
    ):
        """``retrain_from="behavior"`` with ``target="locomote"`` names an advancing node the run never
        walks: refused naming the chain, before the run directory exists."""
        run_dir = tmp_path / "fresh-run"
        with pytest.raises(ValueError) as excinfo:
            self._run(
                VELOCIRAPTOR_MONGOLIENSIS,
                tmp_path,
                monkeypatch,
                caplog,
                trunk_from=tmp_path / "trunk",
                retrain_from="behavior",
                target="locomote",
                output_dir=run_dir,
            )
        assert str(excinfo.value) == (
            "retrain_from 'behavior' names 'behavior', which is not on the chain this run walks to its target "
            "'locomote': ['hold', 'locomote']; it must name one of those"
        )
        assert not run_dir.exists()

    def test_an_occupied_stage_directory_is_refused_before_it_is_written(self, tmp_path, monkeypatch, caplog):
        """Decision D-A20: the curriculum has no resume mode, so an ``output_dir`` whose stage
        directory already records a stage (here a judged ``02_locomote``) is refused when the walk
        reaches it — after hold trained, before locomote's config or models directory is
        written — and the message names the directory, the file and both ways forward."""
        from environments.shared.config import StageDirectoryOccupiedError

        occupied = tmp_path / "02_locomote"
        occupied.mkdir()
        (occupied / "gate_verdict.json").write_text("{}")

        with pytest.raises(StageDirectoryOccupiedError, match="gate_verdict.json") as excinfo:
            self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog)

        message = str(excinfo.value)
        assert str(occupied) in message and "--output-dir" in message and "resume_same_stage" in message
        assert not (occupied / "models").exists()
        assert not (occupied / "stage_config.json").exists()
        # Hold, whose directory was fresh, was walked (its models directory is the loop's own
        # mkdir); the refusal stopped the run there, before anything of locomote's.
        assert (tmp_path / "01_hold" / "models").is_dir()
        assert not (tmp_path / "03_behavior").exists()

    def _reuse_stance(self, tmp_path, monkeypatch, caplog, ancestor):
        """Walk velociraptor with a trunk whose rule certifies hold only; returns the record."""
        from environments.shared.ancestors import AncestorReuseError

        def find_ancestor(run_dir, *, entry, **kwargs):
            if entry.id == "hold":
                return ancestor
            raise AncestorReuseError(f"{entry.id}: not in the trunk")

        return self._run(
            VELOCIRAPTOR_MONGOLIENSIS,
            tmp_path,
            monkeypatch,
            caplog,
            trunk_from=tmp_path / "trunk-run",
            find_ancestor=find_ancestor,
        )

    @staticmethod
    def _ignored_edit_warnings(caplog):
        return [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "ignores this run's hyperparameter edit" in r.message
        ]

    def test_reuse_warns_naming_the_keys_of_an_ignored_hyperparameter_edit(self, tmp_path, monkeypatch, caplog):
        """Decision D-A21: reuse carries the ancestor's recorded recipe.  When this run's algorithm
        block or shaping keys differ from the ancestor's ``stage_config.json`` the loop warns — naming
        the node, the ancestor's run, every differing dotted key, and ``--retrain-from`` as the way to
        train it here — and still reuses (an ignored edit is a warning, never a refusal)."""
        ancestor = self._certified_ancestor(
            tmp_path / "trunk-run",
            edits={"ppo_kwargs": {"learning_rate": 1e-5}, "curriculum_kwargs": {"warmup_timesteps": 1}},
        )

        record = self._reuse_stance(tmp_path, monkeypatch, caplog, ancestor)

        warnings = self._ignored_edit_warnings(caplog)
        assert len(warnings) == 1
        message = warnings[0].message
        assert "'hold'" in message and "trunk-run-id" in message
        assert "ppo.learning_rate, shaping.warmup_timesteps" in message
        assert "--retrain-from hold" in message
        # Reused all the same: hold was not trained, locomote and the leaf were.
        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert [a.stage_id for _, a in record["ancestors"]] == ["hold"]

    def test_reuse_is_silent_when_the_ancestor_recorded_the_same_recipe(self, tmp_path, monkeypatch, caplog):
        """The digest agrees when nothing in the algorithm block or shaping keys changed, so the
        warning stays silent — the common case must not nag."""
        ancestor = self._certified_ancestor(tmp_path / "trunk-run")

        record = self._reuse_stance(tmp_path, monkeypatch, caplog, ancestor)

        assert self._ignored_edit_warnings(caplog) == []
        assert [stage for stage, _, _ in record["saved"]] == [2, 3]

    def test_an_ancestor_without_a_readable_config_is_reported_not_trusted(self, tmp_path, monkeypatch, caplog):
        """An ancestor whose ``stage_config.json`` cannot be read is never assumed to match: the
        warning names ``<unreadable stage_config.json>`` in place of the keys."""
        ancestor = self._certified_ancestor(tmp_path / "trunk-run", record_config=False)

        self._reuse_stance(tmp_path, monkeypatch, caplog, ancestor)

        warnings = self._ignored_edit_warnings(caplog)
        assert len(warnings) == 1 and "<unreadable stage_config.json>" in warnings[0].message

    def test_a_node_entering_on_a_stance_whose_probe_warns_still_trains_and_logs_it(
        self, tmp_path, monkeypatch, caplog
    ):
        """The maintainer's decision of 2026-10-11 at the command line: the child of a reused hold
        whose heading probe falls on a whole-scene row is trained as before, with the warning logged
        where the node enters on it (``record_ancestor``, stubbed here, logs its own line for the
        reuse).  The probe is read for any species that has one; the ancestor here is a velociraptor
        hold recorded before 2026-11-06 moved the species to the six-heading certificate, under v2 with the
        probe declared, as the recorded config (not the checkout's) decides."""
        ancestor = self._certified_ancestor(tmp_path / "trunk-run", edits=_PRE_2026_11_06_PROBED_STANCE)
        _write_heading_probe(ancestor.stage_dir, yaw_deg=-45.0, policy_fraction=0.0)

        record = self._reuse_stance(tmp_path, monkeypatch, caplog, ancestor)

        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert record["loads"][0] == ancestor.model_stem
        (warning,) = [r for r in caplog.records if "heading probe warns" in r.message]
        assert warning.levelno == logging.WARNING
        assert warning.message.startswith(f"Stage locomote enters on the handoff of {ancestor.stage_dir}")
        assert "-45 deg 0.00 (statue 1.00)" in warning.message

    def test_a_node_entering_on_a_stance_whose_probe_stands_logs_nothing(self, tmp_path, monkeypatch, caplog):
        ancestor = self._certified_ancestor(tmp_path / "trunk-run", edits=_PRE_2026_11_06_PROBED_STANCE)
        _write_heading_probe(ancestor.stage_dir, yaw_deg=-45.0, policy_fraction=1.0)

        record = self._reuse_stance(tmp_path, monkeypatch, caplog, ancestor)

        assert [stage for stage, _, _ in record["saved"]] == [2, 3]
        assert not [r for r in caplog.records if "heading probe" in r.message]

    def test_the_label_reaches_every_trained_nodes_config(self, tmp_path, monkeypatch, caplog):
        """Decision D-A21: ``label`` is handed to ``save_stage_config`` for every trained node;
        without a label the config gets ``None`` (nothing recorded)."""
        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path, monkeypatch, caplog, label="lr-sweep-a")
        assert record["labels"] == [(1, "lr-sweep-a"), (2, "lr-sweep-a"), (3, "lr-sweep-a")]

        record = self._run(VELOCIRAPTOR_MONGOLIENSIS, tmp_path / "unlabelled", monkeypatch, caplog)
        assert record["labels"] == [(1, None), (2, None), (3, None)]


class TestTrainRecordsTheLabel:
    """Decision D-A21 at the single-stage launch path: ``train(..., label=...)`` hands the label to
    ``prepare_stage_config`` (which records it beside the digest) exactly as given."""

    class ConfigReached(RuntimeError):
        pass

    def _save_config_kwargs(self, tmp_path, monkeypatch, **train_kwargs):
        from environments.shared import config as config_module
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages

        captured = {}

        def save_config(*args, **kwargs):
            captured.update(kwargs)
            raise self.ConfigReached()

        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: SimpleNamespace(to_dict=dict))
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})
        monkeypatch.setattr(config_module, "prepare_stage_config", save_config)
        with pytest.raises(self.ConfigReached):
            train_base.train(
                SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
                load_all_stages(VELOCIRAPTOR_MONGOLIENSIS),
                1,
                total_timesteps=1,
                output_dir=str(tmp_path / "run"),
                use_tensorboard=False,
                verbose=0,
                **train_kwargs,
            )
        return captured

    def test_the_label_is_passed_through_and_defaults_to_none(self, tmp_path, monkeypatch):
        assert self._save_config_kwargs(tmp_path, monkeypatch, label="lr-sweep-a")["label"] == "lr-sweep-a"
        assert self._save_config_kwargs(tmp_path, monkeypatch)["label"] is None

    def test_the_parent_run_id_is_passed_through_and_defaults_to_none(self, tmp_path, monkeypatch):
        """The notebook names the run a reused certified ancestor came from (consolidation PR-14c)."""
        recorded = self._save_config_kwargs(tmp_path, monkeypatch, parent_run_id="20260901_120000")
        assert recorded["parent_run_id"] == "20260901_120000"
        assert self._save_config_kwargs(tmp_path, monkeypatch)["parent_run_id"] is None


class TestTrainDerivesTheTaskThroughTheStageHelper:
    """Cleanup CU-8a at the single-stage launch path: ``train()`` records the task fingerprint
    ``task_fingerprint.stage_task_fingerprint`` derives from the stage's in-memory config (CLI
    overrides applied) and its local plant identity, the one derivation the reuse rule compares."""

    class ConfigReached(RuntimeError):
        pass

    def test_the_recorded_fingerprint_is_the_helpers(self, tmp_path, monkeypatch):
        from environments.shared import config as config_module
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages

        identity = SimpleNamespace(to_dict=lambda: {"physics_sha256": "sha256:plant"})
        stage_configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        stage_configs[1]["env_kwargs"] = {**stage_configs[1].get("env_kwargs", {}), "alive_bonus": 0.25}
        real_helper = task_fingerprint.stage_task_fingerprint
        helper_calls: list = []
        derived: list = []
        saved: dict = {}

        def helper(*args, **kwargs):
            helper_calls.append((args, kwargs))
            return real_helper(*args, **kwargs)

        def derive(**kwargs):
            derived.append(kwargs)
            return {"task_sha256": "sha256:" + "d" * 64}

        def save_config(*args, **kwargs):
            saved.update(kwargs)
            raise self.ConfigReached()

        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: identity)
        monkeypatch.setattr(task_fingerprint, "stage_task_fingerprint", helper)
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", derive)
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})
        monkeypatch.setattr(config_module, "prepare_stage_config", save_config)
        with pytest.raises(self.ConfigReached):
            train_base.train(
                SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
                stage_configs,
                1,
                total_timesteps=1,
                output_dir=str(tmp_path / "run"),
                use_tensorboard=False,
                verbose=0,
            )

        ((args, kwargs),) = helper_calls
        assert args == (VELOCIRAPTOR_MONGOLIENSIS, 1)
        assert set(kwargs) == {"stage_config", "plant_identity"}
        assert kwargs["stage_config"] is stage_configs[1] and kwargs["plant_identity"] is identity
        assert derived == [
            {
                "model_id": VELOCIRAPTOR_MONGOLIENSIS,
                "stage": 1,
                "backend": "stable-baselines3",
                "env_kwargs": stage_configs[1]["env_kwargs"],
                "plant_identity": {"physics_sha256": "sha256:plant"},
            }
        ]
        assert saved["task_fingerprint"] == {"task_sha256": "sha256:" + "d" * 64}
        assert saved["plant_identity"] is identity


class TestTrainRefusesAnUndeclaredParent:
    """Invariant 4 at the launch path: train() checks the recorded parent stage against the
    manifest edge before it creates a directory, writes a config, or imports SB3."""

    @staticmethod
    def _checkpoint(path, stage, *, model_id=TYRANNOSAURUS_REX):
        import zipfile

        from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE, compute_task_fingerprint

        task = compute_task_fingerprint(
            model_id=model_id,
            stage=stage,
            backend="stable-baselines3",
            env_kwargs={},
            plant_identity=None,
            perturbation_manifest=None,
        )
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("data", json.dumps({MODEL_TASK_ATTRIBUTE: task}))
        return path

    def _train(self, tmp_path, monkeypatch, *, parent_stage, child_stage, parent_stem=None):
        """*parent_stem*, when given, is the checkpoint stem to load (``<stage_dir>/models/<name>`` for a handoff)."""
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages

        class SB3Reached(RuntimeError):
            """The check passed: train() went on to import the backend."""

        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: SimpleNamespace(to_dict=dict))
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr(
            "environments.shared.policy_loading._ensure_sb3", lambda: (_ for _ in ()).throw(SB3Reached())
        )
        if parent_stem is None:
            parent = self._checkpoint(tmp_path / "parent.zip", parent_stage)
        else:
            self._checkpoint(Path(f"{parent_stem}.zip"), parent_stage)
            parent = parent_stem
        output_dir = tmp_path / "out"
        output_dir.mkdir(exist_ok=True)
        try:
            train_base.train(
                SimpleNamespace(model_id=TYRANNOSAURUS_REX, env_class=object),
                load_all_stages(TYRANNOSAURUS_REX),
                child_stage,
                total_timesteps=1,
                load_path=str(parent),
                task_load_mode="initialize_next_stage",
                output_dir=str(output_dir),
                use_tensorboard=False,
                verbose=0,
            )
        except SB3Reached:
            return "passed-the-check", output_dir
        return "returned", output_dir

    def test_the_declared_parent_is_accepted_and_nothing_else_is(self, tmp_path, monkeypatch):
        from environments.shared.task_fingerprint import TaskFingerprintError

        outcome, output_dir = self._train(tmp_path, monkeypatch, parent_stage=1, child_stage=2)
        assert outcome == "passed-the-check"

        with pytest.raises(TaskFingerprintError, match="declares warm_start_from"):
            self._train(tmp_path, monkeypatch, parent_stage=3, child_stage=2)
        # Refused before a stage directory, a config or an environment existed.
        assert not any(output_dir.iterdir())

    def test_a_parent_whose_heading_probe_warns_is_loaded_with_a_warning(self, tmp_path, monkeypatch, caplog):
        """The maintainer's decision of 2026-10-11: the handoff of a hold whose whole-scene heading-probe
        row is under 0.95 is logged, never refused, and the child goes on to train."""
        stance_dir = self._stance_dir_whose_probe_warns(tmp_path, policy_fraction=0.125)

        with caplog.at_level(logging.WARNING, logger="environments.shared.train_base"):
            outcome, _ = self._train(
                tmp_path,
                monkeypatch,
                parent_stage=1,
                child_stage="recover",
                parent_stem=stance_dir / "models" / "robust_best_model",
            )

        assert outcome == "passed-the-check"
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning.message.startswith(
            f"Stage recover enters on the handoff of {stance_dir}, whose heading probe warns: the policy's "
            "full-horizon fraction is below 0.95"
        )
        assert "+90 deg 0.12 (statue 1.00)" in warning.message

    @pytest.mark.parametrize("certificate", ["failing", "missing"])
    def test_a_certificate_parent_that_is_not_certified_is_loaded_with_a_warning(
        self, tmp_path, monkeypatch, caplog, certificate
    ):
        """D-D32: the manual load reads no verdict, so a parent that declares the six-heading certificate is
        handed on with a warning unless its certificate re-derives to a pass -- never silently."""
        from environments.shared.reporting.stance_report import write_stance_heading_report

        from .stance_heading_helpers import HEADING_CURRICULUM, seed52_like_report
        from .stance_v2_helpers import stage_record

        stance_dir = tmp_path / "run" / "01_hold"
        stage_record(stance_dir, HEADING_CURRICULUM)
        # Also writes the robust_best_model handoff pair; no handoff choice, which the stage's pair (rewritten by the
        # load below) would make stale: the manual load reads no choice either way.
        report = seed52_like_report(stance_dir, choose=False)
        if certificate == "failing":
            write_stance_heading_report(stance_dir, report)

        with caplog.at_level(logging.WARNING, logger="environments.shared.train_base"):
            outcome, _ = self._train(
                tmp_path,
                monkeypatch,
                parent_stage=1,
                child_stage="recover",
                parent_stem=stance_dir / "models" / "robust_best_model",
            )

        assert outcome == "passed-the-check"
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning.message.startswith(
            f"Stage recover enters on the handoff of {stance_dir}, whose heading probe warns: "
            f"{stance_dir / 'hold_heading_report.json'} "
            + (
                "does not re-derive to a passing certificate"
                if certificate == "failing"
                else "is missing although the stage declares the six-heading certificate"
            )
        )
        assert warning.message.endswith("heading robustness is uncertified (hold_quality_heading/v1, D-D32)")

    @staticmethod
    def _stance_dir_whose_probe_warns(tmp_path, *, policy_fraction=0.0):
        """``run/01_hold`` with a heading probe the policy falls on and a ``robust_best_model`` handoff pair."""
        stance_dir = tmp_path / "run" / "01_hold"
        (stance_dir / "models").mkdir(parents=True)
        _write_heading_probe(stance_dir, yaw_deg=90.0, policy_fraction=policy_fraction)
        (stance_dir / "models" / "robust_best_model_vecnorm.pkl").write_bytes(b"")
        return stance_dir

    @pytest.mark.parametrize(
        "relative_stem", ["models/hold_final", "checkpoints/robust_best_model"], ids=["not-the-handoff", "no-models"]
    )
    def test_a_checkpoint_other_than_the_stage_handoff_is_not_probed(
        self, tmp_path, monkeypatch, caplog, relative_stem
    ):
        """The probe describes the handoff it rolled (``select_handoff_checkpoint``): another checkpoint of
        the stage, or one outside a ``models/`` directory, is loaded without the probe's warning."""
        stance_dir = self._stance_dir_whose_probe_warns(tmp_path)
        self._checkpoint(stance_dir / "models" / "robust_best_model.zip", 1)
        parent_stem = stance_dir / relative_stem
        parent_stem.parent.mkdir(exist_ok=True)

        with caplog.at_level(logging.WARNING, logger="environments.shared.train_base"):
            outcome, _ = self._train(
                tmp_path, monkeypatch, parent_stage=1, child_stage="recover", parent_stem=parent_stem
            )

        assert outcome == "passed-the-check"
        assert not [r for r in caplog.records if "heading probe" in r.message]

    def test_a_root_refuses_a_foreign_parent_but_accepts_itself(self, tmp_path, monkeypatch):
        from environments.shared.task_fingerprint import TaskFingerprintError

        outcome, _ = self._train(tmp_path, monkeypatch, parent_stage=1, child_stage=1)
        assert outcome == "passed-the-check"
        with pytest.raises(TaskFingerprintError, match="is a root node"):
            self._train(tmp_path, monkeypatch, parent_stage=2, child_stage=1)

    def test_a_same_stage_resume_is_not_checked_against_the_edge(self, tmp_path, monkeypatch):
        """resume_same_stage is judged by the exact task hash later, never by the edge here."""
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages

        calls = []
        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: SimpleNamespace(to_dict=dict))
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr(task_fingerprint, "validate_declared_parent", lambda *a, **k: calls.append(k))
        monkeypatch.setattr(
            "environments.shared.policy_loading._ensure_sb3", lambda: (_ for _ in ()).throw(KeyboardInterrupt())
        )
        parent = self._checkpoint(tmp_path / "parent.zip", 2)
        monkeypatch.setattr(
            task_fingerprint,
            "derive_stage_task_fingerprint",
            lambda **kw: task_fingerprint.read_checkpoint_task_fingerprint(parent),
        )
        with pytest.raises(KeyboardInterrupt):
            train_base.train(
                SimpleNamespace(model_id=TYRANNOSAURUS_REX, env_class=object),
                load_all_stages(TYRANNOSAURUS_REX),
                2,
                total_timesteps=1,
                load_path=str(parent),
                task_load_mode="resume_same_stage",
                output_dir=str(tmp_path),
                use_tensorboard=False,
                verbose=0,
            )
        assert calls == []


class TestTrainRefusesAnOccupiedStageDirectory:
    """Decision D-A20 at the launch path: train() refuses to write into a stage directory that
    already records a stage (``stage_config.json`` or ``gate_verdict.json``) unless the load is an
    explicit same-stage resume of an unjudged stage — checked after the directory is resolved and
    before its config, models directory or any environment is written (the judged case:
    ``test_write_guards.py``)."""

    class ConfigReached(RuntimeError):
        """The guard passed: train() went on to write the stage config."""

    def _train(self, tmp_path, monkeypatch, *, output_dir, load_path=None, task_load_mode="resume_same_stage"):
        from environments.shared import config as config_module
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages

        def save_config(*args, **kwargs):
            raise self.ConfigReached()

        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: SimpleNamespace(to_dict=dict))
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        # The declared-parent check (pinned above) runs first and reads the checkpoint; the guard
        # under test is what happens once a load has passed it.
        monkeypatch.setattr(task_fingerprint, "validate_recorded_task", lambda *a, **k: None)
        monkeypatch.setattr(task_fingerprint, "validate_declared_parent", lambda *a, **k: None)
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})
        monkeypatch.setattr(config_module, "prepare_stage_config", save_config)
        try:
            train_base.train(
                SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
                load_all_stages(VELOCIRAPTOR_MONGOLIENSIS),
                1,
                total_timesteps=1,
                load_path=load_path,
                task_load_mode=task_load_mode,
                output_dir=str(output_dir),
                use_tensorboard=False,
                verbose=0,
            )
        except self.ConfigReached:
            return "passed-the-guard"
        return "returned"

    @pytest.mark.parametrize("occupancy_file", ["stage_config.json", "gate_verdict.json"])
    def test_a_recorded_stage_is_refused_from_scratch_and_from_a_parent(self, tmp_path, monkeypatch, occupancy_file):
        from environments.shared.config import StageDirectoryOccupiedError

        occupied = tmp_path / "old-run"
        occupied.mkdir()
        (occupied / occupancy_file).write_text("{}")

        # From scratch: the CLI's default resume_same_stage without --load is not a resume.
        with pytest.raises(StageDirectoryOccupiedError, match=occupancy_file) as excinfo:
            self._train(tmp_path, monkeypatch, output_dir=occupied)
        assert "--output-dir" in str(excinfo.value) and "--load-mode resume_same_stage" in str(excinfo.value)
        # Entering from a parent is a new variant, not a resume, whatever the checkpoint.
        with pytest.raises(StageDirectoryOccupiedError, match="initialize_next_stage"):
            self._train(
                tmp_path,
                monkeypatch,
                output_dir=occupied,
                load_path=str(tmp_path / "hold.zip"),
                task_load_mode="initialize_next_stage",
            )
        # Nothing was written into the refused directory.
        assert sorted(p.name for p in occupied.iterdir()) == [occupancy_file]

    def test_an_explicit_same_stage_resume_is_accepted(self, tmp_path, monkeypatch):
        # An interrupted, unjudged stage: a judged one is refused even to a resume (D-A20 as amended).
        occupied = tmp_path / "old-run"
        occupied.mkdir()
        (occupied / "stage_config.json").write_text("{}")

        outcome = self._train(
            tmp_path,
            monkeypatch,
            output_dir=occupied,
            load_path=str(occupied / "models" / "stage1_1000_steps.zip"),
            task_load_mode="resume_same_stage",
        )

        assert outcome == "passed-the-guard"

    def test_a_fresh_directory_is_never_refused(self, tmp_path, monkeypatch):
        assert self._train(tmp_path, monkeypatch, output_dir=tmp_path / "fresh") == "passed-the-guard"


class TestTrainResumeKeepsTheEdge:
    """A ``train --load <periodic> --load-mode resume_same_stage`` into a stage directory that
    entered from its parent re-saves ``stage_config.json`` through the real ``save_stage_config``
    and keeps the edge (``parent_checkpoint_sha256``, ``parent_run_id`` ...), recording the periodic
    checkpoint under ``RESUME_LINEAGE_KEYS`` — so a resumed node still chains for reuse (ancestors
    rule 4; BEHAVIOR_RECIPES_PLAN §4.7 branch 3). The notebook's ``train_stage`` trains through
    ``train`` itself (consolidation PR-14c), so its RESUME cell's re-save is this one."""

    class LearnReached(RuntimeError):
        """Interrupt immediately after the checkpoint and callbacks are ready."""

    @staticmethod
    def _zip(path):
        import zipfile

        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("data", json.dumps({}))
            archive.writestr("policy.pth", b"weights")
        return path

    def test_the_kept_edge_survives_the_resume_re_save(self, tmp_path, monkeypatch):
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import (
            LOAD_LINEAGE_KEYS,
            RESUME_LINEAGE_KEYS,
            load_all_stages,
            save_stage_config,
        )
        from environments.shared.result_bundle import sha256_file

        stage_configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        stage_dir = tmp_path / "run" / "02_locomote"
        parent = self._zip(tmp_path / "run" / "01_hold" / "models" / "hold_final.zip")
        save_stage_config(
            stage_dir,
            2,
            stage_configs[2],
            "PPO",
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            load_path=str(parent),
            load_mode="initialize_next_stage",
            parent_run_id="20260901_120000",
        )
        entered = json.loads((stage_dir / "stage_config.json").read_text())["run"]
        # The parent zip carries no task fingerprint, so parent_task_sha256 is (rightly) absent.
        edge = {key: entered[key] for key in LOAD_LINEAGE_KEYS if key in entered}
        assert set(edge) == {"load_path", "load_mode", "parent_checkpoint_sha256", "parent_run_id"}
        periodic = self._zip(stage_dir / "models" / "locomote_100_steps.zip")

        def learn_reached(*args, before_learn, **kwargs):
            before_learn()
            raise self.LearnReached()

        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: _plant_identity())
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr(task_fingerprint, "validate_recorded_task", lambda *a, **k: None)
        monkeypatch.setattr(task_fingerprint, "validate_declared_parent", lambda *a, **k: None)
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})
        monkeypatch.setattr(train_base, "_train_stage_body", learn_reached)
        with pytest.raises(self.LearnReached):
            train_base.train(
                SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
                stage_configs,
                2,
                total_timesteps=1,
                load_path=str(periodic),
                task_load_mode="resume_same_stage",
                output_dir=str(stage_dir),
                use_tensorboard=False,
                verbose=0,
            )

        resumed = json.loads((stage_dir / "stage_config.json").read_text())["run"]
        assert {key: resumed[key] for key in LOAD_LINEAGE_KEYS if key in resumed} == edge
        assert resumed["parent_checkpoint_sha256"] == sha256_file(parent)
        assert {key: resumed[key] for key in RESUME_LINEAGE_KEYS} == {
            "resume_load_path": str(periodic),
            "resume_checkpoint_sha256": sha256_file(periodic),
        }


class TestTrainSeedsRecordsDurationAndServesTheNotebook:
    """Decisions D-D11 and D-A15 at the single-stage launch path, and the two switches the notebook's
    ``train_stage`` passes (consolidation PR-14c): model construction is seeded; the duration from entry to
    the final save is recorded, accumulating on a same-stage resume into the same directory;
    ``report_metrics=False`` skips the ``metrics.json`` report (its only writer); and
    ``save_on_interrupt=False`` lets a KeyboardInterrupt from ``learn`` propagate before the final save."""

    def _run(self, tmp_path, monkeypatch, *, interrupt=False, ppo_seed=None, **train_kwargs):
        from environments.shared import task_fingerprint, train_base
        from environments.shared.config import load_all_stages, read_stage_duration

        self.record = record = {"alg_kwargs": [], "vecnorm_paths": [], "vecnorm_plants": [], "finals": [], "hpt": []}
        clock = [1000.0]

        def learn(**kwargs):
            clock[0] += 7.0  # the only time that passes
            if interrupt:
                raise KeyboardInterrupt

        model = MagicMock(num_timesteps=10)
        model.learn.side_effect = learn

        def create_or_load(sb3, algorithm, alg_kwargs, train_env, load_path, **kwargs):
            record["alg_kwargs"].append(dict(alg_kwargs))
            return model

        def save_final(model, train_env, model_dir, stage, *rest):
            (model_dir / "stage1_final.zip").write_bytes(b"final")
            record["finals"].append(model_dir / "stage1_final")
            return model_dir / "stage1_final"

        monkeypatch.setattr(train_base, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(task_fingerprint, "validate_recorded_task", lambda *a, **k: None)
        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: _plant_identity())
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {"CallbackList": list})
        monkeypatch.setattr(train_base, "create_vec_env", lambda *args, **kwargs: MagicMock())

        def load_vecnorm(*args, **kwargs):
            record["vecnorm_paths"].append(kwargs["vecnorm_path"])
            record["vecnorm_plants"].append(kwargs.get("plant_identity"))

        monkeypatch.setattr(train_base, "_load_vecnorm_into_envs", load_vecnorm)
        monkeypatch.setattr(train_base, "_create_or_load_model", create_or_load)
        monkeypatch.setattr(train_base, "_build_core_callbacks", lambda *args, **kwargs: ([], MagicMock(), None))
        monkeypatch.setattr(train_base, "_maybe_ent_coef_decay_callback", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_base, "_stage_entry_shaping_callbacks", lambda *args, **kwargs: [])
        monkeypatch.setattr(train_base, "_save_final_and_sync_tb", save_final)

        def report(*args, **kwargs):
            # What the stage directory records when the report starts; the report's own panels take time too.
            record["hpt"].append(read_stage_duration(args[4]))
            clock[0] += 100.0

        monkeypatch.setattr(train_base, "_report_hpt_metrics", report)
        stages = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        if ppo_seed is not None:
            stages[1]["ppo_kwargs"]["seed"] = ppo_seed  # what `--override ppo.seed=N` leaves in the config
        train_base.train(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
            stages,
            1,
            total_timesteps=10,
            seed=8675309,
            output_dir=str(tmp_path / "01_hold"),
            use_tensorboard=False,
            verbose=0,
            **train_kwargs,
        )
        return record

    def test_construction_is_seeded_and_the_duration_is_recorded_before_the_report(self, tmp_path, monkeypatch):
        from environments.shared.config import read_stage_duration

        record = self._run(tmp_path, monkeypatch)
        assert record["alg_kwargs"] == [ANY] and record["alg_kwargs"][0]["seed"] == 8675309
        assert record["hpt"] == [7.0], "recorded at the final save, before the report starts"
        assert read_stage_duration(tmp_path / "01_hold") == 7.0, "the report's time is not the stage's"
        assert record["vecnorm_paths"] == [None]

    def test_a_seed_the_algorithm_block_names_is_kept(self, tmp_path, monkeypatch):
        """``--override ppo.seed=N`` is recorded in the stage's algorithm block and seeds construction."""
        record = self._run(tmp_path, monkeypatch, ppo_seed=7)
        assert record["alg_kwargs"][0]["seed"] == 7

    def test_a_same_stage_resume_accumulates_the_recorded_duration(self, tmp_path, monkeypatch):
        from environments.shared.config import read_stage_duration

        self._run(tmp_path, monkeypatch)
        # A periodic checkpoint: a curated one (the final) is refused over the stage's records (2026-11-24).
        periodic = tmp_path / "01_hold" / "models" / "stage1_10_steps.zip"
        periodic.write_bytes(b"periodic")
        self._run(tmp_path, monkeypatch, load_path=str(periodic), task_load_mode="resume_same_stage")
        assert read_stage_duration(tmp_path / "01_hold") == 14.0

    def test_a_session_that_stops_before_its_final_save_keeps_the_earlier_sum(self, tmp_path, monkeypatch):
        from environments.shared.config import read_stage_duration

        self._run(tmp_path, monkeypatch)
        periodic = tmp_path / "01_hold" / "models" / "stage1_10_steps.zip"
        periodic.write_bytes(b"periodic")
        resume = {"load_path": str(periodic), "task_load_mode": "resume_same_stage"}
        with pytest.raises(KeyboardInterrupt):
            self._run(tmp_path, monkeypatch, interrupt=True, save_on_interrupt=False, **resume)
        assert read_stage_duration(tmp_path / "01_hold") == 7.0, "the re-saved config keeps the recorded sum"
        self._run(tmp_path, monkeypatch, **resume)
        assert read_stage_duration(tmp_path / "01_hold") == 14.0

    def test_the_notebook_skips_the_report_and_names_its_sidecar(self, tmp_path, monkeypatch):
        from environments.shared.config import read_stage_duration

        record = self._run(tmp_path, monkeypatch, report_metrics=False, vecnorm_path="stats.pkl")
        assert record["hpt"] == [] and record["finals"] and record["vecnorm_paths"] == ["stats.pkl"]
        # A named sidecar is still checked against the plant: never loaded with plant validation skipped.
        assert record["vecnorm_plants"] == [_plant_identity()]
        assert read_stage_duration(tmp_path / "01_hold") == 7.0, "the notebook's evaluation reads this record"

    def test_an_interrupt_propagates_before_the_final_save_when_asked(self, tmp_path, monkeypatch):
        from environments.shared.config import read_stage_duration

        with pytest.raises(KeyboardInterrupt):
            self._run(tmp_path / "notebook", monkeypatch, interrupt=True, save_on_interrupt=False)
        assert self.record["finals"] == [] and self.record["hpt"] == []
        assert read_stage_duration(tmp_path / "notebook" / "01_hold") is None
        # The CLI default: the interrupt is logged, then the stage is saved, recorded and reported.
        record = self._run(tmp_path / "cli", monkeypatch, interrupt=True)
        assert record["finals"] and record["hpt"] == [7.0]
        assert read_stage_duration(tmp_path / "cli" / "01_hold") == 7.0


class TestOneStageBody:
    """On the three-stage fixture ladder, as :class:`TestTrainCurriculumWalksTheManifest`. Cleanup CU-10b: ``train()`` and the CLI curriculum train each stage through one body,
    ``train_base._train_stage_body``, from the environments to the final save.

    The body builds the evaluation environment on ``eval_env_seed(seed)``; the caller's own callback (the
    curriculum's ``CurriculumCallback``) goes after entropy decay and before the stage-entry shaping; both
    environments come back open (``train()`` reports on them, the curriculum writes its verdict before closing
    them); a ``KeyboardInterrupt`` propagates unless the caller saves on one, and then it is returned; and the
    curriculum's ``curriculum_results.csv`` records the time ``learn()`` took, not the stage's.  Both paths seed
    model construction and record the stage's duration in its ``stage_config.json`` (decision D-D11).  Every
    collaborator is replaced at the seams the harnesses above use, with a clock that only moves where a test
    moves it."""

    SEED = 8675309

    @pytest.fixture(autouse=True)
    def _three_stage_ladder(self, tmp_path_factory, monkeypatch):
        install_three_stage_ladder(tmp_path_factory.mktemp("ladder_configs"), monkeypatch)

    def _patch(self, monkeypatch, *, interrupt=False):
        import inspect

        from environments.shared import curriculum as curriculum_module
        from environments.shared import plant_contract, result_bundle, task_fingerprint, train_base

        clock = [1000.0]
        self.record = record = {
            "bodies": [],
            "envs": [],
            "callbacks": [],
            "curriculum_kwargs": [],
            "events": [],
            "csv_durations": [],
            "vecnorm_loads": [],
            "seeds": [],
        }

        def learn(**kwargs):
            clock[0] += 7.0  # the time learn() takes
            record["events"].append("learn")
            if interrupt:
                raise KeyboardInterrupt

        model = MagicMock(num_timesteps=10)
        model.learn.side_effect = learn
        eval_callback = MagicMock(name="eval_callback", best_mean_reward=1.0)

        def create_vec_env(species_cfg, stage_configs, stage, n_envs, seed, *args, **kwargs):
            clock[0] += 50.0  # building an environment takes time outside learn()
            env = MagicMock(name=f"env_{n_envs}")
            env.close.side_effect = lambda: record["events"].append(("close", n_envs))
            record["envs"].append((n_envs, seed, env))
            return env

        def load_vecnorm(load_path, train_env, eval_env, **kwargs):
            record["vecnorm_loads"].append((load_path, kwargs.get("vecnorm_path")))

        def callback_list(callbacks):
            record["callbacks"].append(list(callbacks))
            return list(callbacks)

        def save_final(model, train_env, model_dir, stage, *rest):
            clock[0] += 100.0  # the final save takes time outside learn()
            record["events"].append("final save")
            # A child's stage config records its parent's checkpoint (hashed), so the zip exists.
            TestTrainRefusesAnUndeclaredParent._checkpoint(
                model_dir / "final.zip", stage, model_id=VELOCIRAPTOR_MONGOLIENSIS
            )
            return model_dir / "final"

        def curriculum_callback(**kwargs):
            record["curriculum_kwargs"].append(kwargs)
            return SimpleNamespace(name="curriculum", ready_to_advance=True)

        def write_verdict(stage_dir, **kwargs):
            record["events"].append("verdict")
            return stage_dir / "gate_verdict.json"

        def record_stage_result(*args, **kwargs):
            record["events"].append("csv")
            record["csv_durations"].append(kwargs["training_duration_seconds"])

        def report(*args, **kwargs):
            record["events"].append("report")

        def create_or_load_model(sb3, algorithm, alg_kwargs, *args, **kwargs):
            # The seed the model is built, or its warm start re-seeded, under (D-D11).
            record["seeds"].append(alg_kwargs.get("seed"))
            return model

        def body(*args, **kwargs):
            # Every argument the body runs with, defaults included.
            bound = inspect.signature(_train_stage_body).bind(*args, **kwargs)
            bound.apply_defaults()
            record["bodies"].append(bound.arguments)
            return _train_stage_body(*args, **kwargs)

        monkeypatch.setattr(train_base, "_train_stage_body", body)
        monkeypatch.setattr(train_base, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(task_fingerprint, "validate_recorded_task", lambda *a, **k: None)
        monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: _plant_identity())
        monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", lambda **kwargs: {})
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {"CallbackList": callback_list})
        monkeypatch.setattr(train_base, "create_vec_env", create_vec_env)
        monkeypatch.setattr(train_base, "_load_vecnorm_into_envs", load_vecnorm)
        monkeypatch.setattr(train_base, "_create_or_load_model", create_or_load_model)
        monkeypatch.setattr(
            train_base, "_build_core_callbacks", lambda *args, **kwargs: (["core"], eval_callback, None)
        )
        monkeypatch.setattr(train_base, "_maybe_ent_coef_decay_callback", lambda *args, **kwargs: "entropy decay")
        monkeypatch.setattr(train_base, "_stage_entry_shaping_callbacks", lambda *args, **kwargs: ["shaping"])
        monkeypatch.setattr(train_base, "_save_final_and_sync_tb", save_final)
        monkeypatch.setattr(train_base, "_report_hpt_metrics", report)
        monkeypatch.setattr(train_base, "_record_stage_result", record_stage_result)
        monkeypatch.setattr(result_bundle, "write_gate_verdict", write_verdict)
        monkeypatch.setattr(curriculum_module, "CurriculumCallback", curriculum_callback)
        # The velociraptor hold declares hold_quality_heading/v1 since the maintainer's decision of
        # 2026-11-06 (hold_quality/v2 from D-D25), which train_curriculum judges after the budget from the
        # floor-truth report on the handoff pair these stubs never write; it passes here as the stubbed
        # CurriculumCallback passes every other node (test_stance_heading_end_to_end.py judges the real
        # report path).
        monkeypatch.setattr(
            train_base,
            "_post_training_stance_verdict",
            lambda model_id, stage, config, **kwargs: (
                True,
                [],
                {"stage": stage, "gate_kind": config["curriculum_kwargs"].get("gate_kind"), "gate_passed": True},
            ),
        )
        monkeypatch.setattr(plant_contract, "write_plant_identity", lambda path, identity: None)
        return model, eval_callback

    def _train(self, tmp_path, monkeypatch, *, interrupt=False, **train_kwargs):
        from environments.shared import train_base
        from environments.shared.config import load_all_stages

        model, eval_callback = self._patch(monkeypatch, interrupt=interrupt)
        returned = train_base.train(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object),
            load_all_stages(VELOCIRAPTOR_MONGOLIENSIS),
            1,
            total_timesteps=10,
            seed=self.SEED,
            output_dir=str(tmp_path / "01_hold"),
            use_tensorboard=False,
            verbose=0,
            **train_kwargs,
        )
        assert returned is model
        return eval_callback

    def _curriculum(self, tmp_path, monkeypatch, *, interrupt=False, stage_configs=None):
        _, eval_callback = self._patch(monkeypatch, interrupt=interrupt)
        self._run_curriculum(tmp_path, stage_configs=stage_configs)
        return eval_callback

    def _run_curriculum(self, tmp_path, *, stage_configs=None):
        from environments.shared import train_base
        from environments.shared.config import load_all_stages

        train_base.train_curriculum(
            SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object, success_keys=["stub_success"]),
            load_all_stages(VELOCIRAPTOR_MONGOLIENSIS) if stage_configs is None else stage_configs,
            n_envs=1,
            seed=self.SEED,
            verbose=0,
            use_tensorboard=False,
            output_dir=str(tmp_path / "run"),
        )

    def test_eval_env_seed_is_the_seed_plus_1000(self):
        from environments.shared.train_base import eval_env_seed

        for seed in (0, 1, 42, self.SEED):
            assert eval_env_seed(seed) == seed + 1000

    def test_train_reaches_the_body_with_its_own_switches(self, tmp_path, monkeypatch):
        self._train(tmp_path, monkeypatch, vecnorm_path=None)
        (body,) = self.record["bodies"]
        assert body["announce"] is True and body["seed"] == self.SEED
        assert body["stage_callback"] is None and body["save_on_interrupt"] is True
        assert (body["task_load_mode"], body["load_path"], body["vecnorm_load_path"]) == (
            "resume_same_stage",
            None,
            None,
        )
        assert body["parent_id"] is None  # the hold root has no edge
        self._train(tmp_path / "notebook", monkeypatch, save_on_interrupt=False)
        assert self.record["bodies"][0]["save_on_interrupt"] is False

    def test_the_curriculum_reaches_the_body_for_every_node_it_trains(self, tmp_path, monkeypatch):
        from environments.shared.stage_manifest import load_stage_manifest, stage_dirname

        self._curriculum(tmp_path, monkeypatch)
        manifest = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS)
        bodies = self.record["bodies"]
        assert [body["parent_id"] for body in bodies] == [entry.warm_start_from for entry in manifest.advancing_stages]
        assert len(bodies) == 3
        for index, body in enumerate(bodies):
            assert body["announce"] is False and body["seed"] == self.SEED
            assert body["save_on_interrupt"] is True and body["task_load_mode"] == "initialize_next_stage"
            assert body["stage_callback"] is not None
            if index == 0:
                assert (body["load_path"], body["vecnorm_load_path"]) == (None, None)
            else:
                # The parent's handoff pair: the final pair, as no best pair is selected here.
                parent = manifest.advancing_stages[index - 1].reference
                parent_final = tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, parent) / "models" / "final"
                assert body["load_path"] == str(parent_final)
                assert body["vecnorm_load_path"] == f"{parent_final}_vecnorm.pkl"
        # The statistics load from the parent's sidecar itself, never through an explicit vecnorm_path.
        assert self.record["vecnorm_loads"] == [(body["vecnorm_load_path"], None) for body in bodies]

    def test_the_curriculum_checks_the_saved_parent_before_creating_the_child(self, tmp_path, monkeypatch):
        from environments.shared import train_base
        from environments.shared.stage_manifest import stage_dirname
        from environments.shared.task_fingerprint import TaskFingerprintError

        self._patch(monkeypatch)

        def save_wrong_stage(model, train_env, model_dir, stage, *rest):
            assert stage == 1
            TestTrainRefusesAnUndeclaredParent._checkpoint(
                model_dir / "final.zip", 2, model_id=VELOCIRAPTOR_MONGOLIENSIS
            )
            return model_dir / "final"

        monkeypatch.setattr(train_base, "_save_final_and_sync_tb", save_wrong_stage)
        with pytest.raises(TaskFingerprintError, match="must come from the node's declared parent"):
            self._run_curriculum(tmp_path)
        assert len(self.record["bodies"]) == 1
        assert not (tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 2)).exists()

    def test_the_default_interval_is_computed_for_each_stage_and_saved(self, tmp_path, monkeypatch):
        from environments.shared.config import load_all_stages

        configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        configs[1]["ppo_kwargs"]["n_steps"] = 512
        configs[1]["curriculum_kwargs"]["timesteps"] = 10
        configs[2]["curriculum_kwargs"]["timesteps"] = 300_000
        configs[3]["ppo_kwargs"]["n_steps"] = 512
        configs[3]["curriculum_kwargs"]["timesteps"] = 12_000
        self._curriculum(tmp_path, monkeypatch, stage_configs=configs)
        for body, callback, expected in zip(
            self.record["bodies"], self.record["curriculum_kwargs"], [512, 100_000, 12_000], strict=True
        ):
            assert body["eval_freq"] == callback["eval_freq"] == expected
            config = json.loads((body["log_path"] / "stage_config.json").read_text())
            assert config["run"]["eval_freq"] == expected

    def _curriculum_on_a_phase_root(self, tmp_path, monkeypatch, record):
        """The curriculum with the root's final checkpoint recording *record* as its critic phase (a root trained
        with ``[ppo] critic_phase``; no committed stage declares it, so the stub writes the record), and every
        ``_create_or_load_model`` call's keyword arguments kept.  Returns them and the manifest's advancing nodes."""
        import zipfile

        from environments.shared import train_base
        from environments.shared.critic_phase import CHECKPOINT_ATTRIBUTE
        from environments.shared.stage_manifest import load_stage_manifest, stage_dirname

        self._patch(monkeypatch)
        nodes = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).advancing_stages
        root_dir = stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, nodes[0].reference)
        stub_save, stub_load = train_base._save_final_and_sync_tb, train_base._create_or_load_model
        loads: list[dict] = []

        def save_final(model, train_env, model_dir, stage, *rest):
            stem = stub_save(model, train_env, model_dir, stage, *rest)
            if Path(model_dir).parent.name == root_dir:
                with zipfile.ZipFile(f"{stem}.zip") as archive:
                    data = json.loads(archive.read("data"))
                with zipfile.ZipFile(f"{stem}.zip", "w") as archive:
                    archive.writestr("data", json.dumps({**data, CHECKPOINT_ATTRIBUTE: record}))
                    archive.writestr("policy.pth", b"weights")
            return stem

        def create_or_load_model(*args, **kwargs):
            loads.append(kwargs)
            return stub_load(*args, **kwargs)

        monkeypatch.setattr(train_base, "_save_final_and_sync_tb", save_final)
        monkeypatch.setattr(train_base, "_create_or_load_model", create_or_load_model)
        self._run_curriculum(tmp_path)
        return loads, nodes

    def test_the_curriculum_records_the_warm_start_drop_at_the_phase_root_s_child(self, tmp_path, monkeypatch):
        """The notebook's chain path of the warm-start drop: the record is read off the parent's bare handoff stem
        before the child's stage directory exists, recorded as ``run.critic_phase_dropped``, and the child's body
        loads across its edge, where ``_create_or_load_model`` drops the columns (the body ``train()`` shares;
        ``test_critic_phase_drop.py`` drops them end to end).  The grandchild's parent is stock: nothing more."""
        from environments.shared.critic_phase import CriticPhaseSpec
        from environments.shared.stage_manifest import stage_dirname

        record = CriticPhaseSpec(settle_steps=200, gamma=0.98).record()
        loads, nodes = self._curriculum_on_a_phase_root(tmp_path, monkeypatch, record)
        stage_dirs = [tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, node.reference) for node in nodes]
        runs = [json.loads((stage_dir / "stage_config.json").read_text())["run"] for stage_dir in stage_dirs]
        assert [run.get("critic_phase_dropped") for run in runs] == [None, record, None]
        child = self.record["bodies"][1]
        assert nodes[1].warm_start_from is not None and child["parent_id"] == nodes[1].warm_start_from
        assert child["load_path"] == str(stage_dirs[0] / "models" / "final")
        assert child["task_load_mode"] == "initialize_next_stage"
        assert [load["crosses_edge"] for load in loads] == [False, True, True]
        assert [load["critic_phase"] for load in loads] == [None, None, None]  # no node declares the option

    def test_the_curriculum_refuses_a_malformed_phase_record_before_the_child_s_stage_directory_exists(
        self, tmp_path, monkeypatch
    ):
        from environments.shared.critic_phase import CriticPhaseError, CriticPhaseSpec
        from environments.shared.stage_manifest import load_stage_manifest, stage_dirname

        malformed = {**CriticPhaseSpec(settle_steps=200, gamma=0.98).record(), "settle_steps": 0}
        with pytest.raises(CriticPhaseError, match="refusing to load .*the settle step must be"):
            self._curriculum_on_a_phase_root(tmp_path, monkeypatch, malformed)
        nodes = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).advancing_stages
        assert len(self.record["bodies"]) == 1
        assert (tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, nodes[0].reference)).is_dir()
        assert not (tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, nodes[1].reference)).exists()

    def test_both_entry_points_build_the_eval_env_on_eval_env_seed(self, tmp_path, monkeypatch):
        from environments.shared.train_base import eval_env_seed

        self._train(tmp_path, monkeypatch)
        assert [(n_envs, seed) for n_envs, seed, _ in self.record["envs"]] == [
            (4, self.SEED),
            (1, eval_env_seed(self.SEED)),
        ]
        self._curriculum(tmp_path, monkeypatch)
        assert [(n_envs, seed) for n_envs, seed, _ in self.record["envs"]] == [
            (1, self.SEED),
            (1, self.SEED + 1000),
        ] * 3

    def test_the_stage_callback_sits_between_entropy_decay_and_shaping(self, tmp_path, monkeypatch):
        eval_callback = self._curriculum(tmp_path, monkeypatch)
        assert len(self.record["callbacks"]) == 3
        for callbacks in self.record["callbacks"]:
            assert [getattr(callback, "name", callback) for callback in callbacks] == [
                "core",
                "entropy decay",
                "curriculum",
                "shaping",
            ]
        # The hook receives the evaluation environment and the core set's EvalCallback.
        eval_envs = [env for n_envs, _, env in self.record["envs"]][1::2]
        assert [kwargs["eval_env"] for kwargs in self.record["curriculum_kwargs"]] == eval_envs
        assert all(kwargs["eval_callback"] is eval_callback for kwargs in self.record["curriculum_kwargs"])
        # train() inserts nothing between them.
        self._train(tmp_path, monkeypatch)
        assert self.record["callbacks"] == [["core", "entropy decay", "shaping"]]

    def test_the_body_returns_both_environments_open(self, tmp_path, monkeypatch):
        self._train(tmp_path, monkeypatch)
        # Closed by train() after its report, never by the body.
        assert self.record["events"] == ["learn", "final save", "report", ("close", 4), ("close", 1)]
        self._curriculum(tmp_path, monkeypatch)
        # Closed by the curriculum after it writes the node's verdict, and before its CSV row.
        node = ["learn", "final save", "verdict", ("close", 1), ("close", 1), "csv"]
        assert self.record["events"] == node * 3

    def test_an_interrupt_propagates_or_is_returned_as_the_caller_asks(self, tmp_path, monkeypatch):
        with pytest.raises(KeyboardInterrupt):
            self._train(tmp_path / "notebook", monkeypatch, interrupt=True, save_on_interrupt=False)
        assert self.record["events"] == ["learn", ("close", 1), ("close", 4)], (
            "nothing saved or reported, and both open environments are closed on abort"
        )
        self._train(tmp_path / "cli", monkeypatch, interrupt=True)
        assert self.record["events"] == ["learn", "final save", "report", ("close", 4), ("close", 1)]
        # The curriculum saves the interrupted node, records no verdict for it, and stops.
        self._curriculum(tmp_path, monkeypatch, interrupt=True)
        assert self.record["events"] == ["learn", "final save", ("close", 1), ("close", 1), "csv"]

    def test_the_curriculum_csv_records_the_time_learn_took(self, tmp_path, monkeypatch):
        """Each node spends 7 s in learn() and 200 s around it (two environments, the final save)."""
        self._curriculum(tmp_path, monkeypatch)
        assert self.record["csv_durations"] == [7.0, 7.0, 7.0]
        # train()'s stage duration (D-A15) runs from entry to the final save instead.
        from environments.shared.config import read_stage_duration

        self._train(tmp_path, monkeypatch)
        assert read_stage_duration(tmp_path / "01_hold") == 207.0

    def test_both_entry_points_seed_model_construction(self, tmp_path, monkeypatch):
        """Decision D-D11 on both paths: the model is built (``train()``, the curriculum's root) or its warm
        start re-seeded (the curriculum's children) under the run's seed, unless the stage's algorithm block
        names one (``--override locomote.ppo.seed=N``), which is kept."""
        from environments.shared.config import load_all_stages

        self._train(tmp_path, monkeypatch)
        assert self.record["seeds"] == [self.SEED]
        self._curriculum(tmp_path, monkeypatch)
        assert self.record["seeds"] == [self.SEED] * 3
        stage_configs = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        stage_configs[2]["ppo_kwargs"]["seed"] = 7
        self._curriculum(tmp_path / "seeded", monkeypatch, stage_configs=stage_configs)
        assert self.record["seeds"] == [self.SEED, 7, self.SEED]

    def _curriculum_durations(self, tmp_path, monkeypatch, *, interrupt=False):
        """Run the curriculum with its duration writes in the event log; return each node's recorded duration."""
        from environments.shared import config as config_module
        from environments.shared.config import read_stage_duration
        from environments.shared.stage_manifest import load_stage_manifest, stage_dirname

        self._patch(monkeypatch, interrupt=interrupt)
        record_stage_duration = config_module.record_stage_duration

        def recorded(stage_dir, duration_seconds):
            self.record["events"].append("duration")
            return record_stage_duration(stage_dir, duration_seconds)

        monkeypatch.setattr(config_module, "record_stage_duration", recorded)
        self._run_curriculum(tmp_path)
        stages = [entry.reference for entry in load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).advancing_stages]
        return [
            read_stage_duration(tmp_path / "run" / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, stage)) for stage in stages
        ]

    def test_the_curriculum_records_each_nodes_duration_at_its_final_save(self, tmp_path, monkeypatch):
        """Decision D-A15 on the curriculum's path, as ``train()`` records it: each node's ``stage_config.json``
        records its time from the stage directory to the final save (two environments, ``learn()`` and the save:
        207 s), written after the final save and before the verdict; the CSV keeps the 7 s ``learn()`` took."""
        assert self._curriculum_durations(tmp_path, monkeypatch) == [207.0] * 3
        node = ["learn", "final save", "duration", "verdict", ("close", 1), ("close", 1), "csv"]
        assert self.record["events"] == node * 3
        assert self.record["csv_durations"] == [7.0] * 3

    def test_an_interrupted_node_records_its_duration(self, tmp_path, monkeypatch):
        """A Ctrl-C ends the node at its final save, so its duration is recorded; no verdict, and the walk stops."""
        assert self._curriculum_durations(tmp_path, monkeypatch, interrupt=True) == [207.0, None, None]
        assert self.record["events"] == ["learn", "final save", "duration", ("close", 1), ("close", 1), "csv"]
        assert self.record["csv_durations"] == [7.0]

    def test_the_curriculum_callback_is_built_where_the_inline_body_built_it(self, tmp_path, monkeypatch):
        """Its arguments (the panel size, the horizon) are evaluated inside the body after entropy decay, as
        they were before the body was shared, so a stage config that cannot size them fails at the same point,
        after the same work."""
        from environments.shared import train_base

        self._patch(monkeypatch)
        events = self.record["events"]

        def recorded(name, function):
            def call(*args, **kwargs):
                events.append(name)
                return function(*args, **kwargs)

            return call

        for name, attribute in (
            ("env", "create_vec_env"),
            ("model", "_create_or_load_model"),
            ("entropy decay", "_maybe_ent_coef_decay_callback"),
            ("panel size", "_eval_episodes_for_stage"),
            ("shaping", "_stage_entry_shaping_callbacks"),
        ):
            monkeypatch.setattr(train_base, attribute, recorded(name, getattr(train_base, attribute)))
        self._run_curriculum(tmp_path)
        node = ["env", "env", "model", "entropy decay", "panel size", "shaping", "learn"]
        assert [event for event in events if event in node] == node * 3

    def test_the_curriculum_callback_reads_the_species_success_keys(self, tmp_path, monkeypatch):
        """Its supplementary and standalone evaluations read the species config's success keys (a stub key here; the
        velociraptor declares none since decision D-D59, and only the Allosaurus declares one, course_complete)."""
        self._curriculum(tmp_path, monkeypatch)
        assert [kwargs["success_keys"] for kwargs in self.record["curriculum_kwargs"]] == [["stub_success"]] * 3

    def test_a_node_releases_the_previous_nodes_model_before_it_trains(self, tmp_path, monkeypatch):
        """An SB3 callback keeps the model it trained (``BaseCallback.model``), and a SAC model its replay
        buffer: the previous node's model must be gone before the next node's ``learn()``, as when each node
        rebound its own locals, so two nodes' models are never held at once."""
        import gc
        import weakref

        from environments.shared import curriculum as curriculum_module
        from environments.shared import train_base

        self._patch(monkeypatch)
        # Stubs that, unlike the recording ones, keep no callback (and so no model) alive themselves.
        monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {"CallbackList": list})
        monkeypatch.setattr(
            curriculum_module, "CurriculumCallback", lambda **kwargs: SimpleNamespace(ready_to_advance=True)
        )
        models, earlier_alive = [], []

        class Model:
            num_timesteps = 10

            def learn(self, *, callback, **kwargs):
                for each in callback:
                    if not isinstance(each, str):
                        each.model = self  # SB3's init_callback
                gc.collect()
                earlier_alive.append([ref() is not None for ref in models[:-1]])

        def create_or_load_model(*args, **kwargs):
            model = Model()
            models.append(weakref.ref(model))
            return model

        def build_core_callbacks(*args, **kwargs):
            eval_callback = SimpleNamespace(name="eval", best_mean_reward=1.0)
            return [eval_callback], eval_callback, None

        monkeypatch.setattr(train_base, "_create_or_load_model", create_or_load_model)
        monkeypatch.setattr(train_base, "_build_core_callbacks", build_core_callbacks)
        self._run_curriculum(tmp_path)
        assert earlier_alive == [[], [False], [False, False]]


# ── consolidation PR-10: the command columns at a live child's warm start ────
#
# A walker-shaped T. rex model per algorithm (63 observations since its heading-free
# policy interface r14, 15 actions, the hold stage's net_arch [512, 256]; the command
# columns come from command_slice, not a literal) trained 64 steps under "none": its command columns hold
# their random initial weights. Non-zero moments are injected into every first
# layer's command columns (a real walker's are exactly zero: zero inputs give zero
# gradients) and the sidecar holds the command slice at identity, as every
# training save does since decision D-D60 (``test_phase_d_identity_slice`` pins
# the load rule for one that does not). Each
# load runs as ``_train_stage_body`` runs it: ``_load_vecnorm_into_envs`` with
# the child's command mode, then ``_create_or_load_model`` with its fingerprint.

_COMMAND_LAYERS = {
    "ppo": ["mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"],
    "sac": [
        "actor.latent_pi.0.weight",
        "critic.qf0.0.weight",
        "critic.qf1.0.weight",
        "critic_target.qf0.0.weight",
        "critic_target.qf1.0.weight",
    ],
}


def _command_columns() -> slice:
    """The walker's command columns: the trailing COMMAND_WIDTH inputs of the current trex observation."""
    from environments.shared.command_frame import command_slice

    return command_slice(current_plant_identity(TYRANNOSAURUS_REX).observation_dim)


def _walker_optimizers(model, algorithm):
    if algorithm == "ppo":
        return {"": model.policy.optimizer}
    return {"actor.": model.actor.optimizer, "critic.": model.critic.optimizer}


def _restamped(stem, target, fingerprint):
    """A copy of the archive *stem* (and its sidecar) recording *fingerprint* as its task (None: no fingerprint)."""
    import shutil
    import zipfile

    from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE

    with zipfile.ZipFile(f"{stem}.zip") as archive, zipfile.ZipFile(f"{target}.zip", "w") as out:
        for info in archive.infolist():
            data = archive.read(info.filename)
            if info.filename == "data":
                metadata = json.loads(data)
                metadata.pop(MODEL_TASK_ATTRIBUTE, None)
                if fingerprint is not None:
                    metadata[MODEL_TASK_ATTRIBUTE] = fingerprint
                data = json.dumps(metadata).encode()
            out.writestr(info, data)
    shutil.copyfile(f"{stem}_vecnorm.pkl", f"{target}_vecnorm.pkl")
    return target


@pytest.fixture(scope="module")
def never_live_walkers(tmp_path_factory):
    pytest.importorskip("stable_baselines3")
    torch = pytest.importorskip("torch")
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from environments.shared.command_frame import hold_command_identity
    from environments.shared.config import load_stage_config
    from environments.shared.direction_commands import DirectionCommandConfig
    from environments.shared.species_registry import get_species_config
    from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE, stage_task_fingerprint

    root = tmp_path_factory.mktemp("never-live-walkers")
    cfg = get_species_config(TYRANNOSAURUS_REX)
    identity = current_plant_identity(TYRANNOSAURUS_REX)
    stance, committed = (
        load_stage_config(TYRANNOSAURUS_REX, 1),
        load_stage_config(TYRANNOSAURUS_REX, 2),
    )
    # The never-live locomote stage: the committed locomote stage's [env] under command_mode "none" (the committed
    # locomote stage runs a live command since decision D-D62); "live" is the same [env] under the default command
    # config.
    none_kwargs = {k: v for k, v in committed["env_kwargs"].items() if k not in ("command_mode", "command_config")}
    locomotion = dict(committed, env_kwargs=none_kwargs)
    live_kwargs = dict(none_kwargs, command_mode="heading_and_speed", command_config=DirectionCommandConfig())
    probe_env = cfg.env_class(**live_kwargs)
    manifest = probe_env.command_manifest()
    probe_env.close()
    fingerprints = {
        "hold": stage_task_fingerprint(TYRANNOSAURUS_REX, 1, plant_identity=identity),
        "locomote": stage_task_fingerprint(TYRANNOSAURUS_REX, 2, env_kwargs=none_kwargs, plant_identity=identity),
        "live": stage_task_fingerprint(
            TYRANNOSAURUS_REX,
            2,
            env_kwargs=live_kwargs,
            plant_identity=identity,
            command_manifest=manifest,
        ),
    }
    assert "command" in fingerprints["live"] and "command" not in fingerprints["locomote"]
    walkers = {}
    for algorithm, alg_cls, kwargs in (
        ("ppo", PPO, {"n_steps": 32, "batch_size": 32, "n_epochs": 1}),
        ("sac", SAC, {"learning_starts": 8, "batch_size": 16, "buffer_size": 200, "train_freq": 8}),
    ):
        venv = VecNormalize(
            DummyVecEnv([lambda: cfg.env_class(**stance["env_kwargs"])]), norm_reward=algorithm == "ppo"
        )
        net_arch = stance[f"{algorithm}_kwargs"]["policy_kwargs"]["net_arch"]
        model = alg_cls("MlpPolicy", venv, seed=3, device="cpu", policy_kwargs={"net_arch": net_arch}, **kwargs)
        model.learn(64)
        weights = dict(model.policy.named_parameters())
        for prefix, optimizer in _walker_optimizers(model, algorithm).items():
            for name in _COMMAND_LAYERS[algorithm]:
                if name.startswith(prefix):
                    for value in optimizer.state[weights[name]].values():
                        if torch.is_tensor(value) and value.ndim == 2:
                            assert torch.count_nonzero(value[:, _command_columns()]) == 0, "zero inputs, zero gradients"
                            value[:, _command_columns()] = 0.123
        # As train_base saves it (decision D-D60); the update above decayed the zero command's variance.
        assert hold_command_identity(venv.obs_rms)
        for artifact in (model, venv):
            attach_plant_identity(artifact, identity)
        setattr(model, MODEL_TASK_ATTRIBUTE, fingerprints["hold"])
        stem = root / algorithm
        model.save(stem)
        venv.save(f"{stem}_vecnorm.pkl")
        venv.training = False
        walkers[algorithm] = {
            "stem": stem,
            "model": model,
            "normalizer": venv,
            "weights": {name: value.detach().clone() for name, value in model.policy.state_dict().items()},
            "moments": {
                prefix: copy.deepcopy(optimizer.state_dict())
                for prefix, optimizer in _walker_optimizers(model, algorithm).items()
            },
            "live_parent": _restamped(stem, root / f"{algorithm}_live", fingerprints["live"]),
            "unfingerprinted": _restamped(stem, root / f"{algorithm}_unfingerprinted", None),
        }
    yield {
        "cfg": cfg,
        "identity": identity,
        "stages": {"hold": stance, "locomote": locomotion, "live": dict(locomotion, env_kwargs=live_kwargs)},
        "fingerprints": fingerprints,
        "live_kwargs": live_kwargs,
        **walkers,
    }
    for algorithm in ("ppo", "sac"):
        walkers[algorithm]["normalizer"].close()


class TestCommandColumnWarmStart:
    """A live child warm-started from a never-live parent starts exactly command-blind (consolidation PR-10)."""

    def _warm_start(self, walkers, algorithm, stem, child, mode):
        from environments.shared.policy_loading import _ensure_sb3
        from environments.shared.train_base import create_vec_env

        stage = 1 if child == "hold" else 2
        stage_configs = {stage: walkers["stages"][child]}
        envs = [
            create_vec_env(
                walkers["cfg"], stage_configs, stage, 1, seed, algorithm=algorithm, plant_identity=walkers["identity"]
            )
            for seed in (0, 1000)
        ]
        try:
            _load_vecnorm_into_envs(
                str(stem),
                *envs,
                plant_identity=walkers["identity"],
                task_load_mode=mode,
                command_mode="heading_and_speed" if child == "live" else "none",
            )
            model = _create_or_load_model(
                _ensure_sb3(),
                algorithm,
                {"device": "cpu", "seed": 0},
                envs[0],
                str(stem),
                plant_identity=walkers["identity"],
                task_fingerprint=walkers["fingerprints"][child],
                task_load_mode=mode,
            )
        except BaseException:
            for env in envs:
                env.close()
            raise
        return model, envs

    @pytest.mark.parametrize("algorithm", ["ppo", "sac"])
    def test_a_live_child_starts_command_blind_from_a_never_live_parent_then_learns_its_commands(
        self, never_live_walkers, algorithm, tmp_path
    ):
        np = pytest.importorskip("numpy")
        torch = pytest.importorskip("torch")
        from environments.shared.task_fingerprint import MODEL_TASK_LINEAGE_ATTRIBUTE, read_checkpoint_attribute

        walkers = never_live_walkers
        walker = walkers[algorithm]
        model, (train_env, eval_env) = self._warm_start(
            walkers, algorithm, walker["stem"], "live", "initialize_next_stage"
        )
        try:
            names = _COMMAND_LAYERS[algorithm]
            assert getattr(model, MODEL_TASK_LINEAGE_ATTRIBUTE) == {
                "mode": "initialize_next_stage",
                "parent_task_sha256": walkers["fingerprints"]["hold"]["task_sha256"],
                "child_task_sha256": walkers["fingerprints"]["live"]["task_sha256"],
                "parent_species": "tyrannosaurus_rex",
                "parent_embodiment": "anatomical",
                "parent_stage": 1,
                "zeroed_command_parameters": names,
            }
            # The command columns (the observation's last three, before a Q network's action block) and their
            # moments are zero; every other weight, column and moment is the parent's.
            command = _command_columns()
            for name, value in model.policy.state_dict().items():
                parent = walker["weights"][name]
                if name in names:
                    assert torch.count_nonzero(parent[:, command]) > 0
                    assert torch.count_nonzero(value[:, command]) == 0, name
                    assert torch.equal(value[:, : command.start], parent[:, : command.start])
                    assert torch.equal(value[:, command.stop :], parent[:, command.stop :])
                else:
                    assert torch.equal(value, parent), name
            for prefix, optimizer in _walker_optimizers(model, algorithm).items():
                saved = walker["moments"][prefix]["state"]
                for index, fields in optimizer.state_dict()["state"].items():
                    for key, value in fields.items():
                        expected = torch.as_tensor(saved[index][key]).clone()
                        if expected.ndim == 2 and torch.all(expected[:, command] == 0.123):
                            expected[:, command] = 0.0
                        assert torch.equal(torch.as_tensor(value), expected), (prefix, index, key)
            # Exact transfer on real-env observations: the same action with and without a live command,
            # and the parent's own action on zero commands under its own statistics.
            env = walkers["cfg"].env_class(**walkers["live_kwargs"])
            parent, parent_stats = walker["model"], walker["normalizer"]
            try:
                obs, _ = env.reset(seed=11)
                for _ in range(20):
                    assert np.count_nonzero(obs[-3:]) > 0, "a live command"
                    zero = obs.copy()
                    zero[-3:] = 0.0
                    action = model.predict(train_env.normalize_obs(obs), deterministic=True)[0]
                    np.testing.assert_array_equal(
                        action, model.predict(train_env.normalize_obs(zero), deterministic=True)[0]
                    )
                    np.testing.assert_array_equal(
                        action, parent.predict(parent_stats.normalize_obs(zero), deterministic=True)[0]
                    )
                    obs, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        obs, _ = env.reset()
            finally:
                env.close()
            # The lineage travels with every later save.
            model.save(tmp_path / "child")
            lineage = read_checkpoint_attribute(tmp_path / "child.zip", MODEL_TASK_LINEAGE_ATTRIBUTE)
            assert lineage["zeroed_command_parameters"] == names
            # Training on live commands moves the command columns off zero.
            model.learn(32, reset_num_timesteps=False)
            weights = dict(model.policy.named_parameters())
            for name in names if algorithm == "ppo" else names[:3]:
                assert torch.count_nonzero(weights[name][:, command]) > 0, name
                assert torch.isfinite(weights[name]).all()
        finally:
            train_env.close()
            eval_env.close()

    @pytest.mark.parametrize("algorithm", ["ppo", "sac"])
    @pytest.mark.parametrize(
        "parent,child,mode",
        [
            ("stem", "locomote", "initialize_next_stage"),  # every committed stage: command_mode "none"
            ("stem", "hold", "resume_same_stage"),
            ("live_parent", "live", "initialize_next_stage"),  # a parent that saw commands keeps what it learned
            ("live_parent", "live", "resume_same_stage"),
        ],
    )
    def test_any_other_load_leaves_the_policy_untouched_and_never_calls_the_primitive(
        self, never_live_walkers, monkeypatch, algorithm, parent, child, mode
    ):
        torch = pytest.importorskip("torch")
        from environments.shared import policy_loading
        from environments.shared.task_fingerprint import MODEL_TASK_LINEAGE_ATTRIBUTE

        def refuse(*args, **kwargs):
            raise AssertionError("the command-column primitive must not run here")

        monkeypatch.setattr(policy_loading, "neutralize_command_columns", refuse)
        monkeypatch.setattr(policy_loading, "assert_command_blind", refuse)
        walker = never_live_walkers[algorithm]
        model, envs = self._warm_start(never_live_walkers, algorithm, walker[parent], child, mode)
        try:
            for name, value in model.policy.state_dict().items():
                assert torch.equal(value, walker["weights"][name]), name
            for prefix, optimizer in _walker_optimizers(model, algorithm).items():
                saved = walker["moments"][prefix]["state"]
                for index, fields in optimizer.state_dict()["state"].items():
                    for key, value in fields.items():
                        assert torch.equal(torch.as_tensor(value), torch.as_tensor(saved[index][key]))
            lineage = getattr(model, MODEL_TASK_LINEAGE_ATTRIBUTE, None)
            if mode == "resume_same_stage":
                assert lineage is None
            else:
                assert set(lineage) == {
                    "mode",
                    "parent_task_sha256",
                    "child_task_sha256",
                    "parent_species",
                    "parent_embodiment",
                    "parent_stage",
                }
        finally:
            for env in envs:
                env.close()

    @pytest.mark.parametrize("mode", ["initialize_next_stage", "resume_same_stage"])
    def test_a_parent_without_a_fingerprint_is_refused(self, never_live_walkers, mode):
        from environments.shared.task_fingerprint import TaskFingerprintError

        walker = never_live_walkers["ppo"]
        with pytest.raises(TaskFingerprintError, match="no task fingerprint"):
            self._warm_start(never_live_walkers, "ppo", walker["unfingerprinted"], "live", mode)

    @pytest.mark.parametrize("algorithm", ["ppo", "sac"])
    def test_the_zeroing_and_its_probe_draw_no_global_rng(self, never_live_walkers, algorithm):
        """The load reseeds the global generators (seed 0), so a live child, zeroed and probed, leaves torch's,
        numpy's and Python's where a "none" child of the same parent leaves them: its training draws what it would
        have drawn (SAC's actor is probed deterministically)."""
        import random

        np = pytest.importorskip("numpy")
        torch = pytest.importorskip("torch")
        from environments.shared.task_fingerprint import MODEL_TASK_LINEAGE_ATTRIBUTE

        walker = never_live_walkers[algorithm]
        states = {}
        for child in ("locomote", "live"):
            model, envs = self._warm_start(
                never_live_walkers, algorithm, walker["stem"], child, "initialize_next_stage"
            )
            try:
                states[child] = (torch.get_rng_state(), np.random.get_state(), random.getstate())
                zeroed = getattr(model, MODEL_TASK_LINEAGE_ATTRIBUTE).get("zeroed_command_parameters")
                assert zeroed == (_COMMAND_LAYERS[algorithm] if child == "live" else None)
            finally:
                for env in envs:
                    env.close()
        (none_torch, none_numpy, none_python), (live_torch, live_numpy, live_python) = states.values()
        assert torch.equal(none_torch, live_torch) and none_python == live_python
        assert np.array_equal(none_numpy[1], live_numpy[1]) and none_numpy[2:] == live_numpy[2:]

    @pytest.mark.parametrize("algorithm", ["ppo", "sac"])
    def test_a_zeroing_that_reaches_past_the_command_is_refused_against_the_parent(
        self, never_live_walkers, monkeypatch, algorithm
    ):
        """The reference is the parent's policy, taken before the zeroing: a zeroing that also clears a non-command
        column (the one just before the command slice, the T-Rex's left foot contact since the target-free revision)
        leaves a command-blind policy that is not the parent's, and the warm start refuses it."""
        torch = pytest.importorskip("torch")
        from environments.shared import policy_loading

        neutralize = policy_loading.neutralize_command_columns

        def over_reach(model, *, observation_dim):
            zeroed = neutralize(model, observation_dim=observation_dim)
            with torch.no_grad():
                model.policy.get_parameter(_COMMAND_LAYERS[algorithm][0])[:, _command_columns().start - 1] = 0.0
            return zeroed

        monkeypatch.setattr(policy_loading, "neutralize_command_columns", over_reach)
        walker = never_live_walkers[algorithm]
        with pytest.raises(
            policy_loading.PolicyLoadError, match=r"^Command preparation changed parent actions: max delta "
        ):
            self._warm_start(never_live_walkers, algorithm, walker["stem"], "live", "initialize_next_stage")

    def test_a_policy_left_command_aware_is_refused_before_training(self, never_live_walkers, monkeypatch):
        """The probe, not the zeroing alone, is what lets training start."""
        from environments.shared import policy_loading

        monkeypatch.setattr(
            policy_loading, "neutralize_command_columns", lambda model, *, observation_dim: _COMMAND_LAYERS["ppo"]
        )
        walker = never_live_walkers["ppo"]
        with pytest.raises(policy_loading.PolicyLoadError, match="^Command preparation changed parent actions"):
            self._warm_start(never_live_walkers, "ppo", walker["stem"], "live", "initialize_next_stage")


class TestCreateVecEnvMarksTrainingRollouts:
    """``create_vec_env(training=True)`` marks every env a trainer's rollout env, after the plant check and before
    ``Monitor`` and the first reset (the opt-in per-episode features begin their episodes at reset); by default it
    marks none (design record docs/TRICERATOPS_ROBOT_PORT_2026_11.md §4.3).  The stage body passes it on its
    training env only (``test_episode_start.py`` pins the call sites)."""

    def _recording_species(self, events):
        import gymnasium as gym
        import numpy as np

        class Recorder(gym.Env):
            observation_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

            def __init__(self, **kwargs):
                self.training_rollouts = False

            def set_training_rollouts(self, enabled):
                events.append(("mark", enabled))
                self.training_rollouts = enabled

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                events.append(("reset", self.training_rollouts))
                return np.zeros(2, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(2, dtype=np.float32), 0.0, False, False, {}

        return SpeciesConfig(
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            env_class=Recorder,
            stage_descriptions="1=hold",
            height_label="Pelvis height",
            success_keys=[],
        )

    @pytest.mark.parametrize("training", [True, False])
    def test_each_env_is_marked_before_monitor_and_its_first_reset(self, monkeypatch, training):
        pytest.importorskip("stable_baselines3")
        from environments.shared import train_base

        events = []
        monkeypatch.setattr(
            train_base, "validate_environment_plant", lambda env, identity, artifact: events.append(("validate",))
        )
        species = self._recording_species(events)
        kwargs = {"training": training} if training else {}
        vec = train_base.create_vec_env(
            species, {1: {"env_kwargs": {}}}, 1, 2, seed=0, plant_identity=_plant_identity(), **kwargs
        )
        try:
            marked = [("mark", True)] if training else []
            assert events == [("validate",), *marked, ("reset", training)] * 2
            assert [type(env).__name__ for env in vec.venv.envs] == ["Monitor", "Monitor"]
            assert [env.unwrapped.training_rollouts for env in vec.venv.envs] == [training, training]
        finally:
            vec.close()

    def test_marking_an_sb3_vector_env_is_refused(self):
        """``mark_training_rollouts`` refuses a ``VecEnv`` or ``VecNormalize``, whose ``unwrapped`` has no
        ``set_training_rollouts``, rather than leave every env in it an evaluation env without a word."""
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from environments.shared.episode_start import mark_training_rollouts
        from environments.shared.species_registry import get_species_config

        base = get_species_config(VELOCIRAPTOR_MONGOLIENSIS).env_class()
        vec = VecNormalize(DummyVecEnv([lambda: Monitor(base)]))
        try:
            for env in (vec, vec.venv):
                with pytest.raises(TypeError, match=r"not the vectorised \w*VecEnv|not the vectorised VecNormalize"):
                    mark_training_rollouts(env, True)
            assert base.training_rollouts is False
            mark_training_rollouts(vec.venv.envs[0], True)
            assert base.training_rollouts is True
        finally:
            vec.close()

    def test_a_real_stage_env_is_marked_and_an_evaluation_env_is_not(self):
        pytest.importorskip("stable_baselines3")
        from environments.shared.base_env import BaseDinoEnv
        from environments.shared.config import load_all_stages
        from environments.shared.species_registry import get_species_config
        from environments.shared.train_base import create_vec_env

        species = get_species_config(VELOCIRAPTOR_MONGOLIENSIS)
        stages = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        for training, n_envs in ((True, 2), (False, 1)):
            vec = create_vec_env(species, stages, 1, n_envs, seed=0, training=training)
            try:
                bases = [env.unwrapped for env in vec.venv.envs]
                assert all(isinstance(base, BaseDinoEnv) for base in bases)
                assert [base.training_rollouts for base in bases] == [training] * n_envs
            finally:
                vec.close()


class TestRecordStageResultAndCleanupRegressions:
    """Regressions for _record_stage_result and _train_stage_body resource cleanup."""

    def test_record_stage_result_handles_semantic_stage_uppercase_sac_and_empty_evals(self, tmp_path):
        import csv
        from types import SimpleNamespace

        import numpy as np

        from environments.shared.train_base import _record_stage_result

        stage_dir = tmp_path / "02_recover"
        stage_dir.mkdir()
        np.savez(
            stage_dir / "evaluations.npz",
            timesteps=np.zeros((0,), dtype=np.int64),
            results=np.zeros((0, 5), dtype=np.float64),
            ep_lengths=np.zeros((0, 5), dtype=np.float64),
        )
        config = {
            "name": "recover",
            "sac_kwargs": {"learning_rate": 3e-4, "batch_size": 256, "gamma": 0.99},
            "env_kwargs": {"alive_bonus": 1.0},
        }
        _record_stage_result(
            VELOCIRAPTOR_MONGOLIENSIS,
            "SAC",
            "20261211_120000",
            tmp_path,
            "recover",
            config,
            {"gate_kind": "none/v1"},
            SimpleNamespace(best_mean_reward=12.5),
            stage_dir,
            42,
            4,
            1000,
            SimpleNamespace(ready_to_advance=False),
            training_duration_seconds=5.0,
        )
        with (tmp_path / "curriculum_results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert rows[0]["stage"] == "recover"
        assert rows[0]["algorithm"] == "SAC"
        assert rows[0]["sac_learning_rate"] == "0.0003"
        assert rows[0]["best_mean_reward"] == "12.5"
        assert rows[0]["last_mean_reward"] == ""

    def test_train_stage_body_closes_envs_and_removes_scratch_dirs_on_error(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from environments.shared import train_base

        created_envs: list = []

        class _TrackedEnv:
            def __init__(self) -> None:
                self.closed = 0

            def env_method(self, name: str):
                if name == "command_manifest":
                    return [None]
                return []

            def close(self) -> None:
                self.closed += 1

        def fake_create_vec_env(*args, **kwargs):
            env = _TrackedEnv()
            created_envs.append(env)
            return env

        scratch = tmp_path / "scratch_eval_dir"
        scratch.mkdir()

        def fake_build_core_callbacks(*args, scratch_dirs=None, **kwargs):
            if scratch_dirs is not None:
                scratch_dirs.append(scratch)
            return [], SimpleNamespace(best_mean_reward=0.0), None

        tb_logger = logging.getLogger("tensorboardX")
        original_level = tb_logger.level

        class _FailingModel:
            policy = "MlpPolicy"
            learning_rate = 3e-4
            num_timesteps = 0

            def learn(self, **kwargs):
                assert tb_logger.getEffectiveLevel() >= logging.ERROR
                raise RuntimeError("learn boom")

        monkeypatch.setattr(train_base, "create_vec_env", fake_create_vec_env)
        monkeypatch.setattr(train_base, "_load_vecnorm_into_envs", lambda *a, **k: None)
        monkeypatch.setattr(train_base, "_prepare_alg_kwargs", lambda *a, **k: ({}, None, None))
        monkeypatch.setattr(train_base, "_create_or_load_model", lambda *a, **k: _FailingModel())
        monkeypatch.setattr(train_base, "_build_core_callbacks", fake_build_core_callbacks)

        stage_dir = tmp_path / "01_hold"
        model_dir = stage_dir / "models"
        model_dir.mkdir(parents=True)
        stage_configs = {1: {"name": "hold", "env_kwargs": {}, "ppo_kwargs": {}, "curriculum_kwargs": {}}}
        species_cfg = SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=object)

        with pytest.raises(RuntimeError, match="learn boom"):
            train_base._train_stage_body(
                sb3={"CallbackList": lambda cbs: cbs},
                species_cfg=species_cfg,
                stage_configs=stage_configs,
                stage=1,
                algorithm="ppo",
                n_envs=1,
                seed=42,
                total_timesteps=100,
                eval_freq=50,
                save_freq=50,
                verbose=0,
                use_subproc=False,
                use_tensorboard=False,
                log_path=stage_dir,
                model_dir=model_dir,
                plant_identity=_plant_identity(),
                task_fingerprint={"task_sha256": "sha256:" + "0" * 64},
                parent_id=None,
                load_path=None,
                task_load_mode="resume_same_stage",
                vecnorm_load_path=None,
                allow_fresh_vecnorm=False,
                save_on_interrupt=False,
                announce=False,
            )
        assert tb_logger.level == original_level
        assert len(created_envs) == 2
        assert [env.closed for env in created_envs] == [1, 1]
        assert not scratch.exists()
