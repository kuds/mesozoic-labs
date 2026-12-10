"""Tests for the TOML config loader."""

import ast
import csv
import json
import logging
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from environments.shared.config import (
    HARDWARE_KEY,
    LOAD_LINEAGE_KEYS,
    RESUME_LINEAGE_KEYS,
    SESSION_HARDWARE_FIELDS,
    STAGE_DIR_OCCUPANCY_FILES,
    StageDirectoryOccupiedError,
    _detect_gpu_info,
    _detect_gpu_info_nvidia_smi,
    append_stage_result_csv,
    get_git_commit,
    hyperparameter_diff,
    hyperparameters_sha256,
    ignored_hyperparameter_edits,
    load_all_stages,
    load_stage_config,
    record_resume_session,
    record_run_entry,
    refuse_occupied_stage_dir,
    save_stage_config,
    session_hardware,
)
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids

from .notebook_cells import first_code_cell
from .reporting_helpers import make_plant_identity as _plant_identity

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
PILOT = ModelId("pilot_species", "anatomical")
MODEL_IDS = [VELOCIRAPTOR_MONGOLIENSIS, BRACHIOSAURUS_ALTITHORAX, TYRANNOSAURUS_REX]


class TestLoadStageConfig:
    """Test loading individual stage configs."""

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_loads_successfully(self, model_id, stage):
        config = load_stage_config(model_id, stage)
        assert isinstance(config, dict)

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_has_required_keys(self, model_id, stage):
        config = load_stage_config(model_id, stage)
        assert "name" in config
        assert "description" in config
        assert "env_kwargs" in config
        assert "ppo_kwargs" in config
        assert "sac_kwargs" in config

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_env_kwargs_has_common_keys(self, model_id, stage):
        config = load_stage_config(model_id, stage)
        env_kw = config["env_kwargs"]
        assert "forward_vel_weight" in env_kw
        assert "alive_bonus" in env_kw
        assert "energy_penalty_weight" in env_kw
        assert "max_episode_steps" in env_kw

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_ppo_kwargs_has_common_keys(self, model_id, stage):
        config = load_stage_config(model_id, stage)
        ppo_kw = config["ppo_kwargs"]
        assert "learning_rate" in ppo_kw
        assert "batch_size" in ppo_kw
        assert "gamma" in ppo_kw

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_range_params_are_tuples(self, model_id, stage):
        """TOML lists should be converted to tuples for range parameters."""
        config = load_stage_config(model_id, stage)
        env_kw = config["env_kwargs"]
        for key, value in env_kw.items():
            if key.endswith("_range"):
                assert isinstance(value, tuple), f"{key} should be a tuple, got {type(value)}"

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_net_arch_only_under_policy_kwargs(self, model_id, stage):
        """net_arch must live under [<alg>.policy_kwargs], never in [<alg>].

        A lost [ppo.policy_kwargs] table header silently drops net_arch
        into [ppo], which is forwarded verbatim to PPO.__init__ and
        crashes at model construction — hours into a Colab run instead of
        in CI (run 20260712_185931).
        """
        config = load_stage_config(model_id, stage)
        for alg_key in ("ppo_kwargs", "sac_kwargs"):
            kwargs = config[alg_key]
            assert "net_arch" not in kwargs, (
                f"{model_id} stage {stage}: net_arch is a top-level [{alg_key[:-7]}] key — "
                f"a [{alg_key[:-7]}.policy_kwargs] header is missing in the TOML."
            )
        assert "net_arch" in config["ppo_kwargs"].get("policy_kwargs", {}), (
            f"{model_id} stage {stage}: [ppo.policy_kwargs] must define net_arch."
        )

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_ppo_kwargs_accepted_by_sb3(self, model_id, stage):
        """Every top-level [ppo] key must be a PPO constructor kwarg or a harness schedule key."""
        sb3 = pytest.importorskip("stable_baselines3")
        import inspect

        from environments.shared.symmetry import SYMMETRY_KEYS

        # Popped by _prepare_alg_kwargs in train_base.py before PPO() is called,
        # and the symmetry keys by _train_stage_body (they select MirrorKLPPO).
        harness_keys = {
            "ent_coef_end",
            "ent_coef_decay_timesteps",
            "learning_rate_end",
            "lr_schedule",
            "clip_range_end",
            *SYMMETRY_KEYS,
        }
        accepted = set(inspect.signature(sb3.PPO.__init__).parameters) | harness_keys
        config = load_stage_config(model_id, stage)
        unknown = set(config["ppo_kwargs"]) - accepted
        assert not unknown, (
            f"{model_id} stage {stage}: [ppo] keys {sorted(unknown)} are neither PPO "
            "constructor kwargs nor harness schedule keys — they would crash "
            "PPO.__init__ at run time."
        )

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    @pytest.mark.parametrize("stage", [1, 2])
    def test_env_kwargs_accepted_by_env_constructor(self, model_id, stage):
        """[env] is passed verbatim to the species env constructor; unknown keys crash at reset."""
        import inspect

        from environments.shared.species_registry import get_species_config

        env_class = get_species_config(model_id).env_class
        accepted = set(inspect.signature(env_class.__init__).parameters)
        config = load_stage_config(model_id, stage)
        unknown = set(config["env_kwargs"]) - accepted
        assert not unknown, (
            f"{model_id} stage {stage}: [env] keys {sorted(unknown)} are not "
            f"{env_class.__name__}.__init__ parameters — they would crash env "
            "construction at run time."
        )

    def test_missing_species_raises(self):
        from environments.shared.stage_manifest import StageManifestError

        with pytest.raises(StageManifestError, match="config directory not found"):
            load_stage_config(ModelId("stegosaurus_stenops", "anatomical"), 1)

    def test_explicit_config_path(self, tmp_path):
        toml_content = b"""
[stage]
name = "test"
description = "test stage"

[env]
forward_vel_weight = 1.0
alive_bonus = 0.5
energy_penalty_weight = 0.001
max_episode_steps = 100

[ppo]
learning_rate = 3e-4
batch_size = 64
gamma = 0.99
"""
        config_file = tmp_path / "test_config.toml"
        config_file.write_bytes(toml_content)

        config = load_stage_config("ignored", 1, config_path=str(config_file))
        assert config["name"] == "test"
        assert config["env_kwargs"]["forward_vel_weight"] == 1.0


class TestLoadAllStages:
    """Test loading all stages for a species."""

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_returns_every_manifest_stage(self, model_id):
        stages = load_all_stages(model_id)
        # The legacy numbers are present for every species; a species whose
        # manifest declares semantic-only stages (trex: recovery) carries
        # them under their IDs without moving the integers. Legacy 3, the
        # hunt, left every manifest with decision D-D59.
        assert {1, 2} <= set(stages.keys())
        assert 3 not in stages
        extra = set(stages.keys()) - {1, 2}
        assert extra == ({"recovery"} if model_id == TYRANNOSAURUS_REX else set())

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage1_is_stance(self, model_id):
        stages = load_all_stages(model_id)
        assert stages[1]["name"] == "stance"

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage1_no_forward_reward(self, model_id):
        """Stage 1 (stance) should have zero forward velocity weight."""
        stages = load_all_stages(model_id)
        assert stages[1]["env_kwargs"]["forward_vel_weight"] == 0.0

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage_progression_alive_bonus(self, model_id):
        """Alive bonus should not increase across stages (less reliance on survival)."""
        stages = load_all_stages(model_id)
        assert stages[1]["env_kwargs"]["alive_bonus"] >= stages[2]["env_kwargs"]["alive_bonus"]


class TestCurriculumInvariants:
    """Test that curriculum configs maintain expected invariants."""

    @pytest.mark.parametrize(
        ("model_id", "bonus"),
        [
            (VELOCIRAPTOR_MONGOLIENSIS, "strike_bonus"),
            (BRACHIOSAURUS_ALTITHORAX, "food_reach_bonus"),
            (TYRANNOSAURUS_REX, "bite_bonus"),
        ],
        ids=lambda value: value if isinstance(value, str) else value.species,
    )
    def test_no_stage_names_a_hunt_bonus(self, model_id, bonus):
        """Decision D-D59 removed every hunt stage and then the hunt's arguments: no stage names the terminal bonus,
        and the environment refuses it."""
        import inspect

        from environments.shared.species_registry import env_class

        stages = load_all_stages(model_id)
        assert not [key for key, stage in stages.items() if bonus in stage["env_kwargs"]]
        assert bonus not in inspect.signature(env_class(model_id)).parameters

    #: The scene-target arguments the target-free revision removed (no prey, food or course target is left in any
    #: scene, and the Compsognathus target reward went with it), and the reset's height-jitter knob, whose draw
    #: left in the same revision.
    REMOVED_TARGET_KWARGS = (
        "prey_distance_range",
        "prey_lateral_range",
        "food_distance_range",
        "food_lateral_range",
        "food_height_range",
        "target_approach_weight",
        "target_reach_bonus",
        "target_radius",
        "target_max_speed",
        "reset_height_noise_scale",
    )

    @pytest.mark.parametrize("model_id", model_ids(), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_no_stage_names_a_removed_target_argument_and_the_environment_refuses_it(self, model_id):
        """Every model, every stage its manifest declares.  (A behavior recipe naming one is refused by
        ``train_behaviors.read_recipe`` as an unknown env field, because the classes no longer accept it.)"""
        from environments.shared.species_registry import env_class

        stages = load_all_stages(model_id)
        assert not [
            (key, kw) for key, stage in stages.items() for kw in self.REMOVED_TARGET_KWARGS if kw in stage["env_kwargs"]
        ]
        for kwarg in self.REMOVED_TARGET_KWARGS:
            with pytest.raises(TypeError, match=kwarg):
                env_class(model_id)(**{kwarg: (1.0, 2.0)})

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_consistent_episode_length(self, model_id):
        """All stages should use the same max_episode_steps for consistent return horizons."""
        stages = load_all_stages(model_id)
        assert stages[1]["env_kwargs"]["max_episode_steps"] == stages[2]["env_kwargs"]["max_episode_steps"]


class TestCatastrophicForgettingMitigation:
    """Regression tests for curriculum configs that prevent catastrophic forgetting.

    Stage 2 must relax balance-centric reward weights below Stage 1 values.
    Keeping them equal (or higher) traps the agent in a standing posture and
    prevents locomotion learning — the "inverse forgetting" pattern documented
    in docs/investigations/TRAINING_REVIEW.md.
    """

    def test_velociraptor_mongoliensis_stage2_reduces_posture_weight(self):
        """Stage 2 posture_weight must be strictly lower than Stage 1."""
        stages = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        assert stages[2]["env_kwargs"]["posture_weight"] < stages[1]["env_kwargs"]["posture_weight"], (
            "Stage 2 posture_weight must be reduced from Stage 1 to allow forward lean during locomotion"
        )

    def test_velociraptor_mongoliensis_stage2_reduces_nosedive_weight(self):
        """Stage 2 nosedive_weight must be strictly lower than Stage 1."""
        stages = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        assert stages[2]["env_kwargs"]["nosedive_weight"] < stages[1]["env_kwargs"]["nosedive_weight"], (
            "Stage 2 nosedive_weight must be reduced from Stage 1 to allow natural walking lean"
        )

    def test_velociraptor_mongoliensis_stage2_reduces_alive_bonus(self):
        """Stage 2 alive_bonus must be lower than Stage 1."""
        stages = load_all_stages(VELOCIRAPTOR_MONGOLIENSIS)
        assert stages[2]["env_kwargs"]["alive_bonus"] < stages[1]["env_kwargs"]["alive_bonus"], (
            "Stage 2 alive_bonus must be reduced so forward velocity reward can dominate"
        )

    def test_tyrannosaurus_rex_stage2_reduces_posture_weight(self):
        """T-Rex Stage 2 posture_weight must be strictly lower than Stage 1."""
        stages = load_all_stages(TYRANNOSAURUS_REX)
        assert stages[2]["env_kwargs"]["posture_weight"] < stages[1]["env_kwargs"]["posture_weight"], (
            "T-Rex Stage 2 posture_weight must be reduced to allow locomotion"
        )

    def test_tyrannosaurus_rex_stage2_reduces_nosedive_weight(self):
        """T-Rex Stage 2 nosedive_weight must be strictly lower than Stage 1."""
        stages = load_all_stages(TYRANNOSAURUS_REX)
        assert stages[2]["env_kwargs"]["nosedive_weight"] < stages[1]["env_kwargs"]["nosedive_weight"], (
            "T-Rex Stage 2 nosedive_weight must be reduced to allow head-forward walking"
        )

    def test_tyrannosaurus_rex_stage2_reduces_alive_bonus(self):
        """T-Rex Stage 2 alive_bonus must be lower than Stage 1."""
        stages = load_all_stages(TYRANNOSAURUS_REX)
        assert stages[2]["env_kwargs"]["alive_bonus"] < stages[1]["env_kwargs"]["alive_bonus"], (
            "T-Rex Stage 2 alive_bonus must be reduced so forward velocity reward can dominate"
        )

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage2_has_warmup_config(self, model_id):
        """Stage 2 must have warmup configuration to stabilise critic during transition."""
        stages = load_all_stages(model_id)
        cur = stages[2].get("curriculum_kwargs", {})
        assert "warmup_timesteps" in cur, f"{model_id} Stage 2 missing warmup_timesteps"
        assert cur["warmup_timesteps"] > 0

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage2_has_reward_ramp_config(self, model_id):
        """Stage 2 must introduce its locomotion signal gradually: the walk's cruise ramp (decision D-D62), which
        replaced the forward_vel_weight ramp under its live command, starts the commanded speeds at a fraction."""
        stages = load_all_stages(model_id)
        cur = stages[2].get("curriculum_kwargs", {})
        assert "ramp_timesteps" not in cur and "ramp_start_value" not in cur, f"{model_id} Stage 2 is live"
        command = stages[2]["env_kwargs"]["command_config"]
        assert command.cruise_ramp_timesteps > 0, f"{model_id} Stage 2 missing cruise_ramp_timesteps"
        assert 0 < command.cruise_ramp_start_fraction < 1.0

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stage2_has_warmup_for_catastrophic_forgetting(self, model_id):
        """Stage 2 must have warmup to mitigate catastrophic forgetting (replaces LR-drop requirement)."""
        stages = load_all_stages(model_id)
        cur = stages[2].get("curriculum_kwargs", {})
        assert cur.get("warmup_timesteps", 0) > 0, (
            f"{model_id}: Stage 2 needs warmup_timesteps > 0 to mitigate catastrophic forgetting"
        )


class TestSaveStageConfig:
    """Test saving stage config to JSON."""

    def test_saves_ppo_config(self, tmp_path):
        stage_config = {
            "name": "balance",
            "description": "Stand upright",
            "env_kwargs": {"alive_bonus": 2.0, "healthy_z_range": (0.5, 1.0)},
            "ppo_kwargs": {"learning_rate": 3e-4, "batch_size": 64},
            "sac_kwargs": {"learning_rate": 1e-4},
            "curriculum_kwargs": {"min_avg_reward": 10.0},
        }
        out = save_stage_config(tmp_path / "stage1", 1, stage_config, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        assert out.exists()
        data = json.loads(out.read_text())
        assert (data["species"], data["embodiment"]) == ("velociraptor_mongoliensis", "anatomical")
        assert data["stage"] == 1
        assert data["name"] == "balance"
        assert data["algorithm"] == "PPO"
        assert data["hyperparameters"]["learning_rate"] == 3e-4
        # Tuples should be converted to lists for JSON
        assert data["reward_weights"]["healthy_z_range"] == [0.5, 1.0]
        assert data["curriculum"]["min_avg_reward"] == 10.0

    def test_saves_sac_config(self, tmp_path):
        stage_config = {
            "name": "locomotion",
            "description": "Walk forward",
            "env_kwargs": {"forward_vel_weight": 1.0},
            "ppo_kwargs": {},
            "sac_kwargs": {"learning_rate": 1e-4, "batch_size": 256},
            "curriculum_kwargs": {},
        }
        out = save_stage_config(tmp_path / "stage2", 2, stage_config, "SAC", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        data = json.loads(out.read_text())
        assert data["algorithm"] == "SAC"
        assert data["hyperparameters"]["learning_rate"] == 1e-4

    def test_saves_with_extra_metadata(self, tmp_path):
        stage_config = {
            "name": "test",
            "env_kwargs": {},
            "ppo_kwargs": {},
            "sac_kwargs": {},
            "curriculum_kwargs": {},
        }
        extra = {"seed": 42, "n_envs": 4}
        out = save_stage_config(
            tmp_path / "run", 1, stage_config, "PPO", extra=extra, model_id=VELOCIRAPTOR_MONGOLIENSIS
        )
        data = json.loads(out.read_text())
        assert data["run"]["seed"] == 42
        assert data["run"]["n_envs"] == 4

    def test_embeds_plant_identity_and_writes_sidecar(self, tmp_path):
        stage_dir = tmp_path / "stage1"
        identity = _plant_identity()
        stage_config = {
            "name": "test",
            "env_kwargs": {},
            "ppo_kwargs": {},
            "sac_kwargs": {},
            "curriculum_kwargs": {},
        }

        out = save_stage_config(
            stage_dir, 1, stage_config, "PPO", plant_identity=identity, model_id=VELOCIRAPTOR_MONGOLIENSIS
        )

        assert json.loads(out.read_text())["plant_identity"] == identity.to_dict()
        assert json.loads((stage_dir / "plant_identity.json").read_text()) == identity.to_dict()

    def test_creates_nested_directories(self, tmp_path):
        stage_config = {"name": "t", "env_kwargs": {}, "ppo_kwargs": {}, "sac_kwargs": {}, "curriculum_kwargs": {}}
        out = save_stage_config(tmp_path / "a" / "b" / "c", 1, stage_config, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        assert out.exists()

    def test_includes_gpu_info_when_available(self, tmp_path):
        stage_config = {"name": "t", "env_kwargs": {}, "ppo_kwargs": {}, "sac_kwargs": {}, "curriculum_kwargs": {}}
        fake_gpu = {
            "gpu_model": "A100",
            "gpu_full_name": "NVIDIA A100-SXM4-40GB",
            "gpu_memory_gb": 40.0,
            "cuda_version": "12.1",
        }
        with patch("environments.shared.config._detect_gpu_info", return_value=fake_gpu):
            out = save_stage_config(tmp_path / "gpu_run", 1, stage_config, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        data = json.loads(out.read_text())
        assert data["gpu"]["gpu_model"] == "A100"
        assert data["gpu"]["gpu_memory_gb"] == 40.0
        assert data["gpu"]["cuda_version"] == "12.1"

    def test_omits_gpu_key_when_no_gpu(self, tmp_path):
        stage_config = {"name": "t", "env_kwargs": {}, "ppo_kwargs": {}, "sac_kwargs": {}, "curriculum_kwargs": {}}
        with patch("environments.shared.config._detect_gpu_info", return_value={}):
            out = save_stage_config(tmp_path / "cpu_run", 1, stage_config, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        data = json.loads(out.read_text())
        assert "gpu" not in data


class TestDetectGpuInfo:
    """Tests for GPU detection with torch and nvidia-smi fallback."""

    def test_torch_reports_24gb_using_total_memory(self):
        cuda = MagicMock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "NVIDIA RTX 4090"
        cuda.get_device_properties.return_value = SimpleNamespace(total_memory=24_000_000_000)
        fake_torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.1"))

        with (
            patch.dict("sys.modules", {"torch": fake_torch}),
            patch("environments.shared.config._detect_gpu_info_nvidia_smi") as mock_fallback,
        ):
            result = _detect_gpu_info()

        assert result == {
            "gpu_model": "RTX",
            "gpu_full_name": "NVIDIA RTX 4090",
            "gpu_memory_gb": 24.0,
            "cuda_version": "12.1",
        }
        mock_fallback.assert_not_called()

    def test_falls_back_to_nvidia_smi_when_torch_unavailable(self):
        fake_smi = {
            "gpu_model": "T4",
            "gpu_full_name": "Tesla T4",
            "gpu_memory_gb": 15.0,
            "driver_version": "535.104.05",
        }
        with (
            patch.dict("sys.modules", {"torch": None}),
            patch("environments.shared.config._detect_gpu_info_nvidia_smi", return_value=fake_smi),
        ):
            result = _detect_gpu_info()
        assert result["gpu_model"] == "T4"
        assert result["gpu_memory_gb"] == 15.0

    def test_device_property_lookup_failure_falls_back_to_nvidia_smi(self):
        cuda = MagicMock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "NVIDIA RTX 4090"
        cuda.get_device_properties.side_effect = RuntimeError("CUDA device query failed")
        fake_torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.1"))
        fake_smi = {
            "gpu_model": "RTX",
            "gpu_full_name": "NVIDIA RTX 4090",
            "gpu_memory_gb": 24.0,
            "driver_version": "555.42",
        }

        with (
            patch.dict("sys.modules", {"torch": fake_torch}),
            patch("environments.shared.config._detect_gpu_info_nvidia_smi", return_value=fake_smi),
        ):
            result = _detect_gpu_info()

        assert result == fake_smi

    def test_nvidia_smi_parses_output(self):
        import subprocess

        fake_result = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="Tesla T4, 15360, 535.104.05\n", stderr=""
        )
        with patch("subprocess.run", return_value=fake_result):
            result = _detect_gpu_info_nvidia_smi()
        assert result["gpu_model"] == "T4"
        assert result["gpu_full_name"] == "Tesla T4"
        assert result["gpu_memory_gb"] == 15.0
        assert result["driver_version"] == "535.104.05"

    def test_nvidia_smi_returns_empty_on_failure(self):
        import subprocess

        fake_result = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not found")
        with patch("subprocess.run", return_value=fake_result):
            result = _detect_gpu_info_nvidia_smi()
        assert result == {}

    def test_nvidia_smi_returns_empty_when_not_installed(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = _detect_gpu_info_nvidia_smi()
        assert result == {}


class TestGetGitCommit:
    """Git-commit capture for stage-config reproducibility."""

    def test_returns_commit_hash(self):
        import subprocess

        fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="abc123def456\n", stderr="")
        with patch("subprocess.run", return_value=fake):
            assert get_git_commit() == "abc123def456"

    def test_falls_back_to_github_sha(self, monkeypatch):
        import subprocess

        monkeypatch.setenv("GITHUB_SHA", "ci-sha-789")
        fake = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not a git repo")
        with patch("subprocess.run", return_value=fake):
            assert get_git_commit() == "ci-sha-789"

    def test_unknown_when_no_git_and_no_env(self, monkeypatch):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert get_git_commit() == "unknown"


class TestAppendStageResultCsv:
    """Test CSV append helper."""

    def test_creates_new_csv(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        data = {"stage": 1, "reward": 10.5, "passed": True}
        result = append_stage_result_csv(csv_path, data)
        assert result == csv_path
        assert csv_path.exists()
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["stage"] == "1"
        assert rows[0]["reward"] == "10.5"

    def test_appends_to_existing_csv(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        append_stage_result_csv(csv_path, {"stage": 1, "reward": 10.0})
        append_stage_result_csv(csv_path, {"stage": 2, "reward": 20.0})
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[1]["stage"] == "2"

    def test_expands_header_for_new_keys(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        append_stage_result_csv(csv_path, {"stage": 1, "reward": 10.0})
        append_stage_result_csv(csv_path, {"stage": 2, "reward": 20.0, "velocity": 1.5})
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            assert "velocity" in reader.fieldnames
            rows = list(reader)
        assert len(rows) == 2
        assert rows[1]["velocity"] == "1.5"


class TestStageFileResolution:
    """Integer stages resolve through the manifest; a model without one is refused (no synthesizer, D-D33)."""

    def test_a_model_without_a_stage_manifest_is_refused(self, tmp_path):
        from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

        model_dir = PILOT.path(tmp_path / "configs")
        model_dir.mkdir(parents=True)
        (model_dir / "stance.toml").write_text("")
        with pytest.raises(StageManifestError, match="declares no stage manifest"):
            load_stage_manifest(PILOT, configs_dir=tmp_path / "configs")


class TestLoadStageConfigTableValidation:
    """Review CF4: a misspelled top-level table must fail, never load as empty.

    ``[environment]`` for ``[env]`` used to yield ``env_kwargs == {}`` with no
    warning, and the stage trained on constructor defaults — a different
    experiment — while ``save_stage_config`` back-filled those defaults into
    ``stage_config.json`` and hid the omission.
    """

    @staticmethod
    def _write(tmp_path, body):
        path = tmp_path / "stage.toml"
        path.write_text(body)
        return path

    def test_misspelled_env_table_is_rejected_by_name(self, tmp_path):
        path = self._write(
            tmp_path,
            '[stage]\nname = "x"\n\n[environment]\nalive_bonus = 1.0\n\n[ppo]\nlearning_rate = 1e-4\n',
        )
        with pytest.raises(ValueError) as excinfo:
            load_stage_config("ignored", 1, config_path=str(path))
        message = str(excinfo.value)
        assert str(path) in message
        assert "['environment']" in message
        assert "'env'" in message and "'curriculum'" in message

    def test_misspelled_algorithm_table_is_rejected(self, tmp_path):
        path = self._write(
            tmp_path,
            '[stage]\nname = "x"\n\n[env]\nalive_bonus = 1.0\n\n[ppo_config]\nlearning_rate = 1e-4\n',
        )
        with pytest.raises(ValueError, match=r"\['ppo_config'\]"):
            load_stage_config("ignored", 1, config_path=str(path))

    def test_a_retired_jax_table_is_rejected(self, tmp_path):
        """D-D17 retired the JAX/MJX trainer that read ``[jax]``; a stage that still declares it is refused."""
        path = self._write(
            tmp_path,
            '[stage]\nname = "x"\n\n[env]\nalive_bonus = 1.0\n\n[ppo]\nlearning_rate = 1e-4\n\n'
            "[jax]\nlearning_rate = 3e-4\n\n[jax.policy_kwargs]\nnet_arch = [512, 256]\n",
        )
        with pytest.raises(ValueError, match=r"unknown top-level table\(s\) \['jax'\]"):
            load_stage_config("ignored", 1, config_path=str(path))

    @pytest.mark.parametrize(
        "spelling",
        [
            "\n[curriculum.jax]\nmin_avg_reward = 40.0\n",
            "jax = { min_avg_reward = 40.0 }\n",
            "jax.min_avg_reward = 40.0\n",
            "jax = 40.0\n",
        ],
        ids=["sub-table", "inline-table", "dotted-key", "scalar"],
    )
    def test_a_retired_curriculum_jax_table_is_rejected(self, tmp_path, spelling):
        """The JAX gate override went with the trainer that applied it (D-D17); the loader refuses it on every
        path, the SB3 notebook's ``load_all_stages`` included, however the TOML spells it."""
        path = self._write(
            tmp_path,
            '[stage]\nname = "x"\n\n[env]\nalive_bonus = 1.0\n\n[ppo]\nlearning_rate = 1e-4\n\n'
            '[curriculum]\ngate_schema_version = 1\ngate_kind = "reward_and_length/v1"\nmin_avg_reward = 100.0\n'
            + spelling,
        )
        with pytest.raises(ValueError) as excinfo:
            load_stage_config("ignored", 1, config_path=str(path))
        message = str(excinfo.value)
        assert message.startswith(f"{path}: [curriculum.jax] is refused")
        assert "D-D17 retired" in message

    @pytest.mark.parametrize(
        ("toml", "tables"),
        [
            ('curriculum = [["timesteps", 100], ["jax", { min_avg_reward = 40.0 }]]\n', "[curriculum]"),
            ("[[curriculum]]\njax = 1\ntimesteps = 2\n", "[curriculum]"),
            ('env = 3\nppo = "fast"\n', "[env], [ppo]"),
            ('stage = ["x"]\n', "[stage]"),
        ],
        ids=["array-of-pairs", "array-of-tables", "scalars", "array"],
    )
    def test_a_stage_table_written_as_anything_but_a_table_is_rejected(self, tmp_path, toml, tables):
        """``dict()`` turned an array of pairs or of tables into a mapping, so a ``jax`` key got past the
        ``[curriculum.jax]`` refusal; every stage table must now be a TOML table."""
        path = self._write(tmp_path, toml)
        with pytest.raises(ValueError) as excinfo:
            load_stage_config("ignored", 1, config_path=str(path))
        assert str(excinfo.value).startswith(f"{path}: {tables} must be a TOML table, not ")

    def test_empty_env_table_warns(self, tmp_path, caplog):
        path = self._write(tmp_path, '[stage]\nname = "x"\n\n[ppo]\nlearning_rate = 1e-4\n')
        with caplog.at_level(logging.WARNING, logger="environments.shared.config"):
            config = load_stage_config("ignored", 1, config_path=str(path))
        assert config["env_kwargs"] == {}
        assert any("no [env] table" in record.message for record in caplog.records)

    def test_missing_algorithm_tables_warn(self, tmp_path, caplog):
        path = self._write(tmp_path, '[stage]\nname = "x"\n\n[env]\nalive_bonus = 1.0\n')
        with caplog.at_level(logging.WARNING, logger="environments.shared.config"):
            load_stage_config("ignored", 1, config_path=str(path))
        assert any("no algorithm table" in record.message for record in caplog.records)

    @pytest.mark.parametrize("model_id", model_ids(), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_every_committed_stage_config_still_loads_quietly(self, model_id, caplog):
        from environments.shared.stage_manifest import load_stage_manifest

        with caplog.at_level(logging.WARNING, logger="environments.shared.config"):
            for entry in load_stage_manifest(model_id).stages:
                config = load_stage_config(model_id, entry.reference)
                assert config["env_kwargs"], f"{model_id}/{entry.config_file} loaded an empty [env]"
        assert not [r for r in caplog.records if "no [env] table" in r.message or "no algorithm table" in r.message]


class TestStageConfigExtends:
    """CU-13: a stage TOML inherits the tables it lists from a parent stage through ``extends``.

    Each case builds a tmp configs root whose model ``PILOT`` declares
    stance, recovery and push in its manifest, and loads by explicit path:
    the parent resolves through the file's own directory, never the model
    argument or the repository's configs.
    """

    PARENT = (
        '[stage]\nname = "balance"\ndescription = "stand"\n\n'
        "[env]\nalive_bonus = 1.0\nfall_penalty = -10.0\nmax_episode_steps = 1000\n\n"
        "[ppo]\nlearning_rate = 3e-5\nent_coef_decay_timesteps = 7000000\ntarget_kl = 0.03\n\n"
        "[ppo.policy_kwargs]\nnet_arch = [512, 256]\nlog_std_init = -2.0\n\n"
        "[sac]\nlearning_rate = 3e-4\nbatch_size = 256\n\n"
        '[curriculum]\ngate_kind = "stance_quality/v1"\ntimesteps = 11000000\n'
    )

    def _tree(self, tmp_path, recovery, *, stance=None, push=None):
        from environments.shared.stage_manifest import STAGE_MANIFEST_SCHEMA_V1

        species_dir = PILOT.path(tmp_path / "configs")
        species_dir.mkdir(parents=True)
        (species_dir / "stages.toml").write_text(
            f'schema = "{STAGE_MANIFEST_SCHEMA_V1}"\n'
            '[[stages]]\nid = "stance"\nconfig = "stance.toml"\nlegacy_number = 1\n'
            '[[stages]]\nid = "recovery"\nconfig = "recovery.toml"\n'
            '[[stages]]\nid = "push"\nconfig = "push.toml"\n'
        )
        (species_dir / "stance.toml").write_text(self.PARENT if stance is None else stance)
        (species_dir / "recovery.toml").write_text(recovery)
        (species_dir / "push.toml").write_text('[stage]\nname = "push"\n' if push is None else push)
        return species_dir

    def _load(self, species_dir, stage_file="recovery.toml"):
        return load_stage_config(PILOT, "ignored", config_path=str(species_dir / stage_file))

    def test_only_the_listed_tables_are_inherited(self, tmp_path):
        species_dir = self._tree(
            tmp_path,
            'extends = { stage = "stance", tables = ["env"] }\n\n'
            '[stage]\nname = "recovery"\n\n[ppo]\nlearning_rate = 1e-5\n\n[curriculum]\ntimesteps = 3000000\n',
        )
        config = self._load(species_dir)
        assert config["name"] == "recovery" and config["description"] == ""
        assert config["env_kwargs"] == {"alive_bonus": 1.0, "fall_penalty": -10.0, "max_episode_steps": 1000}
        assert config["ppo_kwargs"] == {"learning_rate": 1e-5}
        assert config["sac_kwargs"] == {}
        assert config["curriculum_kwargs"] == {"timesteps": 3000000}

    def test_child_keys_override_in_place_and_new_keys_are_appended(self, tmp_path):
        species_dir = self._tree(
            tmp_path,
            'extends = { stage = "stance", tables = ["stage", "env", "ppo", "sac"] }\n\n'
            '[stage]\nname = "recovery"\n\n'
            '[env]\nreset_noise_scale = 0.01\nfall_penalty = -25.0\nperturbation_direction = "uniform_horizontal"\n\n'
            "[ppo]\nent_coef_decay_timesteps = 2000000\n\n[curriculum]\ntimesteps = 3000000\n",
        )
        config = self._load(species_dir)
        assert (config["name"], config["description"]) == ("recovery", "stand")
        assert list(config["env_kwargs"].items()) == [
            ("alive_bonus", 1.0),
            ("fall_penalty", -25.0),
            ("max_episode_steps", 1000),
            ("reset_noise_scale", 0.01),
            ("perturbation_direction", "uniform_horizontal"),
        ]
        assert list(config["ppo_kwargs"]) == ["learning_rate", "ent_coef_decay_timesteps", "target_kl", "policy_kwargs"]
        assert config["ppo_kwargs"]["ent_coef_decay_timesteps"] == 2000000
        # A nested table the child does not declare comes over whole, in order.
        assert list(config["ppo_kwargs"]["policy_kwargs"].items()) == [("net_arch", [512, 256]), ("log_std_init", -2.0)]
        assert config["sac_kwargs"] == {"learning_rate": 3e-4, "batch_size": 256}
        # [curriculum] is never inherited: the child's own, and only it.
        assert config["curriculum_kwargs"] == {"timesteps": 3000000}

    def test_a_nested_table_the_child_declares_replaces_the_parents_whole(self, tmp_path):
        species_dir = self._tree(
            tmp_path,
            'extends = { stage = "stance", tables = ["env", "ppo"] }\n\n[ppo.policy_kwargs]\nnet_arch = [64, 64]\n',
        )
        ppo = self._load(species_dir)["ppo_kwargs"]
        assert ppo["policy_kwargs"] == {"net_arch": [64, 64]}
        assert list(ppo) == ["learning_rate", "ent_coef_decay_timesteps", "target_kl", "policy_kwargs"]

    @pytest.mark.parametrize(
        ("tables", "refused"),
        [
            ('["env", "curriculum"]', "['curriculum']"),
            ('["env", "jax"]', "['jax']"),
            ('["environment"]', "['environment']"),
        ],
    )
    def test_curriculum_and_unknown_tables_are_refused(self, tmp_path, tables, refused):
        species_dir = self._tree(
            tmp_path, f'extends = {{ stage = "stance", tables = {tables} }}\n\n[stage]\nname = "r"\n'
        )
        with pytest.raises(ValueError, match=re.escape(f"extends cannot inherit {refused}")) as excinfo:
            self._load(species_dir)
        assert str(species_dir / "recovery.toml") in str(excinfo.value)
        assert "never [curriculum]" in str(excinfo.value)

    def test_a_chained_extends_is_refused(self, tmp_path):
        species_dir = self._tree(
            tmp_path,
            'extends = { stage = "stance", tables = ["env"] }\n\n[stage]\nname = "recovery"\n',
            push='extends = { stage = "recovery", tables = ["env"] }\n\n[stage]\nname = "push"\n',
        )
        assert self._load(species_dir)["env_kwargs"]["alive_bonus"] == 1.0
        with pytest.raises(ValueError, match="which itself extends another stage; extends is one level deep"):
            self._load(species_dir, "push.toml")

    def test_a_stage_extending_itself_is_refused(self, tmp_path):
        species_dir = self._tree(tmp_path, 'extends = { stage = "recovery", tables = ["env"] }\n')
        with pytest.raises(ValueError, match="itself extends another stage"):
            self._load(species_dir)

    def test_a_missing_parent_id_is_refused(self, tmp_path):
        species_dir = self._tree(tmp_path, 'extends = { stage = "balance", tables = ["env"] }\n')
        with pytest.raises(ValueError, match="extends stage 'balance'.*this stage manifest has no stage 'balance'"):
            self._load(species_dir)

    def test_a_listed_table_the_parent_lacks_is_refused(self, tmp_path):
        stance = self.PARENT.replace("[sac]\nlearning_rate = 3e-4\nbatch_size = 256\n\n", "")
        species_dir = self._tree(tmp_path, 'extends = { stage = "stance", tables = ["env", "sac"] }\n', stance=stance)
        with pytest.raises(ValueError, match=r"extends lists \[sac\], which .*stance\.toml does not declare"):
            self._load(species_dir)

    @pytest.mark.parametrize(
        "value",
        [
            '"stance"',
            '{ stage = "stance" }',
            '{ tables = ["env"] }',
            '{ stage = "stance", tables = "env" }',
            '{ stage = 1, tables = ["env"] }',
            '{ stage = "stance", tables = [] }',
            '{ stage = "stance", tables = ["env", "env"] }',
            '{ stage = "stance", tables = [1] }',
            '{ stage = "stance", tables = ["env"], depth = 2 }',
        ],
    )
    def test_a_malformed_value_is_refused(self, tmp_path, value):
        species_dir = self._tree(tmp_path, f"extends = {value}\n\n[stage]\nname = 'r'\n")
        with pytest.raises(ValueError, match=r'extends must be \{ stage = "<stage id>", tables = \['):
            self._load(species_dir)

    @pytest.mark.parametrize("in_parent", [False, True], ids=["child", "parent"])
    @pytest.mark.parametrize(
        ("header", "where"),
        [("[stage]", "stage"), ("[ppo.policy_kwargs]", "ppo.policy_kwargs"), ("[[env.zones]]", "env.zones")],
        ids=["table", "sub-table", "array-of-tables"],
    )
    def test_extends_written_inside_a_table_is_refused(self, tmp_path, header, where, in_parent):
        # Unchecked, the child's would be silently ignored (nothing inherited)
        # and the parent's merged into the child's resolved tables.
        misplaced = f'{header}\nname = "x"\nextends = {{ stage = "stance", tables = ["env"] }}\n'
        if in_parent:
            stance = f"[env]\nalive_bonus = 1.0\n\n{misplaced}"
            species_dir = self._tree(tmp_path, 'extends = { stage = "stance", tables = ["env"] }\n', stance=stance)
        else:
            species_dir = self._tree(tmp_path, misplaced)
        at_fault = species_dir / ("stance.toml" if in_parent else "recovery.toml")
        refusal = f"{at_fault}: extends is declared inside ['{where}']; it is a top-level key"
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
            self._load(species_dir)

    def test_a_copy_outside_its_model_directory_fails_clearly(self, tmp_path):
        species_dir = self._tree(tmp_path, 'extends = { stage = "stance", tables = ["env"] }\n')
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        copied = elsewhere / "recovery.toml"
        copied.write_text((species_dir / "recovery.toml").read_text())
        with pytest.raises(ValueError, match="loads only from its model directory") as excinfo:
            load_stage_config(PILOT, "recovery", config_path=str(copied))
        assert str(copied) in str(excinfo.value)

    def test_the_warnings_judge_the_resolved_tables(self, tmp_path, caplog):
        inherits = self._tree(tmp_path, 'extends = { stage = "stance", tables = ["env", "ppo"] }\n')
        with caplog.at_level(logging.WARNING, logger="environments.shared.config"):
            self._load(inherits)
        assert not [r for r in caplog.records if "no [env] table" in r.message or "no algorithm table" in r.message]

        caplog.clear()
        bare = self._tree(tmp_path / "bare", 'extends = { stage = "stance", tables = ["stage"] }\n')
        with caplog.at_level(logging.WARNING, logger="environments.shared.config"):
            config = self._load(bare)
        assert config["name"] == "balance" and config["env_kwargs"] == {}
        assert any("no [env] table" in r.message for r in caplog.records)
        assert any("no algorithm table" in r.message for r in caplog.records)


def _sb3_style_zip(path, data):
    """An SB3 checkpoint archive's shape: a JSON ``data`` member beside the weights."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps(data))
        archive.writestr("policy.pth", b"weights")
    return path


class TestSaveStageConfigLoadLineage:
    """Review RP4: the run block records where a stage's weights came from.

    The audit reads exactly ``load_path`` / ``load_mode`` /
    ``parent_checkpoint_sha256`` / ``parent_task_sha256`` /
    ``parent_run_id`` and audits each key when present, so a from-scratch
    stage writes none of them, an unfingerprinted parent leaves the task
    digest out rather than null, and a parent from this run leaves
    ``parent_run_id`` out (BEHAVIOR_RECIPES_PLAN §4.2: it is written only
    for a certified ancestor reused from ANOTHER run).
    """

    STAGE_CONFIG = {"name": "t", "env_kwargs": {}, "ppo_kwargs": {}, "sac_kwargs": {}, "curriculum_kwargs": {}}

    def _run_block(self, tmp_path, **kwargs):
        out = save_stage_config(
            tmp_path / "run",
            1,
            self.STAGE_CONFIG,
            "PPO",
            extra={"seed": 1},
            **kwargs,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
        )
        return json.loads(out.read_text())["run"]

    def test_from_scratch_records_no_lineage_keys(self, tmp_path):
        """Re-pinned for decision D-A21: the run block is *extra* plus the recipe digest every
        stage records (``hyperparameters_sha256`` is not a lineage key); it was ``{"seed": 1}``
        alone before the digest existed."""
        run = self._run_block(tmp_path)
        assert run == {"seed": 1, "hyperparameters_sha256": hyperparameters_sha256(self.STAGE_CONFIG, "PPO")}
        assert not set(LOAD_LINEAGE_KEYS) & set(run)

    def test_from_scratch_without_extra_writes_only_the_digest_in_the_run_block(self, tmp_path):
        """Re-pinned for decision D-A21 (was "writes no run block"): the digest is recorded
        unconditionally, so the run block always exists and, without *extra* or a load, holds
        exactly it — still none of the lineage keys, still no label."""
        out = save_stage_config(tmp_path / "run", 1, self.STAGE_CONFIG, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS)
        run = json.loads(out.read_text())["run"]
        assert set(run) == {"hyperparameters_sha256"}
        assert run["hyperparameters_sha256"] == hyperparameters_sha256(self.STAGE_CONFIG, "PPO")

    def test_loaded_checkpoint_records_the_lineage_keys(self, tmp_path):
        from environments.shared.result_bundle import sha256_file
        from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE

        digest = "sha256:" + "a" * 64
        parent = _sb3_style_zip(tmp_path / "best_model.zip", {MODEL_TASK_ATTRIBUTE: {"task_sha256": digest}})
        run = self._run_block(tmp_path, load_path=str(parent), load_mode="initialize_next_stage")
        assert run["seed"] == 1
        assert run["load_path"] == str(parent)
        assert run["load_mode"] == "initialize_next_stage"
        assert run["parent_checkpoint_sha256"] == sha256_file(parent)
        assert run["parent_task_sha256"] == digest
        # A same-run handoff (and a plain --load) never names a parent run.
        assert "parent_run_id" not in run

    def test_a_cross_run_parent_records_its_run_id(self, tmp_path):
        parent = _sb3_style_zip(tmp_path / "best_model.zip", {})
        run = self._run_block(
            tmp_path, load_path=str(parent), load_mode="initialize_next_stage", parent_run_id="20260901_120000"
        )
        assert run["parent_run_id"] == "20260901_120000"
        for absent in ("", None):
            run = self._run_block(
                tmp_path, load_path=str(parent), load_mode="initialize_next_stage", parent_run_id=absent
            )
            assert "parent_run_id" not in run
        # Without a load there is no lineage at all, whatever else is passed.
        assert "parent_run_id" not in self._run_block(tmp_path, parent_run_id="20260901_120000")

    def test_load_lineage_keys_cover_parent_run_id(self, tmp_path):
        from environments.shared.result_bundle import audit

        assert LOAD_LINEAGE_KEYS[-1] == "parent_run_id"
        assert set(audit._LOAD_LINEAGE_KEYS) == set(LOAD_LINEAGE_KEYS)
        # The audit's rule for the new key: present means a non-empty string.
        base = {"load_path": "01_stance/models/best_model.zip", "load_mode": "initialize_next_stage"}
        _, problems = audit._audit_load_lineage(
            {**base, "parent_run_id": "20260901_120000"}, stage=2, run_path=tmp_path, declared_hashes={}
        )
        assert problems == []
        for bad in ("", "  ", 5, None):
            _, problems = audit._audit_load_lineage(
                {**base, "parent_run_id": bad}, stage=2, run_path=tmp_path, declared_hashes={}
            )
            assert problems == ["stage 2 config run.parent_run_id must be a non-empty string"], bad

    def test_stem_load_path_is_recorded_as_the_zip_it_hashes(self, tmp_path):
        """SB3 loads ``<stem>.zip``; the manifest hashes the ``.zip``.

        A stem recorded as given never matched a manifest key, so the audit's
        parent-hash cross-check never fired for any real SB3 producer
        (train_curriculum and the notebook both hand SB3 a stem).
        """
        from environments.shared.result_bundle import sha256_file

        parent = _sb3_style_zip(tmp_path / "stage1_final.zip", {})
        run = self._run_block(tmp_path, load_path=str(tmp_path / "stage1_final"), load_mode="resume_same_stage")
        assert run["load_path"] == str(parent)
        assert run["parent_checkpoint_sha256"] == sha256_file(parent)

    def test_a_relative_stem_stays_relative(self, tmp_path, monkeypatch):
        (tmp_path / "stage1" / "models").mkdir(parents=True)
        _sb3_style_zip(tmp_path / "stage1" / "models" / "best_model.zip", {})
        monkeypatch.chdir(tmp_path)
        run = self._run_block(tmp_path, load_path="stage1/models/best_model", load_mode="initialize_next_stage")
        assert run["load_path"] == "stage1/models/best_model.zip"

    def test_an_explicit_zip_path_is_recorded_verbatim(self, tmp_path):
        parent = _sb3_style_zip(tmp_path / "best_model.zip", {})
        run = self._run_block(tmp_path, load_path=str(parent), load_mode="resume_same_stage")
        assert run["load_path"] == str(parent)

    def test_unfingerprinted_parent_omits_the_task_digest(self, tmp_path):
        parent = _sb3_style_zip(tmp_path / "old.zip", {"n_steps": 2048})
        run = self._run_block(tmp_path, load_path=str(parent), load_mode="resume_same_stage")
        assert "parent_task_sha256" not in run
        assert run["parent_checkpoint_sha256"].startswith("sha256:")

    def test_non_sb3_parent_records_the_file_hash_only(self, tmp_path):
        from environments.shared.result_bundle import sha256_file

        parent = tmp_path / "best_model.pkl"
        parent.write_bytes(b"not a zip")
        run = self._run_block(tmp_path, load_path=str(parent), load_mode="initialize_next_stage")
        assert run["parent_checkpoint_sha256"] == sha256_file(parent)
        assert "parent_task_sha256" not in run

    def test_missing_checkpoint_fails_closed(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="checkpoint not found"):
            self._run_block(tmp_path, load_path=str(tmp_path / "nope.zip"), load_mode="resume_same_stage")

    def _entered_from_parent(self, tmp_path, *, parent_run_id="20260901_120000"):
        """A stage record that entered from its parent's handoff, plus a periodic checkpoint of its own."""
        from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE

        parent = _sb3_style_zip(
            tmp_path / "stance_final.zip", {MODEL_TASK_ATTRIBUTE: {"task_sha256": "sha256:" + "a" * 64}}
        )
        entered = self._run_block(
            tmp_path, load_path=str(parent), load_mode="initialize_next_stage", parent_run_id=parent_run_id
        )
        periodic = _sb3_style_zip(tmp_path / "stage2_100_steps.zip", {})
        return parent, entered, periodic

    def test_a_same_stage_resume_keeps_the_edge_it_entered_on(self, tmp_path):
        """A ``resume_same_stage`` re-save of a stage that entered from its parent keeps every
        lineage key of that edge (``parent_checkpoint_sha256`` is what ancestors rule 4 chains on
        and the audit cross-checks) and records the continued-from checkpoint under the
        ``RESUME_LINEAGE_KEYS`` instead — before this, the re-save the notebook's RESUME cell and
        ``train --load <periodic> --load-mode resume_same_stage`` make replaced the edge with the
        periodic checkpoint, so a resumed-then-judged node could never be reused."""
        from environments.shared.result_bundle import sha256_file

        _, entered, periodic = self._entered_from_parent(tmp_path)
        edge = {key: entered[key] for key in LOAD_LINEAGE_KEYS}
        assert edge["load_mode"] == "initialize_next_stage" and edge["parent_run_id"] == "20260901_120000"

        resumed = self._run_block(tmp_path, load_path=str(periodic), load_mode="resume_same_stage")
        assert {key: resumed[key] for key in LOAD_LINEAGE_KEYS} == edge
        assert resumed["resume_load_path"] == str(periodic)
        assert resumed["resume_checkpoint_sha256"] == sha256_file(periodic)
        assert set(RESUME_LINEAGE_KEYS) == {"resume_load_path", "resume_checkpoint_sha256"}
        assert not set(RESUME_LINEAGE_KEYS) & set(LOAD_LINEAGE_KEYS)

        # A second resume (another runtime cap) still keeps the edge and re-points the resume keys.
        later = _sb3_style_zip(tmp_path / "stage2_200_steps.zip", {})
        resumed_again = self._run_block(tmp_path, load_path=str(later), load_mode="resume_same_stage")
        assert {key: resumed_again[key] for key in LOAD_LINEAGE_KEYS} == edge
        assert resumed_again["resume_load_path"] == str(later)
        assert resumed_again["resume_checkpoint_sha256"] == sha256_file(later)

    def test_a_resumed_node_still_chains_onto_its_parent(self, tmp_path):
        """The reuse rule's chain check reads the kept edge: the resumed stage descends from the
        parent it entered from, and from nothing else."""
        from environments.shared.ancestors import AncestorReuseError, _check_chain
        from environments.shared.result_bundle import sha256_file
        from environments.shared.stage_manifest import load_stage_manifest

        parent, _, periodic = self._entered_from_parent(tmp_path)
        self._run_block(tmp_path, load_path=str(periodic), load_mode="resume_same_stage")
        locomotion = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).by_id("locomotion")
        _check_chain(tmp_path / "run", entry=locomotion, parent_model_sha256=sha256_file(parent))
        with pytest.raises(AncestorReuseError, match="a certified node is reusable only on top of the parent"):
            _check_chain(tmp_path / "run", entry=locomotion, parent_model_sha256=sha256_file(periodic))

    def test_a_resume_records_its_load_as_lineage_only_over_a_record_without_one(self, tmp_path):
        """A from-scratch root's first resume, a resume over an unreadable record, and a fresh
        ``initialize_next_stage`` entry record the load under the lineage keys, with no resume keys.
        Re-pinned 2026-11-24 (the resume-path cleanup): a resume over a record that holds a load keeps
        it, a root's as an entered stage's edge, and records its own under the resume keys; before, a
        resume of a resumed root replaced the root's lineage with its newest checkpoint, which hid a
        root's first ``--load`` from ``run_exclusions`` rule (d)."""
        from environments.shared.result_bundle import sha256_file

        periodic = _sb3_style_zip(tmp_path / "stage1_100_steps.zip", {})
        # A root that loads its own periodic checkpoint: nothing entered, nothing kept.
        self._run_block(tmp_path)
        run = self._run_block(tmp_path, load_path=str(periodic), load_mode="resume_same_stage")
        assert run["load_path"] == str(periodic) and run["load_mode"] == "resume_same_stage"
        assert run["parent_checkpoint_sha256"] == sha256_file(periodic)
        assert not set(RESUME_LINEAGE_KEYS) & set(run)
        # A resume of a resumed root keeps the load its record holds and records its own apart.
        later = _sb3_style_zip(tmp_path / "stage1_200_steps.zip", {})
        run = self._run_block(tmp_path, load_path=str(later), load_mode="resume_same_stage")
        assert run["load_path"] == str(periodic) and run["parent_checkpoint_sha256"] == sha256_file(periodic)
        assert run["resume_load_path"] == str(later) and run["resume_checkpoint_sha256"] == sha256_file(later)
        # An unreadable record reads as "no edge".
        (tmp_path / "run" / "stage_config.json").write_text("{not json")
        run = self._run_block(tmp_path, load_path=str(periodic), load_mode="resume_same_stage")
        assert run["load_mode"] == "resume_same_stage" and not set(RESUME_LINEAGE_KEYS) & set(run)
        # Entering from a parent never reads the old record: the new edge replaces it outright.
        self._entered_from_parent(tmp_path)
        other = _sb3_style_zip(tmp_path / "other_stance.zip", {})
        run = self._run_block(tmp_path, load_path=str(other), load_mode="initialize_next_stage")
        assert run["load_path"] == str(other) and run["parent_checkpoint_sha256"] == sha256_file(other)
        assert "parent_run_id" not in run and not set(RESUME_LINEAGE_KEYS) & set(run)

    def test_the_audit_tolerates_the_resume_keys_and_checks_the_kept_edge(self, tmp_path):
        from environments.shared.result_bundle import audit, sha256_file

        parent, _, periodic = self._entered_from_parent(tmp_path, parent_run_id=None)
        resumed = self._run_block(tmp_path, load_path=str(periodic), load_mode="resume_same_stage")
        lineage, problems = audit._audit_load_lineage(
            resumed, stage=2, run_path=tmp_path, declared_hashes={"stance_final.zip": sha256_file(parent)}
        )
        assert problems == [] and lineage["parent_checkpoint_sha256"] == sha256_file(parent)
        assert not set(RESUME_LINEAGE_KEYS) & set(lineage), "the resume keys are not lineage"
        _, problems = audit._audit_load_lineage(
            resumed, stage=2, run_path=tmp_path, declared_hashes={"stance_final.zip": "sha256:" + "0" * 64}
        )
        assert len(problems) == 1 and "parent_checkpoint_sha256" in problems[0]

    def test_the_notebook_records_lineage_from_a_resolved_load_mode(self):
        """The notebook's ``train_stage`` trains through ``train_base.train`` (consolidation PR-14c), whose
        config save must pass the lineage keys, the notebook's ``parent_run_id`` included.

        Re-pinned for the behavior-chain loop (Phase A WS5): the load mode is
        DECLARED by every caller — the chain loop passes the node's edge, the
        RESUME cell ``resume_same_stage`` — and never inferred, so the former
        ordering pin (``if task_load_mode is None:`` before the save) became a
        no-inference pin: no inference block at all, ``task_load_mode`` a
        required keyword-only argument, and no position-keyed name anywhere.
        """
        repo_root = Path(__file__).resolve().parents[3]
        cell = first_code_cell(repo_root / "notebooks" / "sb3_training.ipynb", "def train_stage(")
        train_src = (repo_root / "environments" / "shared" / "train_base.py").read_text(encoding="utf-8")
        save_call = train_src.index("    save_stage_config(\n        log_path,")
        call_text = train_src[save_call : train_src.index("\n    )\n", save_call)]
        assert "load_path=load_path" in call_text
        assert "load_mode=task_load_mode if load_path else None" in call_text
        assert "parent_run_id=parent_run_id" in call_text
        assert "parent_run_id=parent_run_id" in cell and "task_load_mode=task_load_mode" in cell
        assert "if task_load_mode is None:" not in cell
        tree = ast.parse(cell)
        train_stage = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_stage")
        kwonly = [arg.arg for arg in train_stage.args.kwonlyargs]
        assert "task_load_mode" in kwonly, "task_load_mode must be keyword-only"
        assert train_stage.args.kw_defaults[kwonly.index("task_load_mode")] is None, "task_load_mode has no default"
        assert not any(isinstance(n, ast.Name) and n.id == "stage_position" for n in ast.walk(tree))

    def test_the_notebook_binds_evidence_to_the_vecnormalize_it_ran_under(self):
        """Every evidence write names the sidecar ``_eval_forward_vel`` evaluated with (in
        ``reporting.evaluate_stage_checkpoints``, the notebook's evaluation since consolidation PR-14c).

        The binding used to cover the model file only, so a sidecar write
        landing between evaluation and bundle save was hashed into
        provenance unbound: final and fallback evaluate under the final
        model's statistics, the selected checkpoint under its matched ones.
        """
        import inspect

        from environments.shared.reporting import evaluate_stage_checkpoints

        cell = inspect.getsource(evaluate_stage_checkpoints)
        bindings = []
        for match in re.finditer(r"save_evaluation_episodes\(", cell):
            call_text = cell[match.start() : cell.index(")", match.start())]
            label = re.search(r'checkpoint_label="(\w+)"', call_text)
            checkpoint = re.search(r"checkpoint_path=(.+),", call_text)
            normalization = re.search(r"normalization_path=(\w+),", call_text)
            assert label and checkpoint and normalization, call_text
            bindings.append((label[1], checkpoint[1], normalization[1]))
        assert bindings == [
            ("final", 'f"{final_path}.zip"', "final_vecnorm_path"),
            ("selected", "best_model_zip", "vecnorm_save_path"),
            ("selected", 'f"{final_path}.zip"', "final_vecnorm_path"),
        ]
        # The sidecars named are the ones the rollouts were run with.
        assert "_eval_forward_vel(\n        model,\n        final_vecnorm_path," in cell
        assert "_eval_forward_vel(\n            model,\n            vecnorm_save_path," in cell


class TestHyperparameterDigestAndLabel:
    """Decision D-A21: a stage's recipe — its algorithm block and the stage-entry shaping keys —
    has a digest that ``save_stage_config`` always records, a label it records only when given,
    and a diff that names the keys an edit changed against a recorded ``stage_config.json``."""

    BASE = {
        "name": "t",
        "env_kwargs": {"forward_vel_weight": 1.0, "healthy_z_range": (0.5, 1.0)},
        "ppo_kwargs": {"learning_rate": 3e-4, "batch_size": 64, "policy_kwargs": {"net_arch": (256, 256)}},
        "sac_kwargs": {"learning_rate": 1e-4},
        "curriculum_kwargs": {
            "min_avg_reward": 10.0,
            "timesteps": 1_000_000,
            "warmup_timesteps": 50_000,
            "ramp_forward_vel_weight": (0.0, 1.0),
        },
    }

    @staticmethod
    def _with(config, section, **changes):
        return {**config, section: {**config[section], **changes}}

    def test_the_digest_is_a_sha256_stable_under_key_order_and_tuple_spelling(self):
        digest = hyperparameters_sha256(self.BASE, "PPO")
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
        reordered = {
            **self.BASE,
            "ppo_kwargs": dict(reversed(list(self.BASE["ppo_kwargs"].items()))),
            "curriculum_kwargs": dict(reversed(list(self.BASE["curriculum_kwargs"].items()))),
        }
        assert hyperparameters_sha256(reordered, "PPO") == digest
        # Tuples digest as the lists the JSON on disk records, so the digest of a
        # loaded TOML equals the digest of its saved stage_config.json.
        as_lists = self._with(
            self._with(self.BASE, "ppo_kwargs", policy_kwargs={"net_arch": [256, 256]}),
            "curriculum_kwargs",
            ramp_forward_vel_weight=[0.0, 1.0],
        )
        assert hyperparameters_sha256(as_lists, "PPO") == digest
        # The algorithm name is case-insensitive, as save_stage_config records it.
        assert hyperparameters_sha256(self.BASE, "ppo") == digest

    def test_the_digest_changes_with_a_ppo_or_shaping_key_but_not_with_an_env_or_threshold_key(self):
        digest = hyperparameters_sha256(self.BASE, "PPO")
        assert hyperparameters_sha256(self._with(self.BASE, "ppo_kwargs", learning_rate=1e-4), "PPO") != digest
        assert hyperparameters_sha256(self._with(self.BASE, "ppo_kwargs", n_steps=2048), "PPO") != digest
        assert hyperparameters_sha256(self._with(self.BASE, "curriculum_kwargs", warmup_timesteps=1), "PPO") != digest
        assert (
            hyperparameters_sha256(self._with(self.BASE, "curriculum_kwargs", ramp_alive_bonus=(0.0, 2.0)), "PPO")
            != digest
        )
        # The task fingerprint owns the task and the gate owns advancement.
        assert hyperparameters_sha256(self._with(self.BASE, "env_kwargs", forward_vel_weight=5.0), "PPO") == digest
        assert hyperparameters_sha256(self._with(self.BASE, "curriculum_kwargs", min_avg_reward=99.0), "PPO") == digest
        assert hyperparameters_sha256(self._with(self.BASE, "curriculum_kwargs", timesteps=5), "PPO") == digest
        # Another algorithm's table is not this recipe.
        assert hyperparameters_sha256(self._with(self.BASE, "sac_kwargs", learning_rate=9e-4), "PPO") == digest
        assert hyperparameters_sha256(self.BASE, "SAC") != digest

    def test_the_diff_names_dotted_keys_on_either_side(self, tmp_path):
        recorded = json.loads(
            save_stage_config(
                tmp_path / "recorded", 1, self.BASE, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS
            ).read_text()
        )
        assert hyperparameter_diff(self.BASE, "PPO", recorded) == []
        edited = self._with(
            self._with(self.BASE, "ppo_kwargs", learning_rate=1e-4, n_epochs=5),
            "curriculum_kwargs",
            warmup_timesteps=1,
            min_avg_reward=0.0,
        )
        edited["curriculum_kwargs"].pop("ramp_forward_vel_weight")
        assert hyperparameter_diff(edited, "PPO", recorded) == [
            "ppo.learning_rate",
            "ppo.n_epochs",
            "shaping.ramp_forward_vel_weight",
            "shaping.warmup_timesteps",
        ]
        # A recorded key the current config no longer has differs too.
        trimmed = {**self.BASE, "ppo_kwargs": {"learning_rate": 3e-4}}
        assert hyperparameter_diff(trimmed, "PPO", recorded) == ["ppo.batch_size", "ppo.policy_kwargs"]
        # A record trained under another algorithm is a different recipe altogether.
        assert "algorithm" in hyperparameter_diff(self.BASE, "SAC", recorded)
        # An empty record differs on every current key — never reads as equal.
        assert hyperparameter_diff(self.BASE, "PPO", {}) == [
            "ppo.batch_size",
            "ppo.learning_rate",
            "ppo.policy_kwargs",
            "shaping.ramp_forward_vel_weight",
            "shaping.warmup_timesteps",
        ]

    def test_the_ignored_edits_of_a_reuse_are_the_diff_against_the_ancestors_record(self, tmp_path):
        """What reusing a certified ancestor ignores (cleanup CU-8a: the one check the curriculum loop
        and the notebook's chain loop share): the diff against ``<stage_dir>/stage_config.json``."""
        stage_dir = save_stage_config(
            tmp_path / "ancestor", 1, self.BASE, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS
        ).parent
        assert ignored_hyperparameter_edits(self.BASE, "PPO", stage_dir) == []
        edited = self._with(
            self._with(self.BASE, "ppo_kwargs", learning_rate=1e-4), "curriculum_kwargs", warmup_timesteps=1
        )
        assert ignored_hyperparameter_edits(edited, "PPO", stage_dir) == [
            "ppo.learning_rate",
            "shaping.warmup_timesteps",
        ]
        # A str path is a path.
        assert ignored_hyperparameter_edits(edited, "PPO", str(stage_dir)) == [
            "ppo.learning_rate",
            "shaping.warmup_timesteps",
        ]

    @pytest.mark.parametrize(
        "content",
        [None, b"{not json", b"[]", b"null", b'"x"', b"3", b"\xff\xfe{}"],
        ids=["missing", "invalid-json", "list", "null", "string", "number", "not-utf-8"],
    )
    def test_an_ancestor_record_that_is_not_a_readable_object_is_named_never_raised(self, tmp_path, content):
        """Never raises: a missing or undecodable ``stage_config.json``, and readable JSON that is not an
        object (which the diff cannot read), are all reported as the one unreadable marker."""
        if content is not None:
            (tmp_path / "stage_config.json").write_bytes(content)
        for stage_dir in (tmp_path, str(tmp_path)):
            assert ignored_hyperparameter_edits(self.BASE, "PPO", stage_dir) == ["<unreadable stage_config.json>"]

    def test_save_stage_config_records_the_digest_always_and_the_label_only_when_non_empty(self, tmp_path):
        run = json.loads(
            save_stage_config(tmp_path / "a", 1, self.BASE, "PPO", model_id=VELOCIRAPTOR_MONGOLIENSIS).read_text()
        )["run"]
        assert run["hyperparameters_sha256"] == hyperparameters_sha256(self.BASE, "PPO")
        assert "label" not in run
        for empty in ("", "   ", None):
            run = json.loads(
                save_stage_config(
                    tmp_path / "b", 1, self.BASE, "PPO", label=empty, model_id=VELOCIRAPTOR_MONGOLIENSIS
                ).read_text()
            )["run"]
            assert "label" not in run
        run = json.loads(
            save_stage_config(
                tmp_path / "c",
                1,
                self.BASE,
                "PPO",
                extra={"seed": 7},
                label=" lr-sweep-a ",
                model_id=VELOCIRAPTOR_MONGOLIENSIS,
            ).read_text()
        )["run"]
        assert run == {
            "seed": 7,
            "hyperparameters_sha256": hyperparameters_sha256(self.BASE, "PPO"),
            "label": "lr-sweep-a",
        }
        # Neither is a load-lineage key: the audit's lineage reader never sees them.
        assert not {"hyperparameters_sha256", "label"} & set(LOAD_LINEAGE_KEYS)


class TestRefuseOccupiedStageDir:
    """Decision D-A20: a stage directory holding ``stage_config.json`` or ``gate_verdict.json``
    is a recorded stage; only an explicit same-stage resume of an unjudged stage may write into it
    again (a judged one is refused under every load mode: ``test_write_guards.py``)."""

    def test_the_occupancy_files_are_the_config_and_the_verdict(self):
        assert STAGE_DIR_OCCUPANCY_FILES == ("stage_config.json", "gate_verdict.json")

    @pytest.mark.parametrize("occupancy_file", STAGE_DIR_OCCUPANCY_FILES)
    @pytest.mark.parametrize("task_load_mode", [None, "initialize_next_stage"])
    def test_either_file_refuses_a_non_resume(self, tmp_path, occupancy_file, task_load_mode):
        (tmp_path / occupancy_file).write_text("{}")

        with pytest.raises(StageDirectoryOccupiedError) as excinfo:
            refuse_occupied_stage_dir(tmp_path, task_load_mode=task_load_mode)

        message = str(excinfo.value)
        assert issubclass(StageDirectoryOccupiedError, RuntimeError)
        assert str(tmp_path) in message and occupancy_file in message and repr(task_load_mode) in message
        # Both ways forward are named: a fresh run directory, or an explicit same-stage resume (an
        # unjudged stage only: a judged one is never resumed in place, D-A20 as amended 2026-11-24).
        assert "--output-dir" in message and "RUN_ID" in message
        if occupancy_file == "stage_config.json":
            assert "--load <checkpoint> --load-mode resume_same_stage" in message and "RESUME" in message
        else:
            assert "never trained further in place" in message and "RESUME" not in message

    def test_both_files_are_named_when_both_are_present(self, tmp_path):
        for name in STAGE_DIR_OCCUPANCY_FILES:
            (tmp_path / name).write_text("{}")
        with pytest.raises(StageDirectoryOccupiedError, match="stage_config.json, gate_verdict.json"):
            refuse_occupied_stage_dir(str(tmp_path), task_load_mode="initialize_next_stage")

    def test_a_same_stage_resume_of_an_unjudged_stage_is_allowed(self, tmp_path):
        (tmp_path / "stage_config.json").write_text("{}")
        assert refuse_occupied_stage_dir(tmp_path, task_load_mode="resume_same_stage") is None

    @pytest.mark.parametrize("task_load_mode", [None, "resume_same_stage", "initialize_next_stage"])
    def test_a_fresh_missing_or_unrelated_directory_is_never_refused(self, tmp_path, task_load_mode):
        assert refuse_occupied_stage_dir(tmp_path / "missing", task_load_mode=task_load_mode) is None
        assert refuse_occupied_stage_dir(tmp_path, task_load_mode=task_load_mode) is None
        # Checkpoints, evidence and a sub-directory named like an occupancy file are not records.
        (tmp_path / "models").mkdir()
        (tmp_path / "evaluations.npz").write_bytes(b"")
        (tmp_path / "gate_verdict.json").mkdir()
        assert refuse_occupied_stage_dir(tmp_path, task_load_mode=task_load_mode) is None


class TestSessionHardware:
    """T4: ``session_hardware`` describes the machine a session trains on, read once, never raising and never
    writing (no thread count, no generator, no CUDA state beyond ``_detect_gpu_info``'s)."""

    def test_the_record_on_this_machine(self):
        import os
        import platform

        import torch

        record = session_hardware(torch.device("cpu"))
        assert tuple(record) == SESSION_HARDWARE_FIELDS
        assert record["device"] == "cpu"
        assert record["torch_version"] == torch.__version__
        assert record["torch_cuda_version"] == torch.version.cuda
        assert record["cuda_available"] is torch.cuda.is_available()
        if not torch.cuda.is_available():
            # This CPU machine (and a Colab CPU runtime): no GPU, recorded as zero devices, not as unknown.
            assert record["cuda_available"] is False and record["gpu_count"] == 0 and record["gpu_names"] == []
        else:
            assert record["gpu_count"] == torch.cuda.device_count() == len(record["gpu_names"])
        assert isinstance(record["cpu_model"], str) and record["cpu_model"]
        assert record["cpu_count"] == os.cpu_count()
        if hasattr(os, "sched_getaffinity"):
            assert record["cpu_count_usable"] == len(os.sched_getaffinity(0))
        assert record["torch_num_threads"] == torch.get_num_threads()
        assert record["python_version"] == platform.python_version()
        assert record["platform"] == platform.platform()
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        # Without a model the device is unrecorded, never guessed.
        assert session_hardware()["device"] is None and session_hardware("cuda:0")["device"] == "cuda:0"

    def test_it_only_reads(self):
        import random

        import numpy as np
        import torch

        python_state, numpy_state = random.getstate(), np.random.get_state()
        torch_state, threads = torch.get_rng_state().clone(), torch.get_num_threads()
        session_hardware(torch.device("cpu"))
        assert random.getstate() == python_state
        assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy_state))
        assert torch.equal(torch.get_rng_state(), torch_state) and torch.get_num_threads() == threads

    def test_a_cuda_runtime_lists_its_devices(self, monkeypatch):
        import sys

        cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda index: ["Tesla T4", "NVIDIA L4"][index],
        )
        fake = SimpleNamespace(
            __version__="2.9.0+cu130", version=SimpleNamespace(cuda="13.0"), cuda=cuda, get_num_threads=lambda: 2
        )
        monkeypatch.setitem(sys.modules, "torch", fake)
        record = session_hardware("cuda")
        assert (record["device"], record["torch_version"], record["torch_cuda_version"]) == (
            "cuda",
            "2.9.0+cu130",
            "13.0",
        )
        assert (record["cuda_available"], record["gpu_count"], record["gpu_names"]) == (
            True,
            2,
            ["Tesla T4", "NVIDIA L4"],
        )
        assert record["torch_num_threads"] == 2

    def test_an_unmeasurable_field_is_none_and_never_raises(self, monkeypatch):
        import os
        import sys

        from environments.shared import config as config_module

        monkeypatch.setitem(sys.modules, "torch", None)  # an install without torch: the import fails

        def gone(*args, **kwargs):
            raise OSError("no such call")

        monkeypatch.setattr(os, "cpu_count", gone)
        record = session_hardware(object())
        for field in ("torch_version", "torch_cuda_version", "cuda_available", "gpu_count", "gpu_names"):
            assert record[field] is None, field
        assert record["torch_num_threads"] is None and record["cpu_count"] is None
        assert isinstance(record["device"], str) and record["python_version"] and record["platform"]
        # No /proc/cpuinfo (macOS, Windows): the platform's processor string, and None when it has none.
        monkeypatch.setattr(config_module, "open", gone, raising=False)
        monkeypatch.setattr("platform.processor", lambda: "arm")
        assert session_hardware()["cpu_model"] == "arm"
        monkeypatch.setattr("platform.processor", lambda: "")
        assert session_hardware()["cpu_model"] is None


class TestTheSessionHardwareRecord:
    """T4 in ``stage_config.json``: ``run.hardware`` is the first session's, kept by every same-stage resume as
    ``git_commit`` is, and each resume entry records its own; none of it enters a digest."""

    CONFIG = {"name": "t", "env_kwargs": {}, "ppo_kwargs": {"n_steps": 64}, "sac_kwargs": {}, "curriculum_kwargs": {}}
    FIRST = {**dict.fromkeys(SESSION_HARDWARE_FIELDS), "device": "cpu", "cuda_available": False, "gpu_count": 0}

    def _save(self, stage_dir, **kwargs):
        with patch("environments.shared.config._detect_gpu_info", return_value={}):
            out = save_stage_config(
                stage_dir,
                1,
                self.CONFIG,
                "PPO",
                extra={"seed": 42, "timesteps": 1_000},
                model_id=VELOCIRAPTOR_MONGOLIENSIS,
                **kwargs,
            )
        return json.loads(out.read_text())

    def test_a_fresh_save_writes_none_and_the_session_writes_it_once(self, tmp_path):
        stage_dir = tmp_path / "01_stance"
        saved = self._save(stage_dir)
        assert HARDWARE_KEY not in saved["run"] and "gpu" not in saved
        record_run_entry(stage_dir, HARDWARE_KEY, self.FIRST)
        recorded = json.loads((stage_dir / "stage_config.json").read_text())
        assert recorded["run"][HARDWARE_KEY] == self.FIRST
        # Appended: every key the save wrote keeps its value and its place.
        assert list(recorded["run"]) == [*saved["run"], HARDWARE_KEY]
        assert {key: recorded["run"][key] for key in saved["run"]} == saved["run"]

    def test_a_resume_keeps_the_first_sessions_record_and_lists_its_own(self, tmp_path):
        stage_dir = tmp_path / "01_stance"
        self._save(stage_dir)
        record_run_entry(stage_dir, HARDWARE_KEY, self.FIRST)
        periodic = _sb3_style_zip(stage_dir / "stage1_400_steps.zip", {})
        resumed = self._save(stage_dir, load_path=str(periodic), load_mode="resume_same_stage")
        assert resumed["run"][HARDWARE_KEY] == self.FIRST
        gpu = {**self.FIRST, "device": "cuda", "cuda_available": True, "gpu_count": 1, "gpu_names": ["Tesla T4"]}
        record_resume_session(stage_dir, load_path=str(periodic), timesteps=600, hardware=gpu)
        record = json.loads((stage_dir / "stage_config.json").read_text())
        [session] = record["run"]["resume_sessions"]
        assert session[HARDWARE_KEY] == gpu and record["run"][HARDWARE_KEY] == self.FIRST
        assert list(session) == [
            "git_commit",
            "library_version",
            "timesteps",
            "resume_load_path",
            "resume_checkpoint_sha256",
            "resumed_at",
            HARDWARE_KEY,
        ]
        # A caller that passes none records this machine, with the device unrecorded.
        record_resume_session(stage_dir, load_path=str(periodic), timesteps=100)
        later = json.loads((stage_dir / "stage_config.json").read_text())["run"]["resume_sessions"][1][HARDWARE_KEY]
        assert tuple(later) == SESSION_HARDWARE_FIELDS and later["device"] is None
        # The next resume keeps both entries and the first session's record.
        again = self._save(stage_dir, load_path=str(periodic), load_mode="resume_same_stage")
        assert again["run"][HARDWARE_KEY] == self.FIRST
        assert [entry[HARDWARE_KEY]["device"] for entry in again["run"]["resume_sessions"]] == ["cuda", None]

    def test_a_record_from_before_it_resumes_without_one(self, tmp_path):
        """A first session from before the record (no run.hardware) stays unrecorded: a resume never fills it in, and
        its earlier entries keep every key they had."""
        stage_dir = tmp_path / "01_stance"
        self._save(stage_dir)
        path = stage_dir / "stage_config.json"
        old_entry = {"git_commit": "b" * 40, "library_version": "0.4.0", "timesteps": 600, "resumed_at": "x"}
        record = json.loads(path.read_text())
        record["run"]["resume_sessions"] = [old_entry]
        path.write_text(json.dumps(record))
        periodic = _sb3_style_zip(stage_dir / "stage1_400_steps.zip", {})
        resumed = self._save(stage_dir, load_path=str(periodic), load_mode="resume_same_stage")
        assert HARDWARE_KEY not in resumed["run"] and resumed["run"]["resume_sessions"] == [old_entry]
        record_resume_session(stage_dir, load_path=str(periodic), timesteps=1, hardware=self.FIRST)
        sessions = json.loads(path.read_text())["run"]["resume_sessions"]
        assert sessions[0] == old_entry and sessions[1][HARDWARE_KEY] == self.FIRST

    def test_no_digest_reads_it(self, tmp_path):
        from environments.shared.config import recorded_hyperparameters_sha256, refuse_resume_recipe_change
        from environments.shared.harnesses.digest_snapshot import UNPINNED_STAGE_CONFIG_KEYS
        from environments.shared.run_exclusions import excluded_stage_config_reason

        stage_dir = tmp_path / "01_stance"
        saved = self._save(stage_dir)
        record_run_entry(stage_dir, HARDWARE_KEY, self.FIRST)
        recorded = json.loads((stage_dir / "stage_config.json").read_text())
        assert recorded_hyperparameters_sha256(recorded) == saved["run"]["hyperparameters_sha256"]
        assert recorded_hyperparameters_sha256({**recorded, "run": {}}) == hyperparameters_sha256(self.CONFIG, "PPO")
        assert "run" in UNPINNED_STAGE_CONFIG_KEYS  # the snapshot's stage_config view leaves the run block out
        assert excluded_stage_config_reason(recorded) == excluded_stage_config_reason(saved)
        refuse_resume_recipe_change(stage_dir, self.CONFIG, "PPO", task_load_mode="resume_same_stage")
