"""Cross-species integration tests.

These tests verify that every species environment works consistently
through the shared infrastructure: Gymnasium registration, config loading,
determinism, observation validity, basic functionality, and common reward
invariants.

Per-species test files should only contain tests for species-unique behavior
(e.g. tail termination for the velociraptor, head termination for the
Tyrannosaurus rex, the snout-prop termination for the dibothrosuchus).  All
shared behavior is tested here via parametrization.
"""

import numpy as np
import pytest

from environments.allosaurus_fragilis.anatomical.env import AllosaurusFragilisAnatomicalEnv
from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared.config import load_all_stages, load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.triceratops_horridus.anatomical.env import TriceratopsHorridusAnatomicalEnv
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
TRICERATOPS_HORRIDUS_ANATOMICAL = ModelId("triceratops_horridus", "anatomical")
TRICERATOPS_HORRIDUS_ROBOT = ModelId("triceratops_horridus", "robot")

#: Models these tables leave out on purpose (review M4): the two Compsognathus models share one reward of their own
#: (one class for both embodiments), and their shared behaviour (the Gymnasium contract, every stage resetting and
#: stepping, the registered horizon) is tested for both in environments/compsognathus_longipes/tests/test_training_env.py.
EXEMPT = {ModelId("compsognathus_longipes", "anatomical"), ModelId("compsognathus_longipes", "robot")}

# Parametrize the environments covered by the shared reward checks: every model outside EXEMPT.
MODEL_ENVS = [
    pytest.param(env_class, model_id, id=f"{model_id.species}-{model_id.embodiment}")
    for env_class, model_id in (
        (AllosaurusFragilisAnatomicalEnv, ALLOSAURUS_FRAGILIS),
        (VelociraptorMongoliensisAnatomicalEnv, VELOCIRAPTOR_MONGOLIENSIS),
        (TyrannosaurusRexAnatomicalEnv, TYRANNOSAURUS_REX),
        (BrachiosaurusAltithoraxAnatomicalEnv, BRACHIOSAURUS_ALTITHORAX),
        (DibothrosuchusElaphrosAnatomicalEnv, DIBOTHROSUCHUS_ELAPHROS),
        (TriceratopsHorridusAnatomicalEnv, TRICERATOPS_HORRIDUS_ANATOMICAL),
        (TriceratopsHorridusRobotEnv, TRICERATOPS_HORRIDUS_ROBOT),
    )
]

# Expected observation and action dimensions per species.  Phase C
# (BEHAVIOR_RECIPES_PLAN §4.6) appended the 3-dim body-relative command
# segment to every species: 67/61/83/77 -> 70/64/86/80.  The trex's
# heading-free observation (plant_versions note 18) then took it to 63, and the
# velociraptor's (note 21, 2026-11-06) to 69; the velociraptor's life-size plant
# (note 22, 2026-11-08) to 71 (six per-site foot channels for two per-foot sums,
# 23 joints for 24) and its action to 17.  The target-free revision then dropped
# the 4 target channels (direction 3, distance 1) from every model and made the
# two quadrupeds heading-free (quaternion 4 -> projected gravity 3, world
# velocity -> heading-frame velocity): 45/71/63/86/80 -> 41/67/59/81/75.
SPECIES_DIMS = {
    ALLOSAURUS_FRAGILIS: {"obs": 41, "act": 10},
    VELOCIRAPTOR_MONGOLIENSIS: {"obs": 67, "act": 17},
    TYRANNOSAURUS_REX: {"obs": 59, "act": 15},
    BRACHIOSAURUS_ALTITHORAX: {"obs": 81, "act": 30},
    DIBOTHROSUCHUS_ELAPHROS: {"obs": 75, "act": 27},
    TRICERATOPS_HORRIDUS_ANATOMICAL: {"obs": 71, "act": 26},
    # The 60 cm robot (plant_versions note 25): quadrupedal-heading-free/v1 on 20 hinges, 12 servos.
    TRICERATOPS_HORRIDUS_ROBOT: {"obs": 59, "act": 12},
}

# Expected reward component keys per species
SPECIES_REWARD_KEYS = {
    ALLOSAURUS_FRAGILIS: [
        "reward_forward",
        "reward_alive",
        "reward_energy",
        "reward_posture",
        "reward_drift",
        "reward_total",
    ],
    VELOCIRAPTOR_MONGOLIENSIS: [
        "reward_forward",
        "reward_alive",
        "reward_energy",
        "reward_tail",
        "reward_posture",
        "reward_gait",
        "reward_smoothness",
        "reward_idle",
        "reward_total",
    ],
    TYRANNOSAURUS_REX: [
        "reward_forward",
        "reward_alive",
        "reward_energy",
        "reward_tail",
        "reward_posture",
        "reward_nosedive",
        "reward_height",
        "reward_gait",
        "reward_smoothness",
        "reward_heading",
        "reward_lateral",
        "reward_idle",
        "reward_total",
    ],
    BRACHIOSAURUS_ALTITHORAX: [
        "reward_forward",
        "reward_alive",
        "reward_energy",
        "reward_gait",
        "reward_idle",
        "reward_total",
    ],
    DIBOTHROSUCHUS_ELAPHROS: [
        "reward_forward",
        "reward_alive",
        "reward_energy",
        "reward_gait",
        "reward_gait_symmetry",
        "reward_tail",
        "reward_posture",
        "reward_nosedive",
        "reward_height",
        "reward_smoothness",
        "reward_heading",
        "reward_lateral",
        "reward_idle",
        "reward_total",
    ],
    # Both embodiments use the same species-level reward terms.
    # The species' one chain (no course, no arrival bonus: decision D50).
    TRICERATOPS_HORRIDUS_ROBOT: [
        "reward_alive",
        "reward_forward",
        "reward_backward",
        "reward_drift",
        "reward_heading",
        "reward_lateral",
        "reward_posture",
        "reward_height",
        "reward_spin",
        "reward_energy",
        "reward_smoothness",
        "reward_gait_symmetry",
        "reward_total",
    ],
}
SPECIES_REWARD_KEYS[TRICERATOPS_HORRIDUS_ANATOMICAL] = SPECIES_REWARD_KEYS[TRICERATOPS_HORRIDUS_ROBOT]


_TABLES = {
    "MODEL_ENVS": {param.values[1] for param in MODEL_ENVS},
    "SPECIES_DIMS": SPECIES_DIMS,
    "SPECIES_REWARD_KEYS": SPECIES_REWARD_KEYS,
}


@pytest.mark.parametrize("name", list(_TABLES))
def test_every_model_is_pinned_or_exempt(name):
    """A new model fails here, naming the table, instead of going untested (review M4)."""
    table = _TABLES[name]
    assert not set(table) & EXEMPT, f"{name} pins an exempt model"
    assert set(table) | EXEMPT == set(model_ids()), f"{name} must pin every model outside EXEMPT"


# ── Gymnasium registration ───────────────────────────────────────────────


class TestGymnasiumRegistration:
    """Verify that gym.make works for all registered species."""

    @pytest.mark.parametrize(
        "gym_id",
        [
            "MesozoicLabs/AllosaurusFragilis-Anatomical-v0",
            "MesozoicLabs/VelociraptorMongoliensis-Anatomical-v0",
            "MesozoicLabs/TyrannosaurusRex-Anatomical-v0",
            "MesozoicLabs/BrachiosaurusAltithorax-Anatomical-v0",
            "MesozoicLabs/DibothrosuchusElaphros-Anatomical-v0",
            "MesozoicLabs/TriceratopsHorridus-Anatomical-v0",
            "MesozoicLabs/TriceratopsHorridus-Robot-v0",
        ],
    )
    def test_gym_make(self, gym_id):
        assert gym_id in {param.values[1].gym_id for param in MODEL_ENVS}
        import gymnasium as gym

        env = gym.make(gym_id)
        obs, info = env.reset(seed=0)
        assert obs is not None
        assert obs.dtype == np.float32
        env.close()


# ── Config-to-env integration ────────────────────────────────────────────


class TestConfigEnvIntegration:
    """Verify TOML env_kwargs are valid constructor arguments."""

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_stage1_config_creates_env(self, env_class, model_id):
        config = load_stage_config(model_id, 1)
        env = env_class(**config["env_kwargs"])
        obs, _ = env.reset(seed=0)
        assert obs is not None
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_all_stages_create_env(self, env_class, model_id):
        configs = load_all_stages(model_id)
        for stage, config in configs.items():
            env = env_class(**config["env_kwargs"])
            obs, _ = env.reset(seed=0)
            assert obs is not None, f"Stage {stage} failed"
            env.close()


# ── Basic functionality ─────────────────────────────────────────────────


class TestBasicFunctionality:
    """Common env lifecycle tests (previously duplicated in per-species files)."""

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_spaces_are_valid(self, env_class, model_id):
        env = env_class()
        dims = SPECIES_DIMS[model_id]
        assert env.observation_space.shape == (dims["obs"],)
        assert env.observation_space.dtype == np.float32
        assert env.action_space.shape == (dims["act"],)
        assert np.all(env.action_space.low == -1.0)
        assert np.all(env.action_space.high == 1.0)
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_reset_returns_valid_obs(self, env_class, model_id):
        env = env_class()
        obs, info = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape
        assert obs.dtype == np.float32
        assert not np.any(np.isnan(obs))
        assert not np.any(np.isinf(obs))
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_step_zero_action(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_step_random_action(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == env.observation_space.shape
        assert not np.any(np.isnan(obs))
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_reward_components_in_info(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        for key in SPECIES_REWARD_KEYS[model_id]:
            assert key in info, f"Missing reward component: {key}"
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_episode_runs_to_completion(self, env_class, model_id):
        env = env_class()
        env.reset(seed=0)
        total_steps = 0
        for _ in range(env.max_episode_steps):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            total_steps += 1
            if terminated or truncated:
                break
        assert total_steps > 0
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_multiple_resets(self, env_class, model_id):
        env = env_class()
        for seed in range(3):
            obs, info = env.reset(seed=seed)
            assert obs.shape == env.observation_space.shape
            action = env.action_space.sample()
            obs2, _, _, _, _ = env.step(action)
            assert obs2.shape == env.observation_space.shape
        env.close()


# ── Determinism ──────────────────────────────────────────────────────────


class TestDeterminism:
    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_deterministic_trajectories(self, env_class, model_id):
        """Same seed must produce identical trajectories."""

        def _run(seed):
            env = env_class()
            obs, _ = env.reset(seed=seed)
            rng = np.random.RandomState(seed)
            trajectory = [obs.copy()]
            for _ in range(30):
                action = rng.randn(env.action_space.shape[0]).astype(np.float32)
                action = np.clip(action, -1, 1)
                obs, _, terminated, truncated, _ = env.step(action)
                trajectory.append(obs.copy())
                if terminated or truncated:
                    break
            env.close()
            return np.array(trajectory)

        t1 = _run(seed=99)
        t2 = _run(seed=99)
        np.testing.assert_array_equal(t1, t2)


# ── Observation validity ─────────────────────────────────────────────────


class TestObservationValidity:
    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_no_nan_inf_in_rollout(self, env_class, model_id):
        """200-step rollout should produce no NaN or Inf in observations."""
        env = env_class()
        obs, _ = env.reset(seed=42)
        for _ in range(200):
            assert not np.any(np.isnan(obs)), "NaN in observation"
            assert not np.any(np.isinf(obs)), "Inf in observation"
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_obs_dtype_is_float32(self, env_class, model_id):
        env = env_class()
        obs, _ = env.reset(seed=0)
        assert obs.dtype == np.float32
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_action_space_bounds(self, env_class, model_id):
        env = env_class()
        assert np.all(env.action_space.low == -1.0)
        assert np.all(env.action_space.high == 1.0)
        env.close()


# ── Reward consistency ───────────────────────────────────────────────────


class TestRewardConsistency:
    """Verify common reward invariants hold for all species."""

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_reward_total_matches_step_reward(self, env_class, model_id):
        """The scalar reward returned by step() must equal info['reward_total']."""
        env = env_class()
        env.reset(seed=42)
        for _ in range(10):
            action = env.action_space.sample()
            _, reward, terminated, truncated, info = env.step(action)
            assert abs(reward - info["reward_total"]) < 1e-6, (
                f"{model_id}: step reward {reward} != info total {info['reward_total']}"
            )
            if terminated or truncated:
                env.reset()
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_alive_bonus_positive(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert info["reward_alive"] > 0
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_energy_penalty_zero_for_zero_action(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert abs(info["reward_energy"]) < 1e-8
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_energy_penalty_negative_for_full_action(self, env_class, model_id):
        env = env_class()
        env.reset(seed=42)
        action = np.ones(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert info["reward_energy"] < 0
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_no_hunt_reward_or_success_key(self, env_class, model_id):
        """The hunt's approach shaping and success keys left with it (decision D-D59)."""
        env = env_class()
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert not {"reward_approach", "approach_delta", "prey_distance"} & set(info)
        assert env_class.SUCCESS_KEYS == (() if model_id != ALLOSAURUS_FRAGILIS else ("course_complete",))
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_zero_forward_weight_zeroes_forward_reward(self, env_class, model_id):
        env = env_class(forward_vel_weight=0.0)
        env.reset(seed=42)
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        assert info["reward_forward"] == 0.0
        env.close()


# ── Termination ──────────────────────────────────────────────────────────


class TestTermination:
    """Verify all species produce termination_reason in info."""

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_termination_reason_present_on_terminal(self, env_class, model_id):
        """Run until termination and check termination_reason is set."""
        env = env_class(max_episode_steps=500)
        env.reset(seed=42)
        for _ in range(500):
            action = env.action_space.sample()
            _, _, terminated, truncated, info = env.step(action)
            if terminated:
                assert "termination_reason" in info, f"{model_id}: terminated but no termination_reason in info"
                break
        env.close()


# ── Edge cases ───────────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge case tests for robustness across all species."""

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_double_close(self, env_class, model_id):
        """Calling close() twice should not raise."""
        env = env_class()
        env.reset(seed=42)
        env.close()
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_double_reset(self, env_class, model_id):
        """Calling reset() twice without stepping should not raise."""
        env = env_class()
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs1, obs2)
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_clipped_actions_same_as_boundary(self, env_class, model_id):
        """Actions at exactly +/-1 should work without issues."""
        env = env_class()
        env.reset(seed=42)
        action_max = np.ones(env.action_space.shape, dtype=np.float32)
        obs, reward, _, _, _ = env.step(action_max)
        assert not np.any(np.isnan(obs))
        action_min = -np.ones(env.action_space.shape, dtype=np.float32)
        obs, reward, _, _, _ = env.step(action_min)
        assert not np.any(np.isnan(obs))
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_set_reward_weight(self, env_class, model_id):
        """set_reward_weight should update an existing attribute."""
        env = env_class()
        env.reset(seed=42)
        original = env.alive_bonus
        env.set_reward_weight("alive_bonus", 999.0)
        assert env.alive_bonus == 999.0
        env.set_reward_weight("alive_bonus", original)
        env.close()

    @pytest.mark.parametrize("env_class, model_id", MODEL_ENVS)
    def test_set_reward_weight_invalid_attr_raises(self, env_class, model_id):
        """set_reward_weight should raise for non-existent attributes."""
        env = env_class()
        with pytest.raises(AttributeError):
            env.set_reward_weight("nonexistent_weight_xyz", 1.0)
        env.close()
