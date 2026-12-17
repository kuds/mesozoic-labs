"""A settled touchdown history is a diagnostic, never proof of another step."""

import math

import numpy as np
import pytest

from environments.shared.command_tracking_panel import reset_command_family
from environments.shared.config import build_env, load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.species_names import model_entry, model_ids
from environments.shared.tests.pilot_rollout_golden import GAIT_SYMMETRY_WEIGHT_AT_CAPTURE
from environments.shared.train_behaviors import read_recipe

QUADRUPEDS = [mid for mid in model_ids() if model_entry(mid)["gait"] == "Quadrupedal"]


@pytest.mark.parametrize("model_id", QUADRUPEDS, ids=str)
def test_no_quadruped_recipe_pays_for_persistent_diagonal_contact(model_id):
    key = "gait_symmetry_weight"
    for stage in ("hold", "locomote"):
        kwargs = load_stage_config(model_id, stage)["env_kwargs"]
        assert kwargs.get(key, 0.0) == 0.0
        if stage == "locomote":
            assert kwargs["command_config"].stand_weight_map().get(key, 0.0) == 0.0
    # A direction or terrain recipe can override the parent locomote weights.
    for path in sorted((model_id.path(REPOSITORY_ROOT / "configs") / "behaviors").glob("*.toml")):
        _, commands, _, resolved = read_recipe(path, model_id)
        assert resolved[key] == 0.0, path.name
        assert commands.stand_weight_map().get(key, 0.0) == 0.0, path.name


@pytest.mark.parametrize("model_id", QUADRUPEDS, ids=str)
def test_stationary_cruise_preserves_touchdown_history_without_rewarding_it(model_id):
    """A high alternation reading may persist for hundreds of steps without another touchdown."""
    with build_env(model_id, "locomote") as env:
        seed = 3042
        assert reset_command_family(env.command_config, seed) == "cruise"
        env.reset(seed=seed)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        positive_history = False
        for _ in range(200):
            _, _, terminated, truncated, info = env.step(action)
            assert not (terminated or truncated)
            assert info["reward_gait_symmetry"] == 0.0
            positive_history |= info["alternation_ratio"] > 0.0
        assert positive_history


BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")


@pytest.mark.parametrize(
    ("model_id", "seed", "family", "ratio", "low", "high"),
    [
        (BRACHIOSAURUS_ALTITHORAX, 3042, "cruise", 1.0, 0.0, 41.0),
        (BRACHIOSAURUS_ALTITHORAX, 3052, "stand", 1.0, 4095.0, 4195.0),
        (DIBOTHROSUCHUS_ELAPHROS, 3042, "cruise", 0.5, 151.0, 166.0),
        (DIBOTHROSUCHUS_ELAPHROS, 3043, "cruise", 1.0, 151.0, 166.0),
        (DIBOTHROSUCHUS_ELAPHROS, 3052, "stand", 1.0, 4960.0, 4990.0),
    ],
)
def test_different_touchdown_histories_earn_no_bonus_over_a_full_episode(model_id, seed, family, ratio, low, high):
    """Check both command families and both historical Dibothrosuchus modes on the real models."""
    with build_env(model_id, "locomote") as env:
        env.reset(seed=seed)
        assert env.gait_symmetry_weight == 0.0
        assert bool(np.any(env._command)) == (family == "cruise")
        alive = env.alive_bonus if family == "cruise" else env.command_config.stand_weight_map()["alive_bonus"]
        action = np.zeros(env.action_space.shape, np.float32)
        rewards = []
        for step in range(env.max_episode_steps):
            _, reward, terminated, truncated, info = env.step(action)
            assert not terminated and truncated == (step == env.max_episode_steps - 1)
            assert info["reward_gait_symmetry"] == 0.0
            assert info["reward_alive"] == alive
            assert "contact_asymmetry" not in info
            if step >= 10:
                assert info["alternation_ratio"] == ratio
            rewards.append(reward)
        assert low <= math.fsum(rewards) <= high


@pytest.mark.parametrize("model_id", [BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS], ids=str)
def test_custom_gait_weight_still_reproduces_the_historical_bonus(model_id):
    """The legacy override changes only the reward on a matched zero-action cruise."""
    weight = GAIT_SYMMETRY_WEIGHT_AT_CAPTURE[model_id.species, model_id.embodiment]
    with build_env(model_id, "locomote") as env, build_env(model_id, "locomote", gait_symmetry_weight=weight) as legacy:
        env.reset(seed=3042)
        legacy.reset(seed=3042)
        action = np.zeros(env.action_space.shape, np.float32)
        for _ in range(32):
            obs, reward, terminated, truncated, info = env.step(action)
            before_obs, before_reward, before_end, before_timeout, before = legacy.step(action)
            np.testing.assert_array_equal(obs, before_obs)
            assert (terminated, truncated) == (before_end, before_timeout)
            assert before["alternation_ratio"] == info["alternation_ratio"]
            assert before["reward_tracking"] == info["reward_tracking"]
            assert before["reward_gait_symmetry"] == weight * info["alternation_ratio"]
            assert before_reward - reward == pytest.approx(before["reward_gait_symmetry"])
        assert before["reward_gait_symmetry"] > 0.0
