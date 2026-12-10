"""The 60 cm Triceratops robot's shared opt-in features, as its stages and recipes turn them on (design record §8.10).

The robot is the one model that opts into the actuation delay (D33), the per-episode physics randomisation (D32, D38,
D44) and the observation noise (D32, D37): the hold stage, the locomote stage and every recipe carry one feature
block, evaluation envs hold the 10 ms delay and leave out the whole-robot draws, and the noise is on in training and
evaluation.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from environments.shared.actuation_delay import ACTUATION_DELAY_ENV_KEYS
from environments.shared.config import build_env, load_stage_config
from environments.shared.episode_physics import EPISODE_PHYSICS_ENV_KEYS
from environments.shared.episode_start import mark_training_rollouts
from environments.shared.model_id import ModelId
from environments.shared.observation_noise import OBSERVATION_NOISE_ENV_KEYS, observation_layout
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.plant_contract import (
    current_plant_identity,
    validate_compiled_plant,
    validate_environment_plant,
)
from environments.shared.train_behaviors import create_behavior_env, read_recipe
from environments.triceratops_horridus.base_env import FEET
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv

MODEL = ModelId("triceratops_horridus", "robot")
FEATURE_KEYS = (*ACTUATION_DELAY_ENV_KEYS, *EPISODE_PHYSICS_ENV_KEYS, *OBSERVATION_NOISE_ENV_KEYS)
#: The block every stage and recipe carries (design record §8.6), as load_stage_config resolves it.
FEATURE_BLOCK = {
    "actuation_delay_range_s": (0.0, 0.02),
    "actuation_delay_eval_s": 0.01,
    "randomize_friction": (0.6, 1.0),
    "randomize_body_mass_scale": (0.9, 1.1),
    "randomize_actuator_kp_scale": (0.9, 1.1),
    "randomize_actuator_force_limit_scale": (0.85, 1.0),
    "randomize_total_mass_scale": (0.9, 1.1),
    "randomize_payload_kg": (0.0, 1.0),
    "observation_noise_eval": True,
}
#: The robot's noise table (design record §7 and §8.4): the build's values, in each segment's own units.
NOISE_TABLE = {
    "joint_position": 0.005,
    "joint_velocity": 0.05,
    "torso_projected_gravity": 0.02,
    "torso_angular_velocity": 0.02,
    "torso_heading_linear_velocity": 0.02,
    "torso_linear_acceleration": 0.2,
    "foot_contact": 2.5,
    "command": 0.0,
}


def _tuples(block: dict) -> dict:
    """Lists normalised to tuples: load_stage_config makes tuples of TOML arrays, read_recipe does not."""
    return {key: tuple(value) if isinstance(value, list) else value for key, value in block.items()}


def _recipes() -> list:
    return sorted((MODEL.path(REPOSITORY_ROOT / "configs") / "behaviors").glob("*.toml"))


def test_every_stage_and_recipe_carries_the_one_feature_block():
    blocks = {}
    for stage in ("hold", "locomote"):
        env_kwargs = load_stage_config(MODEL, stage)["env_kwargs"]
        blocks[stage] = _tuples({key: env_kwargs[key] for key in FEATURE_KEYS})
    for path in _recipes():
        *_, env_kwargs = read_recipe(path, MODEL)
        blocks[path.stem] = _tuples({key: env_kwargs[key] for key in FEATURE_KEYS})
    assert len(blocks) == 13
    for name, block in blocks.items():
        assert {key: block[key] for key in FEATURE_BLOCK} == FEATURE_BLOCK, name
        assert dict(block["observation_noise_std"]) == NOISE_TABLE, name
    # The locomote stage's table is written whole (an extends would replace it whole, P12): equal to the hold stage's.
    assert blocks["locomote"]["observation_noise_std"] == blocks["hold"]["observation_noise_std"]


def test_the_constructor_leaves_every_feature_off():
    parameters = inspect.signature(TriceratopsHorridusRobotEnv).parameters
    assert {key: parameters[key].default for key in FEATURE_KEYS} == {
        **dict.fromkeys(FEATURE_KEYS, None),
        "observation_noise_eval": False,
    }
    env = TriceratopsHorridusRobotEnv()
    try:
        assert env._actuation_delay is None and env._episode_physics is None and env._observation_noise is None
        assert env.training_rollouts is False
    finally:
        env.close()


def test_an_evaluation_env_holds_10_ms_and_a_marked_one_draws_0_to_20():
    env = build_env(MODEL, "hold")
    try:
        assert env.training_rollouts is False
        for seed in range(3):
            env.reset(seed=seed)
            assert env.actuation_delay_steps == 10
            for _ in range(3):
                *_, info = env.step(np.zeros(12, dtype=np.float32))
                assert (info["actuation_delay_steps"], info["actuation_delay_s"]) == (10, 0.01)
        mark_training_rollouts(env, True)
        drawn = set()
        for seed in range(60):
            env.reset(seed=seed)
            drawn.add(env.actuation_delay_steps)
        assert drawn <= set(range(21)) and len(drawn) >= 15
    finally:
        env.close()


def test_a_behavior_env_draws_0_to_20_when_marked_and_holds_10_when_not():
    """train_behaviors marks its env for training and unmarks it before scoring (M10)."""
    path = next(path for path in _recipes() if path.stem == "follow_direction")
    _recipe, commands, terrain, env_kwargs = read_recipe(path, MODEL)
    env = create_behavior_env(MODEL, commands=commands, terrain=terrain, run_seed=7, **env_kwargs)
    try:
        held = set()
        for seed in range(5):
            env.reset(seed=seed)
            held.add(env.actuation_delay_steps)
        assert held == {10}
        mark_training_rollouts(env, True)
        drawn = set()
        for seed in range(60):
            env.reset(seed=seed)
            drawn.add(env.actuation_delay_steps)
        assert drawn <= set(range(21)) and len(drawn) >= 15
    finally:
        env.close()


def test_the_whole_robot_draws_apply_in_training_only_and_the_per_body_draws_match():
    """For one seed, a training env and an evaluation env draw the same per-body factors; the whole-robot factor and
    the payload apply in the training env alone (D37, D38)."""
    training, evaluation = build_env(MODEL, "hold"), build_env(MODEL, "hold")
    try:
        mark_training_rollouts(training, True)
        training.reset(seed=11)
        evaluation.reset(seed=11)
        trained, evaluated = training.episode_physics_factors, evaluation.episode_physics_factors
        assert trained is not None and evaluated is not None
        for key in ("friction", "body_mass_scale", "actuator_kp_scale", "actuator_force_limit_scale"):
            np.testing.assert_array_equal(trained[key], evaluated[key], err_msg=key)
        assert (evaluated["total_mass_scale"], evaluated["payload_kg"]) == (1.0, 0.0)
        assert 0.9 <= trained["total_mass_scale"] <= 1.1 and 0.0 <= trained["payload_kg"] <= 1.0
        assert trained["total_mass_scale"] != 1.0 and trained["payload_kg"] > 0.0
        torso = training.torso_id
        assert training.model.body_subtreemass[torso] != pytest.approx(evaluation.model.body_subtreemass[torso])
    finally:
        training.close()
        evaluation.close()


def test_friction_reaches_the_floor_and_the_four_soles_only():
    env = build_env(MODEL, "hold")
    try:
        nominal = env.model.geom_friction.copy()
        env.reset(seed=5)
        changed = set(np.flatnonzero(env.model.geom_friction[:, 0] != nominal[:, 0]).tolist())
        soles = {env.model.geom(f"{foot}_sole").id for foot in FEET}
        assert changed == soles | {env.floor_geom_id}
        np.testing.assert_array_equal(env.model.geom_friction[:, 1:], nominal[:, 1:])
        drawn = env.episode_physics_factors["friction"]  # type: ignore[index]
        assert 0.6 <= float(drawn) <= 1.0
        assert {float(value) for value in env.model.geom_friction[sorted(changed), 0]} == {float(drawn)}
    finally:
        env.close()


def _noise_samples(steps: int = 2100):
    """Noisy and clean step observations of an evaluation env (noise on, D37), the statue at its home pose."""
    env = build_env(MODEL, "hold")
    noisy: list[np.ndarray] = []
    clean: list[np.ndarray] = []
    try:
        seed = 0
        env.reset(seed=seed)
        while len(noisy) < steps:
            obs, _, terminated, truncated, _ = env.step(np.zeros(12, dtype=np.float32))
            noisy.append(np.asarray(obs, dtype=np.float64))
            clean.append(np.asarray(env._get_obs(), dtype=np.float64))
            if terminated or truncated:
                seed += 1
                env.reset(seed=seed)
        return env, np.array(noisy), np.array(clean)
    finally:
        env.close()


@pytest.fixture(scope="module")
def noise_samples():
    return _noise_samples()


def test_each_segment_is_noised_at_its_standard_deviation(noise_samples):
    """At least 2000 noisy steps per segment, each std within 5 / sqrt(2 n) of its setting (P6); the command clean;
    the unit segment renormalised."""
    env, noisy, clean = noise_samples
    n = noisy.shape[0]
    assert n >= 2000
    start = 0
    for name, width in observation_layout(env):
        block = slice(start, start + width)
        start += width
        std = NOISE_TABLE[name]
        if std == 0.0:
            np.testing.assert_array_equal(noisy[:, block], clean[:, block], err_msg=name)
            continue
        if name.endswith("projected_gravity"):
            np.testing.assert_allclose(np.linalg.norm(noisy[:, block], axis=1), 1.0, atol=1e-6)
            continue
        measured = float(np.std(noisy[:, block] - clean[:, block]))
        assert measured == pytest.approx(std, rel=5.0 / math.sqrt(2.0 * n * width)), name
    assert start == noisy.shape[1] == 59


def test_the_projected_gravity_noise_tilts_about_as_the_builds_quaternion_noise(noise_samples):
    """0.02 per component, renormalised: a mean tilt error of 1.44 +- 0.1 degrees, the build's 0.01-per-component
    quaternion noise's 1.436 degrees (P2)."""
    env, noisy, clean = noise_samples
    start = 0
    for name, width in observation_layout(env):
        if name == "torso_projected_gravity":
            break
        start += width
    a, b = noisy[:, start : start + 3], clean[:, start : start + 3]
    cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    tilt = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    assert float(np.mean(tilt)) == pytest.approx(1.44, abs=0.1)


def test_both_validators_pass_before_the_first_reset_and_inside_nominal_physics():
    """Randomised values live only between a reset and the next (R4): the live plant fails validation after a reset
    and passes it before the first and inside nominal_physics()."""
    from environments.shared.plant_contract import PlantCompatibilityError

    identity = current_plant_identity(MODEL)
    env = build_env(MODEL, "hold")
    try:
        validate_environment_plant(env, identity, artifact="before the first reset")
        validate_compiled_plant(env.model, identity)
        env.reset(seed=2)
        with pytest.raises(PlantCompatibilityError, match="physics_sha256"):
            validate_compiled_plant(env.model, identity)
        with env.nominal_physics():
            validate_environment_plant(env, identity, artifact="inside nominal_physics")
            validate_compiled_plant(env.model, identity)
    finally:
        env.close()


@pytest.mark.parametrize("training", [False, True], ids=["evaluation", "training"])
@pytest.mark.parametrize("case", ["hold", "locomote-cruise", "locomote-stand"])
def test_the_statue_stands_under_every_feature(case, training):
    """Zero action, every feature on, 8 seeds of each: the hold stage, a cruise and a stand episode of the locomote
    stage, in an evaluation env and a trainer's rollout env (whole-robot draws on), each to the horizon (M4, R14; no
    weight check, since the plant's mass is drawn)."""
    stage = "hold" if case == "hold" else "locomote"
    env = build_env(MODEL, stage)
    try:
        mark_training_rollouts(env, training)
        stood = 0
        seed = 3042
        while stood < 8:
            env.reset(seed=seed)
            seed += 1
            if case != "hold":
                standing = not np.any(env._command)
                if standing != (case == "locomote-stand"):
                    continue
            for _ in range(env.max_episode_steps):
                _, _, terminated, truncated, info = env.step(np.zeros(12, dtype=np.float32))
                assert not terminated, (case, training, seed - 1, info.get("termination_reason"))
                if truncated:
                    break
            assert truncated
            stood += 1
    finally:
        env.close()
