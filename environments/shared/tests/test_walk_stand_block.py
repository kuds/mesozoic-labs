"""At a zero command, Locomote pays Hold weights except for documented differences.

Test the effective settings, including constructor defaults. Only weights
switch at a stop. Settings for stand terms apply throughout the episode
and must leave cruise behavior unchanged (D-D62).
"""

from __future__ import annotations

import inspect
import shutil
import tomllib
from functools import cache
from typing import Any

import numpy as np
import pytest

from environments.shared.command_frame import COMMAND_ENV_KEYS
from environments.shared.command_tracking_panel import reset_command_family
from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, STAND_FAMILY
from environments.shared.direction_commands import DirectionCommandConfig
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.species_names import model_ids
from environments.shared.species_registry import get_species_config
from environments.shared.task_fingerprint import NON_TASK_ENV_PARAMS
from environments.shared.tests.stage_toml_helpers import stand_settings_from_hold

MODEL_IDS = model_ids(backend="stable-baselines3")
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
TRICERATOPS_HORRIDUS_ANATOMICAL = ModelId("triceratops_horridus", "anatomical")
TRICERATOPS_HORRIDUS_ROBOT = ModelId("triceratops_horridus", "robot")

#: The non-``*_weight`` names the stand block swaps (``BaseDinoEnv._STAND_WEIGHT_NAMES``).
STAND_WEIGHT_NAMES = frozenset({"alive_bonus", "support_conditioned_alive_fraction"})

_IDLE = (
    "the idle penalty is never paid at a live zero command (BaseDinoEnv._speed_terms, D-D62 (3)), so a stand step "
    "pays the hold stage's 0 with no stand weight (the block may name it only at 0)"
)

#: Reward weights a zero command pays at another value than the hold stage's, on purpose.
WEIGHT_DIFFERENCES: dict[ModelId, dict[str, str]] = {
    VELOCIRAPTOR_MONGOLIENSIS: {},
    TYRANNOSAURUS_REX: {
        "stance_width_weight": "Arm M removed the width bonus from Hold alone. Walking keeps its zero-command bonus",
    },
    BRACHIOSAURUS_ALTITHORAX: {"idle_penalty_weight": _IDLE},
    DIBOTHROSUCHUS_ELAPHROS: {"idle_penalty_weight": _IDLE},
    COMPSOGNATHUS_LONGIPES: {},
    COMPSOGNATHUS_LONGIPES_ROBOT: {},
    ALLOSAURUS_FRAGILIS: {},
    TRICERATOPS_HORRIDUS_ANATOMICAL: {},
    TRICERATOPS_HORRIDUS_ROBOT: {},
}

_FALL = "a terminal penalty, not a weight the stand block swaps: a stand episode that falls pays the locomote stage's"
_FORWARD_ONLY = "scales only the forward and backward terms, which are 0 on every locomote-stage step, stand or cruise"
_TERMINATION = "a termination on every step, cruise steps included; the locomote stage keeps its own"
#: Settings (constructor parameters that are not stand-block weights) the locomote stage holds at another value than
#: the hold stage's, on purpose.  The stand block swaps weights only, so each of these is also what a stand step runs.
SETTING_DIFFERENCES: dict[ModelId, dict[str, str]] = {
    VELOCIRAPTOR_MONGOLIENSIS: {"fall_penalty": _FALL, "forward_vel_max": _FORWARD_ONLY},
    TYRANNOSAURUS_REX: {
        "stance_width_reference": "the stand block retains its settled width target, as in Recovery",
        "stance_terms_gate": "lean, stagger and pressure retain the walk's 200-step settling window",
        "fall_penalty": _FALL,
        "forward_vel_max": _FORWARD_ONLY,
        "nosedive_termination_threshold": _TERMINATION,
        "action_penalty_source": (
            "selects the action for smoothness, jerk and saturation. Hold uses the clipped raw action, which "
            "would change cruise smoothness. Energy always reads the filtered action"
        ),
        "height_target_tolerance": (
            "shapes the height term the locomote stage keeps on cruise steps (height_weight 0.3): the hold stage's "
            "tolerance would move it"
        ),
        "foot_load_balance_airborne_penalty": (
            "a penalty paid whatever foot_load_balance_weight is (reward_functions.reward_foot_load_balance), so "
            "in [env] it would price every airborne cruise step, and it is not a weight the stand block swaps"
        ),
    },
    BRACHIOSAURUS_ALTITHORAX: {
        "forward_vel_max": _FORWARD_ONLY,
        "natural_pitch": (
            "the pitch reference of the posture and nosedive terms the locomote stage keeps on cruise steps"
        ),
        "idle_velocity_threshold": "the idle penalty's speed scale; the idle penalty is never paid at a zero command",
        "healthy_z_range": _TERMINATION,
    },
    DIBOTHROSUCHUS_ELAPHROS: {
        "fall_penalty": _FALL,
        "forward_vel_max": _FORWARD_ONLY,
        "nosedive_termination_threshold": _TERMINATION,
        "idle_velocity_threshold": "the idle penalty's speed scale; the idle penalty is never paid at a zero command",
        "healthy_z_range": _TERMINATION,
    },
    COMPSOGNATHUS_LONGIPES: {"max_episode_steps": "Locomote keeps its 20-second horizon at 100 Hz"},
    COMPSOGNATHUS_LONGIPES_ROBOT: {},
    ALLOSAURUS_FRAGILIS: {
        "max_episode_steps": "the locomote stage's horizon, 30 s, which the eight-metre course needs"
    },
    TRICERATOPS_HORRIDUS_ANATOMICAL: {},
    TRICERATOPS_HORRIDUS_ROBOT: {
        "build_reference": (
            "enables bounded corrections around home for the command-free hold. The locomote stage enables "
            "the same correction limits through reference_drive on a zero command"
        ),
        "reference_drive": (
            "requires a live command. On a zero command the common pitch produces no stride and only the "
            "differential pitch trims reach the hold guide"
        ),
    },
}


def _ids(model_id: ModelId) -> str:
    return f"{model_id.species}-{model_id.embodiment}"


def _model_dir(model_id: ModelId) -> Any:
    return model_id.path(REPOSITORY_ROOT / "configs")


@cache
def _defaults(model_id: ModelId) -> dict[str, Any]:
    """The env class's constructor defaults, task parameters only."""
    parameters = inspect.signature(get_species_config(model_id).env_class).parameters
    return {
        name: parameter.default
        for name, parameter in parameters.items()
        if parameter.default is not inspect.Parameter.empty
        and name not in NON_TASK_ENV_PARAMS
        and name not in COMMAND_ENV_KEYS
    }


@cache
def _effective(model_id: ModelId, stage: str) -> dict[str, Any]:
    """The stage's effective constructor kwargs: the defaults overlaid with its loaded ``[env]``."""
    env_kwargs = load_stage_config(model_id, stage)["env_kwargs"]
    return {**_defaults(model_id), **{k: v for k, v in env_kwargs.items() if k not in COMMAND_ENV_KEYS}}


def _stand(model_id: ModelId) -> dict[str, float]:
    config: DirectionCommandConfig = load_stage_config(model_id, "locomote")["env_kwargs"]["command_config"]
    return config.stand_weight_map()


def _is_weight(model_id: ModelId, name: str) -> bool:
    """Whether the stand block may swap *name*: a numeric reward weight (``BaseDinoEnv._check_stand_weights``)."""
    default = _defaults(model_id)[name]
    numeric = isinstance(default, (int, float)) and not isinstance(default, bool)
    return numeric and (name.endswith("_weight") or name in STAND_WEIGHT_NAMES)


@pytest.mark.parametrize("model_id", [TYRANNOSAURUS_REX, DIBOTHROSUCHUS_ELAPHROS], ids=_ids)
def test_constructors_drop_retired_mjx_reward_parameters(model_id):
    params = inspect.signature(get_species_config(model_id).env_class).parameters
    assert {"foot_contact_gate", "foot_contact_weight"}.isdisjoint(params)


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=_ids)
def test_each_weight_at_a_zero_command_is_the_stance_weight(model_id):
    """For every reward weight the stand block may swap: the stand weight if the block names it, else the locomote
    stage's ``[env]`` value, equals the hold stage's, or the weight is a listed difference and the two really
    differ."""
    stance, walk, stand = _effective(model_id, "hold"), _effective(model_id, "locomote"), _stand(model_id)
    listed = WEIGHT_DIFFERENCES[model_id]
    unknown = set(listed) - set(_defaults(model_id))
    assert not unknown, f"listed differences name no constructor weight: {sorted(unknown)}"
    for name in _defaults(model_id):
        if not _is_weight(model_id, name):
            continue
        at_stand = stand.get(name, walk[name])
        if name in listed:
            assert at_stand != stance[name], (
                f"{name} is listed as a difference but a zero command pays the hold stage's"
            )
        else:
            assert at_stand == stance[name], (
                f"{name}: a zero command pays {at_stand!r}, the hold stage {stance[name]!r}; include it in "
                "stand_weights_from_hold or list the difference with its reason"
            )


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=_ids)
def test_the_stand_block_restates_no_weight_the_walk_already_pays(model_id):
    walk = _effective(model_id, "locomote")
    assert _stand(model_id), "every locomote stage declares a stand block"
    for name, weight in _stand(model_id).items():
        assert _is_weight(model_id, name), name
        assert weight != walk[name], f"{name} = {weight!r} is the locomote stage's [env] value already"


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=_ids)
def test_stand_weights_follow_the_models_hold_in_both_live_stages(model_id, tmp_path):
    directory = shutil.copytree(_model_dir(model_id), tmp_path / "model")
    hold = directory / "hold.toml"
    original = tomllib.loads(hold.read_text())["env"]
    weights = {
        name: value + 0.01 for name, value in _stand(model_id).items() if name not in WEIGHT_DIFFERENCES[model_id]
    }
    expected = {**_stand(model_id), **weights}
    settings = {name: original[name] for name in stand_settings_from_hold(model_id)}
    for name, value in settings.items():
        if isinstance(value, float):
            settings[name] += 0.01
    # A minimal sibling isolates the selected values from the installed config.
    hold.write_text("[env]\n" + "".join(f"{k} = {v!r}\n" for k, v in {**weights, **settings}.items()))
    for stage in ("locomote", "follow_direction"):
        env = load_stage_config(model_id, stage, config_path=str(directory / f"{stage}.toml"))["env_kwargs"]
        assert env["command_config"].stand_weight_map() == expected
        assert {k: env[k] for k in settings} == settings
        assert all(env.get(k, _defaults(model_id)[k]) == _effective(model_id, stage)[k] for k in weights)


@pytest.mark.parametrize(
    ("declaration", "error"),
    [
        ('["missing"]', "missing Hold"),
        ('["alive_bonus", "alive_bonus"]', "unique Hold names"),
        ('"alive_bonus"', "unique Hold names"),
        ('["alive_bonus"]\n[commands.stand_weights]\nalive_bonus = 0.1', "conflicts"),
    ],
)
def test_refuse_ambiguous_or_missing_hold_weights(tmp_path, declaration, error):
    directory = shutil.copytree(_model_dir(TYRANNOSAURUS_REX), tmp_path / "model")
    path = directory / "locomote.toml"
    path.write_text(f'[commands]\nmode = "heading"\nstand_weights_from_hold = {declaration}\n')
    with pytest.raises(ValueError, match=error):
        load_stage_config(TYRANNOSAURUS_REX, "locomote", config_path=str(path))


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=_ids)
def test_every_setting_is_the_stance_setting_or_a_listed_difference(model_id):
    """For every constructor parameter that is not a stand-block weight: the locomote stage's value is the hold
    stage's (so a stand term runs the hold stage's settings), or the parameter is a listed difference and the two
    really differ.  Each setting the locomote stage imports from the hold stage is a setting, not a weight, held off
    its constructor default."""
    stance, walk = _effective(model_id, "hold"), _effective(model_id, "locomote")
    listed = SETTING_DIFFERENCES[model_id]
    assert not set(listed) - set(_defaults(model_id))
    for name in _defaults(model_id):
        if _is_weight(model_id, name):
            continue
        if name in listed:
            assert walk[name] != stance[name], (
                f"{name} is listed as a difference but the locomote stage holds the hold stage's"
            )
        else:
            assert walk[name] == stance[name], (
                f"{name}: the locomote stage runs {walk[name]!r}, the hold stage {stance[name]!r}; declare the hold "
                "stage's in the locomote stage's [env], or list the difference with its reason"
            )
    for name in stand_settings_from_hold(model_id):
        assert not _is_weight(model_id, name), f"[env] {name} is a weight: a stand weight goes in the stand block"
        assert walk[name] != _defaults(model_id)[name], (
            f"[env] {name} imports a Hold setting at the constructor default"
        )


def test_tyrannosaurus_rex_stops_keep_the_recover_width_bonus():
    recover = _effective(TYRANNOSAURUS_REX, "recover")
    for stage in ("locomote", "follow_direction"):
        env = load_stage_config(TYRANNOSAURUS_REX, stage)["env_kwargs"]
        assert env["command_config"].stand_weight_map()["stance_width_weight"] == recover["stance_width_weight"] == 0.1
        assert env["stance_width_reference"] == recover["stance_width_reference"] == "settled"
        assert _effective(TYRANNOSAURUS_REX, stage)["stance_terms_gate"] == "settle"


def _seed(model_id: ModelId, family: str) -> int:
    config = load_stage_config(model_id, "locomote")["env_kwargs"]["command_config"]
    return next(seed for seed in range(3042, 3542) if reset_command_family(config, seed) == family)


def _rollout(model_id: ModelId, seed: int, **overrides: Any) -> list[tuple[float, bool, bool]]:
    """150 steps of a seeded random action (amplitude 0.3) from ``reset(seed=seed)``: (reward, flags) per step."""
    env = build_env(model_id, "locomote", **overrides)
    try:
        env.reset(seed=seed)
        actions = np.random.default_rng([20261124, seed]).uniform(-0.3, 0.3, (150, env.action_space.shape[0]))
        steps = []
        for action in actions.astype(np.float32):
            _, reward, terminated, truncated, _ = env.step(action)
            steps.append((float(reward), bool(terminated), bool(truncated)))
            if terminated or truncated:
                break
        return steps
    finally:
        env.close()


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=_ids)
def test_the_stand_term_settings_move_no_cruise_reward_and_do_move_the_stand_reward(model_id):
    """The locomote stage built with every inherited ``[env]`` setting reverted to its constructor default: a cruise
    episode's rewards and flags are bit-identical (the settings' terms are at weight 0 there), and a stand episode's
    reward moves (the stand block runs those terms)."""
    settings = stand_settings_from_hold(model_id)
    if model_id == TYRANNOSAURUS_REX:
        settings.append("stance_width_reference")
    if not settings:
        pytest.skip(f"{model_id}'s stand terms run at their constructor settings, which are the hold stage's")
    reverted = {name: _defaults(model_id)[name] for name in settings}
    cruise, stand = _seed(model_id, CRUISE_FAMILY), _seed(model_id, STAND_FAMILY)
    assert _rollout(model_id, cruise) == _rollout(model_id, cruise, **reverted)
    committed, default = _rollout(model_id, stand), _rollout(model_id, stand, **reverted)
    assert committed != default, "the stand-term settings must reach the stand block's terms"
