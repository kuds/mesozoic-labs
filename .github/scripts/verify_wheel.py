"""Smoke-test the installed wheel with only its base dependencies.

Run with the clean virtual environment's python -I outside the checkout.
Pass the path to git ls-files output for configs/*.toml and configs/*.json.
"""

import sys
import sysconfig
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym

import environments
from environments.shared.config import load_all_stages
from environments.shared.model_id import ModelId
from environments.shared.paths import training_logs_root
from environments.shared.plant_contract import current_plant_identity
from environments.shared.robot_hardware import resolve_hardware, validate_hardware
from environments.shared.species_names import model_ids
from environments.shared.train_behaviors import REPO_ROOT, read_recipe

BEHAVIOR_RECIPE_FILES = {
    "difficult_terrain.toml",
    "follow_direction_difficult_terrain.toml",
    "follow_direction.toml",
    "follow_direction_speed.toml",
    "terrain_contact.toml",
    "sloped_terrain.toml",
    "bumps_terrain.toml",
    "depressions_terrain.toml",
    "mixed_terrain.toml",
    "combined_terrain.toml",
    "combined_mixed_terrain.toml",
}


def verify_wheel(tracked_configs: Path) -> None:
    site = Path(sysconfig.get_path("purelib")).resolve()
    assert sys.prefix != sys.base_prefix and site.is_relative_to(Path(sys.prefix).resolve()), site
    assert Path(environments.__file__).resolve() == site / "environments" / "__init__.py", environments.__file__
    assert REPO_ROOT == site, REPO_ROOT
    tests = list((site / "environments").rglob("tests"))
    assert not tests, f"Wheel includes checkout-only test packages: {tests}"

    configs = site / "configs"
    shipped = {path.relative_to(site).as_posix() for path in configs.rglob("*") if path.is_file()}
    tracked = set(tracked_configs.read_text(encoding="utf-8").splitlines())
    assert shipped == tracked, f"Extra configs: {sorted(shipped - tracked)}, missing: {sorted(tracked - shipped)}"

    # Exercise the installed default without writing into site-packages.
    with TemporaryDirectory() as directory, chdir(directory):
        logs = training_logs_root()
        assert logs == Path.cwd() / "logs", logs
        logs.mkdir()

    models = model_ids()
    assert models, "The manifest names no model"
    for model_id in models:
        identity = current_plant_identity(model_id)
        assert identity.model_id == model_id
        assert load_all_stages(model_id), model_id
        with gym.make(model_id.gym_id) as env:
            env.reset(seed=0)
            if (model_id.path(configs) / "hardware.toml").is_file():
                profile = resolve_hardware(model_id, identity.physics_revision)
                assert profile is not None, model_id
                validate_hardware(profile, env.get_wrapper_attr("model"))
            env.action_space.seed(0)
            observation, *_ = env.step(env.action_space.sample())
            assert env.observation_space.contains(observation), model_id

    for model_id in model_ids(backend="stable-baselines3"):
        recipes = list((model_id.path(configs) / "behaviors").glob("*.toml"))
        assert {recipe.name for recipe in recipes} == BEHAVIOR_RECIPE_FILES, (model_id, recipes)
        for recipe in recipes:
            assert ModelId.from_record(read_recipe(recipe, model_id)[0]["behavior"]) == model_id, recipe
    print(f"Verified the wheel's {len(shipped)} config files and {len(models)} models in {site}")


if __name__ == "__main__":
    verify_wheel(Path(sys.argv[1]))
