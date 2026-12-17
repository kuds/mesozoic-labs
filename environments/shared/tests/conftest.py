"""Directory-wide pytest fixtures for the shared test suite."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from environments.shared import stage_manifest
from environments.shared.model_id import EMBODIMENTS, ModelId
from environments.shared.plant_contract import (
    GENERATED_MANIFEST_PATH,
    PlantVersion,
    fingerprint_model_layers,
)
from environments.shared.result_bundle import provenance as result_bundle_provenance
from environments.shared.species_names import embodiments_of, species_ids
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

from .result_bundle_helpers import _COMMIT, VELOCIRAPTOR_MONGOLIENSIS


@pytest.fixture
def stable_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove host Git/package state from result-bundle assertions."""
    monkeypatch.setattr(
        result_bundle_provenance,
        "_repository_state",
        lambda _root: {
            "repository_url": "https://github.com/kuds/mesozoic-labs.git",
            "repository_commit": _COMMIT,
            "repository_dirty": False,
            "repository_patch_sha256": None,
        },
    )
    monkeypatch.setattr(
        result_bundle_provenance,
        "_dependency_versions",
        lambda: {
            "mesozoic_labs": "0.3.3.dev0",
            "mujoco": "3.10.0",
            "mujoco_mjx": "3.10.0",
            "gymnasium": "1.2.0",
            "numpy": "2.3.0",
            "stable_baselines3": "2.7.0",
            "jax": "0.11.0",
            "flax": "0.12.7",
            "optax": "0.2.8",
        },
    )


@pytest.fixture
def locomote_only_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train hold as a prerequisite but publish only locomote."""
    configs = tmp_path / "configs"
    model_dir = VELOCIRAPTOR_MONGOLIENSIS.path(configs)
    shutil.copytree(VELOCIRAPTOR_MONGOLIENSIS.path(stage_manifest._CONFIGS_DIR), model_dir)
    (model_dir / "stages.toml").write_text(
        f'schema = "{stage_manifest.STAGE_MANIFEST_SCHEMA_V2}"\n'
        '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
        '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
        'warm_start_from = "hold"\ndeliverable = true\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", configs)


@pytest.fixture
def missing_model_id() -> ModelId:
    """A (species, embodiment) pair the manifest does not declare, found at run time.

    A test that a missing model is refused must not name one: the next model
    is added by a manifest table (decision D-D33), and its refusal would turn
    into whatever that model does (a training run, for the entry point).
    Skips once every species has every embodiment.
    """
    missing = [
        ModelId(species, embodiment)
        for species in species_ids()
        for embodiment in EMBODIMENTS
        if embodiment not in embodiments_of(species)
    ]
    if not missing:
        pytest.skip("every species has every embodiment, so no model is missing")
    return missing[0]


@pytest.fixture(scope="module")
def velociraptor_mongoliensis_layers():
    """Return original model source, interface shell, version, and hashes."""
    env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
    try:
        source = (
            GENERATED_MANIFEST_PATH.parent.parent
            / "environments/velociraptor_mongoliensis/anatomical/assets/velociraptor_mongoliensis_anatomical.xml"
        ).read_text()
        interface = env
        version = PlantVersion(
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            physics_revision=1,
            policy_interface_revision=1,
            visual_revision=1,
            observation_schema="bipedal-heading-free/v1",
        )
        layers = fingerprint_model_layers(env.model, interface, version)
        yield source, interface, version, layers
    finally:
        env.close()
