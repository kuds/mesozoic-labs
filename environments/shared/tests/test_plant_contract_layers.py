"""Tests for the four plant-contract layer payloads.

Each case perturbs one aspect of the model and asserts which layer
fingerprints move and which stay put — the separation is the contract, so
the assertions necessarily span source, policy, physics, and visual."""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.compsognathus_longipes.anatomical.env import CompsognathusLongipesAnatomicalEnv
from environments.compsognathus_longipes.base_env import CompsognathusLongipesEnv
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import (
    PlantContractError,
    PlantVersion,
    fingerprint_model_layers,
    load_plant_versions,
)
from environments.shared.plant_contract.physics_layer import _option_payload
from environments.shared.plant_contract.policy_layer import _policy_interface_payload
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")


def test_visual_only_material_change_only_changes_visual_layer(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    changed_source = source.replace('rgba="0.6 0.5 0.4 1"', 'rgba="0.55 0.48 0.38 1"', 1)
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] == original["policy_interface_sha256"]
    assert changed["physics_sha256"] == original["physics_sha256"]
    assert changed["visual_sha256"] != original["visual_sha256"]


def test_mass_change_changes_physics_without_changing_interface(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    # The dorsal torso capsule of the physics-r5 plant (r4 edited its 4.0 kg torso).
    changed_source = source.replace('mass="3.2" material="body_mat"', 'mass="3.3" material="body_mat"', 1)
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] == original["policy_interface_sha256"]
    assert changed["physics_sha256"] != original["physics_sha256"]


def test_home_control_change_updates_policy_and_physics_fingerprints(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    # The keyframe's first home control, neck_pitch's gravity preload on the physics-r5 plant.
    changed_source = source.replace('ctrl="-0.081417', 'ctrl="-0.080000', 1)
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] != original["policy_interface_sha256"]
    assert changed["physics_sha256"] != original["physics_sha256"]
    assert changed["visual_sha256"] == original["visual_sha256"]


def test_joint_actuator_force_cap_changes_physics_fingerprint(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    changed_source = source.replace(
        'name="r_hip_pitch" class="leg_joint" type="hinge"',
        'name="r_hip_pitch" class="leg_joint" type="hinge" actuatorfrcrange="-5 5"',
        1,
    )
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)
    joint_id = mujoco.mj_name2id(changed_model, mujoco.mjtObj.mjOBJ_JOINT, "r_hip_pitch")
    assert changed_model.jnt_actfrclimited[joint_id]

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] == original["policy_interface_sha256"]
    assert changed["physics_sha256"] != original["physics_sha256"]
    assert changed["visual_sha256"] == original["visual_sha256"]


def test_active_contact_override_option_changes_physics_fingerprint(velociraptor_mongoliensis_layers):
    source, interface, version, _original = velociraptor_mongoliensis_layers
    base_source = source.replace(
        '<flag warmstart="enable"/>',
        '<flag warmstart="enable" override="enable"/>',
        1,
    )
    option = '<option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic">'
    changed_source = base_source.replace(option, option[:-1] + ' o_margin="0.1">', 1)
    assert changed_source != base_source  # the raptor's <option> as authored (elliptic since physics r4)
    base = fingerprint_model_layers(mujoco.MjModel.from_xml_string(base_source), interface, version)
    changed = fingerprint_model_layers(mujoco.MjModel.from_xml_string(changed_source), interface, version)

    assert changed["policy_interface_sha256"] == base["policy_interface_sha256"]
    assert changed["physics_sha256"] != base["physics_sha256"]
    assert changed["visual_sha256"] == base["visual_sha256"]


def test_all_public_mujoco_options_are_fingerprinted(velociraptor_mongoliensis_layers):
    _source, interface, _version, _original = velociraptor_mongoliensis_layers
    expected = {
        name
        for name in dir(interface.model.opt)
        if not name.startswith("_") and not callable(getattr(interface.model.opt, name))
    }

    assert set(_option_payload(interface.model)) == expected


def test_heightfield_samples_change_physics_and_visual_fingerprints(velociraptor_mongoliensis_layers):
    source, interface, version, _original = velociraptor_mongoliensis_layers
    base_source = source.replace(
        "<asset>",
        '<asset>\n    <hfield name="terrain" nrow="2" ncol="2" size="50 50 1 0.1" elevation="0 0 0 0"/>',
        1,
    ).replace(
        '<geom name="floor" type="plane" size="50 50 0.1" material="grid_mat" conaffinity="1" contype="1"/>',
        '<geom name="floor" type="hfield" hfield="terrain" size="50 50 0.1" '
        'material="grid_mat" conaffinity="1" contype="1"/>',
        1,
    )
    changed_source = base_source.replace('elevation="0 0 0 0"', 'elevation="0 0 0 0.5"', 1)
    base = fingerprint_model_layers(mujoco.MjModel.from_xml_string(base_source), interface, version)
    changed = fingerprint_model_layers(mujoco.MjModel.from_xml_string(changed_source), interface, version)

    assert changed["policy_interface_sha256"] == base["policy_interface_sha256"]
    assert changed["physics_sha256"] != base["physics_sha256"]
    assert changed["visual_sha256"] != base["visual_sha256"]


def test_noncolliding_fluid_geom_changes_physics_fingerprint():
    env = BrachiosaurusAltithoraxAnatomicalEnv(reset_noise_scale=0.0)
    try:
        spec = mujoco.MjSpec.from_file(str(env.MODEL_PATH))
        spec.option.density = 1
        base_model = spec.compile()
        geom = spec.geom("neck_1_geom")
        assert geom.contype == geom.conaffinity == 0
        geom.fluid_ellipsoid = 1
        geom.fluid_coefs = [1, 1, 1, 1, 1]
        version = PlantVersion(
            model_id=BRACHIOSAURUS_ALTITHORAX,
            physics_revision=1,
            policy_interface_revision=1,
            visual_revision=1,
            observation_schema="quadrupedal-heading-free/v1",
        )
        base = fingerprint_model_layers(base_model, env, version)
        changed = fingerprint_model_layers(spec.compile(), env, version)
    finally:
        env.close()

    assert changed["policy_interface_sha256"] == base["policy_interface_sha256"]
    assert changed["physics_sha256"] != base["physics_sha256"]
    assert changed["visual_sha256"] == base["visual_sha256"]


def test_camera_resolution_changes_only_visual_fingerprint(velociraptor_mongoliensis_layers):
    source, interface, version, _original = velociraptor_mongoliensis_layers
    base_source = source.replace(
        "<worldbody>",
        '<worldbody>\n    <camera name="contract_camera" pos="0 0 2" resolution="640 480"/>',
        1,
    )
    changed_source = base_source.replace('resolution="640 480"', 'resolution="800 600"', 1)
    base = fingerprint_model_layers(mujoco.MjModel.from_xml_string(base_source), interface, version)
    changed = fingerprint_model_layers(mujoco.MjModel.from_xml_string(changed_source), interface, version)

    assert changed["policy_interface_sha256"] == base["policy_interface_sha256"]
    assert changed["physics_sha256"] == base["physics_sha256"]
    assert changed["visual_sha256"] != base["visual_sha256"]


def test_control_range_change_changes_interface_and_physics(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    # r_hip_pitch_act's range on the physics-r5 plant (the first of the two hip-pitch servos).
    changed_source = source.replace('ctrlrange="-1.74533 0.5236"', 'ctrlrange="-1.7 0.5236"', 1)
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] != original["policy_interface_sha256"]
    assert changed["physics_sha256"] != original["physics_sha256"]


def test_touch_site_shape_change_changes_interface_and_visual_layers(velociraptor_mongoliensis_layers):
    source, interface, version, original = velociraptor_mongoliensis_layers
    # The right MTP pad's box touch site on the physics-r5 plant, 1 mm deeper.
    changed_source = source.replace(
        '<site name="r_foot" type="box" pos="0.004648 -0.011837 -0.111773" size="0.03 0.03 0.016" group="4"/>',
        '<site name="r_foot" type="box" pos="0.004648 -0.011837 -0.111773" size="0.03 0.03 0.017" group="4"/>',
        1,
    )
    assert changed_source != source
    changed_model = mujoco.MjModel.from_xml_string(changed_source)

    changed = fingerprint_model_layers(changed_model, interface, version)

    assert changed["policy_interface_sha256"] != original["policy_interface_sha256"]
    assert changed["physics_sha256"] == original["physics_sha256"]
    assert changed["visual_sha256"] != original["visual_sha256"]


def test_cached_observation_sensor_mapping_changes_interface_fingerprint(velociraptor_mongoliensis_layers):
    """A cached id the observation reads moves the policy digest.  Since the target-free revision the observation
    reads no body id (the pelvis id fed only the target bearing; the root segments read the free joint), so the
    mapping changed here is the per-site foot channels' sensor addresses: the left foot's read in the right's place."""
    _source, env, version, original = velociraptor_mongoliensis_layers
    original_groups = env._foot_observation_groups
    env._foot_observation_groups = original_groups[3:] + original_groups[:3]
    try:
        changed = fingerprint_model_layers(env.model, env, version)
    finally:
        env._foot_observation_groups = original_groups

    assert changed["policy_interface_sha256"] != original["policy_interface_sha256"]
    assert changed["physics_sha256"] == original["physics_sha256"]
    assert changed["visual_sha256"] == original["visual_sha256"]


@pytest.mark.parametrize(
    ("env_class", "model_id"),
    (
        (VelociraptorMongoliensisAnatomicalEnv, VELOCIRAPTOR_MONGOLIENSIS),
        (TyrannosaurusRexAnatomicalEnv, TYRANNOSAURUS_REX),
    ),
    ids=["velociraptor_mongoliensis-anatomical", "tyrannosaurus_rex-anatomical"],
)
def test_biped_policy_contract_records_home_residual_action_mapping(env_class, model_id):
    env = env_class(reset_noise_scale=0.0)
    try:
        version = load_plant_versions()[1][model_id]
        payload = _policy_interface_payload(env.model, env, version)
        mapping = payload["action_mapping"]

        assert mapping["mode"] == "home-keyframe-residual/v1"
        assert mapping["origin"]["keyframe"] == "home"
        np.testing.assert_allclose(mapping["origin"]["ctrl"], env.model.key_ctrl[env.home_keyframe_id])
        implementations = payload["interface_implementations"]
        # Velociraptor is SB3-only since policy-interface revision 11 and the
        # T-Rex since revision 14 (the heading-free observation): the payload
        # declares the removed backend instead of probing it.
        assert payload["jax_interface"] == {"supported": False, "backend": "jax-mjx"}
        assert "jax_action_mapping" not in implementations
        assert set(implementations["home_reset"]) == {"sb3"}
        assert implementations["supported_training_backends"] == ["stable-baselines3"]
    finally:
        env.close()


def test_brachiosaurus_altithorax_records_home_residual_action_mapping():
    """Brachiosaurus migrated off the midpoint mapping, and must stay off it.

    It was the last species on ``clip[-1,1]-then-affine-to-ordered-ctrlrange/v1``,
    whose action zero is the ctrlrange MIDPOINT -- and its home stance is not
    the midpoint, so "do nothing" commanded the rear knees 0.349 rad, the front
    knees 0.262 rad and all four ankles 0.175 rad away from the standing pose
    on every step.  That is half of why the zero-action statue fell on 40 of 40
    episodes and no brachiosaurus stage-1 result was interpretable
    (PLANT_VALIDATION section 6, plant_versions note 7).  Reverting to the
    midpoint mapping would silently reintroduce it, so this test now pins the
    residual mapping rather than the midpoint one it replaced.
    """
    env = BrachiosaurusAltithoraxAnatomicalEnv(reset_noise_scale=0.0)
    try:
        version = load_plant_versions()[1][BRACHIOSAURUS_ALTITHORAX]
        payload = _policy_interface_payload(env.model, env, version)
        mapping = payload["action_mapping"]

        assert mapping["mode"] == "home-keyframe-residual/v1"
        assert mapping["origin"]["keyframe"] == "home"
        np.testing.assert_allclose(mapping["origin"]["ctrl"], env.model.key_ctrl[env.home_keyframe_id])
        # SB3-only since policy-interface revision 11 (plant_versions note 23): reset is hashed through SB3 alone.
        assert set(payload["interface_implementations"]["home_reset"]) == {"sb3"}
        assert payload["jax_interface"] == {"supported": False, "backend": "jax-mjx"}
    finally:
        env.close()


def test_compsognathus_longipes_records_its_soft_cubic_leg_residual():
    """home-keyframe-residual-softcubic/v1 (compsognathus policy interface r3, D-D26).

    The ten leg residuals are shaped to ``b = s*a + (1 - s)*a**3`` before the home-keyframe span, so the slope at
    home and the shaped mask are part of what an action means: each moves the policy-interface digest and nothing
    else, a slope outside (0, 1] or a mask that is not one boolean per actuator is refused, and so is a jax-mjx
    declaration, as on every model since the backend was removed.  Reset stays fingerprinted through home_reset.
    """
    env = CompsognathusLongipesAnatomicalEnv(reset_noise_scale=0.0)
    try:
        version = load_plant_versions()[1][COMPSOGNATHUS_LONGIPES]
        payload = _policy_interface_payload(env.model, env, version)
        mapping = payload["action_mapping"]
        legs = np.array([env.model.actuator(i).name[:2] in ("r_", "l_") for i in range(env.model.nu)])

        assert mapping["mode"] == "home-keyframe-residual-softcubic/v1"
        assert mapping["interpolation"] == "piecewise-affine/v1"
        np.testing.assert_array_equal(mapping["origin"]["ctrl"], env.model.key("home").ctrl)
        assert mapping["residual_shaping"]["form"] == "soft-cubic/v1"
        np.testing.assert_array_equal(mapping["residual_shaping"]["shaped"], legs)
        np.testing.assert_array_equal(mapping["residual_shaping"]["linear_slope"], np.where(legs, 0.1, 1.0))
        implementations = payload["interface_implementations"]
        assert implementations["residual_shaping"]["qualname"] == "CompsognathusLongipesAnatomicalEnv._shape_residual"
        # The sensor cache is the parent's, which the robot hashes too (the subclass builds its mask in __init__).
        assert implementations["sb3_sensor_cache"]["qualname"] == "CompsognathusLongipesEnv._cache_ids"
        assert set(implementations["home_reset"]) == {"sb3"}
        assert payload["jax_interface"] == {"supported": False, "backend": "jax-mjx"}

        original = fingerprint_model_layers(env.model, env, version)
        flipped = env._shaped_residual_mask.copy()
        flipped[np.flatnonzero(legs)[0]] = False
        for attribute, value in (("residual_linear_slope", 0.2), ("_shaped_residual_mask", flipped)):
            saved = getattr(env, attribute)
            setattr(env, attribute, value)
            try:
                changed = fingerprint_model_layers(env.model, env, version)
            finally:
                setattr(env, attribute, saved)
            assert changed["policy_interface_sha256"] != original["policy_interface_sha256"], attribute
            assert changed["physics_sha256"] == original["physics_sha256"]
            assert changed["visual_sha256"] == original["visual_sha256"]
        assert fingerprint_model_layers(env.model, env, version) == original

        for attribute, value in (
            ("residual_linear_slope", 0.0),
            ("residual_linear_slope", 1.5),
            ("residual_linear_slope", float("nan")),
            ("_shaped_residual_mask", np.zeros(env.model.nu, dtype=bool)),
            ("_shaped_residual_mask", legs[:-1]),
            ("_shaped_residual_mask", legs.astype(float)),
        ):
            saved = getattr(env, attribute)
            setattr(env, attribute, value)
            try:
                with pytest.raises(PlantContractError, match="softcubic"):
                    _policy_interface_payload(env.model, env, version)
            finally:
                setattr(env, attribute, saved)

        env.supported_training_backends = ("stable-baselines3", "jax-mjx")
        with pytest.raises(PlantContractError, match="jax-mjx training backend, which was removed"):
            _policy_interface_payload(env.model, env, version)
    finally:
        env.close()


def test_an_edit_of_the_parents_cache_ids_moves_the_anatomical_policy_interface(monkeypatch):
    """CompsognathusLongipesEnv._cache_ids sets the home ctrl the residual spans from and the contact threshold.

    The anatomical class must not override it (an override would be what the interface hashes, and a parent
    edit would leave every anatomical checkpoint loading silently while the robot's digest moved).
    """
    version = load_plant_versions()[1][COMPSOGNATHUS_LONGIPES]
    env = CompsognathusLongipesAnatomicalEnv(reset_noise_scale=0.0)
    try:
        original = fingerprint_model_layers(env.model, env, version)
    finally:
        env.close()
    parent = CompsognathusLongipesEnv._cache_ids

    def edited(self):
        parent(self)
        self._home_ctrl = self._home_ctrl + 0.02  # action zero now commands 0.02 rad past home

    monkeypatch.setattr(CompsognathusLongipesEnv, "_cache_ids", edited)
    env = CompsognathusLongipesAnatomicalEnv(reset_noise_scale=0.0)
    try:
        changed = fingerprint_model_layers(env.model, env, version)
    finally:
        env.close()
    assert changed["policy_interface_sha256"] != original["policy_interface_sha256"]
    assert changed["physics_sha256"] == original["physics_sha256"]


def test_human_revision_counters_do_not_change_semantic_fingerprints(velociraptor_mongoliensis_layers):
    _source, interface, version, original = velociraptor_mongoliensis_layers
    env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
    try:
        revised = fingerprint_model_layers(
            env.model,
            interface,
            replace(
                version,
                physics_revision=version.physics_revision + 1,
                policy_interface_revision=version.policy_interface_revision + 1,
                visual_revision=version.visual_revision + 1,
            ),
        )
    finally:
        env.close()

    assert revised == original


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_model_policy_fingerprints_include_shared_methods_and_species_hooks(model_id):
    with env_class(model_id)(reset_noise_scale=0.0) as env:
        version = load_plant_versions()[1][model_id]
        implementations = _policy_interface_payload(env.model, env, version)["interface_implementations"]
        assert implementations["sb3_observation"]["qualname"] == "BaseDinoEnv._get_obs"
        assert implementations["sb3_action_mapping"]["qualname"] == "BaseDinoEnv._scale_action"
        assert implementations["home_reset"]["sb3"]["qualname"] == "BaseDinoEnv.reset"

        # The anatomical Triceratops extends the species cache for its foot sensors.
        cache = f"{model_id.species_pascal}Env"
        if model_id == ModelId("triceratops_horridus", "anatomical"):
            cache = "TriceratopsHorridusAnatomicalEnv"
        assert implementations["sb3_sensor_cache"]["qualname"] == f"{cache}._cache_ids"
        shaping = {
            ModelId("allosaurus_fragilis", "anatomical"): "AllosaurusFragilisEnv",
            COMPSOGNATHUS_LONGIPES: "CompsognathusLongipesAnatomicalEnv",
        }.get(model_id, "BaseDinoEnv")
        assert implementations["residual_shaping"]["qualname"] == f"{shaping}._shape_residual"
        if model_id == ModelId("compsognathus_longipes", "robot"):
            assert (
                implementations["foot_floor_contact_observation"]["qualname"]
                == "BaseDinoEnv._foot_floor_contact_forces"
            )
            assert "touch_observation" not in implementations
        else:
            assert implementations["touch_observation"]["qualname"] == "BaseDinoEnv._touch_forces"
            assert "foot_floor_contact_observation" not in implementations
