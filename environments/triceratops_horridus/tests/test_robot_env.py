"""The 60 cm Triceratops robot: its derived plant, its interface, its task and its gates (design record §8.10)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import environments  # noqa: F401
from environments.shared import critic_phase
from environments.shared.config import load_stage_config
from environments.shared.constants import DEFAULT_EVAL_FREQ
from environments.shared.curriculum.command_tracking_gate import (
    PROVISIONAL_QUADRUPED_GAIT_THRESHOLDS,
    PROVISIONAL_WALK_THRESHOLDS,
)
from environments.shared.floor_contact.morphology import Morphology
from environments.shared.heading_observation import QUADRUPEDAL_HEADING_FREE_SCHEMA
from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT, REPOSITORY_ROOT
from environments.shared.plant_contract.constants import _HOME_KEYFRAME_ACTION_MAPPINGS
from environments.shared.plant_contract.policy_layer import observation_segments
from environments.shared.plant_contract.versions import load_plant_versions
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.train_behaviors import read_recipe
from environments.triceratops_horridus.base_env import FEET
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv
from environments.triceratops_horridus.scripts import derive_robot_model as derive

MODEL = ModelId("triceratops_horridus", "robot")
ASSET = MODEL.asset_path(ENVIRONMENTS_ROOT)
CONFIGS = MODEL.path(REPOSITORY_ROOT / "configs")
LEG_DRIVES = tuple(f"{foot}_{axis}" for foot in ("fl", "fr", "rl", "rr") for axis in ("roll", "pitch", "flexion"))
REACH = np.array([derive.ACTION_REACH[name.rsplit("_", 1)[1]] for name in LEG_DRIVES])
ROOT_REASONS = {"fallen", "too_high", "excessive_tilt"}


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(ASSET))


def _stage(stage: str, **overrides):
    return TriceratopsHorridusRobotEnv(**{**load_stage_config(MODEL, stage)["env_kwargs"], **overrides})


def _features_off(stage: str) -> dict:
    """The stage's kwargs with every opt-in feature at its off value (the constructor default)."""
    return {
        key: value
        for key, value in load_stage_config(MODEL, stage)["env_kwargs"].items()
        if not (key.startswith(("actuation_delay", "randomize_", "observation_noise")))
    }


# ---------------------------------------------------------------------------------------------------- the asset
def test_the_asset_names_its_source_by_commit_and_has_no_mocap_body(model):
    header = ASSET.read_text(encoding="utf-8").splitlines()[0]
    for value in (
        derive.SOURCE_PATH,
        derive.SOURCE_COMMIT,
        derive.SOURCE_BLOB,
        derive.SOURCE_SHA256,
        "chassis -> torso",
    ):
        assert value in header
    assert "branch" not in header  # by commit, never by a branch path
    assert ET.parse(ASSET).getroot().get("model") == derive.MODEL_NAME == MODEL.asset_name.removesuffix(".xml")
    assert model.opt.timestep == 0.001
    assert (model.nq, model.nv, model.nu, model.nkey, model.nmocap) == (27, 26, 12, 1, 0)
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and model.jnt_bodyid[0] == model.body("torso").id
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis") == -1
    assert model.key(0).name == "home"
    assert float(model.body_subtreemass[model.body("torso").id]) == pytest.approx(12.750593)


def test_the_leg_drives_reach_the_build_targets_and_the_head_and_tail_are_springs(model):
    assert tuple(model.actuator(index).name for index in range(model.nu)) == LEG_DRIVES
    for index, name in enumerate(LEG_DRIVES):
        np.testing.assert_array_equal(model.actuator_ctrlrange[index], [-REACH[index], REACH[index]])
        assert model.actuator_trnid[index, 0] == model.joint(name).id
    # Each held servo is its joint's spring: kp folded into the stiffness about the held target 0, kv into damping.
    for joint, stiffness, springref_deg, damping in (
        ("neck_pitch", 8.4, -1.471904762, 0.34),
        ("neck_yaw", 6.0, 0.0, 0.24),
        ("tail_yaw", 5.0, 0.0, 0.19),
        ("tail_pitch", 8.0, 0.0, 0.24),
    ):
        index = model.joint(joint).id
        assert model.jnt_stiffness[index] == pytest.approx(stiffness)
        assert math.degrees(model.qpos_spring[model.jnt_qposadr[index]]) == pytest.approx(springref_deg, abs=1e-9)
        assert model.dof_damping[model.jnt_dofadr[index]] == pytest.approx(damping)
    assert model.nsensor == 57
    assert not any(model.actuator(index).name in derive.HELD_SERVOS for index in range(model.nu))


def test_the_home_keyframe_is_the_settled_release_of_qpos0():
    """Re-settled from qpos0 with the script's own rule, the keyframe is reproduced within 1e-6."""
    root = ET.parse(ASSET).getroot()
    key = root.find("keyframe/key")
    assert key is not None
    committed = np.array([float(value) for value in key.get("qpos", "").split()])
    key.attrib.pop("qpos")
    resettled = np.array([float(value) for value in derive.settle(ET.tostring(root, encoding="unicode")).split()])
    np.testing.assert_allclose(resettled, committed, atol=1e-6)
    assert committed[2] == pytest.approx(0.319100188, abs=1e-9)
    assert committed[0] == committed[1] == 0.0


def test_the_provenance_record_matches_the_asset_and_the_script():
    text = ASSET.read_text(encoding="utf-8")
    path = REPOSITORY_ROOT / derive.PROVENANCE_PATH
    record = json.loads(path.read_text(encoding="utf-8"))
    assert path.read_text(encoding="utf-8") == derive.provenance(text)
    assert record["schema"] == derive.PROVENANCE_SCHEMA
    assert record["asset_sha256"] == hashlib.sha256(ASSET.read_bytes()).hexdigest()
    source = record["source"]
    assert (source["commit"], source["path"], source["blob"], source["sha256"]) == (
        derive.SOURCE_COMMIT,
        derive.SOURCE_PATH,
        derive.SOURCE_BLOB,
        derive.SOURCE_SHA256,
    )
    assert "branch" not in source
    assert record["renames"] == {
        "root_body": {"chassis": "torso"},
        "leg_prefixes": derive.LEG_PREFIXES,
        "parts": derive.PART_RENAMES,
    }
    assert record["mujoco"] == derive.MUJOCO_VERSION == mujoco.__version__


def test_the_derivation_refuses_any_other_source():
    with pytest.raises(SystemExit, match="sha256"):
        derive.derive(b"<mujoco/>")


# ---------------------------------------------------------------------------------------------------- standing
def test_the_robot_stands_at_zero_action_with_every_feature_off():
    """1000 zero-action steps on the stance with every feature off: truncated, the torso within 2 mm of its start,
    every foot above 15% of the weight and the four together the plant's weight within 2% (M4)."""
    env = TriceratopsHorridusRobotEnv(**_features_off("stance"))
    try:
        env.reset(seed=0)
        weight = float(env.model.body_subtreemass[env.torso_id]) * abs(float(env.model.opt.gravity[2]))
        z0 = float(env.data.xpos[env.torso_id, 2])
        info: dict = {}
        truncated = False
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            assert not terminated
        assert truncated
        assert abs(info["pelvis_height"] - z0) < 0.002
        loads = [info[key] for key in ("r_foot_contact", "l_foot_contact", "rr_foot_contact", "rl_foot_contact")]
        assert min(loads) > 0.15 * weight
        assert sum(loads) == pytest.approx(weight, rel=0.02)
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------- the interface
def test_interface_mapping_filter_and_observation_layout():
    with gym.make(MODEL.gym_id, reset_noise_scale=0) as wrapped:
        env = wrapped.unwrapped
        obs, _ = wrapped.reset(seed=1)
        assert obs.shape == (59,) and env.action_space.shape == (12,) and env.dt == pytest.approx(0.02)
        # The build's mapping: neutral (0) + action x reach, exactly.
        action = np.linspace(-1.0, 1.0, 12)
        np.testing.assert_array_equal(env._scale_action(action), action * REACH)
        # Action zero is the reset keyframe's ctrl, bit for bit (the delay's precondition, P10).
        assert env.action_mapping in _HOME_KEYFRAME_ACTION_MAPPINGS
        np.testing.assert_array_equal(env._scale_action(np.zeros(12)), env.model.key_ctrl[env._reset_keyframe_id])
        # The build's 4 Hz filter: alpha = 1 - exp(-2 pi 4 Hz 20 ms).
        assert env._action_filter_alpha == pytest.approx(1.0 - math.exp(-2.0 * math.pi * 4.0 * 0.02), abs=1e-12)
        version = load_plant_versions()[1][MODEL]
        assert version.observation_schema == QUADRUPEDAL_HEADING_FREE_SCHEMA
        segments = observation_segments(env.model, env, version.observation_schema)
        widths = {
            segment["name"]: int(segment.get("width", len(segment.get("components", ())))) for segment in segments
        }
        assert widths == {
            "joint_position": 20,
            "joint_velocity": 20,
            "torso_projected_gravity": 3,
            "torso_angular_velocity": 3,
            "torso_heading_linear_velocity": 3,
            "torso_linear_acceleration": 3,
            "foot_contact": 4,
            "command": 3,
        }
        # One touch sensor per foot, in the model's order, and the observation's foot order (fr fl rr rl).
        touch = [
            env.model.sensor(index).name
            for index in range(env.model.nsensor)
            if env.model.sensor_type[index] == mujoco.mjtSensor.mjSENS_TOUCH
        ]
        assert touch == ["fl_normal_load", "fr_normal_load", "rl_normal_load", "rr_normal_load"]
        assert [env.model.sensor_adr[env.model.sensor(f"{foot}_normal_load").id] for foot in FEET] == [
            group[0] for group in env._foot_sensor_groups
        ]
        assert set(Morphology.from_env(env, MODEL).labels) == {"fl", "fr", "rl", "rr"}
        np.testing.assert_array_equal(obs[-3:], np.zeros(3))  # the command, zero under command_mode "none"


def test_the_walk_observes_the_controllers_normalised_command_last():
    env = _stage("locomotion")
    try:
        obs, _ = env.reset(seed=3042)
        np.testing.assert_array_equal(obs[-3:], env._command)
        assert np.any(obs[-3:])
        obs, *_ = env.step(np.zeros(12, dtype=np.float32))
        np.testing.assert_array_equal(obs[-3:], env._command)
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------- the task
def test_the_terminations_are_the_three_root_reasons_and_a_body_contact():
    """The three root reasons, each probed on both sides of its limit (fallen below 0.19 m, too high above 0.6 m,
    tilted past 35 degrees), and a floor contact on anything but a sole; the soles are the only geoms that may touch
    the floor.  Beside these only the shared non-finite-state guard ends an episode, so the reasons seen are exactly
    the three root ones, the body contact and that guard."""
    env = TriceratopsHorridusRobotEnv(reset_noise_scale=0)
    try:
        env.reset(seed=0)
        soles = {env.model.geom(f"{foot}_sole").id for foot in FEET}
        assert soles.isdisjoint(env._body_ground_geoms) and len(env._body_ground_geoms) == 28
        assert env.model.geom("torso_contact").id in env._body_ground_geoms
        cases = (
            ({"z": 0.185}, "fallen"),
            ({"z": 0.195}, "body_contact"),  # the root inside its range, the legs' struts through the floor
            ({"z": 0.595}, None),  # the feet in the air, nothing touching the floor
            ({"z": 0.605}, "too_high"),
            ({"z": 0.5, "roll_deg": 34.5}, None),  # raised so that no leg reaches the floor
            ({"z": 0.5, "roll_deg": 35.5}, "excessive_tilt"),
            ({"z": float("nan")}, "nonfinite_state"),
        )
        seen = set()
        for pose, reason in cases:
            env.reset(seed=0)
            env.data.qpos[2] = pose["z"]
            if "roll_deg" in pose:
                half = math.radians(pose["roll_deg"]) / 2
                env.data.qpos[3:7] = [math.cos(half), math.sin(half), 0.0, 0.0]
            if math.isfinite(pose["z"]):
                mujoco.mj_forward(env.model, env.data)
            env._invalidate_substep_aggregates()
            terminated, info = env._is_terminated()
            assert terminated == (reason is not None) and info.get("termination_reason") == reason, (pose, info)
            seen.add(reason)
        assert seen - {None} == ROOT_REASONS | {"body_contact", "nonfinite_state"}
    finally:
        env.close()


def test_there_is_no_success_key_course_or_success_probe():
    assert TriceratopsHorridusRobotEnv.SUCCESS_KEYS == ()
    assert TriceratopsHorridusRobotEnv.REWARD_PROBE == (0.2,)
    import inspect

    parameters = inspect.signature(TriceratopsHorridusRobotEnv).parameters
    assert not {"course_length", "course_radius"} & set(parameters)
    for stage in ("stance", "locomotion"):
        env = _stage(stage)
        try:
            env.reset(seed=3042)
            *_, info = env.step(np.zeros(12, dtype=np.float32))
            assert not {"course_complete", "reward_arrival", "success"} & set(info)
        finally:
            env.close()


def test_the_timestep_kwarg_only_states_the_models_step():
    with pytest.raises(ValueError, match="timestep"):
        TriceratopsHorridusRobotEnv(timestep=0.002)


def test_every_stage_and_recipe_runs_at_1_ms_and_50_hz():
    """Both stage TOMLs declare frame_skip 20 and timestep 0.001, and every recipe resolves to both through
    read_recipe, which copies the walk's [env] under its own (M8)."""
    for entry in load_stage_manifest(MODEL).stages:
        with (CONFIGS / entry.config_file).open("rb") as stream:
            env = tomllib.load(stream)["env"]
        assert (env["frame_skip"], env["timestep"]) == (20, 0.001), entry.id
    recipes = sorted((CONFIGS / "behaviors").glob("*.toml"))
    assert len(recipes) == 11
    for path in recipes:
        recipe, commands, _terrain, env_kwargs = read_recipe(path, MODEL)
        assert (env_kwargs["frame_skip"], env_kwargs["timestep"]) == (20, 0.001), path.name
        assert "frame_skip" not in recipe["env"] and "timestep" not in recipe["env"], path.name
        assert env_kwargs["max_episode_steps"] * 20 * 0.001 == pytest.approx(25.0), path.name
        assert (commands.cruise_speed, commands.speed_scale, commands.lateral_speed_scale) == (0.15, 0.225, 0.225)


def test_the_walks_command_scaling_window_and_stand_block():
    config = load_stage_config(MODEL, "locomotion")
    command = config["env_kwargs"]["command_config"]
    assert config["env_kwargs"]["command_mode"] == "heading_and_speed"
    assert (command.cruise_speed, command.speed_scale, command.lateral_speed_scale) == (0.15, 0.225, 0.225)
    assert command.speed_range == (0.075, 0.15) and command.stop_probability == 0.15
    assert command.tracking_window_s == 1.10
    env = _stage("locomotion")
    try:
        assert env._tracking_window is not None and env._tracking_window.size == 55
        # The stance's position hold, and since the second stance round (the build's D67) its smoothness and spin
        # weights, which the walk's cruise steps keep at 0.02 (D-D62: a zero command pays the stance's weights).
        assert env._stand_weights == {"drift_penalty_weight": 0.5, "smoothness_weight": 1.0, "spin_penalty_weight": 0.2}
    finally:
        env.close()


def test_the_window_comments_leg_length_is_the_derived_assets():
    """The gait module's leg length (the spawn root's height above the mean of the spawn foot sites), the mean of
    seeds 3042-3044 on the walk, matches the L the walk's window comment states (0.2949 m) within 1 mm."""
    text = (CONFIGS / "locomotion.toml").read_text(encoding="utf-8")
    stated = float(re.search(r"L = (0\.\d+) m", text).group(1))  # type: ignore[union-attr]
    env = _stage("locomotion")
    try:
        sites = [env.model.site(f"{foot}_load_cell").id for foot in FEET]
        lengths = []
        for seed in (3042, 3043, 3044):
            env.reset(seed=seed)
            lengths.append(float(env.data.qpos[2]) - float(np.mean(env.data.site_xpos[sites, 2])))
        assert stated == pytest.approx(float(np.mean(lengths)), abs=1e-3)
    finally:
        env.close()


def test_the_zero_action_statue_survives_and_does_not_walk_on_the_certification_plan():
    """The cheap form of D-D62 (18): on the first cruise and the first stand episode of the certification plan the
    statue survives to the horizon, and its cruise speed ratio is under the gate's bar."""
    from environments.shared.command_tracking_panel import (
        CommandPanelPlan,
        plan_command_panel,
        roll_command_panel,
        zero_action_predict,
    )
    from environments.shared.curriculum.command_tracking_gate import (
        CRUISE_FAMILY,
        STAND_FAMILY,
        thresholds_from_curriculum,
    )

    config = load_stage_config(MODEL, "locomotion")
    thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
    full = plan_command_panel(thresholds, config["env_kwargs"]["command_config"])
    picks = [full.families.index(family) for family in (CRUISE_FAMILY, STAND_FAMILY)]
    plan = CommandPanelPlan(
        profile=full.profile,
        seed_start=full.seed_start,
        seeds=tuple(full.seeds[index] for index in picks),
        families=tuple(full.families[index] for index in picks),
        scanned=full.scanned,
    )
    rollout = roll_command_panel(MODEL, config, predict=zero_action_predict(12), thresholds=thresholds, plan=plan)
    cruise, stand = rollout.episodes
    assert cruise.family == CRUISE_FAMILY and stand.family == STAND_FAMILY
    assert cruise.survived and stand.survived
    assert cruise.speed_ratio < thresholds.min_cruise_speed_ratio


# ---------------------------------------------------------------------------------------------------- the gates
def test_the_stance_gate_is_the_kind_the_four_foot_check_chose_with_its_bars():
    """Provisional (D40, D52, D54): the six-heading certificate with D40's 900 reward and 95% full-horizon rails, its
    five copied bars and its five bars measured on the robot's own statue panel (design record §8.12), and the four
    optional guards the owner added at the D54 review, with no statue-relative reward rail (D60)."""
    curriculum = load_stage_config(MODEL, "stance")["curriculum_kwargs"]
    assert curriculum["gate_kind"] == "stance_quality_heading/v1"
    assert curriculum["timesteps"] == 11_000_000
    assert {key: curriculum[key] for key in STANCE_BARS} == STANCE_BARS
    # D60: no statue-relative reward rail, and no other statue ratio (the gate rolls no statue panel).
    assert not {"min_avg_reward_statue_ratio", "min_foot_load_share_statue_ratio"} & set(curriculum)
    # The backstop waits about 1M steps at the in-training evaluation cadence, as the two precedents' do (D-D79 (4)).
    assert curriculum["collapse_min_evals"] * DEFAULT_EVAL_FREQ == 1_000_000
    text = (CONFIGS / "stance.toml").read_text(encoding="utf-8")
    assert "PROVISIONAL (D40, D52)" in text and "D54" in text


#: The stance gate's bars (configs/triceratops_horridus/robot/stance.toml), each pinned here: the five copied from the
#: biped certificates, the five measured on the robot's statue panel, D52's two rails, the four optional guards at the
#: T. rex's values (D60) and the collapse floor's keys, with the detector counts copied from the T. rex's and the
#: Velociraptor's stances (10 evaluations at the 100,000-step cadence since main 02d5551e, 20 at 50,000 before; the
#: patience a count of 10).
STANCE_BARS = {
    "min_eval_episodes": 40,
    "min_clean_stance_lcb": 0.80,
    "min_all_feet_support": 0.98,
    "max_touchdown_rate": 0.25,
    "max_actuator_saturation_fraction": 0.10,
    "settle_steps": 24,
    "max_settle_airborne_substeps": 0,
    "max_settle_peak_floor_force_bw": 1.23,
    "max_window_displacement_m": 0.0008,
    "min_foot_load_share": 0.17,
    "min_avg_reward": 900.0,
    "min_full_horizon_fraction": 0.95,
    "max_foot_contact_fraction": 0.02,
    "max_phantom_support_fraction": 0.05,
    "max_nonfoot_load_fraction": 0.02,
    "max_episode_yaw_change_deg": 25.0,
    "collapse_peak_floor_reference": 1500.0,
    "collapse_peak_floor_fraction": 0.45,
    "collapse_peak_warmup_timesteps": 1_000_000,
    "collapse_min_evals": 10,
    "collapse_patience": 10,
    "collapse_drop_fraction": 0.5,
    "statue_constants_physics_revision": 1,
}


def test_the_critic_phase_reads_the_default_settle_clock_and_no_stage_or_recipe_turns_it_on():
    """The robot env defines no stance_width_settle_steps, so [ppo] critic_phase, which the SB3 notebook's
    CRITIC_PHASE writes on any model since main 02d5551e (decision D-D79 (3)), reads the plain clock of
    DEFAULT_SETTLE_STEPS: 200 control steps, 4 s of the 20 s episode.  No stage or recipe sets the option."""
    env = _stage("stance")
    try:
        assert not hasattr(env.unwrapped, critic_phase.SETTLE_ATTRIBUTE)
        assert critic_phase.DEFAULT_SETTLE_STEPS * env.unwrapped.dt == pytest.approx(4.0)
    finally:
        env.close()
    for stage in ("stance", "locomotion"):
        assert critic_phase.CRITIC_PHASE_KEY not in load_stage_config(MODEL, stage).get("ppo_kwargs", {}), stage
    for path in sorted((CONFIGS / "behaviors").glob("*.toml")):
        recipe, *_ = read_recipe(path, MODEL)
        assert critic_phase.CRITIC_PHASE_KEY not in recipe.get("ppo", {}), path.name


#: The stance's recipe digests: with the gain penalty and home pull (§12 of the design record) and, the two keys
#: removed, the round-2 recipe main recorded before them.  Its task and gate are unchanged by the keys.
STANCE_PPO_RECIPE_SHA256 = "sha256:5f6951b8c8d728290899327ba83cfdb857226a3eff299f75b845615002ff38a2"
STANCE_PPO_RECIPE_WITHOUT_GAIN_SHA256 = "sha256:b8d24d5cfbf1faf3a2a7441b6c1fd3db216feb6d3d54a0b552d070f0d46d7987"
STANCE_TASK_SHA256 = "sha256:1a48efc96c67402c8907c568a9670e6493b410053777118f1975aea37eda37f1"
STANCE_GATE_SHA256 = "sha256:182fd039fee0c91083e4dd4c2b438ac2d107e2efdd6da9d04bf8b99468438b9d"


def test_the_stance_trains_with_the_gain_penalty_and_home_pull_as_floats():
    """The stance's [ppo] declares gain_penalty_coef 8.0 and home_pull_coef 80.0 as floats (written as integers, the
    recipe digest is another); they move the PPO recipe digest and nothing else of the stage, and declare no symmetry
    or critic phase beside them (the option is built on stock PPO alone)."""
    from environments.shared.config import hyperparameters_sha256
    from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
    from environments.shared.gain_penalty import GAIN_PENALTY_KEYS, GainPenaltyConfig, declared_gain_penalty
    from environments.shared.symmetry import SYMMETRY_KEYS
    from environments.shared.task_fingerprint import stage_task_fingerprint

    config = load_stage_config(MODEL, "stance")
    ppo = config["ppo_kwargs"]
    assert {key: (ppo[key], type(ppo[key])) for key in GAIN_PENALTY_KEYS} == {
        "gain_penalty_coef": (8.0, float),
        "home_pull_coef": (80.0, float),
    }
    raw = tomllib.loads((CONFIGS / "stance.toml").read_text(encoding="utf-8"))["ppo"]
    assert (type(raw["gain_penalty_coef"]), type(raw["home_pull_coef"])) == (float, float)
    assert declared_gain_penalty(ppo) == GainPenaltyConfig(coef=8.0, home_coef=80.0)
    assert not set(SYMMETRY_KEYS) & set(ppo) and critic_phase.CRITIC_PHASE_KEY not in ppo
    assert hyperparameters_sha256(config, "ppo") == STANCE_PPO_RECIPE_SHA256
    without = {**config, "ppo_kwargs": {key: value for key, value in ppo.items() if key not in GAIN_PENALTY_KEYS}}
    assert hyperparameters_sha256(without, "ppo") == STANCE_PPO_RECIPE_WITHOUT_GAIN_SHA256
    as_integers = {**config, "ppo_kwargs": {**ppo, "gain_penalty_coef": 8, "home_pull_coef": 80}}
    assert hyperparameters_sha256(as_integers, "ppo") != STANCE_PPO_RECIPE_SHA256
    assert stage_task_fingerprint(MODEL, "stance", stage_config=config)["task_sha256"] == STANCE_TASK_SHA256
    assert gate_config_sha256(gate_config_view(config["curriculum_kwargs"])) == STANCE_GATE_SHA256
    # The walk's [ppo] declares neither key: a warm start from the stance drops the checkpoint's record.
    assert not set(GAIN_PENALTY_KEYS) & set(load_stage_config(MODEL, "locomotion")["ppo_kwargs"])


def test_only_the_robot_stance_declares_the_gain_penalty_keys():
    """No other stage of any model, and no behavior recipe, declares the gain-penalty keys: the option was selected
    on this robot's stance alone."""
    from environments.shared.gain_penalty import GAIN_PENALTY_KEYS
    from environments.shared.species_names import model_ids

    declaring = []
    for model_id in model_ids():
        for entry in load_stage_manifest(model_id).stages:
            if set(GAIN_PENALTY_KEYS) & set(load_stage_config(model_id, entry.reference).get("ppo_kwargs", {})):
                declaring.append((str(model_id), entry.id))
    assert declaring == [(str(MODEL), "stance")]
    recipes = sorted((REPOSITORY_ROOT / "configs").glob("*/*/behaviors/*.toml"))
    assert recipes
    for path in recipes:
        recipe = tomllib.loads(path.read_text(encoding="utf-8"))
        assert not set(GAIN_PENALTY_KEYS) & set(recipe.get("ppo", {})), path


def test_the_walk_gate_is_mains_shared_provisional_walk_with_the_quadruped_clause():
    curriculum = load_stage_config(MODEL, "locomotion")["curriculum_kwargs"]
    assert curriculum["gate_kind"] == "command_tracking/v1" and curriculum["profile"] == "walk"
    for key, value in {**PROVISIONAL_WALK_THRESHOLDS, **PROVISIONAL_QUADRUPED_GAIT_THRESHOLDS}.items():
        assert curriculum[key] == value, key
    assert curriculum["min_lead_swaps_per_stride"] == 1.0
    assert curriculum["timesteps"] == 10_000_000
    assert not {key for key in curriculum if key.startswith("collapse_")}
    assert curriculum["warmup_ent_coef"] == 0.005
    text = (CONFIGS / "locomotion.toml").read_text(encoding="utf-8")
    assert "PROVISIONAL (D40, D52)" in text


# ---------------------------------------------------------------------------------------------------- live readers
def test_the_stance_report_and_the_command_panel_weigh_the_nominal_plant(monkeypatch):
    """The floor-truth morphology both reports divide by is built before the first reset, so its body weight is the
    nominal plant's on a randomised evaluation env, while a morphology built after a randomised reset is that
    episode's (design record §8.12, item 4)."""
    from environments.shared.command_tracking_panel import CommandPanelPlan, roll_command_panel, zero_action_predict
    from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, thresholds_from_curriculum
    from environments.shared.gait import morphology as gait_morphology
    from environments.shared.reporting import stance_report

    nominal = 12.750593 * 9.81
    weights: list[float] = []
    original = gait_morphology.Morphology.from_env.__func__  # type: ignore[attr-defined]

    def recording(cls, env, model_id, *args, **kwargs):
        built = original(cls, env, model_id, *args, **kwargs)
        weights.append(float(built.body_weight_n))
        return built

    monkeypatch.setattr(gait_morphology.Morphology, "from_env", classmethod(recording))
    stance = load_stage_config(MODEL, "stance")
    stance_report.run_panel(
        MODEL,
        predict=zero_action_predict(12),
        episodes=1,
        seed=3042,
        settle_steps=int(stance["curriculum_kwargs"]["settle_steps"]),
        horizon=1000,
        env_kwargs=dict(stance["env_kwargs"]),
        control_dt=0.02,
        floor_truth=True,
    )
    walk = load_stage_config(MODEL, "locomotion")
    thresholds = thresholds_from_curriculum(walk["curriculum_kwargs"])
    plan = CommandPanelPlan(profile="walk", seed_start=3042, seeds=(3042,), families=(CRUISE_FAMILY,), scanned=1)
    roll_command_panel(MODEL, walk, predict=zero_action_predict(12), thresholds=thresholds, plan=plan)
    assert weights and all(weight == pytest.approx(nominal, rel=1e-9) for weight in weights)
    env = _stage("stance")
    try:
        env.reset(seed=3042)
        episode = float(gait_morphology.Morphology.from_env(env, MODEL).body_weight_n)
        assert episode != pytest.approx(nominal, rel=1e-6)  # the episode's own weight
        with env.nominal_physics():
            assert float(gait_morphology.Morphology.from_env(env, MODEL).body_weight_n) == pytest.approx(nominal)
    finally:
        env.close()
