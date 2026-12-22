"""Tests that the T-Rex model is physically set up for static balance.

Validates the home keyframe: COM projection, support polygon, joint limits,
neutral-action stability, and actuator-disabled passive behavior. These catch
model regressions (e.g. mass changes that shift COM behind the feet, or
keyframe edits that violate joint limits) before any RL training is attempted.

Mirrors the velociraptor static balance tests, adapted for T-Rex proportions
(heavier mass, higher pelvis, same digitigrade foot structure).
"""

import mujoco
import numpy as np
import pytest

from environments.shared.tests.static_balance_helpers import (
    ActuatorDisabledPassiveBase,
    HomePoseCOMBase,
    JointLimitsAtHomeBase,
    MassDistributionBase,
    NeutralActionStabilityBase,
)
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

FOOT_GEOM_NAMES = [
    "r_plantar_geom",
    "l_plantar_geom",
    "r_toe_d3_geom",
    "l_toe_d3_geom",
    "r_toe_d4_geom",
    "l_toe_d4_geom",
    "r_metatarsus_geom",
    "l_metatarsus_geom",
]
ROOT_BODY = "pelvis"


@pytest.fixture
def env():
    e = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0, nosedive_termination_threshold=0.35)
    e.reset(seed=0)
    yield e
    e.close()


class TestHomePoseCOM(HomePoseCOMBase):
    foot_geom_names = FOOT_GEOM_NAMES
    root_body = ROOT_BODY
    ankle_body_names = ("r_metatarsus", "l_metatarsus")
    max_ankle_offset = 0.15
    max_support_distance = 0.20
    species_label = "T-Rex"

    def test_plantar_contacts_are_shallow(self, env):
        """The home stance loads the pads without a reset impact."""
        floor_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        plantar_ids = {
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("r_plantar_geom", "l_plantar_geom")
        }
        contacts = {
            plantar_id: [
                env.data.contact[index]
                for index in range(env.data.ncon)
                if plantar_id in (env.data.contact[index].geom1, env.data.contact[index].geom2)
                and floor_id in (env.data.contact[index].geom1, env.data.contact[index].geom2)
            ]
            for plantar_id in plantar_ids
        }

        assert all(contacts.values()), "both plantar pads must load the floor"
        assert min(contact.dist for pad_contacts in contacts.values() for contact in pad_contacts) >= -0.001


@pytest.mark.parametrize(("side", "medial"), [("r", 1), ("l", -1)])
def test_adult_hindlimb_and_weight_bearing_digits(env, side, medial):
    """Measure the compiled joint centres and collision capsules at home."""
    data, model = env.data, env.model
    hip, knee, ankle, ball = [data.body(f"{side}_{name}").xpos for name in ("thigh", "tibia", "metatarsus", "toe_d3")]
    femur, tibia, metatarsus = np.linalg.norm(np.diff([hip, knee, ankle, ball], axis=0), axis=1)
    # The adult's joint centres (test_adult_proportions.py) lie 1.122 m and 1.130 m apart.  Whole bones, which the
    # r12 legs followed, give 0.90 to 0.92.  The last span runs to the bend of the toes, ahead of the first toe bones.
    assert tibia / femur == pytest.approx(1.007, abs=0.01)
    assert metatarsus / femur == pytest.approx(0.791, abs=0.02)
    knee_angle = np.rad2deg(np.arccos((hip - knee) @ (ankle - knee) / (femur * tibia)))
    assert knee_angle == pytest.approx(138.8, abs=0.1)
    assert ankle[2] > 0.18

    angles = []
    lengths = []
    for digit in (2, 3, 4):
        geom = model.geom(f"{side}_toe_d{digit}_geom")
        direction = data.geom_xmat[geom.id].reshape(3, 3)[:, 2].copy()
        if direction[0] < 0:
            direction *= -1
        lengths.append(2 * geom.size[1])
        angles.append(np.rad2deg(np.arctan2(medial * direction[1], direction[0])))
    # Ahead of the bend digit II is longer than digit IV.  The bones of II and III lie 27 deg apart, III and IV 30.
    assert lengths[1] > lengths[0] > lengths[2]
    assert 0.0 < angles[0] < -angles[2]
    assert angles[1] == pytest.approx(0, abs=0.01)
    assert 55.5 < angles[0] - angles[2] < 58.5


class TestNeutralActionStability(NeutralActionStabilityBase):
    species_name = "T-Rex"
    root_body_id_attr = "pelvis_id"
    max_height_drop = 0.11  # 0.15 on r12's longer legs
    max_tilt_increase = 0.27  # 15 degrees

    def test_neutral_controls_match_complete_home(self, env):
        """Residual action zero must command every home-keyframe control."""
        neutral_ctrl = env._scale_action(np.zeros(env.action_space.shape, dtype=np.float32))
        np.testing.assert_allclose(
            neutral_ctrl,
            env.model.key_ctrl[env.home_keyframe_id],
            atol=1e-12,
        )

    def test_survives_full_noise_free_episode(self, env):
        """The neutral stance must remain viable for the full Stage-1 horizon."""
        env.reset(seed=0)
        neutral_action = np.zeros(env.action_space.shape, dtype=np.float32)

        for step in range(1, env.max_episode_steps + 1):
            _, _, terminated, truncated, info = env.step(neutral_action)
            assert not terminated, (
                f"T-Rex terminated at step {step}/{env.max_episode_steps} "
                f"under its neutral stance command: {info.get('termination_reason', 'unknown')}"
            )
            assert truncated is (step == env.max_episode_steps)

    @pytest.mark.parametrize("seed", (0, 27, 38, 44))
    def test_survives_representative_jax_joint_noise(self, env, seed):
        """The stance tolerates Stage-1 joint noise without SB3-only root noise."""
        env.reset_noise_scale = 0.05
        env.reset(seed=seed)

        home_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        env.data.qpos[2] = env.model.key_qpos[home_id, 2]
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        neutral_action = np.zeros(env.action_space.shape, dtype=np.float32)
        for step in range(1, env.max_episode_steps + 1):
            _, _, terminated, truncated, info = env.step(neutral_action)
            assert not terminated, (
                f"T-Rex terminated at step {step}/{env.max_episode_steps} "
                f"from seed {seed} with JAX-style joint noise: "
                f"{info.get('termination_reason', 'unknown')}"
            )
            assert truncated is (step == env.max_episode_steps)


class TestLateralSwayStiffness:
    """The hip-roll servos must out-stiffen the body's lateral gravity moment (plant_versions note 13).

    With both feet planted the two hip-roll servos and their joint springs
    resist lateral sway in parallel, so the stance is stable only while
    ``2 x (kp + k)`` exceeds ``m.g.h``: the animal's weight times its CoM
    height, measured on the settled statue (477.4 N.m/rad on physics r13,
    whose shorter legs put the CoM at 0.5687 m; 729.1 at 0.8670 m on r10,
    whose level tail raised it, 704.6 at 0.8379 m on r9, and 704.4 at
    0.8377 m on r8).  Physics r7 kept the raptor-era kp
    150, which gave 380 (0.54x): the servos could not pull the reset's
    hip-roll noise back, and the statue stood rolled onto its pad edges with
    the outer digit lifted, like the trained stances' propped leg.  kp 600
    gave 1280 (1.76x on r10, 1.82x on r9), and r13's kp 400 gives 880
    (1.84x).  The bar is 1.5x, so a later re-sizing has to keep real margin
    rather than just clear the instability.
    """

    def test_hip_roll_servos_out_stiffen_the_lateral_gravity_moment(self, env):
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for _ in range(600):
            env.step(action)
        model = env.model
        mass = float(model.body_subtreemass[env.pelvis_id])
        com_height = env._clearance(env.data.subtree_com[env.pelvis_id])
        gravity_stiffness = mass * -float(model.opt.gravity[2]) * com_height
        assert gravity_stiffness == pytest.approx(477.4, rel=0.01)

        servo_stiffness = []
        for side in ("r", "l"):
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_hip_roll_act")
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll")
            servo_stiffness.append(float(model.actuator_gainprm[actuator_id, 0] + model.jnt_stiffness[joint_id]))
        assert servo_stiffness[0] == servo_stiffness[1], "hip-roll servos must be symmetric"
        assert sum(servo_stiffness) > 1.5 * gravity_stiffness, (
            f"2 x (kp + k) = {sum(servo_stiffness):.0f} N.m/rad against m.g.h = {gravity_stiffness:.1f}: "
            f"{sum(servo_stiffness) / gravity_stiffness:.2f}x, under the 1.5x lateral-sway margin"
        )


class TestActuatorDisabledPassive(ActuatorDisabledPassiveBase):
    species_name = "T-Rex"
    root_body_id_attr = "pelvis_id"
    max_height_drop = 0.05
    max_tilt_increase = 0.15


class TestJointLimitsAtHome(JointLimitsAtHomeBase):
    knee_names = ["r_knee", "l_knee"]
    knee_margin_deg = 20.0

    def test_leg_springs_do_not_fight_the_stance(self, env):
        """Passive leg springs must not fight the intended stance.

        Through physics r12 every leg spring rested at the home angle.  On r13 they rest at angle zero, the pose the
        adult was measured in, and home turns the hips -3.3 deg and the ankles +3.3 deg from it.  Those four springs
        pull with 40 x 0.0576 = 2.30 N.m at home, under a tenth of the load their servos carry there.
        """
        model = env.model
        home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        joint_names = [
            f"{side}_{suffix}"
            for side in ("r", "l")
            for suffix in (
                "hip_pitch",
                "hip_roll",
                "knee",
                "ankle",
                "toe_d2_joint",
                "toe_d3_joint",
                "toe_d4_joint",
            )
        ]
        for name in joint_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_address = model.jnt_qposadr[joint_id]
            home = model.key_qpos[home_id, qpos_address]
            stretch = abs(model.qpos_spring[qpos_address] - home)
            if name.endswith(("hip_pitch", "ankle")):
                torque = model.jnt_stiffness[joint_id] * stretch
                actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_act")
                servo = model.actuator_gainprm[actuator_id, 0] * abs(model.key_ctrl[home_id, actuator_id] - home)
                assert torque == pytest.approx(2.30, abs=0.01), name
                assert torque < 0.1 * servo, name
            else:
                assert stretch == pytest.approx(0.0, abs=1e-6), name


class TestMassDistribution(MassDistributionBase):
    root_body = ROOT_BODY
    mass_range = (60.0, 100.0)
    leg_body_names = [
        "r_thigh",
        "r_tibia",
        "r_metatarsus",
        "r_toe_d2",
        "r_toe_d3",
        "r_toe_d4",
        "l_thigh",
        "l_tibia",
        "l_metatarsus",
        "l_toe_d2",
        "l_toe_d3",
        "l_toe_d4",
    ]
    min_leg_fraction = 0.15
    tail_body_names = ["tail_1", "tail_2", "tail_3", "tail_4", "tail_5"]
    max_tail_fraction = 0.30
    symmetry_pairs = [
        ("r_thigh", "l_thigh"),
        ("r_tibia", "l_tibia"),
        ("r_metatarsus", "l_metatarsus"),
        ("r_toe_d2", "l_toe_d2"),
        ("r_toe_d3", "l_toe_d3"),
        ("r_toe_d4", "l_toe_d4"),
    ]
