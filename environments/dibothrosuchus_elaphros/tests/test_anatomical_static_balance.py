"""Tests that the Dibothrosuchus model is physically set up correctly.

Validates the home keyframe: joint limits, mass distribution, and foot
contacts. These catch model regressions (e.g. mass changes, keyframe edits
that violate joint limits) before any RL training is attempted.

The restored quadruped has longer hindlimbs than forelimbs.  Unlike the other species the stance geometry is baked
into the body offsets rather than into joint references, so every hinge joint
sits at 0 in the home keyframe and all four pads contact the floor at reset
with a 0.5 mm preload.
"""

import mujoco
import numpy as np
import pytest

from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared.tests.static_balance_helpers import (
    ActuatorDisabledPassiveBase,
    JointLimitsAtHomeBase,
    MassDistributionBase,
    NeutralActionStabilityBase,
    body_group_mass,
    com_xy,
)

FEET = ("fr", "fl", "rr", "rl")
ROOT_BODY = "torso"


@pytest.fixture
def env():
    e = DibothrosuchusElaphrosAnatomicalEnv(reset_noise_scale=0.0)
    e.reset(seed=0)
    yield e
    e.close()


class TestHomePoseCOM:
    """Verify the home keyframe COM and foot contact properties."""

    def test_all_four_feet_contact(self, env):
        floor = env.model.geom("floor").id
        contacts = [c for c in env.data.contact if floor in c.geom]
        for leg in FEET:
            support = {env.model.geom(name.format(s=leg)).id for name in env.FOOT_SUPPORT["support"]}
            touch = env.model.site(f"{leg}_foot_contact")
            center = env.data.site_xpos[touch.id]
            rotation = env.data.site_xmat[touch.id].reshape(3, 3)
            foot_contacts = [c for c in contacts if support.intersection(c.geom)]
            assert {gid for c in foot_contacts for gid in c.geom if gid != floor} == support
            for c in foot_contacts:
                local = (c.pos - center) @ rotation
                assert np.all(np.abs(local) <= touch.size), f"{leg} contact outside its touch volume"
            assert env.data.sensor(f"{leg}_foot_touch").data[0] > 0

    def test_com_centered_laterally(self, env):
        com = com_xy(env.model, env.data, ROOT_BODY)
        assert abs(com[1]) < 0.02, (
            f"COM Y ({com[1]:.4f}) is off-center by more than 2 cm on a 1.30 m animal. "
            "The model may have asymmetric mass distribution."
        )

    def test_com_between_the_girdles(self, env):
        """A hindlimb-dominant quadruped carries its COM behind the midpoint of
        the support polygon, but it must still sit between the two girdles."""
        com = com_xy(env.model, env.data, ROOT_BODY)
        shoulder_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "fr_thigh")
        hip_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "rr_thigh")
        front_x = env.data.xpos[shoulder_id, 0]
        rear_x = env.data.xpos[hip_id, 0]
        assert rear_x < com[0] < front_x, (
            f"COM X ({com[0]:.4f}) is outside the girdle span [{rear_x:.4f}, {front_x:.4f}]."
        )

    def test_rear_pads_carry_more_load_than_front(self, env):
        """The hindlimbs are the longer, heavier pair and take the larger share."""
        for _ in range(600):
            mujoco.mj_step(env.model, env.data)
        front = env.data.sensordata[env._sensor_fr_foot] + env.data.sensordata[env._sensor_fl_foot]
        rear = env.data.sensordata[env._sensor_rr_foot] + env.data.sensordata[env._sensor_rl_foot]
        assert rear > front, f"Rear pad load {rear:.2f} N should exceed front {front:.2f} N."

    def test_tail_is_carried_clear_of_the_ground(self, env):
        """The croc high walk holds the whole tail off the floor."""
        for _ in range(600):
            mujoco.mj_step(env.model, env.data)
        tail_tip_z = env.data.site_xpos[env.tail_tip_site_id, 2]
        assert tail_tip_z > 0.15, (
            f"Tail tip settled at {tail_tip_z:.3f} m. The tail joint stiffness may have "
            "regressed, which makes incidental tail-ground contact the dominant failure."
        )


class TestNeutralActionStability(NeutralActionStabilityBase):
    species_name = "Dibothrosuchus"
    root_body_id_attr = "torso_id"
    max_height_drop = 0.02  # 6% of the 0.313 m stance
    max_tilt_increase = 0.10  # ~6 degrees

    def test_trunk_starts_in_healthy_range(self, env):
        torso_z = env.data.xpos[env.torso_id, 2]
        assert 0.18 < torso_z < 0.55, f"Trunk z ({torso_z:.3f}) is outside plausible range at reset."


class TestActuatorDisabledPassive(ActuatorDisabledPassiveBase):
    species_name = "Dibothrosuchus"
    root_body_id_attr = "torso_id"
    max_height_drop = 0.03
    max_tilt_increase = 0.10


class TestJointLimitsAtHome(JointLimitsAtHomeBase):
    knee_names = ["fr_knee", "fl_knee", "rr_knee", "rl_knee"]
    knee_margin_deg = 15.0


class TestMassDistribution(MassDistributionBase):
    root_body = ROOT_BODY
    mass_range = (7.0, 11.0)
    leg_body_names = [
        "fr_thigh",
        "fr_shin",
        "fr_meta",
        "fr_foot",
        "fl_thigh",
        "fl_shin",
        "fl_meta",
        "fl_foot",
        "rr_thigh",
        "rr_shin",
        "rr_meta",
        "rr_foot",
        "rl_thigh",
        "rl_shin",
        "rl_meta",
        "rl_foot",
    ]
    min_leg_fraction = 0.20
    tail_body_names = ["tail_1", "tail_2", "tail_3", "tail_4"]
    max_tail_fraction = 0.20
    symmetry_pairs = [
        ("fr_thigh", "fl_thigh"),
        ("fr_shin", "fl_shin"),
        ("fr_meta", "fl_meta"),
        ("fr_foot", "fl_foot"),
        ("rr_thigh", "rl_thigh"),
        ("rr_shin", "rl_shin"),
        ("rr_meta", "rl_meta"),
        ("rr_foot", "rl_foot"),
    ]

    def test_rear_legs_heavier_than_front(self, env):
        """The reconstructed hindlimbs carry a larger share of the simulated limb mass."""
        front_names = ["fr_thigh", "fr_shin", "fr_meta", "fr_foot", "fl_thigh", "fl_shin", "fl_meta", "fl_foot"]
        rear_names = ["rr_thigh", "rr_shin", "rr_meta", "rr_foot", "rl_thigh", "rl_shin", "rl_meta", "rl_foot"]
        front_mass = body_group_mass(env.model, front_names)
        rear_mass = body_group_mass(env.model, rear_names)
        assert rear_mass > front_mass, (
            f"Rear leg mass ({rear_mass:.2f} kg) should exceed front leg mass ({front_mass:.2f} kg) — "
            "the rig assigns the larger thigh and crus to the rear."
        )


class TestHomeGeometry:
    """Pin the authored stance so a keyframe edit cannot silently change it."""

    def test_anterior_armor_starts_with_one_midline_plate_then_seven_pairs(self, env):
        """Count visible connected shields on C3–D1 (IVPP V7907, Wu & Chatterjee fig. 9A)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        model = env.model

        def centers(name):
            skin = model.skin(name).id
            face_start, face_count = model.skin_faceadr[skin], model.skin_facenum[skin]
            vert_start, vert_count = model.skin_vertadr[skin], model.skin_vertnum[skin]
            faces = model.skin_face[face_start : face_start + face_count]
            vertices = model.skin_vert[vert_start : vert_start + vert_count]
            # Faces use local indices. Each connected component is one shield,
            # irrespective of tessellation or order within a single skin.
            a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
            graph = coo_matrix((np.ones_like(a), (a, b)), shape=(vert_count, vert_count))
            count, component = connected_components(graph, directed=False)
            return np.array([vertices[component == i].mean(axis=0) for i in range(count)])

        leading = centers("nuchal_scale")
        paired = centers("cervical_scale")
        assert len(leading) == 1 and abs(leading[0, 1]) < 1e-5
        left = sorted(paired[paired[:, 1] > 0], key=lambda v: v[0])
        right = sorted(paired[paired[:, 1] < 0], key=lambda v: v[0])
        assert len(left) == len(right) == 7
        np.testing.assert_allclose(left, np.array(right) * (1, -1, 1), atol=1e-5)
        # All eight levels belong near the neck, ahead of the shoulder.
        assert leading[0, 0] > left[-1][0] > left[0][0] > model.body("fr_thigh").pos[0]

    def test_neck_base_dorsal_contour_has_no_sharp_corner(self, env):
        from environments.dibothrosuchus_elaphros.scripts.render_review import neck_corner

        model = env.model
        scene = mujoco.MjvScene(model, maxgeom=2 * model.ngeom)
        mujoco.mjv_updateScene(
            model, env.data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        # The old rigid neck met the trunk with a change of tens of degrees
        # between adjoining 10 mm chords. Use the same 140 mm shoulder
        # window as the matched standing/stride plates, independent of light.
        assert neck_corner(model, env.data, scene) < 8

    @pytest.mark.parametrize("pitch,yaw", [(0, 0), (16, -20), (-24, 20)])
    def test_skin_joins_across_the_occiput_when_the_neck_flexes(self, env, pitch, yaw):
        model, data = env.model, env.data
        data.joint("head_pitch").qpos[0] = np.deg2rad(pitch)
        data.joint("neck_yaw").qpos[0] = np.deg2rad(yaw)
        mujoco.mj_forward(model, data)
        scene = mujoco.MjvScene(model, maxgeom=2 * model.ngeom)
        mujoco.mjv_updateScene(
            model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene
        )

        def rim(name, at_front):
            skin = model.skin(name).id
            # Locate the coincident ring in the common reference frame and
            # compare its actual skinned positions in this articulated pose.
            count, start = model.skin_vertnum[skin], model.skin_vertadr[skin]
            x = model.skin_vert[start : start + count, 0]
            indices = np.flatnonzero(x == (x.max() if at_front else x.min()))
            return scene.skinvert.reshape(-1, 3)[scene.skinvertadr[skin] + indices]

        np.testing.assert_allclose(rim("axial_hide", True), rim("cranial_skin", False), atol=2e-6)

    def test_every_hinge_joint_is_zero_at_home(self, env):
        home = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        qpos = env.model.key_qpos[home]
        assert qpos[7:].tolist() == [0.0] * (env.model.nq - 7), (
            "The stance is authored into the body offsets: every hinge joint must be 0 at home."
        )

    def test_home_control_vector_is_zero(self, env):
        home = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        assert env.model.key_ctrl[home].tolist() == [0.0] * env.model.nu

    def test_snout_tip_and_tail_tip_span_the_animal(self, env):
        """Nose-to-tail length is the headline dimension in the MJCF comment."""
        snout_x = env.data.site_xpos[env.snout_tip_site_id, 0]
        tail_x = env.data.site_xpos[env.tail_tip_site_id, 0]
        length = float(snout_x - tail_x)
        assert length == pytest.approx(1.30, abs=0.015)

    def test_skull_length_and_snout_contact_match_the_visible_snout(self, env):
        """The snout_tip site and the colliding snout capsule's front end sit at the skin's tip.

        Physics r4 removed the snout_snap box (prey-only collision, decision D-D59) whose front face
        this test also pinned there; the snout capsule, which meets the floor, ends at the same point.
        """
        # The visible skin vertices are in world coordinates after a scene update.
        model = env.model
        scene = mujoco.MjvScene(model, maxgeom=2 * model.ngeom)
        mujoco.mjv_updateScene(
            model, env.data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        skin = model.skin("cranial_skin").id
        start, count = scene.skinvertadr[skin], scene.skinvertnum[skin]
        x = scene.skinvert.reshape(-1, 3)[start : start + count, 0]
        assert np.ptp(x) == pytest.approx(0.164, abs=0.002)
        assert max(x) == pytest.approx(env.data.site("snout_tip").xpos[0], abs=0.001)
        snout = env.data.geom("snout_geom")
        axis = snout.xmat.reshape(3, 3)[:, 2]
        radius, half_length = model.geom("snout_geom").size[:2]
        snout_front = snout.xpos[0] + abs(axis[0]) * half_length + radius
        assert snout_front == pytest.approx(max(x), abs=0.001)
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "snout_snap") == -1

    @pytest.mark.parametrize("side", ["r", "l"])
    def test_forelimb_proportions_and_opposed_joint_flexion(self, env, side):
        humerus = env.model.body(f"f{side}_shin").pos
        radius = env.model.body(f"f{side}_meta").pos
        assert np.linalg.norm(humerus) == pytest.approx(0.1125, abs=0.001)
        assert np.linalg.norm(radius) == pytest.approx(0.0975, abs=0.001)
        assert humerus[0] < 0 < radius[0]  # elbow behind shoulder, carpus ahead of elbow
        assert env.model.body(f"r{side}_shin").pos[0] > 0 > env.model.body(f"r{side}_meta").pos[0]

    @pytest.mark.parametrize("leg", FEET)
    def test_loaded_rays_have_a_medial_first_digit_and_long_third_digit(self, env, leg):
        tips = []
        for ray in range(1, 5):
            name = f"{leg}_digit_{ray}"
            geom = env.data.geom(name)
            axis = geom.xmat.reshape(3, 3)[:, 2]
            tip = geom.xpos + axis * np.sign(axis[0]) * env.model.geom(name).size[1]
            tips.append(tip)
        foot_y = env.data.body(f"{leg}_foot").xpos[1]
        outward = 1 if leg.endswith("l") else -1
        assert (tips[0][1] - foot_y) * outward < 0 < (tips[3][1] - foot_y) * outward
        assert np.argmax([tip[0] for tip in tips]) == 2
