"""Tests that the Brachiosaurus model is physically set up correctly.

Validates the home keyframe: joint limits, mass distribution, and foot
contacts. These catch model regressions (e.g. mass changes, keyframe edits
that violate joint limits) before any RL training is attempted.

The Brachiosaurus is quadrupedal with front legs longer than rear legs
(giraffe-like posture). A normalized neutral action drives the active position
servos to the XML ``home`` keyframe controls -- NOT to their control-range
midpoints, which is what it did before plant_versions note 7 and is half of
why the zero-action statue used to fall on every episode. Separate
actuator-disabled tests characterize the truly passive plant. All four feet contact the ground in the noiseless home pose.
"""

import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import mujoco.viewer
import numpy as np
import pytest

from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.brachiosaurus_altithorax.scripts.measure_anatomy import home_measurements
from environments.shared.tests.static_balance_helpers import (
    ActuatorDisabledPassiveBase,
    JointLimitsAtHomeBase,
    MassDistributionBase,
    NeutralActionStabilityBase,
    body_group_mass,
    com_xy,
    get_foot_contacts_xy,
)

FOOT_GEOM_NAMES = ["fr_foot_geom", "fl_foot_geom", "rr_foot_geom", "rl_foot_geom"]
ROOT_BODY = "torso"


@pytest.fixture
def env():
    e = BrachiosaurusAltithoraxAnatomicalEnv(reset_noise_scale=0.0)
    e.reset(seed=0)
    yield e
    e.close()


def test_viewer_starts_in_measured_stance(monkeypatch):
    def check_pose(model, data):
        np.testing.assert_allclose(data.qpos, model.key("home").qpos)
        np.testing.assert_allclose(data.ctrl, model.key("home").ctrl)
        viewer = MagicMock()
        viewer.__enter__.return_value.is_running.return_value = False
        return viewer

    script = Path(__file__).resolve().parents[1] / "scripts" / "view_model.py"
    monkeypatch.setattr(mujoco.viewer, "launch_passive", check_pose)
    monkeypatch.setattr(sys, "argv", [str(script), "--embodiment", "anatomical"])
    runpy.run_path(str(script), run_name="__main__")


class TestHomePoseCOM:
    """Verify the home keyframe COM and foot contact properties."""

    def test_foot_contacts_exist(self, env):
        for name in FOOT_GEOM_NAMES:
            assert len(get_foot_contacts_xy(env.model, env.data, [name])) == 1, name

    def test_visible_length_reaches_the_tail_and_snout_landmarks(self, env):
        span = home_measurements(env.model, env.data)["visible_xyz_spans_m"][0]
        landmark_span = env.data.site("head_tip").xpos[0] - env.data.site("tail_tip").xpos[0]
        assert span == pytest.approx(landmark_span, abs=0.025)

    def test_limb_proportions_and_stance(self, env):
        model = env.model
        # Opposing elbow/stifle flexion and a raised shoulder must come from
        # the limb proportions and attachment heights in a level-footed pose.
        assert env.data.body("fr_thigh").xpos[2] > env.data.body("rr_thigh").xpos[2] + 0.08
        assert model.joint("fr_knee").axis @ model.joint("rr_knee").axis == pytest.approx(-1.0)
        humerus = np.linalg.norm(model.body("fr_shin").pos)
        femur = np.linalg.norm(model.body("rr_shin").pos)
        radius = np.linalg.norm(model.body("fr_meta").pos)
        metacarpus = np.linalg.norm(model.body("fr_foot").pos)
        assert humerus / femur == pytest.approx(1, rel=0.05)
        assert [humerus / metacarpus, radius / metacarpus] == pytest.approx([3.6, 2.4], rel=0.05)
        manus = model.geom("fr_foot_geom").size
        pes = model.geom("rr_foot_geom").size
        assert manus[0] < manus[1] and pes[0] > pes[1]

    def test_com_centered_laterally(self, env):
        com = com_xy(env.model, env.data, ROOT_BODY)
        assert abs(com[1]) < 0.15, (
            f"COM Y ({com[1]:.3f}) is off-center by more than 15 cm. The model may have asymmetric mass distribution."
        )

    def test_com_x_between_front_and_rear_hips(self, env):
        com = com_xy(env.model, env.data, ROOT_BODY)
        fr_thigh_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "fr_thigh")
        rr_thigh_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "rr_thigh")
        front_x = env.data.xpos[fr_thigh_id, 0]
        rear_x = env.data.xpos[rr_thigh_id, 0]
        min_x = min(front_x, rear_x) - 0.30
        max_x = max(front_x, rear_x) + 0.30
        assert min_x <= com[0] <= max_x, (
            f"COM X ({com[0]:.3f}) is outside hip range [{min_x:.3f}, {max_x:.3f}]. "
            "The mass distribution may be too front- or rear-heavy."
        )


class TestNeutralActionStability(NeutralActionStabilityBase):
    species_name = "Brachiosaurus"
    root_body_id_attr = "torso_id"
    max_height_drop = 0.10
    max_tilt_increase = 0.27  # 15 degrees

    def test_torso_starts_in_healthy_range(self, env):
        torso_z = env.data.xpos[env.torso_id, 2]
        assert 1.0 < torso_z < 3.5, f"Torso z ({torso_z:.3f}) is outside plausible range at reset."

    def test_survives_full_noise_free_episode(self, env):
        """The home-centered zero residual must remain viable for 1,000 Gym steps.

        The 100-step base test missed a slow collapse: under the old midpoint
        action mapping and half-strength leg servos the animal sagged 71.6 mm,
        drifted into a slow roll, and terminated ``fallen`` around step 200 —
        so the statue baseline read 0/40 full-horizon and no stage-1 result
        was interpretable (PLANT_VALIDATION §6, plant_versions note 7).
        """
        env.reset(seed=0)
        neutral_action = np.zeros(env.action_space.shape, dtype=np.float32)

        for step in range(1, env.max_episode_steps + 1):
            _, _, terminated, truncated, info = env.step(neutral_action)
            assert not terminated, (
                f"Brachiosaurus terminated at step {step}/{env.max_episode_steps} "
                f"under the XML home command: {info.get('termination_reason', 'unknown')}"
            )
            assert truncated is (step == env.max_episode_steps)


class TestActuatorDisabledPassive(ActuatorDisabledPassiveBase):
    species_name = "Brachiosaurus"
    root_body_id_attr = "torso_id"
    max_height_drop = 0.10
    max_tilt_increase = 0.15


class TestJointLimitsAtHome(JointLimitsAtHomeBase):
    knee_names = ["fr_knee", "fl_knee", "rr_knee", "rl_knee"]
    knee_margin_deg = 5.0


class TestMassDistribution(MassDistributionBase):
    root_body = ROOT_BODY
    mass_range = (150.0, 230.0)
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
    max_tail_fraction = 0.15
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

    def test_front_legs_heavier_than_rear(self, env):
        """Front legs should be heavier than rear legs (longer in Brachiosaurus)."""
        front_names = ["fr_thigh", "fr_shin", "fr_meta", "fr_foot", "fl_thigh", "fl_shin", "fl_meta", "fl_foot"]
        rear_names = ["rr_thigh", "rr_shin", "rr_meta", "rr_foot", "rl_thigh", "rl_shin", "rl_meta", "rl_foot"]
        front_mass = body_group_mass(env.model, front_names)
        rear_mass = body_group_mass(env.model, rear_names)
        assert front_mass > rear_mass, (
            f"Front leg mass ({front_mass:.2f} kg) should exceed rear leg mass "
            f"({rear_mass:.2f} kg) — Brachiosaurus has characteristically longer front legs."
        )
