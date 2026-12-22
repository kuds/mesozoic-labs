"""The anatomical T. rex keeps the evidence-based proportions of an adult the size of "Sue" (FMNH PR 2081).

The life-size numbers below, in metres and kilograms, are those of the art sources
(art/tyrannosaurus_rex/sculpt/adult.json), repeated here so that the check still runs if the art moves to
its own repository. Their sources:

- Leg, foot and arm segments: joint centres of the laser-scanned "Stan" (BHI 3033) from Sellers et al. 2017
  (PMC5518979), scaled by thigh-bone length to Sue. Joint centres are closer together than whole bones are long.
- Body and tail length, body mass: Hutchinson et al. 2011 (PMC3192160).
- Leg angles: Bishop et al. 2018 (PMC6215443), for the close relative Daspletosaurus. The limits checked below are the
  span of the poses they tried.
- Head: Gignac and Erickson 2017 (PMC5435714).
"""

import mujoco
import numpy as np
import pytest

from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

SCALE = 0.21
MASS_KG = 9240.0
#: How far each foot stands outside the adult's narrow walking track, in model metres. See the stance comment
#: in the MJCF.
WIDER_STANCE_M = 0.012
#: Left-side joint centres: forward of the hips, left of the midline, above the ground.
JOINTS = {
    "l_thigh": (0.0, 0.355, 2.981),
    "l_tibia": (0.381, 0.480, 1.933),
    "l_metatarsus": (-0.004, 0.400, 0.874),
    "l_toe_d2": (0.355, 0.1745, 0.100),
    "l_toe_d3": (0.420, 0.380, 0.095),
    "l_toe_d4": (0.355, 0.600, 0.086),
    "l_arm": (2.220, 0.400, 2.401),
    "l_forearm": (2.022, 0.660, 2.194),
    "neck": (2.520, 0.0, 3.101),
    "skull": (3.690, 0.0, 3.401),
    "tail_1": (-0.920, 0.0, 2.981),
    "tail_2": (-2.177, 0.0, 2.961),
    "tail_3": (-3.346, 0.0, 2.951),
    "tail_4": (-4.697, 0.0, 2.936),
    "tail_5": (-5.985, 0.0, 2.926),
}
TIPS = {"head_tip": (4.934, 0.0, 3.051), "tail_tip": (-7.210, 0.0, 2.916)}
LEG = ("l_thigh", "l_tibia", "l_metatarsus")


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(TyrannosaurusRexAnatomicalEnv.MODEL_PATH))


@pytest.fixture(scope="module")
def built(model):
    """Every joint at zero: the pose the adult was measured in."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


@pytest.fixture(scope="module")
def standing(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def test_every_joint_is_where_the_adults_is(built):
    hip = JOINTS["l_thigh"][2] * SCALE
    for name, life_size in JOINTS.items():
        expected = SCALE * np.array(life_size)
        if name in LEG or "_toe_" in name:
            expected[1] += WIDER_STANCE_M * (1 - expected[2] / hip)
        np.testing.assert_allclose(built.body(name).xpos, expected, atol=1e-4, err_msg=name)
        if name.startswith("l_"):
            np.testing.assert_allclose(built.body("r" + name[1:]).xpos, expected * [1, -1, 1], atol=1e-4)
    for name, life_size in TIPS.items():
        np.testing.assert_allclose(built.site(name).xpos, SCALE * np.array(life_size), atol=1e-4, err_msg=name)


def test_the_legs_have_the_adults_length_for_the_body(built):
    """The hips stand at 0.25 of the snout-to-tail length. Through physics r12 they stood at 0.32."""
    length = built.site("head_tip").xpos[0] - built.site("tail_tip").xpos[0]
    hip = built.body("l_thigh").xpos[2]
    assert hip / length == pytest.approx(2.981 / 12.144, rel=1e-3)
    spans = [np.linalg.norm(built.body(b).xpos - built.body(a).xpos) for a, b in (("l_thigh", "l_tibia"), LEG[1:])]
    np.testing.assert_allclose(np.array(spans) / SCALE, [1.122, 1.130], atol=0.006)


def test_the_standing_leg_is_bent_like_a_close_relatives(standing):
    hip, knee, ankle = (standing.body(name).xpos * [1, 0, 1] for name in LEG)
    femur = np.degrees(np.arctan2(hip[2] - knee[2], knee[0] - hip[0]))
    thigh, shank = hip - knee, ankle - knee
    inside = np.degrees(np.arccos(thigh @ shank / np.linalg.norm(thigh) / np.linalg.norm(shank)))
    assert 65 < femur < 75
    assert 125 < inside < 145
    for side in ("l", "r"):
        sole = standing.geom(f"{side}_plantar_geom").xmat.reshape(3, 3)[2, 2]
        assert sole == pytest.approx(1.0, abs=1e-6)


def test_the_weight_and_balance_are_the_adults(model, standing):
    assert model.body_subtreemass[model.body("pelvis").id] == pytest.approx(MASS_KG * SCALE**3, rel=1e-4)
    # The adult's centre of mass lies 0.389 m ahead of its hips and 2.713 m up; standing swings the legs forward.
    com = standing.subtree_com[model.body("pelvis").id] / SCALE
    assert com[0] == pytest.approx(0.389, abs=0.03)
    assert com[2] == pytest.approx(2.713, abs=0.03)


def test_the_skin_is_the_adults_size_and_follows_the_skeleton(model, built):
    """Each skin is bound at the pose the skeleton is built in, so a changed skeleton needs a new skin."""
    hide = model.skin("hide").id
    first, count = model.skin_vertadr[hide], model.skin_vertnum[hide]
    vertices = model.skin_vert[first : first + count]
    size = np.ptp(vertices, axis=0) / SCALE
    assert size[0] == pytest.approx(12.2, abs=0.1)  # the bones, the skin of the snout and the end of the tail
    assert 1.45 <= size[1] <= 1.60  # across the arms and chest
    assert vertices[:, 2].min() == pytest.approx(0.0, abs=0.002)
    for skin in range(model.nskin):
        for bone in range(model.skin_boneadr[skin], model.skin_boneadr[skin] + model.skin_bonenum[skin]):
            body = model.skin_bonebodyid[bone]
            np.testing.assert_allclose(model.skin_bonebindpos[bone], built.xpos[body], atol=1e-6)
            np.testing.assert_allclose(model.skin_bonebindquat[bone], built.xquat[body], atol=1e-6)
