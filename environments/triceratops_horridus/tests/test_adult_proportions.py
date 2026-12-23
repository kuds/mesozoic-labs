"""The anatomical Triceratops keeps the evidence-based proportions of an adult the size of USNM 4842.

USNM 4842 is the Smithsonian mount, scanned in three dimensions as USNM PAL 500000. It is a composite of about ten
animals, and its skull was enlarged by 15 % in the scan. The head below is the scanned one divided by 1.15. The
numbers, in metres, degrees and kilograms, are those of the art sources (mesozoic-labs/mesozoic-skins,
triceratops_horridus/sculpt/adult.json), repeated here so that the check runs without them. Their sources:

- Joint centers: estimated from the scanned bones, which keep their measured lengths. The gaps between them are
  chosen. The thigh bone is 1.162 m long on the scan and 1.15 m in Hatcher, Marsh and Lull 1907 (USGS Monograph 49,
  p. 192). Joint centers are closer together than whole bones are long.
- Standing angles: chosen. Knee, ankle and thigh are close to those of the mounted T. prorsus SMA 0401 (Maganuco et
  al. 2026, doi 10.3897/sjp.145.209325). The bent elbow follows the arm of Chasmosaurus (Thompson and Holmes 2007,
  Palaeontologia Electronica 10(1):5A).
- Head tilt: chosen, from the position of the skull joint in the 1905 mount (Hatcher et al. 1907).
- Body mass: estimated from the volume of the reconstructed outline. Published volumes of this skeleton give 5.3 to
  10.0 t (Dempsey et al. 2025, doi 10.1111/brv.70026).
- Ground outlines: estimated for the hind foot, chosen for the hand, both drawn around the scanned toes and fingers.
- Joint ranges: chosen. The elbow and the upper arm follow Thompson and Holmes 2007.
"""

import mujoco
import numpy as np
import pytest

from environments.shared.surface_bounds import skin_bounds
from environments.triceratops_horridus.anatomical import MODEL_PATH

#: The trunk frame lies midway between the hip and shoulder joints, 0.92 m ahead of the hips.
TRUNK = (0.92, 0.0, 1.66)
#: Left-side joint centers: forward of the hips, left of the midline, above the ground.
JOINTS = {
    "left_hind_upper": (0.0, 0.370, 2.059),
    "left_hind_lower": (0.176, 0.522, 1.152),
    "left_hind_pes": (-0.051, 0.384, 0.410),
    "left_fore_upper": (1.830, 0.400, 1.267),
    "left_fore_lower": (1.419, 0.583, 0.884),
    "left_fore_manus": (1.565, 0.477, 0.340),
    "cervicals": (1.968, 0.0, 1.522),
    "skull": (2.885, 0.0, 1.433),
    "dentary": (2.845, 0.0, 1.110),
    "caudals_1": (-0.721, 0.0, 2.000),
    "caudals_2": (-1.462, 0.0, 1.487),
    "caudals_3": (-2.178, 0.0, 1.031),
}
TAIL_TIP = (-2.987, 0.0, 0.870)
LEG = ("left_hind_upper", "left_hind_lower", "left_hind_pes")
ARM = ("left_fore_upper", "left_fore_lower", "left_fore_manus")
#: Distance between two joint centers, and the greatest length of the bone between them.
SPANS = {
    ("left_hind_upper", "left_hind_lower"): (0.936, 1.162),
    ("left_fore_upper", "left_fore_lower"): (0.591, 0.785),
    ("left_fore_lower", "left_fore_manus"): (0.573, 0.651),
}
MASS_KG = 5936.0
#: Volumes of the reconstructed outline in cubic metres. The trunk has both hind legs, the arms are for both sides.
VOLUMES = {
    "trunk": 4.605,
    "neck": 0.42,
    "tail": 0.26,
    "head": 0.26,
    "frill": 0.093,
    "upper_arms": 0.12,
    "forearms": 0.18,
}
#: Kilograms per cubic metre of flesh with its bones, and of the bony frill and the horns.
FLESH, HORN = 1050, 2000
#: Ground outline of the left foot: from back to front, from the midline outward, and the turn outward.
SOLES = {
    "left_hind": ((-0.115, 0.433), (0.185, 0.673), 15.0),
    "left_fore": ((1.535, 1.919), (0.287, 0.749), 24.0),
}


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """Every joint at zero: the pose the adult was measured in, and the model's home pose."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    np.testing.assert_array_equal(data.qpos[7:], 0.0)
    return data


def _adult(point):
    """A world position in the adult's own axes, with x measured from the hip joints."""
    return np.asarray(point) + [TRUNK[0], 0.0, 0.0]


def _span(data, a, b):
    return float(np.linalg.norm(data.body(a).xpos - data.body(b).xpos))


def _inner_angle(data, chain):
    a, b, c = (data.body(name).xpos for name in chain)
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def test_every_joint_is_where_the_adults_is(standing):
    np.testing.assert_allclose(_adult(standing.body("trunk").xpos), TRUNK, atol=1e-4)
    for name, expected in JOINTS.items():
        np.testing.assert_allclose(_adult(standing.body(name).xpos), expected, atol=1e-4, err_msg=name)
        if name.startswith("left_"):
            mirrored = standing.body(name.replace("left", "right")).xpos * [1, -1, 1]
            np.testing.assert_allclose(mirrored, standing.body(name).xpos, atol=1e-12, err_msg=name)


def test_the_tail_drops_from_the_hips_and_ends_low(model, standing):
    """The guide of the last tail segment runs from its joint to the tip."""
    guide = standing.geom("caudal_centra_3")
    half = guide.xmat.reshape(3, 3)[:, 2] * model.geom("caudal_centra_3").size[1]
    ends = sorted((_adult(guide.xpos + sign * half) for sign in (-1, 1)), key=lambda end: end[0])
    np.testing.assert_allclose(ends, [TAIL_TIP, JOINTS["caudals_3"]], atol=1e-4)


def test_joint_centers_are_closer_together_than_the_bones_are_long(standing):
    """In physics r1 shoulder and elbow were 0.740 m apart, more than the 0.708 m humerus of its reference skeleton."""
    for (a, b), (between_joints, whole_bone) in SPANS.items():
        assert _span(standing, a, b) == pytest.approx(between_joints, abs=1e-3)
        assert _span(standing, a, b) < whole_bone
    assert _span(standing, "left_hind_lower", "left_hind_pes") == pytest.approx(0.788, abs=1e-3)
    assert _span(standing, "left_hind_upper", "left_fore_upper") == pytest.approx(1.994, abs=1e-3)


def test_the_hips_stand_high_and_the_shoulders_low_on_bent_arms(standing):
    """The brackets are the ranges that the sources can defend. Physics r1 had its shoulders at 1.610 m."""
    assert 2.00 <= standing.body("left_hind_upper").xpos[2] <= 2.18
    assert 0.99 <= standing.body("left_fore_upper").xpos[2] <= 1.35
    assert _inner_angle(standing, ARM) == pytest.approx(112, abs=1)  # 95 to 125
    assert _inner_angle(standing, LEG) == pytest.approx(146, abs=1)  # 140 to 155
    hip, knee, ankle = (standing.body(name).xpos for name in LEG)
    assert np.degrees(np.arctan2(knee[0] - hip[0], hip[2] - knee[2])) == pytest.approx(11, abs=1)
    assert np.degrees(np.arctan2(knee[0] - ankle[0], knee[2] - ankle[2])) == pytest.approx(17, abs=1)


def test_the_head_hangs_from_a_level_neck(standing):
    """The skull's own x axis follows the upper tooth row, 30 degrees beak-down. Sources defend 10 to 45."""
    forward = standing.body("skull").xmat.reshape(3, 3)[:, 0]
    assert np.degrees(np.arctan2(-forward[2], forward[0])) == pytest.approx(30, abs=1e-6)
    neck = standing.body("skull").xpos - standing.body("cervicals").xpos
    assert abs(np.degrees(np.arctan2(neck[2], neck[0]))) < 10


def test_the_weight_and_balance_are_the_adults(model, standing):
    """The hands carry 42 to 58 % of the weight in the published models of this skeleton."""
    assert model.body_mass.sum() == pytest.approx(MASS_KG, abs=1e-6)
    com = _adult(standing.subtree_com[model.body("trunk").id])
    np.testing.assert_allclose(com, [0.83, 0.0, 1.53], atol=5e-3)
    hand, foot = (_adult(standing.site(f"left_{limb}_sole").xpos)[0] for limb in ("fore", "hind"))
    assert 0.42 <= (com[0] - foot) / (hand - foot) <= 0.58


def test_the_mass_follows_the_volumes_of_the_outline(model):
    mass = {model.body(b).name: float(model.body_mass[b]) for b in range(1, model.nbody)}
    both = {name[5:]: 2 * kg for name, kg in mass.items() if name.startswith("left_")}
    parts = {
        "neck": mass["cervicals"],
        "tail": sum(mass[f"caudals_{i}"] for i in (1, 2, 3)),
        "upper_arms": both["fore_upper"],
        "forearms": both["fore_lower"] + both["fore_manus"],
    }
    for part, kg in parts.items():
        assert kg == pytest.approx(FLESH * VOLUMES[part], abs=1.5), part
    head = mass["skull"] + mass["dentary"]
    assert head == pytest.approx(FLESH * VOLUMES["head"] + HORN * VOLUMES["frill"], abs=1.5)
    # The lungs make the trunk lighter than the rest of the flesh.
    trunk = mass["trunk"] + both["hind_upper"] + both["hind_lower"] + both["hind_pes"]
    assert 850 < trunk / VOLUMES["trunk"] < FLESH


@pytest.mark.parametrize("foot", SOLES)
def test_the_pads_fill_the_ground_outline_of_the_foot(model, standing, foot):
    """The pads carry the weight of toes I to IV and of fingers I to III. Fingers IV and V carry none."""
    along, across, outward = SOLES[foot]
    bounds = np.stack([skin_bounds(model, standing, model.geom(f"{foot}_pad_{i}").id) for i in (1, 2, 3)])
    np.testing.assert_allclose(bounds[:, 0, 2], 0.0, atol=1e-9)
    low, high = _adult(bounds[:, 0].min(axis=0)), _adult(bounds[:, 1].max(axis=0))
    for (near, far), least, a, b in ((along, 0.85, low[0], high[0]), (across, 0.80, low[1], high[1])):
        assert near - 0.01 <= a and b <= far + 0.01
        assert (b - a) / (far - near) >= least
    forward = standing.geom(f"{foot}_pad_1").xmat.reshape(3, 3)[:, 0]
    assert np.degrees(np.arctan2(forward[1], forward[0])) == pytest.approx(outward, abs=1e-6)
    sole = model.site(f"{foot}_sole")
    for i in (1, 2, 3):
        pad = model.geom(f"{foot}_pad_{i}")
        local = standing.site(sole.id).xmat.reshape(3, 3).T @ (standing.geom(pad.id).xpos - standing.site(sole.id).xpos)
        assert (np.abs(local[:2]) + pad.size[:2] <= sole.size[:2]).all()


def test_every_pad_touches_the_ground_in_the_home_pose(model, standing):
    """The area under all four feet scales the pushes of the recover stage. The pads end exactly at the ground.

    Without their small contact margin, rounding would decide which of them count.
    """
    touching = {model.geom(geom).name for pair in standing.contact.geom for geom in pair} - {"ground"}
    assert touching == {
        f"{side}_{limb}_pad_{i}" for side in ("left", "right") for limb in ("fore", "hind") for i in (1, 2, 3)
    }


def test_the_joints_reach_every_angle_the_evidence_asks_for(model):
    """Inner angles in space at both ends of each range, and the reach of the head from a level gaze to the ground."""
    data = mujoco.MjData(model)

    def at(joint, degrees):
        data.qpos[:] = model.qpos0
        for name, value in zip(np.atleast_1d(joint), np.atleast_1d(degrees), strict=True):
            data.joint(name).qpos[0] = np.radians(value)
        mujoco.mj_kinematics(model, data)

    for joint, chain, needed in (
        ("left_fore_elbow", ARM, (80, 150)),
        ("left_hind_stifle", LEG, (120, 155)),
    ):
        angles = []
        for end in np.degrees(model.joint(joint).range):
            at(joint, end)
            angles.append(_inner_angle(data, chain))
        assert min(angles) <= needed[0] and max(angles) >= needed[1], joint
    neck, head, jaw = (np.degrees(model.joint(name).range) for name in ("neck_pitch", "occipital_pitch", "jaw_gape"))
    assert neck[0] <= -10 and neck[1] >= 35
    assert 30 + head[0] <= -5 and 30 + head[1] >= 60  # tooth row, beak-down
    assert jaw[1] >= 20
