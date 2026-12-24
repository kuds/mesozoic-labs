"""The anatomical Triceratops keeps the proportions of an adult the size of USNM 4842.

USNM 4842 is the Smithsonian mount, scanned in three dimensions as USNM PAL 500000. It is a composite of about ten
animals, and its skull is shown 15 % too large. The head below is the scanned one divided by 1.15.

Joint centers, standing angles, ground outlines, sizes and horn tips are those of the art sources
(mesozoic-labs/mesozoic-skins, triceratops_horridus/sculpt/adult.json), in meters and degrees. They are repeated here so
that the check runs without them. The total mass, the volumes, the densities and the center of mass are the model's own
choices. The tests hold the total mass and the center of mass to the ranges of the art sources. Where the numbers come
from:

- Joint centers: estimated from the scanned bones, which keep their measured lengths. The gaps between them are
  chosen. The thigh bone is 1.162 m long on the scan and 1.15 m in Hatcher, Marsh and Lull 1907 (USGS Monograph 49,
  p. 192). Most joint centers are closer together than whole bones are long. The shin is the exception: knee and ankle
  are 0.788 m apart, and the shin bone with the ankle bones is 0.762 m long.
- Standing angles: chosen. Knee, ankle and thigh are close to those of the computer model of T. prorsus SMA 0401
  (Maganuco et al. 2026, doi 10.3897/sjp.145.209325). The elbow is bent to 112 degrees. That of Chasmosaurus, laid on a
  trackway, is bent to 92 degrees in the standing position and to 87 to 114 over a step (Thompson and Holmes 2007,
  Palaeontologia Electronica 10(1):5A).
- Head tilt: chosen, from the position of the skull joint in the 1905 mount (Hatcher et al. 1907).
- Body mass: 5,936 kg is kept from physics r1. The volume of the outline gives 5.6 to 6.0 t at 950 to 1,000 kg/m3, and
  published models of this skeleton have 5.3 to 10.0 t (Dempsey et al. 2025, doi 10.1111/brv.70026).
- Ground outlines: estimated for the hind foot, chosen for the hand, both drawn around the scanned toes and fingers.
- Joint ranges: chosen. The elbow and the upper arm follow Thompson and Holmes 2007.
- Visible outline: estimated from the scanned bones and a layer of flesh over them; the width of the rib cage is
  chosen. The range for the top of the frill covers head tilts of 10 to 45 degrees. The sizes of skull and frill are
  those of the bones; the horn of the beak and the skin of the frill add a few centimeters.
- Bony points under the skin: estimated from the scanned bones in the standing pose.
- Horns of the brow: chosen. The thickness is that of the skull USNM 2100, the direction the middle of six skulls, and
  the sheath is 1.3 times as long as its bony core. The nose horn is estimated, the cheek horns are chosen.
- Hooves: the bones under them are measured, the horn around them is chosen.
"""

import mujoco
import numpy as np
import pytest

from environments.shared.surface_bounds import mesh_points, skin_bounds, transverse_section
from environments.triceratops_horridus.anatomical import MODEL_PATH
from examples.triceratops_horridus.build_surface import Frill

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
#: Kept from physics r1.
MASS_KG = 5936.0
#: Our volumes of the reconstructed outline in cubic meters. The trunk has both hind legs, the arms are for both sides.
VOLUMES = {
    "trunk": 4.605,
    "neck": 0.42,
    "tail": 0.26,
    "head": 0.26,
    "frill": 0.093,
    "upper_arms": 0.12,
    "forearms": 0.18,
}
#: Our densities in kilograms per cubic meter, of flesh with its bones and of the bony frill and the horns.
FLESH, HORN = 1050, 2000
#: Ground outline of the left foot: from back to front, from the midline outward, and the turn outward.
SOLES = {
    "left_hind": ((-0.115, 0.433), (0.185, 0.673), 15.0),
    "left_fore": ((1.535, 1.919), (0.287, 0.749), 24.0),
}
#: Visible sizes in meters.
SIZES = {
    "beak to tail tip": 6.79,
    "top of the back": 2.63,
    "width of the rib cage": 1.43,
    "beak to the side corner of the frill": 1.89,
    "width of the frill": 1.36,
    "top of the frill": 2.24,
    "between the tips of the brow horns": 0.756,
    "brow horns beyond the beak": 0.35,
}
#: The ranges that the evidence allows in the judgment of the art sources.
RANGES = {
    "beak to tail tip": (6.6, 7.4),
    "beak to the side corner of the frill": (1.65, 1.98),
    "width of the frill": (1.31, 1.50),
    "top of the frill": (2.12, 2.27),
    "between the tips of the brow horns": (0.50, 0.85),
}
#: Where the horns of the head and the left hooves end. The height of a hoof's tip is left open.
HORN_ENDS = {
    "left_brow_horn": (4.125, 0.379, 1.820),
    "left_cheek_horn": (2.913, 0.379, 1.115),
    "nasal_horn": (3.792, 0.0, 1.350),
    "left_hind_ungual_1": (0.230, 0.242),
    "left_hind_ungual_2": (0.400, 0.313),
    "left_hind_ungual_3": (0.432, 0.482),
    "left_hind_ungual_4": (0.291, 0.648),
    "left_fore_ungual_1": (1.736, 0.313),
    "left_fore_ungual_2": (1.917, 0.481),
    "left_fore_ungual_3": (1.911, 0.652),
}

#: Points of the left side where bone lies close under the hide, and points of the skull close under the face.
BONY_POINTS = {
    "front end of the hip bone": (0.66, 0.46, 2.40),
    "highest point of the hip bone": (0.29, 0.41, 2.46),
    "widest point of the hip bone": (-0.22, 0.59, 2.33),
    "rear end of the hip bone": (-0.87, 0.31, 2.02),
    "top of the shoulder blade": (1.56, 0.40, 2.15),
    "point of the elbow": (1.17, 0.60, 0.81),
    "front of the knee": (0.31, 0.47, 1.18),
    "outer knob of the knee": (0.19, 0.73, 1.12),
    "crest of the shin": (0.25, 0.49, 0.95),
}
SKULL_POINTS = {
    "roof between the brow horns": (3.213, 0.086, 1.709),
    "front rim of the eye socket": (3.285, 0.207, 1.458),
    "foot of the nose horn": (3.563, 0.077, 1.248),
    "lower end of the cheekbone": (2.900, 0.353, 1.094),
}


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """Every joint at zero: the standing pose chosen for the adult, and the model's home pose."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    np.testing.assert_array_equal(data.qpos[7:], 0.0)
    return data


@pytest.fixture(scope="module")
def visible(model, standing):
    """The points of every visible surface in the adult's own axes. An ellipsoid counts with the corners of its bounds."""
    surfaces = {}
    for i in range(model.nskin):
        first, count = model.skin_vertadr[i], model.skin_vertnum[i]
        surfaces[model.skin(i).name] = _adult(model.skin_vert[first : first + count])
    for i in np.flatnonzero(model.geom_group == 2):
        points = mesh_points if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH else skin_bounds
        surfaces[model.geom(i).name] = _adult(points(model, standing, i))
    return surfaces


def _adult(point):
    """A world position in the adult's own axes, with x measured from the hip joints."""
    return np.asarray(point) + [TRUNK[0], 0.0, 0.0]


def _hide(model, data):
    """The points of all skins with the skeleton as it stands now, and the corners of their triangles."""
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin)
    everything = (mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC)
    mujoco.mjv_updateScene(model, data, *everything, scene)
    points = np.array(scene.skinvert, float).reshape(-1, 3)
    faces = [
        model.skin_vertadr[i] + model.skin_face[model.skin_faceadr[i] : model.skin_faceadr[i] + model.skin_facenum[i]]
        for i in range(model.nskin)
    ]
    return points, points[np.concatenate(faces)]


def _triangles(model, data, name):
    """The corners of the triangles of a rigid mesh."""
    mesh = model.geom_dataid[model.geom(name).id]
    first = model.mesh_faceadr[mesh]
    faces = model.mesh_face[first : first + model.mesh_facenum[mesh]]
    return mesh_points(model, data, model.geom(name).id)[faces]


def _inside(points, corners):
    """The points inside a closed surface. The solid angles of its triangles add up to a full sphere around them."""
    turns = []
    for point in points:
        a, b, c = np.moveaxis(corners - point, 1, 0)
        x, y, z = (np.linalg.norm(side, axis=1) for side in (a, b, c))
        volume = np.sum(a * np.cross(b, c), axis=1)
        solid = 2 * np.arctan2(volume, x * y * z + (a * b).sum(1) * z + (b * c).sum(1) * x + (c * a).sum(1) * y)
        turns.append(solid.sum() / (4 * np.pi))
    return np.array(turns) > 0.5


def _span(data, a, b):
    return float(np.linalg.norm(data.body(a).xpos - data.body(b).xpos))


def _inner_angle(data, chain):
    a, b, c = (data.body(name).xpos for name in chain)
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def test_every_joint_is_where_the_adults_is(model, standing):
    # The places below are the origins of the bodies, so every joint has to turn about the origin of its body.
    np.testing.assert_allclose(standing.xanchor, standing.xpos[model.jnt_bodyid], atol=1e-4)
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


def test_most_joint_centers_are_closer_together_than_the_bones_are_long(standing):
    """In physics r1 shoulder and elbow were 0.740 m apart, more than the 0.708 m humerus of its reference skeleton."""
    for (a, b), (between_joints, whole_bone) in SPANS.items():
        assert _span(standing, a, b) == pytest.approx(between_joints, abs=1e-3)
        assert _span(standing, a, b) < whole_bone
    assert _span(standing, "left_hind_lower", "left_hind_pes") == pytest.approx(0.788, abs=1e-3)
    assert _span(standing, "left_hind_upper", "left_fore_upper") == pytest.approx(1.994, abs=1e-3)


def test_the_hips_stand_high_and_the_shoulders_low_on_bent_arms(standing):
    """The ranges are those of the art sources, in their own judgment. Physics r1 had its shoulders at 1.610 m."""
    assert 2.00 <= standing.body("left_hind_upper").xpos[2] <= 2.18
    assert 0.99 <= standing.body("left_fore_upper").xpos[2] <= 1.35
    assert _inner_angle(standing, ARM) == pytest.approx(112, abs=1)  # 95 to 125
    assert _inner_angle(standing, LEG) == pytest.approx(146, abs=1)  # 140 to 155
    hip, knee, ankle = (standing.body(name).xpos for name in LEG)
    assert np.degrees(np.arctan2(knee[0] - hip[0], hip[2] - knee[2])) == pytest.approx(11, abs=1)
    assert np.degrees(np.arctan2(knee[0] - ankle[0], knee[2] - ankle[2])) == pytest.approx(17, abs=1)


def test_the_head_hangs_from_a_level_neck(standing):
    """The skull's own x axis follows the upper tooth row, 30 degrees beak-down. The art sources allow 10 to 45."""
    forward = standing.body("skull").xmat.reshape(3, 3)[:, 0]
    assert np.degrees(np.arctan2(-forward[2], forward[0])) == pytest.approx(30, abs=1e-6)
    neck = standing.body("skull").xpos - standing.body("cervicals").xpos
    assert abs(np.degrees(np.arctan2(neck[2], neck[0]))) < 10


def test_the_weight_and_balance_stay_and_lie_in_the_adults_range(model, standing):
    """The model's own mass and center of mass stay as they are, inside the ranges of the art sources.

    Over the foot positions chosen for this pose the hands carry about 42 % of the weight with the center of mass of the
    reconstructed outline, and 48 and 58 % with the two of Dempsey et al. 2025.
    """
    mass = model.body_mass.sum()
    assert mass == pytest.approx(MASS_KG, abs=1e-6) and 5300 <= mass <= 8300
    com = _adult(standing.subtree_com[model.body("trunk").id])
    np.testing.assert_allclose(com, [0.83, 0.0, 1.53], atol=5e-3)
    below_the_hips = JOINTS["left_hind_upper"][2] - com[2]
    assert 0.75 <= com[0] <= 1.05 and 0.40 <= below_the_hips <= 0.65
    hand, foot = (_adult(standing.site(f"left_{limb}_sole").xpos)[0] for limb in ("fore", "hind"))
    assert 0.42 <= (com[0] - foot) / (hand - foot) <= 0.58


def test_the_mass_follows_the_volumes_of_the_outline(model):
    """Volumes and densities are the model's own, so this holds the masses of the parts to each other."""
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


def test_the_joints_reach_the_angles_chosen_for_the_adult(model):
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


def test_the_visible_animal_has_the_adults_size(visible):
    """In visual r1 the skull was 2.39 m long, the frill 1.56 m wide and its top 2.96 m above the ground."""
    hide, frill, beak = (visible[name] for name in ("axial_hide", "parietosquamosal_frill", "rostral_beak"))
    front = beak[:, 0].max()
    tips = np.array([visible[name][visible[name][:, 0].argmax()] for name in ("left_brow_horn", "right_brow_horn")])
    # The rib cage shows between the thighs and the upper arms, in the middle third between hips and shoulders.
    third = JOINTS["left_fore_upper"][0] / 3
    ribs = hide[(third <= hide[:, 0]) & (hide[:, 0] <= 2 * third)]
    measured = {
        "beak to tail tip": front - hide[:, 0].min(),
        "top of the back": hide[:, 2].max(),
        "width of the rib cage": np.ptp(ribs[:, 1]),
        "beak to the side corner of the frill": np.linalg.norm(frill[:, None] - beak, axis=2).max(),
        "width of the frill": np.ptp(frill[:, 1]),
        "top of the frill": frill[:, 2].max(),
        "between the tips of the brow horns": np.ptp(tips[:, 1]),
        "brow horns beyond the beak": tips[0, 0] - front,
    }
    for part, size in SIZES.items():
        assert measured[part] == pytest.approx(size, abs=0.06), part
    for part, (low, high) in RANGES.items():
        assert low <= measured[part] <= high, part


@pytest.mark.parametrize("name", HORN_ENDS)
def test_the_horns_and_the_hooves_end_where_the_adults_do(visible, name):
    end = np.array(HORN_ENDS[name])
    assert np.linalg.norm(visible[name][:, : len(end)] - end, axis=1).min() < 5e-3


def test_the_skin_covers_the_bones_that_lie_close_to_it(model, standing):
    """Drawn from the outline alone, the hide left the hip bone 5 cm outside, and the face the rim of the eye socket 2."""
    hide = _adult(_hide(model, standing)[1])
    for name, covered in zip(BONY_POINTS, _inside(np.array(list(BONY_POINTS.values())), hide), strict=True):
        assert covered, name
    for name, point in SKULL_POINTS.items():
        face = ("face", "left_brow_horn", "nasal_horn", "left_cheek_horn")
        assert any(_inside([point], _adult(_triangles(model, standing, part)))[0] for part in face), name


@pytest.mark.parametrize("hoof", [name for name in HORN_ENDS if "ungual" in name])
def test_every_hoof_stands_out_of_the_foot(model, standing, hoof):
    """In the first skin of physics r2 the hoof of the innermost toe was buried in the pad."""
    points = mesh_points(model, standing, model.geom(hoof).id)
    assert np.mean(~_inside(points, _hide(model, standing)[1])) > 0.3


def test_the_neck_ends_inside_the_frill(model, standing):
    """The skin meets the frill 2.00 m above the ground, leaves its rim free and does not come through its front."""
    points, corners = _hide(model, standing)
    assert transverse_section(corners, 2.64 - TRUNK[0])[:, :, 2].max() == pytest.approx(2.00, abs=0.02)
    rim = mesh_points(model, standing, model.geom("parietosquamosal_frill").id)
    top = rim[rim[:, 2].argmax()]
    # The art sources leave 0.20 to 0.25 m free. The nearest corner of the hide's triangles is a little farther away.
    assert 0.20 <= np.linalg.norm(points - top, axis=1).min() <= 0.27
    skull = standing.body("skull")
    for surface in (points, mesh_points(model, standing, model.geom("face").id)):
        ahead = (surface - skull.xpos) @ skull.xmat.reshape(3, 3) * 1000
        near = (ahead[:, 0] < 30) & (np.abs(ahead[:, 1]) < 380) & (ahead[:, 2] > -300)
        assert Frill().above(ahead[near]).max() < 5


def test_a_raised_head_keeps_its_frill_out_of_the_neck(model):
    """In the first skin of physics r2 the frill sank 0.22 m into the neck when the head was thrown back."""
    data = mujoco.MjData(model)
    covered = []
    for raised in (0, model.joint("occipital_pitch").range[0]):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        data.joint("occipital_pitch").qpos[0] = raised
        mujoco.mj_forward(model, data)
        frill = mesh_points(model, data, model.geom("parietosquamosal_frill").id)[::3]
        covered.append(_inside(frill, _hide(model, data)[1]))
    level, raised = covered
    assert np.mean(raised & ~level) < 0.02


def test_the_ground_meets_the_animal_where_it_is_seen(model):
    """Hulls of the visible surfaces touch the ground. In physics r1 and at first in r2 simpler hidden shapes did.

    With those the front of the beak and the end of the tail could sink 0.2 m into the ground before an episode ended.
    The feet are left out, because they stand on their pads.
    """
    feet = [model.body(f"{side}_{foot}").id for side in ("left", "right") for foot in ("fore_manus", "hind_pes")]
    on_foot = np.zeros(model.nskinvert)
    for skin in range(model.nskin):
        for bone in range(model.skin_boneadr[skin], model.skin_boneadr[skin] + model.skin_bonenum[skin]):
            if model.skin_bonebodyid[bone] in feet:
                own = slice(model.skin_bonevertadr[bone], model.skin_bonevertadr[bone] + model.skin_bonevertnum[bone])
                on_foot[model.skin_vertadr[skin] + model.skin_bonevertid[own]] += model.skin_bonevertweight[own]
    meshes = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & ~np.isin(model.geom_bodyid, feet))
    seen = [geom for geom in meshes if model.geom_group[geom] == 2]
    touching = [geom for geom in meshes if model.geom_contype[geom]]
    assert len(touching) == 18

    rng = np.random.default_rng(5)
    up = rng.normal(size=(400, 3))
    up /= np.linalg.norm(up, axis=1)[:, None]
    hinges = np.flatnonzero(model.jnt_limited)
    data = mujoco.MjData(model)
    for pose in range(12):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        if pose:
            data.qpos[model.jnt_qposadr[hinges]] = rng.uniform(*model.jnt_range[hinges].T)
        mujoco.mj_forward(model, data)
        visible = np.vstack([_hide(model, data)[0][on_foot < 0.5], *(mesh_points(model, data, geom) for geom in seen)])
        solid = np.vstack([mesh_points(model, data, geom) for geom in touching])
        # How deep the visible animal is in a floor with this normal when the first of the shapes touches it.
        sunk = (up @ solid.T).min(axis=1) - (up @ visible.T).min(axis=1)
        assert sunk.max() < 0.03 and sunk.min() > -0.07


def test_the_visible_feet_stand_on_the_ground(visible):
    """The pads that carry the weight reach the floor. The hide and the hooves end a few millimeters above it."""
    for foot in ("left_hind", "right_hind", "left_fore", "right_fore"):
        lowest = min(points[:, 2].min() for name, points in visible.items() if name.startswith(foot))
        assert 0 <= lowest <= 0.01, foot
    assert min(points[:, 2].min() for points in visible.values()) >= 0


def test_the_visible_animal_is_symmetric(visible):
    for name, points in visible.items():
        other = {"left": "right", "right": "left"}.get(name.split("_")[0])
        twin = visible[other + name[name.index("_") :]] if other else points
        np.testing.assert_allclose(np.sort(points * [1, -1, 1], axis=0), np.sort(twin, axis=0), atol=1e-6, err_msg=name)


def test_the_skins_are_bound_to_the_skeleton_they_were_built_on(model, standing):
    """Each skin is bound at the pose the skeleton is built in, so a changed skeleton needs a new skin."""
    for bone in range(model.nskinbone):
        body = model.skin_bonebodyid[bone]
        np.testing.assert_allclose(model.skin_bonebindpos[bone], standing.xpos[body], atol=1e-6)
        np.testing.assert_allclose(model.skin_bonebindquat[bone], standing.xquat[body], atol=1e-6)
