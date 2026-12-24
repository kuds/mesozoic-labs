"""The anatomical Velociraptor keeps the evidence-based proportions of an adult the size of IGM 100/986, at life size.

The numbers below are in meters, kilograms and degrees. They repeat the evidence that will be kept with the sculpted
animal (velociraptor_mongoliensis/sculpt/adult.json in mesozoic-labs/mesozoic-skins), so that the check runs without it.
"Measured" means read from a source, "estimated" means scaled or computed from one, and "chosen" means that no source
settles it.

- Leg joints. Joint centers lie inside the bones, so the distance between two joints is not the length of the bone
  between them. Hip to knee 0.168 is measured with circles fitted to the joint surfaces on the photographs of IGM
  100/986 (Norell and Makovicky 1999, American Museum Novitates 3282; a second fit gave 0.165). Knee to ankle 0.228 and
  ankle to the base of toe III 0.103 are estimated from such circles and from metatarsal III. The thigh is shorter than
  its femur. The knee and the ankle each turn inside the lower end of the bone above them, so the shank is as long as
  its tibiotarsus and the metatarsus 4 mm longer than metatarsal III. The bones are measured: metatarsal III is 99.1 mm
  in the paper's tables. For the femur and the tibiotarsus the tables print 238 and 255 mm and the photographs show 189
  and 227.5 mm (each +/-4). The model follows the photographs because everything else agrees with them: the widths of
  the same bones in the same table, the 190 mm femur and 230 mm skull of the fighting specimen MPC-D 100/25 (Benson et
  al. 2014; Barsbold and Osmolska 1999), and the 163 mm from hip to knee in the digitized mount of Allen et al. 2013
  (data of Macaulay et al. 2023). Only a new measurement of the bones can settle it.
- Leg angles: chosen between two published postures at mid-stance (Bishop et al. 2018, PeerJ 6:e5777). A model of a
  troodontid has its femur 55 degrees below horizontal and its knee at 125 degrees, a chicken 35 and 92. The art sources
  accept 45 to 60 degrees for the femur, 105 to 130 for the knee and 130 to 152 for the ankle. The angles put the hips
  0.441 up (0.41 to 0.47). Rules from ground birds give these legs 0.41 to 0.44 (Bishop et al. 2018, PLoS ONE
  13:e0192172; Dececchi et al. 2020, PLoS ONE 15:e0223698).
- Hips 0.058 apart (0.052 to 0.070): estimated from the 57.9 mm of the digitized mount.
- Toes: bones measured (Norell and Makovicky 1999, Table 3) except the third bone of toe III and the claws, which are
  estimated. The second bone of the raised toe is folded back over the first by 136 degrees, chosen between the 150
  degrees of the articulated foot of IGM 100/985 (Norell and Makovicky 1997, Fig. 6B) and the 102 degrees that Bishop
  2019 allows for Deinonychus. The 12 degrees between toes III and IV are chosen: that foot has 0 to 5, tracks have 5 to
  27.
- Trunk, neck, shoulder and arm: estimated from the bones of IGM 100/986 and 100/982 and of the close relatives
  Linheraptor (Xu et al. 2010) and Shri devi (Turner et al. 2021). Neck 0.25 along its curve (0.21 to 0.29), shoulder
  +/-0.015 forward, +/-0.010 up and +/-0.008 out. The hand of 0.177 is estimated from the finger bones of both
  specimens. The arm is folded like a wing, which is chosen. The elbow of 46 degrees is the mean of articulated
  theropods (Senter and Robins 2015). Their mean wrist is at 99 degrees (90 to 108). This one is folded further, to 80,
  near the 77.5 of one Microraptor (Grosmougin et al. 2025), so that the quills clear the ground.
- Skull: 230 mm long at most in MPC-D 100/25, measured, and carried 7 degrees nose-down (0 to 15, chosen).
- Tail 0.766 long (0.68 to 0.84): vertebrae 1 to 25 measured (Norell and Makovicky 1999, Table 5), the rest estimated.
- Mass 15 kg: chosen, the mass of the earlier bodies, so that forces and rewards in body weights keep their meaning.
  Published estimates for this specimen are 15 from a volume model (Persons and Currie 2014, as listed by Dececchi et
  al. 2020) and 16.9 from the girth of its femur (Dececchi and Larsson 2011). Macaulay et al. 2023 give 14.4 for a
  digitized mount, 15.8 at this size, and another femur of 187 mm gives 13.5 to 19.6 (Dececchi et al. 2020). The flesh
  outline of the art sources gives 13.9 (12.3 to 15.7) without feathers. The split over the parts is that outline's.
  Macaulay et al. 2023 have less in the trunk and more in the head, the tail and the arms.
- Center of mass: 0.121 ahead of the hips and 0.015 below them in that outline (estimated). Macaulay et al. 2023 place
  it 0.086 to 0.109 ahead and 0.065 to 0.078 below in four versions, scaled to 15 kg, with straight upright legs, a
  level neck and hanging arms. In that posture this animal has 0.096 and 0.046. In its own it is kept at 0.100, where
  the scripted walk is safest (the comment at the pelvis in the MJCF).
- Skin: no close relative preserves the outline of its flesh. That of the trunk, tail and neck is estimated from the
  bones with muscle and skin on them, and the front of the chest is chosen. That of the head is estimated from the skull
  of MPC-D 100/25 (Turner et al. 2012, Bulletin of the American Museum of Natural History 371, Fig. 28) with 1.5 to 4 mm
  of skin. The depth of the coat of body feathers, 1 to 18 mm, is chosen. The wing quills are estimated from
  Zhenyuanlong (Lu and Brusatte 2015, Scientific Reports 5:11775) and Microraptor (Grosmougin et al. 2025,
  doi:10.1186/s12862-025-02397-5), and the 25 pairs of tail feathers from Kiat and O'Connor 2024 (PNAS 121:e2306639121).
  No tail feathers of a large close relative are known.
"""

import mujoco
import numpy as np
import pytest

from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

MASS_KG = 15.0
#: Joint to joint along the leg, and each bone's angle from vertical in side view: knee ahead of the hip, ankle behind
#: the knee, toes ahead of the ankle.
LEG = ("l_thigh", "l_tibia", "l_metatarsus", "l_toe_d3")
LEG_SPANS = (0.168, 0.228, 0.103)
LEG_ANGLES = (43.0, -25.0, 19.0)
#: How far left of the midline the hip, knee, ankle and base of toe III stand. The evidence's standing pose has 0.029,
#: 0.055, 0.045 and 0.040. In its walk the feet are about 0.030 apart, because trackways show them almost on one line.
#: Here the bases of the middle toes are 0.120 apart, chosen for the scripted walk, and the knees are turned out
#: further. With the feet 0.080 or 0.100 apart that walk fell on all 16 of its seeds. The zero action stood on all 40
#: noisy starts at 0.100 and on 37 at 0.080.
LEG_OUT = (0.0290, 0.0634, 0.0606, 0.0600)
#: The bases of toes II and IV from that of toe III: forward, outward, up.
TOE_II, TOE_IV = (-0.0046, -0.0115, 0.0135), (-0.0024, 0.0170, 0.0071)
#: The other joints: forward of the point midway between the hips, left of the midline, above the hips.
JOINTS = {
    "l_arm": (0.2900, 0.0560, -0.0400),
    "l_forearm": (0.1713, 0.0980, -0.0567),
    "l_hand": (0.2485, 0.0980, -0.1170),
    "neck": (0.3030, 0.0, 0.0550),
    "skull": (0.4695, 0.0, 0.2326),
    "tail_1": (-0.0633, 0.0, 0.0200),
    "tail_2": (-0.1684, 0.0, 0.0182),
    "tail_3": (-0.2694, 0.0, 0.0153),
    "tail_4": (-0.4813, 0.0, 0.0087),
    "tail_5": (-0.7007, 0.0, 0.0018),
}
TIPS = {"head_tip": (0.6850, 0.0, 0.1961), "tail_tip": (-0.8287, 0.0, -0.0022)}
#: The outline's 13.9 kg scaled to 15.0. The trunk is without the thighs, which lie three quarters inside it.
PARTS_KG = {"trunk": 9.25, "neck": 0.86, "head": 0.61, "tail": 0.83, "leg": 1.59, "arm": 0.135}
#: The outline of the bare body: forward of the hips, its lower and upper edge above them, and half its width. The
#: thighs and the arms are wider than the trunk between them, so only its height is compared there.
OUTLINE = (
    (-0.6000, -0.0076, 0.0174, 0.0105),
    (-0.4000, -0.0085, 0.0305, 0.0188),
    (-0.2500, -0.0155, 0.0430, 0.0338),
    (-0.1500, -0.1240, 0.0500, 0.0400),
    (0.0000, -0.1310, 0.0585, None),
    (0.1000, -0.1325, 0.0705, None),
    (0.2000, -0.1195, 0.0855, None),
    (0.3250, -0.0690, 0.1260, 0.0640),
    (0.4095, 0.1160, 0.2400, 0.0313),
    (0.5000, 0.1867, 0.2802, 0.0408),
    (0.6150, 0.1729, 0.2386, 0.0142),
    (0.6500, 0.1749, 0.2281, 0.0114),
)
#: The depth that the evidence chose for the coat of feathers: forward of the hips, over the back and under the belly.
COAT = (
    (-0.4000, 0.004, 0.003),
    (-0.1200, 0.011, 0.012),
    (0.0000, 0.018, 0.008),
    (0.1100, 0.017, 0.008),
    (0.2000, 0.014, 0.008),
)


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(VelociraptorMongoliensisAnatomicalEnv.MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """The home pose: the skeleton is built in it."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def _leg():
    """The left leg's joints from the lengths, the side-view angles and the sideways line."""
    points = [np.array([0.0, LEG_OUT[0], 0.0])]
    for span, angle, out in zip(LEG_SPANS, np.radians(LEG_ANGLES), LEG_OUT[1:], strict=True):
        along = np.sqrt(span**2 - (out - points[-1][1]) ** 2)
        points.append(np.array([points[-1][0] + along * np.sin(angle), out, points[-1][2] - along * np.cos(angle)]))
    return points


def _side_angle(vector):
    """Degrees from straight down, positive when the lower end is ahead."""
    return np.degrees(np.arctan2(vector[0], -vector[2]))


def _tip(model, data, name):
    """The end of a capsule that is farther from its body's joint."""
    geom = data.geom(name)
    radius, half = model.geom(geom.id).size[:2]
    along = geom.xmat.reshape(3, 3)[:, 2] * (half + radius)
    joint = data.xpos[model.geom(geom.id).bodyid[0]]
    return max((geom.xpos + along, geom.xpos - along), key=lambda end: np.linalg.norm(end - joint))


def test_every_joint_is_where_the_adults_is(model, standing):
    # The places below are the origins of the bodies, so every joint has to turn about the origin of its body.
    np.testing.assert_allclose(standing.xanchor, standing.xpos[model.jnt_bodyid], atol=1e-4)
    hips = standing.body("pelvis").xpos
    joints = dict(zip(LEG, _leg(), strict=True), **{name: np.array(xyz) for name, xyz in JOINTS.items()})
    joints["l_toe_d2"], joints["l_toe_d4"] = joints["l_toe_d3"] + TOE_II, joints["l_toe_d3"] + TOE_IV
    for name, expected in joints.items():
        np.testing.assert_allclose(standing.body(name).xpos - hips, expected, atol=1e-4, err_msg=name)
        if name.startswith("l_"):
            mirrored = standing.body("r" + name[1:]).xpos - hips
            np.testing.assert_allclose(mirrored, expected * [1, -1, 1], atol=1e-4, err_msg=name)
    for name, expected in TIPS.items():
        np.testing.assert_allclose(standing.site(name).xpos - hips, expected, atol=1e-4, err_msg=name)


def test_the_legs_have_the_adults_length_for_the_body(standing):
    """The hips stand at 0.29 of the snout-to-tail length. Through physics r6 they stood at 0.32."""
    length = standing.site("head_tip").xpos[0] - standing.site("tail_tip").xpos[0]
    hip = standing.body("l_thigh").xpos[2]
    assert length == pytest.approx(1.514, abs=1e-3)
    assert 0.41 < hip < 0.47
    assert hip / length == pytest.approx(0.441 / 1.514, rel=5e-3)
    joints = [standing.body(name).xpos for name in LEG]
    spans = [np.linalg.norm(b - a) for a, b in zip(joints, joints[1:], strict=False)]
    np.testing.assert_allclose(spans, LEG_SPANS, atol=1e-4)
    assert 2 * joints[0][1] == pytest.approx(0.058, abs=1e-4)
    assert 2 * joints[-1][1] == pytest.approx(0.120, abs=1e-4)


def test_the_standing_leg_is_bent_inside_the_ranges_of_the_evidence(standing):
    joints = [standing.body(name).xpos for name in LEG]
    femur, shank, foot = (_side_angle(b - a) for a, b in zip(joints, joints[1:], strict=False))
    np.testing.assert_allclose([femur, shank, foot], LEG_ANGLES, atol=0.05)
    assert 45 < 90 - femur < 60
    assert 105 < 180 - (femur - shank) < 130
    assert 130 < 180 - (foot - shank) < 152


@pytest.mark.parametrize("side", ("l", "r"))
def test_the_toes_have_the_adults_length_and_spread(model, standing, side):
    """Digits III and IV lie level. Their pads are 1.6 mm thicker than the evidence's, and the joints as much higher."""
    assert standing.body(f"{side}_toe_d3").xpos[2] == pytest.approx(0.0159 + 0.0016, abs=1e-4)
    outward = 1 if side == "l" else -1
    for digit, length, angle in (("toe_d3", 0.1333, 0.0), ("toe_d4", 0.1236, 12.0)):
        ahead, out, _ = _tip(model, standing, f"{side}_{digit}_ungual") - standing.body(f"{side}_{digit}").xpos
        assert np.hypot(ahead, out) == pytest.approx(length, abs=2e-4)
        assert np.degrees(np.arctan2(outward * out, ahead)) == pytest.approx(angle, abs=0.01)
    # The second toe: bones of 27.2 and 26.5 mm, the second folded back at 120 degrees, the claw arching forward again.
    base, last = standing.body(f"{side}_toe_d2").xpos, standing.body(f"{side}_toe_claw").xpos
    middle = base + [0.0260, -outward * 0.0023, -0.0075]
    np.testing.assert_allclose(last - middle, [-0.0132, outward * 0.0011, 0.0229], atol=1e-4)
    claw = _tip(model, standing, f"{side}_toe_d2_ungual")
    np.testing.assert_allclose(claw - last, [0.0641, -outward * 0.0056, -0.0090], atol=1e-4)


def test_the_arm_is_folded_like_a_wing(model, standing):
    """Welded in one pose for standing and walking, so the fingertips are held outside the swinging shanks: 0.110 from
    the midline, where the evidence's standing pose has 0.059 and asks for 0.085 or more in a walk."""
    points = [standing.body(name).xpos for name in ("l_arm", "l_forearm", "l_hand")]
    points.append(_tip(model, standing, "l_hand_geom"))
    assert points[-1][1] == pytest.approx(0.110, abs=1e-4)
    upper_arm, forearm, hand = (_side_angle(b - a) for a, b in zip(points, points[1:], strict=False))
    assert -90 - upper_arm == pytest.approx(-8, abs=0.1)  # back along the chest, 8 degrees below horizontal
    assert 180 - (forearm - upper_arm) == pytest.approx(46, abs=0.1)
    assert 180 - (forearm - hand) == pytest.approx(80, abs=0.1)


def test_the_weight_and_balance_are_as_chosen(model, standing):
    def weight(name):
        return model.body(name).subtreemass[0]

    pelvis = model.body("pelvis").id
    assert weight("pelvis") == pytest.approx(MASS_KG, rel=1e-9)
    parts = {
        "trunk": model.body("pelvis").mass[0],
        "neck": model.body("neck").mass[0],
        "head": weight("skull"),
        "tail": weight("tail_1"),
        "leg": weight("l_thigh"),
        "arm": weight("l_arm"),
    }
    assert parts == pytest.approx(PARTS_KG, abs=1e-6)
    assert [weight(name) for name in ("r_thigh", "r_arm")] == pytest.approx([parts["leg"], parts["arm"]])
    ahead, _, up = standing.subtree_com[pelvis] - standing.body("pelvis").xpos
    assert 0.10 - 1e-4 < ahead < 0.12
    assert -0.03 < up < -0.01


def test_the_shapes_that_carry_the_weight_have_the_density_of_flesh(model):
    """The skin is drawn apart from these capsules and ellipsoids, so no other test holds their widths."""
    for body in range(1, model.nbody):
        volume = 0.0
        for geom in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
            a, b, c = model.geom_size[geom]
            capsule = model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE
            volume += np.pi * a**2 * (2 * b + 4 / 3 * a) if capsule else 4 / 3 * np.pi * a * b * c
        if model.body_mass[body] > 0.04:
            assert 800 < model.body_mass[body] / volume < 1100, model.body(body).name


def _surface(model, name):
    """The corners of a skin's triangles in the pose that it is bound in."""
    skin = model.skin(name).id
    first, count = model.skin_vertadr[skin], model.skin_vertnum[skin]
    vertices = model.skin_vert[first : first + count]
    first, count = model.skin_faceadr[skin], model.skin_facenum[skin]
    return vertices[model.skin_face[first : first + count]]


def _slice(triangles, ahead):
    """The points where the edges of the triangles cross an upright slice."""
    start, end = triangles.reshape(-1, 3), np.roll(triangles, -1, axis=1).reshape(-1, 3)
    crossed = (start[:, 0] < ahead) != (end[:, 0] < ahead)
    start, end = start[crossed], end[crossed]
    share = (ahead - start[:, 0]) / (end[:, 0] - start[:, 0])
    return start + share[:, None] * (end - start)


def test_the_skin_is_the_adults_size_and_follows_the_skeleton(model, standing):
    """Each skin is bound in the home pose, so a changed skeleton needs a new skin. Through physics r6 the visible
    animal was 1.793 long, 0.265 wide and 0.793 high."""
    length, width, height = np.ptp(model.skin_vert, axis=0)
    assert length == pytest.approx(1.696, abs=0.005)  # from the snout to the last tail feathers
    assert width == pytest.approx(0.238, abs=0.005)  # across the folded wings
    assert height == pytest.approx(0.727, abs=0.005)  # the feathers of the crown over the soles
    assert model.skin_vert[:, 2].min() == pytest.approx(0.0, abs=0.002)
    bare = np.ptp(_surface(model, "hide_mantle")[..., 0])
    assert bare == pytest.approx(1.514, abs=0.005)  # from the snout to the end of the tail, as in the evidence
    np.testing.assert_allclose(model.skin_bonebindpos, standing.xpos[model.skin_bonebodyid], atol=1e-6)
    np.testing.assert_allclose(model.skin_bonebindquat, standing.xquat[model.skin_bonebodyid], atol=1e-6)


def test_the_visible_body_has_the_adults_outline(model, standing):
    """Compared without the feathers."""
    hide = _surface(model, "hide_mantle") - standing.body("pelvis").xpos
    for ahead, low, high, half in OUTLINE:
        points = _slice(hide, ahead)
        middle = points[np.abs(points[:, 1]) < 0.007, 2]
        message = f"{ahead} ahead of the hips"
        np.testing.assert_allclose([middle.min(), middle.max()], [low, high], atol=0.002, err_msg=message)
        if half is not None:
            np.testing.assert_allclose(np.abs(points[:, 1]).max(), half, atol=0.002, err_msg=message)


def test_the_coat_of_feathers_is_as_deep_as_chosen(model, standing):
    """From the skin to the highest and the lowest feather near the midline. Single tips rise a little over the coat."""
    hips = standing.body("pelvis").xpos
    hide, coat = (_surface(model, name) - hips for name in ("hide_mantle", "contour_feathers_plume"))
    for ahead, above, below in COAT:
        skin, feathers = (_slice(part, ahead) for part in (hide, coat))
        skin, feathers = (points[np.abs(points[:, 1]) < 0.01, 2] for points in (skin, feathers))
        message = f"{ahead} ahead of the hips"
        assert above < feathers.max() - skin.max() < above + 0.003, message
        assert below < skin.min() - feathers.min() < below + 0.003, message


def test_the_folded_wings_clear_the_ground_and_the_legs(model):
    """The lowest quill ends 0.133 above the ground, as in the evidence. The wings lie outside the feathered legs."""
    quills = np.concatenate([_surface(model, name).reshape(-1, 3) for name in ("primaries_vane", "secondaries_vane")])
    legs = _surface(model, "leg_feathers_plume").reshape(-1, 3)
    assert quills[:, 2].min() == pytest.approx(0.133, abs=0.002)
    assert np.abs(quills[:, 1]).min() > np.abs(legs[:, 1]).max()
