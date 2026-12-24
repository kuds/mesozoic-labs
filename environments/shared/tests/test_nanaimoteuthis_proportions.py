"""The simulated and the drawn Nanaimoteuthis haggarti keep the proportions that living finned octopuses support.

Only lower jaws of this animal are fossil. Every body measure below comes from living finned octopuses and is
enlarged to a total length of 8.0 m, so each one is an estimate with a range. The length is a choice, because the jaws
allow 6.6 to 18.6 m. The build, that of Cirrothauma magna, is a second choice that the jaws do not settle.

Meters and degrees. x points to the mantle tip, which leads when the animal swims, y to its left and z up.

Sources:

- Total length, and total length over mantle length (4.2): Ikegami et al. 2026, doi:10.1126/science.aea6285.
- Distance to the mouth, arms and fins: Guerra et al. 1998 (C. magna) and Aldred et al. 1983 (C. murrayi), both read
  only as the Tree of Life web pages copy them, and Vecchione and Young 1997.
- Outline of the closed animal: a photograph of a living octopod believed to be C. magna (NOAA Ocean Exploration,
  EX2104, dive 7) and a film of living Cirroteuthis muelleri (NOAA, The Hidden Ocean 2016).
- No neck between mantle and head: Ziegler and Sagorny 2021, doi:10.1186/s12915-021-01000-9; Voss and Pearcy 1990.
- Arm places: O'Shea 1999. A web sector lies on each midline, so no arm does.
- Arms together with slightly flared tips in the glide: Roper and Brundage 1972, doi:10.5479/si.00810282.121; EX2104.
- Spacing of the folds of the closed web: EX2104. How deep they are is a choice. Depth of the web: Guerra et al. 1998.
- Suckers and cirri: Guerra et al. 1998; living Grimpoteuthis (NOAA Ocean Exploration, EX1703).
- Eye and funnel: Ziegler and Sagorny 2023, doi:10.1007/s00227-023-04276-3; EX2104. Growth of the eye: Schmitz et al.
  2013, doi:10.1186/1471-2148-13-45.

The complete list of measurements will be kept with the sculpted animal in the repository mesozoic-labs/mesozoic-skins,
as nanaimoteuthis_haggarti/sculpt/adult.json.
"""

import mujoco
import numpy as np
import pytest
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from examples.nanaimoteuthis_haggarti.physics import load_swimmer

#: Value, lowest and highest. All are estimates except the total length, which is chosen.
TOTAL_LENGTH = (8.0, 6.6, 18.6)
TIP_TO_MOUTH = (2.19, 1.9, 2.5)
MANTLE_WIDTH = (1.05, 0.78, 1.22)
MANTLE_HEIGHT = (0.92, 0.78, 1.05)
HEAD_WIDTH = (1.05, 0.91, 1.15)
HEAD_HEIGHT = (0.88, 0.80, 0.95)
ARM_LENGTH = {1: (5.81, 5.3, 6.6), 2: (5.52, 4.9, 6.4), 3: (5.48, 4.7, 6.4), 4: (5.75, 4.9, 6.6)}
ARM_ANGLE = {1: 22.5, 2: 67.5, 3: 112.5, 4: 157.5}  # from the top, 5 either way
FIN_LENGTH = (1.14, 0.95, 1.40)  # outside the body, along the blade
FIN_WIDTH = (0.73, 0.62, 0.95)  # across the blade
FIN_SWEEP = (12.0, 5.0, 20.0)  # tips toward the arms
FIN_SPAN = (3.3, 2.9, 3.7)  # from tip to tip
#: Cubic meters. The web, about 1.0 more, is drawn but not simulated.
MANTLE_AND_HEAD_VOLUME, ARMS_VOLUME, FINS_VOLUME = 1.28, 1.66, 0.15

#: Closed animal from the mantle tip to the mouth: x, half width, half height.
OUTLINE = np.array(
    [
        (1.95, 0, 0),
        (1.945, 0.041, 0.036),
        (1.93, 0.083, 0.073),
        (1.90, 0.131, 0.115),
        (1.85, 0.189, 0.166),
        (1.76, 0.276, 0.242),
        (1.65, 0.336, 0.295),
        (1.50, 0.391, 0.343),
        (1.35, 0.428, 0.375),
        (1.15, 0.465, 0.408),
        (0.95, 0.509, 0.446),
        (0.77, 0.525, 0.460),
        (0.55, 0.525, 0.448),
        (0.30, 0.525, 0.435),
        (0.045, 0.525, 0.438),
        (-0.24, 0.515, 0.448),
    ]
)
#: Two ellipsoids of the right volume cannot follow so blunt a body more closely. The arms keep to it as well.
HULL_TOLERANCE_M = 0.125
#: Centers of the left arm bases in the plane of the mouth.
ARM_ROOT = {1: (0.136, 0.267), 2: (0.328, 0.110), 3: (0.328, -0.110), 4: (0.136, -0.267)}
FIN_HINGE = (0.76, 0.43, 0.10)
#: Width and height of an arm at six shares of its length. A section fills 0.795 of width times height.
ARM_SHARE = (0, 0.2, 0.4, 0.6, 0.8, 1)
ARM_WIDTH = (0.290, 0.258, 0.222, 0.162, 0.122, 0.008)
ARM_HEIGHT = (0.319, 0.310, 0.266, 0.194, 0.146, 0.010)
ARM_FILL = 0.795

#: Mantle, head, arms, fins and web together, in cubic meters. Suckers, cirri and funnel are not in this estimate.
DRAWN_VOLUME = (4.1, 3.6, 4.6)
#: The shut web is a tube of round ridges, the eight arms among them. The depth of the valleys between them is chosen.
RIDGES, RIDGE_SPACING, VALLEY_DEPTH = (22, 20, 22), 0.14, (0.05, 0.08)
#: Mouth to the edge of the web, by the angle of the sector's middle from the top, and the range as a share of the arm.
WEB_DEPTH, WEB_SHARE = {0: 5.23, 45: 5.11, 90: 4.94, 135: 4.82, 180: 4.13}, (0.5, 0.92)
#: One row of suckers on each arm, and pairs of cirri between them. Sizes in millimeters at shares of the arm.
SUCKERS, CIRRUS_PAIRS = (73, 36, 99), 59
SUCKER_SHARE = (0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.58, 0.7, 0.8, 0.9, 0.98)
SUCKER_DIAMETER = (51, 52, 54, 56, 54, 52, 70, 42, 31, 21, 10)
CIRRUS_LENGTH = (0, 36, 150, 380, 600, 645, 615, 420, 200, 50, 0)
#: Center of the left eye's opening, diameter of the ball, and of the dark disc that shows.
EYE, EYE_BALL, EYE_DISC = (0.045, 0.525, 0.03), (0.24, 0.15, 0.29), (0.12, 0.08, 0.16)
#: The funnel leaves the mantle through a slit on the lower midline. Width at the slit and at the tip.
FUNNEL_SLIT_X, FUNNEL_LENGTH, FUNNEL_WIDTH = 0.24, (0.38, 0.3, 0.7), (0.14, 0.09)
#: Distance from the root along the blade, width across it, and thickness.
FIN_PROFILE = np.array(
    [
        (0.22, 0.67, 0.191),
        (0.32, 0.71, 0.182),
        (0.42, 0.72, 0.163),
        (0.52, 0.72, 0.138),
        (0.62, 0.70, 0.118),
        (0.72, 0.68, 0.104),
        (0.82, 0.64, 0.086),
        (0.92, 0.58, 0.069),
        (1.02, 0.47, 0.051),
    ]
)
FIN_ROOT = (0.76, 0.51, 0.10)

ARMS = [f"{side}_arm_{pair}" for side in ("left", "right") for pair in ARM_LENGTH]
MIRROR = np.array([1, -1, 1])


@pytest.fixture(scope="module")
def model():
    return load_swimmer()


@pytest.fixture(scope="module")
def rest(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def within(value, evidence, close):
    """Inside the range of the evidence and close to its best value."""
    best, low, high = evidence
    return low <= value <= high and value == pytest.approx(best, abs=close)


def volume(model, geoms):
    return sum(4 / 3 * np.pi * np.prod(model.geom(geom).size) for geom in geoms)


def arm_joints(model, data, arm):
    """The base of one arm, its three bends and its tip."""
    side, _, pair = arm.partition("_arm_")
    joints = [data.body(f"{arm}_section_{part}").xpos for part in range(1, 5)]
    return np.array([*joints, data.site(f"arm_tip_{side}_{pair}").xpos])


def lengths(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def test_the_animal_is_eight_meters_long(model, rest):
    tip = rest.site("mantle_tip").xpos
    np.testing.assert_allclose(tip, [1.95, 0, 0], atol=1e-9)
    mouth = rest.body("left_arm_1_section_1").xpos[0]
    assert within(tip[0] - mouth, TIP_TO_MOUTH, 0.001)
    # Naturalists measure an octopus with its arms laid straight. The trailing arms flare and lose some of that.
    assert within(tip[0] - mouth + lengths(arm_joints(model, rest, "left_arm_1")).sum(), TOTAL_LENGTH, 0.001)
    trailing = tip[0] - min(arm_joints(model, rest, arm)[-1, 0] for arm in ARMS)
    assert trailing == pytest.approx(8.0, abs=0.02)


def test_two_hulls_stand_for_the_mantle_and_head(model):
    hulls = [model.geom("mantle_hull"), model.geom("head_hull")]
    # The water sees both hulls whole, so their volumes add up although they overlap.
    assert volume(model, ("mantle_hull", "head_hull")) == pytest.approx(MANTLE_AND_HEAD_VOLUME, rel=0.01)
    assert hulls[0].pos[0] + hulls[0].size[0] == pytest.approx(1.95, abs=1e-9)
    x, *halves = OUTLINE.T
    axis = np.linspace(1.95, x[-1], 400)
    outline = np.column_stack([np.interp(-axis, -x, half) for half in halves])
    sections = []
    for hull in hulls:
        np.testing.assert_allclose(hull.pos[1:], 0, atol=1e-9)
        shrink = np.sqrt(np.clip(1 - ((axis - hull.pos[0]) / hull.size[0]) ** 2, 0, None))
        sections.append(shrink[:, None] * hull.size[1:])
    assert np.abs(np.max(sections, axis=0) - outline).max() < HULL_TOLERANCE_M
    # Their common center is that of the outline's volume.
    slabs = np.prod(outline, axis=1)
    masses = [np.prod(hull.size) for hull in hulls]
    center = np.average([hull.pos[0] for hull in hulls], weights=masses)
    assert center == pytest.approx(np.average(axis, weights=slabs), abs=0.02)
    for hull, widths, heights in ((hulls[0], MANTLE_WIDTH, MANTLE_HEIGHT), (hulls[1], HEAD_WIDTH, HEAD_HEIGHT)):
        assert widths[1] <= 2 * hull.size[1] <= widths[2]
        assert heights[1] <= 2 * hull.size[2] <= heights[2]


def test_eight_arms_ring_the_mouth_and_none_is_on_a_midline(model, rest):
    assert sum(name.startswith("arm_tip_") for name in (model.site(i).name for i in range(model.nsite))) == len(ARMS)
    for arm in ARMS:
        side, pair = arm.split("_arm_")
        sign, pair = (1 if side == "left" else -1), int(pair)
        points = arm_joints(model, rest, arm)
        y, z = ARM_ROOT[pair]
        np.testing.assert_allclose(points[0], [1.95 - TIP_TO_MOUTH[0], sign * y, z], atol=1e-9)
        for place in points:
            assert np.degrees(np.arctan2(sign * place[1], place[2])) == pytest.approx(ARM_ANGLE[pair], abs=5)
        assert within(lengths(points).sum(), ARM_LENGTH[pair], 0.001)


def test_each_arm_section_holds_its_stretch_of_the_arm(model, rest):
    for arm in ARMS:
        parts = lengths(arm_joints(model, rest, arm))
        ends = np.r_[0, np.cumsum(parts)] / parts.sum()
        for number, length in enumerate(parts, start=1):
            share = np.linspace(*ends[number - 1 : number + 1], 2001)
            share = (share[1:] + share[:-1]) / 2
            width, height = np.interp(share, ARM_SHARE, ARM_WIDTH), np.interp(share, ARM_SHARE, ARM_HEIGHT)
            area = ARM_FILL * width * height
            geom = f"{arm}_hydro_{number}"
            assert volume(model, [geom]) == pytest.approx(area.mean() * length, rel=0.01), geom
            _, tall, wide = model.geom(geom).size
            assert tall / wide == pytest.approx(np.average(height / width, weights=area), rel=0.01), geom
            # The tall axis of the section points from the suckers to the back of the arm, away from the animal's axis.
            back = rest.geom(geom).xmat.reshape(3, 3)[:, 1]
            outward = rest.geom(geom).xpos * [0, 1, 1]
            assert back @ outward / np.linalg.norm(outward) > 0.98
    sections = [f"{arm}_hydro_{number}" for arm in ARMS for number in range(1, 5)]
    assert volume(model, sections) == pytest.approx(ARMS_VOLUME, rel=0.01)


def test_the_arms_trail_together_as_one_tube_with_flared_tips(model, rest):
    for arm in ARMS:
        points = arm_joints(model, rest, arm)
        share = np.r_[0, np.cumsum(lengths(points))] / lengths(points).sum()
        across = 2 * np.linalg.norm(points[:, 1:], axis=1) + np.interp(share, ARM_SHARE, ARM_HEIGHT)
        # About 1.0 m for three quarters of the arm. The last quarter opens gently, to no more than 1.6 m.
        assert np.all((0.85 < across[:-1]) & (across[:-1] < 1.1)), (arm, across)
        assert 1.1 < across[-1] < 1.6, (arm, across)
        slopes = np.diff(np.linalg.norm(points[:, 1:], axis=1)) / -np.diff(points[:, 0])
        assert np.all(np.diff(slopes) >= -1e-3) and np.degrees(np.arctan(slopes[2])) < 3


@pytest.mark.parametrize(("side", "sign"), [("left", 1), ("right", -1)])
def test_the_fins_are_swept_paddles(model, rest, side, sign):
    np.testing.assert_allclose(rest.body(f"{side}_fin").xpos, FIN_HINGE * np.array([1, sign, 1]), atol=1e-9)
    blade = rest.geom(f"{side}_blade")
    chord, _, thickness = blade.xmat.reshape(3, 3).T
    half_width, half_length, half_thickness = model.geom(f"{side}_blade").size
    outward = np.cross(thickness, chord) * sign
    assert within(np.degrees(np.arctan2(-outward[0], sign * outward[1])), FIN_SWEEP, 0.1)
    np.testing.assert_allclose(thickness, [0, 0, 1], atol=1e-9)
    assert within(2 * half_width, FIN_WIDTH, 0.005)
    # The blade begins inside the body. Its clear part starts at the skin, 0.51 m from the midline.
    to_the_skin = (0.51 - sign * blade.xpos[1]) / (sign * outward[1])
    assert within(half_length - to_the_skin, FIN_LENGTH, 0.005)
    reach = sign * blade.xpos[1] + np.hypot(half_length * outward[1], half_width * chord[1])
    assert within(2 * reach, FIN_SPAN, 0.05)
    assert volume(model, [f"{side}_blade"]) == pytest.approx(FINS_VOLUME / 2, rel=0.01)
    assert half_thickness < 0.1  # half of the thickest part, 0.20 m


def test_left_and_right_are_mirror_images(model, rest):
    """Equal values of a left and a right joint are mirrored poses."""

    def shape(geom):
        turn = rest.geom(geom).xmat.reshape(3, 3)
        return turn @ np.diag(model.geom(geom).size ** 2) @ turn.T

    pairs = 0
    for kind, count in (("body", model.nbody), ("geom", model.ngeom), ("jnt", model.njnt), ("site", model.nsite)):
        for left in (getattr(model, kind)(i).name for i in range(count)):
            if "left" not in left:
                continue
            right, pairs = left.replace("left", "right"), pairs + 1
            if kind == "jnt":
                one, other = rest.joint(left), rest.joint(right)
                np.testing.assert_allclose(other.xanchor, one.xanchor * MIRROR, atol=1e-9, err_msg=left)
                np.testing.assert_allclose(other.xaxis, -one.xaxis * MIRROR, atol=1e-9, err_msg=left)
                np.testing.assert_array_equal(model.joint(right).range, model.joint(left).range)
                continue
            place = [getattr(rest, kind)(name).xpos for name in (left, right)]
            np.testing.assert_allclose(place[1], place[0] * MIRROR, atol=1e-9, err_msg=left)
            if kind == "geom":
                np.testing.assert_allclose(shape(right), shape(left) * np.outer(MIRROR, MIRROR), atol=1e-9)
    # A fin and sixteen arm sections; their geoms; two fin and 24 arm joints; four arm tips.
    assert pairs == 17 + 17 + 26 + 4
    middle = [name for name in ("mantle_hull", "head_hull") if abs(model.geom(name).pos[1]) > 1e-12]
    assert not middle


def test_the_weight_is_the_flesh_without_the_web(model):
    """About 3.2 t. With its web the living animal would have weighed about 4.2 t."""
    flesh = MANTLE_AND_HEAD_VOLUME + ARMS_VOLUME + FINS_VOLUME
    assert model.body_subtreemass[model.body("mantle").id] / model.opt.density == pytest.approx(flesh, rel=0.01)


def test_the_skins_are_bound_to_the_present_skeleton(model, rest):
    """Each skin is bound at the pose the skeleton is built in, so a changed skeleton needs new skins."""
    for bone in range(model.nskinbone):
        body = model.skin_bonebodyid[bone]
        np.testing.assert_allclose(model.skin_bonebindpos[bone], rest.xpos[body], atol=1e-6)
        np.testing.assert_allclose(model.skin_bonebindquat[bone], rest.xquat[body], atol=1e-6)


BODY = "mantle_head_arms_and_web"
CIRCLE = np.radians(np.arange(0, 360, 0.5))


def drawn(model, name):
    """Points and triangles of a skin in the pose in which it was drawn, the neutral one."""
    skin = model.skin(name)
    points = model.skin_vert[skin.vertadr[0] :][: skin.vertnum[0]].astype(float)
    return points, model.skin_face[skin.faceadr[0] :][: skin.facenum[0]]


def section(skin, normal, at):
    """Both ends of every segment in which a plane cuts a skin."""
    corners = skin[0][skin[1]]
    height = corners @ np.asarray(normal, dtype=float) - at
    cut = (height > 0).any(axis=1) & (height <= 0).any(axis=1)
    corners, height, row = corners[cut], height[cut], np.arange(cut.sum())
    above = height > 0
    alone = np.where(above.sum(axis=1) == 1, above.argmax(axis=1), above.argmin(axis=1))
    ends = []
    for other in ((alone + 1) % 3, (alone + 2) % 3):
        part = height[row, alone] / (height[row, alone] - height[row, other])
        ends.append(corners[row, alone] + part[:, None] * (corners[row, other] - corners[row, alone]))
    return np.stack(ends, axis=1)


def rim(skin, x, angles=CIRCLE):
    """Distance from the axis to the outer skin at angles from the top toward the left, -inf where there is none."""
    first, last = np.moveaxis(section(skin, (1, 0, 0), x)[..., 1:], 1, 0)
    rays = np.array([np.sin(angles), np.cos(angles)])
    beside = np.array([rays[1], -rays[0]])
    left, right = first @ beside, last @ beside
    with np.errstate(divide="ignore", invalid="ignore"):
        part = left / (left - right)
        reach = (1 - part) * (first @ rays) + part * (last @ rays)
    return np.where(((left > 0) != (right > 0)) & (reach > 0), reach, -np.inf).max(axis=0)


def content(skin, axis=0, beyond=-9.0):
    """Cubic meters inside a closed skin, or in the part of it beyond a plane across one axis."""
    corners = skin[0][skin[1]]
    areas = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
    return (np.maximum(corners[..., axis] - beyond, 0).mean(axis=1) * areas[:, axis]).sum()


def pieces_by_arm(model, rest, name):
    """The separate parts of a skin for each arm: distance from the mouth as a share of the arm, and points."""
    points, triangles = drawn(model, name)
    links = (triangles[:, :2].ravel(), triangles[:, 1:].ravel())
    piece = connected_components(coo_matrix((np.ones(len(links[0])), links), shape=[len(points)] * 2))[1]
    skin, parts = model.skin(name), {arm: [] for arm in ARMS}
    for arm, found in parts.items():
        joints = arm_joints(model, rest, arm)
        along = np.r_[0, np.cumsum(lengths(joints))] / lengths(joints).sum()
        own = set()
        for bone in range(skin.boneadr[0], skin.boneadr[0] + skin.bonenum[0]):
            if model.body(model.skin_bonebodyid[bone]).name.startswith(arm):
                own.update(piece[model.skin_bonevertid[model.skin_bonevertadr[bone] :][: model.skin_bonevertnum[bone]]])
        for part in (points[piece == number] for number in own):
            found.append((np.interp(-part[0, 0], -joints[:, 0], along), part))
        found.sort(key=lambda entry: entry[0])
    return parts


def test_the_drawn_mantle_and_head_have_no_neck(model):
    body = drawn(model, BODY)
    for x, half_width, half_height in OUTLINE[1:]:
        ends = section(body, (1, 0, 0), x)
        assert np.abs(ends[..., 1]).max() == pytest.approx(half_width, abs=0.01), x
        # At the mouth the first grooves run along the back and the belly.
        for side in (1, -1):
            assert (side * ends[..., 2]).max() == pytest.approx(half_height, abs=0.01 if x > 0 else 0.025), x
    # From the widest place to behind the mouth the body keeps its width.
    sides = [np.abs(section(body, (1, 0, 0), x)[..., 1]).max() for x in np.linspace(0.77, -0.5, 30)]
    assert min(sides) > 0.93 * max(sides)
    assert content(body, beyond=1.95 - TIP_TO_MOUTH[0]) == pytest.approx(MANTLE_AND_HEAD_VOLUME, rel=0.01)


def test_the_hulls_stay_close_to_the_drawn_skin(model, rest):
    body = drawn(model, BODY)
    hulls = [model.geom("mantle_hull"), model.geom("head_hull")]
    for x in np.linspace(1.9, 1.95 - TIP_TO_MOUTH[0], 40):
        shrink = [np.sqrt(max(1 - ((x - hull.pos[0]) / hull.size[0]) ** 2, 0)) for hull in hulls]
        half_width, half_height = np.max([part * hull.size[1:] for part, hull in zip(shrink, hulls)], axis=0)
        skin = rim(body, x, np.radians([90, 0, 180]))  # side, back and belly
        hull = [half_width, half_height, half_height]
        np.testing.assert_allclose(skin, hull, atol=HULL_TOLERANCE_M, err_msg=str(x))
    for geom in (f"{arm}_hydro_{number}" for arm in ARMS for number in range(1, 5)):
        x, y, z = rest.geom(geom).xpos
        back = np.hypot(y, z) + model.geom(geom).size[1]
        assert rim(body, x, [np.arctan2(y, z)]).item() == pytest.approx(back, abs=HULL_TOLERANCE_M), geom


def test_the_shut_web_has_twenty_two_ridges_and_leaves_the_arm_tips_bare(model, rest):
    body = drawn(model, BODY)
    for x in np.linspace(-1.5, -4.3, 8):
        skin = np.tile(rim(body, x), 3)
        assert np.isfinite(skin).all()
        middle = slice(len(CIRCLE), 2 * len(CIRCLE))
        ridges, valleys = (find_peaks(sign * skin, prominence=0.01)[0] for sign in (1, -1))
        found = ridges[(ridges >= middle.start) & (ridges < middle.stop)]
        assert RIDGES[1] <= len(found) <= RIDGES[2], x
        assert 2 * np.pi * skin[found].mean() / len(found) == pytest.approx(RIDGE_SPACING, abs=0.02)
        depths = [
            skin[ridges[np.searchsorted(ridges, valley) + np.array([-1, 0])]].mean() - skin[valley]
            for valley in valleys[(valleys >= middle.start) & (valleys < middle.stop)]
        ]
        assert VALLEY_DEPTH[0] < np.median(depths) < VALLEY_DEPTH[1], x
    angles = np.degrees(np.arctan2(np.abs(body[0][:, 1]), body[0][:, 2]))
    for middle, depth in WEB_DEPTH.items():
        edge = body[0][np.abs(angles - middle) < 2, 0].min()
        # Along the arms on both sides of the sector.
        beside = [
            arm_joints(model, rest, f"left_arm_{pair}") for pair, at in ARM_ANGLE.items() if abs(at - middle) < 45
        ]
        measured = np.mean([np.interp(-edge, -arm[:, 0], np.r_[0, np.cumsum(lengths(arm))]) for arm in beside])
        assert measured == pytest.approx(depth, abs=0.1), middle
        assert WEB_SHARE[0] < measured / np.mean([lengths(arm).sum() for arm in beside]) < WEB_SHARE[1], middle
    # Beyond the web each arm ends as a bare whip: eight separate pieces.
    bare = np.isfinite(rim(body, -5.6))
    assert np.sum(bare & ~np.roll(bare, 1)) == len(ARMS)


def test_one_row_of_suckers_and_pairs_of_cirri_line_every_arm(model, rest):
    suckers, cirri = (pieces_by_arm(model, rest, name) for name in ("sucker_cups", "paired_cirri"))
    for arm in ARMS:
        side, pair = arm.split("_arm_")
        y, z = ARM_ROOT[int(pair)]
        across = np.array([0, z, -y if side == "left" else y]) / np.hypot(y, z)
        assert len(suckers[arm]) == SUCKERS[0]
        for share, sucker in suckers[arm]:
            listed = np.interp(share, SUCKER_SHARE, SUCKER_DIAMETER) / 1000
            assert np.ptp(sucker @ across) == pytest.approx(listed, abs=0.004), (arm, share)
        # They form a single even row. In a double row every second one would stand aside.
        shares = [share for share, _ in suckers[arm]]
        row = [np.ptp(sucker @ across) / 2 + (sucker @ across).min() for _, sucker in suckers[arm]]
        assert np.abs(np.diff(row, 2)).max() < 0.01
        beside = [cirrus[0] @ across - np.interp(share, shares, row) for share, cirrus in cirri[arm]]
        assert np.sum(np.array(beside) > 0) == np.sum(np.array(beside) < 0) == CIRRUS_PAIRS
        for share, cirrus in cirri[arm]:
            # They bend, so they reach a little less far than they are long.
            reach = np.linalg.norm(cirrus - cirrus[0], axis=1).max()
            listed = np.interp(share, SUCKER_SHARE, CIRRUS_LENGTH) / 1000
            assert 0.6 * listed < reach < 1.05 * listed, (arm, share)
            # They curl without a kink. Each is a row of rings of three or four points, and the first ring tells which.
            around = (np.linalg.norm(cirrus[:n] - cirrus[:n].mean(axis=0), axis=1) for n in (3, 4))
            ring = next(len(radii) for radii in around if np.ptp(radii) < 1e-4)
            middle = cirrus[:-1].reshape(-1, ring, 3).mean(axis=1)
            course = np.diff(middle, axis=0) / lengths(middle)[:, None]
            bends = np.degrees(np.arccos(np.clip((course[1:] * course[:-1]).sum(axis=1), -1, 1)))
            assert bends.max() < 40, (arm, share)
    # Round the mouth the first suckers of neighboring arms stand side by side without cutting into each other.
    circle = [f"left_arm_{pair}" for pair in ARM_LENGTH] + [f"right_arm_{pair}" for pair in reversed(ARM_LENGTH)]
    first = np.array([suckers[arm][0][1].mean(axis=0) for arm in circle])
    assert lengths(np.vstack([first, first[:1]])).min() > SUCKER_DIAMETER[0] / 1000


def test_the_eyes_lie_flush_in_the_head_and_the_funnel_below(model):
    ball, body, funnel = (drawn(model, name)[0] for name in ("eyeballs", BODY, "funnel"))
    left = ball[ball[:, 1] > 0]
    center = (left.max(axis=0) + left.min(axis=0)) / 2
    np.testing.assert_allclose(center[[0, 2]], np.array(EYE)[[0, 2]], atol=0.005)
    assert EYE_BALL[1] <= np.ptp(left[:, 2]) <= EYE_BALL[2]
    assert left[:, 1].max() == pytest.approx(EYE[1], abs=0.01)  # not bulging
    # The innermost ring of the lid frames an upright oval.
    beside = np.abs(body[:, 1] - EYE[1]) < 0.05
    away = np.linalg.norm((body - EYE)[:, [0, 2]] / [0.0625, 0.0825], axis=1)
    lid = body[beside & (away < away[beside].min() + 0.02)]
    wide, high = np.ptp(lid[:, 0]), np.ptp(lid[:, 2])
    assert within(wide, EYE_DISC, 0.02) and 1.2 < high / wide < 1.5
    # Its points stand close together all the way round, so the oval has no corners.
    turn = np.sort(np.degrees(np.arctan2(*((lid - EYE)[:, [2, 0]] / [0.0825, 0.0625]).T)))
    assert np.diff(turn, append=turn[0] + 360).max() < 12
    # The funnel lies on the lower midline and points to the arms.
    tip = funnel[:, 0].min()
    assert within(FUNNEL_SLIT_X - tip, FUNNEL_LENGTH, 0.02) and funnel[:, 2].max() < -0.25
    for x, width in ((FUNNEL_SLIT_X, FUNNEL_WIDTH[0]), (tip + 0.02, FUNNEL_WIDTH[1])):
        assert np.ptp(section(drawn(model, "funnel"), (1, 0, 0), x)[..., 1]) == pytest.approx(width, abs=0.01)


def test_the_drawn_fins_are_thick_at_the_root_and_thin_at_the_tip(model):
    fins = drawn(model, "paired_fins")
    assert within(np.ptp(fins[0][:, 1]), FIN_SPAN, 0.05)
    sweep = np.radians(FIN_SWEEP[0])
    along, across = np.array([-np.sin(sweep), np.cos(sweep), 0]), np.array([np.cos(sweep), np.sin(sweep), 0])
    left = fins[0], fins[1][fins[0][fins[1]][..., 1].min(axis=1) > 0]
    for distance, width, thickness in FIN_PROFILE:
        ends = section(left, along, along @ np.array(FIN_ROOT) + distance)
        place, height = ends @ across, ends[..., 2]
        assert np.ptp(place) == pytest.approx(width, abs=0.02), distance
        thickest = 0
        for line in np.linspace(place.min(), place.max(), 60)[1:-1]:
            crossed = (place[:, 0] > line) != (place[:, 1] > line)
            (start, end), (low, high) = place[crossed].T, height[crossed].T
            thickest = max(thickest, np.ptp(low + (line - start) / (end - start) * (high - low)))
        assert thickest == pytest.approx(thickness, abs=0.01), distance
    # Both edges wave. Near the tip they lie at one height, that of the tip, so it is neither split nor hooked.
    for y in (1.60, 1.62):
        ends = section(left, (0, 1, 0), y).reshape(-1, 3)
        front, rear = ends[ends[:, 0].argmax()], ends[ends[:, 0].argmin()]
        assert front[2] == pytest.approx(rear[2], abs=0.015), y
    assert front[2] == pytest.approx(fins[0][fins[0][:, 1].argmax(), 2], abs=0.015)


def test_the_drawn_skins_are_closed_and_mirrored(model):
    for name in (model.skin(number).name for number in range(model.nskin)):
        points, triangles = drawn(model, name)
        assert set(map(tuple, points)) == set(map(tuple, points * MIRROR)), name
        if name in ("sucker_cups", "paired_cirri"):  # Their roots stand open inside the arms.
            continue
        assert content((points, triangles)) > 0, name
        # Every edge joins two triangles that run along it in opposite directions. Points may lie on each other where
        # the texture has a seam.
        place = np.unique(points, axis=0, return_inverse=True)[1].reshape(-1)[triangles]
        edges = np.concatenate([place[:, [0, 1]], place[:, [1, 2]], place[:, [2, 0]]])
        there, back = (set(map(tuple, side)) for side in (edges, edges[:, ::-1]))
        assert there == back and len(there) == len(edges), name


def test_the_drawn_body_holds_the_volume_of_the_estimate(model):
    fins = drawn(model, "paired_fins")
    # The roots of the fins lie inside the body and do not count twice.
    blades = 2 * content(fins, axis=1, beyond=FIN_ROOT[1])
    assert blades == pytest.approx(FINS_VOLUME, abs=0.02)
    assert within(content(drawn(model, BODY)) + blades, DRAWN_VOLUME, 0.5)
