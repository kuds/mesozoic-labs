"""The simulated Nanaimoteuthis haggarti keeps the proportions that living finned octopuses support.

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

The complete list of measurements belongs to the art repository mesozoic-labs/mesozoic-skins, in
nanaimoteuthis_haggarti/sculpt/adult.json.
"""

import mujoco
import numpy as np
import pytest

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
#: Two ellipsoids of the right volume cannot follow so blunt a body more closely.
HULL_TOLERANCE_M = 0.125
#: Centers of the left arm bases in the plane of the mouth.
ARM_ROOT = {1: (0.136, 0.267), 2: (0.328, 0.110), 3: (0.328, -0.110), 4: (0.136, -0.267)}
FIN_HINGE = (0.76, 0.43, 0.10)
#: Width and height of an arm at six shares of its length. A section fills 0.795 of width times height.
ARM_SHARE = (0, 0.2, 0.4, 0.6, 0.8, 1)
ARM_WIDTH = (0.290, 0.258, 0.222, 0.162, 0.122, 0.008)
ARM_HEIGHT = (0.319, 0.310, 0.266, 0.194, 0.146, 0.010)
ARM_FILL = 0.795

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
