"""Protect the separate fore/hind soles, digit arrangement, and free-body reference walk."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from examples.triceratops_horridus.check_anatomy import check_reference_walk, inspect_scene
from examples.triceratops_horridus.check_terrain import inspect_course
from examples.triceratops_horridus.check_turns import check_turn, run_turn
from examples.triceratops_horridus.courses import COURSES, TURN_COURSES
from examples.triceratops_horridus.measure_proportions import measurements
from examples.triceratops_horridus.reference_walk import MODEL_PATH, ReferenceWalk


def test_foot_geometry_and_limb_proportions():
    model = ET.parse(MODEL_PATH)
    for side in ("left", "right"):
        for limb, digits, unguals in (("fore", 5, 3), ("hind", 4, 4)):
            prefix = f"{side}_{limb}_"
            names = {geom.get("name") for geom in model.iter("geom") if geom.get("name", "").startswith(prefix)}
            assert {n for n in names if n.startswith(prefix + "digit_")} == {
                f"{prefix}digit_{i}" for i in range(1, digits + 1)
            }
            assert {n for n in names if n.startswith(prefix + "ungual_")} == {
                f"{prefix}ungual_{i}" for i in range(1, unguals + 1)
            }
    dimensions = measurements(MODEL_PATH)
    for axis in ("length", "width"):
        assert dimensions[f"Hind contact pad envelope, {axis}"] > dimensions[f"Fore contact pad envelope, {axis}"]
    # Distances between the joint centers estimated on the skeleton of USNM 4842, 0.788 over 0.936 m. They are not bone
    # lengths. Physics r1 had 0.712 over 1.045 m, close to the 0.69 of shin bone and thigh bone of RGM.1332500.
    ratio = dimensions["Lower hindlimb (pivot span)"] / dimensions["Femur (pivot span)"]
    assert ratio == pytest.approx(0.842, abs=0.02)


def test_frill_breadth_relative_to_true_skull_span():
    # The adult measures 0.715. The scanned skull that it follows, USNM PAL 500000
    # divided by 1.15, gives 1.36 m / 1.89 m = 0.72. YPM 1823 gives 0.673
    # (Hatcher et al. 1907, p. 126), with uncertain distortion.
    # This tolerance guards the adopted model against its old 0.577
    # proportion; it is not an estimate of fossil population variation.
    dims = measurements(MODEL_PATH)
    assert dims["Frill width / beak to frill chord (ratio)"] == pytest.approx(0.715, abs=0.045)


def test_adult_stands_and_repeats_the_reference_walk():
    check_reference_walk(inspect_scene(MODEL_PATH)["walk"])


@pytest.mark.parametrize("direction", ("left", "right"))
def test_adult_turns_and_leaves_on_the_new_heading(direction):
    check_turn(run_turn(TURN_COURSES[direction]))


@pytest.mark.parametrize("name", ("uphill", "downhill", "cross_left", "cross_right", "uneven", "uneven_mirrored"))
def test_adult_stands_and_traverses_the_course(name):
    result = inspect_course(COURSES[name])
    assert result["passed"], result


def test_delayed_walk_starts_at_the_same_phase_after_a_hold():
    """The gait clock must start with weight transfer even after a stationary interval."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ReferenceWalk(model).update(data)
    startup = data.ctrl.copy()
    data.time = 3.0
    ReferenceWalk(model, start_time=3.0).update(data)
    np.testing.assert_allclose(data.ctrl, startup)


def test_hooves_and_distal_hide_clear_the_floor_during_gait_startup(tmp_path):
    """The old third hind hoof penetrated 16 mm at the entrance to the walk."""
    report = inspect_scene(MODEL_PATH, cycles=3, hold_s=3, trace_path=tmp_path / "walk.npz")["walk"]
    assert len(report["lowest_visible_foot_surface"]) == 4
    for result in report["lowest_visible_foot_surface"].values():
        assert result["height_m"] > -0.005, result  # allow the compliant pad's few mm of compression


@pytest.mark.parametrize("pitch_deg", (-6, 0, 6))
def test_tail_root_skin_bends_without_a_ledge(pitch_deg):
    from examples.triceratops_horridus.render_review import tail_root_turn

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.joint("tail_1_pitch").qpos[0] = np.deg2rad(pitch_deg)
    data.joint("tail_1_yaw").qpos[0] = np.deg2rad(pitch_deg / 2)
    mujoco.mj_forward(model, data)
    # Adjacent 50 mm chords turned through 27–59 degrees at the circular
    # joint between the old rigid meshes. Compare the actual deformed
    # silhouette rather than relying on a particular mesh tessellation.
    assert tail_root_turn(model, data) < 8
