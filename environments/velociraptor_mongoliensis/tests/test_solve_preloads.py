"""The gravity preloads in the raptor's model file are the solution for its own masses, stance and springs."""

import mujoco
import numpy as np
import pytest

from environments.velociraptor_mongoliensis.scripts.solve_preloads import MODEL, SPRING_CARRIED, solve, write_solution


@pytest.fixture(scope="module")
def committed():
    """The pelvis height, the servos' home targets and the springs' rest angles in the file."""
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    springref = {name: float(np.degrees(model.qpos_spring[model.joint(name).qposadr[0]])) for name in SPRING_CARRIED}
    return float(model.key("home").qpos[2]), model.key("home").ctrl.copy(), springref


def test_the_file_holds_the_solution_for_its_own_body(committed):
    """A new mass, length, foot, spring or gain needs new preloads: run scripts/solve_preloads.py --write."""
    root_z, ctrl, springref = committed
    found = solve(mujoco.MjModel.from_xml_path(str(MODEL)))
    assert found.root_z == pytest.approx(root_z, abs=1e-6)
    np.testing.assert_allclose(np.degrees(found.ctrl), np.degrees(ctrl), atol=1e-3)
    assert found.springref == pytest.approx(springref, abs=1e-3)


def test_writing_a_solution_changes_the_preloads_and_nothing_else(committed):
    xml = MODEL.read_text(encoding="utf-8")
    root_z, ctrl, springref = committed
    spoiled = write_solution(xml, 1.0, np.ones_like(ctrl), dict.fromkeys(springref, 1.0))
    assert spoiled != xml
    assert write_solution(spoiled, root_z, ctrl, springref) == xml
