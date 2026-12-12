"""Simulation regression tests. No learned policy or real hardware required."""

import csv
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

if __package__:
    from .gait import CORNERS, ik, targets
    from .trials import CASES, GAITS, Case, build, flight_times, motors, trial
else:
    from gait import CORNERS, ik, targets
    from trials import CASES, GAITS, Case, build, flight_times, motors, trial


def test_ik_matches_mujoco_both_sides():
    m = build(Case("check"), GAITS["stand"])
    d = mj.MjData(m)
    for corner in CORNERS:
        fore, sign = "fore" in corner, 1 if "left" in corner else -1
        for x, y, z in ((0.0, 0.064, 0.284), (-0.06, 0.075, 0.264), (0.05, 0.04, 0.27)):
            q = ik(fore, x, y, z - (0.04 if fore else 0.0))
            for a, angle in zip(("roll", "pitch", "flexion"), q, strict=True):
                d.joint(corner + "_" + a).qpos[0] = angle
            mj.mj_kinematics(m, d)
            p = d.body(corner + "_foot").xpos - d.body("chassis").xpos
            np.testing.assert_allclose(p, [(0.26 if fore else -0.26) + x, sign * (0.076 + y), -z], atol=1e-8)


@pytest.mark.parametrize("g", GAITS.values(), ids=GAITS)
def test_periodic_and_inside_build_range(g):
    m = build(Case("check"), g)
    t = np.arange(round(100 * g.period)) * 0.01
    angles = np.array([targets(g, u) for u in t])
    np.testing.assert_allclose(angles, [targets(g, u + g.period) for u in t], atol=1e-11)
    assert (angles >= m.actuator_ctrlrange[:12, 0]).all()
    assert (angles <= m.actuator_ctrlrange[:12, 1]).all()
    assert np.max(abs(targets(g, 0.3, 0))) == 0.0


def test_drives_and_inertia_follow_hardware():
    case = Case("six", kg=17.34, upgrade=True)
    m = build(case, GAITS["run"])
    assert m.body_mass.sum() == pytest.approx(17.34)
    assert np.count_nonzero(motors(case)) == 6
    np.testing.assert_allclose(m.actuator_forcerange[6:9, 1], [21.0, 42.0, 37.8])
    np.testing.assert_allclose(
        m.dof_armature[m.jnt_dofadr[m.actuator_trnid[6:9, 0]]], [0.00324 * 12, 0.004304 * 5.9, 0.004304 * 5.9]
    )
    with pytest.raises(ValueError, match="subtract"):
        build(Case("too_light", kg=11), GAITS["stand"])


def test_flight_times_count_episodes_including_boundary():
    np.testing.assert_allclose(flight_times([1, 1, 0, 1, 0, 0, 1, 1, 1], 0.01), [0.02, 0.01, 0.03])
    assert not len(flight_times([0, 0], 0.001))


@pytest.mark.parametrize("name", ["stand", "walk", "brisk", "left", "right", "trot", "run"])
def test_short_motion(name):
    r = trial(Case("check"), name, cycles=4)
    g = GAITS[name]
    assert not (r["fell"] or r["body_contact"] or r["self_contact"] or r["overtravel_deg"])
    assert abs(r["mps"] - g.speed) < 0.02
    assert abs(r["yaw_rad_s"] - g.yaw) < 0.02
    if name == "stand":
        assert r["least_duty"] == 1.0
    if name == "run":
        assert r["flights_20ms"] >= 6
    else:
        assert r["flight_ms"] == 0.0


def test_all_reference_scenarios_present():
    with (Path(__file__).parent / "results/trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(CASES) * len(GAITS)
    assert {(r["case"], r["motion"]) for r in rows} == {(c.name, g) for c in CASES for g in GAITS}


def test_gyro_can_correct_running_heading():
    baseline = trial(Case("open", seed=207), "run", cycles=14)
    corrected = trial(Case("gyro", seed=207, steer=True), "run", cycles=14)
    assert not corrected["fell"]
    assert corrected["mps"] > 0.45 and corrected["flights_20ms"] >= 26
    assert abs(corrected["side_m"]) < abs(baseline["side_m"])
    with pytest.raises(ValueError, match="straight"):
        trial(Case("gyro", seed=207, steer=True), "left")
