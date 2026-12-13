"""Substep foreleg estimates. Every limit in these tests is synthetic."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.gait.robot_parts import (
    GEOMETRY_REVISION,
    PartCapture,
    PeakAllowable,
    _cycles,
    _shoulder_loads,
    pushrod_load,
)


def test_lever_angle_sign_and_dead_centre():
    angles = np.deg2rad([0, 60, -47, 89.999, 90, 91])
    loads = pushrod_load(np.array([2.8, -2.8, 42.0, 1.0, 1.0, 1.0]), angles)
    np.testing.assert_allclose(loads[:2], [100, -200])
    assert loads[2] == pytest.approx(2200, rel=0.001)  # independent build review, 43° transmission
    assert np.isnan(loads[3:]).all()


def test_reaction_at_anchor_excludes_torsion_and_axial_force():
    # 100 N along y at 0.1 m along x contributes 10 N m about z. Shaft along x.
    wrench = np.array([[21, 0, -2, 40, 100, 0]])
    radial, bending = _shoulder_loads(wrench, np.array([[0.1, 0, 0]]), np.array([[1, 0, 0]]))
    assert radial[0] == pytest.approx(100)
    assert bending[0] == pytest.approx(8)


def test_open_rainflow_cycles_include_half_cycles_and_preserve_reversals():
    assert _cycles(np.array([2, 2, 2])) == (0.0, 0.0, "[]")
    count, span, bins = _cycles(np.array([-4, 2, 2, -1, 4]))
    # One nested full cycle of range 3 inside an open half cycle of range 8.
    assert (count, span) == (1.5, 8)
    assert json.loads(bins) == [0, 0, 0, 1, 0, 0, 0, 0.5]
    assert _cycles(np.array([0, 1, 0, 1, 0]))[:2] == (2.0, 1)


@pytest.fixture
def robot():
    pytest.importorskip("mujoco")
    from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv

    with TriceratopsHorridusRobotEnv() as env:
        env.reset(seed=3042)
        yield env


def test_capture_is_read_only_and_uses_simultaneous_samples_before_auto_reset(robot):
    seed = 873
    action = np.zeros(robot.model.nu)

    def run():
        robot.reset(seed=seed)
        for _ in range(55):  # cross the initial buffer boundary
            robot.step(action)
        return (robot.data.qpos.copy(), robot.data.qvel.copy())

    expected = run()
    capture = PartCapture(robot)
    loads = []
    m, d = robot.model, robot.data
    flex = m.actuator("fl_flexion").id
    joint = m.joint("fl_pitch").id
    body = m.jnt_bodyid[joint]
    root = m.body_rootid[body]

    def sample():
        capture.sample(robot)
        torque, angle = d.actuator_force[flex], d.actuator_length[flex]
        force = d.cfrc_int[body, 3:]
        moment = d.cfrc_int[body, :3] + np.cross(d.subtree_com[root] - d.xanchor[joint], force)
        axis = d.xaxis[joint]
        loads.append(
            (
                abs(torque / (0.028 * np.cos(angle))),
                np.linalg.norm(moment - axis * (moment @ axis)),
                np.linalg.norm(force - axis * (force @ axis)),
            )
        )

    robot._substep_probe_hook = sample
    actual = run()
    robot.reset(seed=1)
    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(a, b)
    observed = np.asarray(loads)
    assert len(observed) == 55 * robot.frame_skip
    rows = {row["part"]: row for row in capture.rows(2, 1)}
    assert len(rows) == 14
    assert all(row["coverage"] == "estimated" and row["margin"] is None for row in rows.values())
    assert all(row["sample_hz"] == pytest.approx(1000) for row in rows.values())
    for i, part in enumerate(("fl_pushrod", "fl_x4_pitch_output", "fl_x4_pitch_bearing")):
        row = rows[part]
        assert row["peak_load"] == pytest.approx(observed[:, i].max())
        assert row["startup_peak_load"] == pytest.approx(observed[: robot.frame_skip, i].max())
        assert row["settled_peak_load"] == pytest.approx(observed[robot.frame_skip :, i].max())
        assert row["peak_time_s"] == pytest.approx(observed[:, i].argmax() / 1000)
    assert rows["fl_x6_bearing"]["peak_load"] == pytest.approx(1.7 * observed[:, 0].max())
    assert rows["fl_offset_motor_mount"]["peak_load"] == pytest.approx(0.077 * observed[:, 0].max())
    json.dumps(rows, allow_nan=False)


def test_only_one_verified_matching_allowable_can_give_a_margin(robot):
    cap = PartCapture(robot)
    limit = PeakAllowable(
        "fl_offset_motor_mount", GEOMETRY_REVISION, "mount_midplane", "bending_moment", "N·m", 7.7, "test", True
    )

    def mount(*limits):
        return next(row for row in cap.rows(2, 1, allowables=limits) if row["part"] == limit.part)

    assert mount(limit)["coverage"] == "unavailable"
    flexion = robot.model.actuator("fl_flexion").id
    robot.data.actuator_force[flexion] = 2.8
    robot.data.actuator_length[flexion] = 0
    cap.sample(robot)
    assert mount(limit)["settled_peak_load"] is None
    for wrong in (
        replace(limit, load_kind="motor_torque", limit=37.8),
        replace(limit, unit="N"),
        replace(limit, load_frame="hinge_anchor"),
        replace(limit, geometry_revision="other"),
        replace(limit, part="fr_offset_motor_mount"),
        replace(limit, verified=False),
        replace(limit, limit=0.0),
        replace(limit, source=""),
    ):
        assert mount(wrong)["margin"] is None
    assert mount(limit, limit)["margin"] is None
    assert mount(limit)["margin"] == pytest.approx(0)
    assert mount(replace(limit, limit=3.85))["margin"] == pytest.approx(-1)
    assert mount(replace(limit, limit=15.4))["margin"] == pytest.approx(0.5)


def test_no_estimates_for_unknown_revisions_unmapped_models_or_stale_data(robot):
    unknown = SimpleNamespace(model=SimpleNamespace(names=b"unknown\0"))
    cap = PartCapture(unknown)
    cap.sample(unknown)
    assert cap.rows(2, 0) == []

    cap = PartCapture(robot)
    robot.data.flg_rnepost = False
    cap.sample(robot)
    assert all(row["peak_load"] is None for row in cap.rows(3, 0))
    rows = {row["part"]: row for row in cap.rows(2, 0)}
    assert rows["fl_pushrod"]["peak_load"] is not None
    assert rows["fl_x4_pitch_output"]["peak_load"] is None
    assert rows["fl_x4_roll_bearing"]["cycle_count"] is None
    robot.model.geom("fl_pushrod").pos[0] += 0.001
    incompatible = PartCapture(robot)
    incompatible.sample(robot)
    assert next(row for row in incompatible.rows(2, 0) if row["part"] == "fl_pushrod")["peak_load"] is None
