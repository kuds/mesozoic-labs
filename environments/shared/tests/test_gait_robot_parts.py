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


@pytest.fixture
def declared():
    import tomllib

    from environments.shared.model_id import ModelId
    from environments.shared.robot_hardware import profile_path

    with profile_path(ModelId("triceratops_horridus", "robot")).open("rb") as file:
        return tomllib.load(file)["mechanisms"]


def test_limit_from_toml_applies_only_to_matching_path_and_revision(robot, tmp_path):
    from environments.shared.model_id import ModelId
    from environments.shared.robot_hardware import load_hardware, profile_path
    from environments.shared.robot_mechanisms import validate_mechanisms

    model_id = ModelId("triceratops_horridus", "robot")
    path = tmp_path / "hardware.toml"
    path.write_text(
        profile_path(model_id).read_text(encoding="utf-8")
        + """
[[mechanisms.allowables]]
part = "fl_pushrod"
geometry_revision = "fore128-r2/2ef9868a"
load_frame = "rod_axis"
load_kind = "pushrod_force"
unit = "N"
limit = 80
source = "synthetic test, no actual part rating"
verified = true
""",
        encoding="utf-8",
    )
    hardware = load_hardware(path, model_id, 2)
    validate_mechanisms(hardware.mechanisms, robot.model)
    capture = PartCapture(robot, hardware=hardware)
    index = robot.model.actuator("fl_flexion").id
    robot.data.actuator_force[index] = 2.8
    robot.data.actuator_length[index] = 0
    capture.sample(robot)
    rows = capture.rows(2, 0)
    assert [row["part"] for row in rows if row["margin"] is not None] == ["fl_pushrod"]
    assert rows[0]["margin"] == pytest.approx(-0.25)
    assert all(row["margin"] is None for row in capture.rows(3, 0))
    robot.data.actuator_length[index] = np.pi / 2
    capture.sample(robot)
    assert capture.rows(2, 0)[0]["margin"] is None
    assert PartCapture(robot, hardware=None).rows(2, 0) == []


def test_independent_mechanisms_custom_names_dimensions_and_coverage(robot, declared):
    from environments.shared.robot_hardware import hardware_for_env
    from environments.shared.robot_mechanisms import parse_mechanisms, validate_mechanisms

    base = hardware_for_env(robot)
    assert base is not None
    # One hinge without any linkages, on a robot with different part labels.
    hinges = parse_mechanisms(
        {
            "source": "test",
            "geometry_revision": "sample",
            "hinges": [{"joint": "fl_pitch", "bearing": "custom support", "output": "custom shaft"}],
        }
    )
    capture = PartCapture(robot, hardware=replace(base, mechanisms=hinges))
    capture.sample(robot)
    assert [row["part"] for row in capture.rows(2, 0)] == ["custom support", "custom shaft"]
    # One linkage, and no hinge reactions. Vary both the declared and actual crank radius.
    model = robot.model
    link = dict(declared["linkages"][0], crank_m=0.014, bearing="custom bearing", overhang_factor=2.0)
    rod = model.geom(link["pushrod"])
    drive = model.geom(link["drive_crank"])
    output = model.geom(link["output_crank"])
    centre = (drive.pos + output.pos + model.body_pos[output.bodyid.item()]) / 2
    rod.pos[:] = centre + (rod.pos - centre) / 2
    mechanisms = parse_mechanisms({**declared, "hinges": [], "linkages": [link]})
    validate_mechanisms(mechanisms, model)
    capture = PartCapture(robot, hardware=replace(base, mechanisms=mechanisms))
    index = model.actuator("fl_flexion").id
    robot.data.actuator_force[index] = 2.8
    robot.data.actuator_length[index] = 0
    capture.sample(robot)
    rows = {row["part"]: row for row in capture.rows(2, 0)}
    assert len(rows) == 3
    assert rows["fl_pushrod"]["peak_load"] == pytest.approx(200)
    assert rows["custom bearing"]["peak_load"] == pytest.approx(400)
    # Stale configuration must not suppress independent channels or report a false zero.
    with pytest.raises(ValueError, match="geometry"):
        validate_mechanisms(base.mechanisms, model)
    other = PartCapture(robot, hardware=base)
    other.sample(robot)
    rows = {row["part"]: row for row in other.rows(2, 0)}
    assert rows["fl_pushrod"]["coverage"] == "unavailable"
    assert rows["fr_pushrod"]["coverage"] == "estimated"


def test_mechanisms_reject_ill_typed_conflicting_or_stale_bindings(declared):
    from environments.shared.robot_mechanisms import Mechanisms, parse_mechanisms

    assert parse_mechanisms({}) == Mechanisms()
    link, hinge = declared["linkages"][0], declared["hinges"][0]
    limit = dict(
        part="fl_pushrod",
        geometry_revision=GEOMETRY_REVISION,
        load_frame="rod_axis",
        load_kind="pushrod_force",
        unit="N",
        limit=10,
        source="test fixture",
    )
    assert not parse_mechanisms({**declared, "allowables": [limit]}).allowables[0].verified
    for invalid in (
        {"coefficients": 1},
        {"hinges": [], "linkages": []},
        {"source": " "},
        {"hinges": {}},
        {"hinges": ["fl_pitch"]},
        {"hinges": [dict(hinge, extra="unknown")]},
        {"hinges": [hinge, hinge]},
        {"hinges": [dict(hinge, output=link["mount"])]},
        {"linkages": [dict(link, crank_m=np.nan)]},
        {"linkages": [dict(link, mount_offset_m=False)]},
        {"allowables": [limit, limit]},
        {"allowables": [dict(limit, verified=1)]},
        {"allowables": [dict(limit, geometry_revision="older")]},
        {"allowables": [dict(limit, unit="kg")]},
    ):
        with pytest.raises(ValueError):
            parse_mechanisms({**declared, **invalid})


def test_preflight_rejects_mismatched_frames_and_joint_types(robot, declared):
    from environments.shared.robot_mechanisms import parse_mechanisms, validate_mechanisms

    link = declared["linkages"][0]
    for change in (
        {"joint": "unbound"},
        {"joint": "neck_pitch"},
        {"actuator": "fr_flexion"},
        {"mount": "missing_mount"},
        {"pushrod": "fr_pushrod"},
        {"mount_offset_m": 0.08},
    ):
        profile = parse_mechanisms({**declared, "linkages": [{**link, **change}]})
        with pytest.raises(ValueError):
            validate_mechanisms(profile, robot.model)
