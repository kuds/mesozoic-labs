"""Drive measurements use the physics clock, including the final partial block."""

from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.gait.robot_health import StreamingLoads, drive_names, evaluation_rows

NAMES = ("pitch", "roll")
LIMITS = np.array([[-4.0, 10.0], [-2.0, 2.0]])


def _trace(force, frame_skip=4):
    force = np.array(force, dtype=float).reshape(-1, frame_skip, 2)
    return SimpleNamespace(
        dt=0.001 * frame_skip,
        frame_skip=frame_skip,
        actuator_force_limits=LIMITS.copy(),
        actuator_force_substep=force,
        actuator_velocity_substep=-np.arange(force.size).reshape(force.shape),
    )


def test_substep_pulses_asymmetric_caps_and_window_boundaries():
    trace = _trace([(0, 0), (-4, 2), (5, 0), (9.9, 0), (10, 0), (10, 0), (0, 0), (0, -2)])
    pitch, roll = evaluation_rows(trace, NAMES, settle_steps=1)
    assert pitch["actuator"] == "pitch"
    assert pitch["effective_lower_nm"] == -4.0
    assert pitch["effective_upper_nm"] == 10.0
    assert pitch["duration_s"] == 0.008
    assert pitch["peak_nm"] == 10
    assert pitch["peak_time_s"] == 0.004  # first equal maximum
    assert pitch["speed_at_peak_rad_s"] == 8
    assert pitch["rms_nm"] == pytest.approx(np.sqrt((16 + 25 + 9.9**2 + 200) / 8))
    assert pitch["peak_fraction"] == 1.0
    assert pitch["near_limit_events"] == 2
    assert pitch["first_near_limit_s"] == 0.001
    assert pitch["near_limit_ms"] == 4
    assert pitch["longest_near_limit_ms"] == 3
    assert pitch["startup_peak_nm"] == 9.9
    assert pitch["startup_peak_fraction"] == 1.0  # the smaller, negative peak hit its cap
    assert pitch["startup_longest_near_limit_ms"] == 1
    assert pitch["settled_longest_near_limit_ms"] == 2
    assert pitch["settled_first_near_limit_s"] == 0.004
    assert pitch["any_near_limit_ms"] == roll["any_near_limit_ms"] == 5
    assert roll["near_limit_ms"] == 2
    assert roll["settled_peak_time_s"] == 0.007
    assert roll["settled_any_near_limit_ms"] == 3


def test_early_end_and_unavailable_measurements_are_distinct_from_no_hits():
    trace = _trace([(1, 1)] * 4)
    trace.actuator_force_limits[1] = np.nan
    trace.actuator_velocity_substep = None
    pitch, roll = evaluation_rows(trace, NAMES, settle_steps=2)
    assert pitch["peak_fraction"] == 0.1
    assert pitch["near_limit_ms"] == pitch["any_near_limit_ms"] == 0
    assert pitch["first_near_limit_s"] is pitch["speed_at_peak_rad_s"] is None
    assert pitch["startup_peak_nm"] == pitch["peak_nm"] == 1
    assert pitch["settled_peak_nm"] is pitch["settled_duration_s"] is None
    assert roll["peak_nm"] == 1
    assert roll["effective_upper_nm"] is roll["peak_fraction"] is roll["near_limit_ms"] is None
    trace.actuator_force_limits = None
    pitch, _ = evaluation_rows(trace, NAMES, settle_steps=0)
    assert pitch["any_near_limit_ms"] is pitch["startup_near_limit_ms"] is None
    assert pitch["settled_rms_nm"] == 1.0
    trace.actuator_force_substep = None
    pitch, _ = evaluation_rows(trace, NAMES, settle_steps=0)
    assert pitch["peak_nm"] is pitch["near_limit_ms"] is pitch["duration_s"] is None


def test_invalid_sample_does_not_report_zero_exposure():
    trace = _trace([(np.nan, 0)] * 4)
    pitch, roll = evaluation_rows(trace, NAMES, settle_steps=0)
    assert pitch["peak_nm"] is pitch["near_limit_ms"] is roll["any_near_limit_ms"] is None
    assert roll["peak_nm"] == roll["near_limit_ms"] == 0


@pytest.fixture
def model():
    mujoco = pytest.importorskip("mujoco")
    return mujoco.MjModel.from_xml_string(
        """<mujoco>
        <option timestep=".001"/>
        <worldbody><body><joint name="a"/><joint name="b" axis="0 1 0"/><geom size=".1"/></body></worldbody>
        <actuator>
          <motor name="pitch" joint="a" forcerange="-4 10"/>
          <motor name="roll" joint="b" forcerange="-2 2"/>
        </actuator>
        </mujoco>"""
    )


def test_unsupported_transmissions_do_not_claim_joint_torque(model):
    import mujoco

    assert drive_names(model) == NAMES
    model.actuator_gear[0, 0] = 2
    with pytest.raises(ValueError, match="pitch"):
        drive_names(model)
    model.actuator_gear[0, 0] = 1
    model.jnt_type[1] = mujoco.mjtJoint.mjJNT_SLIDE
    with pytest.raises(ValueError, match="roll"):
        drive_names(model)


def test_streaming_matches_batch_across_blocks_and_with_an_automatic_reset(model):
    import mujoco

    data = mujoco.MjData(model)
    stream = StreamingLoads(model)
    assert stream.rows()[0]["duration_s"] is None
    block = stream._BLOCK
    force = np.random.default_rng(42).uniform(-1, 1, (4 * block + 4, 2))
    force[block - 1 : 2 * block + 2, 0] = -4.0
    force[block - 1, 1] = force[2 * block, 1] = 2.0  # separated by an entire empty block
    force[-1] = (10, -2)
    trace = _trace(force)
    for f, v in zip(force, trace.actuator_velocity_substep.reshape(force.shape)):
        data.actuator_force[:] = f
        data.actuator_velocity[:] = v
        stream.sample(data)
    model.actuator_forcerange[:] *= 0.85
    data.actuator_force[:] = 0
    rows = stream.rows()
    assert rows == stream.rows()
    assert rows[0]["longest_near_limit_ms"] == block + 3
    assert rows[0]["near_limit_events"] == 2
    assert rows[1]["near_limit_events"] == 3
    assert rows[0]["peak_time_s"] == (len(force) - 1) * 0.001
    for actual, expected in zip(rows, evaluation_rows(trace, NAMES, settle_steps=1)):
        assert actual == pytest.approx(
            {k: v for k, v in expected.items() if not k.startswith(("startup_", "settled_"))}
        )


def test_rolling_loads_have_complete_windows_and_stationary_preload_is_not_work(model):
    import mujoco

    data = mujoco.MjData(model)
    stream = StreamingLoads(model)
    force = np.full((6500, 2), 2.0)
    force[997:1029, 0] = -4
    force[5400:5480, 0] = 8
    for step, pair in enumerate(force):
        data.actuator_force[:] = pair
        stream.sample(data)
        if step in (998, 999, 4998, 4999):
            row = stream.rows()[0]
            assert (row["rolling_1s_rms_nm"] is not None) == (step >= 999)
            assert (row["rolling_5s_rms_nm"] is not None) == (step >= 4999)
    trace = _trace(force)
    trace.actuator_velocity_substep.fill(0)
    batch = evaluation_rows(trace, NAMES, settle_steps=300)
    for i, row in enumerate(stream.rows()):
        assert row["work_j"] == 0
        assert row["torque_squared_n2m2s"] == pytest.approx((force[:, i] ** 2).sum() / 1000)
        for seconds in (1, 5):
            key = f"rolling_{seconds}s_rms_nm"
            windows = np.lib.stride_tricks.sliding_window_view(force[:, i] ** 2, 1000 * seconds)
            expected = np.sqrt(windows.mean(axis=1).max())
            assert row[key] == pytest.approx(expected)
            assert batch[i][key] == pytest.approx(expected)
        assert batch[i]["startup_rolling_5s_rms_nm"] is None
        assert batch[i]["settled_rolling_5s_rms_nm"] is not None
    assert len(stream._window._prefix) <= 5000
