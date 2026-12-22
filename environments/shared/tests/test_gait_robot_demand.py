"""Separate command clipping from physics-step servo demand and delivered torque."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.gait.robot_demand import DemandCapture


@pytest.fixture
def servo():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        """<mujoco>
        <option timestep=".001"/>
        <worldbody><body><joint name="hinge"/><geom size=".1"/></body></worldbody>
        <actuator><position name="left_knee_act" joint="hinge" kp="20" kv="1"
                            ctrlrange="-.5 .5" forcerange="-2 10"/></actuator>
        <keyframe><key name="home" qpos=".125" ctrl=".25"/></keyframe>
        </mujoco>"""
    )
    return SimpleNamespace(model=model, data=mujoco.MjData(model), actuation_delay_steps=0)


def _measure(servo, targets, *, position=0.0, actions=None):
    import mujoco

    probe = DemandCapture(servo, limbs={"left_knee_act": "l"})
    force, speed = [], []
    for target in targets:
        servo.data.ctrl[:] = target
        servo.data.qpos[:] = position
        servo.data.qvel[:] = 0
        mujoco.mj_step(servo.model, servo.data)
        probe.sample(servo)
        force.append(servo.data.actuator_force.copy())
        speed.append(servo.data.actuator_velocity.copy())
    for action in actions or [None]:
        probe.end_step(action)
    steps = len(actions) if actions else 1
    trace = SimpleNamespace(
        actuator_force_substep=np.array(force).reshape(steps, -1, 1),
        actuator_velocity_substep=np.array(speed).reshape(steps, -1, 1),
    )
    return probe, trace


@pytest.mark.parametrize("cap,reserve", [(10, 0.75), (2.5, 0), (2, -0.25)])
def test_preloaded_stationary_drive_and_signed_headroom(servo, cap, reserve):
    servo.model.actuator_forcerange[0, 1] = cap
    probe, trace = _measure(servo, [0.25], position=0.125)
    # The live environment could already hold another randomization draw.
    servo.model.actuator_forcerange[0, 1] = 11
    (row,) = probe.rows(trace)
    assert row["demand_coverage"] == "verified"
    assert row["home_preload_rad"] == row["tracking_peak_error_rad"] == 0.125
    assert row["demand_peak_nm"] == 2.5
    assert row["demand_peak_velocity_rad_s"] == 0
    assert row["simulation_headroom"] == reserve
    assert row["demand_peak_delivered_nm"] == min(2.5, cap)
    assert row["demand_clipped_ms"] == (1 if reserve < 0 else 0)
    assert row["action_clipped_fraction"] is None


def test_action_target_and_force_clips_are_different(servo):
    probe, trace = _measure(servo, [0, 0.5, 1, -0.25], actions=[[1.0], [-2.0]])
    trace.labels = ("r", "l")
    trace.leg_floor_substep = np.arange(8).reshape(2, 2, 2)
    trace.leg_slip_speed = trace.leg_floor_substep * 0.01
    (row,) = probe.rows(trace)
    assert row["action_bound_fraction"] == 1
    assert row["action_clipped_fraction"] == 0.5
    assert row["target_bound_fraction"] == 0.5
    assert row["target_clipped_fraction"] == 0.25
    assert row["demand_peak_nm"] == 10
    assert row["demand_peak_time_s"] == 0.001
    assert row["demand_peak_target_rad"] == 0.5
    # The smaller negative demand exceeds the weaker negative limit.
    assert row["demand_peak_fraction"] == 2.5
    assert row["simulation_headroom"] == -1.5
    assert row["demand_clipped_ms"] == 1
    assert row["tracking_peak_load_n"] == 3
    assert row["tracking_peak_slip_mps"] == 0.03
    assert json.dumps(row, allow_nan=False)


def test_unsupported_missing_and_inconsistent_channels_never_imply_reserve(servo):
    servo.model.actuator_gear[0, 0] = 2
    probe, trace = _measure(servo, [0.05])
    assert probe.rows(trace)[0]["demand_coverage"] == "unsupported"
    servo.model.actuator_gear[0, 0] = 1
    servo.model.actuator_forcelimited[0] = False
    probe, trace = _measure(servo, [0.05])
    (row,) = probe.rows(trace)
    assert row["demand_peak_nm"] == 1 and row["simulation_headroom"] is None
    trace.actuator_force_substep += 1
    (row,) = probe.rows(trace)
    assert row["demand_coverage"] == "law_mismatch"
    assert row["law_max_error_nm"] == 1
    assert row["demand_peak_nm"] is row["simulation_headroom"] is None
    trace.actuator_velocity_substep = None
    assert probe.rows(trace)[0]["demand_coverage"] == "unavailable"


def test_live_guide_gain_and_delayed_target_are_used_before_reset():
    pytest.importorskip("mujoco")
    from environments.shared.config import load_stage_config
    from environments.shared.gait.morphology import Morphology
    from environments.shared.gait.recorder import SubstepContactRecorder
    from environments.shared.model_id import ModelId
    from environments.shared.species_registry import env_class

    model_id = ModelId("triceratops_horridus", "robot")
    kwargs = load_stage_config(model_id, "locomote")["env_kwargs"]
    with env_class(model_id)(**kwargs) as env:
        env.set_training_rollouts(False)
        recorder = SubstepContactRecorder(env, Morphology.from_env(env, model_id), balance=True)
        live = []

        def sample():
            data = env.data
            live.append(
                (data.ctrl[0], data.actuator_length[0], data.actuator_velocity[0], env.model.actuator_gainprm[0, 0])
            )

        env._substep_probe_hook = sample
        with recorder.record_robot_loads():
            env.reset(seed=3042)
            gain = env.model.actuator_gainprm[0, 0]
            delay = env.actuation_delay_steps
            action = env.initial_action_bias(kwargs)
            action[0] = 0.5
            env.step(action)
            recorder.end_step(action)
            assert env.model.actuator_gainprm[0, 0] == gain
            action[1::3] *= 0.5
            env.step(action)
            recorder.end_step(action)
            env.reset(seed=3043)
            trace = recorder.end_episode()
        target, position, velocity, kp = np.array(live).T
        assert 0 < delay < env.frame_skip
        assert np.all(target[:delay] == 0)
        assert target[delay] > 0
        # The walk eases in, so the live gain rises above the episode's draw from one step to the next.
        assert kp[-1] > kp[0] > gain
        expected = kp * (target - position) - 5 * velocity
        peak = int(np.argmax(abs(expected)))
        rows = trace.robot_loads["demand"].rows(trace)
        assert len(rows) == 12
        assert all(r["demand_coverage"] == "verified" for r in rows)
        row = rows[0]
        assert row["demand_peak_signed_nm"] == pytest.approx(expected[peak])
        assert row["demand_peak_target_rad"] == target[peak]
        assert row["demand_peak_gain_nm_rad"] == kp[peak]
        assert row["delay_steps"] == delay
        assert row["tracking_peak_foot"] == "fl"
        assert row["tracking_peak_load_n"] >= 0
        assert json.dumps(rows, allow_nan=False)
