"""Check the flat episode and stroke reductions independently of training or rendering."""

import json

import pytest

from examples.nanaimoteuthis_haggarti.motion_metrics import stroke_rows, summarize_motion


def _trace(task, n):
    dt = {"heading": 0.2, "cruise": 0.1, "hold": 0.01}[task]
    return {
        "schema": "swimmer-motion/v1",
        "task": task,
        "decision_s": dt,
        "timestep_s": 0.002 if task == "hold" else 0.004,
        "joints": ["left_flap", "left_pitch", "right_flap", "right_pitch"],
        "failures": [],
        "passed": True,
        "actions": [[0.0] if task == "heading" else [0.0] * 4 for i in range(n)],
        "samples": [
            dict(
                time_s=i * dt,
                forward_m=0.0,
                lateral_m=0.0,
                vertical_m=0.0,
                drift_m=0.0,
                tilt_deg=0.0,
                heading_deg=0.0,
                target_rad=[0.0] * 4,
                position_rad=[0.0] * 4,
                saturation_fraction=[0.0] * 4,
                any_limit_fraction=0.0,
                peak_abs_torque_Nm=[0.0] * 4,
            )
            for i in range(n + 1)
        ],
    }


def test_hold_reports_recovery_without_erasing_failure():
    trace = _trace("hold", 1000)
    assert summarize_motion(trace)["passed"]
    trace["samples"][1].update(vertical_m=0.5, tilt_deg=15, drift_m=5)
    trace["samples"][2].update(vertical_m=-0.55)
    trace["samples"][3].update(tilt_deg=16)
    trace["failures"] = [{"time_s": 0.02, "reason": "depth"}, {"time_s": 0.03, "reason": "tilt"}]
    trace["passed"] = False
    row = summarize_motion(trace)
    assert row["complete"] and not row["passed"] and not row["physics_failure"]
    assert row["first_failure_s"] == 0.02 and row["first_failure"] == "depth"
    assert row["first_tilt_violation_s"] == pytest.approx(0.03) and row["first_drift_violation_s"] is None
    assert row["failures"] == "depth,tilt" and row["peak_vertical_m"] == 0.55
    assert row["in_bounds_fraction"] == pytest.approx(998 / 1000) and row["recovery_s"] == 0.02
    assert "water_vertical_N" not in row


def test_hold_checks_the_first_crossing_and_simultaneous_failure_order():
    trace = _trace("hold", 4)
    trace["samples"][2].update(tilt_deg=16, vertical_m=0.6)
    trace["samples"][3].update(tilt_deg=17)
    trace["passed"] = False
    trace["failures"] = [{"time_s": 0.02, "reason": "depth"}, {"time_s": 0.02, "reason": "tilt"}]
    assert summarize_motion(trace)["first_failure"] == "depth"
    trace["failures"].reverse()
    with pytest.raises(ValueError, match="sampled limit crossings"):
        summarize_motion(trace)
    trace["failures"][0]["time_s"] = 0.03
    with pytest.raises(ValueError, match="sampled limit crossings"):
        summarize_motion(trace)


@pytest.mark.parametrize("completed", [0, 1])
def test_fault_retains_valid_intervals_only(completed):
    trace = _trace("hold", completed)
    trace["actions"].append([1.0] * 4)
    trace["failures"] = [{"reason": "physics_warning", "time_s": completed * 0.01 + 0.002}]
    row = summarize_motion(trace)
    assert row["physics_failure"] and not row["complete"] and not row["passed"]
    assert row["decisions"] == completed
    assert row["mean_abs_action"] == (0.0 if completed else None)
    assert len(stroke_rows(trace)) == completed
    json.dumps(row, allow_nan=False)


def test_hold_alternation_uses_signed_completed_actions_after_settling():
    from examples.shared.swim_saturation import oscillation_metrics

    trace = _trace("hold", 500)
    actions = trace["actions"]
    for i, a in enumerate(actions):
        a[0] = (-1) ** i * (1.0 if i < 400 else 0.5)
    actions.append([1.0] * 4)  # Interrupted before a sample was recorded.
    trace["failures"] = [{"reason": "physics_warning", "time_s": 5.002}]
    assert summarize_motion(trace)["action_alternating_rms"] == pytest.approx(0.5)
    assert oscillation_metrics(actions, 500, settle_s=4)["action_alternating_rms"] == pytest.approx(0.25)
    assert oscillation_metrics(actions, 499, settle_s=4)["action_alternating_rms"] is None


def test_signed_stroke_deltas_limits_and_work_include_last_fragment_exactly_once():
    trace = _trace("hold", 201)
    trace["forces"] = {"weight_N": 100, "buoyancy_N": 99}
    for i, sample in enumerate(trace["samples"][1:], 1):
        sample.update(
            forward_m=-0.1 * i,
            lateral_m=0.01 * i,
            water_forward_N=-3.0,
            water_vertical_N=1.0 if i <= 200 else 202.0,
            acceleration_reaction_vertical_N=0.25,
            acceleration_reaction_forward_N=0.5,
            actuator_work_J=-0.5,
            positive_actuator_work_J=1.5,
        )
    trace["actions"][-1] = [0, 0, -1, 0]
    trace["samples"][-1].update(
        target_rad=[0, 0, -0.9, 0],
        position_rad=[0, 0, -0.7, 0],
        any_limit_fraction=0.6,
        saturation_fraction=[0, 0, 0.6, 0],
        peak_abs_torque_Nm=[10, 0, 1800, 0],
    )
    row = summarize_motion(trace)
    assert not row["complete"] and not row["passed"]
    assert row["right_flap_force_cap_share"] == pytest.approx(0.6 / 201)
    assert row["net_vertical_N"] == 1.0 and row["water_forward_N"] == -3.0
    assert row["positive_actuator_power_W"] == pytest.approx(150.0)
    first, last = stroke_rows(trace)
    assert first["complete_stroke"] and not last["complete_stroke"]
    assert first["end_s"] == last["start_s"] == 2.0 and last["end_s"] == pytest.approx(2.01)
    assert first["forward_m"] == -20.0 and last["lateral_m"] == pytest.approx(0.01)
    assert first["positive_actuator_work_J"] + last["positive_actuator_work_J"] == row["positive_actuator_work_J"]
    assert first["actuator_work_J"] == -100 and last["actuator_work_J"] == -0.5
    assert first["right_flap_force_cap_share"] == 0 and last["right_flap_force_cap_share"] == 0.6
    assert last["action_bound_fraction"] == 0.25 and last["right_flap_mean_abs_action"] == 1
    assert last["right_flap_target_mae_rad"] == pytest.approx(0.2)
    assert last["right_flap_peak_abs_torque_Nm"] == 1800
    json.dumps([row, first, last], allow_nan=False)


def test_cruise_uses_only_the_whole_speed_window():
    trace = _trace("cruise", 400)
    trace["target_speed_m_s"] = 0.27
    trace["samples"][100]["forward_m"] = 2.0
    trace["samples"][400]["forward_m"] = 9.5
    trace["actions"] = [[0, 0, 1, 0, -1, 0, 0, 0]] * 400
    row = summarize_motion(trace)
    assert row["speed_10_40_m_s"] == 0.25 and row["speed_error_m_s"] == pytest.approx(-0.02)
    assert row["right_flap_mean_abs_action"] == 1
    trace["samples"].pop()
    assert "speed_10_40_m_s" not in summarize_motion(trace)


def test_cruise_stroke_diagnostics_do_not_regrade_the_10_to_40_second_mean():
    trace = _trace("cruise", 400)
    trace["target_speed_m_s"] = 0.27
    # The faster seventh stroke cancels the slower sixth one in the judged average.
    speeds = [0.27] * 5 + [0.24, 0.30] + [0.27] * 13
    for i, sample in enumerate(trace["samples"][1:]):
        sample["forward_m"] = trace["samples"][i]["forward_m"] + speeds[i // 20] * 0.1
    row = summarize_motion(trace)
    assert row["passed"] and row["speed_error_m_s"] == pytest.approx(0.0)
    assert row["speed_in_tolerance_fraction"] == 18 / 20 and row["speed_settling_s"] == 14.0
    strokes = stroke_rows(trace)
    assert strokes[5]["speed_error_m_s"] == pytest.approx(-0.03)
    assert not strokes[6]["speed_in_tolerance"] and strokes[7]["speed_in_tolerance"]
    trace["samples"].pop()
    partial = summarize_motion(trace)
    assert partial["speed_in_tolerance_fraction"] == 17 / 19 and partial["speed_settling_s"] is None
    assert "speed_error_m_s" not in stroke_rows(trace)[-1]


def test_heading_wrap_settling_and_final_second_scores_are_distinct():
    trace = _trace("heading", 60)
    trace.update(target_heading_deg=-179.8, phase="policy")
    for i, sample in enumerate(trace["samples"]):
        sample["heading_deg"] = 179.8 if i < 55 else -179.8
    row = summarize_motion(trace)
    assert row["controller"] == "policy" and "left_flap_mean_abs_action" not in row
    assert row["heading_mae_deg"] == pytest.approx(54 * 0.4 / 60)
    assert row["yaw_rate_abs_mean_deg_s"] == pytest.approx(0.4 / 12)
    assert row["heading_in_tolerance_fraction"] == pytest.approx(59 / 60)
    assert row["heading_settling_s"] == pytest.approx(11.0)
    assert row["final_heading_mae_deg"] == row["final_yaw_rate_abs_mean_deg_s"] == 0
    assert len(stroke_rows(trace)) == 6
    trace["samples"][-1]["heading_deg"] = -179.6
    row = summarize_motion(trace)
    assert row["heading_settling_s"] is None and row["final_yaw_rate_abs_mean_deg_s"] == pytest.approx(0.2)
