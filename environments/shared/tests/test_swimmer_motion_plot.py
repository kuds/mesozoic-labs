"""Check the diagnostic figure labels against the actual decision windows, without a display."""

import pytest

from examples.nanaimoteuthis_haggarti.motion_plot import plot_motion


@pytest.mark.parametrize("task", ["hold", "cruise", "heading"])
def test_motion_plot(tmp_path, task):
    matplotlib = pytest.importorskip("matplotlib")
    trace = dict(task=task, seed=None, timestep_s=0.004, target_speed_m_s=0.27, target_heading_deg=0.0, failures=[])
    count, dt = {"heading": (60, 0.2), "cruise": (400, 0.1), "hold": (1000, 0.01)}[task]
    trace["decision_s"] = dt
    trace["samples"] = [
        dict(
            time_s=i * dt,
            drift_m=0.0,
            vertical_m=0.0,
            tilt_deg=1.0,
            heading_deg=0.3 if i > 55 else 1.8,
            forward_m=max(0, i * dt - 10) * 0.27,
            forward_speed_m_s=0.27 if i * dt > 10 else 0.0,
            target_rad=[0.0] * 4,
            position_rad=[0.1] * 4,
            saturation_fraction=[0.5] * 4,
        )
        for i in range(count + 1)
    ]
    if task == "cruise":
        trace["source_timestep_s"] = 0.004
    if task == "hold":
        trace["timestep_s"] = 0.002
        trace["controller"] = "zero"
        trace["partial"] = True
        trace["passed"] = False
    traces = [trace]
    if task != "heading":
        # A physics failure can stop the second run before its first decision.
        event = {"reason": "physics_warning", "time_s": 0.001}
        traces.append(dict(trace, timestep_s=0.001, samples=trace["samples"][:1], failures=[event]))
    path = tmp_path / "diagnostics.svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        plot_motion(traces, path)
    svg = path.read_text(encoding="utf-8")
    assert "Right pitch" in svg
    if task == "hold":
        assert "Partial" in svg and "Passed" not in svg
    else:
        assert "Passed" in svg
    if task == "heading":
        assert "mean |error| 0.300" in svg
    else:
        assert "physics warning at 0.001 s" in svg
        assert ("mean 0.270" if task == "cruise" else "limit 5 m") in svg
        if task == "cruise":
            assert "Fixed fin targets from 4 ms" in svg
        if task == "hold":
            assert "Neutral fins" in svg


def test_force_plot_includes_short_last_stroke(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    traces = []
    with FinHoldEnv(on_episode=traces.append, record_forces=True) as env:
        env.reset(seed=9001)
        env.step([0.1, 0.0, 0.5, 0.0])
        env.data.warning.number[0] = 1
        env.step([0.0] * 4)
    path = tmp_path / "forces.svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        plot_motion(traces, path)
    svg = path.read_text()
    assert "excess weight 13.94 N" in svg and "Positive actuator power (W)" in svg
