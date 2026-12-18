"""Command fixtures at the plant's control rate, from world velocities to the scored chart."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from environments.shared import direction_commands as commands
from environments.shared.command_tracking_panel import CommandPanelPlan
from environments.shared.config import load_stage_config
from environments.shared.curriculum import command_tracking_gate as gate
from environments.shared.curriculum.command_tracking_evidence import read_command_tracking_panel
from environments.shared.model_id import ModelId
from environments.shared.reporting import command_tracking_report as reports
from environments.shared.reporting import command_tracking_trace as traces
from environments.shared.species_registry import env_class
from environments.shared.visualization import plot_command_tracking


def _check_integrated_heading(env):
    """Recompute both endpoints from integrated poses, independent of the simulator's cached rotation."""
    env.reset(seed=3042)
    scratch = mujoco.MjData(env.model)

    def heading():
        scratch.qpos[:] = env.data.qpos
        mujoco.mj_kinematics(env.model, scratch)
        forward = scratch.xmat[env._root_body_id].reshape(3, 3)[:, 0]
        return math.atan2(forward[1], forward[0])

    before = heading()
    for i in range(3):
        *_, info = env.step(np.linspace(-0.15, 0.15, env.model.nu, dtype=np.float32))
        after = heading()
        assert env.data.time == pytest.approx((i + 1) * env.dt)
        assert info["command_time_s"] == pytest.approx(i * env.dt)
        assert info["actual_heading"] == pytest.approx(after, abs=1e-10)
        assert info["actual_yaw_rate"] == pytest.approx(math.remainder(after - before, math.tau) / env.dt)
        assert info["actual_speed"] == pytest.approx(np.linalg.norm(env.data.qvel[:2]))
        before = after


def _script(cmd, measurement, dt, times, start, seed):
    """Follow starts with a stop, slips for one second and then receives a turn. Both tasks finish in reverse."""
    controller = commands.DirectionCommandController(cmd)
    controller.reset(np.random.default_rng(seed), 0.5)
    controller.set_target(0.5 if start else 0.603, 0.0 if start else cmd.cruise_speed)
    window = commands.TrackingWindow(round(cmd.tracking_window_s / dt))
    tolerances = dict(measurement.tolerances)
    moving = times > start
    angles = 0.5 + 0.12 * np.clip(times - start, 0, 1)
    rates = np.diff(angles, prepend=0.5) / dt
    along = np.where(moving, np.where(times <= times[-1] - 1.5, 1.0, -0.5), 0.0)
    along[(~moving) & (times > 1) & (times <= 2)] = 0.15
    sway = moving * np.where(np.arange(len(times)) % 2, 0.15, -0.15)
    # Rotate desired-frame components into the world, then feed the real heading-frame tracker.
    world = cmd.cruise_speed * (along + 1j * sway) * np.exp(0.603j)
    rows = []
    for i, time in enumerate(times):
        if start and i == round(start / dt):
            controller.set_target(0.603, cmd.cruise_speed, time_s=start)
        state = controller.update(i * dt, angles[i - 1] if i else 0.5)
        velocity = np.array([world[i].real, world[i].imag])
        metrics = commands.tracking_metrics(state, velocity, rates[i], current_heading=angles[i], **tolerances)
        means = window.push(commands.tracking_window_sample({**state.as_info(), **metrics}))
        row = {**state.as_info(), **commands.windowed_tracking_metrics(metrics, means, **tolerances)}
        row.update(
            step=i + 1,
            time_s=time,
            reward=0.25,
            truncated=i + 1 == len(times),
            heading_error_rad=state.desired_heading - angles[i] if state.heading_active else 0.0,
        )
        rows.append(row)
    # The external command at reset supersedes the controller's random initial draw.
    return rows, controller.events[1:], world, angles, rates


def _expected(cmd, dt, times, start, world, angles, rates):
    """Independent boxcar by convolution. The moving window includes preceding stop samples."""
    moving = times > start
    width = round(cmd.tracking_window_s / dt)

    def score(signal):
        total = np.convolve(signal, np.ones(width))[: len(times)]
        return np.where(moving, total / np.minimum(np.arange(1, len(times) + 1), width), signal)

    requested = moving * cmd.cruise_speed
    # The adapter sees the start pose. The measurement uses the end pose.
    offset = 0.603 - np.r_[0.5, angles[:-1]]
    command_x = (requested * np.cos(offset)).astype(np.float32)
    command_yaw = (moving * offset * cmd.yaw_gain).astype(np.float32)
    body = world * np.exp(-1j * angles)
    scored = score(body)
    # The shipped commands use 0.2 and 0.1 m/s at the 1.5 m/s reference scale.
    limit = np.where(moving, 0.2, 0.1) * cmd.speed_scale / 1.5
    velocity_error = abs(scored - score(command_x))
    yaw_error = abs(score(rates) - score(command_yaw))
    speed_error = abs(abs(scored) - score(requested))
    moving_ok = (velocity_error <= limit) & (speed_error <= limit) & (yaw_error <= cmd.tracking_yaw_rate_tolerance)
    moving_ok &= abs(0.603 - angles) <= cmd.tracking_heading_tolerance
    stopped_ok = (abs(world) <= limit) & (abs(rates) <= cmd.tracking_stop_yaw_rate_tolerance)
    return {
        "time_s": times,
        "command_event_start_s": np.where(moving, start, 0),
        "desired_speed": requested,
        "command_yaw_rate": command_yaw,
        "actual_speed": abs(world),
        "actual_yaw_rate": rates,
        "heading_error_rad": moving * (0.603 - angles),
        "speed_along_heading_mps": (world * np.exp(-1j * np.where(moving, 0.603, 0.5))).real,
        "scored_desired_speed_mps": score(requested),
        "scored_actual_speed_mps": abs(scored),
        "scored_actual_yaw_rate_rad_s": score(rates),
        "velocity_error_mps": velocity_error,
        "yaw_rate_error_rad_s": yaw_error,
        "requested_speed_error_mps": speed_error,
        "speed_tolerance_mps": limit,
        "tracking_window_s": moving * cmd.tracking_window_s,
        "stand_hold_sample": (~moving) & (times > 1),
        "in_tolerance": np.where(moving, moving_ok, stopped_ok),
    }


def _check_chart(figure, expected, window):
    speed, yaw, heading = figure.axes[:3]
    times, request = expected["time_s"], expected["desired_speed"]
    moving = request > 0

    def line(axis, label, values, x=times):
        artist = next(item for item in axis.lines if item.get_label() == label)
        np.testing.assert_allclose(artist.get_xdata(), x)
        np.testing.assert_allclose(artist.get_ydata(), values, atol=1e-10)

    edges = np.column_stack((np.r_[0, times[:-1]], times)).ravel()
    line(speed, "request per step", request.repeat(2), edges)
    line(yaw, "request per step", expected["command_yaw_rate"].repeat(2), edges)
    line(speed, "planar speed per step", expected["actual_speed"])
    line(yaw, "yaw rate per step", expected["actual_yaw_rate"])
    band = speed.collections[0].get_paths()[0]
    # Sample the upper edge of the speed band at reset, restart and steady cruise.
    first = np.argmax(moving)
    for i in (0, max(0, first - 1), first, len(times) - 1):
        x = times[i] - times[0] / 2
        top = expected["scored_desired_speed_mps"][i] + expected["speed_tolerance_mps"][i]
        assert band.contains_point((x, top - 1e-5)) and not band.contains_point((x, top + 1e-5))
    for axis, label, key in (
        (speed, "planar speed", "scored_actual_speed_mps"),
        (yaw, "yaw rate", "scored_actual_yaw_rate_rad_s"),
    ):
        line(axis, f"{label} scored over {window:g} s", np.where(moving, expected[key], np.nan))
    line(
        heading, "requested minus actual per step", np.where(moving, np.degrees(expected["heading_error_rad"]), np.nan)
    )
    assert "Panel episode passed" in speed.get_title()


def check_command(model: ModelId, stage: str, tmp_path: Path) -> None:
    config = load_stage_config(model, stage)
    cmd = config["env_kwargs"]["command_config"]
    curriculum = config["curriculum_kwargs"]
    bars = gate.thresholds_from_curriculum(curriculum)
    measurement = gate.panel_measurement(cmd, bars)
    with env_class(model)(**config["env_kwargs"]) as env:
        _check_integrated_heading(env)
        dt, horizon = env.dt, env.max_episode_steps
    times = np.arange(1, horizon + 1) * dt
    follow = stage == "follow_direction"
    start, seed = (5.0, 3052) if follow else (0.0, 3042)
    rows, events, world, angles, rates = _script(cmd, measurement, dt, times, start, seed)
    expected = _expected(cmd, dt, times, start, world, angles, rates)
    flags = expected["in_tolerance"]
    np.testing.assert_array_equal([row["tracking_in_tolerance"] for row in rows], flags)
    assert flags.any() and not flags.all()
    # Hold gait constant at passing values to isolate the command criteria.
    gait = {metric: float(direction == "min") for _, metric, direction in gate.GAIT_CRITERIA}
    episode = gate.reduce_command_episode(
        rows,
        episode=0,
        seed=seed,
        dt=dt,
        horizon=horizon,
        planned_events=events,
        initial_heading=0.5,
        measurement=measurement,
        gait_metrics={**gait, "limbs": bars.gait.limbs, "min_limb_duty": 0.5, "lead_swaps_per_stride": 2.0},
    )
    assert episode.tracking_fraction == pytest.approx(flags.mean())
    assert episode.longest_stop_s == pytest.approx(1.5)
    measured = times > max(start, 2)
    ratio = expected["speed_along_heading_mps"][measured].mean() / cmd.cruise_speed
    assert episode.speed_ratio == pytest.approx(ratio)
    if follow:
        assert episode.stand_hold_fraction == pytest.approx(0.75)
        assert episode.settled_stops == episode.settled_turns == 1
        key = "min_follow_tracking_fraction"
    else:
        after = times >= 1 + 0.103 / cmd.yaw_rate_max + cmd.tracking_window_s
        assert episode.tracking_fraction_after_settle == pytest.approx(flags[after].mean())
        key = "min_cruise_tracking_fraction"
    for fraction, reasons in ((curriculum[key], []), (math.nextafter(curriculum[key], 0), [key])):
        if follow:
            boundary = replace(episode, tracking_fraction=fraction)
        else:
            boundary = replace(episode, tracking_fraction_after_settle=fraction)
        result = gate.evaluate_command_tracking_gate([boundary], bars, command_config=cmd)
        assert [reason.split(":")[0] for reason in result.episode_reasons[0]] == reasons

    report = reports.assemble_command_tracking_report(
        model,
        stage,
        curriculum=curriculum,
        command_config=cmd,
        plan=CommandPanelPlan(bars.profile, seed, (seed,), (episode.family,), 1),
        episodes=[episode],
        measurement=measurement,
        horizon=horizon,
        control_dt=dt,
        policy="scripted",
        normalization={},
        handoff={"checkpoint_sha256": "a" * 64},
        task_sha256=None,
        plant_identity=None,
        checkpoint_plant_validated=None,
    )
    paths = reports.write_command_tracking_report(tmp_path, report)
    saved = json.loads(paths["command_tracking_report_json"].read_text(encoding="utf-8"))
    panel = read_command_tracking_panel(paths["command_tracking_panel_csv"])
    # One successful episode cannot qualify a panel.
    assert not saved["passed"] and panel.policy_success == (True,)
    summary = saved["summary"]["all"]
    assert summary["tracking_fraction"]["mean"] == pytest.approx(flags.mean())
    assert summary["speed_ratio"]["mean"] == pytest.approx(ratio)
    assert panel.policy[0].tracking_fraction == pytest.approx(flags.mean())
    if follow:
        assert summary["stand_hold_fraction"]["mean"] == panel.policy[0].stand_hold_fraction == 0.75
    else:
        assert summary["tracking_fraction_after_settle"]["mean"] == pytest.approx(flags[after].mean())
        assert panel.policy[0].tracking_fraction_after_settle == pytest.approx(flags[after].mean())
    trace = traces.trace_rows([episode], [rows], measurement, report=saved)
    recorded = traces.read_command_tracking_trace(traces.write_command_tracking_trace(tmp_path, trace))
    assert recorded and all(row["record_matches_report"] for row in recorded)
    for name, values in expected.items():
        np.testing.assert_allclose([row[name] for row in recorded], values, atol=1e-10, err_msg=name)
    _check_chart(plot_command_tracking(tmp_path, model_id=model), expected, cmd.tracking_window_s)
