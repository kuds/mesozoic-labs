"""Exercise both live swimmer judges and their saved reports on prescribed poses and substep loads."""

from __future__ import annotations

import csv
import json
from functools import partial
from itertools import cycle
from math import cos, radians, sin
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from environments.shared.model_id import ModelId
from environments.shared.swimmer_config import FIN
from examples.nanaimoteuthis_haggarti import report_plot
from examples.nanaimoteuthis_haggarti.evaluate_hold import evaluate_pair, summarize_pairs
from examples.shared import swim_report
from examples.shared.marine_plant import current_plant
from examples.shared.train_marine import Task


def _path(task: Task, phase: str, ms: int):
    """One passing policy, a 1 ms miss followed by a hard stop, and two early neutral stops."""
    depth, drift, cruise = (0.5, 5.0, 0.2) if task.species == FIN else (0.05, 0.2, 0.03)
    n = 1000 if task.behavior == "hold" else 4000
    if phase == "zero":
        n = 20
    elif ms == 1:
        n = min(n, 1020)
    t = np.arange(n + 1) / 100
    angle = radians(10 if task.behavior == "follow_direction" else 0)
    moving = task.behavior in ("locomote", "follow_direction")
    # Travel on the reset bearing, two degrees to the right of the commanded bearing.
    options = dict(target_speed_m_s=cruise, target_heading_deg=2) if moving else {}
    if angle:
        options["target_elevation_deg"] = 10
    forward = cruise * cos(angle) * (t + 0.1 * np.sin(t)) if moving else drift * np.sin(t) / 4
    z = cruise * sin(angle) * t if moving else depth * np.sin(t) / 4
    if task.behavior == "recover":
        z[201:1000] = 1.5 * depth  # Outside limits for the entire open grace interval (2, 10).
    if phase == "zero":
        z[-1] -= 5 * depth
    elif ms == 1:
        z[1000] -= 1.25 * depth
        z[-1] -= 5 * depth
    return options, t, forward, z


class _Playback:
    """Replace only the expensive fluid solver. Both recorders see every integration step."""

    def __init__(self, dt, forward, z, force):
        self.dt, self.forward_m, self.z, self.force = dt, forward, z, force
        self.width = round(0.01 / dt)
        self.count = 0

    def forward(self, data):
        mujoco.mj_kinematics(data.model, data)
        mujoco.mj_comPos(data.model, data)
        if self.count == 0:
            self.origin = data.qpos[:3].copy()
            axis = data.body("mantle").xmat[[0, 3]]
            self.bearing = axis / np.linalg.norm(axis)
            data.qfrc_fluid[2] = 0.125

    def step(self, data):
        i, j = divmod(self.count, self.width)
        self.count += 1
        data.time = self.count * self.dt
        # Two substeps at the limit every other decision. Negative work must not cancel positive work.
        pulse = i % 2 == 0 and j < 2
        data.actuator_force[0] = self.force if pulse else self.force / 2
        data.actuator_velocity[0] = (2 if pulse else -2) / self.force
        if j == self.width - 1:
            data.qpos[:2] = self.origin[:2] + self.forward_m[i + 1] * self.bearing
            data.qpos[2] = self.origin[2] + self.z[i + 1]

    def acceleration_reaction(self, data):
        return (0, 0, -0.025)


def _environment(task: Task, phase: str, *, timestep_s: float, **kwargs):
    options, _, forward, z = _path(task, phase, round(1000 * timestep_s))
    env = task.factory(timestep_s=timestep_s, **kwargs)
    env.reset = partial(env.reset, options=options)
    env.solver = _Playback(timestep_s, forward, z, 1800 if task.species == FIN else 0.16)
    return env


def _screen(task: Task, root: Path):
    # Alternate the full 15 mN jet budget and half the budget. No component hits its limit.
    actions = cycle((np.array([0.8, 0.8, 0, 0]), np.array([0.3, 0.4, 0, 0])))
    pairs = [
        evaluate_pair(
            phase,
            lambda obs: next(actions),
            9001,
            root / "evaluation",
            record_forces=True,
            env_factory=partial(_environment, task, phase),
        )
        for phase in ("policy", "zero")
    ]
    plant = current_plant(task.species)
    screen = summarize_pairs(pairs)
    screen.update(
        species=task.species,
        behavior=task.behavior,
        seeds=[9001],
        action_names=task.actions,
        total_decisions=512,
        checkpoint="fixture.zip",
        checkpoint_sha256="a" * 64,
        plant=plant,
        checkpoint_plant_sha256=plant["sha256"],
        record_forces=True,
        **task.command_metadata,
    )
    (root / "screen.json").write_text(json.dumps(screen))
    return screen


def _check_episode(task: Task, root: Path, screen: dict, row: dict, figures: dict) -> None:
    phase = row["phase"]
    ms = round(1000 * float(row["timestep_s"]))
    options, t, forward, z = _path(task, phase, ms)
    n = len(t) - 1
    trace = json.loads((root / row["trace"]).read_text())
    samples = trace["samples"]
    trial = screen[phase]["pairs"][0][f"{ms}ms"]
    miss = 0.2 if phase == "zero" else 10.0 if ms == 1 else None
    assert trace["passed"] is trial["is_success"] is (miss is None)
    assert row["passed"] == str(miss is None)
    assert trial["first_failure_s"] == miss
    assert row["first_failure"] == ("depth" if miss else "")
    assert int(row["decisions"]) == trial["decisions"] == n
    assert float(row["duration_s"]) == pytest.approx(t[-1])
    assert float(row["return"]) == pytest.approx(sum(trace["reward_totals"].values()))
    for key, expected in (("time_s", t), ("vertical_m", z), ("drift_m", abs(forward))):
        np.testing.assert_allclose([s[key] for s in samples], expected, atol=1e-10)
    assert float(row["peak_vertical_m"]) == pytest.approx(max(abs(z)))
    assert float(row["water_vertical_N"]) == pytest.approx(0.1)
    assert float(row["positive_actuator_work_J"]) == pytest.approx(2 * n * ms / 1000)
    assert float(row["positive_actuator_power_W"]) == pytest.approx(2 * ms / 10)

    depth = 0.5 if task.species == FIN else 0.05
    angle = radians(options.get("target_elevation_deg", 0))
    target = options.get("target_speed_m_s", 0)
    error = z[1:] - target * sin(angle) * t[1:]
    # Only depth crosses a limit on this path. Follow judges the ascent relative to its target.
    inside = abs(error) <= depth
    # Integrate the reward rate over the measured intervals, independently of the policy clock.
    depth_reward = np.diff(t) * (2.3 if options else 4.5) / (1 + (2 * error / depth) ** 2)
    assert float(row["reward_depth"]) == pytest.approx(depth_reward.sum())
    if task.fin_hold:
        np.testing.assert_allclose([s["forward_m"] for s in samples], forward, atol=1e-10)
        assert float(row["in_bounds_fraction"]) == pytest.approx(inside.mean())
        return

    # Independent along-command projection of the displacement over the preceding two seconds.
    turn = radians(options.get("target_heading_deg", 0))
    distance = forward * cos(turn) * cos(angle) + z * sin(angle)
    start = np.maximum(np.arange(1, n + 1) - 200, 0)
    speed = (distance[1:] - distance[start]) / (t[1:] - t[start])
    lateral = -(forward[1:] - forward[start]) * sin(turn) / (t[1:] - t[start])
    scored = t[1:] >= 10 if options else np.ones(n, dtype=bool)
    if task.behavior == "recover":
        scored[200:999] = False
    np.testing.assert_array_equal([s["scored"] for s in samples[1:]], scored)
    np.testing.assert_allclose([s["speed_m_s"] for s in samples[1:]], speed, atol=1e-10)
    np.testing.assert_allclose([s["lateral_speed_m_s"] for s in samples[1:]], lateral, atol=1e-10)
    assert int(row["scored_decisions"]) == sum(scored)
    if scored.any():
        mae = np.mean(abs(speed[scored] - target))
        assert float(row["speed_mae_m_s"]) == pytest.approx(mae)
        assert float(row["within_limits_fraction"]) == pytest.approx(inside[scored].mean())
    else:
        assert row["speed_mae_m_s"] == row["within_limits_fraction"] == ""
    label = f"{'Policy' if phase == 'policy' else 'Neutral'} {ms} ms"
    line = next(line for line in figures["policy-9001.png"].axes[0].lines if line.get_label() == label)
    np.testing.assert_allclose(line.get_xdata(), t)
    np.testing.assert_allclose(line.get_ydata(), np.r_[0, speed], atol=1e-10)


def check_swim(model: ModelId, stage: str, tmp_path: Path) -> None:
    task = Task(model.species, stage)
    screen = _screen(task, tmp_path)
    figures = {}

    def capture(fig, path):
        figures[path.name] = fig

    with patch.object(report_plot, "_save", capture), patch.object(swim_report, "_save", capture):
        task.report(tmp_path)
    reports = tmp_path / "reports"
    summary = json.loads((reports / "summary.json").read_text())
    text = (reports / "summary.md").read_text()
    assert summary["screen_only"] and summary["episodes"] == 4 and summary["pairs"] == 2
    selected = summary["selected"]
    assert selected["trials"] == selected["passed_2ms"] == selected["paired_disagreements"] == 1
    assert selected["passed_1ms"] == selected["passed_both"] == selected["neutral_passed_both"] == 0
    assert "| 512 | 1/1 | 0/1 | 0/1 | 0/1 | 10.0 s | 10.0 s | 0 | 0 |" in text
    overview = figures["report.png"].axes
    assert [line.get_ydata()[0] for line in overview[0].lines[:3]] == [1, 0, 0]
    assert overview[1].lines[0].get_ydata()[0] == 10
    with (reports / "episodes.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4
    for row in rows:
        _check_episode(task, tmp_path, screen, row, figures)

    if stage == "hold":
        # Half the change on each of two alternating channels, RMS across all four.
        peak = np.linalg.norm([0.5, 0.4]) / 4
        assert summary["action_alternating_rms"] == pytest.approx(peak)
        assert "Peak alternating action RMS" in text
        assert summary["action_25hz_rms"] == pytest.approx(0.0)
        with (reports / "pairs.csv").open(newline="") as source:
            policy = next(r for r in csv.DictReader(source) if r["phase"] == "policy")
        for ms in (2, 1):
            assert float(policy[f"action_alternating_rms_{ms}ms"]) == pytest.approx(peak)
            assert float(policy[f"action_25hz_rms_{ms}ms"]) == pytest.approx(0.0)
        for r in rows:
            if r["phase"] == "policy":
                assert float(r["action_alternating_rms"]) == pytest.approx(peak)
            else:
                assert not r["action_alternating_rms"]  # Less than one second.

    stats = summary["saturation"]
    for ms in (2, 1):
        n = screen["policy"]["pairs"][0][f"{ms}ms"]["decisions"]
        key = "left_flap_force_cap_decision_share" if model.species == FIN else "jet_budget_saturated_share"
        counts = stats[key]["by_timestep"][f"{ms}ms"]
        assert stats[key]["unit"] == "decisions"
        assert (counts["hits"], counts["total"]) == (n // 2, n)
        assert f"{n // 2:,}/{n:,} at {1000 // ms} Hz" in text
        if model.species == FIN:
            assert stats["left_flap_force_cap_share"]["unit"] == "physics_substeps"
            assert stats["left_flap_force_cap_share"]["mean"] == pytest.approx((1 / 5 + 1 / 10) / 2)
            substeps = stats["left_flap_force_cap_share"]["by_timestep"][f"{ms}ms"]
            assert (substeps["hits"], substeps["total"]) == (n, n * 10 // ms)
            assert f"{n:,}/{n * 10 // ms:,} at {1000 // ms} Hz" in text
            if task.fin_hold:
                bars = next(b for b in overview[3].containers if b.get_label() == f"Latest policy {ms} ms (1)")
                assert bars[0].get_height() == pytest.approx(ms / 10)
        else:
            assert stats["jet_clipped_share"]["by_timestep"][f"{ms}ms"] == counts
            assert stats[key]["peak_N"] == pytest.approx(0.015)
            assert stats[key]["mean_fraction"] == pytest.approx(0.75)
