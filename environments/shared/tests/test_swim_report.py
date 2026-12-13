"""Open-water diagnostic tables, selection and notebook charts on short recorded trials."""

import csv
import hashlib
import json
from math import cos, radians, sin

import pytest

from examples.shared import swim_report


def _screen(folder, step, *, fault=False, elevation=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation").mkdir()
    settings = dict(
        species="keuppia_levante",
        behavior="follow_direction",
        record_forces=True,
        action_names=["jet_forward", "jet_lateral", "jet_vertical", "arm_bend"],
    )
    if elevation is not None:
        from examples.shared.swimming import FOLLOW_COMMAND_SCHEMA

        settings["command_schema"] = FOLLOW_COMMAND_SCHEMA
    record = dict(
        **settings,
        seeds=[23],
        checkpoint=f"policy-{step}.zip",
        checkpoint_sha256=hashlib.sha256(b"model").hexdigest(),
        total_decisions=step,
    )
    for phase in ("policy", "zero"):
        pair = {"seed": 23}
        for ms in (4, 1):
            failed = fault and phase == "zero" and ms == 1
            passed = phase == "policy" and (step > 512 or ms == 4)
            verdict = dict(
                is_success=passed,
                physics_failure=failed,
                first_failure=None if passed else "physics_warning" if failed else "speed",
                first_failure_s=None if passed else 0.002 if failed else 0.1,
                truncated=not failed,
                terminated=failed,
            )
            pair[f"{ms}ms"] = dict(**verdict, decisions=1, reward_totals={"speed": 0.25})
            speed = 0.04 if passed else 0.0
            reset = dict(
                time_s=0.0,
                speed_m_s=0.0,
                heading_error_deg=6.0,
                vertical_m=0.0,
                tilt_deg=0.0,
                drift_m=0.0,
                lateral_speed_m_s=0.0,
                scored=False,
                within_limits=False,
            )
            samples = [reset]
            if not failed:
                samples.append(
                    dict(
                        reset,
                        time_s=0.1,
                        speed_m_s=speed,
                        heading_error_deg=-1.0,
                        scored=True,
                        within_limits=passed,
                        water_vertical_N=0.002,
                        water_forward_N=-0.001,
                        positive_actuator_work_J=0.01,
                    )
                )
            trace = dict(
                **settings,
                **verdict,
                seed=23,
                controller=phase,
                timestep_s=ms / 1000,
                decision_s=0.1,
                max_steps=1,
                duration_s=samples[-1]["time_s"],
                push_vertical_N=0.0,
                actions=[[speed, 0, 0, 0]],
                samples=samples,
                target_speed_m_s=0.04,
                target_heading_deg=6.0,
                peak_vertical_m=0.0,
                peak_tilt_deg=0.0,
                peak_drift_m=0.0,
                passed=passed,
            )
            if elevation is not None:
                horizontal = 0.04 * cos(radians(elevation))
                vertical = 0.04 * sin(radians(elevation))
                command = dict(
                    command_schema=settings["command_schema"],
                    target_speed_m_s=0.04,
                    target_heading_deg=6.0,
                    target_elevation_deg=elevation,
                    target_horizontal_speed_m_s=horizontal,
                    target_vertical_speed_m_s=vertical,
                )
                trace.update(command, peak_vertical_error_m=0 if passed else abs(vertical) * trace["duration_s"])
                pair[f"{ms}ms"].update(command)
                for sample in samples:
                    t = sample["time_s"]
                    sample.update(
                        command,
                        horizontal_speed_m_s=horizontal if t and passed else 0,
                        vertical_speed_m_s=vertical if t and passed else 0,
                        velocity_error_m_s=0 if t and passed else 0.04,
                        target_x_m=horizontal * t,
                        target_y_m=0,
                        target_vertical_m=vertical * t,
                        x_m=horizontal * t if passed else 0,
                        y_m=0,
                        vertical_m=vertical * t if passed else 0,
                        vertical_error_m=0 if passed else -vertical * t,
                    )
            (folder / "evaluation" / f"{phase}-23-{ms}ms.json").write_text(json.dumps(trace))
        record[phase] = {"pairs": [pair]}
    (folder / "screen.json").write_text(json.dumps(record))


def _rows(root, name):
    with (root / "reports" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_swimmer_report_preserves_commands_and_excludes_incomplete_intervals(tmp_path, monkeypatch):
    _screen(tmp_path / "checkpoints" / "first", 512)
    _screen(tmp_path, 1024, fault=True)
    (tmp_path / "learning.csv").write_text("total_decisions,reward_speed,jet_forward_std\n1024,0.23,0.9\n")
    pictures = {}
    from examples.nanaimoteuthis_haggarti import report_plot

    def capture(fig, path):
        pictures[path.name] = fig

    monkeypatch.setattr(swim_report, "_save", capture)
    monkeypatch.setattr(report_plot, "_save", capture)
    result = swim_report.build_report(tmp_path)
    assert result["screen_only"] and result["selected"]["total_decisions"] == 512
    assert result["selected"]["passed_both"] == 0 and result["selected"]["paired_disagreements"] == 1
    assert result["checkpoints"][-1]["physics_failures"] == 1
    assert result["episodes"] == 8 and result["pairs"] == 4
    assert "1,024" in (tmp_path / "reports" / "summary.md").read_text()
    assert len(_rows(tmp_path, "latest_samples")) == 3
    assert _rows(tmp_path, "pairs")[0]["heading_error_deg_4ms"] == "-1.0"
    trials = _rows(tmp_path, "episodes")
    assert trials[-1]["decisions"] == "0" and trials[-1]["positive_actuator_power_W"] == ""
    assert float(trials[0]["positive_actuator_power_W"]) == pytest.approx(0.1)
    assert float(trials[0]["water_vertical_N"]) == 0.002
    assert set(pictures) == {"learning.png", "report.png", "policy-23.png"}
    speeds = {line.get_label(): line.get_ydata()[-1] for line in pictures["policy-23.png"].axes[0].lines}
    assert speeds["Policy 4 ms"] == 0.04 and speeds["Neutral 4 ms"] == 0
    assert pictures["learning.png"].axes[1].lines[0].get_label() == "Speed"
    assert pictures["learning.png"].axes[-1].lines[0].get_label() == "Jet forward"


def test_reject_unmatched_trials_and_changed_weights(tmp_path, monkeypatch):
    _screen(tmp_path, 512)
    monkeypatch.setattr(swim_report, "_motion", lambda *args: None)
    path = tmp_path / "evaluation" / "zero-23-1ms.json"
    trace = json.loads(path.read_text())
    path.write_text(json.dumps(dict(trace, target_heading_deg=7.0)))
    with pytest.raises(ValueError, match="Mismatched commands"):
        swim_report.build_report(tmp_path)
    policy_path = tmp_path / "evaluation" / "policy-23-4ms.json"
    policy = json.loads(policy_path.read_text())
    policy["samples"][-1]["scored"] = False
    policy_path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="Invalid or mismatched"):
        swim_report.build_report(tmp_path)
    policy["samples"][-1]["scored"] = True
    policy_path.write_text(json.dumps(policy))
    path.write_text(json.dumps(trace))
    (tmp_path / "policy-512.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        swim_report.build_report(tmp_path)


def test_3d_report_compares_dive_and_horizontal_tracking(tmp_path, monkeypatch):
    _screen(tmp_path, 512, fault=True, elevation=-10)
    pictures = {}
    monkeypatch.setattr(swim_report, "_save", lambda fig, path: pictures.update({path.name: fig}))
    result = swim_report.build_report(tmp_path)
    assert result["command_schema"] == "marine.follow_direction/v2"
    assert "Vertical tracking" in (tmp_path / "reports" / "summary.md").read_text()
    down = 0.04 * sin(radians(-10))
    episodes = _rows(tmp_path, "episodes")
    assert float(episodes[0]["vertical_speed_mae_m_s"]) == 0
    assert float(episodes[1]["vertical_speed_mae_m_s"]) == pytest.approx(abs(down))
    assert float(episodes[1]["horizontal_speed_mae_m_s"]) == pytest.approx(0.04 * cos(radians(-10)))
    assert float(episodes[1]["mean_velocity_error_m_s"]) == 0.04
    assert episodes[-1]["mean_velocity_error_m_s"] == ""  # No complete decisions before the fault.
    pair = _rows(tmp_path, "pairs")[0]
    assert float(pair["target_vertical_speed_m_s"]) == pytest.approx(down)
    assert float(pair["vertical_speed_m_s_4ms"]) == pytest.approx(down)
    assert float(pair["vertical_speed_m_s_1ms"]) == 0
    assert float(_rows(tmp_path, "latest_samples")[0]["target_vertical_m"]) == pytest.approx(0.1 * down)
    axes = {ax.get_title(loc="left"): ax for ax in pictures["policy-23.png"].axes}
    assert axes["Vertical displacement (m)"].lines[0].get_ydata()[-1] == pytest.approx(0.1 * down)
    speeds = {line.get_label(): line.get_ydata()[-1] for line in axes["Vertical speed, positive upward (m/s)"].lines}
    assert speeds["Target"] == speeds["Policy 4 ms"] == pytest.approx(down)
    assert speeds["Neutral 4 ms"] == 0


def test_report_rejects_changes_in_elevation_or_command_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(swim_report, "_motion", lambda *args: None)
    _screen(tmp_path / "checkpoints" / "first", 512, elevation=10)
    _screen(tmp_path, 1024, elevation=-10)
    with pytest.raises(ValueError, match="Mismatched commands"):
        swim_report.build_report(tmp_path)
    _screen(tmp_path / "checkpoints" / "legacy", 128)
    with pytest.raises(ValueError, match="command schemas"):
        swim_report.build_report(tmp_path)
