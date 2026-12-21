"""Open-water diagnostic tables, selection and notebook charts on full screens and interrupted trials."""

import csv
import hashlib
import json
from math import cos, hypot, radians, sin

import pytest

from examples.shared import swim_report
from examples.shared.marine_plant import control_digest


def _screen(folder, step, *, fault=False, elevation=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation").mkdir()
    settings = dict(
        species="keuppia_levante",
        behavior="follow_direction" if elevation is not None else "locomote",
        record_forces=True,
        action_names=["jet_forward", "jet_lateral", "jet_vertical", "arm_bend"],
    )
    command = dict(target_speed_m_s=0.04, target_heading_deg=6.0)
    vertical = 0.0
    if elevation is not None:
        from examples.shared.swimming import FOLLOW_COMMAND_SCHEMA

        horizontal = 0.04 * cos(radians(elevation))
        vertical = 0.04 * sin(radians(elevation))
        settings["command_schema"] = FOLLOW_COMMAND_SCHEMA
        command.update(
            command_schema=settings["command_schema"],
            target_elevation_deg=elevation,
            target_horizontal_speed_m_s=horizontal,
            target_vertical_speed_m_s=vertical,
        )
    record = dict(
        **settings,
        seeds=[23],
        checkpoint=f"policy-{step}.zip",
        checkpoint_sha256=hashlib.sha256(b"model").hexdigest(),
        checkpoint_plant_sha256="a" * 64,
        plant=dict(sha256="b" * 64, components={"code.controls": control_digest(settings["species"])}),
        total_decisions=step,
    )
    for phase in ("policy", "zero"):
        pair = {"seed": 23}
        for ms in (2, 1):
            failed = fault and phase == "zero" and ms == 1
            passed = phase == "policy" and (step > 512 or ms == 2)
            samples = []
            first = miss = None
            speed = 0.04 if passed else 0.0
            for i in range(4001):
                t = i * 0.01
                z = vertical * t if passed else 0.0
                depth_error = z - vertical * t
                if not passed and first is None:
                    if abs(depth_error) > 0.05:
                        first, miss = "depth", t
                    elif t >= 10:
                        first, miss = "speed", t
                sample = dict(
                    **command,
                    seed=23,
                    time_s=t,
                    speed_m_s=speed if i else 0.0,
                    heading_error_deg=-1.0 if i else 6.0,
                    vertical_m=z,
                    tilt_deg=0.0,
                    drift_m=0.0,
                    lateral_speed_m_s=0.0,
                    peak_vertical_m=abs(z),
                    peak_tilt_deg=0.0,
                    peak_drift_m=0.0,
                    scored=t >= 10,
                    within_limits=bool(passed and i),
                    physics_failure=False,
                    first_failure=first,
                    first_failure_s=miss,
                    is_success=passed and i == 4000,
                )
                if elevation is not None:
                    sample.update(
                        horizontal_speed_m_s=horizontal if t and passed else 0,
                        vertical_speed_m_s=vertical if t and passed else 0,
                        velocity_error_m_s=0 if t and passed else hypot(horizontal, vertical),
                        target_x_m=horizontal * t,
                        target_y_m=0,
                        target_vertical_m=vertical * t,
                        x_m=horizontal * t if passed else 0,
                        y_m=0,
                        vertical_error_m=depth_error,
                        peak_vertical_error_m=abs(depth_error),
                    )
                if i:
                    sample.update(water_vertical_N=0.002, water_forward_N=-0.001, positive_actuator_work_J=0.001)
                samples.append(sample)
                if failed or abs(depth_error) > 0.2:
                    break
            terminated = failed or abs(depth_error) > 0.2
            verdict = dict(sample, terminated=terminated, truncated=not terminated, reward_totals={"speed": 0.25})
            if failed:
                verdict.update(physics_failure=True, first_failure="physics_warning", first_failure_s=0.002)
            decisions = i + int(failed)
            pair[f"{ms}ms"] = {**verdict, "decisions": decisions, "return": 0.25}
            trace = {
                **settings,
                **verdict,
                "episode_return": 0.25,
                "controller": phase,
                "timestep_s": ms / 1000,
                "decision_s": 0.01,
                "horizon_s": 40.0,
                "max_steps": 4000,
                "duration_s": t,
                "push_vertical_N": 0.0,
                "actions": [[speed, 0, 0, 0]] * decisions,
                "samples": samples,
                "passed": passed,
            }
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
    assert result["checkpoints"][-1]["policy_physics_failures"] == 0
    assert result["checkpoints"][-1]["neutral_physics_failures"] == 1
    assert result["selected"]["plant_sha256"] == "b" * 64
    assert result["selected"]["checkpoint_plant_sha256"] == "a" * 64
    assert result["selected"]["worst_time_s"] == 10.0
    assert result["episodes"] == 8 and result["pairs"] == 4
    assert "1,024" in (tmp_path / "reports" / "summary.md").read_text()
    samples = _rows(tmp_path, "latest_samples")
    assert len(samples) == 3 * 4000
    assert float(samples[0]["jet_forward_command_N"]) == pytest.approx(0.04 * 0.015)
    assert float(samples[0]["jet_budget_fraction"]) == pytest.approx(0.04)
    assert samples[0]["jet_clipped"] == samples[0]["jet_budget_saturated"] == "False"
    assert _rows(tmp_path, "pairs")[0]["heading_error_deg_2ms"] == "-1.0"
    trials = _rows(tmp_path, "episodes")
    assert trials[-1]["decisions"] == "0" and trials[-1]["positive_actuator_power_W"] == ""
    assert trials[0]["scored_decisions"] == "3001"
    assert float(trials[0]["jet_resultant_mean_N"]) == pytest.approx(0.04 * 0.015)
    assert trials[-1]["jet_resultant_mean_N"] == ""
    assert result["saturation"]["jet_budget_saturated_share"]["by_timestep"]["1ms"]["total"] == 4000
    assert "Shared jet budget" in (tmp_path / "reports/summary.md").read_text()
    assert float(trials[0]["positive_actuator_power_W"]) == pytest.approx(0.1)
    assert float(trials[0]["water_vertical_N"]) == 0.002
    assert set(pictures) == {"learning.png", "report.png", "policy-23.png"}
    speeds = {line.get_label(): line.get_ydata()[-1] for line in pictures["policy-23.png"].axes[0].lines}
    assert speeds["Policy 2 ms"] == 0.04 and speeds["Neutral 2 ms"] == 0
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
    policy_path = tmp_path / "evaluation" / "policy-23-2ms.json"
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
    assert float(episodes[1]["mean_velocity_error_m_s"]) == pytest.approx(0.04)
    assert episodes[-1]["mean_velocity_error_m_s"] == ""  # No complete decisions before the fault.
    pair = _rows(tmp_path, "pairs")[0]
    assert float(pair["target_vertical_speed_m_s"]) == pytest.approx(down)
    assert float(pair["vertical_speed_m_s_2ms"]) == pytest.approx(down)
    assert float(pair["vertical_speed_m_s_1ms"]) == 0
    assert float(_rows(tmp_path, "latest_samples")[0]["target_vertical_m"]) == pytest.approx(0.01 * down)
    axes = {ax.get_title(loc="left"): ax for ax in pictures["policy-23.png"].axes}
    assert axes["Vertical displacement (m)"].lines[0].get_ydata()[-1] == pytest.approx(40 * down)
    speeds = {line.get_label(): line.get_ydata()[-1] for line in axes["Vertical speed, positive upward (m/s)"].lines}
    assert speeds["Target"] == speeds["Policy 2 ms"] == pytest.approx(down)
    assert speeds["Neutral 2 ms"] == 0


def test_report_rejects_changes_in_elevation_or_command_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(swim_report, "_motion", lambda *args: None)
    _screen(tmp_path / "checkpoints" / "first", 512, elevation=10)
    _screen(tmp_path, 1024, elevation=-10)
    with pytest.raises(ValueError, match="Mismatched commands"):
        swim_report.build_report(tmp_path)
    _screen(tmp_path / "checkpoints" / "legacy", 128)
    with pytest.raises(ValueError, match="command schemas"):
        swim_report.build_report(tmp_path)


def test_rejects_cross_plant_ranking_and_untagged_direction(tmp_path):
    _screen(tmp_path / "checkpoints" / "first", 512, elevation=10)
    _screen(tmp_path, 1024, elevation=10)
    path = tmp_path / "screen.json"
    screen = json.loads(path.read_text())
    screen["plant"]["sha256"] = "f" * 64
    path.write_text(json.dumps(screen))
    with pytest.raises(ValueError, match="evaluated plants"):
        swim_report.build_report(tmp_path)
    screen.pop("command_schema")
    path.write_text(json.dumps(screen))
    with pytest.raises(ValueError, match="Unsupported swimmer command schema"):
        swim_report.build_report(tmp_path)


@pytest.mark.parametrize(
    "corruption", ["clock", "horizon", "hard_stop", "settling", "miss", "peak", "fault", "reward", "nonfinite"]
)
def test_rejects_contradictory_evidence_even_with_matching_verdict_flags(tmp_path, corruption):
    _screen(tmp_path, 512)
    path = tmp_path / "evaluation" / "policy-23-2ms.json"
    trace = json.loads(path.read_text())
    screen = json.loads((tmp_path / "screen.json").read_text())
    trial = screen["policy"]["pairs"][0]["2ms"]
    samples = trace["samples"]
    if corruption == "clock":
        trace["decision_s"] = 0.2
    elif corruption == "horizon":
        trace.update(max_steps=1, horizon_s=0.01, duration_s=0.01, actions=trace["actions"][:1])
        trial.update(decisions=1)
        del samples[2:]
        samples[-1].update(is_success=True, scored=True)
    elif corruption == "hard_stop":
        samples[2].update(tilt_deg=65, within_limits=False)
    elif corruption == "settling":
        samples[999]["scored"] = True
    elif corruption == "miss":
        samples[1000].update(speed_m_s=0, within_limits=False)
    elif corruption == "peak":
        trace["peak_tilt_deg"] = trial["peak_tilt_deg"] = 10
    elif corruption == "fault":
        trace.update(physics_failure=True, terminated=True, truncated=False)
        trial.update(physics_failure=True, terminated=True, truncated=False)
    elif corruption == "reward":
        trace["episode_return"] = trial["return"] = 1
    else:
        samples[10]["tilt_deg"] = float("nan")
    identity = dict(species=trace["species"], behavior=trace["behavior"], seed=23, timestep_s=0.002, phase="policy")
    with pytest.raises(ValueError, match="Invalid or mismatched"):
        swim_report._episode(trace, trial, identity, path)


@pytest.mark.parametrize(
    "misses,end,status,delay",
    [
        ({20}, 100, "pre_push_miss", None),
        (set(), 20, "incomplete", None),
        ({31}, 99, "incomplete", None),
        ({21}, 100, "returned", 0.0),
        ({30, 99}, 100, "returned", 7.0),
        ({100}, 100, "outside", None),
        ({101}, 101, "held", None),
    ],
)
def test_station_response_uses_only_completed_samples_through_the_deadline(misses, end, status, delay):
    from examples.shared.swim_screen import recovery_metrics

    samples = [dict(time_s=i / 10, vertical_m=-i / 1000, within_limits=i not in misses) for i in range(end + 1)]
    assert recovery_metrics(samples) == dict(
        station_at_deadline=status,
        return_after_push_s=delay,
        push_peak_depth_error_m=min(end, 100) / 1000 if end > 20 else None,
    )


def test_recovery_rebuild_preserves_the_grace_period_and_first_miss(tmp_path, monkeypatch):
    from examples.nanaimoteuthis_haggarti.evaluate_hold import evaluate_pair
    from examples.shared.swimming import SwimmingEnv
    from examples.shared.train_marine import Task

    original = SwimmingEnv.step

    def end_after_recovery(env, action):
        if env.steps == 1020:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(SwimmingEnv, "step", end_after_recovery)
    task = Task("keuppia_levante", "recover")
    pair = evaluate_pair("zero", None, 9001, tmp_path, env_factory=task.factory)
    path = tmp_path / "zero-9001-2ms.json"
    trace = json.loads(path.read_text())
    identity = dict(species=task.species, behavior=task.behavior, seed=9001, timestep_s=0.002, phase="zero")
    episode = swim_report._episode(trace, pair["2ms"], identity, path)
    assert episode["scored_decisions"] == 221 and episode["physics_failure"]
    assert episode["station_at_deadline"] == "outside" and episode["return_after_push_s"] is None
    assert episode["push_peak_depth_error_m"] == abs(trace["samples"][1000]["vertical_m"])
    assert episode["push_peak_depth_error_m"] < episode["peak_vertical_m"]
    reference = tmp_path / "zero-9001-1ms.json"
    row = swim_report._episode(
        json.loads(reference.read_text()), pair["1ms"], {**identity, "timestep_s": 0.001}, reference
    )
    comparison = swim_report._pair(identity, [episode, row])
    assert comparison["station_at_deadline_1ms"] == comparison["station_at_deadline_2ms"] == "outside"
    markdown = swim_report._markdown("Recover", [], None, [episode, row])
    assert "Station at 10 s" in markdown and "Target speed" not in markdown
    assert f"{episode['push_vertical_N']:+.4g} N | {episode['push_peak_depth_error_m']:.4f} m | outside" in markdown
    trace["samples"][201]["scored"] = True
    with pytest.raises(ValueError, match="Contradictory sample verdict"):
        swim_report._episode(trace, pair["2ms"], identity, path)


def test_changed_control_fingerprint_does_not_reinterpret_the_saved_commands(tmp_path, monkeypatch):
    _screen(tmp_path, 512)
    path = tmp_path / "screen.json"
    screen = json.loads(path.read_text())
    screen["plant"]["components"]["code.controls"] = "0" * 16
    path.write_text(json.dumps(screen))
    monkeypatch.setattr(swim_report, "_motion", lambda *a: None)
    monkeypatch.setattr(swim_report, "_overview", lambda *a: None)
    result = swim_report.build_report(tmp_path)
    assert "control fingerprint" in result["force_commands_unavailable"]
    assert result["force_commands_unavailable"] in (tmp_path / "reports/summary.md").read_text()
    assert "jet_budget_saturated_share" not in result["saturation"]
    assert "jet_forward_saturated_share" in result["saturation"]
