"""Selection, replay pairing and recorder boundaries for the standalone swimmer report."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from environments.shared.swimmer_config import FIN
from examples.nanaimoteuthis_haggarti import ACTION_NAMES, hold
from examples.nanaimoteuthis_haggarti.evaluate_hold import summarize_pairs
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.nanaimoteuthis_haggarti.motion import save_trace
from examples.nanaimoteuthis_haggarti.motion_metrics import summarize_motion
from examples.nanaimoteuthis_haggarti.report import build_report, write_comparison
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv

from .test_swimmer_motion_metrics import _trace


def _screen(root: Path, step, times, *, start=9001, fault=False, neutral_fault=False):
    def result(kind, seed, ms, miss):
        # A miss is a severe departure at a decision boundary, or an interrupted decision.
        failed = miss is not None
        physics = failed and (fault if kind == "policy" else neutral_fault and ms == 1)
        n = round(miss / FinHoldEnv.decision_dt) if failed else FinHoldEnv.max_steps
        trace = _trace("hold", n - int(physics))
        reason = None
        peak = 0
        if physics:
            reason = "physics_warning"
            trace["actions"].append([0] * 4)
        elif failed:
            reason = "depth"
            peak = 2.1
            trace["samples"][-1]["vertical_m"] = peak
        if failed:
            trace["failures"].append(dict(time_s=miss, reason=reason))
        status = dict(seed=seed, terminated=failed, truncated=not failed, reward_totals={"depth": 0.0})
        trace.update(
            status,
            horizon_s=10,
            max_steps=1000,
            timestep_s=ms / 1000,
            target_speed_m_s=0,
            controller=kind,
            episode_return=0,
            passed=not failed,
        )
        save_trace(trace, root / "evaluation" / f"{kind}-{seed}-{ms}ms.json")
        return {
            **status,
            "is_success": not failed,
            "first_failure": reason,
            "first_failure_s": miss,
            "decisions": n,
            "physics_failure": physics,
            "within_limits": not failed,
            "vertical_m": peak,
            "peak_vertical_m": peak,
            "peak_tilt_deg": 0,
            "peak_drift_m": 0,
            "tilt_deg": 0,
            "drift_m": 0,
            "return": 0,
        }

    pairs = []
    seeds = list(range(start, start + len(times)))
    for seed, policy in zip(seeds, times):
        for kind, (a, b) in (("policy", policy), ("zero", (0.1, 0.1))):
            pairs.append(
                {
                    "seed": seed,
                    "kind": kind,
                    "2ms": result(kind, seed, 2, a),
                    "1ms": result(kind, seed, 1, b),
                    "passed_both": a is None and b is None,
                }
            )
    screen = summarize_pairs(pairs)
    screen.update(
        species=FIN,
        behavior="hold",
        record_forces=False,
        action_names=ACTION_NAMES,
        seeds=seeds,
        total_decisions=step,
        checkpoint=str(root / "hold.zip"),
        checkpoint_sha256=f"{step:064x}",
        plant={"sha256": "a" * 64},
        checkpoint_plant_sha256="b" * 64,
    )
    (root / "screen.json").write_text(json.dumps(screen))


def test_comparison_requires_matching_starts_and_excludes_faults(tmp_path):
    a, b, c, d = [tmp_path / name for name in "abcd"]
    _screen(a, 512, [(None, 8.6), (9, None)])
    _screen(b, 1024, [(None, None), (3.6, 3)])
    _screen(c, 1536, [(None, None), (9.9, 9.9)], fault=True)
    _screen(d, 2048, [(None, None), (None, None)], start=8001)
    first, best, fault = write_comparison([c, b, a], tmp_path)
    assert first["paired_disagreements"] == 2 and first["passed_both"] == 0
    assert first["worst_hold_s"] == 8.6 and first["mean_hold_s"] == 8.8
    assert best["selected"] and best["passed_both"] == 1 and best["mean_hold_s"] == 6.5
    assert not fault["selected"] and fault["physics_failures"] == 2
    assert not write_comparison([c], tmp_path)[0]["selected"]
    with pytest.raises(ValueError, match="identical evaluation starts"):
        write_comparison([a, d], tmp_path)
    with pytest.raises(ValueError, match="distinct checkpoints"):
        write_comparison([b, b], tmp_path)


def test_no_pass_prefers_worst_start_then_mean_and_verifies_identity(tmp_path):
    a, b, c = [tmp_path / name for name in "abc"]
    _screen(a, 512, [(10, 10), (1.8, 1.9)])
    _screen(b, 1024, [(3, 2), (2.5, 2.4)])
    _screen(c, 1536, [(2, 2.2), (2.8, 2.5)])
    rows = write_comparison([a, b, c], tmp_path)
    assert [r["selected"] for r in rows] == [False, False, True]
    record = json.loads((a / "screen.json").read_text())
    record["checkpoint_sha256"] = "0" * 64
    (a / "screen.json").write_text(json.dumps(record))
    (a / "hold.zip").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="changed since evaluation"):
        write_comparison([a], tmp_path)


def test_neutral_fault_excludes_policy_passes_and_keeps_both_plant_identities(tmp_path):
    _screen(tmp_path, 512, [(None, None)], neutral_fault=True)
    output = tmp_path / "reports"
    summary = build_report([tmp_path], output, plot=False)
    assert summary["selected"] is None and summary["species"] == FIN and summary["behavior"] == "hold"
    assert summary["plant_sha256"] == "a" * 64
    with (output / "checkpoints.csv").open() as handle:
        (row,) = csv.DictReader(handle)
    assert row["passed_both"] == "1" and row["policy_physics_failures"] == "0"
    assert row["neutral_physics_failures"] == row["physics_failures"] == "1"
    assert row["checkpoint_plant_sha256"] == "b" * 64 and row["plant_sha256"] == "a" * 64
    assert "Neutral faults" in (output / "summary.md").read_text()


def test_report_rebuild_only_includes_endurance_for_the_selected_panel(tmp_path):
    from examples.shared.swim_endurance import ENDURANCE_STEM

    _screen(tmp_path, 512, [(0.1, 0.1)])
    output = tmp_path / "reports"
    selected = build_report([tmp_path], output, plot=False)["selected"]
    probe = dict(
        schema="hold_endurance/v1",
        diagnostic_only=True,
        species=FIN,
        behavior="hold",
        control_dt=0.01,
        horizon=2000,
        settle_steps=400,
        max_window_displacement_m=5,
        checkpoint_sha256=selected["checkpoint_sha256"],
        plant_sha256=selected["plant_sha256"],
        episodes=[
            dict(seed=9001, role=role, timestep_s=dt, reached_horizon=role == "policy", over_drift_limit=False)
            for dt in (0.002, 0.001)
            for role in ("policy", "zero_action")
        ],
    )
    for record, expected in (
        (probe, True),
        (dict(probe, checkpoint_sha256="c" * 64), False),
        (dict(probe, episodes=probe["episodes"][:-1]), False),
    ):
        (output / f"{ENDURANCE_STEM}.json").write_text(json.dumps(record))
        assert build_report([tmp_path], output, plot=False)["selected"] == selected
        text = (output / "summary.md").read_text()
        assert ("20 s Hold diagnostic" in text) == expected
        if expected:
            assert "Selected 2/2 full" in text and "Zero action 0/2 full" in text


@pytest.mark.parametrize(
    "change",
    [
        {"species": "keuppia_levante"},
        {"behavior": "locomote"},
        {"behavior": None},
        {"plant": {"sha256": "c" * 64}},
        {"plant": {}},
        {"command_schema": "unsupported"},
    ],
)
def test_mismatched_or_ambiguous_screens_cannot_rank(tmp_path, change):
    a, b = tmp_path / "a", tmp_path / "b"
    _screen(a, 512, [(0.1, 0.1)])
    _screen(b, 1024, [(0.1, 0.1)])
    path = b / "screen.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError):
        write_comparison([a, b], tmp_path)
    assert not (tmp_path / "checkpoints.csv").exists()


@pytest.mark.parametrize("problem", ["miss", "gap", "short", "commands", "wrong_peak", "late_stop", "missing_neutral"])
def test_hold_requires_paired_trajectories_matching_the_screen(tmp_path, problem):
    _screen(tmp_path, 512, [(None, 0.1)])
    screen = tmp_path / "screen.json"
    path = tmp_path / "evaluation/policy-9001-2ms.json"
    trace = json.loads(path.read_text())
    record = json.loads(screen.read_text())
    trial = record["policy"]["pairs"][0]["2ms"]
    if problem == "miss":
        trace["samples"][4]["tilt_deg"] = trial["peak_tilt_deg"] = 15.01
    elif problem == "gap":
        trace["samples"][4]["time_s"] = 0.6
    elif problem == "short":
        trace["samples"].pop()
        trace["actions"].pop()
        trial["decisions"] -= 1
    elif problem == "commands":
        trace["actions"][4].append(0)
    elif problem == "wrong_peak":
        trial["peak_tilt_deg"] = 0.4
    elif problem == "late_stop":
        path = tmp_path / "evaluation/policy-9001-1ms.json"
        trace = json.loads(path.read_text())
        trace["samples"].append({**trace["samples"][-1], "time_s": 0.11})
        trace["actions"].append([0] * 4)
        record["policy"]["pairs"][0]["1ms"]["decisions"] = 11
    else:
        (tmp_path / "evaluation/zero-9001-1ms.json").unlink()
    save_trace(trace, path)
    screen.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        build_report([tmp_path], tmp_path / "reports", plot=False)
    assert not (tmp_path / "reports/checkpoints.csv").exists()


def test_fault_after_integration_does_not_count_the_failed_observation(monkeypatch):
    traces = []
    with FinHoldEnv(on_episode=traces.append) as env:
        env.reset(seed=9001)
        env.step(np.zeros(4))
        monkeypatch.setattr(hold, "swim_observation", lambda *args: np.array([np.nan]))
        env.step(np.zeros(4))
    (trace,) = traces
    row = summarize_motion(trace)
    assert row["first_failure"] == "nonfinite_observation"
    assert len(trace["actions"]) == 2 and row["decisions"] == 1
    assert row["duration_s"] == 0.01 and row["first_failure_s"] == 0.02


def test_force_recording_preserves_hold_and_accounts_for_every_reward():
    traces = []
    observed = FinHoldEnv(on_episode=traces.append, record_forces=True)
    baseline = FinHoldEnv()
    for env in (observed, baseline):
        env.reset(seed=9001)
    for i in range(2):
        if i:
            for env in (observed, baseline):
                env.data.warning.number[0] = 1
        action = np.array([0.55, -0.2, 0.11, -0.6])
        obs, reward, term, trunc, info = observed.step(action)
        expected, *result = baseline.step(action)
        np.testing.assert_array_equal(obs, expected)
        assert result == [reward, term, trunc, info]
        assert sum(info["reward_terms"].values()) == pytest.approx(reward)
        assert info["reward_terms"]["termination"] == (-10 if i else 0)
    (trace,) = traces
    assert len(trace["samples"]) == 2 and "water_vertical_N" in trace["samples"][1]


def test_untagged_learning_updates_do_not_claim_a_hold_screen(tmp_path):
    (tmp_path / "learning.csv").write_text("total_decisions\n512\n")
    summary = build_report([tmp_path], tmp_path / "reports", plot=False)
    assert summary["behavior"] == "unknown" and summary["selected"] is None


def test_seedless_heading_replays_must_share_reset_and_disturbance(tmp_path):
    for ms in (4, 1):
        recorded = []
        env = FinHeadingEnv(on_episode=recorded.append, timestep_s=ms / 1000, record_forces=True)
        env.reset(seed=7)
        env.step([0.5])
        env.data.warning.number[0] = 1
        env.step([0.5])
        (trace,) = recorded
        trace["source_timestep_s"] = 0.004
        assert trace["seed"] is None and "water_vertical_N" in trace["samples"][1]
        save_trace(trace, tmp_path / "replays" / f"pilot-{ms}.json")
    summary = build_report([tmp_path / "replays"], tmp_path / "reports", plot=False)
    assert summary["pairs"] == 1 and summary["episodes"] == 2
    assert summary["species"] == FIN and summary["behavior"] == "heading_pilot"
    save_trace(_trace("hold", 1), tmp_path / "mixed/hold.json")
    mixed = build_report([tmp_path / "replays", tmp_path / "mixed"], tmp_path / "both", plot=False)
    assert mixed["behavior"] == "mixed"
    with (tmp_path / "reports/pairs.csv").open() as handle:
        (row,) = csv.DictReader(handle)
    assert row["phase"] == "replay" and row["complete_1ms"] == "False" and row["passed_both"] == "False"
    trace["reset_options"]["yaw_torque_N_m"] *= -1
    save_trace(trace, tmp_path / "replays/pilot-1.json")
    assert build_report([tmp_path / "replays"], tmp_path / "different")["pairs"] == 0
