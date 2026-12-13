"""Selection, replay pairing and recorder boundaries for the standalone swimmer report."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.nanaimoteuthis_haggarti.motion import save_trace
from examples.nanaimoteuthis_haggarti.report import build_report, write_comparison
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv


def _screen(root: Path, step, times, *, start=9001, fault=False):
    def result(miss):
        return dict(
            is_success=miss is None, first_failure_s=miss, decisions=1200, physics_failure=fault and miss is not None
        )

    pairs = [{"seed": start + i, "4ms": result(a), "1ms": result(b)} for i, (a, b) in enumerate(times)]
    root.mkdir(parents=True)
    screen = dict(
        total_decisions=step, checkpoint=str(root / "hold.zip"), policy={"pairs": pairs}, zero={"pairs": pairs}
    )
    (root / "screen.json").write_text(json.dumps(screen))


def test_comparison_requires_matching_starts_and_excludes_faults(tmp_path):
    a, b, c, d = [tmp_path / name for name in "abcd"]
    _screen(a, 512, [(None, 86), (90, None)])
    _screen(b, 1024, [(None, None), (36, 30)])
    _screen(c, 1536, [(None, None), (119, 119)], fault=True)
    _screen(d, 2048, [(None, None), (None, None)], start=8001)
    first, best, fault = write_comparison([c, b, a], tmp_path)
    assert first["paired_disagreements"] == 2 and first["passed_both"] == 0
    assert first["worst_hold_s"] == 86 and first["mean_hold_s"] == 88
    assert best["selected"] and best["passed_both"] == 1 and best["mean_hold_s"] == 75
    assert not fault["selected"] and fault["physics_failures"] == 2
    assert not write_comparison([c], tmp_path)[0]["selected"]
    with pytest.raises(ValueError, match="identical evaluation starts"):
        write_comparison([a, d], tmp_path)
    with pytest.raises(ValueError, match="distinct checkpoints"):
        write_comparison([b, b], tmp_path)


def test_no_pass_prefers_worst_start_then_mean_and_verifies_identity(tmp_path):
    a, b, c = [tmp_path / name for name in "abc"]
    _screen(a, 512, [(100, 100), (18, 19)])
    _screen(b, 1024, [(30, 20), (25, 24)])
    _screen(c, 1536, [(20, 22), (28, 25)])
    rows = write_comparison([a, b, c], tmp_path)
    assert [r["selected"] for r in rows] == [False, False, True]
    record = json.loads((a / "screen.json").read_text())
    record["checkpoint_sha256"] = "wrong"
    (a / "screen.json").write_text(json.dumps(record))
    (a / "hold.zip").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="changed since evaluation"):
        write_comparison([a], tmp_path)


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
    with (tmp_path / "reports/pairs.csv").open() as handle:
        (row,) = csv.DictReader(handle)
    assert row["phase"] == "replay" and row["complete_1ms"] == "False" and row["passed_both"] == "False"
    trace["reset_options"]["yaw_torque_N_m"] *= -1
    save_trace(trace, tmp_path / "replays/pilot-1.json")
    assert build_report([tmp_path / "replays"], tmp_path / "different")["pairs"] == 0
