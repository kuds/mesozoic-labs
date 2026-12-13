"""Paired Hold evaluation must distinguish two equal pass counts from the same successful starts."""

import json

import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti import evaluate_hold as screen


def test_hold_summary_requires_matching_starts():
    pairs = []
    for kind in ("policy", "zero"):
        for seed in (9001, 9002):
            pairs.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "4ms": {"is_success": seed == 9001 and kind == "policy"},
                    "1ms": {"is_success": seed == 9002 and kind == "policy"},
                    "passed_both": False,
                }
            )
    report = screen.summarize_pairs(pairs)
    policy = report["policy"]
    assert policy["trials"] == 2
    assert policy["passed_4ms"] == policy["passed_1ms"] == 1
    assert policy["passed_both"] == report["zero"]["passed_both"] == 0
    with pytest.raises(ValueError, match="distinct starts"):
        screen.summarize_pairs(pairs[:-1])


def test_physics_failure_keeps_the_paired_hold_evaluation(monkeypatch, tmp_path):
    # Trigger a warning after one clean decision so the test can inspect action selection at both timesteps.
    original = screen.FinHoldEnv.step
    calls = []

    def warn_on_second_step(env, action):
        calls.append((env.model.opt.timestep, float(action[0])))
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original(env, action)

    plots = []
    monkeypatch.setattr(screen.FinHoldEnv, "step", warn_on_second_step)
    monkeypatch.setattr(screen, "plot_motion", lambda traces, path: plots.append((len(traces), path.name)))
    actions = iter([0.1, 0.2, 0.3, 0.4])
    report = screen.evaluate_hold(lambda obs: np.full(4, next(actions)), [9004], tmp_path)
    assert calls[:4] == [(0.004, 0.1), (0.004, 0.2), (0.001, 0.3), (0.001, 0.4)]
    assert calls[4:] == [(0.004, 0)] * 2 + [(0.001, 0)] * 2
    assert plots == [(2, "policy-9004.png"), (2, "zero-9004.png")]
    json.dumps(report, allow_nan=False)
    for kind in ("policy", "zero"):
        assert report[kind]["passed_both"] == 0
        for ms in (4, 1):
            result = report[kind]["pairs"][0][f"{ms}ms"]
            assert result["physics_failure"] and result["terminated"] and result["decisions"] == 2
            trace = json.loads((tmp_path / f"{kind}-9004-{ms}ms.json").read_text())
            assert trace["controller"] == kind and trace["seed"] == 9004 and not trace["passed"]
    with pytest.raises(FileExistsError):
        screen.evaluate_pair("zero", None, 9004, tmp_path)
