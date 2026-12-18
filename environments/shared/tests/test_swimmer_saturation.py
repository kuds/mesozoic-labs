"""The same decision and substep measurements in swimmer screens, Hold and plant probes."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from environments.shared.swimmer_config import FIN
from examples.keuppia_levante import swim
from examples.shared import swim_plant_report
from examples.shared.swim_saturation import episode_saturation, saturation_block, saturation_summary
from examples.shared.swimming import SwimmingEnv

KEUPPIA = "keuppia_levante"


def test_the_keuppia_force_commands_match_the_applied_newtons():
    import mujoco

    model = swim.load_swimmer()
    data = mujoco.MjData(model)
    actions = np.clip(np.random.default_rng(0).normal(0.0, 0.8, (50, 4)), -1, 1).astype(np.float32)
    expected = []
    for i, action in enumerate(actions):
        swim.apply_action(model, data, action, i)
        expected.append(data.ctrl.copy())
    np.testing.assert_array_equal(swim.force_commands(actions), expected)


def _jet_episode(actions, dt=0.004):
    trace = {"species": KEUPPIA, "action_names": list(swim.ACTION_NAMES)}
    return dict(decisions=len(actions), timestep_s=dt, **episode_saturation(trace, actions, []))


def test_episode_columns_distinguish_action_component_force_and_shared_jet_budget():
    actions = [[1.0, 0.0, 0.0, -1.0], [0.995, 0.0, 0.0, 0.2], [0.8, 0.8, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    row = _jet_episode(actions)
    assert row["jet_forward_saturated_share"] == 0.5 and row["arm_bend_saturated_share"] == 0.25
    assert row["saturated_action"] == "jet_forward" and row["saturated_action_fraction"] == 0.5
    assert row["jet_forward_force_command_saturated_share"] == 0.25
    assert row["pull_B_force_command_saturated_share"] == 0.25 and row["pull_A_force_command_saturated_share"] == 0.0
    assert row["pull_B_peak_abs_command_N"] == row["pull_B_command_limit_N"] == 0.16
    assert row["saturated_motor"] == "pull_B"  # tied with jet_forward: the first in model order
    assert row["jet_budget_N"] == row["jet_resultant_peak_N"] == 0.015
    assert row["jet_budget_mean_fraction"] == pytest.approx((1 + 0.995 + 1) / 4)
    assert row["jet_budget_saturated_share"] == 0.5
    assert row["jet_clipped_share"] == 0.25


def test_diagonal_jet_exhausts_the_budget_without_a_component_hitting_its_limit():
    row = _jet_episode([[0.8, 0.8, 0, 0]])
    assert not row["saturated_action"] and not row["saturated_motor"]
    assert row["jet_budget_saturated_share"] == row["jet_clipped_share"] == 1
    assert row["jet_budget_peak_fraction"] == pytest.approx(1.0)
    assert row["jet_forward_peak_abs_command_N"] == pytest.approx(0.015 / np.sqrt(2))
    summary = saturation_summary([row])
    assert summary["jet_budget_saturated_share"]["budget_N"] == 0.015
    block = saturation_block({"saturation": summary})
    assert "Shared jet budget of 0.015 N used 100.00%" in block
    assert "Rescaled to fit budget  100.00% of completed decisions" in block
    assert "torque" not in block.lower()


def _fin_episode(fractions, dt):
    trace = dict(
        species=FIN,
        action_names=["left_flap", "left_pitch", "right_flap", "right_pitch"],
        decision_s=0.1,
        timestep_s=dt,
        record_forces=True,
    )
    samples = [
        {f"{joint}_target_force_cap_share": f if joint == "left_flap" else 0 for joint in trace["action_names"]}
        for f in fractions
    ]
    row = episode_saturation(trace, [[0.0] * 4] * len(fractions), samples)
    return dict(decisions=len(fractions), timestep_s=dt, **row)


def test_substep_and_decision_rates_match_between_fin_hold_and_other_tasks():
    from examples.nanaimoteuthis_haggarti.motion_metrics import summarize_motion

    from .test_swimmer_motion_metrics import _trace

    trace = _trace("hold", 2)
    trace["samples"][1].update(saturation_fraction=[0.2, 0, 0, 0], any_limit_fraction=0.2)
    dedicated = summarize_motion(trace)
    common = _fin_episode([0.2, 0], 0.004)
    assert common["saturated_force"] == "left_flap"
    for row in (common, dedicated):
        assert row["left_flap_force_cap_share"] == 0.1
        assert row["left_flap_force_cap_count"] == 5 and row["physics_substeps"] == 50
        assert row["left_flap_force_cap_decision_share"] == 0.5
        assert row["left_flap_force_cap_decision_count"] == 1 and row["decisions"] == 2
    with pytest.raises(ValueError, match="Invalid fin cap fractions"):
        _fin_episode([0.01], 0.004)  # 1/4 of a substep cannot occur.


def test_summary_weights_episodes_equally_and_pools_counts_separately_by_integration_rate():
    latest = [_fin_episode([0.2, 0], 0.004), _fin_episode([0.4], 0.004), _fin_episode([0.03], 0.001)]
    summary = saturation_summary(latest)
    stats = summary["left_flap_force_cap_share"]
    assert stats["mean"] == pytest.approx((0.1 + 0.4 + 0.03) / 3)
    assert stats["worst"] == 0.4 and stats["episodes"] == 3
    assert stats["unit"] == "physics_substeps"
    assert stats["by_timestep"]["4ms"] == dict(timestep_s=0.004, physics_hz=250, hits=15, total=75)
    assert stats["by_timestep"]["1ms"] == dict(timestep_s=0.001, physics_hz=1000, hits=3, total=100)
    block = saturation_block({"saturation": summary})
    assert "17.67% of physics substeps" in block and "83.33% of completed decisions" in block
    assert "15/75 at 250 Hz, 3/100 at 1000 Hz" in block and "2/3 at 250 Hz, 1/1 at 1000 Hz" in block
    assert saturation_block({}) == ""


def test_a_recorded_fin_episode_carries_its_force_cap_shares():
    with SwimmingEnv(FIN, "hold", record_forces=True, on_episode=lambda trace: None) as env:
        env.reset(seed=0)
        _obs, _reward, _terminated, _truncated, info = env.step(np.ones(4, dtype=np.float32))
        sample = env.samples[-1]
    shares = {key: value for key, value in sample.items() if key.endswith("_force_cap_share")}
    assert set(shares) == {
        f"{name}_target_force_cap_share" for name in ("left_flap", "left_pitch", "right_flap", "right_pitch")
    }
    assert all(0.0 <= value <= 1.0 for value in shares.values())
    assert not any(key.endswith("_force_cap_share") for key in info)


@pytest.mark.parametrize("species", [FIN, KEUPPIA])
def test_the_swimmer_plant_report_prints_a_row_per_actuator(species, capsys):
    result = swim_plant_report.report(species, seconds=0.5)
    out = capsys.readouterr().out
    assert f"{species} actuator saturation over 0.5 s (5 completed decisions)" in out
    assert len(result.names) == len(result.shares) and all(0.0 <= share <= 1.0 for share in result.shares)
    for name in result.names:
        assert any(line.startswith(name) for line in out.splitlines())
    if species == KEUPPIA:
        assert "peak / limit (N)" in out and "Shared jet budget" in out
        assert "torque" not in out.lower()
    else:
        assert "/125" in out and "/5" in out and "decisions with any cap" in out


def test_probe_uses_the_applied_float32_jet_command():
    result = swim_plant_report.measure(KEUPPIA, seconds=0.3, amplitude=0.998999999999)
    forward = result.names.index("jet_forward")
    assert result.shares[forward] == result.measurements["jet_budget_saturated_share"] == 1.0
    assert result.peaks[forward] == float(np.float32(0.998999999999)) * swim.JET_N
    assert result.measurements["jet_clipped_share"] == 0.0


@pytest.mark.parametrize("species", [FIN, KEUPPIA])
@pytest.mark.parametrize("completed", [0, 1])
def test_probe_excludes_the_interrupted_attempt_from_both_clocks_and_every_share(monkeypatch, species, completed):
    original = SwimmingEnv.step

    def fault(env, action):
        if env.steps == completed:
            env.data.warning.number[0] = 1
            action[:] = 1
        return original(env, action)

    monkeypatch.setattr(SwimmingEnv, "step", fault)
    result = swim_plant_report.measure(species, seconds=0.5, amplitude=0.0)
    assert result.ended == "physics fault" and result.interrupted_decisions == 1
    assert result.attempted_decisions == completed + 1
    assert result.seconds == completed * 0.1 and result.decisions == completed
    if completed:
        assert result.measurements["saturated_action_fraction"] == 0
        if species == FIN:
            assert result.measurements["physics_substeps"] == 25
        else:
            assert result.measurements["jet_budget_saturated_share"] == 0
    else:
        assert np.isnan(result.shares).all() and "saturated_action_fraction" not in result.measurements
