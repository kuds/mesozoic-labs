"""Report-only actuator saturation for the two marine swimmers (no reward, task or plant change)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from examples.keuppia_levante import swim
from examples.shared.swim_report import _saturation, saturation_block, saturation_summary


def test_the_keuppia_normalized_motor_commands_match_apply_action():
    """The report's map is the plant's: ctrl / limit after apply_action, for every motor."""
    import mujoco

    model = swim.load_swimmer()
    data = mujoco.MjData(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    assert tuple(names) == swim.MOTOR_NAMES
    limits = np.array([swim.TENDON_N] * 3 + [swim.JET_N] * 3)
    rng = np.random.default_rng(0)
    actions = np.clip(rng.normal(0.0, 0.8, (50, 4)), -1, 1)
    actions[0] = [1.0, 0.0, 0.0, -1.0]
    expected = []
    for action in actions:
        swim.apply_action(model, data, action, 0)
        expected.append(data.ctrl / limits)
    assert np.allclose(swim.normalized_motor_commands(actions), np.asarray(expected), rtol=0, atol=1e-15)


def test_episode_columns_per_action_motor_and_force_cap():
    actions = [[1.0, 0.0, 0.0, -1.0], [0.995, 0.0, 0.0, 0.2], [0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    trace = {"species": "keuppia_levante", "action_names": list(swim.ACTION_NAMES)}
    row = _saturation(trace, actions, [])
    assert row["jet_forward_saturated_share"] == 0.5 and row["arm_bend_saturated_share"] == 0.25
    assert row["saturated_action"] == "jet_forward" and row["saturated_action_fraction"] == 0.5
    # The motors read the torque the plant applies: 0.995 commands 0.995 of the jet budget, under the 0.999 cap.
    assert row["jet_forward_torque_saturated_share"] == 0.25
    assert row["pull_B_torque_saturated_share"] == 0.25 and row["pull_A_torque_saturated_share"] == 0.0
    assert row["saturated_motor"] == "pull_B"  # tied with jet_forward: the first in model order
    fin = {
        "species": "nanaimoteuthis_haggarti",
        "action_names": ["left_flap", "left_pitch", "right_flap", "right_pitch"],
    }
    samples = [{"left_flap_target_force_cap_share": v, "left_pitch_target_force_cap_share": 0.0} for v in (0.2, 0.4)]
    row = _saturation(fin, [[0.0] * 4, [0.0] * 4], samples)
    assert row["left_flap_target_force_cap_share"] == pytest.approx(0.3)
    assert row["saturated_force"] == "left_flap_target"
    assert row["saturated_action"] == "" and row["saturated_action_fraction"] == 0.0
    assert "jet_forward_torque_saturated_share" not in row


def test_the_summary_and_notebook_block_rank_the_most_saturated_first():
    latest = [
        {"jet_forward_saturated_share": 0.5, "arm_bend_saturated_share": 0.1, "pull_B_torque_saturated_share": 0.2},
        {"jet_forward_saturated_share": 0.3, "arm_bend_saturated_share": 0.0, "pull_B_torque_saturated_share": 0.0},
    ]
    summary = saturation_summary(latest)
    assert list(summary)[0] == "jet_forward_saturated_share"
    assert summary["jet_forward_saturated_share"] == {"mean": 0.4, "worst": 0.5, "episodes": 2}
    block = saturation_block({"saturation": summary})
    assert block.splitlines()[1] == " Commands at |a| >= 0.99:"
    assert "  jet_forward: 40.0% of decisions (episode mean), worst episode 50.0%, over 2 episodes" in block
    assert " Torque motors at their limit (normalized torque; no force limit):" in block
    assert "  pull_B: 10.0% of decisions" in block
    assert saturation_block({}) == ""


def test_a_recorded_fin_episode_carries_its_force_cap_shares():
    from examples.shared.swimming import SwimmingEnv

    with SwimmingEnv("nanaimoteuthis_haggarti", "hold", record_forces=True, on_episode=lambda trace: None) as env:
        env.reset(seed=0)
        _obs, _reward, _terminated, _truncated, info = env.step(np.ones(4, dtype=np.float32))
        sample = env.samples[-1]
    shares = {key: value for key, value in sample.items() if key.endswith("_force_cap_share")}
    assert set(shares) == {
        f"{name}_target_force_cap_share" for name in ("left_flap", "left_pitch", "right_flap", "right_pitch")
    }
    assert all(0.0 <= value <= 1.0 for value in shares.values())
    assert not any(key.endswith("_force_cap_share") for key in info)  # the info dict (and so the reward) is untouched


@pytest.mark.parametrize("species", ["nanaimoteuthis_haggarti", "keuppia_levante"])
def test_the_swimmer_plant_report_prints_a_row_per_actuator(species, capsys):
    from examples.shared.swim_plant_report import report

    result = report(species, seconds=0.5)
    out = capsys.readouterr().out
    assert f"{species} actuator saturation over 0.5 s (5 decisions)" in out
    assert len(result.names) == len(result.shares) and all(0.0 <= share <= 1.0 for share in result.shares)
    for name in result.names:
        assert any(line.startswith(name) for line in out.splitlines())
    if species == "keuppia_levante":
        assert "normalized torque" in out and set(result.kinds) == {"motor"}
    else:
        assert set(result.kinds) == {"servo"}


def test_a_full_amplitude_jet_reaches_its_limit():
    from examples.shared.swim_plant_report import measure

    result = measure("keuppia_levante", seconds=0.3, amplitude=1.0)
    assert result.shares[result.names.index("jet_forward")] == 1.0
