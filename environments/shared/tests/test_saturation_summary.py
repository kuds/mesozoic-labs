"""The notebook's per-stage actuator saturation block (``reporting.saturation_summary``), read from the eval ledger."""

from __future__ import annotations

import csv
import json
import math

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import print_stage_diagnostics
from environments.shared.reporting.saturation_summary import render_saturation_summary

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_a_real_hold_ledger_names_the_railed_tail_with_its_sign(tmp_path, monkeypatch, capsys):
    """A real T. rex hold evaluation whose policy holds tail_3_pitch_act at +1: the block names it, signed."""
    from .test_eval_diagnostics import _jittering_policy, _real_evaluation

    _real_evaluation(TYRANNOSAURUS_REX, tmp_path, monkeypatch, policy=_jittering_policy(), episodes=2)
    block = render_saturation_summary(tmp_path)
    lines = block.splitlines()
    assert lines[0].startswith("Actuator saturation — last evaluation (at ") and "timesteps, 2 episodes;" in lines[0]
    assert lines[1] == " Post-settle window, as the hold gate reads it:"
    assert lines[2].startswith("  tail_3_pitch_act +: 100.0% of window steps (episode mean), worst episode 100.0%")
    assert lines[2].endswith("over 10% in 2/2 episodes")
    # The T. rex low-passes its command at 10 Hz: the line after the filter is there too.
    assert lines[3].startswith(" After the env's command filter")
    assert "(tail_3_pitch_act)" in lines[3]
    print_stage_diagnostics(tmp_path, {}, model_id=TYRANNOSAURUS_REX)
    assert block in capsys.readouterr().out


def test_a_stage_without_a_settle_window_reads_the_report_window(tmp_path):
    rows = []
    for episode in range(4):
        hot = episode < 3
        rows.append(
            {
                "evaluation": 0,
                "timesteps": 50_000,
                "episode": episode,
                "saturated_actuator": "r_hip_pitch_act",
                "saturated_actuator_fraction": 0.3,
                "saturated_actuator_positive_share": 1.0,
                "settled_window_start_step": 50,
                "settled_saturated_actuator": "l_knee_act" if hot else "",
                "settled_saturated_actuator_fraction": 0.25 if hot else 0.0,
                "settled_saturated_actuator_positive_share": 0.0 if hot else math.nan,
            }
        )
    _write(tmp_path / "eval_episodes.csv", rows)
    lines = render_saturation_summary(tmp_path).splitlines()
    assert lines[1] == " This stage's gate has no settle window; read over a report window from step 50:"
    assert lines[2] == (
        "  l_knee_act -: the most saturated actuator in 3/4 episodes, 25.0% of window steps there (median), worst 25.0%"
    )
    # The reset transient's r_hip_pitch_act (the whole-episode column) is not named.
    assert "r_hip_pitch_act" not in "\n".join(lines)


def test_history_keeps_first_worst_and_selected_separate_from_a_clean_last_evaluation(tmp_path):
    rows = [
        {
            "timesteps": step,
            "saturated_actuator": "tail_act" if fraction else "",
            "saturated_actuator_fraction": fraction,
            "actuators_parked": 1 if parked else 0,
            "parked_actuators": parked,
        }
        for step, fraction, parked in (
            (400, 0.0, "hip_act+"),
            (100, 0.9, "hip_act-"),
            (100, 0.1, "hip_act-"),
            (200, 0.4, "hip_act-"),
            (200, 0.2, ""),
            (300, 0.0, ""),
            (400, 0.0, ""),
        )
    ]
    _write(tmp_path / "eval_episodes.csv", rows)
    (tmp_path / "handoff_in_training.json").write_text(
        json.dumps({"selected": "robust_best_model", "timesteps": 300, "first_scoring_timesteps": 100})
    )
    block = render_saturation_summary(tmp_path)
    assert "at 400 timesteps, 2 episodes" in block
    assert "no actuator reached the threshold in the measured episodes" in block
    assert "Training history (7/7 episodes measured) — 3 episodes over 10%" in block
    assert "First over at 100 steps — 1/2 over 10%, worst 90.0% (tail_act)" in block
    assert "Worst evaluation at 200 steps — 2/2 over 10%, worst 40.0%" in block
    assert "hip_act - in 2/4, hip_act + in 1/4" in block
    assert "Selected checkpoint robust_best_model at 300 steps — in-training evaluation, 0/1 over 10%" in block


def test_an_episode_ending_before_settle_has_no_saturation_measurement(tmp_path, monkeypatch):
    from .test_eval_diagnostics import _real_evaluation

    _real_evaluation(TYRANNOSAURUS_REX, tmp_path, monkeypatch, action=1.0, episodes=1)
    block = render_saturation_summary(tmp_path)
    assert "0/1 measured" in block and "unmeasured — no valid windows" in block
    assert "After the env's command filter — unmeasured" in block
    assert "no actuator reached" not in block


@pytest.mark.parametrize("settled", [False, True])
def test_unmeasured_windows_are_excluded_from_every_denominator(tmp_path, settled):
    rows = []
    prefix = "settled_" if settled else ""
    for step in (100, 200):
        for value in (0.2, 0.0, math.inf, math.nan, ""):
            rows.append(
                {
                    "timesteps": step,
                    "saturated_actuator_fraction": 1.0,
                    f"{prefix}saturated_actuator_fraction": value,
                    f"{prefix}saturated_actuator": "neck_act" if value else "",
                    "neck_act_saturated_share": value,
                    "filtered_saturated_actuator_fraction": 0.0 if value == 0.0 else math.nan,
                }
            )
    _write(tmp_path / "eval_episodes.csv", rows)
    block = render_saturation_summary(tmp_path)
    assert "5 episodes; 2/5 measured" in block
    assert ("most saturated actuator in 1/2 episodes" if settled else "over 10% in 1/2 episodes") in block
    assert "median 0.0% (1/5 measured)" in block
    assert "Training history (4/10 episodes measured) — 2 episodes over 10%" in block
    assert "Worst evaluation at 100 steps — 1/2 over 10%" in block


def test_empty_report_windows_cannot_fall_back_to_whole_episode_measurements(tmp_path):
    rows = [
        {
            "timesteps": step,
            "saturated_actuator_fraction": 0.9,
            "settled_saturated_actuator_fraction": math.nan,
            "actuators_parked": math.nan,
            "parked_actuators": "",
        }
        for step in (100, 200)
    ]
    _write(tmp_path / "eval_episodes.csv", rows)
    block = render_saturation_summary(tmp_path)
    assert "Training history unmeasured (0/2 episodes measured)" in block
    assert "0/2 evaluations measured) — unmeasured" in block
    assert "no actuator reached" not in block and "First over" not in block


@pytest.mark.parametrize("step", [200, 201, None, True])
def test_selected_checkpoint_requires_an_exact_recorded_step(tmp_path, step):
    _write(tmp_path / "eval_episodes.csv", [{"timesteps": 200, "saturated_actuator_fraction": 0.3}])
    (tmp_path / "handoff_in_training.json").write_text(json.dumps({"selected": "final", "timesteps": step}))
    line = render_saturation_summary(tmp_path).splitlines()[-1]
    assert "Selected checkpoint final" in line
    assert ("no training screen bound" if step in (200, 201) else "training step unavailable") in line


def test_a_stale_handoff_cannot_supply_another_checkpoints_result(tmp_path):
    _write(tmp_path / "eval_episodes.csv", [{"timesteps": 200, "saturated_actuator_fraction": 0.3}])
    (tmp_path / "handoff_in_training.json").write_text(json.dumps({"selected": "best_model", "timesteps": 200}))
    (tmp_path / "gate_verdict.json").write_text(json.dumps({"checkpoint": "models/stage1_final.zip"}))
    assert render_saturation_summary(tmp_path).endswith("training record differs from the gate verdict")


@pytest.mark.parametrize("content", [None, "timesteps,return\n1,2\n"])
def test_no_ledger_or_no_saturation_columns_print_nothing(tmp_path, content):
    if content is not None:
        (tmp_path / "eval_episodes.csv").write_text(content, encoding="utf-8")
    assert render_saturation_summary(tmp_path) == ""


@pytest.mark.parametrize("leading", [True, False])
def test_saturation_preserves_opposing_directions_in_either_order(tmp_path, leading):
    from environments.shared.gait.body_telemetry import SATURATED_SHARE_SUFFIX

    rows = [
        {
            "timesteps": 4,
            "rail_actuators": "knee" + sign,
            "saturated_actuator": "knee" if leading and sign == "+" else "hip",
            "saturated_actuator_positive_share": 1.0,
            "saturated_actuator_fraction": 0.7,
            f"knee{SATURATED_SHARE_SUFFIX}": 0.5,
        }
        for sign in ("+", "-")
    ]
    for order in (rows, rows[::-1]):
        _write(tmp_path / "eval_episodes.csv", order)
        assert "knee +/-: 50.0%" in render_saturation_summary(tmp_path)
