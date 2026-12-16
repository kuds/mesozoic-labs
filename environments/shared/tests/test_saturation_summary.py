"""The notebook's per-stage actuator saturation block (``reporting.saturation_summary``), read from the eval ledger."""

from __future__ import annotations

import csv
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
    assert lines[-1].startswith(" After the env's command filter")
    assert "(tail_3_pitch_act)" in lines[-1]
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


def test_only_the_last_evaluation_is_read_and_nothing_saturating_says_so(tmp_path):
    rows = [
        {"timesteps": step, "saturated_actuator": name, "saturated_actuator_fraction": fraction}
        for step, name, fraction in ((100, "tail_act", 0.9), (200, "", 0.0), (200, "", 0.0))
    ]
    _write(tmp_path / "eval_episodes.csv", rows)
    block = render_saturation_summary(tmp_path)
    assert "at 200 timesteps, 2 episodes" in block and "tail_act" not in block
    assert block.endswith("  no actuator reached the threshold in any episode")


@pytest.mark.parametrize("content", [None, "timesteps,return\n1,2\n"])
def test_no_ledger_or_no_saturation_columns_print_nothing(tmp_path, content):
    if content is not None:
        (tmp_path / "eval_episodes.csv").write_text(content, encoding="utf-8")
    assert render_saturation_summary(tmp_path) == ""
