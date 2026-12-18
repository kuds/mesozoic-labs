"""Training-history reductions, checkpoint readers and rendering on synthetic ledgers."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from environments.shared.reporting import training_history as th
from environments.shared.scripts import plot_training_history as script

pytest.importorskip("matplotlib")

FEET = ("r", "l")
STEP = 2048
#: The columns a T. rex row carries that the report reads (a subset of the real 68).
COLUMNS = [
    "evaluation",
    "timesteps",
    "episode",
    "env",
    "return",
    "length",
    "full_horizon",
    "cause",
    "screen_v2_clean",
    "screen_v2_reasons",
    "saturated_actuator",
    "saturated_actuator_fraction",
    "saturated_actuator_positive_share",
    "saturated_actuator_ties",
    "actuators_saturated",
    *[f"{foot}_{suffix}" for foot in FEET for suffix in th.FOOT_SUFFIXES],
    *th.BODY_COLUMNS,
    "leg_q_l_minus_r_hip_pitch_deg",
    "leg_q_l_r_mean_hip_pitch_deg",
    "leg_q_l_minus_r_knee_deg",
    "leg_q_l_minus_r_ankle_deg",
]


def _episode(evaluation: int, episode: int, *, fell: bool = False, saturated: bool = False, **values: Any) -> dict:
    row: dict[str, Any] = {column: 0.0 for column in COLUMNS}
    reasons = (["horizon"] if fell else []) + (["max_actuator_saturation_fraction: 0.31 > 0.1"] if saturated else [])
    row.update(
        evaluation=evaluation,
        timesteps=(evaluation + 1) * STEP,
        episode=episode,
        env=0,
        length=400 if fell else 1000,
        full_horizon=0 if fell else 1,
        cause="nosedive" if fell else "truncated",
        screen_v2_clean=0 if (fell or saturated) else 1,
        screen_v2_reasons=";".join(reasons),
        saturated_actuator="tail_3_pitch_act" if saturated else "",
        saturated_actuator_fraction=0.31 if saturated else 0.0,
        saturated_actuator_positive_share=1.0 if saturated else math.nan,
        actuators_saturated=1 if saturated else 0,
    )
    row["return"] = 100.0 + episode
    row.update(values)
    return row


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("nan" if isinstance(v, float) and math.isnan(v) else v) for key, v in row.items()})


def _stage(tmp_path: Path, *, saturated: list[int] | None = None, name: str = "run_a") -> Path:
    """A stage directory of 10-episode evaluations; evaluation k has ``saturated[k]`` saturation-flagged episodes."""
    saturated = saturated if saturated is not None else [0, 6, 7, 0]
    stage = tmp_path / "runs" / name / "01_hold"
    rows = []
    for evaluation, count in enumerate(saturated):
        for episode in range(10):
            rows.append(
                _episode(
                    evaluation,
                    episode,
                    fell=episode == 9 and evaluation == 0,
                    saturated=episode < count,
                    r_foot_cop_fore_aft=0.1 * evaluation + (0.02 if episode % 2 else -0.02),
                    l_foot_cop_fore_aft=-0.05,
                    r_sole_cop_fore_aft=0.3,
                    l_sole_cop_fore_aft=0.25,
                    leg_q_l_minus_r_ankle_deg=float(episode),
                    max_sole_tilt_deg=0.5 + 0.1 * episode,
                )
            )
    _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
    train = [
        {"timesteps": step, "env": 0, "length": 1000, "return": 1.0, "cause": cause}
        for step, cause in [
            (100, "nosedive"),
            (2048, "truncated"),
            (3000, "truncated"),
            (4096, "fallen"),
            (9000, "truncated"),
        ]
    ]
    _write_csv(stage / th.TRAIN_EPISODES_FILENAME, train)
    config = {
        "species": "tyrannosaurus_rex",
        "embodiment": "anatomical",
        "run": {"seed": 42},
        "curriculum": {
            "max_sole_cop_fore_aft": 0.8,
            "max_sole_tilt_deg": 2.0,
            "max_sole_corner_lift_m": 0.004,
            "max_actuator_saturation_fraction": 0.1,
        },
        "reward_weights": {
            "stance_cop_band_weight": 0.3,
            "stance_cop_band_lower": -0.6,
            "stance_cop_band_upper": 0.4,
            "stance_cop_band_pad_lower": -0.65,
            "stance_cop_band_pad_upper": 0.65,
        },
    }
    (stage / th.STAGE_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
    return stage


class TestReductions:
    def test_recorded_clock_and_maximum_use_the_same_survival_population(self, tmp_path):
        stage = _stage(tmp_path)
        np.savez(stage / "evaluations.npz", max_episode_steps=80, control_dt_s=0.02)
        rows = [
            _episode(0, index, length=length, cause=cause, max_sole_tilt_deg=tilt)
            for index, (length, cause, tilt) in enumerate(
                [(80, "truncated", 1), (80, "truncated", 9), (80, "fallen", 35), (79, "truncated", 40)]
            )
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        run = th.load_run_history(stage, read_std=False)
        run.checkpoint_steps["final"] = STEP
        doc = th.summary([run], title="t", marks=["final"], smooth=1)
        record = doc["runs"][0]
        assert record["horizon_s"] == pytest.approx(1.6)
        final, screen = record["checkpoint_table"]
        assert final["checkpoint_role"] == "final" and final["evaluation_role"] is None
        assert screen["evaluation_role"] == "in_training_screen" and screen["full_horizon"] == 2
        assert (
            screen["foot_cop_outside_band_n"]
            == screen["full_horizon"]
            == record["gait_ledger"]["window"]["full_horizon_episodes"]
        )
        assert screen["max_sole_tilt_deg"] == 5 and screen["max_sole_tilt_deg_worst"] == 9
        assert screen["max_sole_tilt_deg_over_bar_n"] == 2 and screen["max_sole_tilt_deg_over_bar"] == 1
        html = th.render_html(doc, [])
        assert "<th>tilt bar n</th><th>over tilt bar</th>" in html
        assert "mean max tilt (deg)" in html and "max tilt (deg)" in html
        assert "horizon (s)" in html and "in-training screen step" in html

    def test_no_evidence_is_not_a_surviving_or_zero_over_bar_episode(self):
        rows = [{"timesteps": "8", "full_horizon": "", "max_sole_tilt_deg": "9"}]
        history = th.reduce_evaluations(list(rows[0]), rows, bars={"max_sole_tilt_deg": 2.0})
        assert np.isnan(history["full_horizon"][0])
        assert np.isnan(history["max_sole_tilt_deg_over_bar"][0])
        assert history["max_sole_tilt_deg_over_bar_n"].tolist() == [0]
        assert history["columns"]["max_sole_tilt_deg"]["n"].tolist() == [0]

    def test_structured_stage_joins_training_records_to_the_run_and_checkpoint(self, tmp_path):
        from environments.shared.reporting.saturation_summary import render_saturation_summary

        source = _stage(tmp_path)
        root = tmp_path / "run_b"
        stage = root / "stages" / "01_hold"
        for folder in ("config", "training", "evaluation", "checkpoints"):
            (stage / folder).mkdir(parents=True)
        (root / "provenance.json").write_text('{"artifact_layout":"stages/v1","report_layout":"run/v1"}')
        (source / "stage_config.json").rename(stage / "config/stage_config.json")
        for name in ("eval_episodes.csv", "train_episodes.csv"):
            (source / name).rename(stage / "training" / name)
        (stage / "training/progress.json").write_text('{"status":"complete"}')
        (stage / "checkpoints/stage1_2048_steps.zip").touch()
        (stage / "evaluation/handoff_in_training.json").write_text('{"selected":"stage1_2048_steps","timesteps":2048}')

        run = th.load_run_history(stage, read_std=False)
        assert run.label == "run_b"
        assert run.seed == 42 and run.status == "complete"
        assert run.steps.tolist() == [STEP, 2 * STEP, 3 * STEP, 4 * STEP]
        assert run.training is not None
        assert run.saved_checkpoints[0]["timesteps"] == STEP
        assert "Selected checkpoint stage1_2048_steps at 2,048 steps" in render_saturation_summary(stage)

    def test_counts_per_evaluation(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.steps.tolist() == [STEP, 2 * STEP, 3 * STEP, 4 * STEP]
        assert run.series("episodes").tolist() == [10, 10, 10, 10]
        assert run.series("falls").tolist() == [1, 0, 0, 0]
        # Clean: not fallen and not saturated.
        assert run.series("clean").tolist() == [9, 4, 3, 10]
        assert run.series("saturated").tolist() == [0, 6, 7, 0]
        assert run.series("mean_return").tolist() == pytest.approx([104.5] * 4)

    def test_per_foot_means_and_spread_over_full_horizon_episodes(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.feet == ["r", "l"]
        # Evaluation 0 drops its fallen episode 9 (odd: +0.02), leaving five -0.02 and four +0.02.
        mean0 = (5 * -0.02 + 4 * 0.02) / 9
        assert run.column("r_foot_cop_fore_aft")[0] == pytest.approx(mean0)
        assert run.column("r_foot_cop_fore_aft")[1:].tolist() == pytest.approx([0.1, 0.2, 0.3])
        assert run.column("r_foot_cop_fore_aft", "std")[1] == pytest.approx(0.02)
        assert run.column("l_foot_cop_fore_aft").tolist() == pytest.approx([-0.05] * 4)
        assert run.column("r_sole_cop_fore_aft", "n")[0] == 9
        assert run.column("max_sole_tilt_deg", "max")[0] == pytest.approx(0.5 + 0.1 * 8)
        assert run.column("max_sole_tilt_deg", "max")[1] == pytest.approx(0.5 + 0.1 * 9)

    def test_left_minus_right_differences(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.lr == {
            "hip_pitch": "leg_q_l_minus_r_hip_pitch_deg",
            "knee": "leg_q_l_minus_r_knee_deg",
            "ankle": "leg_q_l_minus_r_ankle_deg",
        }
        assert run.column("leg_q_l_minus_r_ankle_deg")[1] == pytest.approx(4.5)
        assert run.column("leg_q_l_minus_r_ankle_deg", "std")[1] == pytest.approx(np.std(np.arange(10.0)))
        assert run.column("leg_q_l_minus_r_ankle_deg")[0] == pytest.approx(4.0)  # episode 9 fell
        # The mirror-even mean is not a left-minus-right column, and hip roll is not recorded at all.
        assert "leg_q_l_r_mean_hip_pitch_deg" not in run.evaluations["columns"]
        assert not any("hip_roll" in column for column in run.evaluations["columns"])
        assert any("Hip roll" in note for note in th.NOT_RECORDED)

    def test_training_falls_per_window(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        training = run.training
        assert training is not None and training["window_timesteps"] == th.TRAINING_WINDOW_TIMESTEPS
        header = ["timesteps", "cause"]
        rows = [{"timesteps": str(s), "cause": c} for s, c in [(10, "nosedive"), (10, "truncated"), (25, "fallen")]]
        windows = th.reduce_training(header, rows, window=10)
        # The last window ends at its last episode (25), not at its nominal edge (30).
        assert windows["window_end"].tolist() == [10, 20, 25] and windows["last_episode_step"] == 25
        assert windows["episodes"].tolist() == [2, 0, 1]
        assert windows["falls"].tolist() == [1, 0, 1]
        assert windows["fall_fraction"][0] == 0.5 and math.isnan(windows["fall_fraction"][1])

    def test_unknown_causes_preserve_counts_but_withhold_fall_rates(self):
        rows = [
            {"timesteps": "1", "cause": "truncated"},
            {"timesteps": "5", "cause": " Unknown "},
            {"timesteps": "12", "cause": "fallen"},
        ]
        windows = th.reduce_training(list(rows[0]), rows, window=10)
        assert windows["episodes"].tolist() == [2, 1]
        assert np.isnan(windows["falls"][0]) and np.isnan(windows["fall_fraction"][0])
        assert windows["falls"][1] == windows["fall_fraction"][1] == 1

    def test_the_last_training_window_does_not_stretch_the_run(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        # train_episodes.csv ends at step 9,000, inside the first 262,144-step window.
        assert run.training["window_end"].tolist() == [9000] and run.last_step == 9000

    def test_full_horizon_falls_back_to_cause(self, tmp_path):
        stage = tmp_path / "cause_only" / "01_hold"
        rows = [
            {"timesteps": STEP, "cause": cause, "r_foot_cop_fore_aft": value, "l_foot_cop_fore_aft": 0.0}
            for cause, value in [("truncated", 0.2), ("truncated", 0.4), ("nosedive", 0.9)]
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows)
        run = th.load_run_history(stage, read_std=False)
        assert run.series("falls").tolist() == [1] and run.series("full_horizon").tolist() == [2]
        assert run.column("r_foot_cop_fore_aft").tolist() == pytest.approx([0.3])  # the fall left out

    def test_clean_and_saturated_count_the_judged_episodes_only(self, tmp_path):
        stage = tmp_path / "judged" / "01_hold"
        rows = [
            _episode(0, 0),
            _episode(0, 1, saturated=True),
            {**_episode(0, 2, saturated=True), "screen_v2_clean": math.nan},  # not judged: neither clean nor flagged
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        run = th.load_run_history(stage, read_std=False)
        assert run.series("episodes").tolist() == [3]
        assert run.series("screen_episodes").tolist() == run.series("saturation_episodes").tolist() == [2]
        assert run.saturation["episodes_per_evaluation"] == [2]
        assert run.series("clean").tolist() == [1] and run.series("saturated").tolist() == [1]

    def test_reason_keys_take_the_name_before_a_colon(self):
        assert th.reason_keys("horizon; max_actuator_saturation_fraction: 0.3 > 0.1;") == {
            "horizon",
            "max_actuator_saturation_fraction",
        }
        assert th.reason_keys("") == set() and th.reason_keys(None) == set()

    def test_bars_and_band_from_stage_config(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.bars["max_sole_cop_fore_aft"] == 0.8 and run.bars["max_actuator_saturation_fraction"] == 0.1
        assert run.bars["max_foot_cop_fore_aft"] is None
        assert run.band_active and run.band["stance_cop_band_upper"] == 0.4
        assert run.model_id is not None and run.seed == 42 and run.label == "run_a"


class TestRailsAndBand:
    def _ledger(self, tmp_path: Path, name: str = "rail", band: bool = True) -> Path:
        """One evaluation of 10: every signed pad mean near 0, three episodes over the 0.8 pad rail (one fell)."""
        stage = _stage(tmp_path, saturated=[0], name=name)
        rows = []
        for episode in range(10):
            sign = 1.0 if episode % 2 else -1.0
            rail = {0: 0.95, 1: 0.9, 2: 0.85, 3: 0.81}.get(episode, 0.3)
            rows.append(
                _episode(
                    0,
                    episode,
                    fell=episode == 3,
                    r_sole_cop_fore_aft=sign * 0.5,
                    l_sole_cop_fore_aft=-sign * 0.5,
                    max_sole_cop_fore_aft=rail,
                    r_foot_cop_fore_aft=0.6 if episode == 4 else (-0.7 if episode == 5 else 0.0),
                    l_foot_cop_fore_aft=math.nan if episode == 6 else 0.1,
                    max_sole_tilt_deg=2.5 if episode == 7 else 1.0,
                    max_sole_corner_lift_m=0.005 if episode in (7, 8) else 0.001,
                )
            )
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        if not band:
            config = json.loads((stage / th.STAGE_CONFIG_FILENAME).read_text())
            del config["reward_weights"]
            (stage / th.STAGE_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
        return stage

    def test_over_bar_counts_read_each_episode_not_the_signed_mean(self, tmp_path):
        run = th.load_run_history(self._ledger(tmp_path), read_std=False)
        # The signed per-foot means cancel to about 0 ...
        assert abs(run.column("r_sole_cop_fore_aft")[0]) < 0.12 and abs(run.column("l_sole_cop_fore_aft")[0]) < 0.12
        # ... while three full-horizon episodes fail the 0.8 rail (episode 3 also does, but fell).
        assert run.series("max_sole_cop_fore_aft_over_bar").tolist() == [3]
        assert run.series("max_sole_cop_fore_aft_over_bar_fraction")[0] == pytest.approx(3 / 9)
        assert run.column("max_sole_cop_fore_aft", "max")[0] == pytest.approx(0.95)
        assert run.series("max_sole_tilt_deg_over_bar").tolist() == [1]
        assert run.series("max_sole_corner_lift_m_over_bar").tolist() == [2]
        # No stage declares max_foot_cop_fore_aft's bar, so it has no count.
        assert run.series("max_foot_cop_fore_aft_over_bar") is None and run.bars["max_foot_cop_fore_aft"] is None
        row = th.checkpoint_rows(run, [STEP])[0]
        assert row["max_sole_cop_fore_aft_over_bar"] == 3 and row["max_sole_cop_fore_aft_worst"] == pytest.approx(0.95)

    def test_an_unloaded_pair_does_not_count_as_inside_the_band(self):
        data = th.band_counts(
            [[{"r_foot_cop_fore_aft": "nan"}], [{}, {"r_foot_cop_fore_aft": "0"}]],
            ["r", "l"],
            {"lower": -0.6, "upper": 0.4},
        )
        assert data["foot_cop_outside_band_n"].tolist() == [0, 1]
        assert np.isnan(data["foot_cop_outside_band"][0]) and data["foot_cop_outside_band"][1] == 0

    def test_band_counts_use_the_run_s_own_edges(self, tmp_path):
        run = th.load_run_history(self._ledger(tmp_path), read_std=False)
        # Episode 4 (+0.6 > +0.4) and 5 (-0.7 < -0.6) leave [-0.6, +0.4]; episode 6's unloaded left foot is not outside.
        assert run.series("foot_cop_outside_band").tolist() == [2]
        assert run.series("sole_cop_outside_pad_band").tolist() == [0]
        assert run.band_edges == {"lower": -0.6, "upper": 0.4, "pad_lower": -0.65, "pad_upper": 0.65}
        assert "own band" in run.band_edges_source

    def test_a_run_without_a_band_is_counted_against_the_reference(self, tmp_path):
        banded = th.load_run_history(self._ledger(tmp_path, "a"), read_std=False)
        control = th.load_run_history(self._ledger(tmp_path, "b", band=False), read_std=False)
        assert control.series("foot_cop_outside_band") is None and not control.band_edges
        assert th.reference_band([banded, control]) == banded.band_edges
        th.apply_reference_band([banded, control])
        assert control.series("foot_cop_outside_band").tolist() == [2]
        assert "reference" in control.band_edges_source and "own band" in banded.band_edges_source
        assert not control.band_active


class TestSaturationAlarm:
    def test_flags_and_alarms(self):
        steps = list(range(1, 10))
        result = th.saturation_alarms(steps, [0, 3, 5, 4, 5, 6, math.nan, 5, 5])
        assert result["first_saturated_episode_at"] == 2
        assert result["flagged"] == [3, 5, 6, 8, 9]
        assert result["first_flagged_at"] == 3
        # 3 stands alone; 5-6 and 8-9 are runs (the NaN at 7 ends the first); each alarms at its second evaluation.
        assert [r["alarm_at"] for r in result["runs"]] == [6, 9]
        assert result["first_alarm_at"] == 6 and result["alarm"]

    def test_no_alarm_without_two_in_a_row(self):
        result = th.saturation_alarms([1, 2, 3, 4], [5, 0, 9, 4])
        assert result["flagged"] == [1, 3] and not result["alarm"] and result["first_alarm_at"] is None

    def test_an_evaluation_size_other_than_ten_is_said(self):
        assert "note" not in th.saturation_alarms([1, 2], [5, 5], episodes=[10, 10])
        result = th.saturation_alarms([1, 2], [5, 5], episodes=[40, 40])
        assert result["episodes_per_evaluation"] == [40] and "40" in result["note"] and result["alarm"]

    def test_the_rule_reads_the_ledger(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path, saturated=[0, 3, 5, 6, 0, 5]), read_std=False)
        assert run.saturation["first_saturated_episode_at"] == 2 * STEP
        assert run.saturation["flagged"] == [3 * STEP, 4 * STEP, 6 * STEP]
        assert run.saturation["first_alarm_at"] == 4 * STEP


class TestNamedActuators:
    """The flagged episodes by the actuator each names (``saturated_actuator``) and its sign, per evaluation."""

    def _ledger(self, tmp_path: Path, name: str = "named") -> Path:
        stage = _stage(tmp_path, saturated=[0, 6, 7, 0], name=name)
        rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
        for row in rows:
            evaluation, episode = int(row["evaluation"]), int(row["episode"])
            if evaluation == 2 and episode in (0, 1):
                row.update(saturated_actuator="r_ankle_act", saturated_actuator_positive_share="0.0")
            if evaluation == 2 and episode == 2:
                row.update(saturated_actuator_positive_share="0.25")  # bang-bang: both signs
            if evaluation == 2 and episode == 3:
                row.update(saturated_actuator="", saturated_actuator_fraction="nan")  # an unmeasured window
            if evaluation == 2 and episode == 4:
                row.update(saturated_actuator="", saturated_actuator_fraction="")  # a row from before the column
            if evaluation == 3 and episode == 0:
                row.update(saturated_actuator="l_knee_act", saturated_actuator_fraction="0.05")  # under the bar
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        return stage

    def test_flagged_episodes_by_actuator_and_sign_per_evaluation(self, tmp_path):
        run = th.load_run_history(self._ledger(tmp_path), read_std=False)
        assert run.evaluations["flagged_actuators"] == [
            {},
            {"tail_3_pitch_act +": 6},
            {
                "r_ankle_act -": 2,
                "tail_3_pitch_act +": 2,
                "(not recorded)": 1,
                "(unmeasured)": 1,
                "tail_3_pitch_act +/-": 1,
            },
            {},  # an episode naming an actuator under the bar is not flagged
        ]
        assert sum(run.evaluations["flagged_actuators"][2].values()) == run.series("saturated")[2] == 7
        assert th.saturation_sign(1.0) == "+" and th.saturation_sign(0.0) == "-" and th.saturation_sign(0.5) == "+/-"
        assert th.most_named({"b +": 2, "a -": 2, "c +": 1}) == "a -" and th.most_named({}) is None
        # The two numeric columns are reduced; the name and its share are read per flagged episode, as text.
        named = list(th.SATURATED_ACTUATOR_COLUMNS)
        assert th.reduced_columns(named) == ["saturated_actuator_fraction", "actuators_saturated"]
        # The fraction is reduced like a rail: over the full-horizon episodes, mean and worst.
        assert run.column("saturated_actuator_fraction")[1] == pytest.approx(0.6 * 0.31)
        assert run.column("saturated_actuator_fraction", "max")[1] == pytest.approx(0.31)

    def test_the_most_named_actuator_is_counted_over_its_signs(self):
        # The tail split over + and +/- (10) outnumbers the ankle of one sign (6): named, with the sign most carry.
        split = {"r_ankle_act -": 6, "tail_3_pitch_act +": 4, "tail_3_pitch_act +/-": 4}
        assert th.most_named(split) == "tail_3_pitch_act +/-"
        assert th.most_named({"tail_3_pitch_act +": 15, "tail_3_pitch_act +/-": 14, "r_ankle_act -": 16}) == (
            "tail_3_pitch_act +"
        )
        assert th.most_named({"a +": 2, "a -": 2}) == "a +/-"  # the signs tied
        # A named actuator before one naming none on a tie, whichever sorts first.
        assert th.most_named({"tail_3_pitch_act +": 1, th.NOT_RECORDED_ACTUATOR: 1}) == "tail_3_pitch_act +"
        assert th.most_named({th.UNMEASURED_ACTUATOR: 2, "z_act -": 2}) == "z_act -"
        assert th.most_named({th.UNMEASURED_ACTUATOR: 2, th.NOT_RECORDED_ACTUATOR: 1}) == th.UNMEASURED_ACTUATOR
        assert th.most_named({"a +": 0}) is None
        # A label only the tie of signs gives still has a colour for the cell it is drawn in, after the counted ones.
        tied = th.RunHistory(stage_dir=Path("t"), label="t")
        tied.evaluations["flagged_actuators"] = [{"a +": 1, "a -": 1}, None]
        assert list(th._named_colours([tied])) == ["a +", "a -", "a +/-"]

    def test_the_alarm_names_the_actuator_its_flagged_episodes_name_most(self, tmp_path):
        run = th.load_run_history(self._ledger(tmp_path), read_std=False)
        (alarm,) = run.saturation["runs"]
        assert alarm["alarm_at"] == 3 * STEP and alarm["named"] == "tail_3_pitch_act +"
        assert alarm["actuators"] == {
            "tail_3_pitch_act +": 8,
            "r_ankle_act -": 2,
            "(not recorded)": 1,
            "(unmeasured)": 1,
            "tail_3_pitch_act +/-": 1,
        }

    @pytest.mark.parametrize("final_step", [4 * STEP, 9000])
    def test_final_never_borrows_the_last_screen(self, tmp_path, final_step):
        run = th.load_run_history(self._ledger(tmp_path), read_std=False)
        run.checkpoint_steps.update(robust_best=2 * STEP, best=3 * STEP, final=final_step)
        rows = {row["at"]: row for row in th.checkpoint_rows(run, th.resolve_marks(["final"], [run]))}
        assert rows["robust_best"]["flagged_actuators"] == {"tail_3_pitch_act +": 6}
        assert rows["best"]["flagged_actuators"]["r_ankle_act -"] == 2
        final = rows[f"J {final_step:,} (final)"]
        assert final["evaluation_timesteps"] is None
        assert {"clean", "saturated", "flagged_actuators"}.isdisjoint(final)
        assert rows["last evaluation"]["evaluation_timesteps"] == 4 * STEP
        assert rows["last evaluation"]["flagged_actuators"] == {}
        assert rows["robust_best"]["saturated_actuator_fraction_worst"] == pytest.approx(0.31)

    def test_the_json_html_and_saturation_page_carry_it(self, tmp_path):
        stage = self._ledger(tmp_path)
        out = tmp_path / "reports" / "named"
        assert script.main([str(stage), "--out", str(out), "--no-std", "--dpi", "30", "--mark-steps", "final"]) == 0
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        record = document["runs"][0]
        assert record["evaluations"]["flagged_actuators"][1] == {"tail_3_pitch_act +": 6}
        assert record["saturation"]["runs"][0]["named"] == "tail_3_pitch_act +"
        assert record["checkpoint_table"][-1]["flagged_actuators"] == {}
        assert "flagged_actuators" in document["rules"]
        assert record["evaluations"]["columns"]["saturated_actuator_fraction"]["max"][1] == pytest.approx(0.31)
        text = (out / th.HTML_FILENAME).read_text(encoding="utf-8")
        assert "flagged by actuator" in text and "(tail_3_pitch_act +)" in text
        run = th.load_run_history(stage, read_std=False)
        context = th._make_context([run], marks=[], smooth=5)
        spec = {page.name: page for page in th.PAGES}["02_saturation"]
        figure = th._page_figure(spec, context, title="t", dpi=30, width=12.0)
        saturated, named, fraction = figure.axes[:3]
        # Stacked raw counts per evaluation: the bars of one evaluation sum to its flagged episodes.
        heights = {}
        for patch in named.patches:
            key = round(patch.get_x() + patch.get_width() / 2, 6)
            heights[key] = heights.get(key, 0.0) + patch.get_height()
        assert sorted(heights.values()) == [6.0, 7.0]
        legend = [text.get_text() for text in named.get_legend().get_texts()]
        assert legend[0] == "tail_3_pitch_act + (8)" and "r_ankle_act - (2)" in legend
        assert any("(tail_3_pitch_act +)" in text.get_text() for text in saturated.texts)  # the alarm, labelled
        assert any("max_actuator_saturation_fraction bar 0.1" in text.get_text() for text in fraction.texts)
        caption = th.render_pages([run], title="t", marks=[], dpi=30)[0][1].caption
        assert "saturated_actuator" in caption and "records no" not in caption

    def test_a_comparison_colours_each_cell_by_the_actuator_most_named(self, tmp_path):
        from matplotlib.colors import to_rgba

        other = _stage(tmp_path, saturated=[0, 0, 5, 0], name="b")
        rows = list(csv.DictReader((other / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
        for row in rows:
            if row["saturated_actuator"]:
                row.update(saturated_actuator="r_ankle_act", saturated_actuator_positive_share="0.0")
        _write_csv(other / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        runs = [
            th.load_run_history(self._ledger(tmp_path, "a"), label="a", read_std=False),
            th.load_run_history(other, label="b", read_std=False),
        ]
        context = th._make_context(runs, marks=[], smooth=5)
        assert list(context.named_colours)[:2] == ["tail_3_pitch_act +", "r_ankle_act -"]
        figure = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0)
        strip = figure.axes[1]
        colours = [tuple(patch.get_facecolor()) for patch in strip.patches]
        tail, ankle = (to_rgba(context.named_colours[label]) for label in ("tail_3_pitch_act +", "r_ankle_act -"))
        # a: evaluation 1, then evaluation 2 (the tail in three episodes, + and +/-, before the ankle in two); b: 2.
        assert colours == [tail, tail, ankle]
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert "flagged: tail_3_pitch_act +" in labels and "flagged: r_ankle_act -" in labels
        # The key lists only the colours a cell is drawn in: a's one +/- episode never colours one.
        assert not any("+/-" in label or "(unmeasured)" in label for label in labels)

    def test_an_older_ledger_is_an_absent_series(self, tmp_path):
        stage = _stage(tmp_path, name="old")
        older = [column for column in COLUMNS if column not in th.SATURATED_ACTUATOR_COLUMNS]
        rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, older)
        run = th.load_run_history(stage, read_std=False)
        assert "flagged_actuators" not in run.evaluations and run.series("saturated").tolist() == [0, 6, 7, 0]
        assert "named" not in run.saturation["runs"][0] and run.column("saturated_actuator_fraction") is None
        assert f"{th.EVAL_EPISODES_FILENAME}: column saturated_actuator" in run.absent
        assert "flagged_actuators" not in th.checkpoint_rows(run, [STEP])[0]
        pages, errors = th.render_pages([run], title="t", marks=[], dpi=30)
        assert errors == [] and "this ledger records no saturated_actuator" in pages[1].caption
        figure = th._page_figure(
            th.PAGES[1], th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0
        )
        assert any(
            "not recorded in these files (saturated_actuator)" in text.get_text() for text in figure.axes[1].texts
        )


def _probe(stage: Path, *, rollouts: int = 8, older: bool = False) -> Path:
    """A ``policy_probe.npz`` of *rollouts* rows of 2,048 buffer rows, the first two from before the rollout arrays.

    tail_3_pitch_act (14): samples clipped at + rising to 0.3 and its mean beyond + to 0.5; r_knee_act (5): 2% of
    samples clipped at - from the fourth rollout; l_knee_act (9): 0.4% at + (under the naming level).
    """
    nu = 15
    steps = np.arange(1, rollouts + 1, dtype=np.int64) * STEP
    arrays: dict[str, Any] = {
        "update_timesteps": steps,
        "std_per_actuator": np.full((rollouts, nu), 0.2, dtype=np.float32),
    }
    if not older:
        zeros = np.zeros((rollouts, nu), dtype=np.float32)
        clip_high, clip_low, mu_high, mu_low = zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()
        clip_high[:, 14] = np.linspace(0.0, 0.3, rollouts)
        mu_high[:, 14] = np.linspace(0.0, 0.5, rollouts)
        clip_low[3:, 5] = 0.02
        clip_high[:, 9] = 0.004
        mean = np.full((rollouts, nu), 0.1, dtype=np.float32)
        rows = np.full(rollouts, STEP, dtype=np.int64)
        arrays.update(
            rollout_rows=rows,
            rollout_action_clip_high_share=clip_high,
            rollout_action_clip_low_share=clip_low,
            rollout_action_saturated_share=clip_high + clip_low,
            rollout_mu_beyond_high_share=mu_high,
            rollout_mu_beyond_low_share=mu_low,
            rollout_mu_mean=mean,
            rollout_mu_q50=mean,
            rollout_mu_q95=mean + 0.5,
        )
        rows[:2] = 0  # a resumed session's rows from before the arrays: NaN
        for key in th.ROLLOUT_ARRAYS:
            arrays[key][:2] = np.nan
    path = stage / th.POLICY_PROBE_FILENAME
    np.savez(path, **arrays)
    return path


class TestRolloutShares:
    def test_the_shares_are_read_and_summarised_per_actuator(self, tmp_path):
        stage = _stage(tmp_path)
        _probe(stage)
        run = th.load_run_history(stage, read_std=False)
        assert run.rollout_shares is not None and run.rollout_actuators[14] == "tail_3_pitch_act"
        assert run.last_step == 8 * STEP  # the probe's last rollout is past the last evaluation
        summary = th.rollout_summary(run)
        assert summary["rollouts"] == 8 and summary["rollouts_measured"] == 6
        assert (summary["first_timesteps"], summary["last_timesteps"], summary["rows_per_rollout"]) == (
            3 * STEP,
            8 * STEP,
            [STEP],
        )
        assert summary["named"] == {
            "action_clip": ["tail_3_pitch_act +", "r_knee_act -"],
            "mu_beyond": ["tail_3_pitch_act +"],
        }
        tail = summary["per_actuator"]["tail_3_pitch_act"]
        assert tail["max"]["action_clip_high_share"] == pytest.approx(0.3)
        assert tail["last"]["mu_beyond_high_share"] == pytest.approx(0.5)
        assert tail["last"]["mu_q95"] == pytest.approx(0.6) and "mu_q95" not in tail["max"]
        # The first rollout at the level: 0.3 * 2 / 7 = 0.086 at the third (the first two are NaN).
        assert tail["first_at_level"] == {"action_clip": 3 * STEP, "mu_beyond": 3 * STEP}
        assert summary["per_actuator"]["r_knee_act"]["first_at_level"] == {"action_clip": 4 * STEP, "mu_beyond": None}
        assert summary["per_actuator"]["l_knee_act"]["max"]["action_clip_high_share"] == pytest.approx(0.004)

    def test_the_named_series_and_the_rest(self):
        shares = {
            "rollout_action_clip_high_share": np.array([[0.0, 0.2, 0.001], [np.nan, np.nan, np.nan]]),
            "rollout_action_clip_low_share": np.array([[0.05, 0.0, 0.003], [np.nan, np.nan, np.nan]]),
        }
        named, others, count = th.rollout_series(shares, ["a", "b", "c"], "rollout_action_clip")
        assert [label for label, _ in named] == ["b +", "a -"]
        assert others is not None and others[0] == pytest.approx(0.003) and math.isnan(others[1]) and count == 3
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(th, "ROLLOUT_NAMED_SERIES", 1)
            named, others, count = th.rollout_series(shares, ["a", "b", "c"], "rollout_action_clip")
        assert [label for label, _ in named] == ["b +"] and others[0] == pytest.approx(0.05) and count == 3

    def test_the_saturation_page_draws_them_unsmoothed_and_names_the_actuators(self, tmp_path):
        stage = _stage(tmp_path)
        _probe(stage)
        run = th.load_run_history(stage, read_std=False)
        context = th._make_context([run], marks=[], smooth=5)
        figure = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0)
        clipped, beyond = figure.axes[4:6]
        legend = [text.get_text() for text in clipped.get_legend().get_texts()]
        assert legend == ["tail_3_pitch_act +", "r_knee_act -", "the rest, largest"]
        tail = clipped.lines[0]
        assert tail.get_linestyle() == "-" and clipped.lines[1].get_linestyle() == "--"
        # The tail keeps the colour its flagged evaluation episodes are drawn in above; the knee takes a free one.
        assert tail.get_color() == context.named_colours["tail_3_pitch_act +"]
        assert clipped.lines[1].get_color() not in (tail.get_color(), th._MUTED)
        assert any("named from 0.01" in text.get_text() for text in clipped.texts)
        # The first two rollouts were not measured (a resume's rows from an older file): said on the panel.
        assert "not measured before 6k" in [text.get_text() for text in clipped.texts]
        # Every rollout's raw value, never smoothed.
        assert np.allclose(tail.get_ydata()[2:], np.linspace(0.0, 0.3, 8)[2:]) and np.isnan(tail.get_ydata()[0])
        assert np.allclose(clipped.lines[2].get_ydata()[2:], 0.004)
        assert [text.get_text() for text in beyond.get_legend().get_texts()][0] == "tail_3_pitch_act +"
        caption = th.render_pages([run], title="t", marks=[], dpi=30)[0][1].caption
        assert "policy_probe.npz" in caption and "panels are absent" not in caption
        assert "(this run: some rollouts not measured, said on the panel" in caption

    def test_an_actuator_only_the_rollouts_name_takes_no_flagged_actuators_colour(self, tmp_path):
        stage = _stage(tmp_path)
        # Evaluation 2's seven flagged episodes name l_hip_pitch_act at -, so it ranks first and the tail second.
        hip = {"saturated_actuator": "l_hip_pitch_act", "saturated_actuator_positive_share": 0.0}
        rows = [
            _episode(
                evaluation, episode, saturated=episode < count, **(hip if evaluation == 2 and episode < count else {})
            )
            for evaluation, count in enumerate([0, 6, 7, 0])
            for episode in range(10)
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS)
        _probe(stage)
        run = th.load_run_history(stage, read_std=False)
        context = th._make_context([run], marks=[], smooth=5)
        assert list(context.named_colours) == ["l_hip_pitch_act -", "tail_3_pitch_act +"]
        clipped = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0).axes[4]
        tail, knee = clipped.lines[:2]
        assert (tail.get_label(), knee.get_label()) == ("tail_3_pitch_act +", "r_knee_act -")
        assert tail.get_color() == context.named_colours["tail_3_pitch_act +"]
        # The knee is flagged nowhere: neither the hip's colour above nor the tail's, nor grey.
        assert knee.get_color() not in (*context.named_colours.values(), th._MUTED)

    def test_with_every_named_colour_flagged_the_rollouts_still_draw_distinct_colours(self, tmp_path):
        stage = _stage(tmp_path)
        context = th._make_context([th.load_run_history(stage, read_std=False)], marks=[], smooth=5)
        context.named_colours = {f"flagged_{i} +": colour for i, colour in enumerate(th._NAMED_SERIES)}
        colours = th._rollout_colours(context, ["flagged_2 -", "knee +", "knee -", "ankle +"])
        assert colours["flagged_2"] == th._NAMED_SERIES[2]
        assert len(set(colours.values())) == 3 and th._MUTED not in colours.values()

    def test_a_comparison_draws_each_runs_largest_share(self, tmp_path):
        first = _stage(tmp_path, name="a")
        _probe(first)
        second = _stage(tmp_path, name="b")
        runs = [th.load_run_history(stage, label=stage.parent.name, read_std=False) for stage in (first, second)]
        context = th._make_context(runs, marks=[], smooth=5)
        figure = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0)
        clipped = figure.axes[4]
        drawn = [line for line in clipped.lines if line.get_label() == "_nolegend_" and len(line.get_xdata()) == 8]
        assert len(drawn) == 1
        assert np.allclose(
            drawn[0].get_ydata()[2:], np.maximum(np.linspace(0.0, 0.3, 8), [0, 0, 0, 0.02, 0.02, 0.02, 0.02, 0.02])[2:]
        )
        texts = [text.get_text() for text in clipped.texts]
        assert "a (tail_3_pitch_act)" in texts and "not recorded: b" in texts and "a: not measured before 6k" in texts
        caption = th.render_pages(runs, title="t", marks=[], dpi=30)[0][1].caption
        assert "(b: no policy_probe.npz rollout_* arrays" in caption

    def test_a_comparisons_label_names_the_actuator_its_line_traces(self, tmp_path):
        runs = []
        for name in ("a", "b"):
            stage = _stage(tmp_path, name=name)
            _probe(stage)
            runs.append(th.load_run_history(stage, label=name, read_std=False))
        shares = runs[0].rollout_shares
        assert shares is not None
        high, low = (np.zeros_like(shares[key]) for key in th.ROLLOUT_SHARES["rollout_action_clip"])
        high[:, 0], high[:, 1], low[:, 0] = 0.04, 0.06, 0.04  # neck_pitch_act: 0.08 summed; neck_yaw_act's + peaks
        shares["rollout_action_clip_high_share"], shares["rollout_action_clip_low_share"] = high, low
        assert th.rollout_series(shares, runs[0].rollout_actuators, "rollout_action_clip")[0][0][0] == "neck_yaw_act +"
        context = th._make_context(runs, marks=[], smooth=5)
        clipped = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0).axes[4]
        assert np.allclose(clipped.lines[0].get_ydata(), 0.08)
        texts = [text.get_text() for text in clipped.texts]
        assert "a (neck_pitch_act)" in texts and "b (tail_3_pitch_act)" in texts

    def test_an_older_probe_file_or_none_is_an_absent_series(self, tmp_path):
        stage = _stage(tmp_path)
        run = th.load_run_history(stage, read_std=False)
        assert run.rollout_shares is None and "rollout clip shares: no policy_probe.npz" in run.absent
        _probe(stage, older=True)
        run = th.load_run_history(stage, read_std=False)
        assert run.rollout_shares is None and run.errors == []
        assert th.rollout_summary(run) == {
            "recorded": False,
            "why": "policy_probe.npz has no rollout_* arrays (written before them)",
        }
        figure = th._page_figure(
            th.PAGES[1], th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0
        )
        assert any("policy_probe.npz rollout_action_clip_*" in text.get_text() for text in figure.axes[4].texts)
        (stage / th.POLICY_PROBE_FILENAME).write_bytes(b"not a zip")
        run = th.load_run_history(stage, read_std=False)
        assert run.rollout_shares is None and run.errors[0].startswith("policy_probe.npz: ")

    def test_the_json_carries_the_summary_and_the_rule(self, tmp_path):
        stage = _stage(tmp_path)
        _probe(stage)
        out = tmp_path / "reports" / "rollout"
        assert script.main([str(stage), "--out", str(out), "--no-std", "--dpi", "30"]) == 0
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        record = document["runs"][0]["rollout_shares"]
        assert record["recorded"] is True and record["named"]["mu_beyond"] == ["tail_3_pitch_act +"]
        assert record["per_actuator"]["neck_pitch_act"]["last"]["action_clip_low_share"] == 0.0
        assert "rollout_shares" in document["rules"] and document["errors"] == []


def test_robot_history_uses_all_episodes_and_shows_missing_panels(tmp_path):
    stage = _stage(tmp_path, saturated=[0, 0])
    (stage / th.STAGE_CONFIG_FILENAME).write_text(
        json.dumps({"species": "triceratops_horridus", "embodiment": "robot"}), encoding="utf-8"
    )
    legacy = th.load_run_history(stage, read_std=False)
    assert "robot_health" not in th.run_record(legacy, [])
    # Only the failed episode of the first panel was measured. Two drives share that episode.
    row = dict(
        timesteps=STEP,
        episode=9,
        env=0,
        outcome="failed",
        coverage="measured",
        duration_s=8,
        family="cruise",
        speed_band="slow",
        actuator="pitch<front>",
        peak_nm=21,
        peak_fraction=1.0,
        rms_nm=2,
        near_limit_ms=17,
        longest_near_limit_ms=3,
        first_near_limit_s=1.4,
        any_near_limit_ms=17,
    )
    _write_csv(
        stage / "eval_robot_health.csv",
        [
            row,
            dict(row, actuator="knee", peak_fraction=0.9, rms_nm=5, near_limit_ms=0, longest_near_limit_ms=0),
        ],
    )
    run = th.load_run_history(stage, read_std=False)
    document = th.summary([run], title="robot", marks=[], smooth=5)
    first, missing = document["runs"][0]["robot_health"]
    assert (first["timesteps"], first["measured"], first["affected"], first["episodes"]) == (STEP, 1, 1, 10)
    assert first["worst"]["actuator"] == "pitch<front>" and first["rms_actuator"] == "knee"
    assert missing["timesteps"] == 2 * STEP and missing["measured"] == 0
    text = th.render_html(document, [])
    assert "pitch&lt;front&gt;" in text and "1 / 10" in text and "unavailable" in text
    assert "failed" in text and "knee" in text and "Robot drive loads" in text
    assert "Drive and part margins" not in text and "Power and temperature" not in text
    json.dumps(document, allow_nan=False)


def test_robot_load_history_matches_optional_ledgers_by_evaluation(tmp_path):
    from environments.shared.robot_eval import ROBOT_JOINT_FILENAME, ROBOT_LEDGER_FILENAME, ROBOT_PART_FILENAME

    _write_csv(tmp_path / th.EVAL_EPISODES_FILENAME, [_episode(i, 0) for i in range(3)])
    episode = dict(schema="mesozoic.robot-health/v2", timesteps=2 * STEP, episode=0, outcome="completed", env=0)
    drive = dict(
        episode,
        coverage="measured",
        actuator="pitch",
        peak_fraction=1.0,
        rms_nm=3,
        near_limit_ms=12,
        longest_near_limit_ms=5,
        simulation_headroom=-0.125,
        rolling_5s_headroom=0.25,
        rating_status="provisional",
    )
    # A resumed run has a v1 drive panel, then joint and part measurements at different evaluations.
    old = dict(drive, timesteps=STEP, schema="mesozoic.robot-health/v1", simulation_headroom="", rolling_5s_headroom="")
    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [old, drive, dict(drive, timesteps=3 * STEP)])
    _write_csv(
        tmp_path / ROBOT_JOINT_FILENAME,
        [dict(episode, joint="ankle<left>", min_travel_deg=-1.25, peak_stop_nm=0.0)],
    )
    _write_csv(
        tmp_path / ROBOT_PART_FILENAME,
        [dict(episode, timesteps=3 * STEP, part="bearing", coverage="estimated", peak_load=75, margin="")],
    )
    run = th.load_run_history(tmp_path, read_std=False)
    document = th.summary([run], title="robot", marks=[], smooth=5)
    first, second, third = document["runs"][0]["robot_health"]
    assert "loads" not in first
    assert second["loads"]["min_travel_deg"]["value"] == -1.25
    assert second["loads"]["peak_stop_nm"]["value"] == 0.0
    assert second["loads"]["parts_measured"] == 0
    assert third["loads"]["min_travel_deg"] is None
    assert third["loads"]["parts_measured"] == 1 and third["loads"]["part_headroom"] is None
    report = th.render_html(document, [])
    assert "power" not in second and "Power and temperature" not in report and "Vendor datasheet" not in report
    text = report.split("<h4>Drive and part margins</h4>")[1].split("</table>")[0]
    assert "ankle&lt;left&gt;" in text and "unknown" in text and "0 / 1" in text
    assert "-12.5%" in text and "25%" in text and "provisional" in text
    json.dumps(document, allow_nan=False)

    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [dict(drive, rms_nm="")])
    broken = th.load_run_history(tmp_path, read_std=False)
    affected = next(panel for panel in broken.robot_health if panel["timesteps"] == 2 * STEP)
    assert broken.errors and affected["measured"] == 0
    assert affected["loads"]["min_travel_deg"]["value"] == -1.25
    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [old, drive, dict(drive, timesteps=3 * STEP)])
    _write_csv(tmp_path / ROBOT_JOINT_FILENAME, [dict(episode, min_travel_deg=-1.25)])
    run = th.load_run_history(tmp_path, read_std=False)
    assert run.errors[0].startswith(ROBOT_JOINT_FILENAME)
    assert run.robot_health[1]["measured"] == 1 and run.robot_health[2]["loads"]["parts_measured"] == 1


def test_robot_power_history_joins_bus_and_drive_estimates_without_filling_unknowns(tmp_path):
    from environments.shared.robot_eval import ROBOT_LEDGER_FILENAME, ROBOT_POWER_FILENAME

    _write_csv(tmp_path / th.EVAL_EPISODES_FILENAME, [_episode(i, 0) for i in range(2)])
    episode = dict(schema="mesozoic.robot-health/v3", timesteps=STEP, episode=0, outcome="completed", env=0)
    drive = dict(
        episode,
        timesteps=2 * STEP,
        coverage="measured",
        actuator="knee<left>",
        peak_fraction=0.75,
        rms_nm=3,
        near_limit_ms=0,
        longest_near_limit_ms=0,
        phase_peak_a=15,
        case_peak_c=52,
        case_headroom_c=-2,
        winding_peak_c="",
        winding_headroom_c="",
        reference_copper_mean_w=4.5,
        reference_phase_rms_a=7,
        reference_above_rated_speed_ms=0,
        rating_status="provisional",
    )
    missing = dict(
        episode,
        power_status="unavailable",
        power_reason="missing bench data",
        profile_id="",
        peak_bus_a="",
        peak_regen_a="",
        peak_sag_v="",
        energy_wh="",
    )
    partial = dict(
        missing,
        timesteps=2 * STEP,
        power_status="partial",
        power_reason="missing winding <sensor>",
        profile_id="synthetic<test>",
        peak_bus_a=12.5,
        peak_regen_a=0,
        peak_sag_v=0.5,
        energy_wh=0.1,
    )
    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [drive])
    _write_csv(tmp_path / ROBOT_POWER_FILENAME, [missing, partial])
    run = th.load_run_history(tmp_path, read_std=False)
    document = th.summary([run], title="robot", marks=[], smooth=5)
    first, second = document["runs"][0]["robot_health"]
    assert first["power"]["peak_bus_a"] is None and first["power"]["bus_measured"] == 0
    assert second["power"]["peak_bus_a"]["value"] == 12.5 and second["power"]["case_measured"] == 1
    assert second["power"]["winding_headroom_c"] is None
    reference, power = th.render_html(document, []).split("<h4>Power and temperature</h4>")
    assert "Vendor datasheet scenario (provisional)" in reference
    assert "4.5<br><small>knee&lt;left&gt; · ep. 0" in reference
    text = power.split("</table>")[0]
    assert "4.5<br>" not in text
    assert "missing bench data" in text and "missing winding &lt;sensor&gt;" in text
    assert "synthetic&lt;test&gt;" in text and "12.5<br>" in text and "0<br>" in text
    assert "-2<br><small>knee&lt;left&gt; · ep. 0" in text and "unknown" in text
    json.dumps(document, allow_nan=False)

    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [dict(drive, rms_nm="")])
    broken = th.load_run_history(tmp_path, read_std=False)
    assert broken.errors and broken.robot_health[1]["power"]["peak_bus_a"]["value"] == 12.5
    _write_csv(tmp_path / ROBOT_LEDGER_FILENAME, [drive])
    _write_csv(tmp_path / ROBOT_POWER_FILENAME, [dict(partial, power_status="")])
    broken = th.load_run_history(tmp_path, read_std=False)
    assert broken.errors[0].startswith(ROBOT_POWER_FILENAME) and broken.robot_health[1]["measured"] == 1


def test_unreadable_robot_history_leaves_the_evaluation_history_intact(tmp_path):
    _write_csv(tmp_path / th.EVAL_EPISODES_FILENAME, [_episode(0, 0)])
    _write_csv(tmp_path / "eval_robot_health.csv", [{"timesteps": "broken"}])
    run = th.load_run_history(tmp_path, read_std=False)
    assert run.errors[0].startswith("eval_robot_health.csv:")
    assert run.steps.tolist() == [STEP] and run.robot_health[0]["measured"] == 0


class TestTolerance:
    def test_missing_columns_are_absent_series(self, tmp_path):
        stage = tmp_path / "bare" / "01_hold"
        rows = [
            {"evaluation": e, "timesteps": (e + 1) * STEP, "episode": i, "return": 1.0}
            for e in range(2)
            for i in range(3)
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows)
        run = th.load_run_history(stage, read_std=False)
        assert run.steps.tolist() == [STEP, 2 * STEP]
        assert run.series("mean_return").tolist() == [1.0, 1.0]
        assert run.series("clean") is None and run.series("falls") is None and run.series("saturated") is None
        assert run.evaluations["columns"] == {} and run.feet == [] and run.lr == {}
        assert run.saturation == {
            "computed": False,
            "why": "no screen_v2_reasons or settled_saturated_actuator_fraction column",
        }
        assert f"{th.EVAL_EPISODES_FILENAME}: column screen_v2_reasons" in run.absent
        assert th.STAGE_CONFIG_FILENAME in run.absent and th.TRAIN_EPISODES_FILENAME in run.absent

    def test_missing_files_render(self, tmp_path):
        stage = tmp_path / "empty" / "01_hold"
        stage.mkdir(parents=True)
        run = th.load_run_history(stage, read_std=False)
        assert not run.steps.size and run.training is None and run.errors == []
        written = th.write_report([run], tmp_path / "out", title="empty", marks=["final"], dpi=30)
        assert written["errors"] == []
        assert len(written["pngs"]) == len(th.page_names())
        document = json.loads((tmp_path / "out" / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        assert document["runs"][0]["evaluations"]["timesteps"] == []

    def test_an_unreadable_stage_config_is_no_record(self, tmp_path):
        stage = _stage(tmp_path)
        (stage / th.STAGE_CONFIG_FILENAME).write_text("{not json", encoding="utf-8")
        run = th.load_run_history(stage, read_std=False)
        assert run.model_id is None and run.band is None and run.bars["max_sole_tilt_deg"] is None


def _no_constant(name: str) -> None:
    raise AssertionError(f"the JSON holds {name}")


class TestPolicyStd:
    def _zip(self, path: Path, *, log_std: Any = None, steps: int | None = None) -> None:
        torch = pytest.importorskip("torch")
        state = {"action_net.bias": torch.zeros(3)}
        if log_std is not None:
            state["log_std"] = torch.tensor(log_std, dtype=torch.float32)
        buffer = io.BytesIO()
        torch.save(state, buffer)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("policy.pth", buffer.getvalue())
            archive.writestr("data", json.dumps({"num_timesteps": steps} if steps is not None else {}))
            archive.writestr("policy.optimizer.pth", b"not read")

    def test_reads_exp_log_std_at_each_checkpoint(self, tmp_path):
        models = tmp_path / "models"
        models.mkdir()
        self._zip(models / "stage1_4096_steps.zip", log_std=[0.0, -1.0, -2.0])
        self._zip(models / "best_model.zip", log_std=[-0.5, -0.5, -0.5], steps=1024)
        self._zip(models / "stage1_final.zip", log_std=[-3.0, -3.0, -3.0], steps=8192)
        self._zip(models / "robust_best_model.zip", steps=2048)  # no log_std (as SAC)
        (models / "stage1_vecnormalize_4096_steps.pkl").write_bytes(b"never opened")
        result = th.read_policy_std(models)
        assert result["available"] == 4 and result["read"] == 3
        points = [(p["kind"], p["timesteps"], p["step_source"]) for p in result["checkpoints"]]
        assert points == [
            ("best", 1024, "zip data (JSON num_timesteps)"),
            ("periodic", 4096, "file name"),
            ("final", 8192, "zip data (JSON num_timesteps)"),
        ]
        assert result["checkpoints"][1]["std"] == pytest.approx(np.exp([0.0, -1.0, -2.0]), rel=1e-6)
        assert any("robust_best_model.zip" in error and "log_std" in error for error in result["errors"])

    def test_spacing_and_budget(self, tmp_path):
        models = tmp_path / "models"
        models.mkdir()
        for k in range(1, 6):
            self._zip(models / f"stage1_{k * 1000}_steps.zip", log_std=[0.0])
        assert [p["timesteps"] for p in th.read_policy_std(models, max_periodic=3)["checkpoints"]] == [1000, 3000, 5000]
        stopped = th.read_policy_std(models, budget_s=-1.0)
        assert stopped["read"] == 0 and "stopped" in stopped["skipped"]

    def test_names_and_kinds(self, tmp_path):
        assert th.checkpoint_kind(Path("stage1_123_steps.zip")) == ("periodic", 123)
        assert th.checkpoint_kind(Path("robust_best_model.zip")) == ("robust_best", None)
        assert th.checkpoint_kind(Path("stage1_final.zip")) == ("final", None)
        assert th.checkpoint_kind(Path("stage1_vecnormalize_123_steps.pkl")) is None
        for name in ("models", "checkpoints"):
            assert th.read_policy_std(tmp_path / name)["skipped"] == f"no {name}/ directory"

    def test_actuator_names_follow_the_model(self):
        pytest.importorskip("mujoco")
        from environments.shared.model_id import ModelId

        names, source = th.actuator_names(ModelId("tyrannosaurus_rex", "anatomical"), 15)
        assert names is not None and "r_hip_roll_act" in names and names[-1] == "tail_3_pitch_act", source
        assert "unchecked" in source
        assert th.actuator_names(ModelId("tyrannosaurus_rex", "anatomical"), 3)[0] is None
        assert th.actuator_names(None, 15) == (None, "no model recorded")

    def test_the_names_need_the_run_s_physics(self, tmp_path):
        from environments.shared.file_io import read_json_object
        from environments.shared.model_id import ModelId
        from environments.shared.paths import REPOSITORY_ROOT

        model = ModelId("tyrannosaurus_rex", "anatomical")
        manifest = read_json_object(REPOSITORY_ROOT / "configs" / "plant_manifest.generated.json")
        physics = manifest["plants"]["tyrannosaurus_rex"]["anatomical"]["physics"]
        stage = tmp_path / "plant" / "01_hold"
        stage.mkdir(parents=True)
        assert th.plant_check(stage, model)["status"] == "unchecked"
        identity = {"physics_sha256": physics["sha256"], "physics_revision": physics["revision"]}
        (stage / th.PLANT_IDENTITY_FILENAME).write_text(json.dumps(identity), encoding="utf-8")
        assert th.plant_check(stage, model)["status"] == "match"
        identity["physics_sha256"] = "sha256:" + "0" * 64
        (stage / th.PLANT_IDENTITY_FILENAME).write_text(json.dumps(identity), encoding="utf-8")
        plant = th.plant_check(stage, model)
        assert plant["status"] == "differs"
        names, source = th.actuator_names(model, 15, plant=plant)
        assert names is None and "labelled by index" in source

    def test_left_equals_right_and_the_joins(self):
        pairs = th._pairs(["r_hip_act", "l_hip_act", "tail_act"])
        assert pairs == {"hip": (0, 1), "tail": (2, None)}
        assert th._left_equals_right(np.asarray([[0.1, 0.1, 0.3], [0.2, 0.2, 0.3]]), pairs) is True
        assert th._left_equals_right(np.asarray([[0.1, 0.11, 0.3]]), pairs) is False
        points = [
            {"kind": "robust_best", "timesteps": 900},
            {"kind": "periodic", "timesteps": 4000},
            {"kind": "periodic", "timesteps": 5000},
            {"kind": "periodic", "timesteps": 6000},
            {"kind": "periodic", "timesteps": 8000},
            {"kind": "final", "timesteps": 8500},
        ]
        solid, dotted = th._std_segments(points)
        # Solid only between periodic checkpoints at most 1.5 spacings (1,000) apart.
        assert solid == [(1, 2), (2, 3)] and dotted == [(0, 1), (3, 4), (4, 5)]


POSTURE = [*th.POSTURE_COLUMNS, *(f"{foot}_{suffix}" for foot in FEET for suffix in th.HIP_ROLL_SUFFIXES)]


def _posture_stage(
    tmp_path: Path,
    *,
    name: str = "posed",
    head_target: float | None = 0.9,
    constant: dict[str, float] | None = None,
    saturated: list[int] | None = None,
) -> Path:
    """:func:`_stage` with the head posture and hip roll columns appended, as the ledger writes them (last).

    Evaluation k: the head tip at 1.2 - 0.2 k m (episode i 0.01 i higher), its window minimum 0.05 m lower, the neck
    at 10 k degrees and the head at -2 degrees; the left hip roll 1 + k degrees, the right 0.5 degrees, each
    episode's max |roll| 2 degrees.  *constant*: columns given one value on every episode instead (nan: a model
    without that site or hinge); *saturated*: as :func:`_stage`'s.
    """
    stage = _stage(tmp_path, name=name, saturated=saturated)
    rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
    for row in rows:
        evaluation, episode = int(row["evaluation"]), int(row["episode"])
        head = 1.2 - 0.2 * evaluation + 0.01 * episode
        row.update(
            head_tip_height_mean_m=head,
            head_tip_height_min_m=head - 0.05,
            neck_pitch_mean_deg=10.0 * evaluation,
            head_pitch_mean_deg=-2.0,
            r_hip_roll_mean_deg=0.5,
            r_hip_roll_max_abs_deg=2.0,
            l_hip_roll_mean_deg=1.0 + evaluation,
            l_hip_roll_max_abs_deg=2.0,
        )
        row.update(constant or {})
    _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS + POSTURE)
    config = json.loads((stage / th.STAGE_CONFIG_FILENAME).read_text(encoding="utf-8"))
    if head_target is not None:
        config["reward_weights"]["head_clearance_target"] = head_target
    (stage / th.STAGE_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
    return stage


class TestHeadPostureAndHipRoll:
    def test_the_columns_reduce_over_the_full_horizon_episodes(self, tmp_path):
        run = th.load_run_history(_posture_stage(tmp_path), read_std=False)
        assert run.hip_roll_feet == ["r", "l"] and run.head_target == 0.9
        # Evaluation 0 drops its fallen episode 9: the mean of episodes 0..8, and the lowest minimum is episode 0's.
        assert run.column("head_tip_height_mean_m")[0] == pytest.approx(1.2 + 0.01 * 4)
        assert run.column("head_tip_height_mean_m")[1] == pytest.approx(1.0 + 0.01 * 4.5)
        assert run.column("head_tip_height_min_m", "min")[1] == pytest.approx(1.0 - 0.05)
        assert run.column("neck_pitch_mean_deg").tolist() == pytest.approx([0.0, 10.0, 20.0, 30.0])
        assert run.column("r_hip_roll_max_abs_deg", "max").tolist() == pytest.approx([2.0] * 4)
        # The left-minus-right hip roll: per episode, the left leg's mean minus the right's (both + abduction).
        assert run.lr["hip_roll"] == "hip_roll_l_minus_r_deg"
        assert run.column("hip_roll_l_minus_r_deg").tolist() == pytest.approx([0.5, 1.5, 2.5, 3.5])
        assert not any("hip roll" in entry or "head_tip" in entry for entry in run.absent)
        row = th.checkpoint_rows(run, [2 * STEP])[0]
        assert row["head_tip_height_mean_m"] == pytest.approx(1.045) and row["l_minus_r_hip_roll_deg"] == 1.5
        assert row["head_tip_height_min_m_worst"] == pytest.approx(0.95) and row["neck_pitch_mean_deg"] == 10.0

    def test_the_pairs_follow_the_side_letter(self):
        assert th.hip_roll_pairs(["fr", "fl", "rr", "rl"]) == [("fl", "fr"), ("rl", "rr")]
        assert th.hip_roll_pairs(["r", "l"]) == [("l", "r")] and th.hip_roll_pairs(["l"]) == []
        header = [f"{foot}_hip_roll_mean_deg" for foot in ("fr", "fl", "rr", "rl")]
        assert th.hip_roll_labels(header) == ["fr", "fl", "rr", "rl"]
        assert th.lr_columns(header) == {
            "fl_minus_fr_hip_roll": "hip_roll_fl_minus_fr_deg",
            "rl_minus_rr_hip_roll": "hip_roll_rl_minus_rr_deg",
        }
        # No posture column reads as a foot's centre of pressure or a left-right offset of the ledger.
        assert th.foot_labels(POSTURE) == [] and set(th.lr_columns(POSTURE)) == {"hip_roll"}

    def test_quadruped_pairs_and_floor_readings_without_pad_columns(self, tmp_path):
        row = {
            "timesteps": STEP,
            "full_horizon": 1,
            "fr_hip_roll_mean_deg": 1,
            "fl_hip_roll_mean_deg": 5,
            "rr_hip_roll_mean_deg": 6,
            "rl_hip_roll_mean_deg": 2,
            "floor_load_imbalance": 0.2,
        }
        expected = {}
        for pair, sign in (("fl_minus_fr", 1), ("rl_minus_rr", -1)):
            for i, joint in enumerate(th.LR_JOINTS, 1):
                row[f"leg_q_{pair}_{joint}_deg"] = sign * i
                expected[f"{pair}_{joint}_deg"] = sign * i
            expected[f"{pair}_hip_roll_deg"] = sign * 4
        for foot, load in zip(("fr", "fl", "rr", "rl"), (0.1, 0.25, 0.3, 0.35), strict=True):
            row[f"{foot}_floor_load_share"] = load
            row[f"{foot}_floor_duty"] = 0.0 if foot == "rr" else 1.0

        runs = []
        for name, columns in (("normal", list(row)), ("reversed", list(reversed(row)))):
            stage = tmp_path / name
            _write_csv(stage / th.EVAL_EPISODES_FILENAME, [row], columns)
            run = th.load_run_history(stage, read_std=False)
            runs.append(run)
            assert run.feet == run.hip_roll_feet == ["fr", "fl", "rr", "rl"]
            assert not any("left-minus-right" in msg for msg in run.absent)
            th.set_band_edges(run, {"lower": -0.5, "upper": 0.5}, "reference")
            assert run.series("foot_cop_outside_band") is None
            document = th.summary([run], title="test", marks=[STEP], smooth=1)
            record = document["runs"][0]
            assert list(record["left_minus_right_columns"]) == [key.removesuffix("_deg") for key in expected]
            checkpoint = record["checkpoint_table"][0]
            for key, value in expected.items():
                source = record["left_minus_right_columns"][key.removesuffix("_deg")]
                assert record["evaluations"]["columns"][source]["mean"] == [value]
                assert checkpoint[key] == value
            for key, value in row.items():
                if "_floor_" in key or key == "floor_load_imbalance":
                    assert checkpoint[key] == value
            html = th.render_html(document, [])
            assert "Front L-R hip pitch" in html and "Rear L-R hip roll" in html
            assert "load share fl" in html and "floor duty rr" in html and "load imbalance" in html
            assert "pad CoP fr" not in html

        pages = {page.name: page for page in th.PAGES}
        for group in (runs[:1], runs):
            context = th._make_context(group, marks=[], smooth=1)
            figure = th._page_figure(pages["09_asymmetry"], context, title="test", dpi=30, width=12.0)
            assert len(figure.axes) == 8
            for axis, value in zip(figure.axes, (1, -1, 2, -2, 3, -3, 4, -4), strict=True):
                assert axis.get_title(loc="left").startswith("Front " if value > 0 else "Rear ")
                assert axis.lines[0].get_ydata()[0] == value
        balance = th._page_figure(pages["06_balance"], context, title="test", dpi=30, width=12.0)
        assert len([axis for axis in balance.axes if axis.lines]) == 9  # four loads, four duties and imbalance

    def test_the_pages_draw_them_with_the_reward_target_and_zero_lines(self, tmp_path):
        run = th.load_run_history(_posture_stage(tmp_path), read_std=False)
        context = th._make_context([run], marks=[], smooth=5)
        spec = {page.name: page for page in th.POSTURE_PAGES}
        head = th._page_figure(spec["11_head_posture"], context, title="t", dpi=30, width=12.0)
        mean, lowest, neck, _head_pitch = head.axes[:4]
        assert any("head_clearance reward target 0.9 m" in text.get_text() for text in mean.texts)
        assert lowest.get_legend() is not None  # the worst episode's minimum, dashed
        assert 0.0 in [line.get_ydata()[0] for line in neck.lines if len(line.get_ydata()) == 2]
        hips = th._page_figure(spec["12_hip_roll"], context, title="t", dpi=30, width=12.0).axes[0]
        assert [text.get_text() for text in hips.get_legend().get_texts()][:2] == ["foot r", "foot l"]
        asymmetry = {page.name: page for page in th.PAGES}["09_asymmetry"]
        roll = th._page_figure(asymmetry, context, title="t", dpi=30, width=12.0).axes[3]
        assert roll.get_title(loc="left").startswith("Hip roll: left minus right (each leg + abduction)")
        assert not any("not recorded" in text.get_text() for text in roll.texts)

    def test_an_older_ledger_renders_them_as_labelled_absent_series(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.hip_roll_feet == [] and "hip_roll" not in run.lr and run.head_target is None
        assert f"{th.EVAL_EPISODES_FILENAME}: column head_tip_height_mean_m" in run.absent
        assert f"{th.EVAL_EPISODES_FILENAME}: column l_hip_roll_mean_deg" in run.absent
        assert any("left-minus-right hip roll" in entry for entry in run.absent)
        pages, errors = th.render_pages([run], title="t", marks=[], dpi=30)
        assert errors == [] and [page.name for page in pages] == th.page_names()
        captions = {page.name: page.caption for page in pages}
        assert (
            "this ledger records none" in captions["11_head_posture"] and "none recorded" in captions["11_head_posture"]
        )
        context = th._make_context([run], marks=[], smooth=5)
        for spec in th.POSTURE_PAGES:
            figure = th._page_figure(spec, context, title="t", dpi=30, width=12.0)
            assert all(
                any("not recorded" in t.get_text() for t in axis.texts) for axis in figure.axes[: len(spec.quantities)]
            )
        asymmetry = th._page_figure(th.PAGES[8], context, title="t", dpi=30, width=12.0).axes[3]
        assert any("hip_roll_mean_deg" in text.get_text() for text in asymmetry.texts)

    def test_a_comparison_of_an_older_and_a_newer_ledger(self, tmp_path):
        runs = [
            th.load_run_history(_stage(tmp_path, name="old"), label="old", read_std=False),
            th.load_run_history(_posture_stage(tmp_path, name="new"), label="new", read_std=False),
        ]
        pages, errors = th.render_pages(runs, title="t", marks=[], dpi=30)
        caption = {page.name: page for page in pages}["12_hip_roll"].caption
        assert errors == [] and "(old records none" in caption and "so its series are absent" in caption

    def test_a_column_the_model_cannot_measure_is_drawn_as_absent_with_its_reason(self, tmp_path):
        """A model without a neck or head pitch hinge writes nan there on every episode: the panel says why, the
        captions name the columns, and the JSON's absent lists them, rather than an empty panel with a legend."""
        nan = math.nan
        run = th.load_run_history(
            _posture_stage(tmp_path, constant={"neck_pitch_mean_deg": nan, "head_pitch_mean_deg": nan}),
            read_std=False,
        )
        assert run.posture_unmeasured == ["neck_pitch_mean_deg", "head_pitch_mean_deg"]
        assert f"{th.EVAL_EPISODES_FILENAME}: column neck_pitch_mean_deg is nan on every episode" in " ".join(
            run.absent
        )
        context = th._make_context([run], marks=[], smooth=5)
        head = th._page_figure(th.POSTURE_PAGES[0], context, title="t", dpi=30, width=12.0)
        mean, _lowest, neck, pitch = head.axes[:4]
        for axis, column in ((neck, "neck_pitch_mean_deg"), (pitch, "head_pitch_mean_deg")):
            texts = [text.get_text() for text in axis.texts]
            assert any(f"nan on every episode ({column}): reason unrecorded" in t for t in texts)
            assert axis.get_legend() is None and not [line for line in axis.lines if line.get_label() == "mean"]
        assert not any("nan on every episode" in text.get_text() for text in mean.texts)
        pages, errors = th.render_pages([run], title="t", marks=[], dpi=30)
        caption = {page.name: page for page in pages}["11_head_posture"].caption
        assert (
            errors == []
            and "this ledger reads nan on every episode in neck_pitch_mean_deg, head_pitch_mean_deg" in (caption)
        )
        # Beside a run that measures it, the column draws that run's line and no end label for the other.
        other = th.load_run_history(_posture_stage(tmp_path, name="measured"), label="measured", read_std=False)
        run.label = "unmeasured"
        neck = th._page_figure(
            th.POSTURE_PAGES[0], th._make_context([run, other], marks=[], smooth=5), title="t", dpi=30, width=12.0
        ).axes[2]
        labels = [text.get_text() for text in neck.texts]
        assert "measured" in labels and "unmeasured" not in labels

    def test_a_near_constant_series_keeps_a_readable_span_without_an_offset(self, tmp_path):
        run = th.load_run_history(
            _posture_stage(tmp_path, constant={"head_tip_height_mean_m": 0.325, "neck_pitch_mean_deg": 12.0}),
            read_std=False,
        )
        figure = th._page_figure(
            th.POSTURE_PAGES[0], th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0
        )
        mean, _lowest, neck, _pitch = figure.axes[:4]
        low, high = mean.get_ylim()
        assert high - low >= 0.05 - 1e-12 and low < 0.325 < high
        assert neck.get_ylim()[1] - neck.get_ylim()[0] >= 1.0 - 1e-12
        assert mean.yaxis.get_major_formatter().get_useOffset() is False


def _judge_file(directory: Path, name: str, *, joint: int, own: int, seed: int = 42, **extra: Any) -> None:
    """A judge file as the stance judges write one (the keys the readout reads), joint/own falls of 20."""
    slot = name[len("judge_") : -len(".json")]
    record = {
        "schema": "stance5r-judge/v1",
        "mode": "full",
        "smoke": False,
        "noise_run": True,
        "seed": seed,
        "steps": slot,
        "checks": {"checkpoint_num_timesteps": int(slot) if slot.isdigit() else 12_001_280},
        "noise_matched_control_joint": {"n": 20, "falls": joint, "space": "joint", "seeds": [3042, 3061]},
        "noise_matched_own": {"n": 20, "falls": own, "space": "policy", "seeds": [3042, 3061]},
        **extra,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(record), encoding="utf-8")


class TestJudgeK3:
    def _judged(self, tmp_path: Path) -> Path:
        judged = tmp_path / "judged" / "run_a"
        _judge_file(judged, "judge_4194304.json", joint=2, own=0)
        _judge_file(judged, "judge_6291456.json", joint=3, own=0)
        _judge_file(judged, "judge_final.json", joint=1, own=1, checks={"checkpoint_num_timesteps": 12_001_280})
        _judge_file(judged, "judge_8388608.json", joint=0, own=0, smoke=True)
        _judge_file(judged, "judge_2097152.json", joint=0, own=0, seed=70)
        _judge_file(judged, "judge_best.json", joint=0, own=0)
        _judge_file(judged, "judge_quick_4718592.json", joint=0, own=0)
        return judged

    def test_the_readout_reads_each_judged_checkpoint_against_k3s_bars(self, tmp_path):
        k3 = th.read_judge_k3(self._judged(tmp_path), seed=42, final_step=None)
        assert [(p["timesteps"], p["joint_falls"], p["own_falls"], p["k3_slot"]) for p in k3["checkpoints"]] == [
            (4194304, 2, 0, False),
            (6291456, 3, 0, True),
            (12_001_280, 1, 1, True),
        ]
        six, final = k3["checkpoints"][1:]
        assert (six["joint_within_bar"], six["own_within_bar"]) == (False, True)
        assert (final["joint_within_bar"], final["own_within_bar"]) == (True, True)
        assert "joint_within_bar" not in k3["checkpoints"][0]  # K3 does not read 4,194,304
        assert {entry["file"] for entry in k3["skipped"]} == {"judge_2097152.json", "judge_8388608.json"}
        assert set(k3["not_read"]) == {"judge_best.json", "judge_quick_4718592.json"}
        assert k3["criterion"] == th.K3_CRITERION and "never a verdict" in k3["readout"]
        assert "why" not in k3 and "note" not in k3

    def test_only_the_stance_judges_files_are_read_and_each_is_named_by_its_judge(self, tmp_path):
        """stance3 to stance5 and the replication fix the same K3: their files are read and named by their own judge;
        a file of any other schema is skipped, since its K3 need not be the one drawn."""
        judged = tmp_path / "judged"
        _judge_file(judged, "judge_6291456.json", joint=0, own=0, schema="stance5-judge/v1")
        _judge_file(judged, "judge_final.json", joint=1, own=0, schema="stance4-judge/v1")
        _judge_file(judged, "judge_8388608.json", joint=0, own=0, schema="r10-judge/v1")
        k3 = th.read_judge_k3(judged, seed=42, final_step=12_001_280)
        assert [(p["file"], p["judge"]) for p in k3["checkpoints"]] == [
            ("judge_6291456.json", "the stance5 judge"),
            ("judge_final.json", "the stance4 judge"),
        ]
        assert k3["schemas"] == ["stance4-judge/v1", "stance5-judge/v1"]
        assert [entry["file"] for entry in k3["skipped"]] == ["judge_8388608.json"]
        assert "judge schema 'r10-judge/v1': its K3 is not the one drawn here" in k3["skipped"][0]["why"]
        run = th.load_run_history(_stage(tmp_path), read_std=False, judged=judged)
        panel = th._page_figure(
            th.PAGES[0], th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0
        ).axes[4]
        title = panel.get_title(loc="left").replace("\n", " ")
        assert "(files of the stance4 judge and the stance5 judge)" in title
        assert "against the stance5 replication judge's K3 criterion" in title

    def test_within_bar_flags_are_withheld_where_a_panel_is_not_k3s(self, tmp_path):
        """K3's bars are set on 20 episodes on spawns 3042-3061, as the scorers require: a panel of another size or
        spawns, or whose falls disagree with its episodes, keeps its counts but gives no within-bar flag."""
        judged = tmp_path / "judged"
        detail = [{"seed": seed, "reached_horizon": seed != 3042} for seed in range(3042, 3062)]
        _judge_file(
            judged, "judge_6291456.json", joint=0, own=0, noise_matched_own={"n": 10, "falls": 0, "space": "policy"}
        )
        _judge_file(
            judged,
            "judge_final.json",
            joint=0,
            own=0,
            noise_matched_control_joint={"n": 20, "falls": 0, "seeds": [3042, 3061], "episodes_detail": detail},
        )
        _judge_file(
            judged,
            "judge_4194304.json",
            joint=1,
            own=0,
            noise_matched_control_joint={"n": 20, "falls": 1, "seeds": [3042, 3061], "episodes_detail": detail},
        )
        six, final = (p for p in th.read_judge_k3(judged, final_step=12_001_280)["checkpoints"] if p["k3_slot"])
        assert six["joint_within_bar"] is None and six["own_within_bar"] is None
        assert "noise_matched_own: n 10, not K3's 20" in six["within_bar_withheld"]
        assert final["joint_within_bar"] is None and "falls 0, but 1 of its episodes" in final["within_bar_withheld"]
        early = th.read_judge_k3(judged, seed=42, final_step=12_001_280)["checkpoints"][0]
        assert early["timesteps"] == 4194304 and "panel_issues" not in early  # recorded falls agree with its episodes
        _judge_file(
            judged, "judge_final.json", joint=0, own=0, noise_matched_own={"n": 20, "falls": 0, "seeds": [3062, 3081]}
        )
        final = th.read_judge_k3(judged, final_step=12_001_280)["checkpoints"][-1]
        assert "spawns [3062, 3081], not K3's 3042-3061" in final["within_bar_withheld"]
        record = th.run_record(th.load_run_history(_stage(tmp_path), read_std=False, judged=judged), [])
        assert "withheld: noise_matched_own" in th._k3_table(record)

    def test_the_final_slot_without_a_recorded_step_is_unbound(self, tmp_path):
        judged = tmp_path / "judged"
        _judge_file(judged, "judge_final.json", joint=0, own=0, checks={})
        point = th.read_judge_k3(judged, seed=42, final_step=12_001_280)["checkpoints"][0]
        assert point["timesteps"] is None and point["joint_within_bar"] is None
        assert "checkpoint_num_timesteps" in point["within_bar_withheld"]
        assert "no such directory" in th.read_judge_k3(tmp_path / "nowhere")["why"]

    @pytest.mark.parametrize(
        "changes",
        [
            {"noise_matched_own": {"n": 20, "falls": -1, "seeds": [3042, 3061]}},
            {"noise_matched_own": {"n": 20, "falls": 21, "seeds": [3042, 3061]}},
            {"noise_matched_own": {"n": 20, "falls": 0}},
            {"noise_matched_own": {"n": 20, "falls": 0, "seeds": [3042, 3061], "fall_seeds": [3043]}},
            {"noise_matched_own": {"n": 20, "falls": 0, "seeds": [3042, 3061], "episodes_detail": "invalid"}},
            {"seed": None},
            {"checks": {"checkpoint_num_timesteps": 123}},
            {"steps": "final"},
        ],
    )
    def test_unverified_k3_panels_never_receive_or_plot_a_grade(self, tmp_path, changes):
        judged = tmp_path / "judged"
        _judge_file(judged, "judge_6291456.json", joint=0, own=0, **changes)
        run = th.load_run_history(_stage(tmp_path), read_std=False, judged=judged)
        (point,) = run.k3["checkpoints"]
        assert not point["verified"] and point["within_bar_withheld"]
        assert point["own_within_bar"] is point["joint_within_bar"] is None
        assert not th._k3_points(run)
        assert run.last_step < th.K3_SLOT_STEPS

    def test_nonstandard_denominators_only_appear_in_the_table(self, tmp_path):
        judged = tmp_path / "judged"
        _judge_file(judged, "judge_final.json", joint=1, own=0, noise_matched_own={"n": 10, "falls": 2})
        run = th.load_run_history(_stage(tmp_path), read_std=False, judged=judged)
        assert "2 / 10" in th._k3_table(th.run_record(run, []))
        assert not th._k3_points(run)
        context = th._make_context([run], marks=[], smooth=5)
        assert len(th._exploration_figure(context, title="t", dpi=30, width=12.0).axes) == 1
        assert "judge_k3" not in th.summary([run], title="t", marks=[], smooth=1)["rules"]

    @pytest.mark.parametrize("other", [{"species": "velociraptor_mongoliensis"}, {"stage": 2}, {"name": "locomote"}])
    def test_a_matching_seed_cannot_attach_a_hold_judge_to_another_task(self, tmp_path, other):
        stage = _stage(tmp_path)
        config = stage / th.STAGE_CONFIG_FILENAME
        config.write_text(json.dumps({**json.loads(config.read_text()), **other}))
        run = th.load_run_history(stage, read_std=False, judged=self._judged(tmp_path))
        assert run.k3 is None and any("--judged" in error for error in run.errors)

    def test_the_outcomes_page_draws_it_only_when_judge_files_are_named(self, tmp_path):
        stage = _stage(tmp_path)
        config = stage / th.STAGE_CONFIG_FILENAME
        config.write_text(json.dumps({**json.loads(config.read_text()), "stage": "stance"}))
        plain = th.load_run_history(stage, read_std=False)
        judged = th.load_run_history(stage, read_std=False, judged=self._judged(tmp_path))
        outcomes = th.PAGES[0]
        assert len(th._panels(outcomes, th._make_context([plain], marks=[], smooth=5))) == 4
        figure = th._page_figure(
            outcomes, th._make_context([judged], marks=[], smooth=5), title="t", dpi=30, width=12.0
        )
        panel = figure.axes[4]
        assert panel.get_title(loc="left").startswith("Judge K3 readout, never a verdict")
        legend = [text.get_text() for text in panel.get_legend().get_texts()]
        assert legend == [
            "joint-space noise falls (K3)",
            "joint-space noise falls (report only)",
            "own-sigma falls (K3)",
            "own-sigma falls (report only)",
        ]
        texts = [text.get_text() for text in panel.texts]
        assert "3/0" in texts and "1/1" in texts and "2/0" not in texts  # counts written at K3's checkpoints only
        # One label for both bars (two overprint once the falls axis spans more than a few falls), and the counts
        # boxed over the marks and that label.
        assert [text for text in texts if text.startswith("K3 bar")] == [
            "K3 bars: joint <= 2 (dashed), own <= 1 (dotted)"
        ]
        label = next(text for text in panel.texts if text.get_text().startswith("K3 bars"))
        counts = [text for text in panel.texts if text.get_text() in ("3/0", "1/1")]
        assert all(text.get_bbox_patch() is not None and text.get_zorder() > label.get_zorder() for text in counts)
        caption = th.render_pages([judged], title="t", marks=[], dpi=30)[0][0].caption
        assert "readout of the stance5 replication judge's K3 criterion" in caption and "never a verdict" in caption

    def test_a_comparison_draws_one_strip_cell_per_judged_checkpoint(self, tmp_path):
        runs = [
            th.load_run_history(_stage(tmp_path, name="a"), label="a", read_std=False, judged=self._judged(tmp_path)),
            th.load_run_history(_stage(tmp_path, name="b"), label="b", read_std=False),
        ]
        figure = th._page_figure(th.PAGES[0], th._make_context(runs, marks=[], smooth=5), title="t", dpi=30, width=12.0)
        strip = figure.axes[4]
        assert len([patch for patch in strip.patches if patch.get_fill()]) == 3
        assert len([patch for patch in strip.patches if not patch.get_fill()]) == 2  # K3's two checkpoints
        texts = [text.get_text() for text in strip.texts]
        assert {"2/0", "3/0", "1/1", "no judge files"} <= set(texts)
        # The final checkpoint's cell (K3's) is drawn whole, not cut at the axes' right edge.
        right = max(patch.get_x() + patch.get_width() for patch in strip.patches)
        assert right <= strip.get_xlim()[1]
        figure = th._exploration_figure(th._make_context(runs, marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert {label for label in figure.axes[1].get_legend_handles_labels()[1] if "judge " in label} == {
            "a: judge joint-space falls",
            "a: judge own-sigma falls",
        }

    def test_the_json_html_and_table_carry_it(self, tmp_path, capsys):
        stage = _stage(tmp_path)
        out = tmp_path / "reports" / "k3"
        judged = self._judged(tmp_path)
        argv = [str(stage), "--out", str(out), "--no-std", "--dpi", "30", "--mark-steps", str(4194304)]
        assert script.main([*argv, "--judged", str(judged)]) == 0, capsys.readouterr().err
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        record = document["runs"][0]
        assert [p["joint_falls"] for p in record["judge_k3"]["checkpoints"]] == [2, 3, 1]
        assert "judge_k3" in document["rules"] and record["judge_k3"]["source"] == str(judged)
        text = (out / th.HTML_FILENAME).read_text(encoding="utf-8")
        assert "judge K3 readout" in text and "never a verdict" in text and "judge_6291456.json" in text
        # The stage-end report (no judge files) and a run given "-" draw none.
        assert script.main([*argv, "--judged", "-"]) == 0
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        assert document["runs"][0]["judge_k3"] is None
        assert "judge_k3" not in document["rules"]
        text = re.sub(r"<[^>]+>", "", (out / th.HTML_FILENAME).read_text(encoding="utf-8"))
        assert "Leg actuator exploration noise" in text
        assert "K3" not in text and "stance3" not in text and "stance5" not in text
        with pytest.raises(SystemExit):
            script.main([*argv, "--judged", str(judged), str(judged)])

    @pytest.mark.parametrize("group", ["new", "stance5"])
    def test_the_readout_of_the_runs_the_repo_records_agrees_with_their_scored_k3(self, tmp_path, group):
        """The replication's score of record (results/scores/score_final.json.gz) and the K3 mechanism readouts
        (k3readouts/out) hold each judge file's recorded falls: the readout of files carrying them reproduces the
        scorer's K3 values at 6,291,456 and the final, and its within-bar flags agree with the scorer's K3 pass."""
        import gzip

        from environments.shared.paths import REPOSITORY_ROOT

        root = REPOSITORY_ROOT / "docs" / "investigations" / "stance_2026_10" / "stance5" / "replication"
        with gzip.open(root / "results" / "scores" / "score_final.json.gz", "rt", encoding="utf-8") as handle:
            score = json.load(handle)
        for run_id, run in score[group].items():
            judged = tmp_path / run_id
            for cell in run["cells"].values():
                if not cell:
                    continue
                name = Path(cell["path"]).name
                extra = {"checks": {"checkpoint_num_timesteps": 12_001_280}} if name == "judge_final.json" else {}
                _judge_file(
                    judged,
                    name,
                    joint=cell["noise_joint_falls_recorded"],
                    own=cell["noise_own_falls_recorded"],
                    seed=run["seed"],
                    **extra,
                )
            k3 = th.read_judge_k3(judged, seed=run["seed"])
            slots = {
                ("6.3M" if p["timesteps"] == th.K3_SLOT_STEPS else "final"): p
                for p in k3["checkpoints"]
                if p["k3_slot"]
            }
            recorded = run["criteria"]["K3"]
            assert {slot: p["joint_falls"] for slot, p in slots.items()} == recorded["joint_falls"], run_id
            assert {slot: p["own_falls"] for slot, p in slots.items()} == recorded["own_falls"], run_id
            within = all(p["joint_within_bar"] and p["own_within_bar"] for p in slots.values())
            assert within == recorded["pass"], run_id
            for slot, steps in (("6.3M", "6291456"), ("final", "final")):
                readout = root / "k3readouts" / "out" / run_id / f"k3r_{steps}.json"
                for candidate in sorted(readout.parent.glob(f"k3r_{steps}*.json")) if readout.parent.is_dir() else []:
                    full = json.loads(candidate.read_text(encoding="utf-8"))["conditions"]["full"]
                    assert full["judge_falls"] == slots[slot]["joint_falls"], (run_id, candidate.name)

    def test_the_committed_k3_extract_reads_as_its_index_and_the_scored_k3(self):
        """The compact K3 extract of the five band runs' judge files (stance5/k3extract/, the records change of
        2026-10-27) is read by --judged as the judge's own directories are: every file is a point, its falls and
        episodes are the index's row, and the K3 checkpoints give the replication score of record's K3 values."""
        import gzip

        from environments.shared.paths import REPOSITORY_ROOT

        stance5 = REPOSITORY_ROOT / "docs" / "investigations" / "stance_2026_10" / "stance5"
        extract = stance5 / "k3extract"
        with open(extract / "k3_extract.csv", encoding="utf-8", newline="") as handle:
            index = list(csv.DictReader(handle))
        with gzip.open(
            stance5 / "replication" / "results" / "scores" / "score_final.json.gz", "rt", encoding="utf-8"
        ) as handle:
            score = json.load(handle)
        scored = {**score["new"], **score["stance5"]}
        run_ids = sorted({row["run_id"] for row in index})
        assert run_ids == sorted(scored)
        for run_id in run_ids:
            rows = [row for row in index if row["run_id"] == run_id]
            k3 = th.read_judge_k3(extract / run_id, seed=scored[run_id]["seed"])
            assert not k3["skipped"] and not k3["not_read"] and "why" not in k3, run_id
            got = [
                (p["file"], p["timesteps"], p["joint_falls"], p["joint_episodes"], p["own_falls"], p["own_episodes"])
                for p in k3["checkpoints"]
            ]
            want = [
                (
                    r["file"],
                    int(r["timesteps"]),
                    int(r["joint_falls"]),
                    int(r["joint_n"]),
                    int(r["own_falls"]),
                    int(r["own_n"]),
                )
                for r in rows
            ]
            assert got == want, run_id
            assert all("panel_issues" not in p for p in k3["checkpoints"]), run_id
            slots = {
                ("6.3M" if p["timesteps"] == th.K3_SLOT_STEPS else "final"): p
                for p in k3["checkpoints"]
                if p["k3_slot"]
            }
            recorded = scored[run_id]["criteria"]["K3"]
            assert {slot: p["joint_falls"] for slot, p in slots.items()} == recorded["joint_falls"], run_id
            assert {slot: p["own_falls"] for slot, p in slots.items()} == recorded["own_falls"], run_id
            within = all(p["joint_within_bar"] and p["own_within_bar"] for p in slots.values())
            assert within == recorded["pass"], run_id


class TestRefusal:
    def test_an_out_inside_the_run_is_refused(self, tmp_path):
        stage = _stage(tmp_path)
        assert script.refusal(stage / "figures", [stage]) is not None
        assert script.refusal(stage.parent / "report", [stage]) is not None
        assert script.refusal(tmp_path / "reports" / "a", [stage]) is None

    def test_the_provenance_ancestor_is_the_run(self, tmp_path):
        run_dir = tmp_path / "drive" / "run_x"
        stage = run_dir / "nested" / "01_hold"
        stage.mkdir(parents=True)
        (run_dir / "provenance.json").write_text("{}", encoding="utf-8")
        assert script.refusal(run_dir / "elsewhere", [stage]) is not None
        assert script.refusal(tmp_path / "drive" / "reports", [stage]) is None

    def test_duplicate_labels_are_refused(self, tmp_path, capsys):
        first = _stage(tmp_path / "x", name="same")
        second = _stage(tmp_path / "y", name="same")
        out = tmp_path / "reports" / "dup"
        assert script.main([str(first), str(second), "--out", str(out), "--no-std"]) == 1
        assert "share a label" in capsys.readouterr().err and not out.exists()
        with pytest.raises(SystemExit):
            script.main([str(first), str(second), "--out", str(out), "--no-std", "--labels", "a", "a"])

    def test_main_writes_nothing_when_refused(self, tmp_path, capsys):
        stage = _stage(tmp_path)
        out = stage.parent / "history"
        assert script.main([str(stage), "--out", str(out), "--no-std"]) == 2
        assert not out.exists()
        assert "refusing" in capsys.readouterr().err


class TestRender:
    def test_one_run_end_to_end(self, tmp_path, capsys):
        stage = _stage(tmp_path)
        out = tmp_path / "reports" / "one"
        status = script.main(
            [str(stage), "--out", str(out), "--no-std", "--dpi", "30", "--mark-steps", "4096", "final"]
        )
        assert status == 0, capsys.readouterr().err
        pngs = sorted(out.glob("*.png"))
        # Keep the report contract independent of the page registry and the module split.
        assert (
            [p.stem for p in pngs]
            == th.page_names()
            == [
                "01_outcomes",
                "02_saturation",
                "03_foot_cop",
                "04_pad_cop",
                "05_digits_margins",
                "06_balance",
                "07_sole_roll",
                "08_floor_forces",
                "09_asymmetry",
                "10_policy_std",
                "11_head_posture",
                "12_hip_roll",
                "13_commands",
                "14_tail_body",
                "15_energy",
                "16_drift_slip",
                "17_exploration_k3",
                "18_obs_normalization",
                "19_body_dynamics",
                "20_gait_ledger",
            ]
        )
        assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        assert document["schema"] == th.SCHEMA == "mesozoic.training-history/v1"
        assert document["errors"] == [] and document["pages"] == [p.name for p in pngs]
        assert set(document) == {
            "schema",
            "generated_at",
            "title",
            "report_only",
            "marks",
            "rules",
            "not_recorded",
            "runs",
            "pages",
            "errors",
        }
        record = document["runs"][0]
        assert record["saturation"]["first_alarm_at"] == 3 * STEP
        assert record["evaluations"]["clean"] == [9, 4, 3, 10]
        assert record["bars"]["max_sole_tilt_deg"] == 2.0 and record["band_active"] is True
        assert document["marks"]["resolved"] == [4096]
        assert record["checkpoint_table"][0]["at"] == "J 4,096" and record["checkpoint_table"][0]["saturated"] == 6
        text = (out / th.HTML_FILENAME).read_text(encoding="utf-8")
        assert text.count("data:image/png;base64,") == len(pngs) and "Hip roll" in text
        assert not list(stage.parent.rglob("*.png")) and not list(stage.parent.rglob("*.html"))

    def test_comparison_pages(self, tmp_path):
        runs = [
            th.load_run_history(_stage(tmp_path, name="a"), label="a", group="band", read_std=False),
            th.load_run_history(
                _stage(tmp_path, saturated=[0, 0, 0, 0], name="b"), label="b", group="control", read_std=False
            ),
        ]
        pages, errors = th.render_pages(runs, title="a against b", marks=[STEP], dpi=30)
        assert errors == [] and [page.name for page in pages] == th.page_names()
        assert all(page.png[:4] == b"\x89PNG" for page in pages)
        assert "colour per seed" in pages[0].caption and "10 episodes per evaluation" in pages[0].caption

    @staticmethod
    def _texts(axis) -> list[str]:
        return [text.get_text() for text in axis.texts]

    def test_one_run_panels_draw_their_bars_band_and_marks(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        context = th._make_context([run], marks=[2 * STEP], smooth=5)
        spec = {page.name: page for page in th.PAGES}
        figure = th._page_figure(spec["04_pad_cop"], context, title="t", dpi=30, width=12.0)
        signed, rail, over, pad_band = figure.axes[:4]
        # The pad band's edges on the signed panel, the rail's bar on the rail's own panel only.
        assert any("pad band edge +0.65" in text for text in self._texts(signed))
        assert not any("bar" in text for text in self._texts(signed))
        assert any("max_sole_cop_fore_aft bar 0.8" in text for text in self._texts(rail))
        assert 0.8 in [line.get_ydata()[0] for line in rail.lines if line.get_linestyle() == "--"]
        for axis in (signed, rail, over, pad_band):
            assert not any("not recorded" in text for text in self._texts(axis))
        assert "J 4k" in self._texts(signed)
        # The alarm (third evaluation) is a dotted vertical line; J a solid one.
        xs = {round(float(line.get_xdata()[0]) * 1e6) for line in signed.lines if len(line.get_xdata()) == 2}
        assert {2 * STEP, 3 * STEP} <= xs
        roll = th._page_figure(spec["07_sole_roll"], context, title="t", dpi=30, width=12.0)
        assert any("bar 4 mm (0.004 m)" in text for text in self._texts(roll.axes[1]))
        falls = th._page_figure(spec["01_outcomes"], context, title="t", dpi=30, width=12.0).axes[1]
        assert "1" in self._texts(falls) and falls.get_ylim()[1] >= 3

    def test_comparison_counts_are_unsmoothed_strips(self, tmp_path):
        runs = [
            th.load_run_history(_stage(tmp_path, name="a"), label="a", group="band", read_std=False),
            th.load_run_history(
                _stage(tmp_path, saturated=[0, 0, 0, 0], name="b"), label="b", group="control", read_std=False
            ),
        ]
        context = th._make_context(runs, marks=[STEP], smooth=5)
        figure = th._page_figure(th.PAGES[1], context, title="t", dpi=30, width=12.0)
        strip = figure.axes[0]
        # One cell per evaluation per run, coloured by the raw count; the flagged evaluations outlined.
        cells = [patch for patch in strip.patches if patch.get_fill()]
        assert len(cells) == 8
        outlined = [patch for patch in strip.patches if not patch.get_fill()]
        assert len(outlined) == 2  # run a's evaluations 2 and 3 (6 and 7 flagged episodes)
        assert "a" in self._texts(strip) and "b" in self._texts(strip)

    def test_a_comparisons_run_labels_sit_at_their_lines_ends(self, tmp_path):
        """Each run's name sits at its line's last value under the panel's final view limits (the lines only request
        an autoscale; reading the limits before it is applied put the labels where earlier limits would). No alarm
        and no mark: their vertical lines happen to apply the autoscale first."""
        runs = [
            th.load_run_history(
                _posture_stage(tmp_path, name=name, constant={"neck_pitch_mean_deg": neck}, saturated=[0, 0, 0, 0]),
                label=name,
                read_std=False,
            )
            for name, neck in (("low", 12.0), ("high", 33.0))
        ]
        figure = th._page_figure(
            th.POSTURE_PAGES[0], th._make_context(runs, marks=[], smooth=5), title="t", dpi=30, width=12.0
        )
        neck = figure.axes[2]
        figure.canvas.draw()
        low, high = neck.get_ylim()
        labels = {text.get_text(): text.get_position()[1] for text in neck.texts}
        for name, value in (("low", 12.0), ("high", 33.0)):
            assert abs(labels[name] - (value - low) / (high - low)) < 0.1, (name, labels, (low, high))

    def test_at_most_eight_runs(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        with pytest.raises(ValueError, match="at most 8"):
            th.render_pages([run] * 9, title="t", marks=[])

    def test_final_mark_resolves_per_run(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert th.resolve_marks([4096, "final"], [run]) == [4096]
        run.checkpoint_steps["final"] = 9000
        assert th.resolve_marks(["final", 4096], [run]) == [4096, 9000]


def test_the_comparison_smoothing_keeps_the_length_and_skips_nan():
    values = np.asarray([1.0, math.nan, 3.0, 5.0])
    smoothed = th._smooth(values, 5)
    assert smoothed.shape == values.shape
    assert smoothed.tolist() == pytest.approx([2.0, 3.0, 3.0, 4.0])
    unsmoothed = th._smooth(values, 1)
    assert unsmoothed[0] == 1.0 and math.isnan(unsmoothed[1]) and unsmoothed[2:].tolist() == [3.0, 5.0]
    assert math.isnan(th._smooth(np.asarray([math.nan]), 3)[0])


def test_colours_follow_the_seed_and_line_styles_the_group(tmp_path):
    runs = [
        th.load_run_history(_stage(tmp_path, name=name), label=name, group=group, read_std=False)
        for name, group in (("band_a", "band"), ("control_a", "control"))
    ]
    runs[1].seed = 42  # both seed 42 (the synthetic stage_config's)
    context = th._make_context(runs, marks=[], smooth=5)
    assert context.colours[0] == context.colours[1] and context.styles[0] != context.styles[1]
    runs[1].group = "band"  # the same (seed, group) twice: colour per run instead
    assert len(set(th._make_context(runs, marks=[], smooth=5).colours)) == 2


def test_the_final_mark_row_only_reads_the_final_std(tmp_path):
    run = th.load_run_history(_stage(tmp_path), read_std=False)
    run.checkpoint_steps["final"] = 9000
    run.actuators = ["r_hip_pitch_act", "l_hip_pitch_act", "tail_3_pitch_act"]
    run.policy_std["checkpoints"] = [
        {"name": "stage1_8192_steps.zip", "kind": "periodic", "timesteps": 8192, "std": np.asarray([0.5, 0.5, 0.2])},
        {"name": "stage1_final.zip", "kind": "final", "timesteps": 9000, "std": np.asarray([0.4, 0.4, 0.1])},
    ]
    rows = th.checkpoint_rows(run, th.resolve_marks([4 * STEP, "final"], [run]))
    final = next(row for row in rows if row["at"] == "J 9,000 (final)")
    assert final["evaluation_timesteps"] is None and "Post-update" in final["note"]
    assert final["std_checkpoint"] == "stage1_final.zip" and final["std_tail_3_pitch"] == pytest.approx(0.1)
    at_last = next(row for row in rows if row["at"] == "J 8,192")
    assert at_last["std_checkpoint"] == "stage1_8192_steps.zip" and "note" not in at_last
    assert [row["at"] for row in rows][-1] == "last evaluation"

    # The final archive is the only one saved at this step. Never use it to
    # infer the std of the earlier policy that ran the training screen.
    run.policy_std["checkpoints"] = [dict(run.policy_std["checkpoints"][-1], timesteps=4 * STEP)]
    run.checkpoint_steps.update(final=4 * STEP, best=4 * STEP)
    rows_by_name = {r["at"]: r for r in th.checkpoint_rows(run, [7000, 4 * STEP])}
    assert rows_by_name["J 7,000"]["evaluation_timesteps"] is None
    assert "std_checkpoint" not in rows_by_name["best"]
    assert "std_checkpoint" not in rows_by_name["last evaluation"]
    assert rows_by_name["J 8,192 (final)"]["std_checkpoint"] == "stage1_final.zip"


# ---------------------------------------------------------------------------------------------- pages 13-19
#: The T. rex actuators in action order (the checkout's MJCF), whose command columns the body ledger holds.
TYRANNOSAURUS_REX_ACTUATORS = (
    "neck_pitch_act neck_yaw_act head_pitch_act r_hip_pitch_act r_hip_roll_act r_knee_act r_ankle_act l_hip_pitch_act "
    "l_hip_roll_act l_knee_act l_ankle_act tail_1_pitch_act tail_1_yaw_act tail_2_pitch_act tail_3_pitch_act"
).split()


def _body_stage(tmp_path: Path, *, name: str = "bodied", nan_columns: tuple[str, ...] = ()) -> Path:
    """:func:`_stage` with a few of the body columns (``gait.body_telemetry``) appended, as the ledger writes them.

    Evaluation k: tail_3's command 0.3 k (+ rail from evaluation 3 on, on episodes 0-1), the tail chord -k degrees
    (window min -k - 1, max -k + 1), the legs' absolute work 10^k J, the right foot's slip 0.01 (k + 1) m, the
    tail_1_pitch stop share 0.5 from evaluation 2; *nan_columns* nan on every episode (a part the model lacks).
    """
    stage = _stage(tmp_path, name=name)
    rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
    body = [f"{actuator}_command_mean" for actuator in TYRANNOSAURUS_REX_ACTUATORS] + [
        "actuators_at_rail",
        "rail_actuators",
        "actuators_parked",
        "parked_actuators",
        "tail_1_pitch_mean_deg",
        "tail_tip_chord_mean_deg",
        "tail_tip_chord_min_deg",
        "tail_tip_chord_max_deg",
        "root_roll_mean_deg",
        "root_roll_min_deg",
        "root_roll_max_deg",
        "legs_work_abs_j",
        "tail_work_abs_j",
        "neck_head_work_abs_j",
        "r_slip_m",
        "l_slip_m",
        "r_site_travel_m",
        "l_site_travel_m",
        "tail_1_pitch_stop_share",
        "r_knee_stop_share",
        "tail_base_pitch_moment_mean_nm",
        "neck_base_pitch_moment_mean_nm",
        "head_angular_rate_rms_dps",
    ]
    for row in rows:
        k, episode = int(row["evaluation"]), int(row["episode"])
        row.update({column: 0.0 for column in body if column not in ("rail_actuators", "parked_actuators")})
        rail = k >= 3 and episode < 2
        row.update(
            tail_3_pitch_act_command_mean=0.3 * k,
            neck_pitch_act_command_mean=-0.65,
            actuators_at_rail=1 if rail else 0,
            rail_actuators="tail_3_pitch_act+" if rail else "",
            actuators_parked=1,
            parked_actuators="neck_pitch_act-",
            tail_tip_chord_mean_deg=-float(k),
            tail_tip_chord_min_deg=-float(k) - 1.0,
            tail_tip_chord_max_deg=-float(k) + 1.0,
            legs_work_abs_j=10.0**k,
            tail_work_abs_j=0.5,
            neck_head_work_abs_j=2.0,
            r_slip_m=0.01 * (k + 1),
            l_slip_m=0.02,
            tail_1_pitch_stop_share=0.5 if k >= 2 else 0.0,
            tail_base_pitch_moment_mean_nm=70.0,
            neck_base_pitch_moment_mean_nm=-42.0,
        )
        row.update({column: math.nan for column in nan_columns})
    _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS + body)
    return stage


def _fake_vecnorm(
    path: Path,
    monkeypatch,
    mean,
    var,
    *,
    epsilon: Any = 1e-8,
    clip: float = 10.0,
    count: Any = 100.0,
    protocol: int | None = None,
) -> None:
    """A VecNormalize pickle as SB3 writes one (the class names it carries), from stand-in classes registered under
    SB3's module names for the dump only: the reader never imports them.  ``protocol`` ``None``: pickle's default."""
    import pickle
    import sys
    import types

    names = {
        "stable_baselines3.common.vec_env.vec_normalize": "VecNormalize",
        "stable_baselines3.common.running_mean_std": "RunningMeanStd",
    }
    with monkeypatch.context() as patch:
        for module in ("stable_baselines3", "stable_baselines3.common", "stable_baselines3.common.vec_env", *names):
            patch.setitem(sys.modules, module, types.ModuleType(module))
        classes = {}
        for module, name in names.items():
            cls = type(name, (), {"__module__": module})
            cls.__qualname__ = name
            setattr(sys.modules[module], name, cls)
            classes[name] = cls
        rms = classes["RunningMeanStd"]()
        rms.mean = np.asarray(mean, dtype=float) if isinstance(mean, list) else mean
        rms.var, rms.count = np.asarray(var, dtype=float), count
        wrapper = classes["VecNormalize"]()
        wrapper.obs_rms, wrapper.epsilon, wrapper.clip_obs, wrapper.norm_obs = rms, epsilon, clip, True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(wrapper, protocol=protocol))


class TestBodyPages:
    def test_the_body_columns_reduce_and_the_rail_and_parked_actuators_are_counted(self, tmp_path):
        run = th.load_run_history(_body_stage(tmp_path), read_std=False)
        chord = run.column("tail_tip_chord_mean_deg")
        assert chord is not None and chord.tolist() == [0.0, -1.0, -2.0, -3.0]
        assert run.column("tail_tip_chord_min_deg", "min").tolist() == [-1.0, -2.0, -3.0, -4.0]
        assert "rail_actuators" not in run.evaluations["columns"]  # text, tallied below
        # Evaluation 0's falling episode is not full-horizon: 9 parked episodes there, 10 after.
        assert run.evaluations["parked_named"] == [{"neck_pitch_act -": 9}] + [{"neck_pitch_act -": 10}] * 3
        assert run.evaluations["rail_named"] == [{}, {}, {}, {"tail_3_pitch_act +": 2}]
        assert run.series("rail_episodes").tolist() == [0.0, 0.0, 0.0, 2.0]
        assert th.named_classes("tail_3_pitch_act+;r_ankle_act-") == ["tail_3_pitch_act +", "r_ankle_act -"]
        assert not run.body_unmeasured and not any("body columns" in entry for entry in run.absent)

    def test_the_pages_draw_them_with_their_lines_and_a_pair_in_one_colour(self, tmp_path):
        run = th.load_run_history(_body_stage(tmp_path), read_std=False)
        context = th._make_context([run], marks=[], smooth=5)
        spec = {page.name: page for page in th.BODY_PAGES + th.DYNAMICS_PAGES}
        figure = th._page_figure(spec["13_commands"], context, title="t", dpi=30, width=12.0)
        legs, tail, other, rail, parked = figure.axes[:5]
        texts = [text.get_text() for text in legs.texts]
        assert any("parked +/-0.6" in text for text in texts) and any("rail +/-1" in text for text in texts)
        lines = {line.get_label(): line for line in legs.get_lines() if not line.get_label().startswith("_")}
        assert lines["r_knee_act"].get_color() == lines["l_knee_act"].get_color()
        assert lines["r_knee_act"].get_linestyle() == "-" and lines["l_knee_act"].get_linestyle() == "--"
        assert {line.get_label() for line in tail.get_lines()} >= {"tail_3_pitch_act", "tail_1_pitch_act"}
        assert "neck_pitch_act" in {line.get_label() for line in other.get_lines()}
        assert any("tail_3_pitch_act + (2)" == label for label in rail.get_legend_handles_labels()[1])
        energy = th._page_figure(spec["15_energy"], context, title="t", dpi=30, width=12.0).axes[0]
        assert energy.get_yscale() == "log"
        dynamics = th._page_figure(spec["19_body_dynamics"], context, title="t", dpi=30, width=12.0)
        stops = {line.get_label() for line in dynamics.axes[0].get_lines()}
        assert "tail_1_pitch" in stops and "r_knee" not in stops  # never on its stop: not drawn

    def test_an_older_ledger_renders_every_new_page_with_labelled_absent_panels(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert any("the body columns" in entry and "older ledger" in entry for entry in run.absent)
        pages, errors = th.render_pages([run], title="old", marks=[], dpi=30)
        assert errors == [] and [page.name for page in pages] == th.page_names()
        captions = {page.name: page.caption for page in pages}
        assert "this ledger records none" in captions["13_commands"]
        context = th._make_context([run], marks=[], smooth=5)
        spec = {page.name: page for page in th.BODY_PAGES}
        axis = th._page_figure(spec["16_drift_slip"], context, title="t", dpi=30, width=12.0).axes[0]
        assert any("not recorded in these files" in text.get_text() for text in axis.texts)
        # The rail and parked tallies name their own columns, not the saturating actuator's.
        commands = th._page_figure(spec["13_commands"], context, title="t", dpi=30, width=12.0)
        notes = [" ".join(text.get_text().split()) for axis in commands.axes for text in axis.texts]
        assert "not recorded in these files (rail_actuators)" in notes
        assert "not recorded in these files (parked_actuators)" in notes
        assert not any("saturated_actuator" in note for note in notes)
        exploration = th._exploration_figure(context, title="t", dpi=30, width=12.0)
        assert len(exploration.axes) == 1

    def test_an_absent_note_wraps_to_its_axis_not_to_the_figure(self):
        from matplotlib.figure import Figure

        figure = Figure(figsize=(12.0, 4.0))
        axis = figure.add_axes((0.1, 0.1, 0.5, 0.8))  # 6 inches wide
        th._absent(axis, "an absent note that is much longer than its axis is wide " * 6)
        (text,) = axis.texts
        lines = text.get_text().split("\n")
        assert len(lines) > 1 and max(map(len, lines)) <= int(0.94 * 6.0 * 72 / (9.5 * 0.56))

    def test_a_part_the_model_lacks_reads_as_absent_with_its_reason(self, tmp_path):
        stage = _body_stage(tmp_path, nan_columns=("tail_tip_chord_mean_deg", "tail_tip_chord_min_deg"))
        run = th.load_run_history(stage, read_std=False)
        assert {"tail_tip_chord_mean_deg", "tail_tip_chord_min_deg"} <= set(run.body_unmeasured)
        context = th._make_context([run], marks=[], smooth=5)
        spec = {page.name: page for page in th.BODY_PAGES}
        axis = th._page_figure(spec["14_tail_body"], context, title="t", dpi=30, width=12.0).axes[0]
        assert any("reason unrecorded" in text.get_text() for text in axis.texts)

    def test_a_comparison_draws_one_panel_per_column(self, tmp_path):
        runs = [
            th.load_run_history(_body_stage(tmp_path, name="a"), label="a", read_std=False),
            th.load_run_history(_stage(tmp_path, name="b"), label="b", read_std=False),
        ]
        context = th._make_context(runs, marks=[], smooth=3)
        spec = {page.name: page for page in th.BODY_PAGES}
        panels = th._panels(spec["13_commands"], context)
        assert [panel.member for panel in panels[:2]] == ["r_hip_pitch_act_command_mean", "r_hip_roll_act_command_mean"]
        assert len([panel for panel in panels if panel.member]) == len(TYRANNOSAURUS_REX_ACTUATORS)
        pages, errors = th.render_pages(runs, title="a and b", marks=[], dpi=30)
        assert errors == [] and len(pages) == len(th.page_names())


class TestExplorationAndK3:
    @pytest.mark.parametrize(
        ("species", "embodiment", "n_legs", "root"),
        [
            ("triceratops_horridus", "anatomical", 16, "trunk"),
            ("velociraptor_mongoliensis", "anatomical", 8, "pelvis"),
            ("brachiosaurus_altithorax", "anatomical", 20, "torso"),
            ("dibothrosuchus_elaphros", "anatomical", 20, "torso"),
            ("triceratops_horridus", "robot", 12, "torso"),
            ("tyrannosaurus_rex", "anatomical", 8, "pelvis"),
            ("compsognathus_longipes", "anatomical", 10, "pelvis"),
            ("compsognathus_longipes", "robot", 12, "pelvis"),
            ("allosaurus_fragilis", "anatomical", 10, "pelvis"),
        ],
    )
    def test_commands_and_exploration_use_the_recorded_work_groups(self, tmp_path, species, embodiment, n_legs, root):
        pytest.importorskip("mujoco")
        from environments.shared.gait.body_telemetry import BodyLayout
        from environments.shared.gait.morphology import Morphology
        from environments.shared.model_id import ModelId
        from environments.shared.species_registry import env_class

        model = ModelId(species, embodiment)
        env = env_class(model)()
        try:
            layout = BodyLayout.from_env(env, Morphology.from_env(env, model))
        finally:
            env.close()
        expected = list(dict(layout.groups)["legs"])
        assert len(expected) == n_legs
        names = layout.actuator_names
        # No stage config or access to a matching checkout is needed to read the recorded layout.
        record = layout.report_metadata()
        record["settle_steps"] = 75
        np.savez(tmp_path / "evaluations.npz", body_layout_json=json.dumps(record))
        np.savez(
            tmp_path / th.POLICY_PROBE_FILENAME, update_timesteps=[STEP], std_per_actuator=np.ones((1, len(names)))
        )
        row = {"timesteps": STEP, "full_horizon": 1, **{f"{name}_command_mean": 0.1 for name in names}}
        _write_csv(tmp_path / th.EVAL_EPISODES_FILENAME, [row])
        run = th.load_run_history(tmp_path, read_std=False)
        assert run.root_body == root and run.settle_steps == 75 and run.missing_reasons == layout.reasons
        assert th.exploration_std(run)["leg_indices"] == expected
        legs, tail, other = th.BODY_PAGES[0].quantities[:3]
        assert th.member_columns([run], legs) == [f"{names[i]}_command_mean" for i in expected]
        assert sum(len(th.member_columns([run], q)) for q in (legs, tail, other)) == len(names)
        if species == "triceratops_horridus" and embodiment == "anatomical":
            assert sum("shoulder" in names[i] or "elbow" in names[i] for i in expected) == 6
        if species == "velociraptor_mongoliensis":
            assert any("claw" in key for key in th.member_columns([run], other))
        if species == "brachiosaurus_altithorax":
            context = th._make_context([run], marks=[], smooth=1)
            axis = th._exploration_figure(context, title="t", dpi=30, width=12.0).axes[0]
            labels = axis.get_legend_handles_labels()[1]
            assert len(set(labels)) == 10 and "front knee (r = l, tied)" in labels
            run.actuators = list(names)
            run.policy_std["checkpoints"] = [{"timesteps": STEP, "kind": "periodic", "std": np.ones(len(names))}]
            figure = th._std_figure(context, title="t", dpi=30, width=12.0)
            labels = figure.axes[0].get_legend_handles_labels()[1]
            assert {"front knee (r = l)", "rear knee (r = l)"} <= set(labels)
            assert [t.get_text() for t in figure.legends[0].get_texts()] == ["periodic checkpoint"]

    def test_unknown_group_metadata_cannot_silently_relabel_legs(self, tmp_path):
        stage = _stage(tmp_path)
        np.savez(stage / "evaluations.npz", body_layout_json=json.dumps({"schema": "unknown"}))
        np.savez(stage / th.POLICY_PROBE_FILENAME, update_timesteps=[STEP], std_per_actuator=np.ones((1, 15)))
        run = th.load_run_history(stage, read_std=False)
        assert th.exploration_std(run) is None
        assert "unsupported body layout schema" in th.exploration_why(run)

    def test_the_leg_std_comes_from_the_probe_and_is_read_at_each_judged_k3_point(self, tmp_path):
        pytest.importorskip("mujoco")  # the actuator names come from the checkout's MJCF
        stage = _stage(tmp_path)
        steps = np.arange(1, 9, dtype=np.int64) * 1_048_576
        std = np.tile(np.linspace(0.3, 0.05, 8)[:, None], (1, 15)).astype(np.float32)
        np.savez(stage / th.POLICY_PROBE_FILENAME, update_timesteps=steps, std_per_actuator=std)
        judged = tmp_path / "judged" / "run_a"
        _judge_file(judged, "judge_2097152.json", joint=1, own=0)
        _judge_file(judged, "judge_6291456.json", joint=2, own=0)
        run = th.load_run_history(stage, read_std=False, judged=judged)
        summary = th.exploration_summary(run)
        assert summary["recorded"] and summary["pairs_tied"] is True
        assert summary["leg_actuators"] == [
            "r_hip_pitch", "r_hip_roll", "r_knee", "r_ankle", "l_hip_pitch", "l_hip_roll", "l_knee", "l_ankle"
        ]  # fmt: skip
        at = summary["leg_std_at_k3"]
        assert [(p["source"], p["timesteps"], p["std_timesteps"]) for p in at] == [
            ("judge", 2_097_152, 2_097_152),
            ("judge", 6_291_456, 6_291_456),
        ]
        assert at[1]["std"]["r_knee"] == pytest.approx(float(std[5, 5]))
        context = th._make_context([run], marks=[], smooth=5)
        figure = th._exploration_figure(context, title="t", dpi=30, width=12.0)
        top, falls = figure.axes[:2]
        assert top.get_yscale() == "log" and "knee (r = l, tied)" in top.get_legend_handles_labels()[1]
        assert "T. rex stance3 0.08 (historical)" in top.get_legend_handles_labels()[1]
        assert [text.get_text() for text in falls.texts] == ["2/0"]  # the K3 checkpoint only, joint/own
        document = th.summary([run], title="t", marks=[], smooth=5)
        assert document["runs"][0]["judge_k3"]["checkpoints"][1]["joint_falls"] == 2
        plain = th.load_run_history(stage, read_std=False, label="unjudged")
        assert "reference" not in th.exploration_summary(plain)
        for runs, expected_axes in (([plain], 1), ([run, plain], 2)):
            figure = th._exploration_figure(th._make_context(runs, marks=[], smooth=5), title="t", dpi=30, width=12)
            assert len(figure.axes) == expected_axes
            assert figure.axes[0].get_xlim()[1] >= steps[-1] / 1e6
            assert not any("stance3" in label for label in figure.axes[0].get_legend_handles_labels()[1])


def test_page_17_draws_the_judges_falls_and_writes_them_at_k3s_checkpoints(tmp_path):
    """The judge's joint-space (diamonds) and own-sigma (crosses) falls at every judged checkpoint; joint/own written
    at K3's checkpoints only, two at one step stacked; K3's bars in the legend, not written over the markers."""
    stage = _stage(tmp_path)
    judged = tmp_path / "judged" / "run_a"
    _judge_file(judged, "judge_4194304.json", joint=1, own=0)
    _judge_file(judged, "judge_6291456.json", joint=2, own=0)
    _judge_file(judged, "judge_final.json", joint=3, own=1, checks={"checkpoint_num_timesteps": 6_291_456})
    run = th.load_run_history(stage, read_std=False, judged=judged)
    falls = th._exploration_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0).axes[1]
    lines = {line.get_label(): line for line in falls.get_lines()}
    joint, own = lines["judge joint-space falls"], lines["judge own-sigma falls"]
    assert (joint.get_marker(), own.get_marker()) == ("D", "P")
    assert np.asarray(joint.get_xdata()) * 1e6 == pytest.approx([4_194_304, 6_291_456, 6_291_456])
    assert np.asarray(joint.get_ydata()).tolist() == [1.0, 2.0, 3.0]
    assert np.asarray(own.get_ydata()).tolist() == [0.0, 0.0, 1.0]
    texts = {text.get_text(): text for text in falls.texts}
    assert set(texts) == {"2/0", "3/1"}  # 4,194,304 is not one of K3's checkpoints
    assert texts["3/1"].xy == texts["2/0"].xy == (6_291_456 / 1e6, 3)  # one anchor, over the higher mark
    assert texts["3/1"].get_position()[1] > texts["2/0"].get_position()[1]  # stacked above it
    assert {"K3 bar: joint-space <= 2 of 20", "K3 bar: own-sigma <= 1 of 20"} <= set(lines)
    assert not any(text.startswith("K3 bar") for text in texts)


def test_the_leg_std_at_a_k3_point_is_the_judges_own_sigma_where_recorded(tmp_path):
    """At a final point the probe's last row is the update before the last train(); the judge's sigma_vector is
    exp(log_std) of the weights K3 rolled, and is read instead; without it the probe's row at or before is read."""
    pytest.importorskip("mujoco")  # the actuator names come from the checkout's MJCF
    stage = _stage(tmp_path)
    steps = np.arange(1, 9, dtype=np.int64) * 1_048_576
    std = np.tile(np.linspace(0.3, 0.05, 8)[:, None], (1, 15)).astype(np.float32)
    np.savez(stage / th.POLICY_PROBE_FILENAME, update_timesteps=steps, std_per_actuator=std)
    judged = tmp_path / "judged" / "run_a"
    _judge_file(judged, "judge_4194304.json", joint=1, own=0)
    vector = [0.04 + 0.001 * index for index in range(15)]
    _judge_file(
        judged,
        "judge_final.json",
        joint=2,
        own=0,
        checks={"checkpoint_num_timesteps": 8_388_608},
        noise_matched_own={"n": 20, "falls": 0, "space": "policy", "sigma_vector": vector, "seeds": [3042, 3061]},
    )
    at = th.exploration_summary(th.load_run_history(stage, read_std=False, judged=judged))["leg_std_at_k3"]
    grid, final = ({p["timesteps"]: p for p in at}[step] for step in (4_194_304, 8_388_608))
    assert grid["std_source"].startswith(th.POLICY_PROBE_FILENAME) and grid["std"]["r_knee"] == pytest.approx(
        float(std[3, 5])
    )
    assert final["std_source"] == "the judge's noise_matched_own sigma_vector" and final["std_timesteps"] == 8_388_608
    assert final["std"]["r_knee"] == pytest.approx(0.045) and final["std"]["l_ankle"] == pytest.approx(0.05)


class TestObsNormalization:
    def test_the_stub_unpickler_refuses_any_other_global(self, tmp_path):
        import os
        import pickle

        class Evil:
            def __reduce__(self):
                return (os.system, ("true",))

        path = tmp_path / "evil.pkl"
        path.write_bytes(pickle.dumps(Evil()))
        with pytest.raises(pickle.UnpicklingError, match="refused"):
            th.read_vecnormalize_stats(path)

    def test_protocol_5_and_fortran_and_byte_swapped_pickles_read_as_numbers(self, tmp_path, monkeypatch):
        """Python 3.14 pickles at protocol 5 by default (numpy's ``_frombuffer``); every layout decodes exactly."""
        for protocol in (4, 5):
            for mean in (
                np.array([0.25, -1.5, 3.0]),
                np.asfortranarray(np.arange(6.0).reshape(2, 3)),
                np.arange(24.0).reshape(2, 3, 4).transpose(2, 0, 1),
                np.array([1.0, 2.0], dtype=">f8"),
            ):
                path = tmp_path / f"p{protocol}.pkl"
                _fake_vecnorm(path, monkeypatch, mean, np.ones(3), count=np.float64(7.5), protocol=protocol)
                stats = th.read_vecnormalize_stats(path)
                assert np.array_equal(stats["mean"], mean) and stats["mean"].dtype == np.float64
                assert stats["count"] == 7.5

    def test_the_stub_unpickler_runs_no_numpy_constructor_and_reads_only_plain_numbers(self, tmp_path, monkeypatch):
        """A pickle calling ``numpy.ndarray(shape, object, bytes)``, or naming a dtype whose state denies the object
        field it declares (numpy's own unpickling then forges object pointers from the bytes, and reading them
        crashes the process), is refused before any array is built; so is a structured or object dtype anywhere
        the report reads a number, and data shorter or longer than its shape."""
        import importlib
        import importlib.util
        import pickle
        import struct

        core = "numpy._core" if importlib.util.find_spec("numpy._core") else "numpy.core"  # numpy 2, numpy 1
        multiarray, numeric = (importlib.import_module(f"{core}.{name}") for name in ("multiarray", "numeric"))
        pointer = struct.pack("<Q", 0x41414141)

        class Call:
            def __init__(self, function, args, state=None):
                self.function, self.args, self.state = function, args, state

            def __reduce__(self):
                return (self.function, self.args) if self.state is None else (self.function, self.args, self.state)

        class LyingDtype:
            def __reduce__(self):
                return (np.dtype, ("V8", False, True), (3, "|", None, ("a",), {"a": (np.dtype("O"), 0)}, 8, 1, 0))

        crafted = {
            "ndarray": Call(np.ndarray, ((1,), np.dtype("O"), pointer)),
            "lying": Call(multiarray._reconstruct, (np.ndarray, (0,), b"b"), (1, (1,), LyingDtype(), False, pointer)),
            "lying5": Call(numeric._frombuffer, (pointer, LyingDtype(), (1,), "C")),
            "object5": Call(numeric._frombuffer, (pointer, np.dtype("O"), (1,), "C")),
            "structured": np.zeros(3, dtype=[("a", "f8")]),
            "short": Call(multiarray._reconstruct, (np.ndarray, (0,), b"b"), (1, (4,), np.dtype("f8"), False, b"")),
        }
        for name, mean in crafted.items():
            path = tmp_path / f"{name}.pkl"
            _fake_vecnorm(path, monkeypatch, mean, np.ones(3))
            with pytest.raises(pickle.UnpicklingError, match="refused"):
                th.read_vecnormalize_stats(path)
        for field, value in (("count", Call(multiarray.scalar, (LyingDtype(), pointer))), ("epsilon", pointer)):
            path = tmp_path / f"{field}.pkl"
            _fake_vecnorm(path, monkeypatch, np.ones(3), np.ones(3), **{field: value})
            with pytest.raises(pickle.UnpicklingError, match="refused"):
                th.read_vecnormalize_stats(path)
        # Loading builds records only: numpy's helpers resolve to them, never to numpy's functions.
        path = tmp_path / "plain.pkl"
        _fake_vecnorm(path, monkeypatch, np.ones(3), np.ones(3))
        with path.open("rb") as handle:
            wrapper = th._StubUnpickler(handle).load()
        assert isinstance(wrapper.obs_rms.mean, th._ArrayData)
        assert all(not callable(found) or isinstance(found, type) for found in th._PICKLE_ALLOWED.values())

    def test_the_drift_per_checkpoint_and_the_probe_check(self, tmp_path, monkeypatch):
        models = tmp_path / "stage" / "models"
        means = [np.array([0.0, 1.0, 5.0]), np.array([0.5, 1.0, 5.0]), np.array([0.5, 2.0, 5.0])]
        variances = [np.array([1.0, 4.0, 1e-9]), np.array([4.0, 4.0, 1e-9]), np.array([4.0, 4.0, 1e-9])]
        for name, mean, var in zip(
            (
                "stage1_vecnormalize_262144_steps.pkl",
                "stage1_vecnormalize_524288_steps.pkl",
                "stage1_final_vecnorm.pkl",
            ),
            means,
            variances,
        ):
            _fake_vecnorm(models / name, monkeypatch, mean, var)
        stats = th.read_vecnormalize_stats(models / "stage1_final_vecnorm.pkl")
        assert np.array_equal(stats["mean"], means[2]) and stats["epsilon"] == 1e-8 and stats["clip_obs"] == 10.0
        probe = {
            "timesteps": np.array([262_144, 393_216, 524_288], dtype=np.int64),
            "obs_mean": np.stack([means[0], means[0], means[1]]).astype(np.float32).astype(np.float64),
            "obs_var": np.stack([variances[0], variances[0], variances[1]]).astype(np.float32).astype(np.float64),
            "bank_raw_obs": np.array([[1.0, 1.0, 5.0]]),
            "bank_labels": np.array(["statue_settled"]),
        }
        result = th.obs_normalization(models, final_step=600_000, probe=probe, model_id=None)
        first, second, final = result["checkpoints"]
        assert [p["timesteps"] for p in result["checkpoints"]] == [262_144, 524_288, 600_000]
        # 262,144 -> 524,288: dimension 0's mean moves 0.5 over sqrt(1 + eps); its variance quadruples.
        assert second["shift_prev_max"] == pytest.approx(0.5 / math.sqrt(1.0 + 1e-8))
        assert second["scale_prev_max"] == pytest.approx(0.5 * math.log((4.0 + 1e-8) / (1.0 + 1e-8)))
        assert second["shift_prev_top"][0]["dim"] == "obs[0]" and final["shift_prev_top"][0]["dim"] == "obs[1]"
        assert first["flat_dims"] == ["obs[2]"] and "shift_prev_max" not in first
        assert final["shift_final_max"] == 0.0 and first["shift_final_max"] > 0.0
        assert second["bank_change_inf"] == pytest.approx(
            abs(0.5 / math.sqrt(4.0 + 1e-8) - 1.0 / math.sqrt(1.0 + 1e-8))
        )
        assert result["probe"]["pickle_checks_equal"] == 2 and len(result["probe"]["pickle_checks"]) == 2
        assert [d["dim"] for d in result["most_drifting_dims"]][:2] == ["obs[1]", "obs[0]"]

    def test_the_page_draws_pickles_and_reads_as_absent_without_them(self, tmp_path, monkeypatch):
        stage = _stage(tmp_path)
        for steps, shift in ((262_144, 0.0), (524_288, 0.3), (786_432, 0.4)):
            _fake_vecnorm(
                stage / "models" / f"stage1_vecnormalize_{steps}_steps.pkl", monkeypatch, [shift, 0.0], [1.0, 2.0]
            )
        run = th.load_run_history(stage, read_std=False)
        assert [p["timesteps"] for p in run.obs_norm["checkpoints"]] == [262_144, 524_288, 786_432]
        context = th._make_context([run], marks=[], smooth=5)
        figure = th._normalization_figure(context, title="t", dpi=30, width=12.0)
        assert figure.axes[0].get_yscale() == "log" and figure.axes[0].get_lines()
        older = th.load_run_history(_stage(tmp_path, name="old"), read_std=False)
        assert any("normalization drift" in entry for entry in older.absent)
        empty = th._normalization_figure(th._make_context([older], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert any("no VecNormalize pickle" in text.get_text() for text in empty.axes[0].texts)


#: The gait ledger's columns (``gait.body_telemetry``) a T. rex locomote-stage ledger writes beside :data:`COLUMNS`.
GAIT = [
    "window_yaw_change_signed_deg",
    "window_displacement_lateral_m",
    "r_leg_work_abs_j",
    "l_leg_work_abs_j",
    "r_slip_m",
    "l_slip_m",
    "root_roll_mean_deg",
    "tail_1_yaw_stop_share",
    "r_knee_stop_share",
    "head_angular_rate_rms_dps",
]


def _gait_stage(
    tmp_path: Path,
    *,
    name: str = "locomote",
    stage_name: str | None = "locomote",
    species: str = "tyrannosaurus_rex",
    fell: tuple[tuple[int, int], ...] = ((7, 9),),
    split: bool = False,
    omit: tuple[str, ...] = (),
    nan_columns: tuple[str, ...] = (),
    work: tuple[float, float] = (200.0, 100.0),
    roll: float = 3.0,
    early_roll: float | None = None,
    stop: float = 0.08,
    knee_stop: float = 0.0,
) -> Path:
    """A stage of eight 10-episode evaluations whose gait columns have known answers.

    Evaluations 0-1 turn left (+5 deg every episode); from evaluation 2 on, episodes 0-8 turn right by 10 + episode
    deg and episode 9 left by 2 deg (*split*: the even episodes turn left by 10 + episode deg instead).  Every
    episode: the left hip pitch 12 deg above the right's, the left ankle *episode* deg above the right's, the
    lateral displacement -0.1 * episode m, the right and left legs' absolute work *work* (by default the right's
    twice the left's), the right leg three times the left's slip, the pelvis rolled *roll* deg (+ right side down;
    *early_roll* on evaluations 0-1 when given), tail_1_yaw on its stop on *stop* of substeps and r_knee on
    *knee_stop*, the head at 50 deg/s, and episodes 0-2 naming tail_3_pitch_act as their saturating actuator.
    *fell*: (evaluation, episode) pairs that end early, written with a -100 deg yaw that no aggregate may read.
    *omit*: columns not written; *nan_columns*: nan on every episode.
    """
    stage = tmp_path / "runs" / name / "03_locomote"
    rows = []
    for evaluation in range(8):
        for episode in range(10):
            early = (evaluation, episode) in fell
            if evaluation < 2:
                yaw = 5.0
            elif split:
                yaw = 10.0 + episode if episode % 2 == 0 else -(10.0 + episode)
            else:
                yaw = -(10.0 + episode) if episode < 9 else 2.0
            row = _episode(
                evaluation,
                episode,
                fell=early,
                saturated=episode < 3,
                leg_q_l_minus_r_hip_pitch_deg=12.0,
                leg_q_l_minus_r_ankle_deg=float(episode),
                window_yaw_change_signed_deg=-100.0 if early else yaw,
                window_displacement_lateral_m=-0.1 * episode,
                r_leg_work_abs_j=work[0],
                l_leg_work_abs_j=work[1],
                r_slip_m=0.3,
                l_slip_m=0.1,
                root_roll_mean_deg=early_roll if early_roll is not None and evaluation < 2 else roll,
                tail_1_yaw_stop_share=stop,
                r_knee_stop_share=knee_stop,
                head_angular_rate_rms_dps=50.0,
            )
            row.update({column: math.nan for column in nan_columns})
            rows.append(row)
    _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, COLUMNS + [c for c in GAIT if c not in omit])
    config: dict[str, Any] = {"species": species, "embodiment": "anatomical", "run": {"seed": 42}}
    if stage_name is not None:
        config["name"] = stage_name
    (stage / th.STAGE_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
    return stage


def _rewrite_ledger(stage: Path, update: Any = None, drop: tuple[str, ...] = (), add: tuple[str, ...] = ()) -> None:
    """Rewrite *stage*'s eval_episodes.csv: ``update(row)`` on each row, the *drop* columns removed, *add* appended."""
    path = stage / th.EVAL_EPISODES_FILENAME
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header, rows = list(reader.fieldnames or []), list(reader)
    for row in rows:
        if update is not None:
            update(row)
    _write_csv(path, rows, [column for column in header if column not in drop] + list(add))


#: The plan's names that already mean something else: the report never prints one bare (a column name is fine).
_BARE_WORDS = re.compile(
    r"(?<![_a-z<>])(?:slip|stop share|saturated|stride length|duty|load share|gait symmetry|stride frequency|"
    r"yaw change)(?![_a-z])",
    re.IGNORECASE,
)


def _figure_texts(figure: Any) -> list[str]:
    """Every text a figure draws: titles, panel notes, legends, labels and ticks."""
    import matplotlib.text

    return [text.get_text() for text in figure.findobj(matplotlib.text.Text)]


class TestGaitLedger:
    def test_the_block_pools_the_last_evaluations_full_horizon_episodes(self, tmp_path):
        run = th.load_run_history(_gait_stage(tmp_path), read_std=False)
        block = run.gait_ledger
        assert block["computed"] is True and block["why"] is None and block["stage"] == "locomote"
        window = block["window"]
        assert window["evaluations"] == th.GAIT_LEDGER_EVALUATIONS == 6
        assert (window["from_timesteps"], window["to_timesteps"]) == (3 * STEP, 8 * STEP)
        assert (window["episodes"], window["full_horizon_episodes"], window["survivors_only"]) == (60, 59, False)
        metrics = block["metrics"]
        # The fallen episode's -100 deg is read nowhere: 54 right turns of 10-18 deg and 5 left turns of 2 deg.
        yaw = metrics["window_yaw_change_signed_deg"]
        assert (yaw["n"], yaw["negative"], yaw["positive"]) == (59, 54, 5)
        assert (yaw["median"], yaw["min"], yaw["max"]) == (-14.0, -18.0, 2.0)
        assert yaw["same_sign"] == pytest.approx(54 / 59)
        lateral = metrics["window_displacement_lateral_m"]
        assert lateral["median"] == pytest.approx(-0.4) and (lateral["negative"], lateral["positive"]) == (53, 0)
        hip = metrics["leg_q_l_minus_r_hip_pitch_deg"]
        assert hip["median"] == 12.0 and hip["same_sign"] == 1.0
        ankle = metrics["leg_q_l_minus_r_ankle_deg"]  # six episodes at 0 have no sign
        assert ankle["median"] == 4.0 and ankle["same_sign"] == pytest.approx(53 / 59)
        work, slip = metrics["r_over_l_leg_work_abs_j"], metrics["r_over_l_slip_m"]
        assert work["columns"] == ["r_leg_work_abs_j", "l_leg_work_abs_j"]
        assert (work["median"], work["max_over_min"], work["right_larger"], work["left_larger"]) == (2.0, 2.0, 59, 0)
        assert (work["right_median"], work["left_median"]) == (200.0, 100.0)
        assert slip["median"] == pytest.approx(3.0) and slip["max_over_min"] == pytest.approx(3.0)
        assert metrics["root_roll_mean_deg"]["median"] == 3.0 and metrics["root_roll_mean_deg"]["same_sign"] == 1.0
        named = metrics["saturated_actuator"]
        assert named["most_named"] == "tail_3_pitch_act" and named["most_named_episodes"] == 18
        assert named["named"] == {th.GAIT_NONE_SATURATED: 41, "tail_3_pitch_act": 18}
        fraction = metrics["saturated_actuator_fraction"]
        assert (fraction["median"], fraction["max"]) == (0.0, 0.31)
        assert metrics["tail_1_yaw_stop_share"]["median"] == 0.08 and metrics["r_knee_stop_share"]["median"] == 0.0
        assert metrics["head_angular_rate_rms_dps"]["median"] == 50.0
        assert block["absent"] == {}
        # The trend: per evaluation, over that evaluation's full-horizon episodes.
        trend = block["trend"]
        assert trend["timesteps"] == [(k + 1) * STEP for k in range(8)]
        assert trend["full_horizon_episodes"] == [10] * 7 + [9]
        assert trend["window_yaw_change_signed_deg"]["median"][:3] == [5.0, 5.0, -13.5]
        assert trend["window_yaw_change_signed_deg"]["negative"] == [0, 0] + [9] * 5 + [9]
        assert trend["r_over_l_leg_work_abs_j"]["median"] == [2.0] * 8

    def test_the_flags_carry_their_bars_sides_and_trend(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path), read_std=False).gait_ledger
        assert block["flags_evaluated"] is True
        flags = {flag["id"]: flag for flag in block["flags"]}
        assert set(flags) == {"VEER", "ASYMMETRY", "LEAN", "ON STOP"} and all(f["fired"] for f in flags.values())
        veer = flags["VEER"]
        assert (veer["group"], veer["metric"], veer["side"]) == ("DIRECTION", "window_yaw_change_signed_deg", "right")
        assert veer["value"] == pytest.approx(54 / 59) and veer["threshold"] == 0.8
        # Evaluations 0-1 turn left: VEER's right turn holds from evaluation 2 (step 3 * STEP) to the last.
        assert (veer["evaluations_met"], veer["met_since"]) == (6, 3 * STEP)
        assert "magnitude includes target steering" in veer["text"]
        assert veer["text"].startswith("VEER: turns right in 54 of 59 full-horizon episodes, median 14.0 deg right")
        assert "a choice" in veer["text"] and "bar set on T. rex" not in veer["text"]
        assert "bar >= 0.8 on the same-sign share only, no turn-rate bar, a choice" in veer["text"]
        asymmetry = flags["ASYMMETRY"]
        assert (asymmetry["metric"], asymmetry["side"], asymmetry["leg"], asymmetry["value"]) == (
            "r_over_l_leg_work_abs_j",
            "right",
            "r",
            2.0,
        )
        assert asymmetry["text"].startswith("ASYMMETRY: right leg does 2.00x the left leg's absolute mechanical work")
        assert "a proxy for the gait report's POWER bar" in asymmetry["rule"]
        assert "met at every evaluation (8)" in asymmetry["text"]
        lean = flags["LEAN"]
        assert (lean["side"], lean["value"], lean["threshold"]) == ("right side down", 3.0, 2.0)
        stop = flags["ON STOP"]
        assert (stop["metric"], stop["value"]) == ("tail_1_yaw_stop_share", 0.08)
        lines = block["lines"]
        assert lines[0].startswith("GAIT LEDGER (report only") and "not validated" in lines[0]
        assert lines[1] == f"last 6 evaluations, {3 * STEP:,} to {8 * STEP:,} steps: 59 full-horizon episodes of 60"
        assert [line.split(":")[0] for line in lines[2:6]] == ["VEER", "ASYMMETRY", "LEAN", "ON STOP"]
        assert not any(line.startswith("Not flagged") for line in lines)
        assert any("r/l slip_m 3.00" in line and "no bar" in line for line in lines)
        assert any(
            line.startswith("context: left minus right mean angle from home, deg (+ = left above right): ")
            and "leg_q_l_minus_r_hip_pitch_deg +12.0 (same sign in 59 of 59)" in line
            for line in lines
        )
        # The plan's bare words are never printed: every name is the ledger's own (lines, caveats and rules).
        texts = [*lines, *block["caveats"].values(), *(flag["rule"] for flag in block["flags"])]
        assert [text for text in texts if _BARE_WORDS.search(text)] == []

    def test_the_json_html_and_page_carry_it(self, tmp_path, capsys):
        stage = _gait_stage(tmp_path)
        out = tmp_path / "reports" / "gait"
        assert script.main([str(stage), "--out", str(out), "--no-std", "--dpi", "30"]) == 0, capsys.readouterr().err
        assert th.page_names()[-1] == th.GAIT_LEDGER_PAGE == "20_gait_ledger"
        assert (out / f"{th.GAIT_LEDGER_PAGE}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        document = json.loads((out / th.JSON_FILENAME).read_text(), parse_constant=_no_constant)
        assert document["schema"] == th.SCHEMA and document["errors"] == [] and "gait_ledger" in document["rules"]
        block = document["runs"][0]["gait_ledger"]
        assert block["computed"] is True and block["page"] == "20_gait_ledger.png"
        assert block["metrics"]["window_yaw_change_signed_deg"]["same_sign"] == pytest.approx(54 / 59, rel=1e-5)
        assert [flag["id"] for flag in block["flags"]] == ["VEER", "ASYMMETRY", "LEAN", "ON STOP"]
        text = (out / th.HTML_FILENAME).read_text(encoding="utf-8")
        assert "<h2>Gait ledger</h2>" in text and "VEER: turns right in 54 of 59" in text
        section = text.split("<h2>Gait ledger</h2>", 1)[1].split("<h2>", 1)[0]
        assert not _BARE_WORDS.search(section) and not _BARE_WORDS.search(document["rules"]["gait_ledger"])
        run = th.load_run_history(stage, read_std=False)
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert [text for text in _figure_texts(figure) if _BARE_WORDS.search(text)] == []
        text_axis, yaw_axis = figure.axes[:2]
        red = [t.get_text() for t in text_axis.texts if t.get_color() == th._CRITICAL]
        assert red[0].startswith("VEER: turns right") and any(t.startswith("ASYMMETRY") for t in red)
        median = next(line for line in yaw_axis.get_lines() if line.get_label() == "window_yaw_change_signed_deg")
        assert list(median.get_ydata()[:3]) == [5.0, 5.0, -13.5]
        ratio_axis = figure.axes[5]
        assert ratio_axis.get_yscale() == "log"
        assert {line.get_label() for line in ratio_axis.get_lines()} >= {"r_over_l_leg_work_abs_j", "r_over_l_slip_m"}

    def test_a_missing_column_is_an_absent_series_never_an_error(self, tmp_path):
        stage = _gait_stage(
            tmp_path,
            omit=("window_yaw_change_signed_deg", "l_slip_m", "r_knee_stop_share", "tail_1_yaw_stop_share"),
            nan_columns=("head_angular_rate_rms_dps",),
        )
        run = th.load_run_history(stage, read_std=False)
        block = run.gait_ledger
        assert block["computed"] is True and run.errors == []
        assert block["absent"]["window_yaw_change_signed_deg"].startswith("not in eval_episodes.csv")
        assert set(block["absent"]) == {
            "window_yaw_change_signed_deg",
            "<right>_over_<left>_slip_m",
            "<joint>_stop_share",
            "head_angular_rate_rms_dps",
        }
        assert th.BODY_UNMEASURED_REASON in block["absent"]["head_angular_rate_rms_dps"]  # a part the model lacks
        assert "window_yaw_change_signed_deg" not in block["metrics"] and "r_over_l_leg_work_abs_j" in block["metrics"]
        assert [flag["id"] for flag in block["flags"]] == ["ASYMMETRY", "LEAN"]
        assert any(line.startswith("Absent: window_yaw_change_signed_deg (not in") for line in block["lines"])
        context = th._make_context([run], marks=[], smooth=5)
        figure = th._gait_ledger_figure(context, title="t", dpi=30, width=12.0)
        notes = [" ".join(t.get_text().split()) for t in figure.axes[1].texts]
        assert any(note.startswith("window_yaw_change_signed_deg: not in eval_episodes.csv") for note in notes)
        # An older ledger, without any body column: every gait series it lacks is absent, and every page renders.
        older = th.load_run_history(_stage(tmp_path), read_std=False)
        assert older.gait_ledger["computed"] is True and older.gait_ledger["flags"] == []
        assert {"window_yaw_change_signed_deg", "root_roll_mean_deg", "<joint>_stop_share"} <= set(
            older.gait_ledger["absent"]
        )
        # Its four evaluations are all read; evaluation 0's fallen episode 9 is not: 39 ankle offsets, median 4.
        assert older.gait_ledger["window"]["evaluations"] == 4
        assert "(the run has 4 evaluations, fewer than 6)" in older.gait_ledger["lines"][1]
        ankle = older.gait_ledger["metrics"]["leg_q_l_minus_r_ankle_deg"]
        assert (ankle["n"], ankle["median"]) == (39, 4.0)
        pages, errors = th.render_pages([older, run], title="old and new", marks=[], dpi=30)
        assert errors == [] and [page.name for page in pages] == th.page_names()

    def test_a_run_with_no_full_horizon_evaluation_says_so(self, tmp_path):
        every = tuple((evaluation, episode) for evaluation in range(8) for episode in range(10))
        run = th.load_run_history(_gait_stage(tmp_path, fell=every), read_std=False)
        block = run.gait_ledger
        assert block["computed"] is False and block["metrics"] == {} and block["flags"] == []
        assert block["why"] == "no full-horizon evaluation episode with recorded survival"
        assert block["lines"][-1] == f"not computed: {block['why']}"
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert any("not computed: no full-horizon" in t.get_text() for t in figure.axes[1].texts)
        empty = tmp_path / "empty" / "03_locomote"
        empty.mkdir(parents=True)
        nothing = th.load_run_history(empty, read_std=False)
        assert th.run_record(nothing, [])["gait_ledger"]["why"] == "no evaluation recorded (no eval_episodes.csv)"
        assert not any(error.startswith("gait ledger") for error in nothing.errors)

    def test_flags_are_evaluated_on_a_walking_stage_only_and_say_where_their_bars_were_set(self, tmp_path):
        hold = th.load_run_history(_gait_stage(tmp_path, name="hold", stage_name="hold"), read_std=False)
        block = hold.gait_ledger
        assert block["flags_evaluated"] is False and block["flags"] == [] and block["metrics"]
        assert "this stage is 'hold'" in block["flags_why"]
        assert any(line.startswith("Flags not evaluated:") for line in block["lines"])
        assert any("magnitude includes target steering" in line for line in block["lines"])
        other = th.load_run_history(
            _gait_stage(tmp_path, name="compy", species="compsognathus_longipes"), read_std=False
        )
        assert all("bar set on T. rex" in flag["text"] for flag in other.gait_ledger["flags"])
        unnamed = th.load_run_history(_gait_stage(tmp_path, name="unnamed", stage_name=None), read_std=False)
        assert unnamed.gait_ledger["flags_evaluated"] is True and "no name" in unnamed.gait_ledger["flags_why"]

    def test_a_split_turn_is_not_a_veer_and_its_numbers_keep_the_caveat(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path, split=True), read_std=False).gait_ledger
        veer = next(flag for flag in block["flags"] if flag["id"] == "VEER")
        assert veer["fired"] is False and veer["value"] < 0.8
        quiet = next(line for line in block["lines"] if line.startswith("Not flagged:"))
        assert f"VEER (same-sign {veer['value']:.2f}; bar 0.8)" in quiet
        yaw_line = next(line for line in block["lines"] if line.startswith("context: window_yaw_change_signed_deg"))
        assert yaw_line.endswith("magnitude includes target steering")

    def test_survivors_only_under_eighty_percent_full_horizon(self, tmp_path):
        fell = tuple((evaluation, episode) for evaluation in range(2, 8) for episode in (7, 8, 9))
        block = th.load_run_history(_gait_stage(tmp_path, fell=fell), read_std=False).gait_ledger
        assert block["window"]["survivors_only"] is True and block["window"]["full_horizon_episodes"] == 42
        tagged = [line for line in block["lines"][1:] if line.startswith(("VEER", "ASYMMETRY", "LEAN", "context"))]
        assert tagged and all(line.endswith("[survivors only, 42 of 60]") for line in tagged)

    def test_the_window_follows_gait_evaluations(self, tmp_path, capsys, monkeypatch):
        stage = _gait_stage(tmp_path)
        run = th.load_run_history(stage, read_std=False, gait_evaluations=2)
        assert (
            run.gait_ledger["window"]["evaluations"] == 2 and run.gait_ledger["window"]["full_horizon_episodes"] == 19
        )
        assert th.load_run_history(stage, read_std=False, gait_evaluations=50).gait_ledger["window"]["evaluations"] == 8
        # The CLI hands --gait-evaluations to load_run_history (the render itself is covered elsewhere).
        handed: list[Any] = []

        def write_report(runs, out, **kwargs):
            handed.extend(runs)
            return {"errors": [], "html": str(out)}

        monkeypatch.setattr(th, "write_report", write_report)
        out = tmp_path / "reports" / "k1"
        assert script.main([str(stage), "--out", str(out), "--no-std", "--dpi", "30", "--gait-evaluations", "1"]) == 0
        assert [r.gait_ledger["window"]["evaluations"] for r in handed] == [1]
        with pytest.raises(SystemExit):
            script.main([str(stage), "--out", str(tmp_path / "reports" / "k0"), "--gait-evaluations", "0"])
        assert "--gait-evaluations must be at least 1" in capsys.readouterr().err

    def test_a_comparison_draws_each_run_and_names_it_once(self, tmp_path):
        runs = [
            th.load_run_history(_gait_stage(tmp_path, name="a"), label="a", read_std=False),
            th.load_run_history(_gait_stage(tmp_path, name="b", split=True), label="b", read_std=False),
        ]
        context = th._make_context(runs, marks=[], smooth=3)
        figure = th._gait_ledger_figure(context, title="t", dpi=30, width=12.0)
        heads = [t.get_text() for t in figure.axes[0].texts]
        assert "a:" in heads and "b:" in heads and sum(h.startswith("GAIT LEDGER") for h in heads) == 1
        offsets = [t.get_text() for t in figure.axes[4].texts]
        assert offsets.count("a") == 1 and offsets.count("b") == 1


class TestGaitLedgerEdges:
    """The left side named, each bar's edge, the unbroken run, the quiet ON STOP, ties, an empty window, a failure."""

    def test_the_left_side_is_named_when_it_leads(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path, work=(100.0, 250.0), roll=-3.0), read_std=False).gait_ledger
        work = block["metrics"]["r_over_l_leg_work_abs_j"]
        assert work["median"] == pytest.approx(0.4) and work["max_over_min"] == pytest.approx(2.5)
        assert (work["left_larger"], work["right_larger"]) == (59, 0)
        flags = {flag["id"]: flag for flag in block["flags"]}
        asymmetry, lean = flags["ASYMMETRY"], flags["LEAN"]
        assert asymmetry["fired"] and (asymmetry["side"], asymmetry["leg"]) == ("left", "l")
        assert asymmetry["value"] == pytest.approx(2.5)
        assert asymmetry["text"].startswith(
            "ASYMMETRY: left leg does 2.50x the right leg's absolute mechanical work, larger in 59 of 59 episodes"
        )
        assert lean["fired"] and (lean["side"], lean["value"]) == ("left side down", 3.0)
        assert lean["text"].startswith("LEAN: root rolled 3.0 deg, left side down, same sign in 59 of 59 episodes")
        assert "root_roll_mean_deg -3.00 deg" in lean["text"]

    def test_the_bars_edges(self):
        def fired(flag, value):
            return th._gait_flag(flag, "G", "m", None, value, "rule", [], [])["fired"]

        assert fired("VEER", 0.8) and not fired("VEER", 0.79)  # same-sign >= 0.8
        assert not fired("ASYMMETRY", 1.3) and fired("ASYMMETRY", 1.31)  # max/min > 1.3
        assert not fired("LEAN", 2.0) and fired("LEAN", 2.01)  # |roll| > 2 deg
        assert not fired("ON STOP", 0.05) and fired("ON STOP", 0.051)  # share > 0.05
        assert not fired("VEER", math.nan) and not fired("ASYMMETRY", math.nan)

    def test_survivors_only_starts_below_eighty_percent(self, tmp_path):
        at_bar = tuple((evaluation, episode) for evaluation in range(2, 8) for episode in (8, 9))  # 48 of 60
        window = th.load_run_history(_gait_stage(tmp_path, name="at", fell=at_bar), read_std=False).gait_ledger[
            "window"
        ]
        assert (window["full_horizon_episodes"], window["survivors_only"]) == (48, False)
        below = th.load_run_history(_gait_stage(tmp_path, name="below", fell=at_bar + ((7, 7),)), read_std=False)
        window = below.gait_ledger["window"]
        assert (window["full_horizon_episodes"], window["survivors_only"]) == (47, True)

    def test_met_since_is_the_unbroken_run_ending_at_the_last_evaluation(self):
        assert th._met([1, 2, 3, 4], [True, False, True, True]) == (3, 3)
        assert th._met([1, 2, 3], [True, True, False]) == (2, None)
        assert th._met([1, 2], [True, True]) == (2, 1)

    def test_lean_counts_only_evaluations_leaning_the_same_way(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path, roll=-3.0, early_roll=3.0), read_std=False).gait_ledger
        lean = next(flag for flag in block["flags"] if flag["id"] == "LEAN")
        assert lean["side"] == "left side down" and (lean["evaluations_met"], lean["met_since"]) == (6, 3 * STEP)

    def test_on_stop_names_the_largest_joint_when_none_is_over_the_bar(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path, stop=0.03), read_std=False).gait_ledger
        stop = next(flag for flag in block["flags"] if flag["id"] == "ON STOP")
        assert stop["fired"] is False and (stop["metric"], stop["value"]) == ("tail_1_yaw_stop_share", 0.03)
        quiet = next(line for line in block["lines"] if line.startswith("Not flagged:"))
        assert "ON STOP (largest tail_1_yaw_stop_share 0.030; bar 0.05)" in quiet

    def test_on_stop_names_no_joint_as_largest_when_every_median_is_zero(self, tmp_path):
        idle = th.load_run_history(_gait_stage(tmp_path, name="idle", stop=0.0), read_std=False).gait_ledger
        quiet = next(line for line in idle["lines"] if line.startswith("Not flagged:"))
        assert "ON STOP (every <joint>_stop_share 0 over the window; bar 0.05)" in quiet and "largest" not in quiet
        stage = _gait_stage(tmp_path, name="once", stop=0.0)

        def one_episode(row):
            if (row["evaluation"], row["episode"]) == ("7", "0"):
                row["r_knee_stop_share"] = "0.02"

        _rewrite_ledger(stage, one_episode)
        block = th.load_run_history(stage, read_std=False).gait_ledger
        stop = next(flag for flag in block["flags"] if flag["id"] == "ON STOP")
        assert stop["fired"] is False and (stop["metric"], stop["value"]) == ("r_knee_stop_share", 0.0)
        quiet = next(line for line in block["lines"] if line.startswith("Not flagged:"))
        assert (
            "ON STOP (every <joint>_stop_share median 0; largest in any one episode r_knee_stop_share 0.020; bar 0.05)"
            in quiet
        )

    def test_every_joint_over_on_stops_bar_is_flagged(self, tmp_path):
        block = th.load_run_history(_gait_stage(tmp_path, knee_stop=0.06), read_std=False).gait_ledger
        stops = [(flag["metric"], flag["fired"]) for flag in block["flags"] if flag["id"] == "ON STOP"]
        assert stops == [("tail_1_yaw_stop_share", True), ("r_knee_stop_share", True)]

    def test_a_saturation_tie_names_every_leader(self, tmp_path):
        stage = _gait_stage(tmp_path)

        def hip_roll(row):
            if row["episode"] in ("3", "4", "5"):
                row.update(saturated_actuator="l_hip_roll_act", saturated_actuator_fraction="0.2")

        _rewrite_ledger(stage, hip_roll)
        run = th.load_run_history(stage, read_std=False)
        named = run.gait_ledger["metrics"]["saturated_actuator"]
        assert (named["most_named"], named["most_named_ties"], named["most_named_episodes"]) == (
            "l_hip_roll_act",
            ["tail_3_pitch_act"],
            18,
        )
        assert any(
            "context: saturated_actuator l_hip_roll_act and tail_3_pitch_act in 18 each of 59 episodes" in line
            for line in run.gait_ledger["lines"]
        )
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert "most named (18 each of 59):\nl_hip_roll_act\ntail_3_pitch_act" in _figure_texts(figure)
        untied = th.load_run_history(_gait_stage(tmp_path, name="untied"), read_std=False).gait_ledger
        assert untied["metrics"]["saturated_actuator"]["most_named_ties"] == []
        assert any("saturated_actuator tail_3_pitch_act in 18 of 59 episodes" in line for line in untied["lines"])

    def test_an_unrecorded_saturated_actuator_says_so(self, tmp_path):
        stage = _gait_stage(tmp_path)
        _rewrite_ledger(stage, drop=("saturated_actuator_fraction",))
        block = th.load_run_history(stage, read_std=False).gait_ledger
        assert block["absent"]["saturated_actuator_fraction"].startswith("not in eval_episodes.csv")
        assert block["metrics"]["saturated_actuator"]["named"] == {th.NOT_RECORDED_ACTUATOR: 59}
        assert any(
            "saturated_actuator not recorded (saturated_actuator_fraction empty or absent on all 59 episodes)" in line
            for line in block["lines"]
        )
        # No actuator at the bar in any episode: the line says what each episode holds instead.
        quiet = _gait_stage(tmp_path, name="quiet")
        _rewrite_ledger(quiet, lambda row: row.update(saturated_actuator="", saturated_actuator_fraction="0.0"))
        lines = th.load_run_history(quiet, read_std=False).gait_ledger["lines"]
        assert any(
            f"saturated_actuator names no actuator in any of 59 episodes: {th.GAIT_NONE_SATURATED} 59" in line
            for line in lines
        )

    def test_an_empty_window_says_so_and_keeps_the_trend(self, tmp_path):
        late = tuple((evaluation, episode) for evaluation in range(2, 8) for episode in range(10))
        run = th.load_run_history(_gait_stage(tmp_path, fell=late), read_std=False)
        block = run.gait_ledger
        assert block["computed"] is True and run.errors == []
        assert block["metrics"] == {} and block["flags"] == [] and block["absent"] == {}
        assert (
            block["flags_evaluated"] is False
            and block["flags_why"] == "no full-horizon episode in the last 6 evaluations"
        )
        assert (block["window"]["full_horizon_episodes"], block["window"]["survivors_only"]) == (0, True)
        assert block["lines"][2] == (
            "no full-horizon episode in the last 6 evaluations: no window value and no flag (the trend still reads "
            "each earlier evaluation)"
        )
        assert not any(line.startswith(("context", "Flags not", "Not flagged")) for line in block["lines"])
        assert block["trend"]["window_yaw_change_signed_deg"]["median"][:2] == [5.0, 5.0]
        assert all(math.isnan(m) for m in block["trend"]["window_yaw_change_signed_deg"]["median"][2:])
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert any(line.get_label() == "window_yaw_change_signed_deg" for line in figure.axes[1].get_lines())

    def test_an_empty_stage_name_is_read_as_walking(self, tmp_path):
        run = th.load_run_history(_gait_stage(tmp_path, stage_name=""), read_std=False)
        assert run.stage_name is None and run.gait_ledger["flags_evaluated"] is True
        assert run.gait_ledger["flags_why"] == "the stage records no name; read as walking"

    def test_the_page_draws_each_evaluations_share_turning_right(self, tmp_path):
        run = th.load_run_history(_gait_stage(tmp_path), read_std=False)
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        share = next(line for line in figure.axes[2].get_lines() if line.get_label() == "turning right")
        assert list(share.get_ydata()) == pytest.approx([0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9, 1.0])

    def test_the_page_draws_the_stop_joints_with_the_highest_peaks(self, tmp_path):
        stage = _gait_stage(tmp_path)
        extra = tuple(f"j{k}_stop_share" for k in range(10))

        def stops(row):
            row.update({column: str(0.001 * (k + 1)) for k, column in enumerate(extra)})

        _rewrite_ledger(stage, stops, add=extra)
        run = th.load_run_history(stage, read_std=False)
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        drawn = [line.get_label() for line in figure.axes[8].get_lines() if line.get_label().endswith("_stop_share")]
        assert th._GAIT_STOP_JOINTS == 6
        assert drawn == ["tail_1_yaw_stop_share", *(f"j{k}_stop_share" for k in range(9, 4, -1))]
        assert "+5 more above 0 (JSON trend)" in _figure_texts(figure)

    def test_a_failing_ledger_or_page_costs_only_itself(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        stage = _gait_stage(tmp_path)
        monkeypatch.setattr(th, "gait_ledger", boom)
        run = th.load_run_history(stage, read_std=False)
        assert run.gait_ledger["computed"] is False and run.gait_ledger["why"] == "RuntimeError: boom"
        assert run.gait_ledger["lines"][1] == "not computed: RuntimeError: boom"
        assert run.errors == ["gait ledger: RuntimeError: boom"]
        assert th.run_record(run, [])["gait_ledger"]["computed"] is False
        fresh = th.RunHistory(stage_dir=Path("t"), label="t")  # ledger_of's own path is guarded too
        assert th.ledger_of(fresh)["why"] == "RuntimeError: boom" and fresh.errors == [
            "gait ledger: RuntimeError: boom"
        ]
        figure = th._gait_ledger_figure(th._make_context([run], marks=[], smooth=5), title="t", dpi=30, width=12.0)
        assert "not computed: RuntimeError: boom" in [t.get_text() for t in figure.axes[0].texts]
        monkeypatch.setattr(th, "_gait_ledger_figure", boom)
        pages, errors = th.render_pages([run], title="t", marks=[], dpi=30)
        assert errors == [f"{th.GAIT_LEDGER_PAGE}: RuntimeError: boom"]
        assert [page.name for page in pages] == th.page_names()[:-1]


class TestPerActuatorSaturationEverywhere:
    """The per-actuator saturation every model and stage records: diagnostics.npz, the report window, the shares."""

    @pytest.mark.parametrize("measured", [False, True])
    def test_unmeasured_windows_and_rollouts_are_distinct_from_zero(self, tmp_path, measured):
        stage = _stage(tmp_path)
        values = [math.nan, 0.0 if measured else math.nan]
        steps = np.array([STEP, 2 * STEP])
        rows = [
            {"timesteps": step, "full_horizon": 1, th.SETTLED_FRACTION_COLUMN: value}
            for step, value in zip(steps, values)
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows)
        shares = np.asarray(values)[:, None]
        np.savez(
            stage / "diagnostics.npz",
            timesteps=steps,
            action_saturated_high_share=shares,
            action_saturated_low_share=shares,
        )
        run = th.load_run_history(stage, read_std=False)
        document = th.summary([run], title="t", marks=[], smooth=1)
        record = document["runs"][0]
        assert record["evaluations"]["saturated"] == [None, 0.0 if measured else None]
        assert record["training_saturation"]["rollouts_measured"] == int(measured)
        alarm = "none" if measured else "unmeasured"
        assert f"<td>{alarm}</td>" in th.render_html(document, []).split("</table>")[0]
        context = th._make_context([run], marks=[], smooth=1)
        spec = {page.name: page for page in th.PAGES}["02_saturation"]
        figure = th._page_figure(spec, context, title="t", dpi=30, width=12.0)
        for axis in figure.axes[:2]:
            assert ("no evaluation measured" in [text.get_text() for text in axis.texts]) == (not measured)
        assert any("no saturation-flagged episode" in t.get_text() for t in figure.axes[1].texts) == measured
        notes = [t.get_text() for t in figure.axes[-1].texts]
        assert ("no rollout measured" in notes) == (not measured)
        assert any("no actuator reaches" in note for note in notes) == measured
        other = th.load_run_history(_stage(tmp_path, name="other"), read_std=False)
        comparison = th._make_context([run, other], marks=[], smooth=1)
        strips = th._page_figure(spec, comparison, title="t", dpi=30, width=12.0)
        for axis in strips.axes[:2]:
            assert [text.get_text() for text in axis.texts].count("no evaluation measured") == int(not measured)

    def test_unmeasured_command_windows_supply_no_rail_or_parked_counts(self, tmp_path):
        stage = _stage(tmp_path)
        rows = [
            dict(
                timesteps=STEP,
                full_horizon=1,
                actuators_at_rail=math.nan,
                rail_actuators="",
                actuators_parked=math.nan,
                parked_actuators="",
            )
        ]
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows)
        run = th.load_run_history(stage, read_std=False)
        context = th._make_context([run], marks=[], smooth=1)
        spec = {page.name: page for page in th.BODY_PAGES}["13_commands"]
        figure = th._page_figure(spec, context, title="t", dpi=30, width=12.0)
        for key, axis in zip(("rail", "parked"), figure.axes[3:5]):
            assert run.evaluations[f"{key}_named"] == [None]
            assert np.isnan(run.series(f"{key}_episodes")).all()
            assert "no evaluation measured" in [text.get_text() for text in axis.texts]

    def test_diagnostics_shares_load_and_draw_without_a_probe(self, tmp_path):
        stage = _stage(tmp_path)
        steps = np.array([2048, 4096, 6144])
        high = np.array([[0.0, 0.2], [0.0, 0.4], [np.nan, np.nan]])
        low = np.array([[0.05, 0.0], [0.0, 0.0], [np.nan, np.nan]])
        np.savez(
            stage / "diagnostics.npz", timesteps=steps, action_saturated_high_share=high, action_saturated_low_share=low
        )
        run = th.load_run_history(stage, read_std=False)
        assert run.rollout_shares is None  # no policy_probe.npz, as under SAC
        shares = run.training_saturation
        assert shares is not None and shares["rollout_rows"].tolist() == [1, 1, 0]
        assert len(run.training_saturation_actuators) == 2
        summary = th.training_saturation_summary(run)
        assert summary["recorded"] and summary["rollouts_measured"] == 2
        second = run.training_saturation_actuators[1]
        assert summary["per_actuator"][second]["max+"] == pytest.approx(0.4)
        context = th._make_context([run], marks=[], smooth=1)
        spec = {page.name: page for page in th.PAGES}
        figure = th._page_figure(spec["02_saturation"], context, title="t", dpi=30, width=12.0)
        labels = {line.get_label() for axis in figure.axes for line in axis.get_lines()}
        assert f"{second} +" in labels

    def test_a_run_without_them_says_so(self, tmp_path):
        run = th.load_run_history(_stage(tmp_path), read_std=False)
        assert run.training_saturation is None
        assert any(entry.startswith("training saturation shares: no diagnostics.npz") for entry in run.absent)
        assert th.training_saturation_summary(run) == {"recorded": False, "why": "no diagnostics.npz"}

    def test_a_stage_without_a_screen_is_flagged_from_its_report_window(self, tmp_path):
        stage = _stage(tmp_path)
        rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
        columns = [c for c in COLUMNS if c not in ("screen_v2_clean", "screen_v2_reasons")]
        settled = [f"settled_{name}" for name in th.SATURATED_ACTUATOR_COLUMNS]
        for row in rows:
            k, episode = int(row["evaluation"]), int(row["episode"])
            hot = k >= 2 and episode < 6
            row.update(
                settled_saturated_actuator="r_hip_pitch_act" if hot else "",
                settled_saturated_actuator_fraction=0.4 if hot else 0.05,
                settled_saturated_actuator_positive_share=0.0 if hot else math.nan,
                settled_saturated_actuator_ties=0,
                settled_actuators_saturated=1,
            )
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, columns + settled)
        run = th.load_run_history(stage, read_std=False)
        assert run.series("saturated").tolist() == [0.0, 0.0, 6.0, 6.0]
        assert run.evaluations["flagged_actuators"][2] == {"r_hip_pitch_act -": 6}
        assert run.saturation["alarm"] and run.saturation["first_alarm_at"] == 4 * STEP
        assert run.saturation["source"] == "settled_saturated_actuator_fraction"
        assert "settled_saturated_actuator_fraction > 0.1" in run.saturation["rule"]
        assert run.saturation["runs"][0]["named"].startswith("r_hip_pitch_act")

    def test_the_commands_page_draws_each_actuators_share(self, tmp_path):
        stage = _body_stage(tmp_path)
        rows = list(csv.DictReader((stage / th.EVAL_EPISODES_FILENAME).open(newline="", encoding="utf-8")))
        shares = [f"{actuator}_saturated_share" for actuator in TYRANNOSAURUS_REX_ACTUATORS]
        for row in rows:
            row.update({column: 0.0 for column in shares})
            row["tail_3_pitch_act_saturated_share"] = 0.05 * int(row["evaluation"])
        _write_csv(stage / th.EVAL_EPISODES_FILENAME, rows, list(rows[0]))
        run = th.load_run_history(stage, read_std=False)
        assert run.column("tail_3_pitch_act_saturated_share").tolist() == pytest.approx([0.0, 0.05, 0.1, 0.15])
        context = th._make_context([run], marks=[], smooth=1)
        spec = {page.name: page for page in th.BODY_PAGES}
        figure = th._page_figure(spec["13_commands"], context, title="t", dpi=30, width=12.0)
        drawn = {line.get_label() for line in figure.axes[5].get_lines()}
        assert "tail_3_pitch_act" in drawn
