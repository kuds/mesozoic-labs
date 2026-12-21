"""The six-heading hold certificate on a real plant: roll, write, read back, judge (decision D-D32).

Short grids -- two seeds at each of the six headings, 150-step episodes --
through ``build_stance_heading_report`` exactly as the post-stage pipeline
calls it.  The "policy" is scripted (the checkpoint loader is stubbed; the
handoff pair is two byte files the certificate digests), so the physics,
the whole-scene turn, the floor-truth recorder and the verdict are real:

* each heading has its own statue panel when the thresholds require one.
  The two bipeds use elliptic friction cones. The adult Triceratops uses
  a pyramidal cone and its diagonal turns change the contact forces.
* the 0 degree cell is the ``hold_quality/v2`` panel bit for bit;
* the certificate records everything the judge binds, round-trips through
  its JSON and its grid CSV exactly, and the judge and publication admit it;
* a rollout that raises at one heading leaves no certificate and no
  yaw-zero report, and the stage fails;
* a stage whose task the turn does not rotate (commands, pushes, terrain)
  is refused before anything is rolled;
* a non-probe v1/v2 build of a heading-kind stage is refused, and the turn's
  docstring and probe text distinguish both friction cones.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND, StatueReference
from environments.shared.curriculum.stance_heading_gate import (
    FROZEN_VECNORMALIZE_MODE,
    HEADING_GRID_DEG,
    HEADING_PROTOCOL,
    STANCE_HEADING_GATE_KIND,
    STANCE_HEADING_REPORT_SCHEMA,
    read_stance_heading_panel,
    statue_references,
)
from environments.shared.gait.stance_metrics import StanceEpisodeMetrics
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting import evaluate_stage_gate, handoff_choice, stance_report
from environments.shared.reporting.gates import stance_heading_report_refusals
from environments.shared.result_bundle import sha256_file
from environments.shared.species_registry import env_class as model_env_class
from environments.shared.task_fingerprint import stage_task_fingerprint

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")

MODEL_ID = COMPSOGNATHUS_LONGIPES
HORIZON = 150
SEEDS = 2

#: The Compsognathus floor map §5.4 criteria on a 2-seed grid (2/2 bounds at 0.2236), with both statue ratios.
CURRICULUM: dict[str, Any] = {
    "gate_schema_version": 1,
    "gate_kind": STANCE_HEADING_GATE_KIND,
    "min_eval_episodes": SEEDS,
    "min_clean_hold_lcb": 0.2,
    "settle_steps": 50,
    "min_all_feet_support": 0.98,
    "max_touchdown_rate": 0.25,
    "max_window_displacement_m": 0.10,
    "min_foot_load_share": 0.30,
    "max_actuator_saturation_fraction": 0.10,
    "max_settle_airborne_substeps": 0,
    "max_settle_peak_floor_force_bw": 1.5,
    "max_sole_corner_lift_m": 0.003,
    "min_foot_load_share_statue_ratio": 0.8,
    "min_avg_reward_statue_ratio": 0.6,
}


def _stage_config(model_id: ModelId = MODEL_ID, **curriculum: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_stage_config(model_id, 1))
    config["env_kwargs"]["max_episode_steps"] = HORIZON
    config["curriculum_kwargs"] = {**CURRICULUM, **curriculum}
    return config


def _record_stage(stage_dir: Path, config: dict[str, Any], *, model_id: ModelId = MODEL_ID) -> str:
    """Write the ``stage_config.json`` / ``task_fingerprint.json`` training writes for *config*; its task digest."""
    identity = current_plant_identity(model_id)
    fingerprint = stage_task_fingerprint(model_id, 1, stage_config=config, plant_identity=identity)
    save_stage_config(
        stage_dir,
        1,
        config,
        "PPO",
        env_class=model_env_class(model_id),
        model_id=model_id,
        plant_identity=identity,
        task_fingerprint=fingerprint,
    )
    return str(fingerprint["task_sha256"])


def _handoff(stage_dir: Path) -> tuple[Path, Path]:
    models = stage_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    model, vecnorm = models / "robust_best_model.zip", models / "robust_best_model_vecnorm.pkl"
    model.write_bytes(b"scripted policy weights")
    vecnorm.write_bytes(b"scripted observation statistics")
    return model, vecnorm


def _scripted(command: np.ndarray, *, raise_at: int | None = None) -> Any:
    """A checkpoint that commands *command*, normalised as _load_policy records a frozen VecNormalize policy."""
    calls = {"n": 0}

    def predict(_obs: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        if raise_at is not None and calls["n"] >= raise_at:
            raise RuntimeError("the scripted policy failed mid-episode")
        return command

    predict.normalization = {"mode": FROZEN_VECNORMALIZE_MODE, "clip_obs": 10.0, "epsilon": 1e-8}  # type: ignore[attr-defined]
    return predict


def _nu(model_id: ModelId = MODEL_ID) -> int:
    env = model_env_class(model_id)(**_stage_config(model_id)["env_kwargs"])
    try:
        return int(env.action_space.shape[0])
    finally:
        env.close()


def _certificate(monkeypatch: Any, stage_dir: Path, predict: Any, *, config: dict[str, Any] | None = None):
    model, vecnorm = _handoff(stage_dir)
    monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **k: (predict, "scripted command"))
    return stance_report.build_stance_heading_report(
        MODEL_ID,
        1,
        stage_config=_stage_config() if config is None else config,
        model_path=str(model),
        vecnorm_path=str(vecnorm),
    )


@pytest.fixture(scope="module")
def statue_as_policy(tmp_path_factory: Any) -> tuple[Path, dict[str, Any]]:
    """The zero command scored as a checkpoint: six policy panels and six separately rolled statue panels."""
    monkeypatch = pytest.MonkeyPatch()
    stage_dir = tmp_path_factory.mktemp("certificate")
    try:
        report = _certificate(monkeypatch, stage_dir, _scripted(np.zeros(_nu(), dtype=np.float32)))
        _record_stage(stage_dir, _stage_config())
        # The handoff chosen by the certificate's statistic on its own selection grid (decision D-D80), as the
        # trainer chooses it; the judge refuses a certificate of an unchosen handoff.
        handoff_choice.choose_stance_heading_handoff(
            MODEL_ID, 1, stage_config=_stage_config(), model_dir=stage_dir / "models"
        )
    finally:
        monkeypatch.undo()
    return stage_dir, report


def _rows_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two evidence rows equal key for key, NaN equal to NaN."""

    def same(x: Any, y: Any) -> bool:
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            return len(x) == len(y) and all(same(p, q) for p, q in zip(x, y))
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            return True
        return bool(x == y)

    return set(a) == set(b) and all(same(a[key], b[key]) for key in a)


def test_the_statue_certificate_rolls_every_heading_with_its_own_statue_panel(statue_as_policy):
    _, report = statue_as_policy
    assert [heading["yaw_deg"] for heading in report["headings"]] == list(HEADING_GRID_DEG)
    for heading in report["headings"]:
        statue = heading["statue"]
        assert statue["reused_policy_panel"] is False and statue["policy"] == stance_report.STATUE_POLICY
        assert [row["seed"] for row in statue["episode_evidence"]] == [3042, 3043]
        assert {row["yaw_deg"] for row in statue["episode_evidence"]} == {heading["yaw_deg"]}
        assert [row["seed"] for row in heading["episode_evidence"]] == [3042, 3043]
        assert heading["turn"] == {"kind": "spawn_yaw/v1", "yaw_deg": heading["yaw_deg"], "whole_scene": True}
        assert heading["result"]["n_clean"] == SEEDS
    assert report["passed"] is True and report["result"]["n_clean_seeds"] == SEEDS


@pytest.mark.parametrize("model_id", [TYRANNOSAURUS_REX, MODEL_ID], ids=lambda m: f"{m.species}-{m.embodiment}")
def test_the_turned_statue_repeats_the_unturned_one_to_solver_tolerance(model_id):
    """Both bipeds have elliptic friction cones, so whole-scene turns preserve contact dynamics."""
    config = _stage_config(model_id)
    if model_id == TYRANNOSAURUS_REX:
        config["curriculum_kwargs"]["max_sole_corner_lift_m"] = 0.006
    report = stance_report.build_stance_heading_report(model_id, 1, stage_config=config, zero_action=True)
    zero = next(heading for heading in report["headings"] if heading["yaw_deg"] == 0.0)
    for heading in report["headings"]:
        assert heading["statue"]["reused_policy_panel"] is True  # the statue IS the policy here
        for row, reference in zip(heading["episode_evidence"], zero["episode_evidence"]):
            assert row["length"] == reference["length"]
            assert row["reward"] == pytest.approx(reference["reward"], rel=0, abs=1e-8)
            for name in (
                "all_feet_support",
                "min_foot_load_share",
                "settle_peak_floor_force_bw",
                "window_displacement_m",
            ):
                assert row[name] == pytest.approx(reference[name], rel=0, abs=1e-8), (heading["yaw_deg"], name)
        # The turn itself is not drift: the episode's yaw change is the statue's own.
        for row, reference in zip(heading["episode_evidence"], zero["episode_evidence"]):
            assert row["episode_yaw_change_deg"] == pytest.approx(reference["episode_yaw_change_deg"], abs=1e-6)


def test_adult_triceratops_measures_the_diagonals_without_a_statue_reference(tmp_path):
    """The adult's pyramidal friction cone distinguishes diagonal turns even under zero torque."""
    adult = ModelId("triceratops_horridus", "anatomical")
    config = load_stage_config(adult, 1)
    config["env_kwargs"]["max_episode_steps"] = HORIZON
    report = stance_report.build_stance_heading_report(
        adult, 1, stage_config=config, zero_action=True, episodes=1, seed=3042
    )
    assert report["seeds"] == [3042] and not report["passed"]  # One seed cannot certify a hold.
    assert all(cell["statue"] is None for cell in report["headings"])
    written = stance_report.write_stance_heading_report(tmp_path, report)
    text = written["stance_heading_report_txt"].read_text(encoding="utf-8")
    assert "statue fh" not in text and "statue reward" not in text and "against the statue" not in text
    assert "window substeps with no loaded feet" in text
    evidence = read_stance_heading_panel(written["stance_heading_panel_csv"])
    assert not evidence.statue
    peaks = {row.yaw_deg: row.metrics.settle_peak_floor_force_bw for row in evidence.policy}
    assert set(peaks) == set(HEADING_GRID_DEG)
    for yaw, peak in peaks.items():
        if yaw % 90 == 0:
            assert peak == pytest.approx(peaks[0], rel=0, abs=1e-8)
        else:
            assert abs(peak - peaks[0]) > 1e-5


@pytest.mark.parametrize(
    ("model", "family", "labels", "box"),
    [
        (ModelId("dibothrosuchus_elaphros", "anatomical"), "Quadruped", ("fr", "fl", "rr", "rl"), True),
        (COMPSOGNATHUS_LONGIPES, "Biped", ("r", "l"), True),
        (ModelId("velociraptor_mongoliensis", "anatomical"), "Biped", ("r", "l"), False),
    ],
    ids=["four-pads", "two-pads", "rounded-feet"],
)
def test_sliding_diagnostics_survive_reporting_without_entering_the_gate(tmp_path, model, family, labels, box):
    config = load_stage_config(model, 1)
    config["env_kwargs"]["max_episode_steps"] = config["curriculum_kwargs"]["settle_steps"] + 110
    report = stance_report.build_stance_heading_report(model, 1, stage_config=config, zero_action=True, episodes=1)
    paths = stance_report.write_stance_heading_report(tmp_path, report)
    saved = json.loads(paths["stance_heading_report_json"].read_text(encoding="utf-8"))
    short = stance_report.render_hold_summary(saved)
    text = paths["stance_heading_report_txt"].read_text(encoding="utf-8")
    for output in (short, text):
        assert f"{family} Hold · sliding 1 s after settling (diagnostics only)" in output
        assert "Alternating action RMS" in output
        assert ("Front pair imbalance" in output) == (len(labels) == 4)
        assert ("Rear pair imbalance" in output) == (len(labels) == 4)
        assert ("Pad CoP (half-lengths)" in output) == box and "seed 3042" in output
        assert ("(toe +)" in output) == box
        same_second = next(line for line in output.splitlines() if "Same second" in line)
        assert all(f" {label.upper()} " in same_second for label in labels)

    panel = paths["stance_heading_panel_csv"]
    with panel.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    policy = [row for row in rows if row["role"] == "policy"]
    assert len(policy) == len(HEADING_GRID_DEG)
    key = f"{family.lower()}_hold"
    for row, heading in zip(policy, saved["headings"], strict=True):
        episode = heading["episode_evidence"][0]
        diag = episode[key]
        assert float(row["yaw_deg"]) == episode["yaw_deg"]
        assert row["lightest_foot_sliding"] == diag["lightest_foot_sliding"] in labels
        assert float(row["foot_load_share_sliding_min"]) == diag["foot_load_share_sliding_min"]
        for metric in ("action_alternating_rms", "action_25hz_rms"):
            assert float(row[metric]) == diag[metric] == 0
        assert 0 < diag["foot_load_share_sliding_min"] <= episode["min_foot_load_share_windowed"] + 1e-12
        assert ("sole_cop_fore_aft_sliding_max" in row) == box
        if box:
            assert float(row["sole_cop_fore_aft_sliding_max"]) == diag["sole_cop_fore_aft_sliding_max"]
            assert 0 < diag["sole_cop_fore_aft_sliding_max"] <= 1
            assert row["worst_sole_sliding"] == diag["worst_sole_sliding"] in labels
            assert float(row["worst_sole_loaded_fraction"]) == diag["worst_sole_loaded_fraction"]
    assert "foot_load_share_sliding_min" not in report["thresholds"]
    evidence = read_stance_heading_panel(panel)
    assert len(evidence.policy) == len(policy)
    for heading in report["headings"]:
        heading["episode_evidence"][0].pop(key)
        for statue in (heading.get("statue") or {}).get("episode_evidence", []):
            statue.pop(key, None)
    legacy = stance_report.write_stance_heading_report(tmp_path, report)
    assert read_stance_heading_panel(legacy["stance_heading_panel_csv"]).policy_clean == evidence.policy_clean
    with legacy["stance_heading_panel_csv"].open(encoding="utf-8") as stream:
        for old, new in zip(csv.DictReader(stream), rows, strict=True):
            assert "foot_load_share_sliding_min" not in old
            assert {key: new[key] for key in old} == old
    assert "sliding 1 s" not in stance_report.render_hold_summary(report)


def test_sliding_summary_excludes_references_and_keeps_missing_measurements_out_of_the_count():
    diag = {"foot_load_share_sliding_min": 0.09, "lightest_foot_sliding": "rl", "lightest_foot_start_s": 2.03}
    report = {
        "headings": [
            {
                "episode_evidence": [
                    {"seed": 3042, "yaw_deg": 45, "quadruped_hold": diag},
                    {"seed": 3043, "quadruped_hold": {"foot_load_share_sliding_min": None}},
                    {"seed": 3044},
                ],
                "statue": {
                    "episode_evidence": [{"seed": 3042, "quadruped_hold": {"foot_load_share_sliding_min": 0.01}}]
                },
            }
        ]
    }
    summary = " ".join(stance_report.render_hold_summary(report).split())
    assert "Lightest leg 9.00% seed 3042, yaw +45°, rl at +2.03 s" in summary
    assert "(1/3 measured)" in summary
    assert "Pad CoP" not in summary


def test_the_zero_cell_is_the_v2_panel_bit_for_bit(statue_as_policy, monkeypatch, tmp_path):
    """The 0 deg turn is the identity: the certificate's cell repeats the v2 report of the same block exactly."""
    _, report = statue_as_policy
    model, vecnorm = _handoff(tmp_path)
    monkeypatch.setattr(
        stance_report,
        "_load_policy",
        lambda *a, **k: (_scripted(np.zeros(_nu(), dtype=np.float32)), "scripted command"),
    )
    v2 = stance_report.build_stance_gate_report(
        MODEL_ID,
        1,
        stage_config=_stage_config(gate_kind=STANCE_GATE_V2_KIND),
        model_path=str(model),
        vecnorm_path=str(vecnorm),
    )
    zero = stance_report.heading_zero_panel(report)
    assert len(zero["episode_evidence"]) == len(v2["episode_evidence"]) == SEEDS
    for rows, references in (
        (zero["episode_evidence"], v2["episode_evidence"]),
        (zero["statue"]["episode_evidence"], v2["statue"]["episode_evidence"]),
    ):
        for row, reference in zip(rows, references):
            assert row["yaw_deg"] == 0.0
            assert _rows_equal({key: value for key, value in row.items() if key != "yaw_deg"}, reference)
    assert zero["statue"]["reference"] == v2["statue"]["reference"]
    assert zero["measurement"] == v2["measurement"] and zero["task_sha256"] == v2["task_sha256"]
    # The cell is rendered and probed as v2, but it can never be written or admitted as a report.
    assert zero["heading_cell_of"] == STANCE_HEADING_REPORT_SCHEMA and zero["gate_kind"] == STANCE_HEADING_GATE_KIND


def test_the_report_records_everything_the_judge_binds(statue_as_policy):
    stage_dir, report = statue_as_policy
    assert report["schema"] == STANCE_HEADING_REPORT_SCHEMA
    assert report["gate_kind"] == report["scored_gate_kind"] == STANCE_HEADING_GATE_KIND
    assert report["protocol"] == HEADING_PROTOCOL and report["heading_grid_deg"] == list(HEADING_GRID_DEG)
    assert report["seeds"] == [3042, 3043] and report["seed"] == 3042 and report["episodes"] == SEEDS
    assert report["policy_deterministic"] is True
    assert report["normalization"]["mode"] == FROZEN_VECNORMALIZE_MODE
    assert (report["settle_steps"], report["horizon"], report["control_dt"]) == (50, HORIZON, pytest.approx(0.01))
    view = gate_config_view(_stage_config()["curriculum_kwargs"])
    assert report["thresholds"] == view["thresholds"] and report["gate_sha256"] == gate_config_sha256(view)
    assert ModelId.from_record(report["measurement"]) == MODEL_ID and report["measurement_sha256"].startswith("sha256:")
    assert report["handoff"]["checkpoint_sha256"] == sha256_file(stage_dir / "models" / "robust_best_model.zip")
    assert report["handoff"]["normalization_sha256"] == sha256_file(
        stage_dir / "models" / "robust_best_model_vecnorm.pkl"
    )
    assert (
        report["task_sha256"]
        == stage_task_fingerprint(
            MODEL_ID, 1, stage_config=_stage_config(), plant_identity=current_plant_identity(MODEL_ID)
        )["task_sha256"]
    )
    assert report["plant_identity"] == current_plant_identity(MODEL_ID).to_dict()
    assert report["checkpoint_plant_validated"] is True
    assert all(report[key] is None for key in stance_report._PROBE_MARKERS)
    assert stance_report.probe_stem(report) is None
    # The judge admits it and re-derives the PASS; its numbers are what the verdict records.
    assert (
        stance_heading_report_refusals(_stage_config()["curriculum_kwargs"], report, stage=1, stage_dir=stage_dir) == []
    )
    assert evaluate_stage_gate(
        _stage_config()["curriculum_kwargs"], {}, stage=1, stance_report=report, stage_dir=stage_dir
    ) == (
        True,
        [],
    )


def test_the_written_report_round_trips_every_metric_exactly(statue_as_policy, tmp_path):
    stage_dir, report = statue_as_policy
    written = stance_report.write_stance_heading_report(tmp_path, report)
    assert {path.name for path in written.values()} == {
        "hold_heading_report.txt",
        "hold_heading_report.json",
        "hold_heading_panel_selected.csv",
    }
    assert not (tmp_path / "hold_gate_report.json").exists() and not (tmp_path / "hold_panel_selected.csv").exists()
    text = written["stance_heading_report_txt"].read_text(encoding="utf-8")
    assert (
        "seeds clean at every heading" in text and "NOT the statistic" in text and text.rstrip().endswith("GATE: PASS")
    )
    assert "the 0 deg cell in detail" in text and "NOTE:" not in text
    assert "statue fh" in text and "statue reward" in text
    from_json = json.loads(written["stance_heading_report_json"].read_text(encoding="utf-8"))
    assert evaluate_stage_gate(
        _stage_config()["curriculum_kwargs"], {}, stage=1, stance_report=from_json, stage_dir=stage_dir
    ) == (True, [])
    assert "per-foot minimum > 0.1 N over 0.01 s" in text and "at least 50%" in text
    assert "after 50 steps" in stance_report.render_hold_summary(from_json)
    with written["stance_heading_panel_csv"].open(newline="") as handle:
        for record in csv.DictReader(handle):
            assert float(record["standard_touch_threshold_n"]) == float(record["floor_contact_threshold_n"]) == 0.1
            assert float(record["floor_down_substep_fraction"]) == 0.5
            assert float(record["touch_min_window_s"]) == pytest.approx(0.01)
            assert int(record["support_window_start_step"]) == 50
            assert record["standard_touch_unsupported_duty"] == record["unsupported_duty"]
    evidence = read_stance_heading_panel(written["stance_heading_panel_csv"])
    by_cell = {(row.seed, row.yaw_deg): row.metrics for row in evidence.policy}
    for heading in report["headings"]:
        for row in heading["episode_evidence"]:
            expected = StanceEpisodeMetrics.from_row(row).as_row()
            assert _rows_equal(by_cell[(row["seed"], heading["yaw_deg"])].as_row(), expected)
    reduced = statue_references(evidence.statue, horizon=HORIZON)
    for heading in report["headings"]:
        recorded = StatueReference.from_dict(heading["statue"]["reference"])
        assert reduced[heading["yaw_deg"]] == recorded == evidence.statue_by_heading[heading["yaw_deg"]]
    assert evidence.gate_sha256 == report["gate_sha256"] and evidence.task_sha256 == report["task_sha256"]
    assert evidence.heading_grid_deg == HEADING_GRID_DEG and (evidence.seed_start, evidence.n_seeds) == (3042, SEEDS)
    assert evidence.policy_clean == (True,) * (SEEDS * len(HEADING_GRID_DEG))
    with pytest.raises(ValueError, match="write_stance_heading_report"):
        stance_report.write_stance_gate_report(tmp_path / "v2", report)


def test_a_rollout_that_raises_at_one_heading_writes_no_certificate_and_the_stage_fails(monkeypatch, tmp_path, caplog):
    """A failure partway through the grid gives no certificate -- never the cells that were rolled, never yaw zero."""
    from environments.shared.reporting import stage_artifacts

    config = _stage_config()
    _record_stage(tmp_path, config)
    # Two seeds x 150 steps per panel, policy and statue at each heading: the policy fails in the third heading.
    predict = _scripted(np.zeros(_nu(), dtype=np.float32), raise_at=2 * SEEDS * HORIZON + 10)
    with pytest.raises(stance_report.StanceGateReportError, match=r"rollout at \+0 deg raised RuntimeError"):
        _certificate(monkeypatch, tmp_path, predict, config=config)
    predict = _scripted(np.zeros(_nu(), dtype=np.float32), raise_at=2 * SEEDS * HORIZON + 10)
    monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **k: (predict, "scripted command"))
    with caplog.at_level("WARNING"):
        report = stage_artifacts._write_stance_gate_report(
            model_id=MODEL_ID, stage=1, stage_config=config, stage_dir=tmp_path, model_dir=tmp_path / "models"
        )
    assert report is None and "no yaw-zero fallback" in caplog.text
    assert not any(tmp_path.glob("hold_heading_*")) and not any(tmp_path.glob("hold_gate_report*"))
    assert not (tmp_path / "hold_panel_selected.csv").exists()
    passed, failures = evaluate_stage_gate(
        config["curriculum_kwargs"], {"best_model_reward": 1e9}, stage=1, stance_report=report, stage_dir=tmp_path
    )
    assert passed is False and "never falls back to the yaw-zero hold_quality/v2 panel" in failures[0]


def test_a_stage_with_commands_pushes_or_terrain_is_refused_before_anything_is_rolled(monkeypatch):
    monkeypatch.setattr(stance_report, "run_panel", lambda *a, **k: pytest.fail("a panel was rolled"))
    assert stance_report.heading_protocol_refusals({}, SimpleNamespace(nhfield=0)) == []
    (command,) = stance_report.heading_protocol_refusals({"command_mode": "heading"})
    assert "does not rotate the command controller's world heading" in command
    (push,) = stance_report.heading_protocol_refusals({"perturbation_capture_velocity_multiple": 1.5})
    assert "does not rotate the world push schedule" in push
    (terrain,) = stance_report.heading_protocol_refusals({}, SimpleNamespace(nhfield=1))
    assert "does not rotate the terrain" in terrain
    for env in ({"command_mode": "heading_and_speed"}, {"perturbation_capture_velocity_multiple": 1.0}):
        config = _stage_config()
        config["env_kwargs"].update(env)
        with pytest.raises(stance_report.StanceGateReportError, match="cannot be certified under whole_scene_yaw/v1"):
            stance_report.build_stance_heading_report(MODEL_ID, 1, stage_config=config, zero_action=True)


def test_a_non_probe_v1_or_v2_build_of_a_heading_stage_is_refused(monkeypatch):
    config = _stage_config()
    with pytest.raises(ValueError, match="build it with build_stance_heading_report"):
        stance_report.build_stance_gate_report(MODEL_ID, 1, stage_config=config, zero_action=True)
    with pytest.raises(ValueError, match="not 'hold_quality_heading/v1'"):
        stance_report.build_stance_heading_report(
            MODEL_ID, 1, stage_config=_stage_config(gate_kind=STANCE_GATE_V2_KIND), zero_action=True
        )
    # A probe stays the v1-shaped report it always was: it annotates, it never certifies.
    probe = stance_report.build_stance_gate_report(
        MODEL_ID, 1, stage_config=config, zero_action=True, episodes=1, spawn_yaw=stance_report.SpawnYaw(90.0, True)
    )
    assert probe["scored_gate_kind"] == "hold_quality/v1" and stance_report.probe_stem(probe) is not None


def test_the_turn_text_distinguishes_elliptic_and_pyramidal_friction():
    """Heading-free observations need not yield identical contact forces."""
    doc = " ".join((stance_report.SpawnYaw.__doc__ or "").split())
    assert 'cone="elliptic"' in doc and "D-D29" in doc and "D-D30" in doc
    assert "changes nothing physical -- the floor is level and isotropic" not in doc
    assert "hold_quality_heading/v1" in doc and "makes this probe a gate check" not in doc
    from .test_stance_heading_probe import STANDS, _sweeps

    assert "adult Triceratops" in doc and "pyramidal friction cone" in doc
    assert "D-D31" in doc and "policy interface r14" in doc and "anatomical Compsognathus from r4" in doc
    assert "the Velociraptor from r13" in doc
    assert "legged models omit world heading" in doc
    assert "D-D59" in doc and "quadrupedal-heading-free/v1" in doc
    assert "The Compsognathus robot still observes those world-frame channels" not in doc
    assert "The Velociraptor and the Compsognathus robot still observe" not in doc
    assert "only the world-frame observation differs" not in doc
    text, payload = stance_report.render_heading_probe(*_sweeps(STANDS), probe_episodes=8)
    assert "elliptic friction cone" in payload["note"] and "hold_quality_heading/v1" in payload["note"]
    assert "the six-heading certificate, D-D32" in text and "not a gate result" in text
    for explanation in (payload["note"], " ".join(text.split())):
        assert "adult Triceratops" in explanation and "pyramidal friction cone" in explanation
        assert "diagonal headings" in explanation and "no world heading" in explanation
        assert "every plant" not in explanation and "reads its world heading" not in explanation


def test_hold_summary_groups_clean_seeds_even_when_all_heading_panels_pass(tmp_path):
    """Four different seeds fail at four different angles. Each panel passes at 39/40 or better."""
    from .stance_heading_helpers import FALL, heading_report

    defects = {(index, yaw): FALL for index, yaw in enumerate(HEADING_GRID_DEG[:4])}
    report = heading_report(tmp_path, defects=defects, choose=False)
    summary = stance_report.render_hold_summary(report)

    assert "36/40" in summary and "236/240" not in summary
    assert "0.7856" in summary and "≥ 0.8000" in summary
    assert "6/6" in summary and summary.count("39/40") == 4
    assert "horizon × 4" in summary and report["failures"][0] in summary
    assert "mean pad/toe coverage" not in summary and "0 deg cell in detail" not in summary
    assert summary.count("PASS") == 6 and "statue fh" not in summary


def test_hold_summary_uses_only_policy_rows_and_recorded_limits(tmp_path):
    from .stance_heading_helpers import HEADING_CURRICULUM, heading_report

    defects = {(index, 45.0): {"min_foot_load_share": 0.12} for index in range(4)}
    defects[5, 90.0] = {
        "window_displacement_m": 0.0345,
        "min_support_geom_coverage": 0.4321,
        "max_actuator_saturation_fraction": 0.075,
    }
    report = heading_report(
        tmp_path, {**HEADING_CURRICULUM, "min_support_geom_coverage": 0.4}, defects=defects, choose=False
    )
    report["headings"][0]["statue"]["episode_evidence"][0].update(
        min_support_geom_coverage=0.0, window_displacement_m=2.0, max_actuator_saturation_fraction=1.0
    )
    summary = " ".join(stance_report.render_hold_summary(report).split())

    assert "Headings passed 5/6" in summary and "+45 36/40" in summary
    assert "Lowest foot load share 12.00% required ≥ 30.00%" in summary
    assert "Lowest mean pad/toe coverage 43.21% required ≥ 40.00%" in summary
    assert "Maximum net drift 34.50 mm required ≤ 100.00 mm" in summary
    assert "Maximum actuator saturation 7.50% required ≤ 10.00%" in summary
    assert "Lowest all-feet support 100.00% required ≥ 98.00%" in summary
    assert "min_foot_load_share × 4" in summary and "FAIL" in summary


def test_hold_summary_marks_missing_and_nonfinite_evidence_unavailable():
    report = {
        "heading_grid_deg": list(HEADING_GRID_DEG),
        "result": {"clean_seed_lcb": None},
        "thresholds": {"min_foot_load_share": 0.30, "max_window_displacement_m": 0.10},
        "headings": [
            {
                "yaw_deg": 0,
                "result": None,
                "metrics": {"reward_mean": math.nan},
                "episode_evidence": [{"window_displacement_m": 0.01}, {"min_foot_load_share": math.inf}],
            }
        ],
    }
    summary = " ".join(stance_report.render_hold_summary(report).split())

    assert "nan" not in summary.lower() and "inf" not in summary.lower()
    assert "Headings passed n/a" in summary and "FAIL" not in summary
    assert "Lowest foot load share n/a" in summary
    assert "Maximum net drift 10.00 mm required ≤ 100.00 mm (1/2 measured)" in summary
